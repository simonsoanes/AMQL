using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>
/// The training host a node service runs (<see cref="TpNodeOptions.Training"/>): each
/// training join builds a <see cref="ShardWorker"/> on a backend this node chooses.
/// </summary>
public sealed class TrainShardHost : ITpTrainingHost
{
    private readonly Func<IBackend> _backend;

    /// <param name="backend">Makes the backend a membership trains on (a new one per join;
    /// the membership disposes it).</param>
    public TrainShardHost(Func<IBackend> backend)
    {
        _backend = backend;
    }

    /// <summary>For tests only: faults injected into this host's members (null in use).</summary>
    internal ShardWorkerHooks? Hooks { get; init; }

    /// <summary>Reads a data-parallel replica's own data file (<c>--dp-data local</c>); null: such joins are refused.</summary>
    public ReplicaDataReader? ReadData { get; init; }

    /// <summary>Where a data-parallel replica's weights come from; null: this node's copy of the container.</summary>
    public Func<TpTrainingJoin, IReplicaWeightSource>? ReplicaWeights { get; init; }

    public ITpTrainingMember Join(TpTrainingJoin join)
    {
        var settings = System.Text.Json.JsonSerializer.Deserialize<TrainShardSettings>(join.Settings)
            ?? throw new InvalidDataException("no training settings in the join");
        if (settings.Replica is not null)
        {
            // Data-parallel: the whole model on this node (docs/training.md, "Data-parallel").
            return ReplicaWorker.Load(join, settings, _backend(), ReadData, ReplicaWeights);
        }
        var worker = ShardWorker.Load(join, settings, _backend());
        worker.Hooks = Hooks;
        return worker;
    }
}

/// <summary>
/// Faults a test injects into a worker (TrainShardHost.Hooks; never set outside tests):
/// dying before it answers a request, changing its state after handling one, or answering
/// as if to another request.
/// </summary>
internal sealed class ShardWorkerHooks
{
    /// <summary>True: the worker stops at once, without answering (as if its process died).</summary>
    public Func<ShardOp, bool>? DieBefore { get; init; }

    /// <summary>Runs after a request is handled, before the answer is sent.</summary>
    public Action<ShardOp, TrainableModel>? After { get; init; }

    /// <summary>Rewrites the kind and sequence number an answer says it answers.</summary>
    public Func<byte, long, (byte Echo, long Sequence)>? Readdress { get; init; }
}

/// <summary>
/// A worker's side of a training run: its shard of the model (only its share of the
/// operators: sliced weights, their gradients and AdamW moments), the tapes of the operators
/// it has run forward and not yet back-propagated, and the loop that answers the
/// coordinator's requests (<see cref="ShardOp"/>). After a failure every later request is
/// answered with the same error, so the coordinator sees the run is broken.
/// </summary>
internal sealed class ShardWorker : ITpTrainingMember
{
    private readonly Vindex3Container _container;
    private readonly OperandStore _store;
    private readonly IBackend _b;
    private readonly TrainableModel _model;
    private readonly int _node;
    private readonly Dictionary<(int Layer, bool Ffn), Open> _open = new();
    private readonly Action<string>? _log;
    private readonly StateFormat _format;
    private Tensor? _maps;

    /// <summary>A recorded operator awaiting its backward: its tape, inputs and output.</summary>
    private sealed record Open(Tape Tape, Var[] Inputs, Var Output);

    private ShardWorker(Vindex3Container container, OperandStore store, IBackend backend, TrainableModel model, int node, ShardPlan plan,
        Action<string>? log, StateFormat format = StateFormat.F32)
    {
        _format = format;
        _container = container;
        _store = store;
        _b = backend;
        _model = model;
        _node = node;
        Plan = plan;
        _log = log;
    }

    public ShardPlan Plan { get; }

    internal TrainableModel Model => _model;

    internal ShardWorkerHooks? Hooks { get; set; }

    public static ShardWorker Load(TpTrainingJoin join, TrainShardSettings settings, IBackend backend)
    {
        var container = Vindex3Container.Open(join.ContainerPath);
        OperandStore? store = null;
        TrainableModel? model = null;
        try
        {
            store = container.CreateOperandStore();
            var full = Planner.Plan(container, join.Component, store);
            var selection = settings.Selection();
            var plan = TrainShard.Plan(full, store, selection, join.Capacities);
            if (plan.Fingerprint != join.Fingerprint)
            {
                throw new TpException($"this node plans {plan.Fingerprint} where the coordinator planned {join.Fingerprint} " +
                                      "(a different container, selection of weights or AMQL version)");
            }
            if ((uint)join.Node >= (uint)plan.Nodes || join.Node == 0)
            {
                throw new TpException($"node {join.Node} of a {plan.Nodes}-node plan");
            }
            model = TrainableModel.ForNode(full, plan, join.Node, store, backend, selection, settings.MaxSeq, exchange: null, settings.Nvfp4Aware,
                settings.Nvfp4Native ? new Nvfp4NativeSettings(settings.Nvfp4Residual, settings.Nvfp4Rounding) : null);
            model.Parameters.AllocateMoments(settings.OptimizerState);
            join.Log?.Invoke($"tp: training shard of node {join.Node}: {model.Parameters.TrainableElements:N0} of " +
                             $"{model.Parameters.TotalElements:N0} weights trained, on {backend.Describe()}");
            return new ShardWorker(container, store, backend, model, join.Node, plan, join.Log, settings.OptimizerState);
        }
        catch
        {
            model?.Dispose();
            store?.Dispose();
            container.Dispose();
            backend.Dispose();
            throw;
        }
    }

    public void Run(TpTrainChannel channel, CancellationToken stop)
    {
        string? broken = null;
        while (!stop.IsCancellationRequested)
        {
            TpTrainMessage request;
            try
            {
                request = channel.Receive(stop);
            }
            catch (Exception e)
            {
                _log?.Invoke($"tp: training node {_node}: the coordinator is gone ({e.Message})");
                return;   // the link dropped, the coordinator went silent, or the node is stopping
            }
            var op = (ShardOp)request.Kind;
            if (Hooks?.DieBefore?.Invoke(op) == true)
            {
                _log?.Invoke($"tp: training node {_node}: dies before answering {op} (a test's injected fault)");
                return;
            }
            if (broken is not null)
            {
                channel.Send((byte)ShardOp.Error, request.Kind, request.Sequence, ShardJson.Encode(new ErrorHeader { Message = broken }), default);
                continue;
            }
            byte[] header = [];
            float[] payload = [];
            try
            {
                (header, payload) = Handle(op, request);
            }
            catch (Exception e)
            {
                broken = $"node {_node}: {op} failed: {e.GetType().Name}: {e.Message}";
                _log?.Invoke("tp: " + broken);
                channel.Send((byte)ShardOp.Error, request.Kind, request.Sequence, ShardJson.Encode(new ErrorHeader { Message = broken }), default);
                continue;
            }
            Hooks?.After?.Invoke(op, _model);
            var (echo, sequence) = Hooks?.Readdress?.Invoke(request.Kind, request.Sequence) ?? (request.Kind, request.Sequence);
            channel.Send((byte)ShardOp.Ok, echo, sequence, header, payload);
            if (op == ShardOp.Release)
            {
                return;
            }
        }
    }

    private (byte[] Header, float[] Payload) Handle(ShardOp op, TpTrainMessage request)
    {
        switch (op)
        {
            case ShardOp.Forward:
                return Forward(ShardJson.Decode<ForwardHeader>(request.Header), request.Payload);
            case ShardOp.Backward:
                return ([], Backward(ShardJson.Decode<OperatorHeader>(request.Header), request.Payload));
            case ShardOp.BeginPass:
                if (_model.Choices is { } choices)
                {
                    choices.Next = 0;
                }
                return ([], []);
            case ShardOp.EndPass:
                DropOpen();
                return ([], []);
            case ShardOp.Choices:
            {
                string mode = ShardJson.Decode<ChoicesHeader>(request.Header).Mode;
                switch (mode)
                {
                    case "off":
                        _model.Choices = null;
                        break;
                    case "record":
                        _model.Choices = new TrainableModel.ChoiceLog();
                        break;
                    case "replay":
                        (_model.Choices ?? throw new InvalidOperationException("replay with nothing recorded")).Replay = true;
                        break;
                    default:
                        throw new InvalidDataException($"choices '{mode}'");
                }
                return ([], []);
            }
            case ShardOp.ZeroGrads:
                _model.Parameters.ZeroGrads();
                return ([], []);
            case ShardOp.SumSquares:
            {
                // A replicated weight's gradient is zero here unless this node owns it
                // (TrainCluster.ReduceReplicated), so each counts once across the nodes.
                double sum = 0;
                foreach (var g in _model.Parameters.Gradients)
                {
                    sum += _b.SumSquares(g);
                }
                return (ShardJson.Encode(new SumHeader { Bits = BitConverter.DoubleToInt64Bits(sum) }), []);
            }
            case ShardOp.Apply:
                Apply(ShardJson.Decode<ApplyHeader>(request.Header));
                return ([], []);
            case ShardOp.Params:
                return (ShardJson.Encode(Catalog(_model)), []);
            case ShardOp.Get:
            {
                var h = ShardJson.Decode<TensorHeader>(request.Header);
                var all = ReadValues(_model, h.Key, h.What);
                CheckRange(all.LongLength, h);
                return ([], all.AsSpan((int)h.Offset, h.Count).ToArray());
            }
            case ShardOp.Set:
            {
                var h = ShardJson.Decode<TensorHeader>(request.Header);
                var all = ReadValues(_model, h.Key, h.What);
                CheckRange(all.LongLength, h);
                if (request.Payload.Length != h.Count)
                {
                    throw new InvalidDataException($"'{h.Key}' {h.What}: {request.Payload.Length} values for a range of {h.Count}");
                }
                request.Payload.CopyTo(all, h.Offset);
                WriteValues(_model, h.Key, h.What, all);
                return ([], []);
            }
            case ShardOp.Release:
                DropOpen();
                return ([], []);
            default:
                throw new InvalidDataException($"request {(byte)op}");
        }
    }

    /// <summary>
    /// Runs this node's part of the operator over the input rows, as the coordinator's
    /// <c>Operator</c> would: on a tape that records when the coordinator's does, with each
    /// input a leaf that wants its gradient when the coordinator wants it. The tape is kept
    /// for the backward only when the output wants a gradient (an input or a trained weight
    /// of this node needs one); the answer says whether it was.
    /// </summary>
    private (byte[], float[]) Forward(ForwardHeader h, float[] payload)
    {
        int inputs = h.Wants.Length;
        if (inputs < 1 || inputs > 2 || h.Rows != h.Batch * h.Seq || h.Cols != _model.Plan.HiddenSize ||
            payload.LongLength != (long)inputs * h.Rows * h.Cols)
        {
            throw new InvalidDataException($"a forward of {inputs} inputs of {h.Rows}x{h.Cols} ({h.Batch}x{h.Seq}) with {payload.Length} values");
        }
        if (h.Record && _open.ContainsKey((h.Layer, h.Ffn)))
        {
            throw new InvalidOperationException($"layer {h.Layer}'s {(h.Ffn ? "FFN" : "mixer")} was recorded twice without a backward between");
        }
        var tape = new Tape(_b) { Recording = h.Record };
        try
        {
            var vars = new Var[inputs];
            long n = (long)h.Rows * h.Cols;
            for (int i = 0; i < inputs; i++)
            {
                var t = _b.Alloc(h.Rows, h.Cols);
                _b.Upload(t, payload.AsSpan((int)(i * n), (int)n));
                vars[i] = tape.Leaf(t, h.Record && h.Wants[i]);
            }
            var y = _model.WorkerOperator(tape, h.Layer, h.Ffn, vars, h.Batch, h.Seq);
            var partial = y.Value.ToArray();
            bool needs = h.Record && y.RequiresGrad;
            if (needs)
            {
                _open[(h.Layer, h.Ffn)] = new Open(tape, vars, y);
                tape = null;
            }
            return (ShardJson.Encode(new ForwardReply { Needs = needs }), partial);
        }
        finally
        {
            tape?.Dispose();
        }
    }

    /// <summary>Back-propagates the operator's recorded tape from the partial's gradient
    /// (the weights' gradients add into their persistent ones) and returns the gradient on
    /// each input the coordinator wanted, in input order.</summary>
    private float[] Backward(OperatorHeader h, float[] dOut)
    {
        if (!_open.Remove((h.Layer, h.Ffn), out var open))
        {
            throw new InvalidOperationException($"a backward of layer {h.Layer}'s {(h.Ffn ? "FFN" : "mixer")} with no recorded forward");
        }
        using var tape = open.Tape;
        if (dOut.LongLength != open.Output.Value.Length)
        {
            throw new InvalidDataException($"a gradient of {dOut.Length} values for an output of {open.Output.Value.Length}");
        }
        using var g = _b.Alloc(open.Output.Rows, open.Output.Cols);
        _b.Upload(g, dOut);
        tape.Backward(open.Output, rootGrad: g);
        var result = new List<float>();
        foreach (var input in open.Inputs)
        {
            if (!input.RequiresGrad)
            {
                continue;
            }
            // An input nothing on this node reads back from has no gradient: zeros.
            result.AddRange(input.Grad is { } grad ? grad.ToArray() : new float[input.Value.Length]);
        }
        return result.ToArray();
    }

    /// <summary>Clip (when the step clips) and AdamW on every trained weight with the
    /// coordinator's numbers: the same kernels, in the same order per weight, as
    /// Trainer.Run applies on one node.</summary>
    private void Apply(ApplyHeader h)
    {
        var trainable = _model.Parameters.Trainable.ToList();
        if (h.Clip)
        {
            float s = ApplyHeader.At(h.Scale);
            foreach (var g in _model.Parameters.Gradients)
            {
                _b.Axpby(0f, g, s, g);
            }
        }
        float lr = ApplyHeader.At(h.Lr), beta1 = ApplyHeader.At(h.Beta1), beta2 = ApplyHeader.At(h.Beta2);
        float eps = ApplyHeader.At(h.Eps), wd = ApplyHeader.At(h.WeightDecay), bias1 = ApplyHeader.At(h.Bias1), bias2 = ApplyHeader.At(h.Bias2);
        if (_format != StateFormat.F32 && _maps is null)
        {
            _maps = _b.Alloc(1, 512);
            _b.Upload(_maps, Nvfp4Codec.Maps());
        }
        using var stats = _model.Parameters.NativeSettings is not null ? _b.Zeros(1, 4) : null;
        foreach (var p in trainable)
        {
            // As Trainer.Run steps each kind of weight on one node.
            if (p.Native is { } native)
            {
                var hyper = new Nvfp4Step.Hyper(lr, beta1, beta2, eps, wd, bias1, bias2);
                foreach (var unit in native.Units.Where(u => u.Grad is not null))
                {
                    Nvfp4Step.AdamW(_b, unit, native.Id, _model.Parameters.NativeSettings!, _format, _maps, hyper, h.Seed, h.Step, stats!);
                    unit.ReleaseGrad();
                }
                continue;
            }
            if (p.MomentFormat != StateFormat.F32)
            {
                _b.AdamWCompact(p.Updated, p.Grad!, p.M!, p.V!, p.MomentFormat, _maps!, lr, beta1, beta2, eps, wd, bias1, bias2);
                p.Round(_b);
                continue;
            }
            _b.AdamW(p.Updated, p.Grad!, p.M!, p.V!, lr, beta1, beta2, eps, wd, bias1, bias2);
            p.Round(_b);
        }
        _b.Synchronize();
    }

    private void DropOpen()
    {
        foreach (var open in _open.Values)
        {
            open.Tape.Dispose();
        }
        _open.Clear();
    }

    internal static List<ShardParam> Catalog(TrainableModel model) => model.Parameters.All.Select(p => new ShardParam
    {
        Key = p.Key,
        Rows = p.Value.Rows,
        Cols = p.Value.Cols,
        Trainable = p.Trainable,
        StoredShape = p.Shape,
        Columns = p.Slice?.Columns,
        Start = p.Slice?.Start ?? 0,
        Count = p.Slice?.Count ?? 0,
        Nvfp4 = p.Master is not null || p.Native is not null,
        Native = p.Native is not null,
        FullMoments = p.FullMoments,
    }).ToList();

    /// <summary>A weight's <paramref name="what"/> on this node as floats (see <see cref="TensorOf"/>; a native NVFP4
    /// weight's as <see cref="NativeWire"/> carries it).</summary>
    internal static float[] ReadValues(TrainableModel model, string key, string what)
    {
        var p = model.Parameters.Find(key) ?? throw new InvalidDataException($"no weight '{key}' on this node");
        return p.Native is not null ? NativeWire.Read(model.Backend, p, what, model.Parameters.NativeSettings!.Residual)
            : TensorOf(model, key, what).ToArray();
    }

    /// <summary>Replaces a weight's <paramref name="what"/> on this node (<c>master</c> rounds an NVFP4-aware weight's value
    /// again; a native NVFP4 weight's is encoded into its codes).</summary>
    internal static void WriteValues(TrainableModel model, string key, string what, float[] values)
    {
        var p = model.Parameters.Find(key) ?? throw new InvalidDataException($"no weight '{key}' on this node");
        if (p.Native is not null)
        {
            NativeWire.Write(model.Backend, p, what, values, model.Parameters.NativeSettings!.Residual);
            return;
        }
        var t = TensorOf(model, key, what);
        if (values.LongLength != t.Length)
        {
            throw new ArgumentException($"{values.Length} values for '{key}' {what} of {t.Length}");
        }
        model.Backend.Upload(t, values);
        if (what == "master")
        {
            p.Round(model.Backend);
        }
    }

    internal static Tensor TensorOf(TrainableModel model, string key, string what)
    {
        var p = model.Parameters.Find(key) ?? throw new InvalidDataException($"no weight '{key}' on this node");
        return what switch
        {
            "value" => p.Value,
            "master" => p.Updated,
            "grad" => p.Grad ?? throw new InvalidDataException($"'{key}' is not trained here"),
            "m" => p.M ?? throw new InvalidDataException($"'{key}' has no first moment"),
            "v" => p.V ?? throw new InvalidDataException($"'{key}' has no second moment"),
            _ => throw new InvalidDataException($"'{what}' of '{key}'"),
        };
    }

    private static void CheckRange(long length, TensorHeader h)
    {
        if (h.Offset < 0 || h.Count < 0 || h.Offset + h.Count > length)
        {
            throw new InvalidDataException($"'{h.Key}' {h.What}: [{h.Offset}, {h.Offset + h.Count}) of {length}");
        }
    }

    public void Dispose()
    {
        DropOpen();
        _maps?.Dispose();
        _model.Dispose();
        _store.Dispose();
        _container.Dispose();
        _b.Dispose();
    }
}
