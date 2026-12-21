using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>What a data-parallel head tells each replica it joins (inside <see cref="TrainShardSettings.Replica"/>).</summary>
public sealed class ReplicaSettings
{
    /// <summary>The run's options (Trainer.Json): the batch, sequence length and, under local SGD, the inner optimiser.</summary>
    public string Options { get; set; } = "";

    /// <summary>0: every step's gradients go to the head. K above 0: local SGD, K steps a round.</summary>
    public int LocalSteps { get; set; }

    /// <summary>With <c>--dp-data local</c>: the replica's own data file (a path on its machine), read with the run's
    /// sequence length and <see cref="Eos"/>; the replica shuffles it per epoch with <see cref="Seed"/>.</summary>
    public string? DataPath { get; set; }

    public bool Eos { get; set; }
    public int Seed { get; set; }

    /// <summary>
    /// The plan's tag: the settings and capacities hashed, so a node that would compute otherwise plans another
    /// fingerprint and refuses the join.
    /// </summary>
    public static string Tag(string settings, IReadOnlyList<long> capacities) =>
        Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(settings + "|" + string.Join(",", capacities)))).ToLowerInvariant()[..16];
}

/// <summary>
/// Where a data-parallel replica gets its model from. Today (<see cref="ContainerReplicaWeights"/>) every weight, trained
/// or frozen, is loaded from the worker's own copy of the container, and the trained ones are then overwritten by the
/// head's (<see cref="ReplicaOp.SetWeights"/>). A source that streams the weights from the head instead fits here.
/// </summary>
public interface IReplicaWeightSource : IDisposable
{
    string Describe();

    /// <summary>The replica's whole model on <paramref name="backend"/>; with <paramref name="native"/>, NVFP4 weights held
    /// as their codes (<c>--nvfp4 native</c>).</summary>
    TrainableModel Build(IBackend backend, TrainSelection selection, int maxSeq, bool nvfp4Aware, Nvfp4NativeSettings? native = null,
        bool streamed = false);
}

/// <summary>The weights from this node's copy of the container (checked against the head's by the join's identity).</summary>
public sealed class ContainerReplicaWeights : IReplicaWeightSource
{
    private readonly Vindex3Container _container;
    private readonly OperandStore _store;
    private readonly string _component;

    public ContainerReplicaWeights(string containerPath, string component)
    {
        _container = Vindex3Container.Open(containerPath);
        try
        {
            _store = _container.CreateOperandStore();
        }
        catch
        {
            _container.Dispose();
            throw;
        }
        _component = component;
        Path = containerPath;
    }

    public string Path { get; }

    public string Describe() => $"loaded from {Path}";

    public TrainableModel Build(IBackend backend, TrainSelection selection, int maxSeq, bool nvfp4Aware, Nvfp4NativeSettings? native = null,
        bool streamed = false) =>
        new(Planner.Plan(_container, _component, _store), _store, backend, selection, maxSeq, startPatch: null, nvfp4Aware, native, streamed);

    public void Dispose()
    {
        _store.Dispose();
        _container.Dispose();
    }
}

/// <summary>Reads a replica's own data file (<c>--dp-data local</c>); the CLI supplies it (it holds the tokenisers).</summary>
/// <param name="containerPath">The replica's copy of the container (its tokenizer).</param>
public delegate List<TrainSequence> ReplicaDataReader(string containerPath, string dataPath, int seqLen, bool eos);

/// <summary>
/// A data-parallel replica (docs/training.md, "Data-parallel"): the whole model, trained weights and frozen, on this
/// node's backend, and the loop that answers the head's requests (<see cref="ReplicaOp"/>). In step mode it holds the
/// weights and their gradients only: it computes its share's gradients, which the head sums and steps, and is sent the
/// new weights. Under local SGD it also runs the run's optimiser with its own state (a replica-side
/// <see cref="Trainer"/>) and keeps the base it was last sent, to give the head its delta. After a failure every later
/// request is answered with the same error.
/// </summary>
internal sealed class ReplicaWorker : ITpTrainingMember
{
    private readonly IReplicaWeightSource _source;
    private readonly IBackend _b;
    private readonly TrainableModel _model;
    private readonly List<Parameter> _trainable;
    private readonly FlatView _flat;
    private readonly TrainOptions _o;
    private readonly ReplicaSettings _settings;
    private readonly int _node;
    private readonly Action<string>? _log;
    private readonly Queue<(int Step, List<TrainSequence> Share)> _queued = new();
    private float[]? _share;    // a share arriving in several messages
    private int _shareFilled;

    // Local SGD: the replica's optimiser, its parts and state, and the base the head last sent.
    private readonly Trainer? _inner;
    private readonly Trainer.StepParts? _parts;
    private readonly TrainState? _innerState;
    private readonly float[][]? _base;

    // --dp-data local: the replica's own sequences and its place in them.
    private readonly List<TrainSequence>? _data;
    private int _epoch, _cursor;
    private int[]? _order;
    private int _orderEpoch = -1;

    // Host copies the flat ranges are read from and written to, one weight at a time.
    private (int Index, string What, float[] Values)? _read;
    private readonly Dictionary<int, (float[] Values, long Filled)> _staged = new();
    private (int Index, int Unit, float[] Values)? _unitRead;
    private readonly Dictionary<(int Index, int Unit), (byte[] Bytes, long Filled)> _codesStaged = new();
    private byte[]? _stateOut;
    private byte[]? _stateIn;

    // Streamed (the head streams too): the replica's stream, its spill directory, the gradient being read and the
    // weights arriving.
    private readonly ParameterStream? _stream;
    private readonly string? _spill;
    private (int Index, float[] Values)? _paramRead;
    private readonly Dictionary<int, (float[] Values, long Filled)> _partStaged = new();

    private ReplicaWorker(IReplicaWeightSource source, IBackend backend, TrainableModel model, TrainOptions o,
        ReplicaSettings settings, int node, ShardPlan plan, List<TrainSequence>? data, Action<string>? log,
        StreamReplicaSettings? stream = null)
    {
        _source = source;
        _b = backend;
        _model = model;
        _o = o;
        _settings = settings;
        _node = node;
        Plan = plan;
        _data = data;
        _log = log;
        if (stream is not null)
        {
            // Its budgets (sized on this machine unless the head gave them), its own spill directory (bounded by the free
            // space there; one a crashed replica left is removed); it never steps (the head does), so every unit's
            // gradient is taken whole after the share's backward, for the head to read.
            var (device, host) = stream.Resolve(backend);
            _spill = StreamReplicaSettings.NewSpillDirectory(log);
            _stream = new ParameterStream(model, new StreamOptions
            {
                DeviceBytes = device, HostBytes = host, DiskDirectory = _spill, DiskBytes = StreamReplicaSettings.SpillBytes(StreamReplicaSettings.SpillRoot),
                Fuse = false, FinalizeAfterBackward = true,
            }, o);
            log?.Invoke($"streamed replica: device {StreamOptions.Gb(device)}, host {StreamOptions.Gb(host)}, spill {_spill}");
        }
        _trainable = model.Parameters.Trainable.ToList();
        _flat = FlatView.Of(_trainable);
        if (settings.LocalSteps > 0)
        {
            _innerState = new TrainState { Options = o };
            _inner = new Trainer(model, _innerState, (kind, payload) => { });
            _parts = _inner.MakeParts(_trainable);
            _base = new float[_trainable.Count][];
        }
    }

    public ShardPlan Plan { get; }

    public static ReplicaWorker Load(TpTrainingJoin join, TrainShardSettings shard, IBackend backend, ReplicaDataReader? reader,
        Func<TpTrainingJoin, IReplicaWeightSource>? weights = null)
    {
        var settings = shard.Replica!;
        IReplicaWeightSource? source = null;
        TrainableModel? model = null;
        try
        {
            var plan = ShardPlan.Replicas(join.Capacities, ReplicaSettings.Tag(join.Settings, join.Capacities));
            if (plan.Fingerprint != join.Fingerprint)
            {
                throw new TpException($"this node plans {plan.Fingerprint} where the head planned {join.Fingerprint}");
            }
            if (join.Node < 1 || join.Node >= plan.Nodes)
            {
                throw new TpException($"node {join.Node} of {plan.Nodes} replicas");
            }
            var o = JsonSerializer.Deserialize<TrainOptions>(settings.Options, Trainer.Json)
                    ?? throw new InvalidDataException("no training options in the join");
            List<TrainSequence>? data = null;
            if (settings.DataPath is { } path)
            {
                if (reader is null)
                {
                    throw new TpException("this node cannot read training data of its own (it was started without a data reader)");
                }
                data = reader(join.ContainerPath, path, o.SeqLen, settings.Eos);
                if (data.Count == 0)
                {
                    throw new TpException($"{path} gives no training sequences");
                }
            }
            source = weights?.Invoke(join) ?? new ContainerReplicaWeights(join.ContainerPath, join.Component);
            if (settings.LocalSteps > 0 && (shard.Nvfp4Native || shard.OptimizerState != StateFormat.F32))
            {
                throw new TpException("--nvfp4 native and a compact --optimizer-state are data-parallel in step mode only (--dp-sync step)");
            }
            // Native NVFP4 in step mode: the replica holds the codes its forward pass decodes and the gradients of the
            // units its share reaches. The head steps every unit (its residual and moments live there), so a replica
            // keeps no residual: built with none, which leaves the codes and the forward pass as they are.
            var native = shard.Nvfp4Native ? new Nvfp4NativeSettings(Nvfp4Residual.None, shard.Nvfp4Rounding) : null;
            if (shard.Stream is not null && settings.LocalSteps > 0)
            {
                throw new TpException("streamed replicas are data-parallel in step mode only (--dp-sync step)");
            }
            model = source.Build(backend, shard.Selection(), shard.MaxSeq, shard.Nvfp4Aware, native, streamed: shard.Stream is not null);
            model.RecomputeLayers = o.Recompute;
            join.Log?.Invoke($"dp: replica {join.Node}: {model.Parameters.TrainableElements:N0} of {model.Parameters.TotalElements:N0} weights " +
                             $"trained, {source.Describe()}, on {backend.Describe()}{(data is null ? "" : $", {data.Count} sequences of its own from {settings.DataPath}")}" +
                             (settings.LocalSteps > 0 ? $", {settings.LocalSteps} local steps a round with its own {o.Optimizer}" : "") +
                             (shard.Stream is { } st ? $", streamed (device {StreamOptions.Gb(st.DeviceBytes)}, host {StreamOptions.Gb(st.HostBytes)})" : ""));
            return new ReplicaWorker(source, backend, model, o, settings, join.Node, plan, data, join.Log, shard.Stream);
        }
        catch
        {
            model?.Dispose();
            source?.Dispose();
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
                _log?.Invoke($"dp: replica {_node}: the head is gone ({e.Message})");
                return;
            }
            var op = (ReplicaOp)request.Kind;
            if (broken is not null)
            {
                channel.Send((byte)ReplicaOp.Error, request.Kind, request.Sequence, ShardJson.Encode(new ErrorHeader { Message = broken }), default);
                continue;
            }
            byte[] header;
            float[] payload;
            try
            {
                (header, payload) = Handle(op, request);
            }
            catch (Exception e)
            {
                broken = $"replica {_node}: {op} failed: {e.GetType().Name}: {e.Message}";
                _log?.Invoke("dp: " + broken);
                channel.Send((byte)ReplicaOp.Error, request.Kind, request.Sequence, ShardJson.Encode(new ErrorHeader { Message = broken }), default);
                continue;
            }
            channel.Send((byte)ReplicaOp.Ok, request.Kind, request.Sequence, header, payload);
            if (op == ReplicaOp.Release)
            {
                return;
            }
        }
    }

    private (byte[] Header, float[] Payload) Handle(ReplicaOp op, TpTrainMessage request)
    {
        switch (op)
        {
            case ReplicaOp.Params:
                return (ShardJson.Encode(_trainable.Select(ReplicaParam.Of).ToList()), []);
            case ReplicaOp.SetWeights:
                SetWeights(ShardJson.Decode<RangeHeader>(request.Header), request.Payload);
                return ([], []);
            case ReplicaOp.Queue:
            {
                var h = ShardJson.Decode<ReplicaSequences>(request.Header);
                if (_data is not null)
                {
                    throw new InvalidOperationException("this replica reads its own data; it is not sent sequences");
                }
                if (h.Offset == 0)
                {
                    _share = new float[h.Total];
                }
                if (_share is null || h.Total != _share.Length || h.Offset != _shareFilled || h.Offset + request.Payload.Length > h.Total)
                {
                    throw new InvalidDataException($"step {h.Step}'s sequences arrived out of order (values {h.Offset} of {h.Total})");
                }
                request.Payload.CopyTo(_share.AsSpan(h.Offset));
                _shareFilled = h.Offset + request.Payload.Length;
                if (_shareFilled == h.Total)
                {
                    _queued.Enqueue((h.Step, ReplicaCodec.DecodeSequences(_share, h.Count)));
                    (_share, _shareFilled) = (null, 0);
                }
                return ([], []);
            }
            case ReplicaOp.Prepare:
                return (ShardJson.Encode(Prepare(ShardJson.Decode<PrepareHeader>(request.Header))), []);
            case ReplicaOp.Compute:
                return (ShardJson.Encode(Compute(ShardJson.Decode<ComputeHeader>(request.Header))), []);
            case ReplicaOp.GetGrads:
            {
                var h = ShardJson.Decode<RangeHeader>(request.Header);
                return ([], ReplicaCodec.Encode(Gather(h, "grad"), h.Bf16));
            }
            case ReplicaOp.GetValues:
                return ([], Gather(ShardJson.Decode<RangeHeader>(request.Header), "value"));
            case ReplicaOp.GetUnitGrads:
            {
                var h = ShardJson.Decode<UnitHeader>(request.Header);
                return ([], ReplicaCodec.Encode(UnitGrads(h), h.Bf16));
            }
            case ReplicaOp.SetCodes:
                SetCodes(ShardJson.Decode<UnitHeader>(request.Header), request.Payload);
                return ([], []);
            case ReplicaOp.GetParamGrads:
            {
                var h = ShardJson.Decode<ParamHeader>(request.Header);
                return ([], ReplicaCodec.Encode(ParamGrads(h), h.Bf16));
            }
            case ReplicaOp.SetWeightPart:
                SetWeightPart(ShardJson.Decode<ParamHeader>(request.Header), request.Payload.ToArray());
                return ([], []);
            case ReplicaOp.GetCodes:
            {
                var h = ShardJson.Decode<UnitHeader>(request.Header);
                var codes = PackedBytes.Download(UnitOf(h).Codes, UnitOf(h).CodeBytes);
                CheckRange(h, codes.LongLength);
                return ([], ReplicaCodec.EncodeBytes(codes.AsSpan((int)h.Offset, h.Count)));
            }
            case ReplicaOp.Round:
                return (ShardJson.Encode(Round(ShardJson.Decode<RoundHeader>(request.Header))), []);
            case ReplicaOp.GetDelta:
            {
                var h = ShardJson.Decode<RangeHeader>(request.Header);
                return ([], ReplicaCodec.Encode(Gather(h, "delta"), h.Bf16));
            }
            case ReplicaOp.GetState:
                return GetState(ShardJson.Decode<StateHeader>(request.Header));
            case ReplicaOp.SetState:
                SetState(ShardJson.Decode<StateHeader>(request.Header), request.Payload);
                return ([], []);
            case ReplicaOp.SetCursor:
            {
                var c = ShardJson.Decode<DataParallelCursor>(request.Header);
                (_epoch, _cursor) = (c.Epoch, c.Cursor);
                if (_queued.Count > 0)
                {
                    throw new InvalidOperationException("a cursor set while prepared shares wait");
                }
                return ([], []);
            }
            case ReplicaOp.Release:
                return ([], []);
            default:
                throw new InvalidDataException($"request {(byte)op}");
        }
    }

    // ── weights in, gradients and deltas out ─────────────────────────────

    /// <summary>A range of the flat masters: each piece staged on the host until its weight is whole, then uploaded and
    /// rounded (NVFP4-aware: the head's master decides the codes, rounded as the head rounds it). Under local SGD the
    /// values are also the base.</summary>
    private void SetWeights(RangeHeader h, float[] payload)
    {
        if (h.Bf16 || payload.Length != h.Count)
        {
            throw new InvalidDataException($"weights come as f32: {payload.Length} values for a range of {h.Count}");
        }
        _read = null;
        foreach (var (index, offset, at, count) in _flat.Pieces(h.Offset, h.Count))
        {
            long length = _flat.Length(index);
            if (!_staged.TryGetValue(index, out var staged))
            {
                staged = (new float[length], 0);
            }
            payload.AsSpan(at, count).CopyTo(staged.Values.AsSpan((int)offset, count));
            staged.Filled += count;
            if (staged.Filled < length)
            {
                _staged[index] = staged;
                continue;
            }
            _staged.Remove(index);
            var p = _trainable[index];
            _b.Upload(p.Updated, staged.Values);
            p.Round(_b);
            if (_base is not null)
            {
                // An NVFP4-aware master as rounding left it (clamped to its blocks' range): the head's base is the same.
                _base[index] = p.Master is null ? staged.Values : p.Updated.ToArray();
            }
        }
    }

    /// <summary>A range of the flat gradients (<c>grad</c>) or deltas from the base (<c>delta</c>).</summary>
    private float[] Gather(RangeHeader h, string what)
    {
        if (what == "delta" && _base is null)
        {
            throw new InvalidOperationException("a delta is asked of a replica that is not taking local steps");
        }
        var result = new float[h.Count];
        foreach (var (index, offset, at, count) in _flat.Pieces(h.Offset, h.Count))
        {
            if (_read is not { } cached || cached.Index != index || cached.What != what)
            {
                var p = _trainable[index];
                _read = (index, what, what switch { "grad" => p.Grad!.ToArray(), "value" => p.Value.ToArray(), _ => p.Updated.ToArray() });
            }
            var values = _read.Value.Values.AsSpan((int)offset, count);
            if (what != "delta")
            {
                values.CopyTo(result.AsSpan(at, count));
                continue;
            }
            var b = (_base![index] ?? throw new InvalidOperationException($"no base of '{_trainable[index].Key}' was sent")).AsSpan((int)offset, count);
            for (int i = 0; i < count; i++)
            {
                result[at + i] = values[i] - b[i];
            }
        }
        return result;
    }

    // ── native NVFP4 units: gradients out, codes in ───────────────────────

    private Nvfp4Unit UnitOf(UnitHeader h)
    {
        if (h.Index < 0 || h.Index >= _trainable.Count || _trainable[h.Index].Native is not { } native || h.Unit < 0 || h.Unit >= native.Units.Count)
        {
            throw new InvalidDataException($"unit {h.Unit} of trained weight {h.Index}: no such native NVFP4 unit");
        }
        return native.Units[h.Unit];
    }

    private static void CheckRange(UnitHeader h, long length)
    {
        if (h.Offset < 0 || h.Count < 0 || h.Offset + h.Count > length)
        {
            throw new InvalidDataException($"[{h.Offset}, {h.Offset + h.Count}) of a unit's {length}");
        }
    }

    /// <summary>A range of a reached unit's gradient (the host copy kept while the head reads the unit's ranges).</summary>
    private float[] UnitGrads(UnitHeader h)
    {
        var unit = UnitOf(h);
        if (_unitRead is not { } cached || cached.Index != h.Index || cached.Unit != h.Unit)
        {
            var grad = unit.Grad ?? throw new InvalidOperationException($"unit {h.Unit} of '{_trainable[h.Index].Key}' was not reached by this replica's share");
            _unitRead = (h.Index, h.Unit, grad.ToArray());
        }
        CheckRange(h, unit.Elements);
        return _unitRead.Value.Values.AsSpan((int)h.Offset, h.Count).ToArray();
    }

    // ── streamed replicas: gradients out, weights in ─────────────────────

    private ParameterStream Streamed => _stream ?? throw new InvalidOperationException("this replica does not stream");

    private Parameter ParamOf(ParamHeader h, long length)
    {
        if (h.Index < 0 || h.Index >= _trainable.Count)
        {
            throw new InvalidDataException($"trained weight {h.Index} of {_trainable.Count}");
        }
        if (h.Offset < 0 || h.Count < 0 || h.Offset + h.Count > length)
        {
            throw new InvalidDataException($"[{h.Offset}, {h.Offset + h.Count}) of '{_trainable[h.Index].Key}''s {length}");
        }
        return _trainable[h.Index];
    }

    /// <summary>A range of a weight's gradient (the host copy kept while the head reads the weight's ranges).</summary>
    private float[] ParamGrads(ParamHeader h)
    {
        var stream = Streamed;
        if (h.Index < 0 || h.Index >= _trainable.Count)
        {
            throw new InvalidDataException($"trained weight {h.Index} of {_trainable.Count}");
        }
        if (_paramRead is not { } cached || cached.Index != h.Index)
        {
            var p = _trainable[h.Index];
            if (!stream.HasGradient(p))
            {
                throw new InvalidOperationException($"'{p.Key}' was not reached by this replica's share");
            }
            _paramRead = (h.Index, stream.ReadGradient(p));
        }
        ParamOf(h, _paramRead.Value.Values.LongLength);
        return _paramRead.Value.Values.AsSpan((int)h.Offset, h.Count).ToArray();
    }

    /// <summary>A range of a weight's new weight part, staged until whole, then given to the stream.</summary>
    private void SetWeightPart(ParamHeader h, float[] payload)
    {
        var stream = Streamed;
        if (h.Index < 0 || h.Index >= _trainable.Count)
        {
            throw new InvalidDataException($"trained weight {h.Index} of {_trainable.Count}");
        }
        var p = ParamOf(h, stream.WeightLength(_trainable[h.Index]));
        if (payload.Length != h.Count)
        {
            throw new InvalidDataException($"{payload.Length} values for a range of {h.Count}");
        }
        if (!_partStaged.TryGetValue(h.Index, out var staged))
        {
            staged = (new float[checked((int)stream.WeightLength(p))], 0);
        }
        payload.CopyTo(staged.Values.AsSpan(checked((int)h.Offset)));
        staged.Filled += h.Count;
        if (staged.Filled < staged.Values.LongLength)
        {
            _partStaged[h.Index] = staged;
            return;
        }
        _partStaged.Remove(h.Index);
        stream.WriteWeight(p, staged.Values);
    }

    /// <summary>A range of a unit's codes, staged until the unit is whole, then uploaded.</summary>
    private void SetCodes(UnitHeader h, float[] payload)
    {
        var unit = UnitOf(h);
        CheckRange(h, unit.CodeBytes);
        var key = (h.Index, h.Unit);
        if (!_codesStaged.TryGetValue(key, out var staged))
        {
            staged = (new byte[unit.CodeBytes], 0);
        }
        ReplicaCodec.DecodeBytes(payload, h.Count).CopyTo(staged.Bytes.AsSpan((int)h.Offset));
        staged.Filled += h.Count;
        if (staged.Filled < unit.CodeBytes)
        {
            _codesStaged[key] = staged;
            return;
        }
        _codesStaged.Remove(key);
        PackedBytes.Upload(unit.Codes, staged.Bytes);
    }

    // ── a step's share ───────────────────────────────────────────────────

    /// <summary>With its own data: each step's count of sequences taken (its own per-epoch shuffle) and queued.</summary>
    private PrepareReply Prepare(PrepareHeader h)
    {
        var data = _data ?? throw new InvalidOperationException("this replica is sent its sequences; it reads none of its own");
        var targets = new int[h.Counts.Length];
        for (int s = 0; s < h.Counts.Length; s++)
        {
            var share = new List<TrainSequence>(h.Counts[s]);
            while (share.Count < h.Counts[s])
            {
                if (_orderEpoch != _epoch)
                {
                    _order = Trainer.EpochOrder(data.Count, _settings.Seed, _epoch, null);
                    _orderEpoch = _epoch;
                }
                if (_cursor >= _order!.Length)
                {
                    _epoch++;
                    _cursor = 0;
                    continue;
                }
                share.Add(data[_order[_cursor++]]);
            }
            targets[s] = share.Sum(x => DataParallelAllocation.TargetsOf(x, _o.SeqLen));
            _queued.Enqueue((h.FirstStep + s, share));
        }
        return new PrepareReply { Targets = targets, Epoch = _epoch, Cursor = _cursor };
    }

    /// <summary>The queued share's gradients, every weight's zeroed first, each micro-batch at the head's weight a target.</summary>
    private ComputeReply Compute(ComputeHeader h)
    {
        var (step, share) = _queued.Count > 0 ? _queued.Dequeue() : throw new InvalidOperationException("a compute with no share queued");
        if (step != h.Step)
        {
            throw new InvalidOperationException($"step {h.Step}'s compute found step {step}'s share");
        }
        var clock = Stopwatch.StartNew();
        float weight = BitConverter.Int32BitsToSingle(h.Weight);
        var batches = DataParallelAllocation.Batches(share, _o.Batch, _o.SeqLen);
        _read = null;
        _unitRead = null;
        _paramRead = null;
        _model.ResetPolicyLogRatios();
        if (_stream is { } stream)
        {
            // The last step's gradients (read by the head) back to zero, then this share's.
            stream.DropStep();
            stream.BeginStep(h.Step, batches.Count, 0);
        }
        else
        {
            _model.Parameters.ZeroGrads();
        }
        double loss = 0;
        foreach (var batch in batches)
        {
            loss += _model.Step(batch, weight, backward: true);
        }
        _b.Synchronize();
        if (_stream is { } streamed)
        {
            var traffic = streamed.ResetTraffic();
            return new ComputeReply
            {
                DiskRead = traffic.DiskRead, DiskWrite = traffic.DiskWrite,
                Loss = BitConverter.DoubleToInt64Bits(loss), Targets = batches.Sum(b => b.TargetCount), Sequences = share.Count,
                Seconds = clock.Elapsed.TotalSeconds,
                Touched = Enumerable.Range(0, _trainable.Count).Where(i => streamed.HasGradient(_trainable[i])).ToArray(),
            };
        }
        List<int>? reached = null;
        for (int i = 0; i < _trainable.Count; i++)
        {
            if (_trainable[i].Native is { } native)
            {
                reached ??= [];
                for (int u = 0; u < native.Units.Count; u++)
                {
                    if (native.Units[u].Grad is not null)
                    {
                        reached.AddRange([i, u]);
                    }
                }
            }
        }
        return new ComputeReply
        {
            Loss = BitConverter.DoubleToInt64Bits(loss), Targets = batches.Sum(b => b.TargetCount), Sequences = share.Count,
            Seconds = clock.Elapsed.TotalSeconds, Reached = reached?.ToArray(),
        };
    }

    /// <summary>Local SGD: the queued steps, each a whole optimiser step on this replica's share alone.</summary>
    private RoundReply Round(RoundHeader h)
    {
        var inner = _inner ?? throw new InvalidOperationException("a round asked of a replica in step mode");
        var clock = Stopwatch.StartNew();
        var reply = new RoundReply
        {
            Losses = new long[h.Steps], Targets = new int[h.Steps], Sequences = new int[h.Steps], Norms = new long[h.Steps],
            Rates = new long[h.Steps], Skips = new string?[h.Steps],
        };
        _read = null;
        for (int j = 0; j < h.Steps; j++)
        {
            var (step, share) = _queued.Count > 0 ? _queued.Dequeue() : throw new InvalidOperationException($"round step {j + 1} of {h.Steps}: no share queued");
            if (step != h.FirstStep + j)
            {
                throw new InvalidOperationException($"step {h.FirstStep + j} found step {step}'s share");
            }
            var outcome = inner.ReplicaStep(step, DataParallelAllocation.Batches(share, _o.Batch, _o.SeqLen), _parts!);
            reply.Losses[j] = BitConverter.DoubleToInt64Bits(outcome.Loss);
            reply.Targets[j] = outcome.Targets;
            reply.Sequences[j] = share.Count;
            reply.Norms[j] = BitConverter.DoubleToInt64Bits(outcome.Norm);
            reply.Rates[j] = BitConverter.DoubleToInt64Bits(outcome.Lr);
            reply.Skips[j] = outcome.Skip;
        }
        reply.Seconds = clock.Elapsed.TotalSeconds;
        return reply;
    }

    // ── the optimiser's state (local SGD's checkpoints) ──────────────────

    private (byte[], float[]) GetState(StateHeader h)
    {
        if (_inner is null)
        {
            throw new InvalidOperationException("a replica in step mode keeps no optimiser state");
        }
        if (h.Offset == 0)
        {
            _stateOut = StateBytes();
        }
        var bytes = _stateOut ?? throw new InvalidOperationException("the state was not asked for from its start");
        if (h.Offset < 0 || h.Count < 0 || h.Offset + h.Count > bytes.Length)
        {
            throw new InvalidDataException($"state bytes [{h.Offset}, {h.Offset + h.Count}) of {bytes.Length}");
        }
        var header = new StateHeader { Offset = h.Offset, Count = h.Count, Total = bytes.Length, SoapSteps = _innerState!.SoapSteps };
        return (ShardJson.Encode(header), ReplicaCodec.EncodeBytes(bytes.AsSpan((int)h.Offset, h.Count)));
    }

    /// <summary>The optimizer file this replica's state makes (as one node's checkpoint writes it); empty when the
    /// optimiser keeps none.</summary>
    private byte[] StateBytes()
    {
        if (Trainer.OptimizerEntries(_o.Optimizer, _trainable) is not { } entries)
        {
            return [];
        }
        string temp = Path.Combine(Path.GetTempPath(), $"amql-replica-{Environment.ProcessId}-{_node}-{Guid.NewGuid():N}.safetensors");
        try
        {
            TensorFileWriter.Write(temp, entries.Entries, new Dictionary<string, string> { ["format"] = entries.Format });
            return File.ReadAllBytes(temp);
        }
        finally
        {
            File.Delete(temp);
        }
    }

    private void SetState(StateHeader h, float[] payload)
    {
        if (_inner is null)
        {
            throw new InvalidOperationException("a replica in step mode keeps no optimiser state");
        }
        if (h.Offset == 0)
        {
            _stateIn = new byte[h.Total];
        }
        var bytes = _stateIn ?? throw new InvalidOperationException("the state was not sent from its start");
        if (h.Total != bytes.Length || h.Offset < 0 || h.Offset + h.Count > bytes.Length)
        {
            throw new InvalidDataException($"state bytes [{h.Offset}, {h.Offset + h.Count}) of {h.Total}");
        }
        ReplicaCodec.DecodeBytes(payload, h.Count).CopyTo(bytes.AsSpan((int)h.Offset));
        if (h.Offset + h.Count < bytes.Length)
        {
            return;
        }
        _stateIn = null;
        _innerState!.SoapSteps = h.SoapSteps;
        if (bytes.Length == 0)
        {
            return;
        }
        string temp = Path.Combine(Path.GetTempPath(), $"amql-replica-{Environment.ProcessId}-{_node}-{Guid.NewGuid():N}.safetensors");
        try
        {
            File.WriteAllBytes(temp, bytes);
            Trainer.RestoreOptimizer(_model, temp);
        }
        finally
        {
            File.Delete(temp);
        }
    }

    public void Dispose()
    {
        _parts?.Dispose();
        _stream?.Dispose();
        if (_spill is not null && Directory.Exists(_spill))
        {
            Directory.Delete(_spill, recursive: true);
        }
        _model.Dispose();
        _source.Dispose();
        _b.Dispose();
    }
}
