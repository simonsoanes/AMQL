using Amql.Cluster.Transport;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>How a coordinator forms a training run across nodes.</summary>
public sealed class TrainClusterOptions
{
    public string Component { get; init; } = "target";

    /// <summary>What the coordinator gives the run; null is its device's free memory (the
    /// host's available memory for the managed backend) less <see cref="ReserveBytes"/>.</summary>
    public long? CoordinatorCapacityBytes { get; init; }

    public long ReserveBytes { get; init; } = 3L << 29;

    /// <summary>Rows of the largest forward pass (sequences × length); sizes the channels.</summary>
    public required int MaxRows { get; init; }

    public LinkOptions? Link { get; init; }

    /// <summary>A resumed run's plan (its checkpoint's shard-plan.json): the run is planned on
    /// its capacities, not the ones measured now, and refused unless it has as many nodes and
    /// each offers at least what the plan gives it.</summary>
    public ShardPlan? ResumePlan { get; init; }

    /// <summary>How long the coordinator waits for one worker's answer.</summary>
    public TimeSpan ReplyTimeout { get; init; } = TimeSpan.FromMinutes(10);

    /// <summary>How long a worker waits for the coordinator's next request before it leaves.</summary>
    public TimeSpan WorkerIdle { get; init; } = TimeSpan.FromMinutes(30);

    public TimeSpan ConnectTimeout { get; init; } = TimeSpan.FromSeconds(30);

    public Action<string>? Log { get; init; }

    /// <summary>NVFP4 weights train against their own codes on every node (TrainOptions.Nvfp4Aware).</summary>
    public bool Nvfp4Aware { get; init; }

    /// <summary>NVFP4 weights held and trained as their codes on every node (TrainOptions.Nvfp4Native), with these
    /// settings; null when not native.</summary>
    public Nvfp4NativeSettings? Nvfp4Native { get; init; }

    /// <summary>AdamW's moments on every node (TrainOptions.OptimizerState).</summary>
    public StateFormat OptimizerState { get; init; }
}

/// <summary>
/// The coordinator of a tensor-parallel training run (docs/tensor-parallel.md, "Training";
/// docs/tensor-parallel-training-review.md): its own shard of the model (<see cref="Model"/>,
/// node 0), a channel to every worker, and what a step, a checkpoint and an export need
/// from all of them. <see cref="Trainer"/> drives it through the model it is given.
/// <para>Weights held whole by more than one node (a divided attention's per-head q/k norm
/// weights) are <em>replicated</em>: before the norm their gradients are summed over the
/// holders into the lowest-numbered holder (the owner) and zeroed on the others, so the norm
/// counts each once; after the step the owner's value and moments are copied to the others,
/// so the copies stay identical whatever backend each holder runs.</para>
/// </summary>
public sealed partial class TrainCluster : IShardExchange, IDisposable
{
    private sealed class Peer
    {
        public required int Node { get; init; }
        public required TpTrainingLink Link { get; init; }
        public required TpTrainChannel Channel { get; init; }
        public List<ShardParam> Params { get; set; } = [];

        /// <summary>A request is out and its answer not yet read.</summary>
        public bool Outstanding { get; set; }

        /// <summary>The outstanding request's kind and sequence number (the answer must echo both).</summary>
        public ShardOp PendingOp { get; set; }
        public long PendingSequence { get; set; }

        /// <summary>The last sequence number sent to this worker.</summary>
        public long Sequence { get; set; }
    }

    private readonly Vindex3Container _container;
    private readonly OperandStore _store;
    private readonly Peer[] _peers;   // nodes 1.., in order
    private readonly int _hidden;
    private Exception? _fault;
    private bool _disposed;

    // key → (node, parameter) of every holder, node order.
    private Dictionary<string, List<(int Node, ShardParam Param)>> _holders = new(StringComparer.Ordinal);

    private TrainCluster(Vindex3Container container, OperandStore store, ComponentOpPlan full, ShardPlan plan, Peer[] peers)
    {
        _container = container;
        _store = store;
        FullPlan = full;
        Plan = plan;
        _peers = peers;
        _hidden = full.HiddenSize;
    }

    /// <summary>The coordinator's shard (node 0); the model to train and evaluate.</summary>
    public TrainableModel Model { get; private set; } = null!;

    public ComponentOpPlan FullPlan { get; }
    public ShardPlan Plan { get; }
    public OperandStore Store => _store;
    public int Nodes => Plan.Nodes;

    /// <summary>Set once a node has failed; every later request throws it.</summary>
    public Exception? Fault => _fault;

    /// <summary>For status lines: each worker's address, host name and link.</summary>
    public IReadOnlyList<string> Describe() => _peers.Select(p => $"node {p.Node} {p.Link.Address} ({p.Link.Name}, {p.Link.Description})").ToList();

    /// <summary>AdamW's moments on every node (<see cref="TrainClusterOptions.OptimizerState"/>).</summary>
    public StateFormat StateFormat { get; private init; }

    /// <summary>What native NVFP4 weights keep of their rounding error (None when not native).</summary>
    public Nvfp4Residual ResidualKind { get; private init; }

    /// <summary>Weights held whole by more than one node, and the node that owns each.</summary>
    public IReadOnlyDictionary<string, int> Replicated { get; private set; } = new Dictionary<string, int>();

    // ── forming ─────────────────────────────────────────────────────────

    /// <summary>Connects and plans without loading anything (<c>--tp-plan</c>).</summary>
    public static async Task<ShardPlan> PlanAsync(string containerPath, IBackend backend, TrainSelection selection, TrainClusterOptions options,
        IReadOnlyList<TpPeer> peers, string key, CancellationToken ct = default)
    {
        using var container = Vindex3Container.Open(containerPath);
        using var store = container.CreateOperandStore();
        var full = Planner.Plan(container, options.Component, store);
        var links = await TpCluster.ConnectForTrainingAsync(containerPath, TpOptions(options), peers, key, ct).ConfigureAwait(false);
        try
        {
            return TrainShard.Plan(full, store, selection, ResumeCapacities(options.ResumePlan, Capacities(backend, options, links)));
        }
        finally
        {
            foreach (var l in links)
            {
                await l.DisposeAsync().ConfigureAwait(false);
            }
        }
    }

    /// <summary>
    /// Forms a training run of the model in <paramref name="containerPath"/> over this process
    /// (node 0, on <paramref name="backend"/>) and <paramref name="peers"/>: connects and
    /// authenticates them, plans with training costs, has each load its shard (each on the
    /// backend it chooses), loads the coordinator's, and checks that the nodes' weights fit
    /// together (every divided weight's slices tile it exactly; a weight held whole on several
    /// nodes is replicated).
    /// </summary>
    public static async Task<TrainCluster> FormAsync(string containerPath, IBackend backend, TrainSelection selection, int maxSeq,
        TrainClusterOptions options, IReadOnlyList<TpPeer> peers, string key, CancellationToken ct = default)
    {
        if (peers.Count == 0)
        {
            throw new ArgumentException("a training cluster needs at least one worker", nameof(peers));
        }
        var container = Vindex3Container.Open(containerPath);
        OperandStore? store = null;
        IReadOnlyList<TpTrainingLink> links = [];
        var channels = new List<TpTrainChannel>();
        TrainCluster? cluster = null;
        try
        {
            store = container.CreateOperandStore();
            var full = Planner.Plan(container, options.Component, store);
            if (TrainShard.Refusal(full) is { } why)
            {
                throw new UnsupportedOperatorException("tensor-parallel training: " + why);
            }
            links = await TpCluster.ConnectForTrainingAsync(containerPath, TpOptions(options), peers, key, ct).ConfigureAwait(false);
            var plan = TrainShard.Plan(full, store, selection, ResumeCapacities(options.ResumePlan, Capacities(backend, options, links)));
            if (options.ResumePlan is { } resumed && plan.Fingerprint != resumed.Fingerprint)
            {
                throw new TpException($"on the checkpoint's capacities these nodes plan {plan.Fingerprint}, not the checkpoint's {resumed.Fingerprint}: " +
                                      "a different container, selection of weights or AMQL version");
            }
            options.Log?.Invoke(plan.Describe());
            var settings = System.Text.Json.JsonSerializer.Serialize(new TrainShardSettings
            {
                TrainPatterns = selection.Include.Select(r => r.ToString()).ToList(),
                FreezePatterns = selection.Exclude.Select(r => r.ToString()).ToList(),
                MaxSeq = maxSeq,
                Nvfp4Aware = options.Nvfp4Aware,
                Nvfp4Native = options.Nvfp4Native is not null,
                Nvfp4Residual = options.Nvfp4Native?.Residual ?? Nvfp4Residual.None,
                Nvfp4Rounding = options.Nvfp4Native?.Rounding ?? Nvfp4Rounding.Stochastic,
                OptimizerState = options.OptimizerState,
            });
            long messageBytes = Math.Max(16L << 20, TpTrainChannel.MessageBytes(4096, 2L * options.MaxRows * full.HiddenSize));
            var id = Guid.NewGuid();
            var joins = links.Select(l => l.JoinAsync(id, containerPath, options.Component, plan.Capacities, plan.Fingerprint, settings,
                messageBytes, options.ReplyTimeout, options.WorkerIdle, ct)).ToArray();
            try
            {
                await Task.WhenAll(joins).ConfigureAwait(false);
            }
            finally
            {
                channels.AddRange(joins.Where(j => j.IsCompletedSuccessfully).Select(j => j.Result));
            }
            var peerList = links.Select((l, i) => new Peer { Node = l.Node, Link = l, Channel = joins[i].Result }).ToArray();
            cluster = new TrainCluster(container, store, full, plan, peerList)
            {
                StateFormat = options.OptimizerState,
                ResidualKind = options.Nvfp4Native?.Residual ?? Nvfp4Residual.None,
            };
            cluster.Model = TrainableModel.ForNode(full, plan, 0, store, backend, selection, maxSeq, cluster, options.Nvfp4Aware, options.Nvfp4Native);
            cluster.Model.Shard.Cluster = cluster;
            cluster.Catalog();
            return cluster;
        }
        catch
        {
            if (cluster is not null)
            {
                cluster.Dispose();
            }
            else
            {
                foreach (var c in channels)
                {
                    c.Dispose();
                }
                foreach (var l in links)
                {
                    await l.DisposeAsync().ConfigureAwait(false);
                }
                store?.Dispose();
                container.Dispose();
            }
            throw;
        }
    }

    private static TpClusterOptions TpOptions(TrainClusterOptions o) => new()
    {
        Component = o.Component, Link = o.Link, ConnectTimeout = o.ConnectTimeout, Log = o.Log,
    };

    /// <summary>Bytes for a message: GB with two decimals, or MB (three significant digits) below 1 GB.</summary>
    public static string Gb(long bytes) => bytes >= 1_000_000_000
        ? (bytes / 1e9).ToString("F2", System.Globalization.CultureInfo.InvariantCulture) + " GB"
        : (bytes / 1e6).ToString("G3", System.Globalization.CultureInfo.InvariantCulture) + " MB";

    /// <summary>
    /// The capacities to plan on: what the nodes offer now, or for a resumed run the
    /// checkpoint's own (capacities measured at start differ from run to run, and a different
    /// plan could not take the checkpoint), after checking that there are as many nodes and
    /// that each offers at least what the checkpoint's plan gives it.
    /// </summary>
    internal static long[] ResumeCapacities(ShardPlan? resume, long[] offered)
    {
        if (resume is null)
        {
            return offered;
        }
        if (resume.Nodes != offered.Length)
        {
            throw new TpException($"the checkpoint was trained on {resume.Nodes} nodes (the coordinator and {resume.Nodes - 1} workers); " +
                                  $"this run has {offered.Length}. A resume needs the same number of nodes.");
        }
        for (int n = 0; n < offered.Length; n++)
        {
            if (offered[n] < resume.Bytes[n])
            {
                throw new TpException($"node {n} offers {Gb(offered[n])}, but the checkpoint's plan gives it {Gb(resume.Bytes[n])}: " +
                                      "free its device or give it more with --tp-capacity (the coordinator's first)");
            }
        }
        return [.. resume.Capacities];
    }

    private static long[] Capacities(IBackend backend, TrainClusterOptions options, IReadOnlyList<TpTrainingLink> links)
    {
        long coordinator = options.CoordinatorCapacityBytes ?? Math.Max(0, (backend.Kind == DeviceKind.Cuda
            ? GpuEngine.DeviceMemory().Free
            : GC.GetGCMemoryInfo().TotalAvailableMemoryBytes) - options.ReserveBytes);
        var capacities = new long[links.Count + 1];
        capacities[0] = coordinator;
        foreach (var l in links)
        {
            capacities[l.Node] = l.Capacity;
        }
        return capacities;
    }

    /// <summary>
    /// Every node's weights, checked to fit together: a weight's trained or frozen state the
    /// same on every holder; a divided weight's slices all on one axis, disjoint, covering it
    /// exactly; a weight held whole by several nodes is replicated, owned by the first.
    /// </summary>
    private void Catalog()
    {
        var holders = new Dictionary<string, List<(int, ShardParam)>>(StringComparer.Ordinal);
        void Add(int node, IEnumerable<ShardParam> ps)
        {
            foreach (var p in ps)
            {
                if (!holders.TryGetValue(p.Key, out var list))
                {
                    holders[p.Key] = list = [];
                }
                list.Add((node, p));
            }
        }
        Add(0, ShardWorker.Catalog(Model));
        foreach (var peer in _peers)
        {
            peer.Params = ShardJson.Decode<List<ShardParam>>(Request(peer, ShardOp.Params, [], []).Header);
            Add(peer.Node, peer.Params);
        }
        var replicated = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var (key, list) in holders)
        {
            if (list.Select(h => h.Item2.Trainable).Distinct().Count() > 1)
            {
                throw new TpException($"'{key}' is trained on some nodes and frozen on others");
            }
            var whole = list.Where(h => h.Item2.Slice is null).ToList();
            var sliced = list.Where(h => h.Item2.Slice is not null).ToList();
            if (whole.Count > 0 && sliced.Count > 0)
            {
                throw new TpException($"'{key}' is held whole on node {whole[0].Item1} and as a slice on node {sliced[0].Item1}");
            }
            if (whole.Count > 1)
            {
                var first = whole[0].Item2;
                if (whole.Any(h => h.Item2.Rows != first.Rows || h.Item2.Cols != first.Cols))
                {
                    throw new TpException($"'{key}' is held whole in different shapes");
                }
                replicated[key] = whole[0].Item1;
                continue;
            }
            if (sliced.Count == 0)
            {
                continue;
            }
            var shape = sliced[0].Item2.StoredShape;
            bool columns = sliced[0].Item2.Columns!.Value;
            if (sliced.Any(h => h.Item2.Columns != columns))
            {
                throw new TpException($"'{key}' is divided by rows on one node and by columns on another");
            }
            long axis = shape.Length == 1 ? shape[0] : columns ? shape[1] : shape[0];
            if (shape.Length == 1 && columns)
            {
                throw new TpException($"'{key}' is a vector divided by columns");
            }
            long next = 0;
            foreach (var (node, p) in sliced.OrderBy(h => h.Item2.Start))
            {
                if (p.Start != next)
                {
                    throw new TpException($"'{key}': node {node} holds [{p.Start}, {p.Start + p.Count}) where [{next}, …) was due");
                }
                next = p.Start + p.Count;
            }
            if (next != axis)
            {
                throw new TpException($"'{key}': the nodes' slices cover [0, {next}) of {axis}");
            }
        }
        _holders = holders.ToDictionary(kv => kv.Key, kv => kv.Value.OrderBy(h => h.Item1).ToList(), StringComparer.Ordinal);
        Replicated = replicated;
    }

    // ── requests ─────────────────────────────────────────────────────────

    private void ThrowIfFaulted()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_fault is { } f)
        {
            throw new TpException($"the training cluster has failed: {f.Message}", f);
        }
    }

    private Exception Failed(Peer peer, Exception e)
    {
        var failure = e as TpException ?? new TpException($"node {peer.Node} ({peer.Link.Address}): {e.Message}", e);
        _fault ??= failure;
        return failure;
    }

    /// <summary>Marks the cluster failed with <paramref name="cause"/> (the first cause is
    /// kept): every later call refuses. An exception between sending a request and reading
    /// its answer, or in the middle of a step, a checkpoint or an exchange, leaves the workers
    /// in a state the coordinator no longer knows, so nothing may use them afterwards.</summary>
    internal void Fail(Exception cause) => _fault ??= cause;

    /// <summary>Runs <paramref name="body"/> on a cluster that has not failed; any exception
    /// out of it fails the cluster (<see cref="Fail"/>).</summary>
    private T Guard<T>(Func<T> body)
    {
        ThrowIfFaulted();
        try
        {
            return body();
        }
        catch (Exception e)
        {
            Fail(e);
            throw;
        }
    }

    private void Guard(Action body) => Guard(() =>
    {
        body();
        return 0;
    });

    private void Post(Peer peer, ShardOp op, byte[] header, ReadOnlySpan<float> payload)
    {
        ThrowIfFaulted();
        if (peer.Outstanding)
        {
            // Replies are matched to requests by order: a second request before the first's
            // answer is read would misalign every later reply.
            throw Failed(peer, new TpException(
                $"a {op} to node {peer.Node} while its answer to {peer.PendingOp} #{peer.PendingSequence} is unread"));
        }
        try
        {
            long sequence = ++peer.Sequence;
            peer.Channel.Send((byte)op, 0, sequence, header, payload);
            (peer.Outstanding, peer.PendingOp, peer.PendingSequence) = (true, op, sequence);
            peer.Channel.PostReceive();
        }
        catch (Exception e)
        {
            throw Failed(peer, e);
        }
    }

    /// <summary>The answer to the request outstanding at <paramref name="peer"/>, which must
    /// be <paramref name="op"/>; refused (and the cluster failed) unless the reply echoes that
    /// request's kind and sequence number.</summary>
    private TpTrainMessage Answer(Peer peer, ShardOp op)
    {
        ThrowIfFaulted();
        if (!peer.Outstanding || peer.PendingOp != op)
        {
            throw Failed(peer, new TpException(peer.Outstanding
                ? $"the answer to {op} read from node {peer.Node}, whose outstanding request is {peer.PendingOp}"
                : $"the answer to {op} read from node {peer.Node}, which has no request outstanding"));
        }
        TpTrainMessage reply;
        try
        {
            reply = peer.Channel.Receive();
            peer.Outstanding = false;
        }
        catch (Exception e)
        {
            throw Failed(peer, e);
        }
        if (reply.Echo != (byte)op || reply.Sequence != peer.PendingSequence)
        {
            throw Failed(peer, new TpException(
                $"node {peer.Node} answered request #{reply.Sequence} ({(ShardOp)reply.Echo}) where #{peer.PendingSequence} ({op}) was due"));
        }
        if (reply.Kind == (byte)ShardOp.Error)
        {
            throw Failed(peer, new TpException($"node {peer.Node} ({peer.Link.Address}): {ShardJson.Decode<ErrorHeader>(reply.Header).Message}"));
        }
        if (reply.Kind != (byte)ShardOp.Ok)
        {
            throw Failed(peer, new TpException($"node {peer.Node} answered {op} with message {reply.Kind}"));
        }
        return reply;
    }

    private TpTrainMessage Request(Peer peer, ShardOp op, byte[] header, ReadOnlySpan<float> payload)
    {
        Post(peer, op, header, payload);
        return Answer(peer, op);
    }

    private void RequestAll(ShardOp op, byte[] header)
    {
        foreach (var peer in _peers)
        {
            Post(peer, op, header, []);
        }
        foreach (var peer in _peers)
        {
            Answer(peer, op);
        }
    }

    private Peer PeerOf(int node) => node >= 1 && node <= _peers.Length ? _peers[node - 1] : throw new ArgumentOutOfRangeException(nameof(node));

    // ── the exchange (TrainableModel.Shard.cs) ──────────────────────────

    IDisposable IShardExchange.BeginPass() => Guard<IDisposable>(() =>
    {
        RequestAll(ShardOp.BeginPass, []);
        return new PassEnd(this);
    });

    void IShardExchange.Fail(Exception cause) => Fail(cause);

    private sealed class PassEnd(TrainCluster cluster) : IDisposable
    {
        private bool _done;

        public void Dispose()
        {
            if (_done)
            {
                return;
            }
            _done = true;
            // A failed cluster has already reported its failure; the pass ends with it.
            if (cluster._fault is null && !cluster._disposed && !cluster._peers.Any(p => p.Outstanding))
            {
                cluster.RequestAll(ShardOp.EndPass, []);
            }
        }
    }

    IPendingExchange? IShardExchange.Begin(Tape tape, int layer, bool ffn, Var[] inputs, int batch, int seq) =>
        Guard(() => BeginExchange(tape, layer, ffn, inputs, batch, seq));

    private Pending? BeginExchange(Tape tape, int layer, bool ffn, Var[] inputs, int batch, int seq)
    {
        var holders = Plan.Holders(layer, ffn).Select(PeerOf).ToArray();
        if (holders.Length == 0)
        {
            return null;
        }
        int rows = inputs[0].Rows;
        if (inputs.Any(i => i.Rows != rows || i.Cols != _hidden) || rows != batch * seq)
        {
            throw new ArgumentException($"layer {layer}'s inputs are not {batch}x{seq} rows of {_hidden}");
        }
        var payload = new float[(long)inputs.Length * rows * _hidden];
        for (int i = 0; i < inputs.Length; i++)
        {
            inputs[i].Value.ToArray().CopyTo(payload, (long)i * rows * _hidden);
        }
        var wants = inputs.Select(i => tape.Recording && i.RequiresGrad).ToArray();
        var header = ShardJson.Encode(new ForwardHeader
        {
            Layer = layer, Ffn = ffn, Batch = batch, Seq = seq, Rows = rows, Cols = _hidden, Record = tape.Recording, Wants = wants,
        });
        foreach (var peer in holders)
        {
            Post(peer, ShardOp.Forward, header, payload);
        }
        return new Pending(this, holders, layer, ffn, inputs, wants, rows);
    }

    /// <summary>One operator's exchange between sending its input and reading the partials.</summary>
    private sealed class Pending(TrainCluster cluster, Peer[] holders, int layer, bool ffn, Var[] inputs, bool[] wants, int rows) : IPendingExchange
    {
        public Var End(Tape tape) => cluster.Guard(() => EndCore(tape));

        private Var EndCore(Tape tape)
        {
            var b = tape.Backend;
            int hidden = cluster._hidden;
            long n = (long)rows * hidden;
            float[]? sum = null;
            var needs = new bool[holders.Length];
            for (int k = 0; k < holders.Length; k++)
            {
                var reply = cluster.Answer(holders[k], ShardOp.Forward);
                needs[k] = ShardJson.Decode<ForwardReply>(reply.Header).Needs;
                if (reply.Payload.LongLength != n)
                {
                    throw cluster.Failed(holders[k], new TpException($"node {holders[k].Node} sent {reply.Payload.Length} values for layer {layer}'s partial of {n}"));
                }
                if (needs[k] && !tape.Recording)
                {
                    throw cluster.Failed(holders[k], new TpException($"node {holders[k].Node} kept a tape for a pass that does not record"));
                }
                if (sum is null)
                {
                    sum = reply.Payload;
                }
                else
                {
                    var p = reply.Payload;
                    for (long i = 0; i < n; i++)
                    {
                        sum[i] += p[i];
                    }
                }
            }
            var value = b.Alloc(rows, hidden);
            b.Upload(value, sum);
            var y = tape.Output(value, needs.Any(x => x));
            var recorded = holders.Where((_, k) => needs[k]).ToArray();
            tape.Record(y, () => cluster.Guard(() => Backward(tape, y, recorded)));
            return y;
        }

        /// <summary>The output's gradient to every holder that recorded; Σ of their input
        /// gradients (node order) added into each input the coordinator wants one for.</summary>
        private void Backward(Tape tape, Var y, Peer[] recorded)
        {
            var b = tape.Backend;
            var dy = y.Grad!.ToArray();
            var header = ShardJson.Encode(new OperatorHeader { Layer = layer, Ffn = ffn });
            foreach (var peer in recorded)
            {
                cluster.Post(peer, ShardOp.Backward, header, dy);
            }
            int wanted = wants.Count(w => w);
            long n = (long)rows * cluster._hidden;
            float[]? sum = null;
            foreach (var peer in recorded)
            {
                var reply = cluster.Answer(peer, ShardOp.Backward);
                if (reply.Payload.LongLength != wanted * n)
                {
                    throw cluster.Failed(peer, new TpException($"node {peer.Node} sent {reply.Payload.Length} input gradient values for layer {layer}, not {wanted * n}"));
                }
                if (sum is null)
                {
                    sum = reply.Payload;
                }
                else
                {
                    var p = reply.Payload;
                    for (long i = 0; i < p.LongLength; i++)
                    {
                        sum[i] += p[i];
                    }
                }
            }
            if (sum is null || wanted == 0)
            {
                return;
            }
            int at = 0;
            for (int i = 0; i < inputs.Length; i++)
            {
                if (!wants[i])
                {
                    continue;
                }
                using var g = b.Alloc(rows, cluster._hidden);
                b.Upload(g, sum.AsSpan((int)(at * n), (int)n));
                b.Axpby(1f, g, 1f, tape.GradOf(inputs[i]));
                at++;
            }
        }
    }

    // ── a step (Trainer.Run) ─────────────────────────────────────────────

    /// <summary>Zeroes every worker's gradients (the coordinator zeroes its own).</summary>
    public void ZeroGrads() => Guard(() => RequestAll(ShardOp.ZeroGrads, []));

    /// <summary>Records, replays or stops recording the discrete choices on every node
    /// (the coordinator's model too), for finite-difference checks.</summary>
    public void Choices(string mode) => Guard(() =>
    {
        Model.Choices = mode switch
        {
            "off" => null,
            "record" => new TrainableModel.ChoiceLog(),
            "replay" => Model.Choices is { } log ? Replayed(log) : throw new InvalidOperationException("replay with nothing recorded"),
            _ => throw new ArgumentException($"choices '{mode}'"),
        };
        RequestAll(ShardOp.Choices, ShardJson.Encode(new ChoicesHeader { Mode = mode }));

        static TrainableModel.ChoiceLog Replayed(TrainableModel.ChoiceLog log)
        {
            log.Replay = true;
            return log;
        }
    });

    /// <summary>
    /// Every replicated weight's gradient summed over its holders (node order, f32) into its
    /// owner, the other holders' gradients set to zero: the owner then holds the gradient
    /// single-node training computes (up to the order of the sum). Moving rather than copying
    /// makes a second call, or more micro-batches added before one, still count every
    /// contribution exactly once.
    /// </summary>
    public void ReduceReplicated() => Guard(() =>
    {
        foreach (var key in Replicated.Keys.OrderBy(k => k, StringComparer.Ordinal))
        {
            var list = _holders[key];
            if (!list[0].Param.Trainable)
            {
                continue;
            }
            float[]? sum = null;
            foreach (var (node, _) in list)
            {
                var g = Read(node, key, "grad");
                if (sum is null)
                {
                    sum = g;
                }
                else
                {
                    for (int i = 0; i < g.Length; i++)
                    {
                        sum[i] += g[i];
                    }
                }
            }
            Write(list[0].Node, key, "grad", sum!);
            foreach (var (node, _) in list.Skip(1))
            {
                Write(node, key, "grad", new float[sum!.Length]);
            }
        }
    });

    // ── one weight on one node ───────────────────────────────────────────

    /// <summary>The nodes holding <paramref name="key"/> and what each holds.</summary>
    public IReadOnlyList<(int Node, ShardParam Param)> Holders(string key) =>
        _holders.TryGetValue(key, out var list) ? list : [];

    /// <summary>Every weight key of the run, ordinal order.</summary>
    public IEnumerable<string> Keys => _holders.Keys.OrderBy(k => k, StringComparer.Ordinal);

    /// <summary>A weight's <paramref name="what"/> (value, grad, m, v) as node <paramref name="node"/> holds it.</summary>
    public float[] Read(int node, string key, string what) => Guard(() => ReadCore(node, key, what));

    private float[] ReadCore(int node, string key, string what)
    {
        if (node == 0)
        {
            return ShardWorker.ReadValues(Model, key, what);
        }
        var peer = PeerOf(node);
        var p = peer.Params.Find(x => x.Key == key) ?? throw new ArgumentException($"node {node} holds no '{key}'");
        long length = p.LengthOf(what, StateFormat, ResidualKind);
        var result = new float[length];
        int chunk = Chunk(peer);
        for (long at = 0; at < length; at += chunk)
        {
            int count = (int)Math.Min(chunk, length - at);
            var reply = Request(peer, ShardOp.Get, ShardJson.Encode(new TensorHeader { Key = key, What = what, Offset = at, Count = count }), []);
            if (reply.Payload.Length != count)
            {
                throw Failed(peer, new TpException($"node {node} sent {reply.Payload.Length} values of '{key}' for {count}"));
            }
            reply.Payload.CopyTo(result, at);
        }
        return result;
    }

    /// <summary>Replaces a weight's <paramref name="what"/> on node <paramref name="node"/>.</summary>
    public void Write(int node, string key, string what, float[] values) => Guard(() => WriteCore(node, key, what, values));

    private void WriteCore(int node, string key, string what, float[] values)
    {
        if (node == 0)
        {
            ShardWorker.WriteValues(Model, key, what, values);
            return;
        }
        var peer = PeerOf(node);
        var p = peer.Params.Find(x => x.Key == key) ?? throw new ArgumentException($"node {node} holds no '{key}'");
        if (values.LongLength != p.LengthOf(what, StateFormat, ResidualKind))
        {
            throw new ArgumentException($"{values.Length} values for '{key}' {what} of {p.LengthOf(what, StateFormat, ResidualKind)} on node {node}");
        }
        int chunk = Chunk(peer);
        for (long at = 0; at < values.LongLength; at += chunk)
        {
            int count = (int)Math.Min(chunk, values.LongLength - at);
            Request(peer, ShardOp.Set, ShardJson.Encode(new TensorHeader { Key = key, What = what, Offset = at, Count = count }),
                values.AsSpan((int)at, count));
        }
    }

    // Floats one Get or Set carries, leaving room for its header.
    private static int Chunk(Peer peer) => (int)Math.Min(int.MaxValue / 4, (peer.Channel.Capacity - 4096 - 64) / 4);

    // ── whole weights from the slices (checkpoints, export) ──────────────

    /// <summary>The weight as single-node training holds it ([rows, cols] of the parameter,
    /// a vector one row): its slices put in place, a replicated weight from its owner.</summary>
    public (int Rows, int Cols) WholeShape(string key)
    {
        var list = Holders(key);
        if (list.Count == 0)
        {
            throw new ArgumentException($"no node holds '{key}'");
        }
        var first = list[0].Param;
        if (first.Slice is not { } s)
        {
            return (first.Rows, first.Cols);
        }
        int total = list.Sum(h => h.Param.Count);
        return s.Columns ? (first.Rows, total) : first.Rows == 1 && first.StoredShape.Length == 1 ? (1, total) : (total, first.Cols);
    }

    /// <summary>The weight's <paramref name="what"/> assembled whole (see <see cref="WholeShape"/>).</summary>
    public float[] Assemble(string key, string what) => Guard(() => AssembleCore(key, what));

    private float[] AssembleCore(string key, string what)
    {
        var list = Holders(key);
        var (rows, cols) = WholeShape(key);
        if (list[0].Param.Slice is null)
        {
            return Read(list[0].Node, key, what);
        }
        var result = new float[(long)rows * cols];
        foreach (var (node, p) in list)
        {
            var part = Read(node, key, what);
            var s = p.Slice!.Value;
            if (!s.Columns)
            {
                // Rows (or a vector's elements) [Start, Start + Count): one block.
                part.CopyTo(result, BlockOffset(p, cols));
            }
            else
            {
                for (int r = 0; r < rows; r++)
                {
                    Array.Copy(part, (long)r * s.Count, result, (long)r * cols + s.Start, s.Count);
                }
            }
        }
        return result;
    }

    /// <summary>Where a row slice's block starts in the whole weight: row Start of a matrix,
    /// element Start of a vector (a vector is held as one row, its slice a range of elements).</summary>
    private static long BlockOffset(ShardParam p, int wholeCols) =>
        p.StoredShape.Length == 1 ? p.Slice!.Value.Start : (long)p.Slice!.Value.Start * wholeCols;

    /// <summary>The part of a whole weight (<see cref="WholeShape"/>) that <paramref name="p"/> holds.</summary>
    internal static float[] Cut(float[] whole, int wholeCols, ShardParam p)
    {
        if (p.Slice is not { } s)
        {
            return whole;
        }
        if (!s.Columns)
        {
            return whole.AsSpan((int)BlockOffset(p, wholeCols), (int)((long)p.Rows * p.Cols)).ToArray();
        }
        var part = new float[(long)p.Rows * s.Count];
        for (int r = 0; r < p.Rows; r++)
        {
            Array.Copy(whole, (long)r * wholeCols + s.Start, part, (long)r * s.Count, s.Count);
        }
        return part;
    }

    /// <summary>
    /// Releases every worker (each frees its shard) and closes the links. A worker with a
    /// request outstanding, or a failed cluster, is not asked: its link is closed, which
    /// ends its membership the same way.
    /// </summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        bool polite = _fault is null && !_peers.Any(p => p.Outstanding);
        foreach (var peer in _peers)
        {
            if (polite)
            {
                try
                {
                    Request(peer, ShardOp.Release, [], []);
                }
                catch (TpException)
                {
                    // Recorded in Fault; the link is closed below either way.
                }
            }
        }
        _disposed = true;
        foreach (var peer in _peers)
        {
            peer.Channel.Dispose();
            peer.Link.DisposeAsync().AsTask().Wait(TimeSpan.FromSeconds(5));
        }
        Model?.Dispose();
        _store.Dispose();
        _container.Dispose();
    }
}
