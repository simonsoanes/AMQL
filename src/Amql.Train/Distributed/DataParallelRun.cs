using System.Diagnostics;
using System.Text.Json;
using Amql.Cluster.Transport;
using Amql.Inference.Distributed;
using Amql.Safetensors;

namespace Amql.Train;

/// <summary>How a data-parallel head forms its run.</summary>
public sealed class DataParallelFormOptions
{
    /// <summary>The run's options; <see cref="TrainOptions.DataParallel"/> says how the replicas are collated.</summary>
    public required TrainOptions Options { get; init; }

    public string Component { get; init; } = "target";
    public LinkOptions? Link { get; init; }

    /// <summary>NVFP4 weights train against their own codes on every replica (TrainOptions.Nvfp4Aware).</summary>
    public bool Nvfp4Aware { get; init; }

    /// <summary>A replica that reads its own data ends each example with the end-of-sequence token (<c>--eos</c>).</summary>
    public bool Eos { get; init; }

    /// <summary>Bytes of the largest message either side sends; a weight larger than one goes in several.</summary>
    public long MessageBytes { get; init; } = 16L << 20;

    public TimeSpan ReplyTimeout { get; init; } = TimeSpan.FromMinutes(30);
    public TimeSpan WorkerIdle { get; init; } = TimeSpan.FromMinutes(30);
    public TimeSpan ConnectTimeout { get; init; } = TimeSpan.FromSeconds(30);

    /// <summary>The head streams (<c>--stream</c>): every replica streams too, within these budgets.</summary>
    public StreamReplicaSettings? Stream { get; init; }
    public Action<string>? Log { get; init; }
}

/// <summary>A step's split across the replicas (<see cref="DataParallelRun.Allocate"/>).</summary>
internal sealed class DataParallelStep
{
    public required int Step { get; init; }

    /// <summary>The head's share as its micro-batches.</summary>
    public required List<TokenBatch> Own { get; init; }

    /// <summary>The learned targets of the whole step (every replica's share).</summary>
    public required int Targets { get; init; }

    /// <summary>Sequences each replica trains, the head first.</summary>
    public required int[] Counts { get; init; }

    /// <summary>Each worker's sequences, sent with its compute; null when workers read their own data.</summary>
    public List<TrainSequence>[]? Shares { get; init; }

    /// <summary>Each replica's targets, the head first.</summary>
    public required int[] ReplicaTargets { get; init; }
}

/// <summary>
/// The head of a data-parallel training run (docs/training.md, "Data-parallel"): the base weights, the optimiser and its
/// state, the checkpoints and the data stay here; every worker holds a whole replica of the model (<see cref="ReplicaWorker"/>).
/// <see cref="Trainer"/> drives it. In step mode (<c>--dp-sync step</c>) each step's sequences are split by capacity,
/// every replica computes its share's gradients at the weight a target of the whole step, the head adds them into its
/// own and steps, and sends the new weights back, so the result is one node's step up to the order of the sums. Under
/// local SGD (<c>--dp-sync every:K</c>; Douillard et al., DiLoCo, arXiv:2311.08105) each replica takes K steps of its own
/// from the base with its own optimiser state, and the head moves the base by the replicas' averaged delta (weighted by
/// their targets) with the outer optimiser, then sends it back.
/// <para>Everything that crosses the wire goes a weight at a time (<see cref="FlatView.Units"/>): a weight's gradient
/// is summed as soon as every replica has sent it, and weights go back one at a time, so a later head can step and
/// stream each unit on its own.</para>
/// </summary>
public sealed class DataParallelRun : IDisposable
{
    private sealed class Peer
    {
        public required int Node { get; init; }
        public required TpTrainingLink Link { get; init; }
        public required TpTrainChannel Channel { get; init; }
        public bool Outstanding { get; set; }
        public ReplicaOp PendingOp { get; set; }
        public long PendingSequence { get; set; }
        public long Sequence { get; set; }
        public long BytesOut { get; set; }
        public long BytesIn { get; set; }
    }

    private readonly Peer[] _peers;
    private readonly DataParallelSettings _settings;
    private readonly double[] _weights;
    private Exception? _fault;
    private bool _disposed;

    private List<Parameter> _trainable = [];
    private FlatView _flat = null!;
    private float[][]? _base;      // local SGD: the base, on the host
    private float[][]? _momentum;  // local SGD with Nesterov: the outer optimiser's momentum
    private float[][]? _outer;     // local SGD: the outer gradient of a round, checked finite before it is applied
    private List<DataParallelCursor>? _pending;   // --dp-data local: each worker's position after the step in flight
    private bool _prepared;                       // a step prepared on the workers' own data and not yet computed

    // The step in flight, for its dp record.
    private DataParallelStep? _step;
    private double[] _seconds = [];
    private double _computeSeconds, _gatherSeconds, _broadcastSeconds;
    private int[][] _roundCounts = [];

    private DataParallelRun(Peer[] peers, TrainOptions o)
    {
        _peers = peers;
        _settings = o.DataParallel!;
        _weights = Weights(_settings, peers.Length + 1);
    }

    /// <summary>Workers and the head.</summary>
    public int Replicas => _peers.Length + 1;

    /// <summary>Local steps a round (0: step mode).</summary>
    public int LocalSteps => _settings.LocalSteps;

    public DataParallelSettings Settings => _settings;

    /// <summary>A resumed run's checkpoint: under local SGD, the workers' optimiser states and the outer momentum are
    /// read from it when the run begins.</summary>
    public string? ResumeFrom { get; set; }

    /// <summary>For status lines: each worker's node, address, host name and link.</summary>
    public IReadOnlyList<string> Describe() => _peers.Select(p => $"replica {p.Node} {p.Link.Address} ({p.Link.Name}, {p.Link.Description})").ToList();

    /// <summary>The capacity weights, the head first: <c>--dp-capacity</c>, or equal.</summary>
    public static double[] Weights(DataParallelSettings s, int replicas)
    {
        if (s.Capacities.Count == 0)
        {
            return Enumerable.Repeat(1.0, replicas).ToArray();
        }
        if (s.Capacities.Count != replicas)
        {
            throw new ArgumentException($"--dp-capacity gives {s.Capacities.Count} values for {replicas} replicas (the head first)");
        }
        return [.. s.Capacities];
    }

    /// <summary>
    /// What <c>--dp-plan</c> prints: the replicas, their capacity weights, each one's sequences of a step and their
    /// micro-batches, how the head collates, and what moves over the wire for <paramref name="trained"/> weights.
    /// </summary>
    public static string Plan(TrainOptions o, IReadOnlyList<string> nodes, long trained)
    {
        var s = o.DataParallel!;
        var weights = Weights(s, nodes.Count);
        int global = o.Batch * o.Accumulate;
        var counts = DataParallelAllocation.Split(global, weights);
        var sb = new System.Text.StringBuilder();
        sb.AppendLine($"data-parallel plan: {nodes.Count} replicas, {global} sequences a step ({o.Batch} x {o.Accumulate}), " +
                      (s.LocalSteps > 0 ? $"local SGD every {s.LocalSteps} steps, outer {s.Outer} (lr {s.OuterLearningRate:G3}" +
                                           (s.Outer == "nesterov" ? $", momentum {s.OuterMomentum:G3})" : ")")
                                        : "gradients summed on the head every step") +
                      $", {(s.LocalData ? "each worker reads its own data" : "the head sends each worker its sequences")}");
        for (int r = 0; r < nodes.Count; r++)
        {
            int batches = (counts[r] + o.Batch - 1) / o.Batch;
            sb.AppendLine($"  replica {r} {nodes[r],-24} capacity {weights[r]:G4}  {counts[r],4} sequences a step in {batches} micro-batches" +
                          (s.LocalData && r > 0 && r - 1 < s.Shards.Count ? $"  data {s.Shards[r - 1]}" : ""));
        }
        long slots = ReplicaCodec.Slots(trained, s.Wire == "bf16");
        sb.AppendLine($"  each worker, {(s.LocalSteps > 0 ? $"a round of {s.LocalSteps} steps" : "a step")}: sends {slots * 4 / 1e6:F1} MB of " +
                      $"{(s.LocalSteps > 0 ? "delta" : "gradients")} ({s.Wire}), is sent {trained * 4 / 1e6:F1} MB of weights (f32)");
        sb.AppendLine($"  at the start each worker loads the whole model from its own copy of the container, then is sent {trained * 4 / 1e6:F1} MB of trained weights");
        return sb.ToString();
    }

    // ── forming ─────────────────────────────────────────────────────────

    /// <summary>
    /// Connects to <paramref name="peers"/> and authenticates them (the tensor-parallel handshake: the key, the container's
    /// identity, its graph, the build), and has each load a whole replica of the model on the backend it chooses.
    /// </summary>
    public static async Task<DataParallelRun> FormAsync(string containerPath, TrainSelection selection, int maxSeq, DataParallelFormOptions options,
        IReadOnlyList<TpPeer> peers, string key, CancellationToken ct = default)
    {
        var o = options.Options;
        var s = o.DataParallel ?? throw new ArgumentException("the options name no data-parallel settings");
        if (peers.Count == 0)
        {
            throw new ArgumentException("a data-parallel run needs at least one worker", nameof(peers));
        }
        if (s.LocalData && s.Shards.Count != peers.Count)
        {
            throw new ArgumentException($"--dp-data local: {s.Shards.Count} data files (--dp-shard) for {peers.Count} workers; give one each, in node order");
        }
        var weights = Weights(s, peers.Count + 1);
        long[] capacities = weights.Select(w => (long)Math.Round(w * 1e6)).ToArray();
        var links = await TpCluster.ConnectForTrainingAsync(containerPath,
            new TpClusterOptions { Component = options.Component, Link = options.Link, ConnectTimeout = options.ConnectTimeout, Log = options.Log },
            peers, key, ct).ConfigureAwait(false);
        var joins = new List<Task<TpTrainChannel>>();
        try
        {
            string optionsJson = JsonSerializer.Serialize(o, Trainer.Json);
            var id = Guid.NewGuid();
            foreach (var link in links)
            {
                var settings = JsonSerializer.Serialize(new TrainShardSettings
                {
                    TrainPatterns = selection.Include.Select(r => r.ToString()).ToList(),
                    FreezePatterns = selection.Exclude.Select(r => r.ToString()).ToList(),
                    MaxSeq = maxSeq,
                    Nvfp4Aware = options.Nvfp4Aware,
                    Nvfp4Native = o.Nvfp4Native,
                    Nvfp4Residual = o.Nvfp4Residual,
                    Nvfp4Rounding = o.Nvfp4Rounding,
                    OptimizerState = o.OptimizerState,
                    Stream = options.Stream,
                    Replica = new ReplicaSettings
                    {
                        Options = optionsJson,
                        LocalSteps = s.LocalSteps,
                        DataPath = s.LocalData ? s.Shards[link.Node - 1] : null,
                        Eos = options.Eos,
                        Seed = unchecked(o.Seed * 31 + link.Node),
                    },
                });
                string fingerprint = ShardPlan.Replicas(capacities, ReplicaSettings.Tag(settings, capacities)).Fingerprint;
                joins.Add(link.JoinAsync(id, containerPath, options.Component, capacities, fingerprint, settings, options.MessageBytes,
                    options.ReplyTimeout, options.WorkerIdle, ct));
            }
            await Task.WhenAll(joins).ConfigureAwait(false);
            var list = links.Select((l, i) => new Peer { Node = l.Node, Link = l, Channel = joins[i].Result }).ToArray();
            return new DataParallelRun(list, o);
        }
        catch
        {
            foreach (var j in joins.Where(j => j.IsCompletedSuccessfully))
            {
                j.Result.Dispose();
            }
            foreach (var l in links)
            {
                await l.DisposeAsync().ConfigureAwait(false);
            }
            throw;
        }
    }

    // ── requests ─────────────────────────────────────────────────────────

    /// <summary>Set once a replica has failed; every later request throws it.</summary>
    public Exception? Fault => _fault;

    private void ThrowIfFaulted()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_fault is { } f)
        {
            throw new TpException($"the data-parallel run has failed: {f.Message}", f);
        }
    }

    private Exception Failed(Peer peer, Exception e)
    {
        var failure = e as TpException ?? new TpException($"replica {peer.Node} ({peer.Link.Address}): {e.Message}", e);
        _fault ??= failure;
        return failure;
    }

    private void Post(Peer peer, ReplicaOp op, object? header, ReadOnlySpan<float> payload)
    {
        ThrowIfFaulted();
        if (peer.Outstanding)
        {
            throw Failed(peer, new TpException($"a {op} to replica {peer.Node} while its answer to {peer.PendingOp} #{peer.PendingSequence} is unread"));
        }
        try
        {
            byte[] bytes = header is null ? [] : ShardJson.Encode(header);
            long sequence = ++peer.Sequence;
            peer.Channel.Send((byte)op, 0, sequence, bytes, payload);
            peer.BytesOut += TpTrainChannel.MessageBytes(bytes.Length, payload.Length);
            (peer.Outstanding, peer.PendingOp, peer.PendingSequence) = (true, op, sequence);
            peer.Channel.PostReceive();
        }
        catch (Exception e)
        {
            throw Failed(peer, e);
        }
    }

    private TpTrainMessage Answer(Peer peer, ReplicaOp op)
    {
        ThrowIfFaulted();
        if (!peer.Outstanding || peer.PendingOp != op)
        {
            throw Failed(peer, new TpException($"the answer to {op} read from replica {peer.Node}, whose outstanding request is " +
                                               (peer.Outstanding ? peer.PendingOp.ToString() : "none")));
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
        peer.BytesIn += TpTrainChannel.MessageBytes(reply.Header.Length, reply.Payload.Length);
        if (reply.Echo != (byte)op || reply.Sequence != peer.PendingSequence)
        {
            throw Failed(peer, new TpException($"replica {peer.Node} answered request #{reply.Sequence} ({(ReplicaOp)reply.Echo}) where #{peer.PendingSequence} ({op}) was due"));
        }
        if (reply.Kind == (byte)ReplicaOp.Error)
        {
            throw Failed(peer, new TpException($"replica {peer.Node} ({peer.Link.Address}): {ShardJson.Decode<ErrorHeader>(reply.Header).Message}"));
        }
        if (reply.Kind != (byte)ReplicaOp.Ok)
        {
            throw Failed(peer, new TpException($"replica {peer.Node} answered {op} with message {reply.Kind}"));
        }
        return reply;
    }

    private TpTrainMessage Request(Peer peer, ReplicaOp op, object? header, ReadOnlySpan<float> payload)
    {
        Post(peer, op, header, payload);
        return Answer(peer, op);
    }

    /// <summary>Runs <paramref name="body"/>; any exception out of it fails the run (the workers' state is then unknown).</summary>
    private T Guard<T>(Func<T> body)
    {
        ThrowIfFaulted();
        try
        {
            return body();
        }
        catch (Exception e)
        {
            _fault ??= e;
            throw;
        }
    }

    private void Guard(Action body) => Guard(() =>
    {
        body();
        return 0;
    });

    /// <summary>Values one range message carries.</summary>
    private int Chunk(bool bf16)
    {
        long floats = (_peers.Min(p => p.Channel.Capacity) - 4096 - 64) / 4;
        return (int)Math.Min(int.MaxValue / 4, bf16 ? floats * 2 : floats);
    }

    private bool Bf16 => _settings.Wire == "bf16";

    // ── the run begins (Trainer.Run) ────────────────────────────────────

    /// <summary>
    /// Checks every replica trains the same weights as the head (keys, sizes, NVFP4 or not, in order), then under local
    /// SGD takes the base and, for a resumed run, the outer momentum and each worker's optimiser state from the
    /// checkpoint; with the workers' own data, sets each one's position; and sends every replica the head's weights.
    /// </summary>
    internal void Begin(TrainableModel model, TrainState state) => Guard(() =>
    {
        _trainable = model.Parameters.Trainable.ToList();
        _flat = FlatView.Of(_trainable);
        if (LocalSteps > 0 && (model.Parameters.NativeSettings is not null || _trainable.Any(p => p.MomentFormat != StateFormat.F32)))
        {
            // docs/training.md, "What runs together": each replica would keep its own moments and residual in their
            // packed forms, and the outer step needs an f32 base of every native weight on the head.
            throw new NotSupportedException("--nvfp4 native and a compact --optimizer-state are data-parallel in step mode only (--dp-sync step), " +
                                            "not under local SGD (every:K)");
        }
        var mine = _trainable.Select(p => ReplicaParam.Of(p).Describe()).ToList();
        foreach (var peer in _peers)
        {
            var theirs = ShardJson.Decode<List<ReplicaParam>>(Request(peer, ReplicaOp.Params, null, []).Header)
                .Select(p => p.Describe()).ToList();
            if (!theirs.SequenceEqual(mine))
            {
                int n = Math.Min(mine.Count, theirs.Count);
                int at = Enumerable.Range(0, n).FirstOrDefault(i => mine[i] != theirs[i], n);
                throw Failed(peer, new TpException($"replica {peer.Node} trains other weights than the head: " +
                                                   (at < n ? $"'{theirs[at]}' where '{mine[at]}' was due" : $"{theirs.Count} weights where {mine.Count} were due")));
            }
        }
        if (LocalSteps > 0)
        {
            // An NVFP4-aware master as rounding leaves it (clamped to its blocks' range), as every later base is.
            foreach (var p in _trainable.Where(p => p.Master is not null))
            {
                p.Round(model.Backend);
            }
            _base = _trainable.Select(p => p.Updated.ToArray()).ToArray();
            if (_settings.Outer == "nesterov")
            {
                _momentum = _trainable.Select(p => new float[p.Value.Length]).ToArray();
            }
            if (ResumeFrom is { } checkpoint)
            {
                RestoreState(checkpoint);
            }
        }
        if (_settings.LocalData)
        {
            var cursors = state.DataParallelCursors is { } saved ? saved.ToList() : _peers.Select(_ => new DataParallelCursor(0, 0)).ToList();
            if (cursors.Count != _peers.Length)
            {
                throw new TpException($"the run's workers read their own data and it was saved with {cursors.Count} of them; " +
                                      $"this run has {_peers.Length}. A resume needs the same workers, in the same order.");
            }
            for (int w = 0; w < _peers.Length; w++)
            {
                Request(_peers[w], ReplicaOp.SetCursor, cursors[w], []);
            }
            state.DataParallelCursors = cursors;
        }
        if (model.Stream is { } stream)
        {
            if (LocalSteps > 0)
            {
                throw new NotSupportedException("streamed training is data-parallel in step mode only (--dp-sync step), not under local SGD (every:K)");
            }
            if (stream.Options.Remote is not null)
            {
                // The head owns the step and the store the run checkpoints: a head reading its weights from another
                // node's store (--stream-head) would step weights it does not hold.
                throw new NotSupportedException("a data-parallel head streams from its own store, not another node's (--stream-head)");
            }
            RefuseOversized(_trainable.Select(p => (p.Key, stream.WeightLength(p))));
            // Streamed: the replicas read what the container holds from their own copies; every weight the head's
            // store holds changed (a resumed run's) is sent to them.
            _streamed = stream;
            stream.Options.ReduceGradient = ReduceStreamed;
            stream.Options.FinalizeAfterBackward = true;
            SendChanged(stream);
            return;
        }
        SendWeights(i => _trainable[i].Updated.ToArray());
        // Native NVFP4: every unit's codes (a resumed head's may not be the container's).
        SendCodes(NativeUnits().ToList());
    });

    // ── streamed (the head and every replica stream) ─────────────────────

    /// <summary>A streamed weight is gathered whole on the host (its gradient's sum on the head, its new values on a
    /// replica): one of more values than an array holds is refused by name.</summary>
    internal static void RefuseOversized(IEnumerable<(string Key, long Length)> weights)
    {
        foreach (var (key, length) in weights)
        {
            if (length > Array.MaxLength)
            {
                throw new NotSupportedException($"'{key}' has {length:N0} values, more than a streamed data-parallel run gathers in one " +
                                                $"piece ({Array.MaxLength:N0})");
            }
        }
    }

    private ParameterStream? _streamed;
    private Dictionary<Parameter, int> _indexOf = [];
    private List<int>[] _touched = [];   // per trained weight: the workers whose share reached it this step
    private long _sentBytes;

    /// <summary>Native NVFP4: (weight, unit) pairs a worker's share reached and the head's own share did not, summed
    /// over the steps (each such unit is stepped on the workers' gradients alone, as one node would step it).</summary>
    public long WorkerOnlyUnits { get; private set; }

    /// <summary>Streamed replicas: bytes their streams read from and wrote to their disk tiers, summed over the
    /// replicas and the steps.</summary>
    public long ReplicaDiskRead { get; private set; }
    public long ReplicaDiskWrite { get; private set; }

    /// <summary>
    /// After the head's share: the workers' losses and the weights their shares reached, which the head's stream then
    /// steps (as one node steps every weight some sequence of the step reached). Their gradients are read weight by
    /// weight as the head's stream takes each whole (<see cref="ReduceStreamed"/>).
    /// </summary>
    internal double CollectStreamed() => Guard(() =>
    {
        var stream = _streamed ?? throw new InvalidOperationException("not a streamed run");
        var clock = Stopwatch.StartNew();
        double loss = 0;
        _indexOf = _trainable.Select((p, i) => (p, i)).ToDictionary(x => x.p, x => x.i);
        _touched = _trainable.Select(_ => new List<int>()).ToArray();
        for (int w = 0; w < _peers.Length; w++)
        {
            var reply = ShardJson.Decode<ComputeReply>(Answer(_peers[w], ReplicaOp.Compute).Header);
            if (_step is { } s && reply.Targets != s.ReplicaTargets[w + 1])
            {
                throw Failed(_peers[w], new TpException($"replica {_peers[w].Node} trained {reply.Targets} targets of its share's {s.ReplicaTargets[w + 1]}"));
            }
            foreach (int i in reply.Touched ?? throw Failed(_peers[w], new TpException($"replica {_peers[w].Node} does not stream")))
            {
                if (i < 0 || i >= _trainable.Count)
                {
                    throw Failed(_peers[w], new TpException($"replica {_peers[w].Node} reached trained weight {i} of {_trainable.Count}"));
                }
                _touched[i].Add(w);
            }
            loss += BitConverter.Int64BitsToDouble(reply.Loss);
            _seconds[w + 1] = reply.Seconds;
            ReplicaDiskRead += reply.DiskRead;
            ReplicaDiskWrite += reply.DiskWrite;
        }
        WorkerOnlyUnits += Enumerable.Range(0, _trainable.Count)
            .Count(i => _touched[i].Count > 0 && stream.IsNative(_trainable[i]) && !stream.HasGradient(_trainable[i]));
        stream.Touch(Enumerable.Range(0, _trainable.Count).Where(i => _touched[i].Count > 0).Select(i => _trainable[i]));
        _computeSeconds += clock.Elapsed.TotalSeconds;
        _gatherSeconds = 0;
        return loss;
    });

    /// <summary>
    /// The head's stream has one weight's gradient whole (its own share's, zeros where its share did not reach it):
    /// each worker's whose share reached it is added, in node order, a range at a time, as <see cref="Collect"/> adds
    /// them for a resident head.
    /// </summary>
    private void ReduceStreamed(Parameter p, Tensor grad) => Guard(() =>
    {
        var from = _touched[_indexOf[p]];
        if (from.Count == 0)
        {
            return;
        }
        var clock = Stopwatch.StartNew();
        var sum = grad.ToArray();
        int chunk = Chunk(Bf16);
        int index = _indexOf[p];
        for (long at = 0; at < sum.LongLength; at += chunk)
        {
            int count = (int)Math.Min(chunk, sum.LongLength - at);
            var header = new ParamHeader { Index = index, Offset = at, Count = count, Bf16 = Bf16 };
            foreach (int w in from)
            {
                Post(_peers[w], ReplicaOp.GetParamGrads, header, []);
            }
            foreach (int w in from)
            {
                float[] values;
                try
                {
                    values = ReplicaCodec.Decode(Answer(_peers[w], ReplicaOp.GetParamGrads).Payload, count, Bf16);
                }
                catch (InvalidDataException e)
                {
                    throw Failed(_peers[w], new TpException($"replica {_peers[w].Node}'s gradients of '{p.Key}': {e.Message}"));
                }
                for (int i = 0; i < count; i++)
                {
                    sum[at + i] += values[i];
                }
            }
        }
        grad.Backend.Upload(grad, sum);
        _gatherSeconds += clock.Elapsed.TotalSeconds;
    });

    /// <summary>After the head's streamed step: the weights it changed (the units it stepped, and any it caught up)
    /// to every replica, each once, f32 exact.</summary>
    internal void BroadcastStreamed() => Guard(() =>
    {
        var clock = Stopwatch.StartNew();
        SendChanged(_streamed ?? throw new InvalidOperationException("not a streamed run"));
        _broadcastSeconds = clock.Elapsed.TotalSeconds;
    });

    private void SendChanged(ParameterStream stream)
    {
        var index = _trainable.Select((p, i) => (p, i)).ToDictionary(x => x.p, x => x.i);
        int chunk = Chunk(false);
        foreach (var (p, values) in stream.ChangedWeights())
        {
            for (long at = 0; at < values.LongLength; at += chunk)
            {
                int count = (int)Math.Min(chunk, values.LongLength - at);
                var header = new ParamHeader { Index = index[p], Offset = at, Count = count };
                var payload = values.AsSpan(checked((int)at), count);
                foreach (var peer in _peers)
                {
                    Post(peer, ReplicaOp.SetWeightPart, header, payload);
                }
                foreach (var peer in _peers)
                {
                    Answer(peer, ReplicaOp.SetWeightPart);
                }
            }
            _sentBytes += values.LongLength * 4 * _peers.Length;
        }
    }

    /// <summary>Bytes of weights the head has sent the replicas (streamed: the changed weights, each once to each).</summary>
    public long StreamedWeightBytes => _sentBytes;

    /// <summary>Every trained native NVFP4 unit, as (trained weight's index, unit), in order.</summary>
    private IEnumerable<(int Index, int Unit)> NativeUnits()
    {
        for (int i = 0; i < _trainable.Count; i++)
        {
            if (_trainable[i].Native is { } native)
            {
                for (int u = 0; u < native.Units.Count; u++)
                {
                    yield return (i, u);
                }
            }
        }
    }

    /// <summary>The units the head stepped (or will step) this step: every unit a replica's share reached.</summary>
    private List<(int Index, int Unit)> _stepped = [];

    /// <summary>The units' codes, each in ranges of at most a message's bytes, each range to every worker.</summary>
    private void SendCodes(IReadOnlyList<(int Index, int Unit)> units)
    {
        int chunk = Chunk(false) * 4;
        foreach (var (index, k) in units)
        {
            var unit = _trainable[index].Native!.Units[k];
            var codes = PackedBytes.Download(unit.Codes, unit.CodeBytes);
            for (long at = 0; at < codes.LongLength; at += chunk)
            {
                int count = (int)Math.Min(chunk, codes.LongLength - at);
                var payload = ReplicaCodec.EncodeBytes(codes.AsSpan((int)at, count));
                var header = new UnitHeader { Index = index, Unit = k, Offset = at, Count = count };
                foreach (var peer in _peers)
                {
                    Post(peer, ReplicaOp.SetCodes, header, payload);
                }
                foreach (var peer in _peers)
                {
                    Answer(peer, ReplicaOp.SetCodes);
                }
            }
        }
    }

    /// <summary>Sequences the head takes from its own data a step: every sequence of the step, or with the workers'
    /// own data its share alone.</summary>
    internal int SequencesTaken(TrainOptions o)
    {
        int global = o.Batch * o.Accumulate;
        return _settings.LocalData ? DataParallelAllocation.Split(global, _weights)[0] : global;
    }

    private void ResetCounters()
    {
        foreach (var peer in _peers)
        {
            (peer.BytesOut, peer.BytesIn) = (0, 0);
        }
        (_computeSeconds, _gatherSeconds, _broadcastSeconds) = (0, 0, 0);
        _seconds = new double[Replicas];
    }

    // ── step mode (Trainer.Run) ─────────────────────────────────────────

    /// <summary>
    /// Splits a step: the sequences the head took, in order, by capacity (the head's share first, then each worker's,
    /// contiguous), or with the workers' own data the head's share is what it took and each worker takes its own; the
    /// head's share as micro-batches of at most <c>--batch</c>, and the targets of the whole step.
    /// </summary>
    internal DataParallelStep Allocate(int step, List<int> taken, IReadOnlyList<TrainSequence> data, TrainOptions o) => Guard(() =>
    {
        ResetCounters();
        var own = taken.Select(i => data[i]).ToList();
        int[] counts, replicaTargets = new int[Replicas];
        List<TrainSequence>[]? shares = null;
        if (_settings.LocalData)
        {
            counts = DataParallelAllocation.Split(o.Batch * o.Accumulate, _weights);
            var prepared = Prepare(step, counts.Skip(1).Select(c => new[] { c }).ToArray());
            for (int w = 0; w < _peers.Length; w++)
            {
                replicaTargets[w + 1] = prepared[w][0];
            }
        }
        else
        {
            counts = DataParallelAllocation.Split(taken.Count, _weights);
            shares = new List<TrainSequence>[_peers.Length];
            int at = counts[0];
            for (int w = 0; w < _peers.Length; w++)
            {
                shares[w] = own.GetRange(at, counts[w + 1]);
                replicaTargets[w + 1] = shares[w].Sum(x => DataParallelAllocation.TargetsOf(x, o.SeqLen));
                at += counts[w + 1];
            }
            own = own.GetRange(0, counts[0]);
        }
        replicaTargets[0] = own.Sum(x => DataParallelAllocation.TargetsOf(x, o.SeqLen));
        _step = new DataParallelStep
        {
            Step = step, Own = DataParallelAllocation.Batches(own, o.Batch, o.SeqLen), Targets = replicaTargets.Sum(), Counts = counts,
            Shares = shares, ReplicaTargets = replicaTargets,
        };
        return _step;
    });

    /// <summary>With the workers' own data: each takes its counts for the steps from <paramref name="step"/> on and queues
    /// them; their targets, per worker and step. The positions after are pending until <see cref="Commit"/>.</summary>
    private int[][] Prepare(int step, int[][] counts)
    {
        for (int w = 0; w < _peers.Length; w++)
        {
            Post(_peers[w], ReplicaOp.Prepare, new PrepareHeader { FirstStep = step, Counts = counts[w] }, []);
        }
        var targets = new int[_peers.Length][];
        _pending = [];
        for (int w = 0; w < _peers.Length; w++)
        {
            var reply = ShardJson.Decode<PrepareReply>(Answer(_peers[w], ReplicaOp.Prepare).Header);
            if (reply.Targets.Length != counts[w].Length)
            {
                throw Failed(_peers[w], new TpException($"replica {_peers[w].Node} prepared {reply.Targets.Length} steps of {counts[w].Length}"));
            }
            targets[w] = reply.Targets;
            _pending.Add(new DataParallelCursor(reply.Epoch, reply.Cursor));
        }
        _prepared = true;
        return targets;
    }

    /// <summary>A worker's share of a step, in messages of at most a message's values each (the worker joins them).</summary>
    private void QueueShare(Peer peer, int step, List<TrainSequence> share)
    {
        var values = ReplicaCodec.EncodeSequences(share);
        int chunk = Chunk(false);
        int offset = 0;
        do
        {
            int count = Math.Min(chunk, values.Length - offset);
            Request(peer, ReplicaOp.Queue, new ReplicaSequences { Step = step, Count = share.Count, Offset = offset, Total = values.Length },
                values.AsSpan(offset, count));
            offset += count;
        }
        while (offset < values.Length);
    }

    /// <summary>Every worker starts its share's gradients at <paramref name="weight"/> a target (1 / the step's targets),
    /// sent its sequences first unless it reads its own.</summary>
    internal void Compute(DataParallelStep s, float weight) => Guard(() =>
    {
        var clock = Stopwatch.StartNew();
        if (s.Shares is { } shares)
        {
            for (int w = 0; w < _peers.Length; w++)
            {
                QueueShare(_peers[w], s.Step, shares[w]);
            }
        }
        var header = new ComputeHeader { Step = s.Step, Weight = BitConverter.SingleToInt32Bits(weight) };
        foreach (var peer in _peers)
        {
            Post(peer, ReplicaOp.Compute, header, []);
        }
        _prepared = false;
        _computeSeconds = clock.Elapsed.TotalSeconds;
    });

    /// <summary>The step was dropped (a pause): the workers' answers read and discarded.</summary>
    internal void Abandon()
    {
        if (_fault is not null || _disposed)
        {
            return;
        }
        Guard(() =>
        {
            foreach (var peer in _peers.Where(p => p.Outstanding && p.PendingOp == ReplicaOp.Compute))
            {
                Answer(peer, ReplicaOp.Compute);
            }
        });
    }

    /// <summary>
    /// The workers' losses (Σ over the step) and gradients: weight by weight (a large one in ranges), each asked of
    /// every worker and added, worker after worker in node order, into the head's own gradient of it, which is put back
    /// as soon as every worker has sent the whole weight.
    /// </summary>
    internal double Collect(TrainableModel model) => Guard(() =>
    {
        var clock = Stopwatch.StartNew();
        double loss = 0;
        var reached = new HashSet<(int, int)>[_peers.Length];
        for (int w = 0; w < _peers.Length; w++)
        {
            var reply = ShardJson.Decode<ComputeReply>(Answer(_peers[w], ReplicaOp.Compute).Header);
            reached[w] = [];
            var pairs = reply.Reached ?? [];
            for (int j = 0; j + 1 < pairs.Length; j += 2)
            {
                reached[w].Add((pairs[j], pairs[j + 1]));
            }
            if (_step is { } s && reply.Targets != s.ReplicaTargets[w + 1])
            {
                throw Failed(_peers[w], new TpException($"replica {_peers[w].Node} trained {reply.Targets} targets of its share's {s.ReplicaTargets[w + 1]}"));
            }
            loss += BitConverter.Int64BitsToDouble(reply.Loss);
            _seconds[w + 1] = reply.Seconds;
        }
        _computeSeconds += clock.Elapsed.TotalSeconds;
        clock.Restart();
        var b = model.Backend;
        (int Index, float[] Sum)? open = null;
        foreach (var (index, at, count) in _flat.Units(Chunk(Bf16)))
        {
            if (open is not { } o || o.Index != index)
            {
                open = (index, _trainable[index].Grad!.ToArray());
            }
            var sum = open.Value.Sum;
            long offset = at - _flat.Start(index);
            var range = new RangeHeader { Offset = at, Count = count, Bf16 = Bf16 };
            foreach (var peer in _peers)
            {
                Post(peer, ReplicaOp.GetGrads, range, []);
            }
            foreach (var peer in _peers)
            {
                float[] values;
                try
                {
                    values = ReplicaCodec.Decode(Answer(peer, ReplicaOp.GetGrads).Payload, count, Bf16);
                }
                catch (InvalidDataException e)
                {
                    throw Failed(peer, new TpException($"replica {peer.Node}'s gradients: {e.Message}"));
                }
                for (int i = 0; i < count; i++)
                {
                    sum[offset + i] += values[i];
                }
            }
            if (at + count == _flat.Start(index) + _flat.Length(index))
            {
                b.Upload(_trainable[index].Grad!, sum);   // the weight is whole: every replica's gradient is in it
                open = null;
            }
        }
        CollectUnits(b, reached);
        _gatherSeconds = clock.Elapsed.TotalSeconds;
        return loss;
    });

    /// <summary>
    /// Native NVFP4: every unit some replica's share reached gets the step's gradient on the head, as one node would have
    /// it: the head's own (zeros when its share did not reach the unit, as one node's first backward to reach a unit
    /// starts from zeros), then each worker's that reached it added in node order, a range at a time. A unit no share
    /// reached gets none and takes no step, as on one node. The head steps the units (Trainer.Update) with the same
    /// keys one node uses, and <see cref="Broadcast"/> sends their codes back.
    /// </summary>
    private void CollectUnits(IBackend b, HashSet<(int, int)>[] reached)
    {
        _stepped = [];
        int chunk = Chunk(Bf16);
        foreach (var (index, k) in NativeUnits())
        {
            var unit = _trainable[index].Native!.Units[k];
            var from = Enumerable.Range(0, _peers.Length).Where(w => reached[w].Contains((index, k))).ToList();
            if (unit.Grad is null && from.Count == 0)
            {
                continue;
            }
            if (unit.Grad is null)
            {
                WorkerOnlyUnits++;
            }
            _stepped.Add((index, k));
            var grad = unit.GradTensor(b);
            if (from.Count == 0)
            {
                continue;
            }
            var sum = grad.ToArray();
            for (long at = 0; at < unit.Elements; at += chunk)
            {
                int count = (int)Math.Min(chunk, unit.Elements - at);
                var header = new UnitHeader { Index = index, Unit = k, Offset = at, Count = count, Bf16 = Bf16 };
                foreach (int w in from)
                {
                    Post(_peers[w], ReplicaOp.GetUnitGrads, header, []);
                }
                foreach (int w in from)
                {
                    float[] values;
                    try
                    {
                        values = ReplicaCodec.Decode(Answer(_peers[w], ReplicaOp.GetUnitGrads).Payload, count, Bf16);
                    }
                    catch (InvalidDataException e)
                    {
                        throw Failed(_peers[w], new TpException($"replica {_peers[w].Node}'s gradients of '{_trainable[index].Key}': {e.Message}"));
                    }
                    for (int i = 0; i < count; i++)
                    {
                        sum[at + i] += values[i];
                    }
                }
            }
            b.Upload(grad, sum);
        }
    }

    /// <summary>The head's new weights (its masters, f32) to every worker.</summary>
    internal void Broadcast(TrainableModel model) => Guard(() =>
    {
        var clock = Stopwatch.StartNew();
        SendWeights(i => _trainable[i].Updated.ToArray());
        SendCodes(_stepped);   // native NVFP4: the codes of the units the step moved (scales never change)
        _broadcastSeconds = clock.Elapsed.TotalSeconds;
    });

    /// <summary>Every trained weight, weight by weight (a large one in ranges), each range to every worker.</summary>
    private void SendWeights(Func<int, float[]> weight)
    {
        (int Index, float[] Values)? cached = null;
        foreach (var (index, at, count) in _flat.Units(Chunk(false)))
        {
            if (cached is not { } c || c.Index != index)
            {
                cached = (index, weight(index));
            }
            var payload = cached.Value.Values.AsSpan((int)(at - _flat.Start(index)), count);
            var range = new RangeHeader { Offset = at, Count = count };
            foreach (var peer in _peers)
            {
                Post(peer, ReplicaOp.SetWeights, range, payload);
            }
            foreach (var peer in _peers)
            {
                Answer(peer, ReplicaOp.SetWeights);
            }
        }
    }

    /// <summary>
    /// The step is done (applied or skipped): with the workers' own data, their positions after it become the run's
    /// (a share prepared for a step skipped before its compute is taken off their queues by a compute at weight 0).
    /// </summary>
    internal void Commit(TrainState state) => Guard(() =>
    {
        if (_prepared)
        {
            var header = new ComputeHeader { Step = _step?.Step ?? 0, Weight = BitConverter.SingleToInt32Bits(0f) };
            foreach (var peer in _peers)
            {
                Post(peer, ReplicaOp.Compute, header, []);
            }
            foreach (var peer in _peers)
            {
                Answer(peer, ReplicaOp.Compute);
            }
            _prepared = false;
        }
        if (_pending is { } pending)
        {
            state.DataParallelCursors = [.. pending];
            _pending = null;
        }
    });

    /// <summary>The <c>dp</c> line of a step in <c>train.log.jsonl</c>.</summary>
    internal object StepRecord(int step) => new
    {
        step,
        replicas = Enumerable.Range(0, Replicas).Select(r => new
        {
            replica = r,
            sequences = _step?.Counts[r] ?? 0,
            targets = _step?.ReplicaTargets[r] ?? 0,
            seconds = r == 0 ? (double?)null : _seconds[r],
            bytesToHead = r == 0 ? 0 : _peers[r - 1].BytesIn,
            bytesFromHead = r == 0 ? 0 : _peers[r - 1].BytesOut,
        }).ToList(),
        wire = _settings.Wire,
        computeSeconds = _computeSeconds,
        gatherSeconds = _gatherSeconds,
        broadcastSeconds = _broadcastSeconds,
    };

    // ── local SGD (Trainer.RunLocalSgd) ─────────────────────────────────

    /// <summary>What a round of local steps did across the replicas.</summary>
    internal sealed class RoundOutcome
    {
        /// <summary>Per step of the round: the mean loss over every replica's targets, the targets, the replicas' norms
        /// weighted by their targets, the rate.</summary>
        public required double[] Losses { get; init; }
        public required int[] Targets { get; init; }
        public required double[] Norms { get; init; }
        public required double[] Rates { get; init; }

        /// <summary>Why each step was skipped on some replica (null: applied everywhere).</summary>
        public required string?[] Skips { get; init; }

        /// <summary>Why the outer step was not applied (a non-finite outer gradient), or null.</summary>
        public string? OuterSkip { get; init; }

        /// <summary>The dp line of the round (its step set by the caller).</summary>
        public required Func<int, object> Record { get; init; }
    }

    /// <summary>
    /// Starts a round of <paramref name="takes"/>.Count local steps from <paramref name="firstStep"/>: each step split as
    /// in step mode, every worker sent (or told to take) its shares and set to run them; returns the head's own shares as
    /// micro-batches, per step. The head runs its own while the workers run theirs, then calls <see cref="EndRound"/>.
    /// </summary>
    internal List<List<TokenBatch>> BeginRound(int firstStep, List<List<int>> takes, IReadOnlyList<TrainSequence> data, TrainOptions o) => Guard(() =>
    {
        ResetCounters();
        int k = takes.Count;
        var own = new List<List<TokenBatch>>(k);
        _roundCounts = new int[k][];
        if (_settings.LocalData)
        {
            var counts = DataParallelAllocation.Split(o.Batch * o.Accumulate, _weights);
            Prepare(firstStep, _peers.Select((_, w) => Enumerable.Repeat(counts[w + 1], k).ToArray()).ToArray());
            _prepared = false;   // a round's shares are always run
            for (int j = 0; j < k; j++)
            {
                own.Add(DataParallelAllocation.Batches(takes[j].Select(i => data[i]).ToList(), o.Batch, o.SeqLen));
                _roundCounts[j] = counts;
            }
        }
        else
        {
            for (int j = 0; j < k; j++)
            {
                var all = takes[j].Select(i => data[i]).ToList();
                var counts = DataParallelAllocation.Split(all.Count, _weights);
                int at = counts[0];
                for (int w = 0; w < _peers.Length; w++)
                {
                    var share = all.GetRange(at, counts[w + 1]);
                    at += counts[w + 1];
                    QueueShare(_peers[w], firstStep + j, share);
                }
                own.Add(DataParallelAllocation.Batches(all.GetRange(0, counts[0]), o.Batch, o.SeqLen));
                _roundCounts[j] = counts;
            }
        }
        foreach (var peer in _peers)
        {
            Post(peer, ReplicaOp.Round, new RoundHeader { FirstStep = firstStep, Steps = k }, []);
        }
        return own;
    });

    /// <summary>
    /// Ends a round: the workers' outcomes read; each replica weighted by its targets over the round; the base moved by
    /// the outer optimiser from the weighted mean of the deltas (the head's own replica's from its weights, the
    /// workers' asked for weight by weight); the head's weights set to the new base and it sent to every worker.
    /// </summary>
    internal RoundOutcome EndRound(TrainableModel model, IReadOnlyList<Trainer.ReplicaOutcome> own, double ownSeconds) => Guard(() =>
    {
        int k = own.Count;
        var replies = new RoundReply[_peers.Length];
        for (int w = 0; w < _peers.Length; w++)
        {
            replies[w] = ShardJson.Decode<RoundReply>(Answer(_peers[w], ReplicaOp.Round).Header);
            if (replies[w].Losses.Length != k)
            {
                throw Failed(_peers[w], new TpException($"replica {_peers[w].Node} reported {replies[w].Losses.Length} steps of {k}"));
            }
        }
        var losses = new double[k];
        var targets = new int[k];
        var norms = new double[k];
        var rates = new double[k];
        var skips = new string?[k];
        var tokens = new long[Replicas];
        for (int j = 0; j < k; j++)
        {
            double lossSum = 0, normSum = 0;
            int t = 0;
            void Add(int replica, double loss, int count, double norm, string? skip)
            {
                if (skip is not null)
                {
                    if (count > 0)
                    {
                        skips[j] ??= $"replica {replica}: {skip}";
                    }
                    return;
                }
                lossSum += loss * count;
                normSum += norm * count;
                t += count;
                tokens[replica] += count;
            }
            Add(0, own[j].Loss, own[j].Targets, own[j].Norm, own[j].Skip);
            for (int w = 0; w < _peers.Length; w++)
            {
                var r = replies[w];
                Add(w + 1, BitConverter.Int64BitsToDouble(r.Losses[j]), r.Targets[j], BitConverter.Int64BitsToDouble(r.Norms[j]), r.Skips[j]);
            }
            losses[j] = t > 0 ? lossSum / t : double.NaN;
            norms[j] = t > 0 ? normSum / t : 0;
            targets[j] = t;
            rates[j] = own[j].Lr;
        }
        long total = tokens.Sum();
        var weights = tokens.Select(x => total > 0 ? x / (double)total : 0).ToArray();
        var clock = Stopwatch.StartNew();
        string? outerSkip = total > 0 ? OuterStep(weights) : null;
        double outerSeconds = clock.Elapsed.TotalSeconds;
        clock.Restart();
        // Every replica back on the base: the head's own, then each worker by the same values.
        var b = model.Backend;
        for (int i = 0; i < _trainable.Count; i++)
        {
            b.Upload(_trainable[i].Updated, _base![i]);
            if (_trainable[i].Master is not null)
            {
                // Rounding keeps an NVFP4-aware master within its blocks' range: the base is what it became, so the
                // next round's deltas carry no clamp, and a checkpoint (which saves it) resumes exactly.
                _trainable[i].Round(b);
                _base[i] = _trainable[i].Updated.ToArray();
            }
        }
        b.Synchronize();
        SendWeights(i => _base![i]);
        double broadcastSeconds = clock.Elapsed.TotalSeconds;
        var bytesIn = _peers.Select(p => p.BytesIn).ToArray();
        var bytesOut = _peers.Select(p => p.BytesOut).ToArray();
        var counts = _roundCounts;
        object Record(int step) => new
        {
            step,
            round = k,
            outer = _settings.Outer,
            outerLr = _settings.OuterLearningRate,
            replicas = Enumerable.Range(0, Replicas).Select(r => new
            {
                replica = r,
                sequences = counts.Sum(c => c[r]),
                targets = tokens[r],
                weight = weights[r],
                seconds = r == 0 ? ownSeconds : replies[r - 1].Seconds,
                bytesToHead = r == 0 ? 0 : bytesIn[r - 1],
                bytesFromHead = r == 0 ? 0 : bytesOut[r - 1],
            }).ToList(),
            wire = _settings.Wire,
            outerSeconds,
            broadcastSeconds,
        };
        return new RoundOutcome { Losses = losses, Targets = targets, Norms = norms, Rates = rates, Skips = skips, OuterSkip = outerSkip, Record = Record };
    });

    /// <summary>
    /// The outer step, weight by weight: d = Σ_r w_r·(replica_r − base), summed in double with the head's own replica
    /// first and the workers after it in node order (a replica of weight 0, which trained nothing in the round, is not
    /// asked), kept as f32 in a scratch the size of the trained weights; the outer gradient g = −d. Only when every
    /// value of g is finite is it applied, so a replica that diverged leaves the base and the momentum as they were and
    /// the round is reported skipped (as step mode skips a non-finite step). <c>avg</c>: base ← base − lr·g.
    /// <c>nesterov</c> (DiLoCo's outer SGD with Nesterov momentum, in PyTorch's form): u ← μ·u + g, base ← base − lr·(g + μ·u).
    /// Returns why the step was skipped, or null.
    /// </summary>
    private string? OuterStep(double[] weights)
    {
        double lr = _settings.OuterLearningRate, mu = _settings.OuterMomentum;
        bool nesterov = _settings.Outer == "nesterov";
        _outer ??= _trainable.Select(p => new float[p.Value.Length]).ToArray();
        var asked = Enumerable.Range(0, _peers.Length).Where(w => weights[w + 1] != 0).ToList();
        (int Index, float[] Values)? mine = null;
        string? bad = null;
        foreach (var (index, at, count) in _flat.Units(Chunk(Bf16)))
        {
            var range = new RangeHeader { Offset = at, Count = count, Bf16 = Bf16 };
            foreach (int w in asked)
            {
                Post(_peers[w], ReplicaOp.GetDelta, range, []);
            }
            int offset = (int)(at - _flat.Start(index));
            var base0 = _base![index];
            var d = new double[count];
            if (weights[0] != 0)
            {
                if (mine is not { } c || c.Index != index)
                {
                    mine = (index, _trainable[index].Updated.ToArray());
                }
                var replica = mine.Value.Values;
                for (int i = 0; i < count; i++)
                {
                    d[i] = weights[0] * ((double)replica[offset + i] - base0[offset + i]);
                }
            }
            foreach (int w in asked)
            {
                float[] delta;
                try
                {
                    delta = ReplicaCodec.Decode(Answer(_peers[w], ReplicaOp.GetDelta).Payload, count, Bf16);
                }
                catch (InvalidDataException e)
                {
                    throw Failed(_peers[w], new TpException($"replica {_peers[w].Node}'s delta: {e.Message}"));
                }
                double weight = weights[w + 1];
                for (int i = 0; i < count; i++)
                {
                    d[i] += weight * delta[i];
                }
            }
            var g = _outer[index];
            for (int i = 0; i < count; i++)
            {
                g[offset + i] = (float)-d[i];
                if (bad is null && !float.IsFinite(g[offset + i]))
                {
                    bad = $"the outer step of '{_trainable[index].Key}' is not finite";
                }
            }
        }
        if (bad is not null)
        {
            return bad + ": the base is left as it was";
        }
        for (int index = 0; index < _trainable.Count; index++)
        {
            var base0 = _base![index];
            var g = _outer[index];
            var u = _momentum?[index];
            for (int i = 0; i < g.Length; i++)
            {
                if (nesterov)
                {
                    float next = (float)(mu * u![i] + g[i]);
                    u[i] = next;
                    base0[i] = (float)(base0[i] - lr * (g[i] + mu * (double)next));
                }
                else
                {
                    base0[i] = (float)(base0[i] - lr * g[i]);
                }
            }
        }
        return null;
    }

    /// <summary>For checks: local SGD's base and Nesterov momentum on the head (null in step mode).</summary>
    internal float[][]? Base => _base;
    internal float[][]? Momentum => _momentum;

    /// <summary>For checks: every trained native NVFP4 unit's codes as worker <paramref name="worker"/> holds them, by
    /// (trained weight's index, unit).</summary>
    internal Dictionary<(int Index, int Unit), byte[]> WorkerCodes(int worker) => Guard(() =>
    {
        var result = new Dictionary<(int, int), byte[]>();
        int chunk = Chunk(false) * 4;
        foreach (var (index, k) in NativeUnits())
        {
            var unit = _trainable[index].Native!.Units[k];
            var bytes = new byte[unit.CodeBytes];
            for (long at = 0; at < bytes.LongLength; at += chunk)
            {
                int count = (int)Math.Min(chunk, bytes.LongLength - at);
                var payload = Request(_peers[worker], ReplicaOp.GetCodes, new UnitHeader { Index = index, Unit = k, Offset = at, Count = count }, []).Payload;
                ReplicaCodec.DecodeBytes(payload, count).CopyTo(bytes, at);
            }
            result[(index, k)] = bytes;
        }
        return result;
    });

    /// <summary>For checks: every trained weight as worker <paramref name="worker"/> (0 the first) holds the values its
    /// forward pass reads.</summary>
    internal float[][] WorkerValues(int worker) => Guard(() =>
    {
        var result = _trainable.Select((_, i) => new float[_flat.Length(i)]).ToArray();   // a native weight's are its codes (WorkerCodes)
        foreach (var (index, at, count) in _flat.Units(Chunk(false)))
        {
            var values = Request(_peers[worker], ReplicaOp.GetValues, new RangeHeader { Offset = at, Count = count }, []).Payload;
            values.CopyTo(result[index], at - _flat.Start(index));
        }
        return result;
    });

    // ── local SGD's checkpoints ──────────────────────────────────────────

    public const string StateFile = "dp.json";
    public const string OuterFile = "dp-outer.safetensors";
    public static string ReplicaStateFile(int node) => $"replica-{node}.optimizer.safetensors";

    private sealed class LocalSgdState
    {
        public int Workers { get; set; }
        public int LocalSteps { get; set; }
        public string Outer { get; set; } = "";
        public List<int> SoapSteps { get; set; } = [];
    }

    /// <summary>Beside a checkpoint's own files (the base as its weights, the head's optimiser state as its optimizer
    /// file): <c>dp.json</c>, the outer momentum (<c>dp-outer.safetensors</c>, Nesterov only) and each worker's
    /// optimiser state (<c>replica-N.optimizer.safetensors</c>). Nothing in step mode: its checkpoint is one node's.</summary>
    internal void SaveState(string dir) => Guard(() =>
    {
        if (LocalSteps == 0)
        {
            return;
        }
        if (_momentum is { } u)
        {
            TensorFileWriter.Write(Path.Combine(dir, OuterFile),
                _trainable.Select((p, i) => new TensorFileWriter.Entry("u:" + p.Key, new long[] { p.Value.Rows, p.Value.Cols }, () => u[i])).ToList(),
                new Dictionary<string, string> { ["format"] = "amql-train-dp-outer-v1" });
        }
        var soapSteps = new List<int>();
        int chunk = Chunk(false) * 4;
        foreach (var peer in _peers)
        {
            using var file = File.Create(Path.Combine(dir, ReplicaStateFile(peer.Node)));
            long offset = 0, total = -1;
            int soap = 0;
            do
            {
                int count = total < 0 ? 0 : (int)Math.Min(chunk, total - offset);
                var reply = Request(peer, ReplicaOp.GetState, new StateHeader { Offset = offset, Count = count }, []);
                var h = ShardJson.Decode<StateHeader>(reply.Header);
                file.Write(ReplicaCodec.DecodeBytes(reply.Payload, h.Count));
                offset += h.Count;
                total = h.Total;
                soap = h.SoapSteps;
            }
            while (offset < total);
            soapSteps.Add(soap);
        }
        File.WriteAllText(Path.Combine(dir, StateFile), JsonSerializer.Serialize(new LocalSgdState
        {
            Workers = _peers.Length, LocalSteps = LocalSteps, Outer = _settings.Outer, SoapSteps = soapSteps,
        }, Trainer.Json));
    });

    private void RestoreState(string checkpoint)
    {
        string path = Path.Combine(checkpoint, StateFile);
        if (!File.Exists(path))
        {
            throw new TpException($"{checkpoint} was not written by local SGD across replicas (no {StateFile}): it resumes in step mode or on one node");
        }
        var saved = JsonSerializer.Deserialize<LocalSgdState>(File.ReadAllText(path), Trainer.Json)!;
        if (saved.Workers != _peers.Length)
        {
            throw new TpException($"{checkpoint} holds the optimiser state of {saved.Workers} workers; this run has {_peers.Length}. " +
                                  "Local SGD resumes on the same number of workers (each keeps its own state)");
        }
        if (_momentum is { } u)
        {
            using var outer = SafetensorsFile.Open(Path.Combine(checkpoint, OuterFile));
            for (int i = 0; i < _trainable.Count; i++)
            {
                u[i] = outer.DecodeF32(outer.Tensors["u:" + _trainable[i].Key]);
            }
        }
        int chunk = Chunk(false) * 4;
        for (int w = 0; w < _peers.Length; w++)
        {
            var bytes = File.ReadAllBytes(Path.Combine(checkpoint, ReplicaStateFile(_peers[w].Node)));
            long offset = 0;
            do
            {
                int count = (int)Math.Min(chunk, bytes.Length - offset);
                Request(_peers[w], ReplicaOp.SetState, new StateHeader { Offset = offset, Count = count, Total = bytes.Length, SoapSteps = saved.SoapSteps[w] },
                    ReplicaCodec.EncodeBytes(bytes.AsSpan((int)offset, count)));
                offset += count;
            }
            while (offset < bytes.Length);
        }
    }

    /// <summary>Releases every worker (each frees its replica) and closes the links.</summary>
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
                    Request(peer, ReplicaOp.Release, null, []);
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
    }
}
