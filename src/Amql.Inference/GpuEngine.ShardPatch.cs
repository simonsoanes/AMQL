using System.Diagnostics;
using System.Globalization;
using Amql.Inference.Distributed;

namespace Amql.Inference;

// ── a distributed model's weight patch changed while it serves (docs/tensor-parallel.md, "Weight patches") ──
//
// A LoRA added to or taken from a model spread over nodes changes every node's slices of the tensors it updates.
// The change goes in two steps, so that no pass ever runs some nodes on the old weights and some on the new:
//
//   prepare  The coordinator builds its own changed buffers beside its serving weights (PrepareTargeted: only the
//            buffers a changed tensor went into; else the whole shard staged beside, StageShard), then asks every
//            worker the same (TpCallKind.PatchPrepare), the patch's bytes after the operation (TpPatchWire: a LoRA's
//            factors). Each worker builds its own the same way, from its own copy of the container and its own
//            slices, and holds them. A node that cannot (another layout, no room for a staged copy) declines without
//            changing anything; every node then lets its prepared buffers go and the old weights go on serving.
//   apply    In the coordinator's device turn, between passes (ITpCoordinatorLinks.Between holds the links, so no
//            pass is under way and none begins): the coordinator copies its buffers in, then every worker does
//            (TpCallKind.PatchApply), each before any later operation, and the coordinator waits for every one.
//            The first pass after it runs the new weights on every node. Only device-to-device copies run here; a
//            node whose copy fails fails the cluster (its weights are a mix), as a failed in-place copy fails a local
//            model.
//
// A worker runs its operations one at a time, so while the workers prepare, the model's passes wait (the
// coordinator holds the links for the question): a LoRA change on a distributed model pauses its replies for the
// workers' build, where a local model's build runs beside its replies.

public sealed partial class GpuEngine
{
    // A worker's prepared change, held between PatchPrepare and PatchApply or PatchDrop.
    private PreparedPatch? _tpPendingPatch;
    private StagedWeights? _tpPendingStaged;

    /// <summary>Why this engine's weight patch cannot be changed while it serves across its nodes
    /// (<see cref="PrepareClusterPatch"/>), or null when it can: only a coordinator's, built from a store.</summary>
    public string? ClusterPatchRefusal =>
        _shard is null ? "not a distributed engine (a local engine's weights change through PreparePatch or StageWeights)"
        : !_shard.IsCoordinator ? "a worker's weights change from its coordinator"
        : _disposed ? "the engine is disposed"
        : _visits is not null ? "the engine runs by visits"
        : _builtStore is null || _weightAllocations.Count == 0 ? "the engine recorded no weight buffers"
        : _builtWithAddedDeltas ? "deltas were added beside the patch"
        : null;

    /// <summary>A change of a distributed engine's weight patch, prepared on every node (<see cref="PrepareClusterPatch"/>):
    /// put in place with <see cref="ApplyClusterPatch"/>; disposed unapplied, every node lets it go.</summary>
    public sealed class ClusterPatch : IDisposable
    {
        internal GpuEngine Engine { get; init; } = null!;
        internal PreparedPatch? Own { get; init; }
        internal StagedWeights? OwnStaged { get; init; }
        internal WeightPatch? Patch { get; init; }
        internal bool Applied { get; set; }
        internal bool Held { get; set; } = true;

        /// <summary>"patched" when every node rewrites only the buffers the change touches, else "staged" (some node
        /// rebuilt its whole shard beside its serving weights).</summary>
        public string Mode => Nodes.All(n => n.Mode == "patched") ? "patched" : "staged";

        /// <summary>Each node's part, the coordinator first: how it took the change, the buffers and bytes it rewrites
        /// (when patched), and why it did not patch (when staged).</summary>
        public IReadOnlyList<(int Node, string Mode, int Buffers, long Bytes, string? Why)> Nodes { get; init; } = [];

        /// <summary>Device buffers and bytes the change rewrites on every node together (staged nodes count none).</summary>
        public int Buffers => Nodes.Sum(n => n.Buffers);
        public long Bytes => Nodes.Sum(n => n.Bytes);

        /// <summary>Tensors whose patched values change.</summary>
        public int Tensors { get; init; }

        /// <summary>How long preparing took, every node's build included (the model's passes waited for the workers').</summary>
        public TimeSpan Built { get; init; }

        /// <summary>Why some node did not rewrite only the changed buffers, or null.</summary>
        public string? NotPatched => Nodes.Where(n => n.Why is not null) is var why && why.Any()
            ? string.Join("; ", why.Select(n => $"node {n.Node}: {n.Why}")) : null;

        public void Dispose()
        {
            if (Held && !Applied)
            {
                Held = false;
                try
                {
                    Engine._shard?.Coordinator?.Call(new TpCall(TpCallKind.PatchDrop, []));
                }
                catch (Exception e) when (e is TpException or ObjectDisposedException)
                {
                    // The cluster has ended: the workers' prepared buffers went with it.
                }
            }
            Own?.Dispose();
            OwnStaged?.Dispose();
        }
    }

    /// <summary>
    /// Prepares this coordinator's model, on every node, to run under <paramref name="weights"/>'s patch in place of the
    /// one it was built with (a LoRA added, replaced or taken away): each node builds the buffers it changes beside its
    /// serving weights, which go on serving. Only the patch is taken from <paramref name="weights"/>: each node reads its
    /// own store through its own slices. Throws <see cref="WeightLayoutException"/> when a node's buffers would change
    /// form, <see cref="InvalidOperationException"/> when a node cannot take it otherwise (no room for a staged copy, a
    /// refusal); nothing has changed on any node then. Call it outside the device turn.
    /// </summary>
    public ClusterPatch PrepareClusterPatch(WeightLoader weights)
    {
        if (ClusterPatchRefusal is { } refusal)
        {
            throw new InvalidOperationException($"the weight patch cannot be changed across the nodes: {refusal}");
        }
        if (weights.HasAddedDeltas)
        {
            throw new InvalidOperationException("the weight patch cannot be changed across the nodes: deltas were added beside the patch");
        }
        var tp = _shard!.Coordinator!;
        var patch = weights.Patch;
        var started = Stopwatch.StartNew();
        int tensors = WeightPatch.ChangedBetween(_builtPatch, patch).Count;
        var (own, staged, why) = PrepareShardWeights(patch);
        IReadOnlyList<TpAnswer> answers;
        try
        {
            byte[]? bytes = TpPatchWire.Encode(patch);
            if (bytes is { LongLength: > int.MaxValue })
            {
                throw new InvalidOperationException($"the weight patch is {bytes.LongLength:N0} bytes on the wire, more than a node takes");
            }
            answers = tp.Ask(new TpCall(TpCallKind.PatchPrepare, [], bytes?.Length ?? 0), bytes ?? ReadOnlyMemory<byte>.Empty);
        }
        catch
        {
            own?.Dispose();
            staged?.Dispose();
            throw;   // a failed ask has failed the links: the cluster has ended
        }
        var nodes = new List<(int, string, int, long, string?)>
        {
            own is not null ? (0, "patched", own.Buffers, own.Bytes, null) : (0, "staged", 0, 0L, why),
        };
        string? declined = null;
        bool layout = false;
        for (int i = 0; i < answers.Count; i++)
        {
            if (answers[i].Declined is { } no)
            {
                layout |= no.StartsWith(LayoutDecline, StringComparison.Ordinal);
                declined ??= $"{tp.Describe(i + 1)}: {(no.StartsWith(LayoutDecline, StringComparison.Ordinal) ? no[LayoutDecline.Length..] : no)}";
                continue;
            }
            nodes.Add(ParseAnswer(i + 1, answers[i].Text));
        }
        var prepared = new ClusterPatch
        {
            Engine = this, Own = own, OwnStaged = staged, Patch = patch, Nodes = nodes, Tensors = tensors, Built = started.Elapsed,
        };
        if (declined is not null)
        {
            prepared.Dispose();   // every node that prepared lets it go
            throw layout ? new WeightLayoutException(declined) : new InvalidOperationException(declined);
        }
        return prepared;
    }

    /// <summary>
    /// Puts a prepared change in place on every node, between passes: the coordinator's buffers, then every worker's,
    /// each before any later operation; returns once every node has. Call it in the device turn. A failure here fails
    /// the cluster (a node holds a mix of old and new weights).
    /// </summary>
    public TimeSpan ApplyClusterPatch(ClusterPatch prepared)
    {
        if (!ReferenceEquals(prepared.Engine, this) || prepared.Applied || !prepared.Held)
        {
            throw new InvalidOperationException("this change was not prepared on this engine, or is spent");
        }
        var tp = _shard!.Coordinator!;
        return tp.Between(() =>
        {
            var started = Stopwatch.StartNew();
            try
            {
                if (prepared.Own is { } own)
                {
                    ApplyPatch(own);
                }
                else
                {
                    ApplyWeights(prepared.OwnStaged!);
                    _builtPatch = prepared.Patch;
                }
            }
            catch (Exception e)
            {
                var failed = new TpException($"node 0 (the coordinator): putting the changed weights in place failed: {e.Message}", e);
                tp.Fault(failed);
                throw failed;
            }
            prepared.Applied = true;
            tp.Call(new TpCall(TpCallKind.PatchApply, []));   // waits for every worker; a failure fails the links
            return started.Elapsed;
        });
    }

    // Prefixed to a worker's decline when its buffers would change form (the coordinator raises WeightLayoutException).
    private const string LayoutDecline = "layout: ";

    // This node's part: the changed buffers rebuilt beside the serving ones, or the whole shard staged beside them.
    private (PreparedPatch? Own, StagedWeights? Staged, string? Why) PrepareShardWeights(WeightPatch? patch)
    {
        var loader = new WeightLoader(_builtStore!, patch).WithSliceTable(_builtSlices);
        if (_tpEmbedRows is not null && _shard!.Full.Embedding is { } embedding &&
            WeightPatch.ChangedBetween(_builtPatch, patch).Contains((embedding.Table.ObjectId, embedding.Table.TensorName)))
        {
            // The coordinator's embedding rows are read on the host (GpuEngine.Vocabulary.cs), not from a device buffer.
            throw new InvalidOperationException($"the change updates the embedding table '{embedding.Table.TensorName}', which this coordinator " +
                "reads on the host: load the model with it instead");
        }
        string? why;
        try
        {
            if (PrepareTargeted(loader, out why) is { } prepared)
            {
                return (prepared, null, null);
            }
        }
        catch (CudaException e)
        {
            why = $"rebuilding the changed buffers beside the old weights failed ({e.Message})";
        }
        try
        {
            return (null, StageShard(loader), why);
        }
        catch (CudaException e)
        {
            throw new InvalidOperationException($"node {_shard!.Node}: {why}, and the device has no room to build its shard's weights beside " +
                $"the serving ones ({e.Message}); load the model with the change instead", e);
        }
    }

    // The shard's weights built whole into memory of their own, as StageWeights builds a local engine's.
    private StagedWeights StageShard(WeightLoader weights)
    {
        var started = Stopwatch.StartNew();
        var shadow = new GpuEngine(_plan, weights, _shard, WeightBuild.Stage, null);
        try
        {
            CheckLayout(shadow._weightAllocations);
            Check(Native.amqe_sync(shadow._engine), "stage weights");
            return new StagedWeights(shadow, started.Elapsed);
        }
        catch
        {
            shadow.Dispose();
            throw;
        }
    }

    private static (int, string, int, long, string?) ParseAnswer(int node, string? text)
    {
        // "patched <buffers> <bytes>" or "staged <why>" (WorkerPreparePatch).
        var parts = (text ?? "").Split(' ', 3);
        return parts[0] == "patched" && parts.Length >= 3
            ? (node, "patched", int.Parse(parts[1], CultureInfo.InvariantCulture), long.Parse(parts[2], CultureInfo.InvariantCulture), null)
            : (node, "staged", 0, 0L, text is { Length: > 7 } ? text[7..] : "staged");
    }

    // A worker's PatchPrepare: the patch read whole off its link first (the coordinator is sending it), then its part
    // built and held. A decline changes nothing (the member stays in step).
    private string WorkerPreparePatch(int bytes)
    {
        byte[]? payload = bytes > 0 ? _shard!.Worker!.ReceivePayload(bytes) : null;
        DropPendingPatch();
        try
        {
            var patch = TpPatchWire.Decode(payload);
            var (prepared, staged, why) = PrepareShardWeights(patch);
            _tpPendingPatch = prepared;
            _tpPendingStaged = staged;
            _tpPendingFor = patch;
            return prepared is not null
                ? string.Create(CultureInfo.InvariantCulture, $"patched {prepared.Buffers} {prepared.Bytes}")
                : $"staged {why}";
        }
        catch (WeightLayoutException e)
        {
            throw new TpDeclinedException(LayoutDecline + $"node {_shard!.Node}: {e.Message}");
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            throw new TpDeclinedException($"node {_shard!.Node}: {e.Message}");
        }
    }

    private WeightPatch? _tpPendingFor;

    private void WorkerApplyPatch()
    {
        if (_tpPendingPatch is { } prepared)
        {
            ApplyPatch(prepared);
        }
        else if (_tpPendingStaged is { } staged)
        {
            ApplyWeights(staged);
            _builtPatch = _tpPendingFor;
        }
        else
        {
            throw new InvalidOperationException("no prepared weight change to apply");
        }
        DropPendingPatch();
    }

    private void DropPendingPatch()
    {
        _tpPendingPatch?.Dispose();
        _tpPendingStaged?.Dispose();
        _tpPendingPatch = null;
        _tpPendingStaged = null;
        _tpPendingFor = null;
    }
}
