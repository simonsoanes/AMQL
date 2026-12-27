using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Amql.Inference;

/// <summary>
/// A batch step on the visit path whose rows share the weight reads: B sequences'
/// tokens walk the schedule together as rows 0..B-1 of the engine's scratch
/// (GpuEngine.VisitBatch.cs decides when; docs/depth-ops.md, "Batches").
/// <para>
/// Shared, one launch for the B rows: the embedding, every depth mix (with the
/// norm fused after it), the message gates, the attention's projections, the
/// output projection (its residual conv in the GEMV's epilogue, each row on its
/// own sequence's history), the router's projection, the final norm, the head and
/// its softcap. The projections run on the B-row form of the step's GEMV
/// (<c>amqe_steps_*</c> in amql_depth.cu): a weight chunk is loaded once and
/// dotted with every row's input, each row's sums added in the lone step's order,
/// so a row's results are the lone step's to the bit.
/// </para>
/// <para>
/// Once a sequence, on its row of the scratch, with the lone step's own launches:
/// the queries' prep with the key and value rows (their convs and the slot's
/// write), the attention over the slot, the experts (routing inside their first
/// kernel) and the FFN's residual conv with its history.
/// </para>
/// <para>
/// This file mirrors <see cref="DepthVisit"/>, <see cref="DepthVisits"/> and
/// <see cref="DepthHead"/> for B step rows: a change to a step's launches there
/// needs the same change here (VisitBatchGpuTests holds the two equal to the
/// bit). Not taken here, so a batch of them runs queued (each sequence's own
/// graph in turn): single-branch layers and a state loop, a multi-stream
/// residual, residual steering.
/// </para>
/// </summary>
public sealed partial class GpuEngine
{
    /// <summary>False queues each sequence's own step in a batch instead of sharing the rows' launches
    /// (<c>AMQL_GPU_SHARED_STEPS=0</c>): the same rows, every weight read once a sequence.</summary>
    public bool ShareBatchRows { get; set; } = Environment.GetEnvironmentVariable("AMQL_GPU_SHARED_STEPS")?.Trim() is not "0";

    /// <summary>Why this plan's batch steps run queued, each sequence's own step in turn, instead of
    /// sharing their launches; null when they share. Not a refusal to batch (<see cref="BatchRefusal"/>).</summary>
    public string? SharedBatchRefusal
    {
        get
        {
            if (_visits is not { } vd)
            {
                return null;
            }
            if (vd.StateLoop is not null || vd.Layers.Any(l => l.Branch is not null))
            {
                return "single-branch layers or a state loop step one sequence a launch";
            }
            if (vd.StreamRead is not null || vd.Layers.Any(l => l.Stream is not null))
            {
                return "a multi-stream residual steps one sequence a launch";
            }
            return null;
        }
    }

    /// <summary>Batch steps whose rows shared their launches (counted in <see cref="VisitBatchesTogether"/> too),
    /// and how many of those replayed a captured graph.</summary>
    public long VisitBatchesShared { get; private set; }
    public long VisitBatchesSharedReplayed { get; private set; }

    /// <summary>Whether a batch of this engine's steps shares its rows' launches now.</summary>
    private bool VisitStepsShare => ShareBatchRows && VisitStepsPlain && _steering is null && SharedBatchRefusal is null;

    // ── the batch's buffers ───────────────────────────────────────────────────

    private IntPtr _rowsPositions;      // device: MaxBatch positions, row b's at + 4b
    private IntPtr _rowsLogits;         // device: MaxBatch x vocabulary
    private IntPtr _rowsLoopMessages;   // device: a pass's gate messages, [queries][MaxBatch][d]

    private void EnsureRowsBuffers()
    {
        var vd = _visits!;
        if (_rowsPositions != IntPtr.Zero)
        {
            return;
        }
        _rowsLogits = Alloc((long)MaxBatch * vd.Vocab * 4);
        if (vd.LoopQueries != IntPtr.Zero)
        {
            _rowsLoopMessages = Alloc((long)vd.LoopQueryCount * MaxBatch * _hidden * 4);
        }
        _rowsPositions = Alloc(MaxBatch * 4);
    }

    // ── captured batch steps ──────────────────────────────────────────────────

    /// <summary>A batch's captured step: its launches hold each row's sequence's buffers, so it is the
    /// graph of those sequences in that order, until one of them moves its rows.</summary>
    private sealed class RowsGraph
    {
        public required DepthSequence[] Rows { get; init; }
        public IntPtr Graph;
        public long Used;
    }

    private readonly List<RowsGraph> _rowsGraphs = new();
    private long _rowsGraphClock;
    private const int RowsGraphLimit = 12;

    private readonly ConditionalWeakTable<DepthSequence, StrongBox<long>> _rowsSerial = new();
    private long _rowsNextSerial;

    // A sequence's place in a batch's row order: the order it first stepped in a batch, so the same
    // sequences take the same rows (and their graph) however the caller orders them.
    private long RowsSerial(DepthSequence s) => _rowsSerial.GetValue(s, _ => new StrongBox<long>(_rowsNextSerial++)).Value;

    /// <summary>Frees the batch graphs that hold this sequence's buffers (all of them for null).</summary>
    private void DropRowsGraphs(DepthSequence? s)
    {
        for (int i = _rowsGraphs.Count - 1; i >= 0; i--)
        {
            var g = _rowsGraphs[i];
            if (s is not null && Array.IndexOf(g.Rows, s) < 0)
            {
                continue;
            }
            if (g.Graph != IntPtr.Zero)
            {
                Native.amqe_sync(_engine);
                Native.amqe_pass_free(g.Graph);
            }
            _rowsGraphs.RemoveAt(i);
        }
    }

    private RowsGraph? FindRowsGraph(DepthSequence[] rows)
    {
        foreach (var g in _rowsGraphs)
        {
            if (g.Rows.AsSpan().SequenceEqual(rows))
            {
                return g;
            }
        }
        return null;
    }

    // ── the step ──────────────────────────────────────────────────────────────

    /// <summary>One token for each of the sequences, their rows sharing the schedule's launches;
    /// sequence i's logits are <see cref="HostLogits"/>(i), each the lone step's to the bit.</summary>
    private void DepthStepShared(IReadOnlyList<GpuSequence> seqs, ReadOnlySpan<int> tokens)
    {
        int b = seqs.Count;
        var vd = _visits!;
        // Room first: a slot that grows waits for the device and drops the graphs that hold its rows.
        for (int i = 0; i < b; i++)
        {
            DepthRoom(seqs[i], seqs[i].Position + 1L);
        }
        EnsureRowsBuffers();
        // Row c of the scratch is the caller's sequence order[c].
        var order = Enumerable.Range(0, b).ToArray();
        var serial = new long[b];
        for (int i = 0; i < b; i++)
        {
            serial[i] = RowsSerial(seqs[i].Depth!);
        }
        Array.Sort(serial, order);
        var rows = new DepthSequence[b];
        for (int c = 0; c < b; c++)
        {
            rows[c] = seqs[order[c]].Depth!;
            Marshal.WriteInt32(_visitBatchHost, c * 4, tokens[order[c]]);
            Marshal.WriteInt32(_visitBatchHost, (MaxBatch + c) * 4, seqs[order[c]].Position);
        }
        // A set of sequences seen for the first time runs its launches directly; the second time its
        // step is captured, and replayed from then on (a capture costs more than a few direct steps).
        var graph = UseGraphs ? FindRowsGraph(rows) : null;
        bool capture = graph is not null && graph.Graph == IntPtr.Zero;
        if (capture)
        {
            Check(Native.amqe_sync(_engine), "capture");
        }
        Check(Native.amqe_copy_async(_engine, vd.W.Tokens, _visitBatchHost, (nuint)(b * 4), 1), "tokens");
        Check(Native.amqe_copy_async(_engine, _rowsPositions, _visitBatchHost + MaxBatch * 4, (nuint)(b * 4), 1), "positions");
        if (graph is null)
        {
            DepthRecordRows(rows);
            if (UseGraphs)
            {
                if (_rowsGraphs.Count >= RowsGraphLimit)
                {
                    var oldest = _rowsGraphs.MinBy(g => g.Used)!;
                    if (oldest.Graph != IntPtr.Zero)
                    {
                        // Queued behind this step's launches: the graph is free once the stream has passed it.
                        Check(Native.amqe_sync(_engine), "step");
                        Native.amqe_pass_free(oldest.Graph);
                    }
                    _rowsGraphs.Remove(oldest);
                }
                _rowsGraphs.Add(new RowsGraph { Rows = rows, Used = ++_rowsGraphClock });
            }
        }
        else
        {
            if (capture)
            {
                Check(Native.amqe_pass_begin(_engine), "capture");
                try
                {
                    DepthRecordRows(rows);
                }
                catch
                {
                    if (Native.amqe_pass_end(_engine, out var broken) == 0)
                    {
                        Native.amqe_pass_free(broken);
                    }
                    throw;
                }
                Check(Native.amqe_pass_end(_engine, out var pass), "capture");
                graph.Graph = pass;
            }
            graph.Used = ++_rowsGraphClock;
            Check(Native.amqe_pass_run(_engine, graph.Graph), "step");
            VisitBatchesSharedReplayed++;
        }
        long row = (long)vd.Vocab * 4;
        for (int c = 0; c < b; c++)
        {
            Check(Native.amqe_copy_async(_engine, _hostLogits + (nint)(order[c] * row), _rowsLogits + (nint)(c * row), (nuint)row, 2), "logits");
        }
        Check(Native.amqe_sync(_engine), "step");
        foreach (var seq in seqs)
        {
            seq.Position++;
        }
        LastBatchLoopPasses = null;
        VisitBatchesTogether++;
        VisitBatchesShared++;
        _lastRows = b;
    }

    // ── the walk for B step rows ──────────────────────────────────────────────

    private IntPtr RowPosition(int row) => _rowsPositions + row * 4;

    /// <summary><see cref="DepthRecord"/> for B step rows: row r is <paramref name="rows"/>[r]'s token, at
    /// its position, over its slots; the logits land in the batch's logits buffer, a row each.</summary>
    private void DepthRecordRows(DepthSequence[] rows)
    {
        var vd = _visits!;
        var W = vd.W;
        int B = rows.Length, d = _hidden;
        IntPtr h = W.H[0];
        var embed = vd.Embed;
        Check(DepthNative.amqe_embed_rows(_engine, ref embed, W.Tokens, vd.EmbedNorm, vd.EmbedNormed ? 1 : 0, vd.EmbedEps, h, B), "embed");
        Prefetch(1, AttentionMatrices(vd.Layers[vd.Schedule[0].Layer]));
        var walk = new DepthWalk { H = h };
        var loop = _plan.DepthLoop;
        bool loopMix = vd.LoopQueries != IntPtr.Zero;
        for (int v = 0; v < vd.Schedule.Count; v++)
        {
            var visit = vd.Schedule[v];
            if (loop is not null && visit.Layer == loop.Start)
            {
                if (visit.Pass == 0)
                {
                    walk.Saved = walk.H;
                    walk.SavedBank = walk.Bank.ToList();
                }
                else
                {
                    walk.MessageBank = walk.Bank.Skip(walk.SavedBank!.Count + loop.SkipBlocks).ToList();
                    walk.MessageOut = walk.H;
                    walk.H = walk.Saved;
                    walk.Bank = walk.SavedBank.ToList();
                    if (loopMix)
                    {
                        // Every gate's message of the pass, [layer gates][B][d], from one mix.
                        Mix(walk.MessageBank, walk.MessageOut, vd.LoopQueries, vd.LoopQueryCount, _rowsLoopMessages, B, vd.LoopMixEps);
                    }
                }
            }
            var L = vd.Layers[visit.Layer];
            IntPtr messages = IntPtr.Zero;
            if (visit.Pass > 0 && L.GateSites is { } sites)
            {
                if (loopMix && vd.LoopQueryRow[visit.Layer] >= 0)
                {
                    messages = At(_rowsLoopMessages, (long)vd.LoopQueryRow[visit.Layer] * B * d);
                }
                else
                {
                    Mix(walk.MessageBank!, walk.MessageOut, L.GateQueries, sites.Length, W.Msg, B, L.GateMixEps);
                    messages = W.Msg;
                }
            }
            var next = v + 1 < vd.Schedule.Count ? vd.Layers[vd.Schedule[v + 1].Layer] : null;
            walk.H = DepthVisitRows(L, rows, visit.CacheSlot, walk.H, walk.Bank, messages, W.H[v + 1], next);
        }
        // The final norm (of the bank's mix under a block residual), the head and its softcap.
        if (_plan.BlockResidual is not null)
        {
            Mix(walk.Bank, walk.H, vd.OutputQuery, 1, W.Mixed, B, vd.OutputMixEps, [vd.FinalNorm], [W.Normed], vd.FinalEps);
        }
        else
        {
            Norms(B, vd.FinalEps, (walk.H, vd.FinalNorm, W.Normed));
        }
        StepsProj(B, (vd.Head, W.Normed, _rowsLogits));
        if (vd.Softcap is { } cap)
        {
            Check(DepthNative.amqe_softcap(_engine, _rowsLogits, (long)B * vd.Vocab, cap), "softcap");
        }
        Check(DepthNative.amqe_l2_join(_engine), "prefetch");
    }

    private void StepsProj(int B, params (DepthMat M, IntPtr X, IntPtr Y)[] list)
    {
        Check(StepsNative.amqe_steps_projections(_engine, list.Select(p => p.M).ToArray(), list.Select(p => p.X).ToArray(),
            list.Select(p => p.Y).ToArray(), list.Length, B, 0, null, null, 0f, 0), "projections");
    }

    private void StepsProjNormed(int B, float eps, bool keepFirst, params (DepthMat M, IntPtr X, IntPtr Y, IntPtr W, IntPtr Out)[] list)
    {
        Check(StepsNative.amqe_steps_projections(_engine, list.Select(p => p.M).ToArray(), list.Select(p => p.X).ToArray(),
            list.Select(p => p.Y).ToArray(), list.Length, B, 1, list.Select(p => p.W).ToArray(), list.Select(p => p.Out).ToArray(), eps,
            keepFirst ? 1 : 0), "projections");
    }

    private void StepsGates(DepthLayer L, int[] which, IntPtr[] h, IntPtr messages, IntPtr[] output, int B)
    {
        var vd = _visits!;
        long td = (long)B * _hidden;
        var m = which.Select(g => At(messages, g * td)).ToArray();
        Check(StepsNative.amqe_steps_message_gates(_engine, which.Length, h, m, output,
            which.Select(g => L.Down[g]).ToArray(), which.Select(g => L.Forget[g]).ToArray(), which.Select(g => L.Gain[g]).ToArray(),
            vd.W.Cat, vd.W.GateVec, vd.W.Rows, B, _hidden, L.GateRank, L.GateEps), "message gates");
    }

    /// <summary><see cref="DepthVisit"/> for B step rows: the same ops in the same order, the launches that
    /// read only weights and scratch made once for the rows, those on a sequence's slot once a row.</summary>
    private IntPtr DepthVisitRows(DepthLayer L, DepthSequence[] rows, int cacheSlot, IntPtr h, List<IntPtr> bank, IntPtr messages,
        IntPtr output, DepthLayer? next)
    {
        var vd = _visits!;
        var W = vd.W;
        int B = rows.Length, d = _hidden;
        long td = (long)B * d;
        int Gate(string site) => L.GateSites is { } sites && messages != IntPtr.Zero ? Array.IndexOf(sites, site) : -1;

        // The attention's inputs.
        IntPtr xq = h, xk = h, xv = h;
        bool normed = false;
        bool single = !L.SeparateInputs;
        if (L.MixerQueries != IntPtr.Zero)
        {
            bool fuse = messages == IntPtr.Zero && (L.MixerCount == 3 || single);
            IntPtr[]? w = fuse ? (L.MixerCount == 3 ? [L.QNorm, L.KNorm, L.VNorm] : [L.QNorm]) : null;
            IntPtr[]? o = fuse ? (L.MixerCount == 3 ? [W.Nq, W.Nk, W.Nv] : [W.Nq]) : null;
            Mix(bank, h, L.MixerQueries, L.MixerCount, W.Mixed, B, L.MixerMixEps, w, o, L.AttnEps);
            normed = fuse;
            xq = W.Mixed;
            xk = L.MixerCount == 3 ? At(W.Mixed, td) : W.Mixed;
            xv = L.MixerCount == 3 ? At(W.Mixed, 2 * td) : W.Mixed;
        }
        {
            var sites = new List<int>();
            var ins = new List<IntPtr>();
            var outs = new List<IntPtr>();
            foreach (var (site, x, to) in new[] { ("q", xq, W.Xq), ("k", xk, W.Xk), ("v", xv, W.Xv) })
            {
                if (Gate(site) is >= 0 and var g)
                {
                    sites.Add(g);
                    ins.Add(x);
                    outs.Add(to);
                }
            }
            if (sites.Count > 0)
            {
                StepsGates(L, sites.ToArray(), ins.ToArray(), messages, outs.ToArray(), B);
                if (Gate("q") >= 0) xq = W.Xq;
                if (Gate("k") >= 0) xk = W.Xk;
                if (Gate("v") >= 0) xv = W.Xv;
                normed = false;
            }
        }
        IntPtr qIn, kIn, vIn;
        IntPtr qW = IntPtr.Zero, kW = IntPtr.Zero, vW = IntPtr.Zero;
        bool selfNorm = !normed;
        if (normed)
        {
            qIn = W.Nq;
            kIn = L.MixerCount == 3 ? W.Nk : W.Nq;
            vIn = L.MixerCount == 3 ? W.Nv : W.Nq;
        }
        else if (single && xq == xk && xq == xv)
        {
            (qIn, kIn, vIn) = (xq, xq, xq);
            qW = kW = vW = L.QNorm;
        }
        else
        {
            (qIn, kIn, vIn) = (xq, xk, xv);
            (qW, kW, vW) = (L.QNorm, L.KNorm, L.VNorm);
        }
        IntPtr qOut = W.Nq, kOut = kIn == qIn && kW == qW ? W.Nq : W.Nk, vOut = vIn == qIn && vW == qW ? W.Nq : vIn == kIn && vW == kW ? kOut : W.Nv;

        // The attention's projections: one launch, each weight read once for the B rows.
        var qGroup = new List<(DepthMat, IntPtr, IntPtr)> { (L.Wq, qIn, W.Q) };
        if (L.Rel is { } rel) qGroup.Add((rel, qIn, W.R));
        if (L.SinkProj is { } sinkProj) qGroup.Add((sinkProj, qIn, W.Sinks));
        if (L.OutGate is { } outGate) qGroup.Add((outGate, qIn, W.Gate));
        var kvGroup = new List<(DepthMat, IntPtr, IntPtr, IntPtr, IntPtr)> { (L.Wk, kIn, W.K, kW, kOut), (L.Wv, vIn, W.V, vW, vOut) };
        if (L.KTaps is { } kTaps) kvGroup.Add((kTaps, kIn, W.KDyn, kW, kOut));
        if (L.VTaps is { } vTaps) kvGroup.Add((vTaps, vIn, W.VDyn, vW, vOut));
        if (selfNorm)
        {
            StepsProjNormed(B, L.AttnEps, false, qGroup.Select(p => (p.Item1, p.Item2, p.Item3, qW, qOut)).Concat(kvGroup).ToArray());
        }
        else
        {
            StepsProj(B, qGroup.Concat(kvGroup.Select(p => (p.Item1, p.Item2, p.Item3))).ToArray());
        }
        Prefetch(1, L.Wo);

        // Each sequence's own: its queries' prep and its key and value rows, then its attention over its slot.
        int qDim = L.Heads * L.HeadDim, relDim = L.Heads * L.RelRank, taps = L.KvHeads * L.ConvKernel, hd = L.HeadDim;
        IntPtr sinks = L.SinkProj is not null ? W.Sinks : L.SinkStatic;
        int sinkStride = L.SinkProj is not null ? L.Heads : 0;
        for (int r = 0; r < B; r++)
        {
            var slot = rows[r].Slots[cacheSlot];
            var kv = slot.Kv;
            IntPtr pos = RowPosition(r);
            Check(DepthNative.amqe_step_prep(_engine, At(W.Q, (long)r * qDim), L.QScale, L.HeadDim, L.QkClip,
                L.Rel is null ? IntPtr.Zero : At(W.R, (long)r * relDim), L.RelScale, L.RelRank, L.RelClip, L.Heads, L.LogScale, L.Floor, L.Alpha,
                ref kv, At(W.K, (long)r * slot.C), At(W.V, (long)r * slot.C), At(W.KDyn, (long)r * taps), At(W.VDyn, (long)r * taps),
                L.KConv, L.VConv, slot.KHist, slot.VHist,
                L.KMode, L.VMode, slot.C, L.HeadDim, L.ConvKernel, L.KvHeads, 1, L.QkClip, L.VNormOn, L.VEps, pos), "queries, keys and values");
        }
        for (int r = 0; r < B; r++)
        {
            var kv = rows[r].Slots[cacheSlot].Kv;
            int splits = DepthNative.amqe_depth_attention_splits(kv.Cap, kv.Ring);
            Check(DepthNative.amqe_depth_attention_merged(_engine, At(W.Q, (long)r * qDim), At(W.R, (long)r * relDim), L.RelTable, W.Rb, ref kv,
                rows[r].Part, L.Heads, L.KvHeads, hd, L.RelRank, L.Extent, L.Window, splits, L.Scale, 1, 0, RowPosition(r),
                At(W.SplitCounts, (long)r * L.Heads), sinkStride > 0 ? At(sinks, (long)r * sinkStride) : sinks, sinkStride,
                L.OutGate is null ? IntPtr.Zero : At(W.Gate, (long)r * qDim), At(W.Tmp, (long)r * qDim)), "attention");
        }
        if (L.OpensBlock)
        {
            bank.Add(h);
        }
        // The output projection for the B rows, each row's residual conv over its own sequence's history.
        var wo = L.Wo;
        var positions = Enumerable.Range(0, B).Select(RowPosition).ToArray();
        Check(StepsNative.amqe_steps_projection_conv(_engine, ref wo, W.Tmp, W.Attn, B, L.MixerConv,
            rows.Select(s => s.Slots[cacheSlot].MixerHist).ToArray(), L.OpensBlock ? IntPtr.Zero : h, W.Res, L.MixerConvKernel, positions),
            "output projection and mixer conv");

        // The FFN's input.
        int ffnGate = Gate("ffn");
        IntPtr ffnIn = W.Res;
        bool ffnNormed = false;
        if (L.FfnQueries != IntPtr.Zero)
        {
            bool fuse = ffnGate < 0;
            Mix(bank, W.Res, L.FfnQueries, 1, W.FfnIn, B, L.FfnMixEps, fuse ? [L.FfnNorm] : null, fuse ? [W.Normed] : null, L.FfnEps);
            ffnNormed = fuse;
            ffnIn = W.FfnIn;
        }
        if (ffnGate >= 0)
        {
            StepsGates(L, [ffnGate], [ffnIn], messages, [W.FfnGated], B);
            ffnIn = W.FfnGated;
        }
        if (ffnNormed)
        {
            StepsProj(B, (L.Router, W.Normed, W.RouterLogits));
        }
        else
        {
            StepsProjNormed(B, L.FfnEps, true, (L.Router, ffnIn, W.RouterLogits, L.FfnNorm, W.Normed));
        }
        // Each sequence's experts (it routes inside their first kernel) on its row.
        var gu = L.GateUp;
        var dn = L.DownExperts;
        for (int r = 0; r < B; r++)
        {
            Check(DepthNative.amqe_packed_experts(_engine, ref gu, ref dn, L.Experts, d, L.Width, L.TopK, L.GateCap, L.UpCap,
                At(W.Normed, (long)r * d), 1, At(W.Idx, (long)r * L.TopK), At(W.Wt, (long)r * L.TopK), At(W.Act, (long)r * L.TopK * L.Width),
                At(W.ExpertPart, (long)r * L.TopK * d), IntPtr.Zero, W.Order, W.Offsets, W.GroupOrder, W.Groups,
                At(W.RouterLogits, (long)r * L.Experts), L.SelectionBias, L.RouteScale), "experts");
        }
        if (next is not null)
        {
            Prefetch(1, AttentionMatrices(next));
        }
        // Each sequence's FFN conv over its own history.
        for (int r = 0; r < B; r++)
        {
            Check(DepthNative.amqe_residual_conv_parts(_engine, At(W.ExpertPart, (long)r * L.TopK * d), At(W.Wt, (long)r * L.TopK), L.TopK,
                L.FfnConv, rows[r].Slots[cacheSlot].FfnHist, At(W.Res, (long)r * d), At(output, (long)r * d), d, L.FfnConvKernel, 1,
                RowPosition(r)), "ffn conv");
        }
        return output;
    }

    private static class StepsNative
    {
        private const string Lib = "amql_cuda";

        [DllImport(Lib)] public static extern int amqe_steps_projections(IntPtr e, DepthMat[] m, IntPtr[] x, IntPtr[] y, int n, int rows,
            int normed, IntPtr[]? normW, IntPtr[]? normOut, float eps, int keepFirst);
        [DllImport(Lib)] public static extern int amqe_steps_projection_conv(IntPtr e, ref DepthMat m, IntPtr x, IntPtr y, int rows,
            IntPtr w, IntPtr[] hist, IntPtr add, IntPtr output, int k, IntPtr[] pos);
        [DllImport(Lib)] public static extern int amqe_steps_message_gates(IntPtr e, int n, IntPtr[] h, IntPtr[] m, IntPtr[] output,
            DepthMat[] down, DepthMat[] forget, DepthMat[] gain, IntPtr cat, IntPtr g, int stride, int rows, int d, int rank, float eps);
    }
}
