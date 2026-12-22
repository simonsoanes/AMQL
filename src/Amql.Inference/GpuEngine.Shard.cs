using System.Runtime.InteropServices;
using Amql.Inference.Distributed;
using Amql.Vindex3;

namespace Amql.Inference;

// ── tensor parallelism (docs/tensor-parallel.md) ────────────────────────────────
//
// A distributed engine is an ordinary engine built over its node's sliced plan
// (fewer heads, narrower FFNs, nothing where it holds nothing; ShardSlicer) with a
// ShardRole. The local path is untouched: an engine without a role never reaches
// anything in this file but the null checks that route here.
//
// The coordinator (node 0) holds the embedding, every norm, the residual, the
// final norm and the head. Per layer it norms the residual, sends the operator's
// input to the workers that hold part of it, runs its own part meanwhile, adds
// the partial outputs and joins the residual, for the mixer and then the FFN.
// Workers mirror every sequence operation (TpCall), so their KV, positions and
// recurrent states follow the coordinator's without being sent; in a pass they
// wait for each held operator's input and return its partial. Steps run
// uncaptured: a graph cannot span an exchange.

public sealed partial class GpuEngine
{
    private readonly ShardRole? _shard;

    // The coordinator's holders of each layer's mixer and FFN (workers only).
    private int[][] _mixerHolders = [], _ffnHolders = [];

    internal bool NativeTp { get; private set; }
    internal bool PackTp { get; set; }
    private bool _packedPass;
    private IntPtr _packedScratch;

    // All conversions and copies use the engine stream, so a single scratch plane
    // serves both directions, including replies from multiple holders.
    private void TpRows(IntPtr dst, IntPtr src, int rows, bool send)
    {
        nuint bytes = (nuint)TpWire.RowBytes(rows, _hidden, _packedPass);
        if (!_packedPass)
        {
            Check(Native.amqe_copy_async(_engine, dst, src, bytes, send ? 2 : 1), "tp rows");
            return;
        }
        if (send)
        {
            Check(Native.amqe_tp_convert(_engine, _packedScratch, src, rows, _hidden, 1), "tp pack");
            Check(Native.amqe_copy_async(_engine, dst, _packedScratch, bytes, 2), "tp send");
        }
        else
        {
            Check(Native.amqe_copy_async(_engine, _packedScratch, src, bytes, 1), "tp receive");
            Check(Native.amqe_tp_convert(_engine, _packedScratch, dst, rows, _hidden, 0), "tp expand");
        }
    }

    // A received partial, before it is added.
    private IntPtr _tpScratch;

    // The coordinator's staged partials of an operator with several worker holders (the first is
    // _tpScratch), and which have come in the exchange under way.
    private IntPtr[] _tpStaged = [];
    private bool[] _tpReceived = [];

    // While a fork builds its copy: no mirroring of what it does inside.
    private bool _tpQuiet;

    // A worker's sequences, by the coordinator's ids.
    private readonly Dictionary<int, GpuSequence> _tpSequences = new();

    /// <summary>Whether this engine runs its model across several nodes.</summary>
    public bool IsDistributed => _shard is not null;

    /// <summary>The shard plan of a distributed engine, or null.</summary>
    public ShardPlan? Distribution => _shard?.Plan;

    /// <summary>Exact prefill is this distributed engine's default (its cluster chose it, see
    /// <see cref="ShardPlan.Defaults"/>): a session inherits the negotiated mode.
    /// False on every local engine.</summary>
    internal bool ExactPrefillByDefault { get; set; }

    /// <summary>Builds a node's engine over its sliced plan (<see cref="ShardSlicer"/>);
    /// <paramref name="weights"/> serves the slices (<see cref="WeightLoader.WithSlices"/>).</summary>
    internal static GpuEngine CreateShard(ShardRole role, ComponentOpPlan sliced, WeightLoader weights)
    {
        if (role.Full.RunsByVisit)
        {
            throw new UnsupportedOperatorException("tensor parallelism: a plan that runs by visit");
        }
        if (Unsupported(role.Full) is { } why)
        {
            throw new UnsupportedOperatorException($"tensor parallelism: the device engine cannot run this model ({why})");
        }
        if (role.IsCoordinator != (role.Coordinator is not null) || role.IsCoordinator == (role.Worker is not null))
        {
            throw new ArgumentException("a coordinator has coordinator links, a worker worker links", nameof(role));
        }
        long started = System.Diagnostics.Stopwatch.GetTimestamp();
        var engine = new GpuEngine(sliced, weights, role);
        if (Timing || Environment.GetEnvironmentVariable("AMQL_LOAD_TIMING") is "1")
        {
            Console.Error.WriteLine($"gpu-load: node {role.Node}'s shard on the device in {System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalSeconds:F2} s" +
                $" ({engine.DirectBytes / 1e9:F2} GB read straight to the device, {engine.DirectWaitSeconds:F2} s waiting on reads; {GatherStats.Describe()})");
        }
        return engine;
    }

    /// <summary>Settles what must be the same on every node, from the full plan, after
    /// the node's layers are uploaded.</summary>
    private void ShardSettle(ShardRole role)
    {
        var full = role.Full;
        NativeTp = role.Nvfp4 && Native.amqe_tp_nvfp4(_engine, 1) == 1;
        if (NativeTp && _hidden % 64 == 0)
        {
            _packedScratch = Alloc(TpWire.RowBytes(_chunkRows, _hidden, true));
        }
        _window = 0;
        RopeExtendsBeyond = null;
        foreach (var attn in full.Layers.Select(l => l.Attention).OfType<AttentionOp>())
        {
            if (attn.Window is { } w)
            {
                _window = Math.Max(_window, (int)w);
            }
            if (ExtensionOf(attn) is { } beyond && RopeFor(attn, extended: true) is not null)
            {
                RopeExtendsBeyond = Math.Min(RopeExtendsBeyond ?? long.MaxValue, beyond);
            }
        }
        if (role.IsCoordinator)
        {
            var plan = role.Plan;
            _mixerHolders = Enumerable.Range(0, plan.Layers).Select(l => plan.Holders(l, ffn: false).ToArray()).ToArray();
            _ffnHolders = Enumerable.Range(0, plan.Layers).Select(l => plan.Holders(l, ffn: true).ToArray()).ToArray();
            _expertHolders = Enumerable.Range(0, plan.Layers).Select(l => plan.Holders(l, ShardSlot.Experts).ToArray()).ToArray();
            // A device buffer per worker partial an operator may have staged at once (the first is the scratch).
            int most = _mixerHolders.Concat(_ffnHolders).Concat(_expertHolders).Select(h => h.Length).DefaultIfEmpty(0).Max();
            _tpStaged = new IntPtr[Math.Max(1, most)];
            _tpStaged[0] = _tpScratch;
            for (int k = 1; k < _tpStaged.Length; k++)
            {
                _tpStaged[k] = Alloc((long)_chunkRows * _hidden * 4);
            }
            _tpReceived = new bool[most];
            if (Enumerable.Range(0, plan.Layers).Any(plan.ExpertsFolded))
            {
                // A folded exchange's second partials, staged and summed apart from the first.
                _tpScratch2 = Alloc((long)_chunkRows * _hidden * 4);
                _tpStaged2 = new IntPtr[_tpStaged.Length];
                _tpStaged2[0] = _tpScratch2;
                for (int k = 1; k < _tpStaged2.Length; k++)
                {
                    _tpStaged2[k] = Alloc((long)_chunkRows * _hidden * 4);
                }
            }
        }
        if (_moePairs > 0)
        {
            _tpLocalIdx = Alloc((long)_chunkRows * _moePairs * 4);
        }
    }

    // ── routed experts divided by expert (docs/tensor-parallel.md, "Routed experts, by expert") ──
    //
    // The coordinator holds the router, its scales and every norm of the layer; it routes as one
    // engine does and sends the experts' input with the selection (each row's picks and their
    // final weights) as side data. Each holder runs the expert kernels over its own experts under
    // that selection, pairs of other experts skipped, and returns its part of the mixture; the
    // coordinator adds the parts in node order and joins as the single engine's unfused path does.

    // The coordinator's holders of each layer's experts (other than itself).
    private int[][] _expertHolders = [];

    // A holder's selection re-based to its own experts (amqe_moe_experts_range's scratch).
    private IntPtr _tpLocalIdx;

    // A folded exchange's second partials (the experts'), as _tpScratch and _tpStaged are the first's.
    private IntPtr _tpScratch2;
    private IntPtr[] _tpStaged2 = [];

    /// <summary>A coordinator's routing of a layer whose experts are divided (from the full plan).</summary>
    private sealed class TpRouteDevice
    {
        public required RoutedFfnOp Op { get; init; }
        public required DeviceMatrix Router { get; init; }
        public IntPtr RouterScale, ExpertScale;
        public (IntPtr W, IntPtr B, float Off, float Eps, int Kind)? DenseOut, RoutedIn, RoutedOut;
    }

    /// <summary>What a node uploads for a layer beyond its sliced plan: on the coordinator, the
    /// routing of a layer whose experts are divided (it may hold none of them).</summary>
    private void ShardUploadLayer(WeightLoader weights, ShardRole role, int i, LayerDevice ld)
    {
        ShardUploadIndexer(weights, role, i, ld);   // a block-sparse indexer of attention divided by head (GpuEngine.Indexed.cs)
        if (!role.IsCoordinator || !role.Plan.ExpertsDivided(i) || role.Full.Layers[i].Ffn?.Routed is not { } op)
        {
            return;
        }
        ld.TpRoute = new TpRouteDevice
        {
            Op = op,
            Router = Matrix(weights, op.Router, op.NumExperts, op.HiddenSize),
            RouterScale = OptionalVector(weights, op.RouterScale, op.HiddenSize),
            ExpertScale = OptionalVector(weights, op.ExpertScale, op.NumExperts),
            DenseOut = op.Hybrid?.DenseOut is { } n1 ? Norm(weights, n1) : null,
            RoutedIn = op.Hybrid?.RoutedIn is { } n2 ? Norm(weights, n2) : null,
            RoutedOut = op.Hybrid?.RoutedOut is { } n3 ? Norm(weights, n3) : null,
        };
        _moePairs = Math.Max(_moePairs, op.TopK);   // the selection's buffers, whatever it holds
    }

    /// <summary>A coordinator's routed FFN whose experts are divided: the dense FFN beside them
    /// (its own exchange), the routing, the experts' exchange with the selection, then the norms
    /// and the residual as the single engine's unfused path (<see cref="RoutedFfn"/>) runs them.</summary>
    private void ShardExperts(LayerDevice l, int i, int rows, float residualScale)
    {
        int hidden = _hidden;
        var route = l.TpRoute ?? throw new InvalidOperationException($"layer {i}: no routing on the coordinator");
        var op = route.Op;
        var plan = _shard!.Plan;
        IntPtr routerIn = _x, expertsIn = _moeIn;
        (IntPtr W, IntPtr B, float Off, float Eps, int Kind)? inNorm = null;
        if (l.MixerHc is not null)
        {
            // The gated residual's FFN read: the router and the experts read it
            // without a norm; the caller writes the joined branch back gated.
            routerIn = expertsIn = _hn;
        }
        else if (op.Hybrid is not null)
        {
            if (route.RoutedIn is { } routedIn && Plain(routedIn))
            {
                inNorm = routedIn;   // written as the router reads the residual, as on one engine
            }
            else if (route.RoutedIn is { } general)
            {
                ApplyNorm(general, _x, _moeIn, rows);
            }
            else
            {
                expertsIn = _x;
            }
        }
        else if (l.PreFfn is { } preFfn)
        {
            ApplyNorm(preFfn, _x, _moeIn, rows);
            routerIn = _moeIn;
        }
        else
        {
            expertsIn = _x;
        }
        IntPtr fIn = _x;
        bool folded = plan.ExpertsFolded(i);
        if (op.Hybrid is not null)
        {
            // The dense FFN beside the experts, divided by rows like any dense FFN.
            if (l.PreFfn is { } preFfn)
            {
                ApplyNorm(preFfn, _x, _hn, rows);
                fIn = _hn;
            }
            if (!folded)
            {
                Exchange(i, true, _ffnHolders[i], fIn, rows, _branch2, plan.Ffn(i, 0).Holds ? () => FfnPartial(l, rows, fIn, _branch2) : null);
            }
        }
        var nm = inNorm ?? default;
        Check(Native.amqe_moe_route(_engine, route.Router.Ptr, route.Router.Type, op.NumExperts, hidden, op.TopK, routerIn, hidden, rows,
            (float)(op.RouterInputNormEps ?? 0), route.RouterScale, route.ExpertScale,
            op.RoutingPolicy == ExpertRoutingPolicy.NormalisedOverSelected ? 1 : 0, _routeIdx, _routeW,
            inNorm is null ? IntPtr.Zero : nm.W, nm.Off, nm.Eps, _moeIn), "route");
        if (SelectionProbe is not null)
        {
            ProbeSelection(i, op, route.Router, route.RouterScale, route.ExpertScale, routerIn, rows);
        }
        long pairs = (long)rows * op.TopK * 4;
        if (folded)
        {
            // One exchange for both: the dense FFN's input, then the experts' input and the selection
            // as side data; each holder returns its dense partial, then its experts' partial. Each is
            // summed in node order apart from the other (the norms after them are not linear), so the
            // sums are the two exchanges' sums.
            bool ownDense = plan.Ffn(i, 0).Holds, ownExperts = plan.Experts(i, 0).Holds;
            Action? own = ownDense || ownExperts
                ? () =>
                {
                    if (ownDense)
                    {
                        FfnPartial(l, rows, fIn, _branch2);
                    }
                    else
                    {
                        Check(Native.amqe_memset(_engine, _branch2, 0, (nuint)((long)rows * hidden * 4)), "tp partial");
                    }
                    if (ownExperts)
                    {
                        ExpertsPartial(l, rows, expertsIn, _routeIdx, _routeW, _branch);
                    }
                    else
                    {
                        Check(Native.amqe_memset(_engine, _branch, 0, (nuint)((long)rows * hidden * 4)), "tp partial");
                    }
                }
                : null;
            Exchange(i, true, _ffnHolders[i], fIn, rows, _branch2, own, ShardSlot.Ffn,
                [(expertsIn, (long)rows * hidden * 4), (_routeIdx, pairs), (_routeW, pairs)], output2: _branch);
        }
        else
        {
            Exchange(i, true, _expertHolders[i], expertsIn, rows, _branch,
                plan.Experts(i, 0).Holds ? () => ExpertsPartial(l, rows, expertsIn, _routeIdx, _routeW, _branch) : null,
                ShardSlot.Experts, [(_routeIdx, pairs), (_routeW, pairs)]);
        }
        if (route.RoutedOut is { } routedNorm)
        {
            ApplyNorm(routedNorm, _branch, _branch, rows);
        }
        if (op.Hybrid is not null)
        {
            if (route.DenseOut is { } denseNorm)
            {
                ApplyNorm(denseNorm, _branch2, _branch2, rows);
            }
            Check(Native.amqe_add_scaled(_engine, _branch, _branch2, 1f, (long)rows * hidden), "experts and dense");
        }
        if (l.PostFfn is { } post)
        {
            ApplyNorm(post, _branch, _branch, rows);
        }
        if (l.MixerHc is not null)
        {
            return;   // the caller's gated write joins the branch to every stream
        }
        JoinResidual(l, _branch, residualScale, rows);
    }

    /// <summary>The node's part of a layer's experts over <paramref name="x"/> under the selection
    /// (<paramref name="idx"/>, <paramref name="wt"/>: every row's picks over all the layer's
    /// experts): <c>Σ weight · expert(x)</c> over the pairs of its own experts, written to
    /// <paramref name="output"/> (zero for a row that picked none of them).</summary>
    private void ExpertsPartial(LayerDevice l, int rows, IntPtr x, IntPtr idx, IntPtr wt, IntPtr output)
    {
        var moe = l.Moe ?? throw new InvalidOperationException("no experts on this node");
        var op = moe.Op;
        long t0 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        Check(Native.amqe_moe_experts_range(_engine, moe.GateUp.Ptr, moe.GateUp.Type, moe.GateUp.Scales, moe.GateUp.RowScale,
            moe.Down.Ptr, moe.Down.Type, moe.Down.Scales, moe.Down.RowScale,
            op.NumExperts, op.FirstExpert, _hidden, op.ExpertIntermediateSize, op.TopK, moe.Act,
            x, _hidden, rows, idx, wt, _tpLocalIdx, _moeOrder, _moeGroups, _moeGlu, _moeSlots, out int mixed), "experts");
        if (TpTiming)
        {
            // The host's time in the experts' call: its launches, and on the prompt path its wait for the grouping.
            TpTime(-rows, System.Diagnostics.Stopwatch.GetTimestamp() - t0, 0, 0, 0, "experts call on the host");
        }
        Check(Native.amqe_moe_finish(_engine, _moeSlots, wt, mixed != 0 ? 0 : op.TopK, _hidden, rows, IntPtr.Zero,
            IntPtr.Zero, 0, 0, IntPtr.Zero, 0, 0, IntPtr.Zero, 0, 0, output, 1f, 1f, 1), "experts join");
        if (moe.SharedGateUp is not null)
        {
            // The shared expert goes with the first expert share: every token passes
            // through it too, scaled by sigmoid(gate·x) where the layer carries one.
            int sInter = op.SharedExpert!.IntermediateSize;
            Linear(moe.SharedGateUp, x, _hidden, rows, _ffn, sInter, moe.SharedUpBias,
                act: moe.SharedAct, glu: moe.SharedGated, n: sInter, what: "shared up");
            Linear(moe.SharedDown!, _ffn, sInter, rows, _branch2, _hidden, moe.SharedDownBias, what: "shared down");
            if (moe.SharedGateW != IntPtr.Zero)
            {
                Check(Native.amqe_gate_rows(_engine, _branch2, moe.SharedGateW, x, rows, _hidden), "shared gate");
            }
            Check(Native.amqe_add_scaled(_engine, output, _branch2, 1f, (long)rows * _hidden), "shared join");
        }
    }

    private static bool AnyRouted(ComponentOpPlan plan) => plan.Layers.Any(l => l.Ffn?.Routed is not null);

    /// <summary>The rows a prompt chunk of this model takes (every node of a cluster alike).</summary>
    internal static int ChunkRowsFor(ComponentOpPlan full) => AnyRouted(full) ? MoeChunkRows : ChunkRows;

    private Exception NotDistributed(string what) =>
        new UnsupportedOperatorException($"tensor parallelism: {what} is not available on a distributed model");

    private void RefuseDistributed(string what)
    {
        if (_shard is not null)
        {
            throw NotDistributed(what);
        }
    }

    // ── the coordinator mirrors sequence operations ────────────────────────────

    /// <summary>Sends a sequence operation to the workers (coordinator only; nothing
    /// otherwise). Called after the operation succeeded here.</summary>
    private void Mirror(TpCallKind kind, GpuSequence? seq, int a = 0, int b = 0)
    {
        if (_shard?.Coordinator is not { } tp || _tpQuiet || (seq is not null && seq.TpId < 0))
        {
            return;
        }
        if (kind == TpCallKind.Release)
        {
            // Freeing must not fail: when the cluster has ended, the workers' sequences went with it.
            try
            {
                tp.Call(new TpCall(kind, seq is null ? [] : [seq.TpId], a, b));
            }
            catch (Exception e) when (e is TpException or ObjectDisposedException)
            {
                // The links are marked failed; the next pass reports it.
            }
            return;
        }
        tp.Call(new TpCall(kind, seq is null ? [] : [seq.TpId], a, b));
    }

    private void MirrorNew(GpuSequence seq)
    {
        if (_shard?.Coordinator is not { } tp)
        {
            return;
        }
        seq.TpId = tp.NextSequenceId();
        if (!_tpQuiet)
        {
            tp.Call(new TpCall(TpCallKind.New, [seq.TpId]));
        }
    }

    private GpuSequence ShardFork(GpuSequence source)
    {
        var tp = _shard!.Coordinator!;
        _tpQuiet = true;
        GpuSequence seq;
        try
        {
            seq = Fork(source);
        }
        finally
        {
            _tpQuiet = false;
        }
        try
        {
            tp.Call(new TpCall(TpCallKind.Fork, [source.TpId, seq.TpId]));
        }
        catch
        {
            _tpQuiet = true;
            try
            {
                Release(seq);
            }
            finally
            {
                _tpQuiet = false;
            }
            throw;
        }
        return seq;
    }

    // ── a coordinator's prefill, step and verify, uncaptured ────────────────────
    //
    // Once the workers have the operation they wait for its layers' inputs, so a
    // failure here after the call leaves them mid-pass: the links are then marked
    // failed and the engine refuses everything after.

    private float[] ShardPrefill(GpuSequence seq, ReadOnlySpan<int> tokens, bool produceLogits)
    {
        if (seq.Images is not null)
        {
            throw NotDistributed("a prompt with images");
        }
        foreach (int t in tokens)
        {
            if (t < 0)
            {
                throw new ArgumentException("a distributed model reads no images: every id is a token", nameof(tokens));
            }
        }
        var tp = _shard!.Coordinator!;
        int flags = (produceLogits ? 0 : TpCall.SkipHead) | (PackTp && !_exactPrefill ? TpCall.Packed : 0);
        var call = new TpCall(TpCallKind.Prefill, [seq.TpId], tokens.Length, flags);
        tp.Call(call);
        _packedPass = call.PackedRows;
        try
        {
            ChooseRope(seq, tokens.Length);
            using var keeping = KeepingPrefill();
            if (EnsureKv(seq, seq.Position + tokens.Length))
            {
                _graphReady = false;
            }
            var ids = tokens.ToArray();
            var handle = GCHandle.Alloc(ids, GCHandleType.Pinned);
            try
            {
                for (int start = 0, rows; start < ids.Length; start += rows)
                {
                    rows = Math.Min(_chunkRows, ids.Length - start);
                    Slide(seq, rows);
                    Check(Native.amqe_upload(_engine, _tokens, handle.AddrOfPinnedObject() + start * 4, (nuint)(rows * 4)), "tokens");
                    _tpTokenHost = handle.AddrOfPinnedObject() + start * 4;   // for lookups on the host
                    // The drafter on the coordinator reads the chunk's final-normed rows, as on one engine.
                    bool drafting = _mtp is not null ? seq.MtpValid : _drafter is not null && start + rows == ids.Length;
                    Forward(new[] { seq }, rows, head: produceLogits && start + rows == ids.Length, hidden: drafting);
                    if (!produceLogits && _keepHidden && start + rows == ids.Length)
                    {
                        KeepHeadRows(_x + (rows - 1) * _resWidth * 4, 1);
                    }
                    if (drafting)
                    {
                        CatchUp(seq, seq.Position, rows);
                    }
                    seq.Position += rows;
                }
            }
            finally
            {
                handle.Free();
            }
            Check(Native.amqe_sync(_engine), "prefill");
            seq.VerifyRows = 0;
            return produceLogits ? ReadLogits(0, fromDevice: true) : [];
        }
        catch (Exception e)
        {
            tp.Fault(e);
            throw;
        }
        finally
        {
            _packedPass = false;
            tp.EndPass();
        }
    }

    private void ShardStep(IReadOnlyList<GpuSequence> seqs, ReadOnlySpan<int> tokens)
    {
        int b = seqs.Count;
        if (b < 1 || b > MaxBatch || tokens.Length != b)
        {
            throw new ArgumentException($"a step takes 1 to {MaxBatch} sequences, one token each");
        }
        if (seqs.Distinct().Count() != b)
        {
            throw new ArgumentException("a sequence can only step once per pass");
        }
        var batch = seqs.ToArray();
        foreach (var seq in batch)
        {
            Live(seq);
            if (EnsureKv(seq, seq.Position + 1))
            {
                _graphReady = false;   // the segments hold the caches' addresses
            }
            Slide(seq, 1);
        }
        for (int i = 0; i < b; i++)
        {
            Marshal.WriteInt32(_hostToken, i * 4, tokens[i]);
        }
        var tp = _shard!.Coordinator!;
        tp.Call(new TpCall(TpCallKind.Step, batch.Select(s => s.TpId).ToArray()));
        _tpTokenHost = _hostToken;
        try
        {
            StepSegments(batch, () =>
            {
                Check(Native.amqe_copy_async(_engine, _tokens, _hostToken, (nuint)(b * 4), 1), "token");
                Forward(batch, b, head: true);
                Check(Native.amqe_copy_async(_engine, _hostLogits, _logits, (nuint)((long)b * _vocab * 4), 2), "logits");
            });
            Check(Native.amqe_sync(_engine), "step");
        }
        catch (Exception e)
        {
            tp.Fault(e);
            throw;
        }
        finally
        {
            tp.EndPass();
        }
        foreach (var seq in batch)
        {
            seq.Position++;
            seq.MtpValid = false;
            seq.VerifyRows = 0;
        }
        _lastRows = b;
        Kept(b);
    }

    private void ShardVerify(GpuSequence seq, ReadOnlySpan<int> tokens)
    {
        Live(seq);
        int n = tokens.Length;
        if (n < 1 || n > MaxDrafts + 1)
        {
            throw new ArgumentException($"a verify takes 1 to {MaxDrafts + 1} rows");
        }
        if (EnsureKv(seq, seq.Position + n + MaxDrafts))
        {
            _graphReady = false;
        }
        EnsureSnapshots(seq, n - 1);
        Slide(seq, n);
        for (int i = 0; i < n; i++)
        {
            Marshal.WriteInt32(_hostToken, i * 4, tokens[i]);
        }
        var tp = _shard!.Coordinator!;
        tp.Call(new TpCall(TpCallKind.Verify, [seq.TpId], n));
        _tpTokenHost = _hostToken;
        try
        {
            Check(Native.amqe_copy_async(_engine, _tokens, _hostToken, (nuint)(n * 4), 1), "tokens");
            bool drafting = _drafter is not null || (_mtp is not null && seq.MtpValid);   // Accept catches the drafter up
            Forward(new[] { seq }, n, head: true, allRows: true, hidden: drafting, snap: n > 1);
            Check(Native.amqe_copy_async(_engine, _hostLogits, _logits, (nuint)((long)n * _vocab * 4), 2), "logits");
            Check(Native.amqe_sync(_engine), "verify");
        }
        catch (Exception e)
        {
            tp.Fault(e);
            throw;
        }
        finally
        {
            tp.EndPass();
        }
        seq.VerifyFrom = seq.Position;
        seq.VerifyRows = n;
        seq.Position += n;
        _lastRows = n;
        Kept(n);
    }

    // ── a coordinator's layer ───────────────────────────────────────────────────

    /// <summary>One layer over the rows in <c>_x</c> on the coordinator: the norms and the
    /// residual here, each operator summed over the nodes that hold it.</summary>
    private void ShardLayer(LayerDevice l, int i, GpuSequence[] seqs, int rows, bool snap)
    {
        if (ResidualTap is not null || MixerInputTap is not null || QueryProbe is not null || _gramLayer >= 0)
        {
            throw NotDistributed("a residual tap, mixer tap, query probe or calibration");
        }
        int hidden = _hidden;
        float residualScale = (float)_plan.ResidualScale;
        var shard = _shard!;
        var full = shard.Full.Layers[i];
        bool parallel = full.ParallelResidual;

        IntPtr hIn = _x;
        if (l.MixerHc is not null)
        {
            if (l.Ngram is not null)
            {
                NgramEmbed(l, i, seqs, rows, snap);
            }
            HyperRead(l.MixerHc, _x, rows, _hn, _hyInj);
            hIn = _hn;
        }
        else if (l.PreAttn is { } pre)
        {
            ApplyNorm(pre, _x, _hn, rows);
            hIn = _hn;
        }
        if (full.Attention is not null || full.LinearAttention is not null)
        {
            bool own = shard.Plan.Mixer(i, 0).Holds;
            if (SelectedOnCoordinator(i))
            {
                // Block-sparse attention by head: the indexer here selects every row's blocks, and the
                // block lists go to the holders with the input as side data (GpuEngine.Indexed.cs).
                IndexSelect(l, i, seqs, rows, hIn, null);
                Exchange(i, false, _mixerHolders[i], hIn, rows, _branch, own ? () => MixerPartial(l, i, seqs, rows, hIn, _branch, snap) : null,
                    ShardSlot.Mixer, [(_ixSel, BlockListBytes(i, rows))]);
            }
            else
            {
                Exchange(i, false, _mixerHolders[i], hIn, rows, _branch, own ? () => MixerPartial(l, i, seqs, rows, hIn, _branch, snap) : null);
            }
            if (l.MixerHc is not null)
            {
                HyperWrite(_x, _branch, _hyInj, rows);
                if (l.FfnHc is not null)
                {
                    HyperRead(l.FfnHc, _x, rows, _hn, _hyInj);
                }
            }
            else if (l.PostAttn is { } joined && !parallel && Plain(joined))
            {
                Check(Native.amqe_norm_join(_engine, _x, _branch, rows, hidden, joined.W, joined.Off, joined.Eps, residualScale, 1f), "norm and residual");
            }
            else if (l.PostAttn is { } post)
            {
                ApplyNorm(post, _branch, _branch, rows);
            }
            if (l.MixerHc is null && !parallel && !(l.PostAttn is { } done && Plain(done)))
            {
                Check(Native.amqe_add_scaled(_engine, _x, _branch, residualScale, (long)rows * hidden), "residual");
            }
        }

        if (full.Ffn?.Routed is not null)
        {
            if (shard.Plan.ExpertsDivided(i))
            {
                ShardExperts(l, i, rows, residualScale);
                if (l.MixerHc is not null)
                {
                    HyperWrite(_x, _branch, _hyInj, rows);
                }
                return;
            }
            if (shard.Plan.Ffn(i, 0).Kind == ShardKind.Whole)
            {
                if (l.MixerHc is not null)
                {
                    RoutedFfn(l, l.Moe!, rows, residualScale, gram: false, partial: true, hyperIn: _hn);
                    HyperWrite(_x, _branch, _hyInj, rows);
                }
                else
                {
                    RoutedFfn(l, l.Moe!, rows, residualScale, gram: false);
                }
                return;
            }
            // Whole on a worker: it reads the residual (the gated read under a
            // multi-stream stack) and returns the joined branch, normed.
            Exchange(i, true, _ffnHolders[i], l.MixerHc is not null ? _hn : _x, rows, _branch, null);
            if (l.MixerHc is not null)
            {
                HyperWrite(_x, _branch, _hyInj, rows);
            }
            else
            {
                JoinResidual(l, _branch, residualScale, rows);
            }
            return;
        }
        if (full.Ffn?.Dense is null)
        {
            if (parallel)
            {
                JoinResidual(l, _branch, residualScale, rows);
            }
            else if (l.OutScale != 1f)
            {
                Check(Native.amqe_add_scaled_mul(_engine, _x, _x, 0f, l.OutScale, (long)rows * hidden), "layer scale");
            }
            return;
        }
        IntPtr fIn = l.MixerHc is not null ? _hn : parallel ? hIn : _x;
        if (l.MixerHc is null && !parallel && l.PreFfn is { } preFfn)
        {
            ApplyNorm(preFfn, _x, _hn, rows);
            fIn = _hn;
        }
        bool ownFfn = shard.Plan.Ffn(i, 0).Holds;
        Exchange(i, true, _ffnHolders[i], fIn, rows, _branch2, ownFfn ? () => FfnPartial(l, rows, fIn, _branch2) : null);
        if (l.MixerHc is not null)
        {
            HyperWrite(_x, _branch2, _hyInj, rows);
            return;
        }
        if (!parallel && l.PostFfn is { } ffnJoined && Plain(ffnJoined))
        {
            Check(Native.amqe_norm_join(_engine, _x, _branch2, rows, hidden, ffnJoined.W, ffnJoined.Off, ffnJoined.Eps, residualScale, l.OutScale), "norm and residual");
            return;
        }
        if (l.PostFfn is { } postFfn)
        {
            ApplyNorm(postFfn, _branch2, _branch2, rows);
        }
        if (parallel)
        {
            Check(Native.amqe_add_scaled(_engine, _branch, _branch2, 1f, (long)rows * hidden), "residual");
            JoinResidual(l, _branch, residualScale, rows);
        }
        else
        {
            JoinResidual(l, _branch2, residualScale, rows);
        }
    }

    /// <summary>An operator over the nodes: the input to every holder, the coordinator's own
    /// part (if any) meanwhile, then the partials added into <paramref name="output"/>.</summary>
    /// <param name="slot">The operator's slot when it is not the mixer or FFN that <paramref name="ffn"/> says.</param>
    /// <param name="side">Side data sent after the input rows (device memory, in order): the
    /// selection the holders compute under.</param>
    /// <param name="output2">A second operator answered in the same exchange (a dense FFN and the
    /// experts beside it, folded): each holder returns its partial of it after the first, and they are
    /// summed into this, apart from the first, in node order. <paramref name="own"/> writes both.</param>
    private void Exchange(int layer, bool ffn, int[] holders, IntPtr input, int rows, IntPtr output, Action? own,
        ShardSlot? slot = null, (IntPtr Ptr, long Bytes)[]? side = null, IntPtr output2 = default)
    {
        var tp = _shard!.Coordinator!;
        long bytes = TpWire.RowBytes(rows, _hidden, _packedPass);
        bool two = output2 != IntPtr.Zero;
        long extra = two ? bytes : 0;
        var op = slot ?? (ffn ? ShardSlot.Ffn : ShardSlot.Mixer);
        long sideBytes = 0;
        if (holders.Length > 0)
        {
            // The input leaves once the device has it in the send buffer: the launches up to
            // here are a segment of a captured step (StepSegments), the sync and send host work.
            TpRows(tp.SendData, input, rows, send: true);
            foreach (var (ptr, length) in side ?? [])
            {
                if (two && sideBytes == 0)
                {
                    // Folded FFN: a second activation matrix precedes the unmodified routing data.
                    TpRows(tp.SendData + (nint)bytes, ptr, rows, send: true);
                    sideBytes += bytes;
                    continue;
                }
                Check(Native.amqe_copy_async(_engine, tp.SendData + (nint)(bytes + sideBytes), ptr, (nuint)length, 2), "tp side data");
                sideBytes += length;
            }
            TpHost(() =>
            {
                long t0 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                Check(Native.amqe_sync(_engine), "tp input");
                long t1 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                tp.Send(layer, op, rows, sideBytes, holders);
                if (TpTiming)
                {
                    _tpSent = System.Diagnostics.Stopwatch.GetTimestamp();
                    (_tpStage, _tpSend) = (t1 - t0, _tpSent - t1);
                }
            });
        }
        bool first = true;
        if (own is not null)
        {
            own();
            first = false;
        }
        else if (holders.Length == 0)
        {
            throw new InvalidOperationException($"layer {layer}'s {op} is held by no node");
        }
        if (holders.Length > 1)
        {
            // Several workers: each partial goes to the device as it comes, whichever is first, into a
            // buffer of its own (holders[0]'s straight into the output when this node holds none);
            // the sum is then taken in node order, so the result does not depend on the order they came.
            // The copies are launched by the host action, outside any captured segment: a captured
            // step's segments hold the same launches (the adds) whatever the order.
            int stagedFrom = first ? 1 : 0;
            TpHost(() =>
            {
                long t3 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                Array.Clear(_tpReceived);
                for (int n = 0; n < holders.Length; n++)
                {
                    int k = tp.ReceiveAny(holders, _tpReceived, layer, op, rows, extra);
                    AfterLinkWait();
                    IntPtr to = k < stagedFrom ? output : _tpStaged[k - stagedFrom];
                    TpRows(to, tp.PartialData(holders[k]), rows, send: false);
                    if (two)
                    {
                        IntPtr to2 = k < stagedFrom ? output2 : _tpStaged2[k - stagedFrom];
                        TpRows(to2, tp.PartialData(holders[k]) + (nint)bytes, rows, send: false);
                    }
                }
                if (TpTiming)
                {
                    long now = System.Diagnostics.Stopwatch.GetTimestamp();
                    TpTime(rows, _tpStage, _tpSend, t3 - _tpSent, now - t3, "coordinator: stage, send, own launch, wait (any order)");
                    _tpSent = now;
                }
            });
            for (int k = stagedFrom; k < holders.Length; k++)
            {
                Check(Native.amqe_add_scaled(_engine, output, _tpStaged[k - stagedFrom], 1f, (long)rows * _hidden), "tp sum");
            }
            for (int k = stagedFrom; two && k < holders.Length; k++)
            {
                Check(Native.amqe_add_scaled(_engine, output2, _tpStaged2[k - stagedFrom], 1f, (long)rows * _hidden), "tp sum");
            }
            return;
        }
        foreach (int node in holders)
        {
            IntPtr partial = IntPtr.Zero;
            TpHost(() =>
            {
                long t3 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                partial = tp.Receive(node, layer, op, rows, extra);
                AfterLinkWait();
                if (TpTiming)
                {
                    long now = System.Diagnostics.Stopwatch.GetTimestamp();
                    TpTime(rows, _tpStage, _tpSend, t3 - _tpSent, now - t3, "coordinator: stage, send, own launch, wait");
                    _tpSent = now;
                }
            });
            if (first)
            {
                TpRows(output, partial, rows, send: false);
                if (two)
                {
                    TpRows(output2, partial + (nint)bytes, rows, send: false);
                }
                first = false;
            }
            else
            {
                TpRows(_tpScratch, partial, rows, send: false);
                Check(Native.amqe_add_scaled(_engine, output, _tpScratch, 1f, (long)rows * _hidden), "tp sum");
                if (two)
                {
                    TpRows(_tpScratch2, partial + (nint)bytes, rows, send: false);
                    Check(Native.amqe_add_scaled(_engine, output2, _tpScratch2, 1f, (long)rows * _hidden), "tp sum");
                }
            }
        }
    }

    // ── partials: an operator's share, no norm, no residual ─────────────────────

    /// <summary>The node's part of a layer's mixer over <paramref name="hIn"/> (already
    /// normed), written to <paramref name="output"/>: its heads' attention through its
    /// columns of O, or a whole linear attention. The same kernels, with the same
    /// arguments, as <see cref="Layer"/> but for the norm and the residual.</summary>
    private void MixerPartial(LayerDevice l, int i, GpuSequence[] seqs, int rows, IntPtr hIn, IntPtr output, bool snap)
    {
        int hidden = _hidden;
        bool batch = seqs.Length > 1;
        var lp = l.Plan;
        if (lp.Attention is { } attn)
        {
            int qkvWidth = l.Qkv!.Rows;
            Linear(l.Qkv!, hIn, hidden, rows, _proj, qkvWidth, l.QkvBias, what: "qkv");
            if (l.QNormRow)
            {
                // Over every head: only a node holding the attention whole runs it.
                Check(Native.amqe_norm(_engine, _proj, qkvWidth, _proj, qkvWidth, rows, attn.QDim,
                    l.QNormW, l.QNormOff, IntPtr.Zero, l.QNormEps, 0), "q norm");
            }
            if (l.KNormRow)
            {
                IntPtr k = _proj + attn.QProjWidth * 4;
                Check(Native.amqe_norm(_engine, k, qkvWidth, k, qkvWidth, rows, attn.KvDim,
                    l.KNormW, l.KNormOff, IntPtr.Zero, l.KNormEps, 0), "k norm");
            }
            IntPtr qNormW = l.QNormRow ? IntPtr.Zero : l.QNormW, kNormW = l.KNormRow ? IntPtr.Zero : l.KNormW;
            float softcap = attn.LogitSoftcapping ?? 0f;
            int window = attn.Window is { } w ? (int)w : 0;
            long qRow = (long)attn.NumQHeads * attn.HeadDim * 4;
            if (attn.Indexer is not null && SelectedOnCoordinator(i))
            {
                // This node's heads under the block lists the coordinator selected (in _ixSel: selected
                // there, or received as the exchange's side data).
                IndexedPrep(l, i, seqs, rows, qkvWidth);
                BlockAttention(l, i, seqs, rows, _ixSel, _ctx);
            }
            else if (l.Index is not null)
            {
                // Block-sparse attention whole on this node: its indexer here too (GpuEngine.Indexed.cs).
                IndexedAttention(l, i, seqs, rows, hIn, null, qkvWidth);
            }
            else if (batch)
            {
                Check(Native.amqe_attn_prep_batch(_engine, _proj, qkvWidth, rows, attn.NumQHeads, attn.NumKvHeads, attn.HeadDim,
                    attn.OutputGate ? 1 : 0, _q, _gate, Table(i, 0), Table(i, 1), Table(i, 2),
                    qNormW, l.QNormOff, l.QNormEps, kNormW, l.KNormOff, l.KNormEps,
                    Table(i, 5), l.RopePairs, l.RopeScale, attn.RopeInterleaved ? 1 : 0, l.InvFreq != IntPtr.Zero ? 1 : 0, l.VNormEps), "attn prep");
                Check(Native.amqe_attention_batch(_engine, _q, Table(i, 0), Table(i, 1), attn.OutputGate ? _gate : IntPtr.Zero, _ctx,
                    Table(i, 2), rows, attn.NumQHeads, attn.NumKvHeads, attn.HeadDim, (float)attn.ScoreScale, softcap, window,
                    _attnPart, seqs.Max(s => Splits(s, i))), "attention");
            }
            else
            {
                var seq = seqs[0];
                Check(Native.amqe_attn_prep(_engine, _proj, qkvWidth, rows, attn.NumQHeads, attn.NumKvHeads,
                    attn.HeadDim, attn.OutputGate ? 1 : 0, _q, _gate, seq.K[i], seq.V[i], PosOf(seq, i),
                    qNormW, l.QNormOff, l.QNormEps, kNormW, l.KNormOff, l.KNormEps,
                    InvFreq(l, seq), l.RopePairs, l.RopeScale, attn.RopeInterleaved ? 1 : 0, l.InvFreq != IntPtr.Zero ? 1 : 0, l.VNormEps), "attn prep");
                IntPtr gate = attn.OutputGate ? _gate : IntPtr.Zero;
                int rc = rows > 8 && RowsAttention
                    ? Native.amqe_attention_rows(_engine, _q, seq.K[i], seq.V[i], gate, _ctx, RowOf(seq, i),
                        rows, attn.NumQHeads, attn.NumKvHeads, attn.HeadDim, (float)attn.ScoreScale, softcap, window, LayerExact(seq, i))
                    : -200;
                if (rc == -200)
                {
                    rc = Native.amqe_attention(_engine, _q, seq.K[i], seq.V[i], gate, _ctx, PosOf(seq, i),
                        rows, attn.NumQHeads, attn.NumKvHeads, attn.HeadDim, (float)attn.ScoreScale,
                        softcap, window, _attnPart, Splits(seq, i));
                }
                Check(rc, "attention");
            }
            Linear(l.O!, _ctx, attn.QDim, rows, output, hidden, l.OBias, what: "o");
            return;
        }
        var lin = lp.LinearAttention ?? throw new InvalidOperationException($"layer {i}: no mixer on this node");
        int inWidth = l.In!.Rows;
        Linear(l.In!, hIn, hidden, rows, _proj, inWidth, IntPtr.Zero);
        if (batch)
        {
            Check(Native.amqe_gdn_batch(_engine, _proj, inWidth, rows, lin.KeyDim, lin.ValueDim,
                lin.NumKHeads, lin.NumVHeads, lin.HeadKDim, lin.HeadVDim, l.ConvW, lin.ConvKernel, Table(i, 4),
                l.ALog, l.DtBias, l.GdnNormW, (float)lin.NormEps, Table(i, 3), _conv, _qk, _gb, _gdn,
                lin.SigmoidGate ? 1 : 0), "gated deltanet");
        }
        else
        {
            var seq = seqs[0];
            Check(Native.amqe_gdn(_engine, _proj, inWidth, rows, lin.KeyDim, lin.ValueDim,
                lin.NumKHeads, lin.NumVHeads, lin.HeadKDim, lin.HeadVDim, l.ConvW, lin.ConvKernel, seq.Conv[i],
                l.ALog, l.DtBias, l.GdnNormW, (float)lin.NormEps, seq.State[i], _conv, _qk, _gb, _gdn,
                snap ? seq.SnapState![i] : IntPtr.Zero, snap ? seq.SnapConv![i] : IntPtr.Zero,
                lin.SigmoidGate ? 1 : 0), "gated deltanet");
        }
        Linear(l.Out!, _gdn, lin.ValueDim, rows, output, hidden, IntPtr.Zero);
    }

    /// <summary>The node's rows of a dense FFN over <paramref name="fIn"/> (already normed)
    /// through its columns of down, written to <paramref name="output"/>.</summary>
    private void FfnPartial(LayerDevice l, int rows, IntPtr fIn, IntPtr output)
    {
        var dense = l.Plan.Ffn!.Dense!;
        int inter = dense.IntermediateSize;
        Linear(l.Up!, fIn, _hidden, rows, _ffn, inter, l.UpBias, act: l.Act, glu: dense.IsGated, n: inter, what: "ffn up");
        Linear(l.Down!, _ffn, inter, rows, output, _hidden, l.DownBias, what: "ffn down");
    }

    // ── a worker ────────────────────────────────────────────────────────────────

    /// <summary>Runs one operation the coordinator mirrored (worker only).</summary>
    internal void ShardExecute(TpCall call)
    {
        GpuSequence Seq(int k) => _tpSequences.TryGetValue(call.Seqs[k], out var s)
            ? s : throw new InvalidOperationException($"no sequence {call.Seqs[k]} on node {_shard!.Node}");
        _tpAnswer = null;
        switch (call.Kind)
        {
            case TpCallKind.Ping:
                break;
            case TpCallKind.New:
                _tpSequences.Add(call.Seqs[0], NewSequence());
                break;
            case TpCallKind.Release:
                Release(Seq(0));
                _tpSequences.Remove(call.Seqs[0]);
                break;
            case TpCallKind.Reset:
                Reset(Seq(0));
                break;
            case TpCallKind.Mark:
                Mark(Seq(0), call.A != 0);
                break;
            case TpCallKind.Rewind:
                Rewind(Seq(0), call.A != 0, call.B != 0);
                break;
            case TpCallKind.Reserve:
                Reserve(Seq(0), call.A);
                break;
            case TpCallKind.Plan:
                Plan(Seq(0), call.A);
                break;
            case TpCallKind.ExactRows:
                SetExactRows(Seq(0), call.A, call.B != 0);
                break;
            case TpCallKind.Accept:
                Accept(Seq(0), call.A);
                break;
            case TpCallKind.Fork:
                _tpSequences.Add(call.Seqs[1], Fork(Seq(0)));
                break;
            case TpCallKind.ExactPrefill:
                ExactPrefill = call.A != 0;
                break;
            case TpCallKind.RowInvariant:
                RowInvariant = call.A != 0;
                break;
            case TpCallKind.Prefill:
                if (call.PackedRows && (_packedScratch == IntPtr.Zero || _exactPrefill))
                {
                    throw new InvalidDataException("packed prefill requested without an eligible NVFP4 shard");
                }
                _packedPass = call.PackedRows;
                try
                {
                    WorkerPrefill(Seq(0), call.A, (call.B & TpCall.SkipHead) == 0);
                }
                finally
                {
                    _packedPass = false;
                }
                break;
            case TpCallKind.Step:
                WorkerStep(Enumerable.Range(0, call.Seqs.Length).Select(Seq).ToArray());
                break;
            case TpCallKind.Verify:
                WorkerVerify(Seq(0), call.A);
                break;
            case TpCallKind.SavePage:
                _tpAnswer = WorkerSavePage(Seq(0), call.A).ToString(System.Globalization.CultureInfo.InvariantCulture);
                break;
            case TpCallKind.PreparePage:
                _tpAnswer = PreparePage(call.A).ToString(System.Globalization.CultureInfo.InvariantCulture);
                break;
            case TpCallKind.RestorePage:
                _tpSequences.Add(call.Seqs[0], RestorePage(call.A));
                break;
            case TpCallKind.DropPage:
                DropPage(call.A);
                break;
            case TpCallKind.DraftHead:
                WorkerDraftHead(call.A);   // GpuEngine.Speculation.cs
                break;
            case TpCallKind.PatchPrepare:
                _tpAnswer = WorkerPreparePatch(call.A);   // GpuEngine.ShardPatch.cs
                break;
            case TpCallKind.PatchApply:
                WorkerApplyPatch();
                break;
            case TpCallKind.PatchDrop:
                DropPendingPatch();
                break;
            default:
                throw new InvalidOperationException($"unknown tensor-parallel operation {call.Kind}");
        }
    }

    /// <summary>The worker's sequences (for status).</summary>
    internal int ShardSequences => _tpSequences.Count;

    private void WorkerPrefill(GpuSequence seq, int tokens, bool produceLogits)
    {
        Live(seq);
        ChooseRope(seq, tokens);
        if (EnsureKv(seq, seq.Position + tokens))
        {
            _graphReady = false;
        }
        for (int start = 0, rows; start < tokens; start += rows)
        {
            rows = Math.Min(_chunkRows, tokens - start);
            Slide(seq, rows);
            WorkerForward(new[] { seq }, rows, snap: false, headRows: produceLogits && start + rows == tokens ? 1 : 0);
            seq.Position += rows;
        }
        Check(Native.amqe_sync(_engine), "prefill");
        seq.VerifyRows = 0;
    }

    private void WorkerStep(GpuSequence[] batch)
    {
        foreach (var seq in batch)
        {
            Live(seq);
            if (EnsureKv(seq, seq.Position + 1))
            {
                _graphReady = false;
            }
            Slide(seq, 1);
        }
        StepSegments(batch, () => WorkerForward(batch, batch.Length, snap: false, headRows: batch.Length));
        Check(Native.amqe_sync(_engine), "step");
        foreach (var seq in batch)
        {
            seq.Position++;
            seq.MtpValid = false;
            seq.VerifyRows = 0;
        }
    }

    private void WorkerVerify(GpuSequence seq, int n)
    {
        Live(seq);
        if (EnsureKv(seq, seq.Position + n + MaxDrafts))
        {
            _graphReady = false;
        }
        EnsureSnapshots(seq, n - 1);
        Slide(seq, n);
        WorkerForward(new[] { seq }, n, snap: n > 1, headRows: n);
        Check(Native.amqe_sync(_engine), "verify");
        seq.VerifyFrom = seq.Position;
        seq.VerifyRows = n;
        seq.Position += n;
    }

    /// <summary>A pass on a worker: each operator it holds, in the coordinator's order, as
    /// its input arrives, then its rows of a divided head over <paramref name="headRows"/> rows
    /// (none: 0); then the positions advance as the coordinator's do.</summary>
    private void WorkerForward(GpuSequence[] seqs, int rows, bool snap, int headRows = 0)
    {
        var shard = _shard!;
        var tp = shard.Worker!;
        bool batch = seqs.Length > 1;
        long bytes = TpWire.RowBytes(rows, _hidden, _packedPass);
        Native.amqe_set_pdl(Fp4Matrices == 0 ? 1 : 0);
        for (int i = 0; i < _layers.Length; i++)
        {
            var l = _layers[i];
            int layer = i;
            if (shard.Plan.Mixer(i, shard.Node).Holds)
            {
                // The input's wait is host work; the copy in, the partial and the copy out a segment.
                IntPtr input = IntPtr.Zero;
                // A block-sparse attention divided by head: the coordinator's block lists follow the rows.
                long lists = SelectedOnCoordinator(i) ? BlockListBytes(i, rows) : 0;
                TpHost(() =>
                {
                    long t0 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                    input = lists > 0 ? tp.ReceiveData(layer, ShardSlot.Mixer, rows, lists) : tp.ReceiveData(layer, false, rows);
                    AfterLinkWait();
                    _tpSent = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                    _tpStage = _tpSent - t0;
                });
                TpRows(_hn, input, rows, send: false);
                if (lists > 0)
                {
                    Check(Native.amqe_copy_async(_engine, _ixSel, input + (nint)bytes, (nuint)lists, 1), "tp block lists");
                }
                MixerPartial(l, i, seqs, rows, _hn, _branch, snap);
                TpRows(tp.ReplyData, _branch, rows, send: true);
                TpHost(() => WorkerReply(tp, layer, false, rows, "worker mixer: wait, compute, reply"));
            }
            var ffn = shard.Plan.Ffn(i, shard.Node);
            if (!ffn.Holds)
            {
                WorkerExperts(l, i, rows);
                continue;
            }
            if (shard.Plan.ExpertsFolded(i))
            {
                WorkerFolded(l, i, rows);
                continue;
            }
            IntPtr fIn = IntPtr.Zero;
            TpHost(() =>
            {
                long t0 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                fIn = tp.ReceiveData(layer, true, rows);
                AfterLinkWait();
                _tpSent = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                _tpStage = _tpSent - t0;
            });
            if (l.Moe is { } moe && !shard.Plan.ExpertsDivided(i))
            {
                // The routed experts whole: the residual in, the branch out (normed, unjoined).
                TpRows(_x, fIn, rows, send: false);
                RoutedFfn(l, moe, rows, (float)_plan.ResidualScale, gram: false, partial: true);
                TpRows(tp.ReplyData, _branch, rows, send: true);
            }
            else
            {
                TpRows(_hn, fIn, rows, send: false);
                FfnPartial(l, rows, _hn, _branch2);
                TpRows(tp.ReplyData, _branch2, rows, send: true);
            }
            TpHost(() => WorkerReply(tp, layer, true, rows, "worker FFN: wait, compute, reply"));
            WorkerExperts(l, i, rows);
        }
        if (headRows > 0 && HoldsHead)
        {
            WorkerHead(tp, headRows);   // GpuEngine.Vocabulary.cs
        }
        foreach (var seq in seqs)
        {
            Check(Native.amqe_advance(_engine, seq.Pos, batch ? 1 : rows), "advance");
            if (seq.WinPos != IntPtr.Zero)
            {
                Check(Native.amqe_advance(_engine, seq.WinPos, batch ? 1 : rows), "advance");
            }
        }
    }

    /// <summary>A worker's experts of a layer whose experts are divided, if it holds any: the
    /// experts' input and the coordinator's selection in, its part of the mixture out.</summary>
    private void WorkerExperts(LayerDevice l, int i, int rows)
    {
        var shard = _shard!;
        if (!shard.Plan.ExpertsDivided(i) || !shard.Plan.Experts(i, shard.Node).Holds || shard.Plan.ExpertsFolded(i))
        {
            return;
        }
        var tp = shard.Worker!;
        var moe = l.Moe ?? throw new InvalidOperationException($"layer {i}: experts held but not uploaded");
        long bytes = TpWire.RowBytes(rows, _hidden, _packedPass), pairs = TpWire.SelectionBytes(rows, moe.Op.TopK) / 2;
        IntPtr input = IntPtr.Zero;
        TpHost(() =>
        {
            long t0 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            input = tp.ReceiveData(i, ShardSlot.Experts, rows, 2 * pairs);
            AfterLinkWait();
            _tpSent = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            _tpStage = _tpSent - t0;
        });
        TpRows(_moeIn, input, rows, send: false);
        Check(Native.amqe_copy_async(_engine, _routeIdx, input + (nint)bytes, (nuint)pairs, 1), "tp selection");
        Check(Native.amqe_copy_async(_engine, _routeW, input + (nint)(bytes + pairs), (nuint)pairs, 1), "tp selection");
        ExpertsPartial(l, rows, _moeIn, _routeIdx, _routeW, _branch);
        TpRows(tp.ReplyData, _branch, rows, send: true);
        TpHost(() => WorkerReply(tp, i, ShardSlot.Experts, rows, "worker experts: wait, compute, reply"));
    }

    /// <summary>A worker's dense FFN rows and experts of a layer whose two are folded into one
    /// exchange (<see cref="ShardPlan.ExpertsFolded"/>; it holds part of both): the dense input, then
    /// the experts' input and the selection, in; the dense partial, then the experts', out.</summary>
    private void WorkerFolded(LayerDevice l, int i, int rows)
    {
        var tp = _shard!.Worker!;
        var moe = l.Moe ?? throw new InvalidOperationException($"layer {i}: experts held but not uploaded");
        long bytes = TpWire.RowBytes(rows, _hidden, _packedPass), pairs = TpWire.SelectionBytes(rows, moe.Op.TopK) / 2;
        IntPtr input = IntPtr.Zero;
        TpHost(() =>
        {
            long t0 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            input = tp.ReceiveData(i, ShardSlot.Ffn, rows, bytes + 2 * pairs);
            AfterLinkWait();
            _tpSent = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            _tpStage = _tpSent - t0;
        });
        TpRows(_hn, input, rows, send: false);
        TpRows(_moeIn, input + (nint)bytes, rows, send: false);
        Check(Native.amqe_copy_async(_engine, _routeIdx, input + (nint)(2 * bytes), (nuint)pairs, 1), "tp selection");
        Check(Native.amqe_copy_async(_engine, _routeW, input + (nint)(2 * bytes + pairs), (nuint)pairs, 1), "tp selection");
        FfnPartial(l, rows, _hn, _branch2);
        ExpertsPartial(l, rows, _moeIn, _routeIdx, _routeW, _branch);
        TpRows(tp.ReplyData, _branch2, rows, send: true);
        TpRows(tp.ReplyData + (nint)bytes, _branch, rows, send: true);
        TpHost(() =>
        {
            Check(Native.amqe_sync(_engine), "tp partial");
            long t2 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            tp.Reply(i, ShardSlot.Ffn, rows, bytes);
            if (TpTiming)
            {
                TpTime(rows, _tpStage, t2 - _tpSent, System.Diagnostics.Stopwatch.GetTimestamp() - t2, 0, "worker FFN and experts: wait, compute, reply");
            }
        });
    }

    /// <summary>A worker's partial is in its reply buffer once the device is done: sync, send it.</summary>
    private void WorkerReply(ITpWorkerLinks tp, int layer, bool ffn, int rows, string what) =>
        WorkerReply(tp, layer, ffn ? ShardSlot.Ffn : ShardSlot.Mixer, rows, what);

    private void WorkerReply(ITpWorkerLinks tp, int layer, ShardSlot op, int rows, string what)
    {
        Check(Native.amqe_sync(_engine), "tp partial");
        long t2 = TpTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        tp.Reply(layer, op, rows);
        if (TpTiming)
        {
            TpTime(rows, _tpStage, t2 - _tpSent, System.Diagnostics.Stopwatch.GetTimestamp() - t2, 0, what);
        }
    }

    // ── a decode step's segments, captured ──────────────────────────────────────
    //
    // A step cannot be one graph: it waits on the links between operators. So a step is cut
    // at its host work (a sync and send, a wait for a partial or an input, a reply): the
    // launches between two such points are a segment, captured as a graph the first time a
    // batch steps (StepSegments records the step as passes and host actions) and replayed
    // after, the host actions run between them. What makes the local step's graph stale
    // (_graphReady false: a cache grown, a rope chosen, row-invariance changed, another batch)
    // makes these stale too, and the next step records them again. AMQL_TP_GRAPHS=0 runs every
    // step's launches directly, as before.

    private static readonly bool TpGraphs = Environment.GetEnvironmentVariable("AMQL_TP_GRAPHS") is not "0";

    // The recorded step: a pass (a captured segment) or a host action, in order.
    private readonly List<(IntPtr Pass, Action? Host)> _tpSchedule = new();
    private bool _tpRecording, _tpCaptureOpen;
    private IntPtr[] _tpBuffers = [];   // the link buffers the recorded step's segments hold

    /// <summary>How many times a decode step's segments have been captured (for tests).</summary>
    internal int TpCaptures { get; private set; }

    /// <summary>The link buffers a step's segments may hold: the coordinator's send buffer and
    /// each worker's partial, or a worker's input and reply. An exchange's side data (an experts
    /// exchange's selection) lies in the same send buffer and inbox, right after the rows, so these
    /// addresses guard it too.</summary>
    private IntPtr[] TpBuffers()
    {
        var shard = _shard!;
        if (shard.Coordinator is { } tp)
        {
            var at = new IntPtr[shard.Plan.Nodes];
            at[0] = tp.SendData;
            for (int n = 1; n < at.Length; n++)
            {
                at[n] = tp.PartialData(n);
            }
            return at;
        }
        return [shard.Worker!.InputData, shard.Worker.ReplyData];
    }
    private long _tpStage, _tpSend, _tpSent;   // AMQL_TP_TIMING, across a host action and the next

    /// <summary>Runs a decode step's launches (<paramref name="launch"/>, with <see cref="TpHost"/> at
    /// each host point): replayed from the segments captured for this batch, or recorded now.</summary>
    private void StepSegments(GpuSequence[] batch, Action launch)
    {
        if (!TpGraphs || SelectionProbe is not null || NgramOnHost)
        {
            if (SelectionProbe is not null)
            {
                _graphReady = false;   // segments recorded before it was set are not replayed after
            }
            if (batch.Length > 1)
            {
                UploadBatchTable(batch);
            }
            launch();
            return;
        }
        // The segments hold the link buffers' addresses (the input sent, the partials or input
        // received, the reply): they are allocated once at the join, so this only guards that.
        var buffers = TpBuffers();
        if (_graphReady && _tpSchedule.Count > 0 && _graphFor is not null && _graphFor.SequenceEqual(batch)
            && buffers.AsSpan().SequenceEqual(_tpBuffers))
        {
            foreach (var (pass, host) in _tpSchedule)
            {
                if (host is not null)
                {
                    host();
                }
                else
                {
                    Check(Native.amqe_pass_run(_engine, pass), "tp segment");
                }
            }
            return;
        }
        FreeTpSchedule();
        if (batch.Length > 1)
        {
            UploadBatchTable(batch);   // the segments read the batch's pointers from it, as the step graph does
        }
        _tpRecording = true;
        _tpBuffers = buffers;
        TpCaptures++;
        try
        {
            Check(Native.amqe_pass_begin(_engine), "capture");
            _tpCaptureOpen = true;
            launch();
            EndSegment();
        }
        catch
        {
            if (_tpCaptureOpen && Native.amqe_pass_end(_engine, out var broken) == 0)
            {
                Native.amqe_pass_free(broken);
            }
            _tpCaptureOpen = false;
            FreeTpSchedule();
            throw;
        }
        finally
        {
            _tpRecording = false;
        }
        _graphReady = true;
        _graphFor = batch;
    }

    /// <summary>The launches since the last host point as a captured segment, run now.</summary>
    private void EndSegment()
    {
        _tpCaptureOpen = false;
        Check(Native.amqe_pass_end(_engine, out var pass), "capture");
        _tpSchedule.Add((pass, null));
        Check(Native.amqe_pass_run(_engine, pass), "tp segment");
    }

    /// <summary>Host work between a step's launches (a sync, a send, a wait, a reply): while a step is
    /// recorded, the segment before it ends and is run, the action is kept for the replays and run,
    /// and the next segment begins; otherwise it just runs.</summary>
    private void TpHost(Action host)
    {
        if (!_tpRecording)
        {
            host();
            return;
        }
        EndSegment();
        _tpSchedule.Add((IntPtr.Zero, host));
        host();
        Check(Native.amqe_pass_begin(_engine), "capture");
        _tpCaptureOpen = true;
    }

    private void FreeTpSchedule()
    {
        if (_tpSchedule.Count == 0)
        {
            return;
        }
        Native.amqe_sync(_engine);
        foreach (var (pass, _) in _tpSchedule)
        {
            if (pass != IntPtr.Zero)
            {
                Native.amqe_pass_free(pass);
            }
        }
        _tpSchedule.Clear();
    }

    /// <summary>After a wait on a link: the host's device lock may have been let go meanwhile
    /// (<see cref="TpDeviceGate"/>) and another engine may have launched with its own
    /// process-wide launch setting, so this engine's is put back.</summary>
    private void AfterLinkWait() => Native.amqe_set_pdl(Fp4Matrices == 0 ? 1 : 0);

    // AMQL_TP_TIMING=1: where an exchange's time goes, by row count, every 500 exchanges (stderr).
    private static readonly bool TpTiming = Environment.GetEnvironmentVariable("AMQL_TP_TIMING") is "1";
    private readonly Dictionary<int, (long N, long A, long B, long C, long D)> _tpTimes = new();

    private void TpTime(int rows, long a, long b, long c, long d, string what)
    {
        var t = _tpTimes.GetValueOrDefault(rows);
        t = (t.N + 1, t.A + a, t.B + b, t.C + c, t.D + d);
        _tpTimes[rows] = t;
        if (t.N % (Math.Abs(rows) > 8 ? 50 : 500) == 0)
        {
            double us(long x) => x * 1e6 / System.Diagnostics.Stopwatch.Frequency / t.N;
            Console.Error.WriteLine($"tp-timing node {_shard!.Node} ({what}), {rows} rows, {t.N} exchanges: " +
                $"{us(t.A):F0} / {us(t.B):F0} / {us(t.C):F0} / {us(t.D):F0} us");
        }
    }

    /// <summary>Host memory for tensor-parallel staging (pinned by the CUDA runtime, so the
    /// engine's copies run at full speed and a link reads it as host memory).</summary>
    internal static IntPtr HostAlloc(long bytes)
    {
        Check(Native.amqe_host_alloc(out var ptr, (nuint)Math.Max(16, bytes)), "host alloc");
        return ptr;
    }

    internal static void HostFree(IntPtr ptr)
    {
        if (ptr != IntPtr.Zero)
        {
            Native.amqe_host_free(ptr);
        }
    }
}
