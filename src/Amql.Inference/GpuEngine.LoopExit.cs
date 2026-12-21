using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Amql.Inference;

/// <summary>
/// A token's early exit from the depth loop on the visit path, the device side of
/// <see cref="GenericRuntime.LoopExit"/> (see <see cref="LoopDepth"/>). Off unless
/// <see cref="LoopExit"/> is set. NEVER RUN ON A DEVICE YET: written beside the CPU
/// reference, which the tests hold.
/// <para>
/// Whether a token leaves is known only once a pass has run, and a captured graph
/// cannot branch on it. So a step is cut at the loop's pass ends into segments,
/// each captured as its own graph the first time it runs (per sequence, like the
/// step's): the embedding, the layers before the loop and the passes every token
/// runs; then each later pass; then the tail and the head, one graph per pass the
/// token can leave after (the tail starts from that pass's buffers). Between
/// segments the host waits for the stream, reads the last two passes' outputs
/// (two rows of the hidden width), and decides. On leaving, the skipped visits'
/// slots get the token's rows from its last visit of the same layer: a device
/// copy per key and value row (FP4 rows with their scales) and per convolution
/// history row, all from existing calls (<c>amqe_copy_async</c>), not captured
/// since their addresses follow the position.
/// </para>
/// <para>
/// What it costs against one graph a step: a host wait and a 2-row download a pass
/// that can be left (the GPU idles for the round trip, some tens of µs), a graph
/// launch a segment, and on leaving about ten copies a skipped visit. A prompt's
/// chunks run every pass (an exit per row inside a chunk would split the chunk),
/// so only steps leave early; a token stepped in a prompt (a chunk of one) does.
/// </para>
/// </summary>
public sealed partial class GpuEngine
{
    /// <summary>The per-token exit for steps on the visit path; null (the default,
    /// from <see cref="LoopDepth.RequestedExit"/>) runs every pass in one graph.</summary>
    public LoopExitOptions? LoopExit { get; set; } = LoopDepth.RequestedExit;

    /// <summary>The passes of the loop the last step ran (0 before any, or without a loop).</summary>
    public int LastLoopPasses { get; private set; }

    /// <summary>Steps taken with <see cref="LoopExit"/> on, and the loop passes they ran in all.</summary>
    public long LoopExitSteps { get; private set; }
    public long LoopExitPasses { get; private set; }

    /// <summary>A sequence's segment graphs and the walk each leaves behind.</summary>
    private sealed class LoopSegments
    {
        public readonly Dictionary<int, (IntPtr Graph, DepthWalk After)> Graphs = new();
    }

    private readonly ConditionalWeakTable<DepthSequence, LoopSegments> _loopSegments = new();

    /// <summary>Frees a sequence's segment graphs (when its step graph goes).</summary>
    private void DropLoopSegments(DepthSequence s)
    {
        if (!_loopSegments.TryGetValue(s, out var segments))
        {
            return;
        }
        Native.amqe_sync(_engine);
        foreach (var (graph, _) in segments.Graphs.Values)
        {
            if (graph != IntPtr.Zero)
            {
                Native.amqe_pass_free(graph);
            }
        }
        _loopSegments.Remove(s);
    }

    /// <summary>Whether this step leaves the loop by its own test (see <see cref="DepthStepExiting"/>).</summary>
    private bool LoopExits => LoopExit is { } exit && _plan.DepthLoop is { } loop && Math.Max(2, exit.MinPasses) < loop.Passes;

    /// <summary>One token through the schedule, leaving the loop when it has
    /// settled; the logits as <see cref="DepthStep"/> leaves them.</summary>
    private void DepthStepExiting(GpuSequence seq, int token, bool logits)
    {
        var s = seq.Depth!;
        var vd = _visits!;
        var exit = LoopExit!;
        var loop = _plan.DepthLoop!;
        int passes = loop.Passes, first = Math.Max(2, exit.MinPasses);
        var ends = LoopDepth.PassEnds(_plan);
        int position = (int)seq.Position;
        DepthRoom(seq, seq.Position + 1L);
        DepthTokens([token], seq.Position);
        PrepareDepthSteer(seq);   // before any segment is captured or replayed
        bool graphs = UseGraphs && AttentionTap is null && ResidualTap is null && MixerInputTap is null && _gramLayer < 0;
        var segments = graphs ? _loopSegments.GetValue(s, _ => new LoopSegments()) : null;

        // Runs a segment from `walk`: its graph replayed (and the walk it leaves taken),
        // captured the first time, or its launches made directly.
        DepthWalk Segment(int key, DepthWalk? walk, Action<DepthWalk> record)
        {
            if (segments is not null && segments.Graphs.TryGetValue(key, out var done))
            {
                Check(Native.amqe_pass_run(_engine, done.Graph), "loop segment");
                return done.After.Copy();
            }
            var w = walk?.Copy() ?? new DepthWalk();
            if (segments is null)
            {
                record(w);
                Check(DepthNative.amqe_l2_join(_engine), "prefetch");
                return w;
            }
            Check(Native.amqe_pass_begin(_engine), "capture");
            try
            {
                record(w);
                Check(DepthNative.amqe_l2_join(_engine), "prefetch");
            }
            catch
            {
                if (Native.amqe_pass_end(_engine, out var broken) == 0)
                {
                    Native.amqe_pass_free(broken);
                }
                throw;
            }
            Check(Native.amqe_pass_end(_engine, out var graph), "capture");
            segments.Graphs[key] = (graph, w.Copy());
            Check(Native.amqe_pass_run(_engine, graph), "loop segment");
            return w;
        }

        // The embedding, the layers before the loop and the passes every token runs.
        var walk = Segment(0, null, w =>
        {
            var start = DepthEmbed(s, 1);
            DepthVisits(s, start, 1, position, 0, ends[first - 1] + 1);
            Adopt(w, start);
        });
        int ran = first;
        while (ran < passes && !exit.Exits(ran, PassChange(ends[ran - 1], ends[ran - 2])))
        {
            int pass = ran;
            walk = Segment(pass, walk, w => DepthVisits(s, w, 1, position, ends[pass - 1] + 1, ends[pass] + 1));
            ran++;
        }
        if (ran < passes)
        {
            CarryForward(s, position, ran - 1);
        }
        // The tail and the head, from the buffers of the pass the token ends on.
        int tailStart = ends[passes - 1] + 1;
        Segment(1000 + ran, walk, w =>
        {
            DepthVisits(s, w, 1, position, tailStart, vd.Schedule.Count);
            DepthHead(w, 1, every: false);
        });
        if (logits)
        {
            Check(Native.amqe_copy_async(_engine, _hostLogits, vd.Logits, (nuint)((long)vd.Vocab * 4), 2), "logits");
        }
        Check(Native.amqe_sync(_engine), "step");
        LastLoopPasses = ran;
        LoopExitSteps++;
        LoopExitPasses += ran;
        seq.Position++;
        _lastRows = 1;
    }

    private static void Adopt(DepthWalk to, DepthWalk from)
    {
        to.H = from.H;
        to.Saved = from.Saved;
        to.MessageOut = from.MessageOut;
        to.Bank = from.Bank;
        to.SavedBank = from.SavedBank;
        to.MessageBank = from.MessageBank;
    }

    /// <summary>‖h_now − h_before‖ / ‖h_now‖ for the outputs of two visits of this
    /// step (row 0 of their buffers), read after the stream has run them.</summary>
    private double PassChange(int now, int before)
    {
        var vd = _visits!;
        Check(Native.amqe_sync(_engine), "loop exit");
        var rows = new float[2 * _hidden];
        var handle = GCHandle.Alloc(rows, GCHandleType.Pinned);
        try
        {
            IntPtr host = handle.AddrOfPinnedObject();
            Check(Native.amqe_download(_engine, host, vd.W.H[now + 1], (nuint)(_hidden * 4)), "loop exit");
            Check(Native.amqe_download(_engine, host + _hidden * 4, vd.W.H[before + 1], (nuint)(_hidden * 4)), "loop exit");
        }
        finally
        {
            handle.Free();
        }
        return LoopDepth.RelativeChange(rows.AsSpan(0, _hidden), rows.AsSpan(_hidden));
    }

    /// <summary>The token's rows at <paramref name="position"/> in the slots of its
    /// last pass (<paramref name="pass"/>, from 0) copied into the slots of the
    /// loop's later passes: keys and values (FP4 with their scales) and the
    /// convolutions' history rows, as GenericRuntime.CarryForward does.</summary>
    private void CarryForward(DepthSequence s, int position, int pass)
    {
        var vd = _visits!;
        var source = new Dictionary<int, int>();
        foreach (var visit in vd.Schedule)
        {
            if (visit.Pass == pass && _plan.DepthLoop is { } loop && visit.Layer >= loop.Start && visit.Layer < loop.End)
            {
                source[visit.Layer] = visit.CacheSlot;
            }
        }
        void Copy(IntPtr to, IntPtr from, long offset, long bytes)
        {
            if (to != IntPtr.Zero && from != IntPtr.Zero && bytes > 0)
            {
                Check(Native.amqe_copy_async(_engine, to + (nint)offset, from + (nint)offset, (nuint)bytes, 3), "loop exit");
            }
        }
        foreach (var visit in vd.Schedule)
        {
            if (visit.Pass <= pass || !source.TryGetValue(visit.Layer, out int fromSlot))
            {
                continue;
            }
            var from = s.Slots[fromSlot];
            var to = s.Slots[visit.CacheSlot];
            var L = vd.Layers[visit.Layer];
            if (from.Kv.Cap != to.Kv.Cap || from.Kv.Format != to.Kv.Format || from.Kv.Ring != to.Kv.Ring)
            {
                throw new InvalidOperationException($"loop exit: slots {fromSlot} and {visit.CacheSlot} of layer {visit.Layer} differ in shape");
            }
            long row = from.Kv.Ring != 0 ? position % from.Kv.Cap : position;
            int c = from.C;
            if (from.Kv.Format == KvFp4)
            {
                Copy(to.Kv.K, from.Kv.K, row * c / 2, c / 2);
                Copy(to.Kv.V, from.Kv.V, row * c / 2, c / 2);
                Copy(to.Kv.Ks, from.Kv.Ks, row * c / 16, c / 16);
                Copy(to.Kv.Vs, from.Kv.Vs, row * c / 16, c / 16);
                Copy(to.Kv.Kg, from.Kv.Kg, row * L.KvHeads * 4, L.KvHeads * 4);
                Copy(to.Kv.Vg, from.Kv.Vg, row * L.KvHeads * 4, L.KvHeads * 4);
            }
            else
            {
                long el = from.Kv.Format == KvF32 ? 4 : 2;
                Copy(to.Kv.K, from.Kv.K, row * c * el, c * el);
                Copy(to.Kv.V, from.Kv.V, row * c * el, c * el);
            }
            // Histories are rings of the last K − 1 inputs, row t mod (K − 1), in f32.
            if (L.ConvKernel > 1)
            {
                long h = position % (L.ConvKernel - 1);
                Copy(to.KHist, from.KHist, h * c * 4, c * 4L);
                Copy(to.VHist, from.VHist, h * c * 4, c * 4L);
            }
            if (L.MixerConvKernel > 1)
            {
                Copy(to.MixerHist, from.MixerHist, position % (L.MixerConvKernel - 1) * _hidden * 4L, _hidden * 4L);
            }
            if (L.FfnConvKernel > 1)
            {
                Copy(to.FfnHist, from.FfnHist, position % (L.FfnConvKernel - 1) * _hidden * 4L, _hidden * 4L);
            }
        }
    }
}
