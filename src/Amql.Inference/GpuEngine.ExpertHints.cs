using System.Runtime.InteropServices;
using Amql.Vindex3;

namespace Amql.Inference;

// ── expert hints: a request's say in which experts a layer picks (docs/expert-hints.md) ──
//
// A hint is one number an expert a routed layer, added to the router's scores before the picks. It is a prior, not a
// choice: an expert the router wants strongly is picked whatever the hint says, and one it nearly wanted is picked when
// the hint leans to it. Each sequence has its own (or none), so requests with different hints share a batch: the rows of
// a pass that run the same hint are one launch, as a LoRA's are (GpuEngine.RowLora.cs). With no hint on any sequence of
// a pass the router runs as it always did.

/// <summary>A hint held on a <see cref="GpuEngine"/> (<see cref="GpuEngine.LoadExpertHint"/>), run by the sequences it is
/// set on (<see cref="GpuEngine.SetExpertHint"/>).</summary>
public sealed class DeviceExpertHint
{
    internal DeviceExpertHint(IntPtr[] bias, IntPtr buffer, bool weighs)
    {
        Bias = bias;
        Buffer = buffer;
        Weighs = weighs;
    }

    internal readonly IntPtr[] Bias;   // by layer; zero where the hint says nothing
    internal readonly IntPtr Buffer;
    internal bool Freed;

    /// <summary>Whether the experts' weights in the mixture feel the hint as well as their choice.</summary>
    public bool Weighs { get; }
}

/// <summary>What one routed layer picked for the rows of a pass: rows × top-k experts, and their weights. A pass with expert
/// limits gives one a run of rows, in order; an expert of -1 is a pick its coverage left out.</summary>
public readonly record struct RoutedRows(int Layer, int Rows, int TopK, int[] Experts, float[] Weights);

public sealed partial class GpuEngine
{
    private int _expertHints;

    /// <summary>Reads what every routed layer of the model picks, a pass at a time (prompts, and steps while it is set:
    /// they are not captured then). For measuring; each call waits for the device.</summary>
    public Action<RoutedRows>? RoutingTap
    {
        get;
        set
        {
            field = value;
            _graphReady = false;
        }
    }

    /// <summary>Why this engine takes no expert hints, or null when it does.</summary>
    public string? ExpertHintRefusal =>
        _visits is not null ? "a model run by visit routes inside its experts' kernel"
        : _shard is not null ? "a distributed model takes no expert hints yet"
        : !_layers.Any(l => l.Moe is not null) ? "the model has no routed experts"
        : null;

    /// <summary>By layer, how many experts it routes over (0: a dense layer).</summary>
    public IReadOnlyList<int> RoutedExperts => _layers.Select(l => l.Moe?.Op.NumExperts ?? 0).ToList();

    /// <summary>Uploads a hint: by layer, one value an expert (in the router's own units, before its softmax), or null
    /// where it says nothing. Nothing runs it until <see cref="SetExpertHint"/>.</summary>
    /// <param name="weighs">False: the hint only chooses, and the chosen experts are weighed by the router's own scores.</param>
    public DeviceExpertHint LoadExpertHint(IReadOnlyList<float[]?> byLayer, bool weighs = false)
    {
        if (ExpertHintRefusal is { } refusal)
        {
            throw new InvalidOperationException(refusal);
        }
        var experts = RoutedExperts;
        if (byLayer.Count != experts.Count)
        {
            throw new ArgumentException($"the hint has {byLayer.Count} layers, the model {experts.Count}", nameof(byLayer));
        }
        var all = new List<float>();
        var at = new int[byLayer.Count];
        for (int l = 0; l < byLayer.Count; l++)
        {
            at[l] = -1;
            if (byLayer[l] is not { } row)
            {
                continue;
            }
            if (row.Length != experts[l] || row.Any(v => !float.IsFinite(v)))
            {
                throw new ArgumentException($"layer {l}: the hint has {row.Length} values, or one that is not finite, for {experts[l]} experts", nameof(byLayer));
            }
            at[l] = all.Count;
            all.AddRange(row);
        }
        if (all.Count == 0)
        {
            throw new ArgumentException("the hint says nothing about any layer", nameof(byLayer));
        }
        var buffer = UploadFloats(all.ToArray());
        _expertHints++;
        return new DeviceExpertHint(at.Select(a => a < 0 ? IntPtr.Zero : buffer + (nint)(a * 4L)).ToArray(), buffer, weighs);
    }

    /// <summary>The hint <paramref name="seq"/> runs from its next pass on, or null for the router alone. What the
    /// sequence already holds was computed with the one it ran then.</summary>
    public void SetExpertHint(GpuSequence seq, DeviceExpertHint? hint)
    {
        if (ReferenceEquals(seq.ExpertHint, hint))
        {
            return;
        }
        if (hint is { Freed: true })
        {
            throw new ObjectDisposedException(nameof(DeviceExpertHint));
        }
        seq.ExpertHint = hint;
        _graphReady = false;   // which rows run which hint is part of a captured pass
    }

    /// <summary>The hint the sequence runs, or null.</summary>
    public static DeviceExpertHint? ExpertHintOf(GpuSequence seq) => seq.ExpertHint;

    /// <summary>Whether a sequence runs the hint now.</summary>
    public bool RunsExpertHint(DeviceExpertHint hint) => ReferenceEquals(_main.ExpertHint, hint) || _sequences.Any(s => ReferenceEquals(s.ExpertHint, hint));

    /// <summary>Frees a loaded hint. No sequence may still run it.</summary>
    public void FreeExpertHint(DeviceExpertHint hint)
    {
        if (hint.Freed)
        {
            return;
        }
        if (_sequences.Any(s => ReferenceEquals(s.ExpertHint, hint)) || ReferenceEquals(_main.ExpertHint, hint))
        {
            throw new InvalidOperationException("the expert hint is still run by a sequence");
        }
        _graphReady = false;
        Check(Native.amqe_sync(_engine), "expert hint");
        hint.Freed = true;
        _expertHints--;
        Free(hint.Buffer);
    }

    // The run's rows' experts and weights into _routeIdx and _routeW, from their start: one launch, or one a run of rows with
    // the same hint. `rows` is the pass's.
    private void Route(MoeDevice moe, IntPtr routerIn, int rows, ExpertRun run, (IntPtr W, IntPtr B, float Off, float Eps, int Kind)? inNorm)
    {
        var op = moe.Op;
        var nm = inNorm ?? default;
        int selected = op.RoutingPolicy == ExpertRoutingPolicy.NormalisedOverSelected ? 1 : 0;
        void Launch(int start, int n, DeviceExpertHint? hint)
        {
            var bias = hint is null ? IntPtr.Zero : hint.Bias[_loraLayer];
            nint row = (nint)((long)start * _hidden * 4), pairs = (nint)((long)(start - run.Start) * run.Picks * 4);
            if (run.Cover > 0)
            {
                Check(ExpertHintNative.amqe_moe_route_covered(_engine, moe.Router.Ptr, moe.Router.Type, op.NumExperts, _hidden, run.Picks, routerIn + row, _hidden, n,
                    (float)(op.RouterInputNormEps ?? 0), moe.RouterScale, moe.ExpertScale, selected, _routeIdx + pairs, _routeW + pairs,
                    inNorm is null ? IntPtr.Zero : nm.W, nm.Off, nm.Eps, _moeIn + row, bias, hint is null || hint.Weighs || selected == 0 ? 1 : 0, run.Cover), "covered route");
                return;
            }
            if (bias == IntPtr.Zero)
            {
                Check(Native.amqe_moe_route(_engine, moe.Router.Ptr, moe.Router.Type, op.NumExperts, _hidden, run.Picks, routerIn + row, _hidden, n,
                    (float)(op.RouterInputNormEps ?? 0), moe.RouterScale, moe.ExpertScale, selected, _routeIdx + pairs, _routeW + pairs,
                    inNorm is null ? IntPtr.Zero : nm.W, nm.Off, nm.Eps, _moeIn + row), "route");
                return;
            }
            Check(ExpertHintNative.amqe_moe_route_hinted(_engine, moe.Router.Ptr, moe.Router.Type, op.NumExperts, _hidden, run.Picks, routerIn + row, _hidden, n,
                (float)(op.RouterInputNormEps ?? 0), moe.RouterScale, moe.ExpertScale, selected, _routeIdx + pairs, _routeW + pairs,
                inNorm is null ? IntPtr.Zero : nm.W, nm.Off, nm.Eps, _moeIn + row, bias, hint!.Weighs || selected == 0 ? 1 : 0), "hinted route");
        }

        if (_expertHints == 0 || _loraLayer < 0 || _loraSeqs is not { } seqs || seqs.All(s => s.ExpertHint is null))
        {
            Launch(run.Start, run.Rows, null);
        }
        else
        {
            bool segmented = Segmented, batch = seqs.Length > 1 && !segmented;
            int count = segmented || batch ? seqs.Length : 1;
            for (int s = 0; s < count;)
            {
                var hint = seqs[s].ExpertHint;
                int start = segmented ? SegAt(s) : batch ? s : 0;
                int n = segmented ? SegRows(s, rows) : batch ? 1 : rows;
                int next = s + 1;
                while (next < count && ReferenceEquals(seqs[next].ExpertHint, hint) && (segmented ? SegAt(next) : next) == start + n)
                {
                    n += segmented ? SegRows(next, rows) : 1;
                    next++;
                }
                s = next;
                int from = Math.Max(start, run.Start);
                n = Math.Min(start + n, run.Start + run.Rows) - from;
                if (n > 0)
                {
                    Launch(from, n, hint);
                }
            }
        }

        if (RoutingTap is { } tap && _loraLayer >= 0)
        {
            Check(Native.amqe_sync(_engine), "routing tap");
            var picks = new int[run.Rows * run.Picks];
            var weights = new float[run.Rows * run.Picks];
            Download(picks, _routeIdx);
            Download(weights, _routeW);
            tap(new RoutedRows(_loraLayer, run.Rows, run.Picks, picks, weights));
        }
    }

    private static class ExpertHintNative
    {
        [DllImport("amql_cuda")]
        public static extern int amqe_moe_route_hinted(IntPtr e, IntPtr w, int wType, int experts, int hidden, int topK,
            IntPtr x, int ldx, int rows, float normEps, IntPtr inScale, IntPtr expertScale, int normaliseSelected,
            IntPtr idx, IntPtr wt, IntPtr inNormW, float inNormOff, float inNormEps, IntPtr normed, IntPtr bias, int biasWeighs);

        [DllImport("amql_cuda")]
        public static extern int amqe_moe_route_covered(IntPtr e, IntPtr w, int wType, int experts, int hidden, int topK,
            IntPtr x, int ldx, int rows, float normEps, IntPtr inScale, IntPtr expertScale, int normaliseSelected,
            IntPtr idx, IntPtr wt, IntPtr inNormW, float inNormOff, float inNormEps, IntPtr normed, IntPtr bias, int biasWeighs, float cover);

        [DllImport("amql_cuda")]
        public static extern int amqe_moe_experts_some(IntPtr e,
            IntPtr gateUp, int guType, IntPtr guScales, IntPtr guRowScale,
            IntPtr down, int dType, IntPtr dScales, IntPtr dRowScale,
            int experts, int hidden, int inter, int topK, int act,
            IntPtr x, int ldx, int rows, IntPtr idx, IntPtr wt,
            IntPtr order, IntPtr groups, IntPtr glu, IntPtr slots, out int mixed);
    }
}
