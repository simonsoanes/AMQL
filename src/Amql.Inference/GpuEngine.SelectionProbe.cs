using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>A routing as <see cref="GpuEngine.SelectionProbe"/> sees it: the layer, the rows routed
/// (a prompt chunk's or a step's), the router's scores (before the softmax, row-major
/// [rows x experts]) and the picks ([rows x topK], highest first).</summary>
internal sealed record ExpertRouting(int Layer, int Rows, int Experts, int TopK, double[] Scores, int[] Picks);

public sealed partial class GpuEngine
{
    /// <summary>Test hook: when set, every routing of a routed FFN on this engine (on a distributed model's
    /// coordinator, every layer whose experts are divided) is handed to it after the router ran. Returning
    /// picks ([rows x topK]) replaces the engine's own for that routing, weighted from the same scores as the
    /// router weights its own; null keeps them. The scores are computed on the host from the router's weights
    /// and input, in double, as the router kernel computes them. Each call waits for the device, so decode
    /// steps (local and distributed) run uncaptured while it is set; prompts and decode steps only, not the
    /// other captured passes (a drafter's, a looped model's).</summary>
    internal Func<ExpertRouting, int[]?>? SelectionProbe { get; set; }

    // The router's weights, scale and expert scale on the host, per layer, once read.
    private readonly Dictionary<int, (double[] W, float[]? Scale, float[]? ExpertScale)> _probeRouters = new();

    private void ProbeSelection(int layer, RoutedFfnOp op, DeviceMatrix router, IntPtr routerScale, IntPtr expertScale, IntPtr routerIn, int rows)
    {
        if (SelectionProbe is not { } probe)
        {
            return;
        }
        Check(Native.amqe_sync(_engine), "selection probe");
        int e = op.NumExperts, h = _hidden, k = op.TopK;
        if (!_probeRouters.TryGetValue(layer, out var rw))
        {
            var w = new double[(long)e * h];
            if (router.Type == 1)
            {
                var f = new float[w.Length];
                Download(f, router.Ptr);
                for (long i = 0; i < w.Length; i++)
                {
                    w[i] = f[i];
                }
            }
            else
            {
                var u = new ushort[w.Length];   // bf16
                Download(u, router.Ptr);
                for (long i = 0; i < w.Length; i++)
                {
                    w[i] = BitConverter.Int32BitsToSingle(u[i] << 16);
                }
            }
            float[]? scale = null, expert = null;
            if (routerScale != IntPtr.Zero)
            {
                Download(scale = new float[h], routerScale);
            }
            if (expertScale != IntPtr.Zero)
            {
                Download(expert = new float[e], expertScale);
            }
            _probeRouters[layer] = rw = (w, scale, expert);
        }
        var x = new float[(long)rows * h];
        Download(x, routerIn);
        var picks = new int[rows * k];
        Download(picks, _routeIdx);

        // As moe_route_kernel: the row normalised when the router has its own norm, times the scale and
        // 1/sqrt(hidden) when it has a scale, then a dot with each expert's row.
        var scores = new double[(long)rows * e];
        double eps = op.RouterInputNormEps ?? 0;
        double root = rw.Scale is null ? 1 : 1 / Math.Sqrt(h);
        var xs = new double[h];
        for (int r = 0; r < rows; r++)
        {
            double inv = 1;
            if (eps > 0)
            {
                double ss = 0;
                for (int c = 0; c < h; c++)
                {
                    ss += (double)x[(long)r * h + c] * x[(long)r * h + c];
                }
                inv = 1 / Math.Sqrt(ss / h + eps);
            }
            for (int c = 0; c < h; c++)
            {
                xs[c] = x[(long)r * h + c] * inv * (rw.Scale is null ? 1 : rw.Scale[c] * root);
            }
            for (int j = 0; j < e; j++)
            {
                double s = 0;
                for (int c = 0; c < h; c++)
                {
                    s += rw.W[(long)j * h + c] * xs[c];
                }
                scores[(long)r * e + j] = s;
            }
        }
        if (probe(new ExpertRouting(layer, rows, e, k, scores, picks)) is not { } want)
        {
            return;
        }
        if (want.Length != picks.Length || want.Any(p => p < 0 || p >= e))
        {
            throw new ArgumentException($"layer {layer}: a selection probe returned {want.Length} picks for {rows} rows of top {k} of {e} experts");
        }
        // The picks given, weighted as the router weights its own (moe_route_kernel's last step).
        bool selected = op.RoutingPolicy == ExpertRoutingPolicy.NormalisedOverSelected;
        var weights = new float[rows * k];
        for (int r = 0; r < rows; r++)
        {
            double m = double.NegativeInfinity, all = 0, chosen = 0;
            for (int j = 0; j < e; j++)
            {
                m = Math.Max(m, scores[(long)r * e + j]);
            }
            for (int j = 0; j < e; j++)
            {
                all += Math.Exp(scores[(long)r * e + j] - m);
            }
            for (int q = 0; q < k; q++)
            {
                chosen += Math.Exp(scores[(long)r * e + want[r * k + q]] - m);
            }
            for (int q = 0; q < k; q++)
            {
                int ex = want[r * k + q];
                weights[r * k + q] = (float)(Math.Exp(scores[(long)r * e + ex] - m) / (selected ? chosen : all) * (rw.ExpertScale?[ex] ?? 1f));
            }
        }
        Upload(_routeIdx, want);
        Upload(_routeW, weights);
    }
}
