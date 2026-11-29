using Amql.Cli;
using Amql.Inference;
using Xunit;

namespace Amql.Tests;

/// <summary>Directional ablation: a matrix stops writing along a direction, by the amount asked, and
/// the norm-preserving form keeps each output row's length.</summary>
public class DirectionalAblationTests
{
    private const int Rows = 12, Cols = 7;

    private static float[] Random(int n, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
    }

    private static float[] Apply(float[] w, float[] delta) => w.Zip(delta, (a, b) => a + b).ToArray();

    /// <summary>uᵀW: what each input column writes along u.</summary>
    private static double[] Along(float[] w, float[] u) =>
        Enumerable.Range(0, Cols).Select(j => Enumerable.Range(0, Rows).Sum(i => (double)u[i] * w[i * Cols + j])).ToArray();

    private static double RowLength(float[] w, int i) => Math.Sqrt(Enumerable.Range(0, Cols).Sum(j => (double)w[i * Cols + j] * w[i * Cols + j]));

    [Theory]
    [InlineData(1f)]
    [InlineData(0.4f)]
    public void Plain_projection_scales_what_is_written_along_the_direction(float lambda)
    {
        var w = Random(Rows * Cols, 1);
        var u = DirectionalAblation.Normalised(Random(Rows, 2));
        var after = Apply(w, DirectionalAblation.Delta(w, Rows, Cols, u, lambda, "none"));
        var before = Along(w, u);
        var now = Along(after, u);
        for (int j = 0; j < Cols; j++) Assert.Equal((1 - lambda) * before[j], now[j], 4);
    }

    [Fact]
    public void Plain_projection_leaves_directions_orthogonal_to_it_alone()
    {
        var w = Random(Rows * Cols, 3);
        var u = DirectionalAblation.Normalised(Random(Rows, 4));
        var o = Random(Rows, 5);
        double c = DirectionalAblation.Dot(o, u);
        o = DirectionalAblation.Normalised(o.Zip(u, (a, b) => (float)(a - c * b)).ToArray());
        var after = Apply(w, DirectionalAblation.Delta(w, Rows, Cols, u, 1, "none"));
        var before = Along(w, o);
        var now = Along(after, o);
        for (int j = 0; j < Cols; j++) Assert.Equal(before[j], now[j], 4);
    }

    [Fact]
    public void Full_normalisation_keeps_every_row_length()
    {
        var w = Random(Rows * Cols, 6);
        var u = DirectionalAblation.Normalised(Random(Rows, 7));
        var after = Apply(w, DirectionalAblation.Delta(w, Rows, Cols, u, 1, "full"));
        for (int i = 0; i < Rows; i++) Assert.Equal(RowLength(w, i), RowLength(after, i), 4);
    }

    [Fact]
    public void Pre_normalisation_removes_the_direction_from_the_normalised_rows()
    {
        var w = Random(Rows * Cols, 8);
        var u = DirectionalAblation.Normalised(Random(Rows, 9));
        var after = Apply(w, DirectionalAblation.Delta(w, Rows, Cols, u, 1, "pre"));
        // Dividing each row by its old length gives back the normalised rows, ablated.
        var unit = new float[w.Length];
        for (int i = 0; i < Rows; i++)
        {
            double n = RowLength(w, i);
            for (int j = 0; j < Cols; j++) unit[i * Cols + j] = (float)(after[i * Cols + j] / n);
        }
        foreach (double a in Along(unit, u)) Assert.Equal(0, a, 4);
    }

    [Fact]
    public void Through_a_post_norm_the_direction_is_gone_after_the_norm()
    {
        var w = Random(Rows * Cols, 10);
        var r = DirectionalAblation.Normalised(Random(Rows, 11));
        var g = Random(Rows, 12).Select(x => x + 1.5f).ToArray();
        var u = DirectionalAblation.ThroughNorm(r, g, 0, layerNorm: false);
        var after = Apply(w, DirectionalAblation.Delta(w, Rows, Cols, u, 1, "none"));
        // RMSNorm(Wx)·g along r is (g ⊙ r)ᵀ(Wx) / rms: zero for every input x.
        var gr = r.Zip(g, (a, b) => a * b).ToArray();
        foreach (double a in Along(after, gr)) Assert.Equal(0, a, 4);
    }

    [Fact]
    public void Kernel_peaks_and_falls_to_the_floor_at_the_span()
    {
        Assert.Equal(1f, DirectionalAblation.KernelWeight(10, 10, 4, 1, 0.25f), 5);
        Assert.Equal(0.625f, DirectionalAblation.KernelWeight(12, 10, 4, 1, 0.25f), 5);
        Assert.Equal(0.25f, DirectionalAblation.KernelWeight(6, 10, 4, 1, 0.25f), 5);
        Assert.Equal(0f, DirectionalAblation.KernelWeight(15, 10, 4, 1, 0.25f));
    }

    [Fact]
    public void Symmetric_solve_inverts_a_positive_definite_system()
    {
        const int n = 9;
        var m = Random(n * n, 13);
        var a = new double[n * n];
        for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
        {
            for (int p = 0; p < n; p++) a[i * n + j] += (double)m[i * n + p] * m[j * n + p];
            if (i == j) a[i * n + j] += 0.5;
        }
        var b = Random(n, 14).Select(x => (double)x).ToArray();
        var x = DirectionalAblation.SolveSymmetric(a, b, n);
        for (int i = 0; i < n; i++) Assert.Equal(b[i], Enumerable.Range(0, n).Sum(j => a[i * n + j] * x[j]), 6);
    }

    [Fact]
    public void Winsorising_clamps_to_the_quantile_of_magnitudes()
    {
        var x = new float[] { 1, -2, 3, -4, 100 };
        DirectionalAblation.Winsorise(x, 0.75);
        Assert.Equal(new float[] { 1, -2, 3, -4, 4 }, x);
    }

    [Fact]
    public void Every_layer_reaches_a_plain_stack()
    {
        var schedule = Enumerable.Range(0, 6).Select(l => new LayerVisit(l, 0, l)).ToList();
        Assert.Equal(new[] { 4, 3, 2, 1, 0 }, DirectionalAblation.ReachingVisits(schedule, _ => false, null, 4));
    }

    [Fact]
    public void Reach_stops_at_the_visit_that_opens_the_block()
    {
        var schedule = Enumerable.Range(0, 8).Select(l => new LayerVisit(l, 0, l)).ToList();
        Assert.Equal(new[] { 6, 5, 4 }, DirectionalAblation.ReachingVisits(schedule, l => l % 4 == 0, null, 6));
    }

    [Fact]
    public void A_loops_second_pass_reaches_back_past_the_first()
    {
        // Layers 0..4, 1..3 looped twice: visits 0 1 2 3 | 1 2 3 | 4.
        int[] layers = [0, 1, 2, 3, 1, 2, 3, 4];
        int[] passes = [0, 0, 0, 0, 1, 1, 1, 0];
        var schedule = layers.Select((l, i) => new LayerVisit(l, passes[i], i)).ToList();
        var loop = new DepthLoopOp { Start = 1, End = 4, Passes = 2 };
        // The second pass restarts from the state before visit 1, so the first pass's visits drop out.
        Assert.Equal(new[] { 7, 6, 5, 4, 0 }, DirectionalAblation.ReachingVisits(schedule, _ => false, loop, 7));
    }

    [Fact]
    public void Conv_lags_follow_the_reference_conv()
    {
        const int c = 5, k = 3;
        var w = Random(c * k, 15);
        var r = DirectionalAblation.Normalised(Random(c, 16));
        var alpha = DirectionalAblation.ConvLags(w, c, k, r);
        // A pulse along r at lag j: the conv's output projected on r.
        for (int j = 0; j < k; j++)
        {
            double along = 0;
            for (int ch = 0; ch < c; ch++)
            {
                double y = (j == 0 ? r[ch] : 0) + w[ch * k + k - 1 - j] * r[ch];
                along += r[ch] * y / Math.Sqrt(k + 1);
            }
            Assert.Equal(along, alpha[j], 6);
        }
    }
}
