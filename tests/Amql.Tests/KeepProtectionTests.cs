using Amql.Cli;
using Xunit;

namespace Amql.Tests;

/// <summary>Keep-set protection: after the hard form an edit no longer moves the keep inputs,
/// the soft form is the ridge closed form, and the report's traces are the sums they stand for.</summary>
public class KeepProtectionTests
{
    private const int Out = 10, In = 16;

    private static float[] Random(int n, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
    }

    /// <summary>Σ x xᵀ over the rows of x [n × k].</summary>
    private static double[] Gram(float[] x, int n, int k)
    {
        var g = new double[k * k];
        for (int r = 0; r < n; r++)
        {
            for (int i = 0; i < k; i++)
            {
                for (int j = 0; j < k; j++) g[i * k + j] += (double)x[r * k + i] * x[r * k + j];
            }
        }
        return g;
    }

    private static double[] Times(float[] w, int rows, int cols, ReadOnlySpan<float> x)
    {
        var y = new double[rows];
        for (int o = 0; o < rows; o++)
        {
            for (int j = 0; j < cols; j++) y[o] += (double)w[o * cols + j] * x[j];
        }
        return y;
    }

    private static double SquaredLength(double[] y) => y.Sum(v => v * v);

    /// <summary>Σ ‖D x‖² over the rows of x, computed directly.</summary>
    private static double Moved(float[] d, float[] x, int n) =>
        Enumerable.Range(0, n).Sum(r => SquaredLength(Times(d, Out, In, x.AsSpan(r * In, In))));

    /// <summary>Rows orthogonal to every row of <paramref name="keep"/> (Gram-Schmidt on random ones).</summary>
    private static float[] Orthogonal(float[] keep, int nKeep, int n, int seed)
    {
        var basis = new List<double[]>();
        foreach (var v in Enumerable.Range(0, nKeep).Select(r => keep.Skip(r * In).Take(In).Select(x => (double)x).ToArray()))
        {
            var u = (double[])v.Clone();
            foreach (var b in basis)
            {
                double c = u.Zip(b, (p, q) => p * q).Sum();
                for (int i = 0; i < In; i++) u[i] -= c * b[i];
            }
            double len = Math.Sqrt(u.Sum(x => x * x));
            basis.Add(u.Select(x => x / len).ToArray());
        }
        var raw = Random(n * In, seed);
        var result = new float[n * In];
        for (int r = 0; r < n; r++)
        {
            var u = raw.Skip(r * In).Take(In).Select(x => (double)x).ToArray();
            foreach (var b in basis)
            {
                double c = u.Zip(b, (p, q) => p * q).Sum();
                for (int i = 0; i < In; i++) u[i] -= c * b[i];
            }
            for (int i = 0; i < In; i++) result[r * In + i] = (float)u[i];
        }
        return result;
    }

    [Fact]
    public void Eigen_decomposition_reproduces_a_symmetric_matrix()
    {
        const int n = 37;
        var r = Random(n * n, 1);
        var a = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++) a[i * n + j] = r[i * n + j] + r[j * n + i];
        }
        var (values, vectors) = SymmetricEigen.Decompose(a, n);
        for (int i = 1; i < n; i++) Assert.True(values[i - 1] >= values[i]);
        for (int v = 0; v < n; v++)
        {
            for (int i = 0; i < n; i++)
            {
                double av = 0;
                for (int j = 0; j < n; j++) av += a[i * n + j] * vectors[v * n + j];
                Assert.Equal(values[v] * vectors[v * n + i], av, 9);
            }
            for (int u = 0; u <= v; u++)
            {
                double dot = 0;
                for (int i = 0; i < n; i++) dot += vectors[u * n + i] * vectors[v * n + i];
                Assert.Equal(u == v ? 1 : 0, dot, 9);
            }
        }
    }

    [Fact]
    public void Eigen_decomposition_of_a_low_rank_gram_has_zero_tail()
    {
        var x = Random(5 * In, 2);
        var (values, _) = SymmetricEigen.Decompose(Gram(x, 5, In), In);
        Assert.True(values[4] > 1e-3);
        for (int i = 5; i < In; i++) Assert.Equal(0, values[i], 9);
    }

    [Fact]
    public void Hard_protection_stops_the_edit_moving_keep_inputs()
    {
        var keep = Random(6 * In, 3);
        var edit = Orthogonal(keep, 6, 4, 4);
        var dw = Random(Out * In, 5);
        var gram = Gram(keep, 6, In);
        var after = KeepProtection.Hard(dw, Out, In, gram, energy: null, floor: 1e-9, out int blocked);
        Assert.Equal(6, blocked);
        Assert.True(Moved(dw, keep, 6) > 1);
        Assert.True(Moved(after, keep, 6) < 1e-8);
        // Inputs the keep set never uses see the whole edit.
        for (int r = 0; r < 4; r++)
        {
            var before = Times(dw, Out, In, edit.AsSpan(r * In, In));
            var now = Times(after, Out, In, edit.AsSpan(r * In, In));
            for (int o = 0; o < Out; o++) Assert.Equal(before[o], now[o], 4);
        }
    }

    [Fact]
    public void Blocked_count_follows_energy_or_floor()
    {
        double[] values = [10, 5, 3, 1, 0.5, 0.5, 0];
        Assert.Equal(1, KeepProtection.Blocked(values, energy: 0.5, floor: null));
        Assert.Equal(2, KeepProtection.Blocked(values, energy: 0.75, floor: null));
        Assert.Equal(3, KeepProtection.Blocked(values, energy: 0.9, floor: null));
        Assert.Equal(6, KeepProtection.Blocked(values, energy: 1, floor: null));
        Assert.Equal(3, KeepProtection.Blocked(values, energy: null, floor: 0.3));
        Assert.Equal(6, KeepProtection.Blocked(values, energy: null, floor: 0.05));
        Assert.Throws<ArgumentException>(() => KeepProtection.Blocked(values, 0.9, 0.1));
    }

    [Fact]
    public void Hard_protection_by_energy_blocks_the_leading_directions()
    {
        // Keep inputs along e0 (energy 100) and e1 (energy 1): 0.95 of the energy blocks e0 alone.
        var keep = new float[2 * In];
        keep[0] = 10;
        keep[In + 1] = 1;
        var dw = Random(Out * In, 6);
        var after = KeepProtection.Hard(dw, Out, In, Gram(keep, 2, In), energy: 0.95, floor: null, out int blocked);
        Assert.Equal(1, blocked);
        for (int o = 0; o < Out; o++)
        {
            Assert.Equal(0, after[o * In], 5);
            for (int j = 1; j < In; j++) Assert.Equal(dw[o * In + j], after[o * In + j], 5);
        }
    }

    [Fact]
    public void Soft_protection_is_the_ridge_closed_form()
    {
        var keep = Random(20 * In, 7);
        var gram = Gram(keep, 20, In);
        var dw = Random(Out * In, 8);
        const double ridge = 0.05;
        double lambda = KeepProtection.SoftLambda(gram, In, ridge);
        double trace = Enumerable.Range(0, In).Sum(i => gram[i * In + i]);
        Assert.Equal(ridge * trace / In, lambda, 9);
        var after = KeepProtection.Soft(dw, Out, In, gram, ridge);
        // ΔW'(G + λI) = λΔW.
        for (int o = 0; o < Out; o++)
        {
            for (int j = 0; j < In; j++)
            {
                double v = lambda * after[o * In + j];
                for (int i = 0; i < In; i++) v += after[o * In + i] * gram[i * In + j];
                Assert.Equal(lambda * dw[o * In + j], v, 3);
            }
        }
        // Along an eigenvector with eigenvalue σ the edit keeps λ/(σ + λ) of itself.
        var (values, vectors) = SymmetricEigen.Decompose(gram, In);
        foreach (int e in new[] { 0, In / 2, In - 1 })
        {
            var u = vectors.AsSpan(e * In, In).ToArray().Select(x => (float)x).ToArray();
            var before = Times(dw, Out, In, u);
            var now = Times(after, Out, In, u);
            double share = lambda / (values[e] + lambda);
            for (int o = 0; o < Out; o++) Assert.Equal(share * before[o], now[o], 4);
        }
        Assert.True(Moved(after, keep, 20) < Moved(dw, keep, 20));
    }

    [Fact]
    public void Report_numbers_are_the_traces_they_name()
    {
        var keep = Random(6 * In, 9);
        var edit = Random(4 * In, 10);
        var w = Random(Out * In, 11);
        var dw = Random(Out * In, 12);
        var gk = Gram(keep, 6, In);
        var ge = Gram(edit, 4, In);
        Assert.Equal(Moved(dw, keep, 6), KeepProtection.Damage(dw, Out, In, gk), 3);

        var after = KeepProtection.Hard(dw, Out, In, gk, energy: null, floor: 1e-9, out _);
        var report = ProtectionReport.Of(w, dw, after, Out, In, gk, ge);
        Assert.Equal(Moved(dw, keep, 6), report.KeepBefore, 3);
        Assert.Equal(Moved(after, keep, 6), report.KeepAfter, 3);
        Assert.Equal(Moved(w, keep, 6), report.KeepScale, 3);
        Assert.Equal(Moved(dw, keep, 6) / Moved(w, keep, 6), report.RelativeBefore, 4);
        Assert.True(report.RelativeAfter < 1e-6);
        Assert.Equal(Moved(after, edit, 4) / Moved(dw, edit, 4), report.EditSurvives!.Value, 4);
        Assert.True(report.EditSurvives > 0 && report.EditSurvives < 1);

        // Edit prompts the keep set never uses keep the whole edit.
        var apart = Orthogonal(keep, 6, 4, 13);
        var whole = ProtectionReport.Of(w, dw, after, Out, In, gk, Gram(apart, 4, In));
        Assert.Equal(1, whole.EditSurvives!.Value, 4);
        Assert.Null(ProtectionReport.Of(w, dw, after, Out, In, gk, null).EditSurvives);
    }

    [Fact]
    public void Symmetric_solve_takes_several_right_hand_sides()
    {
        const int n = 9, columns = 3;
        var x = Random(30 * n, 14);
        var a = Gram(x, 30, n);
        var b = Random(n * columns, 15).Select(v => (double)v).ToArray();
        var solved = DirectionalAblation.SolveSymmetric(a, b, n, columns);
        for (int c = 0; c < columns; c++)
        {
            var one = DirectionalAblation.SolveSymmetric(a, b.Skip(c * n).Take(n).ToArray(), n);
            for (int i = 0; i < n; i++)
            {
                double ax = 0;
                for (int j = 0; j < n; j++) ax += a[i * n + j] * solved[c * n + j];
                Assert.Equal(b[c * n + i], ax, 6);
                Assert.Equal(one[i], solved[c * n + i], 9);
            }
        }
    }
}
