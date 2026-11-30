using System.Numerics;
using System.Runtime.InteropServices;
using Amql.Inference;

namespace Amql.Cli;

// ── keep-set protection: an edit that cannot move what a keep set uses ────────
//
// A weight edit W → W + ΔW changes a matrix's output on input x by ΔW·x. Over a
// keep set (prompts whose behaviour must not move) the matrix reads inputs whose
// Gram is G = Σ x xᵀ, and the edit moves them by
//
//     damage(ΔW) = Σ ‖ΔW x‖² = tr(ΔW G ΔWᵀ).
//
// Protection replaces ΔW by an update that keep inputs cannot see:
//
//   hard  ΔW' = ΔW·P, P the projector onto the eigenvectors of G that the keep set
//         barely uses. The rest (the leading eigenvectors, up to a share of G's
//         trace or down to a floor relative to its largest eigenvalue) are blocked,
//         so ΔW'·x ≈ 0 for every keep input.
//   soft  ΔW' = ΔW·λ(G + λI)⁻¹, with λ = ridge × trace(G)/k (the mean eigenvalue,
//         the relative ridge the rest of distil uses). It is the minimiser of
//         λ‖ΔW' − ΔW‖² + tr(ΔW' G ΔW'ᵀ): stay as close to the edit as possible,
//         paying for every unit of keep damage. Along an eigenvector with
//         eigenvalue σ the edit keeps the share λ/(σ + λ) of itself.
//
// What it costs the edit is measured the same way over the edit's own prompts:
// tr(ΔW' G_edit ΔW'ᵀ) / tr(ΔW G_edit ΔWᵀ) is how much of the edit's effect there
// survives.

/// <summary>Keep-set protection of a weight edit (see the file header).</summary>
public static class KeepProtection
{
    private static ParallelOptions Options => new() { MaxDegreeOfParallelism = ComputeBudget.Cores };

    /// <summary>λ of the soft form: <paramref name="ridge"/> × trace(G)/k.</summary>
    public static double SoftLambda(double[] gram, int k, double ridge)
    {
        double trace = 0;
        for (int i = 0; i < k; i++) trace += gram[(long)i * k + i];
        return ridge * trace / k + 1e-30;
    }

    /// <summary>ΔW' = ΔW·λ(G + λI)⁻¹ for ΔW [rows × cols] row-major and G [cols × cols].</summary>
    public static float[] Soft(float[] delta, int rows, int cols, double[] gram, double ridge)
    {
        Check(delta, rows, cols, gram);
        double lambda = SoftLambda(gram, cols, ridge);
        var a = (double[])gram.Clone();
        for (int i = 0; i < cols; i++) a[(long)i * cols + i] += lambda;
        // (G + λI)·ΔW'ᵀ = λ·ΔWᵀ: ΔWᵀ column-major is ΔW row-major, so each row of ΔW is a right-hand side.
        var b = new double[delta.Length];
        for (long i = 0; i < b.LongLength; i++) b[i] = lambda * delta[i];
        var x = DirectionalAblation.SolveSymmetric(a, b, cols, rows);
        var result = new float[delta.Length];
        for (long i = 0; i < result.LongLength; i++) result[i] = (float)x[i];
        return result;
    }

    /// <summary>How many leading eigendirections (eigenvalues sorted descending) the hard
    /// form blocks: those holding the share <paramref name="energy"/> of the trace, or those
    /// at or above <paramref name="floor"/> × the largest eigenvalue.</summary>
    public static int Blocked(double[] values, double? energy, double? floor)
    {
        if ((energy is null) == (floor is null)) throw new ArgumentException("give the energy share or the floor, not both");
        if (values.Length == 0 || values[0] <= 0) return 0;
        if (floor is { } f)
        {
            int m = 0;
            while (m < values.Length && values[m] >= f * values[0]) m++;
            return m;
        }
        double total = values.Where(v => v > 0).Sum(), want = energy!.Value * total, sum = 0;
        int count = 0;
        while (count < values.Length && sum < want && values[count] > 0) sum += values[count++];
        return count;
    }

    /// <summary>ΔW' = ΔW·(I − U Uᵀ), U the leading eigenvectors of G that <see cref="Blocked"/>
    /// picks; <paramref name="blocked"/> says how many.</summary>
    public static float[] Hard(float[] delta, int rows, int cols, double[] gram, double? energy, double? floor, out int blocked)
    {
        Check(delta, rows, cols, gram);
        var (values, vectors) = SymmetricEigen.Decompose(gram, cols);
        blocked = Blocked(values, energy, floor);
        if (blocked == 0) return (float[])delta.Clone();
        // U as rows (one eigenvector a row), then C = ΔW·U [rows × m] and ΔW' = ΔW − C·Uᵀ.
        var u = new float[(long)blocked * cols];
        for (long i = 0; i < u.LongLength; i++) u[i] = (float)vectors[i];
        int m = blocked;
        var c = Product(delta, u, rows, cols, m);
        var ut = new float[(long)cols * m];   // Uᵀ as rows of the product: row j holds U[·, j]
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < cols; j++) ut[(long)j * m + i] = u[(long)i * cols + j];
        }
        var back = Product(c, ut, rows, m, cols);
        var result = new float[delta.Length];
        for (long i = 0; i < result.LongLength; i++) result[i] = delta[i] - back[i];
        return result;
    }

    /// <summary>tr(D G Dᵀ) = Σ over rows d of dᵀGd: how far D moves the inputs whose Gram is G,
    /// in squared length summed over them.</summary>
    public static double Damage(float[] d, int rows, int cols, double[] gram)
    {
        Check(d, rows, cols, gram);
        var g = new float[gram.LongLength];
        for (long i = 0; i < g.LongLength; i++) g[i] = (float)gram[i];
        var dg = Product(d, g, rows, cols, cols);   // D·Gᵀ = D·G
        double total = 0;
        var partial = new double[rows];
        Parallel.For(0, rows, Options, r =>
        {
            long at = (long)r * cols;
            double s = 0;
            for (int j = 0; j < cols; j++) s += (double)dg[at + j] * d[at + j];
            partial[r] = s;
        });
        foreach (double s in partial) total += s;
        return total;
    }

    /// <summary>A·Bᵀ for A [m × k] and B [n × k], row-major: cuBLAS when there is a GPU.</summary>
    private static float[] Product(float[] a, float[] b, int m, int k, int n)
    {
        if (CudaShim.Enabled && CudaShim.TryGemmTransposedBF32WithMap(a, b, m, k, n, out var gpu) && gpu is not null) return gpu;
        var c = new float[(long)m * n];
        Parallel.For(0, m, Options, i =>
        {
            var ai = a.AsSpan((int)((long)i * k), k);
            for (int j = 0; j < n; j++) c[(long)i * n + j] = (float)SymmetricEigen.Dot(ai, b.AsSpan((int)((long)j * k), k));
        });
        return c;
    }

    private static void Check(float[] d, int rows, int cols, double[] gram)
    {
        if ((long)rows * cols != d.LongLength) throw new ArgumentException($"a [{rows} x {cols}] matrix has {(long)rows * cols} elements, not {d.LongLength}");
        if ((long)cols * cols != gram.LongLength) throw new ArgumentException($"a Gram for {cols} inputs has {(long)cols * cols} elements, not {gram.LongLength}");
    }
}

/// <summary>What protection did to one matrix: keep damage before and after, relative to
/// what the keep inputs pass through W itself, and the share of the edit's effect on the
/// edit prompts that survives.</summary>
public sealed record ProtectionReport(double KeepBefore, double KeepAfter, double KeepScale, double? EditBefore, double? EditAfter)
{
    /// <summary>tr(ΔW G ΔWᵀ) / tr(W G Wᵀ): how far the edit moves the keep inputs' outputs.</summary>
    public double RelativeBefore => KeepScale > 0 ? KeepBefore / KeepScale : double.NaN;

    /// <summary>The same after protection.</summary>
    public double RelativeAfter => KeepScale > 0 ? KeepAfter / KeepScale : double.NaN;

    /// <summary>tr(ΔW' G_edit ΔW'ᵀ) / tr(ΔW G_edit ΔWᵀ); null without edit prompts.</summary>
    public double? EditSurvives => EditBefore is { } b && EditAfter is { } a ? (b > 0 ? a / b : double.NaN) : null;

    public static ProtectionReport Of(float[] w, float[] delta, float[] protectedDelta, int rows, int cols, double[] keep, double[]? edit) => new(
        KeepProtection.Damage(delta, rows, cols, keep),
        KeepProtection.Damage(protectedDelta, rows, cols, keep),
        KeepProtection.Damage(w, rows, cols, keep),
        edit is null ? null : KeepProtection.Damage(delta, rows, cols, edit),
        edit is null ? null : KeepProtection.Damage(protectedDelta, rows, cols, edit));
}

/// <summary>
/// Eigenvalues and eigenvectors of a real symmetric matrix: Householder reduction to
/// tridiagonal form, then the implicit QL iteration (the EISPACK tred2/tql2 pair, as JAMA
/// gives them). The working matrix is kept transposed, so every inner loop runs along a
/// row; the O(n³) updates run in parallel within the compute budget. The cyclic Jacobi in
/// <c>LowRankSvd</c> suits the few hundred columns it sees, not a projection's thousands.
/// </summary>
public static class SymmetricEigen
{
    /// <summary>Eigenvalues sorted descending, and the eigenvectors as rows
    /// (row i, of length n, belongs to value i). <paramref name="a"/> (n × n, row-major,
    /// symmetric) is left alone.</summary>
    public static (double[] Values, double[] Vectors) Decompose(double[] a, int n)
    {
        if ((long)n * n != a.LongLength) throw new ArgumentException($"a {n} x {n} matrix has {(long)n * n} elements, not {a.LongLength}");
        var options = new ParallelOptions { MaxDegreeOfParallelism = ComputeBudget.Cores };
        // w[j][k] stands for JAMA's V[k][j]; the input is symmetric, so it starts as a copy.
        var w = new double[(long)n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++) w[(long)i * n + j] = 0.5 * (a[(long)i * n + j] + a[(long)j * n + i]);
        }
        var d = new double[n];
        var e = new double[n];
        Tridiagonalise(w, d, e, n, options);
        Diagonalise(w, d, e, n);

        var order = Enumerable.Range(0, n).OrderByDescending(i => d[i]).ToArray();
        var values = new double[n];
        var vectors = new double[(long)n * n];
        for (int r = 0; r < n; r++)
        {
            values[r] = d[order[r]];
            Array.Copy(w, (long)order[r] * n, vectors, (long)r * n, n);
        }
        return (values, vectors);
    }

    private static Span<double> Row(double[] w, int n, int row, int from, int to) =>
        w.AsSpan((int)((long)row * n + from), to - from);

    private static void Tridiagonalise(double[] w, double[] d, double[] e, int n, ParallelOptions options)
    {
        for (int j = 0; j < n; j++) d[j] = w[(long)j * n + n - 1];
        var old = new double[n];
        for (int i = n - 1; i > 0; i--)
        {
            double scale = 0, h = 0;
            for (int k = 0; k < i; k++) scale += Math.Abs(d[k]);
            if (scale == 0)
            {
                e[i] = d[i - 1];
                for (int j = 0; j < i; j++)
                {
                    d[j] = w[(long)j * n + i - 1];
                    w[(long)j * n + i] = 0;
                    w[(long)i * n + j] = 0;
                }
            }
            else
            {
                for (int k = 0; k < i; k++)
                {
                    d[k] /= scale;
                    h += d[k] * d[k];
                }
                double f = d[i - 1], g = Math.Sqrt(h);
                if (f > 0) g = -g;
                e[i] = scale * g;
                h -= f * g;
                d[i - 1] = f - g;
                Array.Clear(e, 0, i);
                // e = A·d over the leading i × i block (its lower triangle is row j's tail of w).
                for (int j = 0; j < i; j++)
                {
                    f = d[j];
                    w[(long)i * n + j] = f;
                    var tail = Row(w, n, j, j + 1, i);
                    g = e[j] + w[(long)j * n + j] * f + Dot(tail, d.AsSpan(j + 1, i - j - 1));
                    Axpy(f, tail, e.AsSpan(j + 1, i - j - 1));
                    e[j] = g;
                }
                f = 0;
                for (int j = 0; j < i; j++)
                {
                    e[j] /= h;
                    f += e[j] * d[j];
                }
                double hh = f / (h + h);
                for (int j = 0; j < i; j++) e[j] -= hh * d[j];
                Array.Copy(d, old, i);
                int top = i;
                Parallel.For(0, top, options, j =>
                {
                    double fj = old[j], gj = e[j];
                    var row = Row(w, n, j, j, top);
                    var ek = e.AsSpan(j, top - j);
                    var dk = old.AsSpan(j, top - j);
                    Axpy(-fj, ek, row);
                    Axpy(-gj, dk, row);
                });
                for (int j = 0; j < i; j++)
                {
                    d[j] = w[(long)j * n + i - 1];
                    w[(long)j * n + i] = 0;
                }
            }
            d[i] = h;
        }

        // Accumulate the transformations.
        for (int i = 0; i < n - 1; i++)
        {
            w[(long)i * n + n - 1] = w[(long)i * n + i];
            w[(long)i * n + i] = 1;
            double h = d[i + 1];
            if (h != 0)
            {
                int top = i + 1;
                var v = new double[top];
                for (int k = 0; k < top; k++) d[k] = w[(long)(i + 1) * n + k] / h;
                Array.Copy(w, (long)(i + 1) * n, v, 0, top);
                Parallel.For(0, top, options, j =>
                {
                    var row = Row(w, n, j, 0, top);
                    double g = Dot(v, row);
                    Axpy(-g, d.AsSpan(0, top), row);
                });
            }
            for (int k = 0; k <= i; k++) w[(long)(i + 1) * n + k] = 0;
        }
        for (int j = 0; j < n; j++)
        {
            d[j] = w[(long)j * n + n - 1];
            w[(long)j * n + n - 1] = 0;
        }
        w[(long)(n - 1) * n + n - 1] = 1;
        e[0] = 0;
    }

    private static void Diagonalise(double[] w, double[] d, double[] e, int n)
    {
        for (int i = 1; i < n; i++) e[i - 1] = e[i];
        e[n - 1] = 0;
        double f = 0, tst1 = 0, eps = Math.Pow(2, -52);
        for (int l = 0; l < n; l++)
        {
            tst1 = Math.Max(tst1, Math.Abs(d[l]) + Math.Abs(e[l]));
            int m = l;
            while (m < n && Math.Abs(e[m]) > eps * tst1) m++;
            if (m == n) m = n - 1;
            if (m > l)
            {
                int iterations = 0;
                do
                {
                    if (++iterations > 300) throw new InvalidOperationException("the eigenvalue iteration did not converge");
                    double g = d[l];
                    double p = (d[l + 1] - g) / (2 * e[l]);
                    double r = Hypot(p, 1);
                    if (p < 0) r = -r;
                    d[l] = e[l] / (p + r);
                    d[l + 1] = e[l] * (p + r);
                    double dl1 = d[l + 1], h = g - d[l];
                    for (int i = l + 2; i < n; i++) d[i] -= h;
                    f += h;
                    p = d[m];
                    double c = 1, c2 = 1, c3 = 1, el1 = e[l + 1], s = 0, s2 = 0;
                    for (int i = m - 1; i >= l; i--)
                    {
                        c3 = c2;
                        c2 = c;
                        s2 = s;
                        g = c * e[i];
                        h = c * p;
                        r = Hypot(p, e[i]);
                        e[i + 1] = s * r;
                        s = e[i] / r;
                        c = p / r;
                        p = c * d[i] - s * g;
                        d[i + 1] = h + s * (c * g + s * d[i]);
                        Rotate(Row(w, n, i, 0, n), Row(w, n, i + 1, 0, n), c, s);
                    }
                    p = -s * s2 * c3 * el1 * e[l] / dl1;
                    e[l] = s * p;
                    d[l] = c * p;
                }
                while (Math.Abs(e[l]) > eps * tst1);
            }
            d[l] += f;
            e[l] = 0;
        }
    }

    private static double Hypot(double a, double b)
    {
        double x = Math.Abs(a), y = Math.Abs(b);
        if (x < y) (x, y) = (y, x);
        if (x == 0) return 0;
        double t = y / x;
        return x * Math.Sqrt(1 + t * t);
    }

    /// <summary>(x, y) ← (c·x − s·y, s·x + c·y), element by element.</summary>
    private static void Rotate(Span<double> x, Span<double> y, double c, double s)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated && x.Length >= Vector<double>.Count)
        {
            var vx = MemoryMarshal.Cast<double, Vector<double>>(x);
            var vy = MemoryMarshal.Cast<double, Vector<double>>(y);
            var vc = new Vector<double>(c);
            var vs = new Vector<double>(s);
            for (int k = 0; k < vx.Length; k++)
            {
                var a = vx[k];
                var b = vy[k];
                vx[k] = vc * a - vs * b;
                vy[k] = vs * a + vc * b;
            }
            i = vx.Length * Vector<double>.Count;
        }
        for (; i < x.Length; i++)
        {
            double a = x[i], b = y[i];
            x[i] = c * a - s * b;
            y[i] = s * a + c * b;
        }
    }

    /// <summary>y ← y + a·x.</summary>
    private static void Axpy(double a, ReadOnlySpan<double> x, Span<double> y)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated && x.Length >= Vector<double>.Count)
        {
            var vx = MemoryMarshal.Cast<double, Vector<double>>(x);
            var vy = MemoryMarshal.Cast<double, Vector<double>>(y);
            var va = new Vector<double>(a);
            for (int k = 0; k < vx.Length; k++) vy[k] += va * vx[k];
            i = vx.Length * Vector<double>.Count;
        }
        for (; i < x.Length; i++) y[i] += a * x[i];
    }

    internal static double Dot(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        int i = 0;
        double sum = 0;
        if (Vector.IsHardwareAccelerated && x.Length >= Vector<double>.Count)
        {
            var vx = MemoryMarshal.Cast<double, Vector<double>>(x);
            var vy = MemoryMarshal.Cast<double, Vector<double>>(y);
            var acc = Vector<double>.Zero;
            for (int k = 0; k < vx.Length; k++) acc += vx[k] * vy[k];
            sum = Vector.Dot(acc, Vector<double>.One);
            i = vx.Length * Vector<double>.Count;
        }
        for (; i < x.Length; i++) sum += x[i] * y[i];
        return sum;
    }

    internal static double Dot(ReadOnlySpan<float> x, ReadOnlySpan<float> y)
    {
        int i = 0;
        double sum = 0;
        if (Vector.IsHardwareAccelerated && x.Length >= Vector<float>.Count)
        {
            var vx = MemoryMarshal.Cast<float, Vector<float>>(x);
            var vy = MemoryMarshal.Cast<float, Vector<float>>(y);
            for (int k = 0; k < vx.Length; k++) sum += Vector.Dot(vx[k], vy[k]);
            i = vx.Length * Vector<float>.Count;
        }
        for (; i < x.Length; i++) sum += (double)x[i] * y[i];
        return sum;
    }
}
