using System.Numerics;

namespace Amql.Inference.Memory;

/// <summary>
/// The fixed projection a memory pack's keys go through: subtract the corpus states' mean, then
/// project onto their top principal subspace (<c>dim</c> orthonormal rows).
///
/// <para>Why PCA and not a seeded random projection: a model's final hidden states are far from
/// isotropic. A few directions (the shared mean, a handful of very large dimensions) carry most of
/// the norm and say little about which state is which; a random projection to 64 dimensions keeps
/// L2 distances only to within about 1/√64 of the whole norm, which those directions dominate,
/// while centring and keeping the directions that vary most across the corpus spends all 64
/// dimensions on what tells states apart. Only the subspace matters (distance is invariant to a
/// rotation within it), so it is found by randomised subspace iteration on a sample of states,
/// with no eigendecomposition: a few passes of B ← orth(Bᵀ-projected rows back through Xᵀ). Seeded
/// and summed in a fixed order, so the same states give the same projection.</para>
/// </summary>
public static class MemoryProjection
{
    /// <param name="rows">m × <paramref name="width"/> states, row-major.</param>
    public static (float[] Mean, float[] Projection) Fit(float[] rows, int m, int width, int dim, int seed = 1, int iterations = 6)
    {
        if (m <= dim)
        {
            throw new ArgumentException($"fitting a {dim}-dimensional projection needs more than {dim} states, not {m}");
        }
        if (rows.Length < (long)m * width)
        {
            throw new ArgumentException("fewer rows than m × width");
        }
        var options = new ParallelOptions { MaxDegreeOfParallelism = ComputeBudget.Cores };
        var mean = new float[width];
        {
            var sum = new double[width];
            for (int i = 0; i < m; i++)
            {
                var row = rows.AsSpan(i * width, width);
                for (int c = 0; c < width; c++)
                {
                    sum[c] += row[c];
                }
            }
            for (int c = 0; c < width; c++)
            {
                mean[c] = (float)(sum[c] / m);
            }
        }

        var rng = new Random(seed);
        var basis = new float[dim * width];
        for (int i = 0; i < basis.Length; i++)
        {
            basis[i] = (float)Gaussian(rng);
        }
        Orthonormalise(basis, dim, width, rng);
        var y = new float[m * dim];
        var meanDot = new float[dim];
        for (int it = 0; it < iterations; it++)
        {
            var b = basis;
            for (int j = 0; j < dim; j++)
            {
                meanDot[j] = MemoryPack.Dot(b.AsSpan(j * width, width), mean);
            }
            // Y = (X − mean) Bᵀ
            System.Threading.Tasks.Parallel.For(0, m, options, i =>
            {
                var row = rows.AsSpan(i * width, width);
                for (int j = 0; j < dim; j++)
                {
                    y[i * dim + j] = MemoryPack.Dot(b.AsSpan(j * width, width), row) - meanDot[j];
                }
            });
            // B ← Yᵀ (X − mean), one basis row per task, summed in row order.
            var next = new float[dim * width];
            System.Threading.Tasks.Parallel.For(0, dim, options, j =>
            {
                var target = next.AsSpan(j * width, width);
                double weight = 0;
                for (int i = 0; i < m; i++)
                {
                    float w = y[i * dim + j];
                    weight += w;
                    Axpy(w, rows.AsSpan(i * width, width), target);
                }
                Axpy((float)-weight, mean, target);
            });
            Orthonormalise(next, dim, width, rng);
            basis = next;
        }
        return (mean, basis);
    }

    /// <summary>A state through the projection (not scaled): z = P (h − mean).</summary>
    public static void Apply(float[] mean, float[] projection, int dim, ReadOnlySpan<float> hidden, Span<float> z)
    {
        int width = mean.Length;
        for (int j = 0; j < dim; j++)
        {
            var p = projection.AsSpan(j * width, width);
            z[j] = MemoryPack.Dot(p, hidden) - MemoryPack.Dot(p, mean);
        }
    }

    private static void Axpy(float a, ReadOnlySpan<float> x, Span<float> y)
    {
        int i = 0, w = Vector<float>.Count;
        var va = new Vector<float>(a);
        for (; i <= x.Length - w; i += w)
        {
            (new Vector<float>(y.Slice(i, w)) + va * new Vector<float>(x.Slice(i, w))).CopyTo(y.Slice(i, w));
        }
        for (; i < x.Length; i++)
        {
            y[i] += a * x[i];
        }
    }

    /// <summary>Modified Gram–Schmidt on the rows, in double; a row that vanishes is replaced by a
    /// random one and orthogonalised again.</summary>
    private static void Orthonormalise(float[] rows, int count, int width, Random rng)
    {
        var work = new double[width];
        for (int j = 0; j < count; j++)
        {
            for (int attempt = 0; ; attempt++)
            {
                for (int c = 0; c < width; c++)
                {
                    work[c] = rows[j * width + c];
                }
                for (int k = 0; k < j; k++)
                {
                    double dot = 0;
                    for (int c = 0; c < width; c++)
                    {
                        dot += work[c] * rows[k * width + c];
                    }
                    for (int c = 0; c < width; c++)
                    {
                        work[c] -= dot * rows[k * width + c];
                    }
                }
                double norm = 0;
                foreach (double v in work)
                {
                    norm += v * v;
                }
                norm = Math.Sqrt(norm);
                if (norm > 1e-6 || attempt >= 4)
                {
                    for (int c = 0; c < width; c++)
                    {
                        rows[j * width + c] = (float)(norm > 0 ? work[c] / norm : 0);
                    }
                    break;
                }
                for (int c = 0; c < width; c++)
                {
                    rows[j * width + c] = (float)Gaussian(rng);
                }
            }
        }
    }

    private static double Gaussian(Random rng)
    {
        double u = 1 - rng.NextDouble(), v = rng.NextDouble();
        return Math.Sqrt(-2 * Math.Log(u)) * Math.Cos(2 * Math.PI * v);
    }
}
