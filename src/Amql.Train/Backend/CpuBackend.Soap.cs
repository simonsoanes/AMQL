namespace Amql.Train;

/// <summary>The managed SOAP-Muon kernels (IBackend.Soap.cs), in double: the reference for the device's.</summary>
public sealed partial class CpuBackend
{
    internal static void CheckSquare(Tensor a, Tensor result, string what)
    {
        if (a.Rows != a.Cols || result.Rows != a.Rows || result.Cols != a.Cols)
        {
            throw new ArgumentException($"{what}: a {a.Rows}x{a.Cols} matrix into {result.Rows}x{result.Cols}; both square and the same size");
        }
    }

    /// <summary>Householder QR (Golub and Van Loan, Matrix Computations, 4th ed., Algorithm 5.2.1, with Q accumulated
    /// backwards as in §5.1.6), in double. Each reflection is I − 2vvᵀ/(vᵀv) with v = x − βe₁, β = −sign(x₁)‖x‖ (the
    /// choice LAPACK's geqrf makes, so R's diagonal signs usually agree with the device's; nothing relies on that).</summary>
    public void QrOrthonormal(Tensor a, Tensor q)
    {
        CheckSquare(a, q, "QR");
        int n = a.Rows;
        var src = H(a);
        var r = new double[(long)n * n];
        for (long i = 0; i < r.LongLength; i++)
        {
            r[i] = src[i];
        }
        var vs = new double[n][];
        var vtvs = new double[n];
        for (int j = 0; j < n; j++)
        {
            double norm = 0;
            for (int i = j; i < n; i++)
            {
                norm += r[(long)i * n + j] * r[(long)i * n + j];
            }
            norm = Math.Sqrt(norm);
            if (norm == 0)
            {
                continue;       // the column is already zero below the diagonal: no reflection
            }
            double alpha = r[(long)j * n + j];
            double beta = alpha >= 0 ? -norm : norm;
            var v = new double[n - j];
            v[0] = alpha - beta;
            for (int i = j + 1; i < n; i++)
            {
                v[i - j] = r[(long)i * n + j];
            }
            double vtv = 0;
            foreach (double x in v)
            {
                vtv += x * x;
            }
            if (vtv == 0)
            {
                continue;
            }
            vs[j] = v;
            vtvs[j] = vtv;
            int col0 = j;
            For(n - j, c =>
            {
                int col = col0 + c;
                double s = 0;
                for (int i = col0; i < n; i++)
                {
                    s += v[i - col0] * r[(long)i * n + col];
                }
                double f = 2 * s / vtv;
                for (int i = col0; i < n; i++)
                {
                    r[(long)i * n + col] -= f * v[i - col0];
                }
            });
        }
        // Q = H₀H₁…H_{n−1}: applied to I from the last reflection back.
        var qd = new double[(long)n * n];
        for (int i = 0; i < n; i++)
        {
            qd[(long)i * n + i] = 1;
        }
        for (int j = n - 1; j >= 0; j--)
        {
            if (vs[j] is not { } v)
            {
                continue;
            }
            double vtv = vtvs[j];
            int row0 = j;
            For(n, col =>
            {
                double s = 0;
                for (int i = row0; i < n; i++)
                {
                    s += v[i - row0] * qd[(long)i * n + col];
                }
                double f = 2 * s / vtv;
                for (int i = row0; i < n; i++)
                {
                    qd[(long)i * n + col] -= f * v[i - row0];
                }
            });
        }
        var dst = H(q);
        for (long i = 0; i < qd.LongLength; i++)
        {
            dst[i] = (float)qd[i];
        }
    }

    /// <summary>The cyclic Jacobi method of <see cref="Sven.Eigen"/>, in double, on the matrix made symmetric from its
    /// upper triangle (the triangle the device's syevd is given).</summary>
    public void SymmetricEigen(Tensor a, Tensor vectors, Tensor values)
    {
        CheckSquare(a, vectors, "eigendecomposition");
        int n = a.Rows;
        if (values.Length != n)
        {
            throw new ArgumentException($"eigendecomposition: {values.Length} values for a {n}x{n} matrix");
        }
        var src = H(a);
        var s = new double[n, n];
        for (int i = 0; i < n; i++)
        {
            for (int j = i; j < n; j++)
            {
                s[i, j] = s[j, i] = src[(long)i * n + j];
            }
        }
        Sven.Eigen(s, out var lambda, out var v);
        var vec = H(vectors);
        var val = H(values);
        for (int i = 0; i < n; i++)
        {
            val[i] = (float)lambda[i];
            for (int j = 0; j < n; j++)
            {
                vec[(long)i * n + j] = (float)v[i, j];
            }
        }
    }

    public void DivideBySqrt(Tensor x, Tensor v, float eps, Tensor y)
    {
        var xs = H(x);
        var vs = H(v);
        var ys = H(y);
        Ranges(y.Length, (s, e) =>
        {
            for (long i = s; i < e; i++)
            {
                ys[i] = xs[i] / (MathF.Sqrt(vs[i]) + eps);
            }
        });
    }
}
