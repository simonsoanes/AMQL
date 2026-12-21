namespace Amql.Train;

/// <summary>Which optimiser a full-parameter run steps with (see <see cref="TrainOptions.Optimizer"/>).</summary>
public enum Optimizer
{
    /// <summary>AdamW with decoupled weight decay, clipping and two moments a weight (the default).</summary>
    AdamW,

    /// <summary>Singular value descent (<see cref="Sven"/>): one condition a micro-batch, no moments.</summary>
    Sven,

    /// <summary>SOAP-Muon (<see cref="Amql.Train.SoapMuon"/>): one-sided SOAP then Newton-Schulz on each matrix weight,
    /// AdamW on the rest.</summary>
    SoapMuon,

    /// <summary>Rowan (<see cref="Amql.Train.Rowan"/>): row-wise second moments and Nesterov look-ahead on each matrix
    /// weight with a per-row trust region, AdamW on the rest (docs/rowan.md).</summary>
    Rowan,

    /// <summary>Plain stochastic gradient descent, θ ← θ − lr·g after the clip and decoupled decay; no state. The
    /// reference local SGD (<c>--dp-sync every:1</c>) is checked against (docs/training.md, "Data-parallel").</summary>
    Sgd,
}

/// <summary>
/// The host arithmetic of Sven: Bright-Thonney, Harvey, Lukas and Thaler, "Sven: Singular Value Descent as a
/// Computationally Efficient Natural Gradient Method" (arXiv:2604.01279). No backend: everything here is in double
/// on the host, and the trainer (<see cref="Trainer"/>) does the gradient-sized work.
///
/// <para>There are B conditions, each with a residual R_α ≥ 0, and M is the B × P Jacobian whose row α is ∂R_α/∂θ.
/// The update is δθ = −η M⁺R (Eq. 7), M⁺ the Moore-Penrose pseudoinverse taken through a truncated SVD
/// (Algorithm 1). In the Gram form (Appendix E, Eqs. 48-49, Algorithm 2) G = M Mᵀ = U diag(λ) Uᵀ, σ_i = √λ_i, and
/// with K the kept directions M⁺R = Mᵀ w where w = Σ_{i∈K} u_i σ_i⁻² (u_iᵀR). <see cref="Solve"/> gives w;
/// the trainer forms Mᵀw from the rows it holds.</para>
/// </summary>
public static class Sven
{
    /// <summary>
    /// What <see cref="Solve"/> found. <see cref="Weights"/> is w (one per condition), null when the step fails
    /// (<see cref="Failure"/> says why). <see cref="Rank"/> directions were kept, the largest singular value
    /// is <see cref="Sigma1"/> and the smallest kept <see cref="SigmaMin"/>; <see cref="UpdateNorm"/> is
    /// ‖M⁺R‖ = √(wᵀGw), the update's length before the learning rate.
    /// </summary>
    public sealed record Solution(double[]? Weights, int Rank, double Sigma1, double SigmaMin, double UpdateNorm, string? Failure);

    /// <summary>
    /// A condition's residual and the factor its loss gradient is scaled by to make its Jacobian row, for the
    /// residual exponent κ (Eq. 8): R = ℓ^(κ/2), so ∂R/∂θ = (κ/2)·ℓ^(κ/2−1)·∂ℓ/∂θ. κ = 2 is R = ℓ, factor 1.
    /// A loss of 0 with κ &lt; 2 gives an infinite factor (the caller's finiteness check then skips the step).
    /// </summary>
    public static (double Residual, double RowScale) Condition(double loss, double kappa)
    {
        if (kappa == 2)
        {
            return (loss, 1.0);
        }
        double half = kappa / 2;
        return (Math.Pow(loss, half), half * Math.Pow(loss, half - 1));
    }

    /// <summary>
    /// The eigendecomposition of a symmetric matrix by the cyclic Jacobi method (Golub and Van Loan, Matrix
    /// Computations, 4th ed., §8.5.2-8.5.3, Algorithms 8.5.1 sym.schur2 and 8.5.3): A = V diag(values) Vᵀ, the
    /// eigenvalues in descending order and the eigenvectors the columns of <paramref name="vectors"/> in the same
    /// order. Only the matrix's own entries are read; it is not changed.
    /// </summary>
    public static void Eigen(double[,] symmetric, out double[] values, out double[,] vectors)
    {
        int n = symmetric.GetLength(0);
        if (symmetric.GetLength(1) != n)
        {
            throw new ArgumentException("the matrix must be square");
        }
        var a = (double[,])symmetric.Clone();
        var v = new double[n, n];
        double frob = 0;
        for (int i = 0; i < n; i++)
        {
            v[i, i] = 1;
            for (int j = 0; j < n; j++)
            {
                frob += a[i, j] * a[i, j];
            }
        }
        for (int sweep = 0; sweep < 100; sweep++)
        {
            double off = 0;
            for (int p = 0; p < n; p++)
            {
                for (int q = p + 1; q < n; q++)
                {
                    off += a[p, q] * a[p, q];
                }
            }
            // Converged when the off-diagonal part is below rounding relative to the whole.
            if (off == 0 || off <= 1e-32 * frob)
            {
                break;
            }
            for (int p = 0; p < n - 1; p++)
            {
                for (int q = p + 1; q < n; q++)
                {
                    if (a[p, q] == 0)
                    {
                        continue;
                    }
                    // sym.schur2: the rotation J(p, q, θ) that zeroes a[p,q] in Jᵀ A J.
                    double tau = (a[q, q] - a[p, p]) / (2 * a[p, q]);
                    double t = tau >= 0 ? 1 / (tau + Math.Sqrt(1 + tau * tau)) : -1 / (-tau + Math.Sqrt(1 + tau * tau));
                    double c = 1 / Math.Sqrt(1 + t * t);
                    double s = t * c;
                    for (int k = 0; k < n; k++)
                    {
                        double akp = a[k, p], akq = a[k, q];
                        a[k, p] = c * akp - s * akq;
                        a[k, q] = s * akp + c * akq;
                    }
                    for (int k = 0; k < n; k++)
                    {
                        double apk = a[p, k], aqk = a[q, k];
                        a[p, k] = c * apk - s * aqk;
                        a[q, k] = s * apk + c * aqk;
                    }
                    a[p, q] = a[q, p] = 0;
                    for (int k = 0; k < n; k++)
                    {
                        double vkp = v[k, p], vkq = v[k, q];
                        v[k, p] = c * vkp - s * vkq;
                        v[k, q] = s * vkp + c * vkq;
                    }
                }
            }
        }
        var order = Enumerable.Range(0, n).OrderByDescending(i => a[i, i]).ToArray();
        values = new double[n];
        vectors = new double[n, n];
        for (int j = 0; j < n; j++)
        {
            values[j] = a[order[j], order[j]];
            for (int k = 0; k < n; k++)
            {
                vectors[k, j] = v[k, order[j]];
            }
        }
    }

    /// <summary>
    /// w from the Gram matrix G = M Mᵀ and the residuals R (Appendix E, Algorithm 2): G = U diag(λ) Uᵀ sorted
    /// descending, σ_i = √max(λ_i, 0), K = { i among the first <paramref name="rank"/> (0: all) : σ_i &gt;
    /// <paramref name="rtol"/>·σ_1 }, w = Σ_{i∈K} u_i (u_iᵀR) / σ_i². The update is then δθ = −η Mᵀw. A non-finite
    /// G or R, a zero G, or K empty is a failed step.
    /// </summary>
    public static Solution Solve(double[,] gram, IReadOnlyList<double> residuals, int rank, double rtol)
    {
        int n = gram.GetLength(0);
        if (gram.GetLength(1) != n || residuals.Count != n)
        {
            throw new ArgumentException($"a {gram.GetLength(0)}x{gram.GetLength(1)} Gram matrix for {residuals.Count} residuals");
        }
        if (n == 0)
        {
            return new Solution(null, 0, 0, 0, 0, "no conditions");
        }
        foreach (double g in gram)
        {
            if (!double.IsFinite(g))
            {
                return new Solution(null, 0, double.NaN, double.NaN, double.NaN, "the Gram matrix is not finite");
            }
        }
        if (residuals.Any(r => !double.IsFinite(r)))
        {
            return new Solution(null, 0, double.NaN, double.NaN, double.NaN, "a residual is not finite");
        }
        Eigen(gram, out var lambda, out var u);
        double sigma1 = Math.Sqrt(Math.Max(lambda[0], 0));
        int limit = rank <= 0 ? n : Math.Min(rank, n);
        int kept = 0;
        // Sorted descending, so the kept directions are a prefix.
        while (kept < limit && lambda[kept] > 0 && Math.Sqrt(lambda[kept]) > rtol * sigma1)
        {
            kept++;
        }
        if (kept == 0)
        {
            return new Solution(null, 0, sigma1, 0, 0, sigma1 > 0 ? "no singular value is kept" : "the Gram matrix is zero");
        }
        var w = new double[n];
        for (int i = 0; i < kept; i++)
        {
            double proj = 0;
            for (int a = 0; a < n; a++)
            {
                proj += u[a, i] * residuals[a];
            }
            double coef = proj / lambda[i];   // σ_i⁻² (u_iᵀR), σ_i² = λ_i
            for (int a = 0; a < n; a++)
            {
                w[a] += coef * u[a, i];
            }
        }
        double wGw = 0;
        for (int a = 0; a < n; a++)
        {
            for (int b = 0; b < n; b++)
            {
                wGw += w[a] * gram[a, b] * w[b];
            }
        }
        return new Solution(w, kept, sigma1, Math.Sqrt(lambda[kept - 1]), Math.Sqrt(Math.Max(wGw, 0)), null);
    }
}
