namespace Amql.Train.Block;

/// <summary>How a block's rows are weighed against each other (docs/block-drafter-generation.md, 4.4).</summary>
public enum BlockWeighting
{
    /// <summary>Row j weighs exp(−(j − 1)/γ) (DFlash's fixed decay).</summary>
    Decay,

    /// <summary>D-PACE (arXiv 2605.18810, eq. 8): row j weighs Σ_{m ≥ j} Π_{i ≤ m} q̃_i, the gradient of the
    /// expected accepted length through row j, with q̃ = (1 − α) q + α each row's smoothed chance of being kept.</summary>
    Dpace,

    /// <summary>D-PACE's first factor alone: Π_{i ≤ j} q̃_i (the paper's cumulative-only ablation).</summary>
    DpaceCumulative,

    /// <summary>D-PACE's second factor alone: 1 + Σ_{m > j} Π_{j < i ≤ m} q̃_i (the continuation-only ablation).</summary>
    DpaceContinuation,
}

/// <summary>What each row is scored by: the model's choice alone, or the model's whole distribution there.</summary>
public enum BlockTokenLoss
{
    /// <summary>Cross-entropy against the model's choice (a hard target).</summary>
    CrossEntropy,

    /// <summary>KL(p ‖ q), p the model's distribution and q the drafter's.</summary>
    Kl,

    /// <summary>Total variation ½ Σ |p − q|, which is one less the chance a draft is kept (sampling).</summary>
    Tv,

    /// <summary>LK-λ (arXiv 2602.23881, eqs. 4–5): λ KL + (1 − λ) TV with λ = exp(−η · sg[α]), α = 1 − TV.</summary>
    Lk,

    /// <summary>LK-α: −log α, α = Σ min(p, q) the chance a draft is kept; a hard target makes it the cross-entropy.</summary>
    LkAlpha,

    /// <summary>Rényi-½ (D-PAL, arXiv 2610.28355): −2 log Σ √(p q), which bounds α from both sides.</summary>
    Renyi,
}

/// <summary>The losses and row weights of <see cref="BlockWeighting"/> and <see cref="BlockTokenLoss"/>, in double precision.</summary>
public static class BlockLosses
{
    /// <summary>
    /// The weights of one block's drafted rows (row j = index j − 1) from each row's chance of being kept,
    /// <paramref name="accepted"/> (the drafter's probability of the model's choice, or 1 − TV against the model's
    /// distribution), zero where a row is not <paramref name="valid"/>. A row that is not valid counts as kept in the
    /// products (it ends nothing) and adds nothing to the sums, as SpecForge's <c>dpace_weights</c> does. Not normalised:
    /// the trainer divides by the weight left over all rows. The weights are constants to the gradient (the paper's
    /// stop-gradient).
    /// </summary>
    public static double[] PositionWeights(BlockWeighting kind, ReadOnlySpan<double> accepted, ReadOnlySpan<bool> valid, double alpha, double decay)
    {
        int n = accepted.Length;
        var w = new double[n];
        if (kind == BlockWeighting.Decay)
        {
            for (int j = 0; j < n; j++)
            {
                w[j] = valid[j] ? Math.Exp(-j / decay) : 0;
            }
            return w;
        }
        var prefix = new double[n];
        double run = 1;
        for (int j = 0; j < n; j++)
        {
            double smooth = valid[j] ? (1 - alpha) * Math.Clamp(accepted[j], 0, 1) + alpha : 1;
            run *= smooth;
            prefix[j] = run;
        }
        var suffix = new double[n];
        double sum = 0;
        for (int j = n - 1; j >= 0; j--)
        {
            sum += valid[j] ? prefix[j] : 0;
            suffix[j] = sum;
        }
        for (int j = 0; j < n; j++)
        {
            w[j] = !valid[j] ? 0 : kind switch
            {
                BlockWeighting.Dpace => suffix[j],
                BlockWeighting.DpaceCumulative => prefix[j],
                BlockWeighting.DpaceContinuation => suffix[j] / prefix[j],
                _ => throw new ArgumentOutOfRangeException(nameof(kind)),
            };
        }
        return w;
    }

    /// <summary>
    /// One row's distributional loss between the drafter's logits <paramref name="drafter"/> and the model's
    /// <paramref name="model"/> (both over the vocabulary, after the head's multiplier and softcap), and into
    /// <paramref name="grad"/> (when not empty) its gradient on the drafter's logits times <paramref name="scale"/>.
    /// <paramref name="accepted"/> is α = Σ min(p, q) = 1 − TV, the chance a draft from q is kept under p.
    /// LK's λ is exp(−<paramref name="eta"/> α) taken as a constant, or <paramref name="fixedLambda"/> when given.
    /// </summary>
    public static double Row(BlockTokenLoss kind, ReadOnlySpan<float> drafter, ReadOnlySpan<float> model, Span<float> grad, float scale,
        double eta, out double accepted, double? fixedLambda = null)
    {
        if (kind == BlockTokenLoss.CrossEntropy)
        {
            throw new ArgumentException("cross-entropy takes the model's choice, not its distribution");
        }
        int v = drafter.Length;
        if (model.Length != v || (!grad.IsEmpty && grad.Length != v))
        {
            throw new ArgumentException("the rows are not the same width");
        }
        var lq = LogSoftmax(drafter);
        var lp = LogSoftmax(model);
        double tv = 0, kl = 0, bc = 0;
        for (int i = 0; i < v; i++)
        {
            double p = Math.Exp(lp[i]), q = Math.Exp(lq[i]);
            tv += Math.Abs(p - q);
            if (p > 0) kl += p * (lp[i] - lq[i]);
            bc += Math.Exp(0.5 * (lp[i] + lq[i]));
        }
        tv *= 0.5;
        accepted = Math.Max(0, 1 - tv);
        double alpha = Math.Max(accepted, 1e-12);
        double lambda = fixedLambda ?? Math.Exp(-eta * accepted);
        double loss = kind switch
        {
            BlockTokenLoss.Kl => kl,
            BlockTokenLoss.Tv => tv,
            BlockTokenLoss.Lk => lambda * kl + (1 - lambda) * tv,
            BlockTokenLoss.LkAlpha => -Math.Log(alpha),
            BlockTokenLoss.Renyi => -2 * Math.Log(bc),
            _ => throw new ArgumentOutOfRangeException(nameof(kind)),
        };
        if (grad.IsEmpty)
        {
            return loss;
        }
        // TV's gradient on the logits: g = ½ sign(q − p) on q, through the softmax q ⊙ (g − Σ q g).
        double qg = 0;
        if (kind is BlockTokenLoss.Tv or BlockTokenLoss.Lk or BlockTokenLoss.LkAlpha)
        {
            for (int i = 0; i < v; i++)
            {
                double p = Math.Exp(lp[i]), q = Math.Exp(lq[i]);
                qg += q * 0.5 * Math.Sign(q - p);
            }
        }
        for (int i = 0; i < v; i++)
        {
            double p = Math.Exp(lp[i]), q = Math.Exp(lq[i]);
            double dTv = q * (0.5 * Math.Sign(q - p) - qg);
            double d = kind switch
            {
                BlockTokenLoss.Kl => q - p,
                BlockTokenLoss.Tv => dTv,
                BlockTokenLoss.Lk => lambda * (q - p) + (1 - lambda) * dTv,
                BlockTokenLoss.LkAlpha => dTv / alpha,
                BlockTokenLoss.Renyi => q - Math.Exp(0.5 * (lp[i] + lq[i])) / bc,
                _ => 0,
            };
            grad[i] = (float)(d * scale);
        }
        return loss;
    }

    private static double[] LogSoftmax(ReadOnlySpan<float> z)
    {
        double max = double.NegativeInfinity;
        foreach (float x in z) max = Math.Max(max, x);
        double sum = 0;
        foreach (float x in z) sum += Math.Exp(x - max);
        double lse = max + Math.Log(sum);
        var l = new double[z.Length];
        for (int i = 0; i < z.Length; i++) l[i] = z[i] - lse;
        return l;
    }
}
