namespace Amql.Train;

/// <summary>Where a reward comes from.</summary>
public enum RewardSourceKind
{
    /// <summary>The data line's <c>"expect"</c> or <c>"expect_regex"</c> (<see cref="ExpectReward"/>).</summary>
    Expect,

    /// <summary>A command that scores completions (<see cref="CommandReward"/>).</summary>
    Command,
}

/// <summary>How reward training runs (docs/training.md, "Reward training (GRPO)").</summary>
public sealed class GrpoOptions
{
    /// <summary>The group of each prompt (<see cref="OnPolicyOptions.Samples"/>, at least 2), the longest continuation
    /// and the sync interval, as in on-policy distillation. A group of 8 fills one pass of the device engine.</summary>
    public OnPolicyOptions Sampling { get; set; } = new() { Samples = 8 };

    public RewardSourceKind Source { get; set; } = RewardSourceKind.Expect;

    /// <summary>The scorer's command line, with <see cref="RewardSourceKind.Command"/>.</summary>
    public string? Command { get; set; }

    /// <summary>The longest the scorer may take over one step's completions, in seconds.</summary>
    public double CommandTimeoutSeconds { get; set; } = 300;

    /// <summary>With <see cref="RewardSourceKind.Expect"/>: taken off the reward, times the share of
    /// <see cref="OnPolicyOptions.MaxNewTokens"/> a completion used.</summary>
    public double LengthPenalty { get; set; }

    /// <summary>ε: the surrogate's ratio is clipped to [1 − ε, 1 + ε].</summary>
    public double Clip { get; set; } = 0.2;

    /// <summary>β: the weight of the KL penalty to the weights the run starts from. Above 0 holds a second model.</summary>
    public double Kl { get; set; }
}

/// <summary>Sums over a step's sampled tokens.</summary>
public sealed class GrpoStats
{
    public int Tokens { get; private set; }
    public int Clipped { get; private set; }
    public double KlSum { get; private set; }
    public double AbsLogRatioSum { get; private set; }
    public double AbsLogRatioMax { get; private set; }

    internal void Add(double logRatio, bool clipped, double kl)
    {
        Tokens++;
        Clipped += clipped ? 1 : 0;
        KlSum += kl;
        AbsLogRatioSum += Math.Abs(logRatio);
        AbsLogRatioMax = Math.Max(AbsLogRatioMax, Math.Abs(logRatio));
    }
}

/// <summary>
/// The GRPO loss of a micro-batch (Shao et al. 2024, arXiv:2402.03300, Eq. 3, negated). For a sampled token t with the
/// trainer's log-probability ℓ, the sampler's s, its completion's advantage A, and r = exp(ℓ − s):
/// <c>L = Σ_t c_t·( −min(r·A, clip(r, 1−ε, 1+ε)·A) + β·KL_t )</c>, c_t = 1/(prompts·group·|completion|), and with the
/// reference's log-probability ℓ_ref the paper's estimator (Eq. 4) <c>KL_t = exp(ℓ_ref − ℓ) − (ℓ_ref − ℓ) − 1</c>.
/// <para>∂L/∂ℓ = c·( −A·r where the unclipped branch is the minimum, else 0; + β·(1 − exp(ℓ_ref − ℓ)) ), and ℓ = −nll,
/// so a row weighs the negative of that.</para>
/// </summary>
internal sealed class GrpoObjective : IRowObjective
{
    /// <summary>One target row: its completion's advantage and coefficient, the sampler's log-probability of the token
    /// and the reference's (read only with a KL weight).</summary>
    public readonly record struct Row(double Advantage, double Coefficient, float Sampled, float Reference);

    private readonly Row[] _rows;
    private readonly double _clip, _kl;
    private readonly GrpoStats _stats;

    public GrpoObjective(Row[] rows, double clip, double kl, GrpoStats stats)
    {
        _rows = rows;
        _clip = clip;
        _kl = kl;
        _stats = stats;
    }

    public double Weigh(ReadOnlySpan<float> nll, Span<float> weights)
    {
        if (nll.Length != _rows.Length)
        {
            throw new ArgumentException($"{nll.Length} target rows, {_rows.Length} expected");
        }
        double loss = 0;
        for (int i = 0; i < nll.Length; i++)
        {
            var row = _rows[i];
            double logp = -(double)nll[i];
            double ratio = Math.Exp(logp - row.Sampled);
            // The minimum is the unclipped branch unless the ratio has already moved past the bound the advantage pushes it to.
            bool clipped = row.Advantage > 0 ? ratio > 1 + _clip : row.Advantage < 0 && ratio < 1 - _clip;
            double used = clipped ? row.Advantage > 0 ? 1 + _clip : 1 - _clip : ratio;
            double weight = clipped ? 0 : row.Advantage * ratio;
            double kl = 0;
            if (_kl > 0)
            {
                double gap = row.Reference - logp;
                double towards = Math.Exp(gap);
                kl = towards - gap - 1;
                weight -= _kl * (1 - towards);
            }
            loss += row.Coefficient * (-used * row.Advantage + _kl * kl);
            weights[i] = (float)(row.Coefficient * weight);
            _stats.Add(logp - row.Sampled, clipped, kl);
        }
        return loss;
    }

    /// <summary>
    /// The advantages of one group (§4.1): (reward − mean)/(std + 1e-6), the group's population standard deviation. A
    /// group whose rewards are all equal says nothing about which completion was better: every advantage is exactly 0 and
    /// <paramref name="zeroVariance"/> is set.
    /// </summary>
    public static double[] Advantages(ReadOnlySpan<double> rewards, out bool zeroVariance)
    {
        zeroVariance = true;
        double mean = 0;
        foreach (double r in rewards)
        {
            zeroVariance &= r == rewards[0];
            mean += r / rewards.Length;
        }
        var advantages = new double[rewards.Length];
        if (zeroVariance)
        {
            return advantages;
        }
        double variance = 0;
        foreach (double r in rewards)
        {
            variance += (r - mean) * (r - mean) / rewards.Length;
        }
        double std = Math.Sqrt(variance);
        for (int i = 0; i < rewards.Length; i++)
        {
            advantages[i] = (rewards[i] - mean) / (std + 1e-6);
        }
        return advantages;
    }
}
