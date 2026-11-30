namespace Amql.Cli;

// ── named probes: the maths ───────────────────────────────────────────────────
//
// A probe is a direction r in the residual stream at one tap, read off two prompt
// sets (yes: the behaviour shows, no: it does not), with what the two classes
// project to along it. Everything here is the arithmetic on residual rows and
// their projections, kept apart from the engine so it can be tested on synthetic
// data: the per-tap fit (the same as distil direction's), the midpoint threshold,
// held-out accuracy and AUC, the choice of tap, whether a probe is usable at all,
// and the steering update (scaling the component written along r, and the
// constant a clamp needs).

/// <summary>One tap's direction and what the training rows project to along it.</summary>
/// <param name="Direction">r: normalise(mean_yes − mean_no), projected off the no mean unless raw.</param>
/// <param name="NoMeanVector">The no class's mean residual (what distil direction stores as the good mean).</param>
/// <param name="Gap">|mean_yes − mean_no| / |mean_no|.</param>
/// <param name="YesMean">The yes rows' mean projection along r.</param>
/// <param name="NoMean">The no rows' mean projection along r.</param>
/// <param name="YesSpread">The yes projections' standard deviation.</param>
/// <param name="NoSpread">The no projections' standard deviation.</param>
/// <param name="Separation">d′: (YesMean − NoMean) over the pooled standard deviation.</param>
public sealed record TapFit(float[] Direction, float[] NoMeanVector, double Gap, double YesMean, double NoMean,
    double YesSpread, double NoSpread, double Separation);

/// <summary>How a probe did on prompts it was not fitted on, at one tap.</summary>
public sealed record HeldOutScore(double Separation, double Accuracy, double Auc);

/// <summary>Whether a probe's best tap is usable, and why not when it is not.</summary>
public sealed record ProbeVerdict(bool Usable, string Reason);

public static class ProbeMath
{
    /// <summary>The direction at one tap from the yes and no rows, as distil direction fits it.</summary>
    public static TapFit Fit(IReadOnlyList<float[]> yes, IReadOnlyList<float[]> no, bool projected)
    {
        if (yes.Count == 0 || no.Count == 0) throw new ArgumentException("both classes need at least one row");
        var my = Mean(yes);
        var mn = Mean(no);
        var diff = my.Zip(mn, (a, b) => a - b).ToArray();
        double gap = Math.Sqrt(DirectionalAblation.Dot(diff, diff) / Math.Max(1e-30, DirectionalAblation.Dot(mn, mn)));
        var r = DirectionalAblation.Normalised(diff);
        if (projected)
        {
            var g = DirectionalAblation.Normalised(mn);
            double c = DirectionalAblation.Dot(r, g);
            r = DirectionalAblation.Normalised(r.Zip(g, (a, b) => (float)(a - c * b)).ToArray());
        }
        var py = yes.Select(x => DirectionalAblation.Dot(x, r)).ToArray();
        var pn = no.Select(x => DirectionalAblation.Dot(x, r)).ToArray();
        var (ym, yv) = Stats(py);
        var (nm, nv) = Stats(pn);
        double separation = (ym - nm) / Math.Sqrt(Math.Max(1e-30, (yv + nv) / 2));
        return new TapFit(r, mn, gap, ym, nm, Math.Sqrt(yv), Math.Sqrt(nv), separation);
    }

    /// <summary>The element-wise mean of some rows.</summary>
    public static float[] Mean(IReadOnlyList<float[]> rows)
    {
        var m = new double[rows[0].Length];
        foreach (var row in rows)
        {
            for (int i = 0; i < m.Length; i++) m[i] += row[i];
        }
        return m.Select(v => (float)(v / rows.Count)).ToArray();
    }

    /// <summary>The mean and the sample variance (0 for one value).</summary>
    public static (double Mean, double Variance) Stats(IReadOnlyList<double> p)
    {
        double m = p.Average();
        return (m, p.Count > 1 ? p.Sum(x => (x - m) * (x - m)) / (p.Count - 1) : 0);
    }

    /// <summary>d′ between two sets of projections: the gap of their means over the pooled standard deviation.</summary>
    public static double Separation(IReadOnlyList<double> yes, IReadOnlyList<double> no)
    {
        var (ym, yv) = Stats(yes);
        var (nm, nv) = Stats(no);
        return (ym - nm) / Math.Sqrt(Math.Max(1e-30, (yv + nv) / 2));
    }

    /// <summary>The midpoint of the two classes' mean projections: above it is yes when yes sits above no.</summary>
    public static double Threshold(double yesMean, double noMean) => (yesMean + noMean) / 2;

    /// <summary>Whether a projection reads as yes: on the yes mean's side of the threshold.</summary>
    public static bool IsYes(double projection, double threshold, double yesMean, double noMean) =>
        yesMean >= noMean ? projection > threshold : projection < threshold;

    /// <summary>The share of projections put on their own class's side of the threshold.</summary>
    public static double Accuracy(IReadOnlyList<double> yes, IReadOnlyList<double> no, double threshold, double yesMean, double noMean)
    {
        int right = yes.Count(p => IsYes(p, threshold, yesMean, noMean)) + no.Count(p => !IsYes(p, threshold, yesMean, noMean));
        return (double)right / Math.Max(1, yes.Count + no.Count);
    }

    /// <summary>The area under the ROC curve for "yes projects higher": the chance a random yes
    /// projection is above a random no one, ties counting half (Mann–Whitney U over n_yes·n_no).</summary>
    public static double Auc(IReadOnlyList<double> yes, IReadOnlyList<double> no)
    {
        if (yes.Count == 0 || no.Count == 0) return double.NaN;
        double wins = 0;
        foreach (double y in yes)
        {
            foreach (double n in no) wins += y > n ? 1 : y == n ? 0.5 : 0;
        }
        return wins / ((double)yes.Count * no.Count);
    }

    /// <summary>The held-out score at a tap: d′, accuracy at the training midpoint, and AUC.</summary>
    public static HeldOutScore Score(TapFit fit, IReadOnlyList<float[]> yes, IReadOnlyList<float[]> no)
    {
        var py = yes.Select(x => DirectionalAblation.Dot(x, fit.Direction)).ToArray();
        var pn = no.Select(x => DirectionalAblation.Dot(x, fit.Direction)).ToArray();
        double t = Threshold(fit.YesMean, fit.NoMean);
        return new HeldOutScore(Separation(py, pn), Accuracy(py, pn, t, fit.YesMean, fit.NoMean), Auc(py, pn));
    }

    /// <summary>The taps from <paramref name="from"/> on, best first: by held-out AUC, then held-out d′
    /// (AUC saturates at 1 on a small held-out set; d′ still orders taps that both reach it).</summary>
    public static int[] RankTaps(IReadOnlyList<HeldOutScore> scores, int from = 1) =>
        Enumerable.Range(from, scores.Count - from)
            .Where(t => !double.IsNaN(scores[t].Auc))
            .OrderByDescending(t => scores[t].Auc)
            .ThenByDescending(t => scores[t].Separation)
            .ToArray();

    /// <summary>The standard deviation of the AUC of two classes of this size when the
    /// projections carry nothing (Mann–Whitney's null): √((n₁ + n₂ + 1) / (12·n₁·n₂)).</summary>
    public static double NullAucSpread(int yes, int no) => Math.Sqrt((yes + no + 1.0) / (12.0 * yes * no));

    /// <summary>The standard normal quantile Φ⁻¹(p), by Acklam's rational approximation (|error| &lt; 1.2e-9).</summary>
    public static double NormalQuantile(double p)
    {
        if (p <= 0 || p >= 1) throw new ArgumentOutOfRangeException(nameof(p), "a probability strictly between 0 and 1");
        double[] a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
        double[] b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
        double[] c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
        double[] d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
        const double low = 0.02425;
        if (p < low)
        {
            double q = Math.Sqrt(-2 * Math.Log(p));
            return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
        }
        if (p > 1 - low) return -NormalQuantile(1 - p);
        double s = p - 0.5, r = s * s;
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * s / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
    }

    /// <summary>The lowest held-out AUC that clears chance at the 5% level after the best of
    /// <paramref name="candidates"/> taps was picked on the same held-out prompts (Bonferroni over the
    /// taps: conservative, since neighbouring taps are alike). Above 1 when no AUC can.</summary>
    public static double ChanceAuc(int yes, int no, int candidates, double level = 0.05) =>
        0.5 + NormalQuantile(1 - level / Math.Max(1, candidates)) * NullAucSpread(yes, no);

    /// <summary>Whether the best tap is a usable probe: its held-out AUC at least <paramref name="minAuc"/>
    /// and clear of chance after the choice among <paramref name="candidates"/> taps.</summary>
    public static ProbeVerdict Judge(HeldOutScore best, int heldYes, int heldNo, int candidates, double minAuc)
    {
        double chance = ChanceAuc(heldYes, heldNo, candidates);
        if (double.IsNaN(best.Auc)) return new(false, "there are no held-out prompts to judge it on");
        if (best.Auc < 0.5) return new(false, $"on held-out prompts the classes swap sides (AUC {best.Auc:F2}): the direction does not carry over");
        if (chance > 1)
        {
            return new(false, $"with {heldYes} yes and {heldNo} no held-out prompts, no AUC clears chance after choosing among {candidates} taps: " +
                "give more held-out prompts");
        }
        if (best.Auc < chance)
        {
            return new(false, $"the best held-out AUC ({best.Auc:F2}) does not clear chance ({chance:F2} after choosing among {candidates} taps)");
        }
        if (best.Auc < minAuc) return new(false, $"the best held-out AUC ({best.Auc:F2}) is under {minAuc:F2}");
        return new(true, $"held-out AUC {best.Auc:F2} (chance would reach {chance:F2}), accuracy {best.Accuracy:P0}, d′ {best.Separation:F2}");
    }

    /// <summary>A seeded split of <paramref name="n"/> items: <paramref name="share"/> of them held out
    /// (at least one each side when n ≥ 2, none when share is 0), in their original order.</summary>
    public static (int[] Train, int[] HeldOut) Split(int n, double share, int seed)
    {
        if (share <= 0 || n < 2) return (Enumerable.Range(0, n).ToArray(), []);
        int held = Math.Clamp((int)Math.Round(n * share), 1, n - 1);
        var rng = new Random(seed);
        var order = Enumerable.Range(0, n).OrderBy(_ => rng.Next()).ToArray();
        var heldSet = order.Take(held).ToHashSet();
        return (Enumerable.Range(0, n).Where(i => !heldSet.Contains(i)).ToArray(), Enumerable.Range(0, n).Where(heldSet.Contains).ToArray());
    }

    // ── steering ──

    /// <summary>The change that scales what <paramref name="w"/> (rows = outputs) writes along unit
    /// <paramref name="u"/> by 1 + <paramref name="strength"/>: −1 removes it (ablation), 0 leaves it,
    /// 1 doubles it, −2 flips it. Exact with norm "none" (uᵀW′ = (1 + s)·uᵀW); "full" and "pre" are
    /// distil ablate's norm-preserving forms.</summary>
    public static float[] ScaleDelta(float[] w, int rows, int cols, float[] u, double strength, string norm = "none") =>
        DirectionalAblation.Delta(w, rows, cols, u, (float)-strength, norm);

    /// <summary>A clamp that moves each projection p a share <paramref name="strength"/> of the way to
    /// <paramref name="target"/>: p′ = (1 − s)·p + s·target. The writers' scale is −s and the constant
    /// s·target must be added along r (a bias), split over <paramref name="visits"/> additions when the
    /// bias's layer runs more than once before the tap.</summary>
    public static (double Scale, double Constant) Clamp(double target, double strength, int visits = 1) =>
        (-strength, strength * target / Math.Max(1, visits));

    /// <summary>A bias change of <paramref name="constant"/> along unit <paramref name="r"/>.</summary>
    public static float[] BiasDelta(float[] r, double constant) => r.Select(x => (float)(constant * x)).ToArray();

    /// <summary>The scale strength that takes the <paramref name="from"/> class's mean projection onto
    /// <paramref name="to"/>'s when the writers carry the whole projection: to/from − 1. Null when the
    /// means differ in sign or <paramref name="from"/> is near 0 (no scaling gets there).</summary>
    public static double? RatioStrength(double to, double from)
    {
        if (Math.Abs(from) < 1e-9 * Math.Max(1, Math.Abs(to)) || Math.Sign(to) != Math.Sign(from)) return null;
        return to / from - 1;
    }
}
