namespace Amql.Train;

/// <summary>
/// One trait at one loss tap, as the activation loss reads it (docs/persona-vectors.md, sections 3 and 4 A, F): the
/// gap g (the unit), the target c in gap units, the weight w, the aim band's two distances below and above the
/// target (τ⁻ and τ⁺, in gap units; +∞ on an open side), the base's mean projection b (the absolute form's zero), and
/// an optional floor and ceiling as raw projections (mechanism F; null: none).
/// </summary>
public sealed record PersonaTraitTerm(double Gap, double Target, double Weight, double BelowAim, double AboveAim, double BaseMean,
    double? Floor = null, double? Ceiling = null)
{
    /// <summary>The distance of <paramref name="e"/> outside [−τ⁻, +τ⁺] (0 inside): dz_τ(e) of section 4.</summary>
    public double DeadZone(double e) => e > AboveAim ? e - AboveAim : e < -BelowAim ? e + BelowAim : 0;

    /// <summary>The distance of <paramref name="e"/> outside [−d, +d]: a neutral row's band, the same on both sides
    /// whatever the trait's accepted band (a wanted trait open above may still not drift up on neutral prompts).</summary>
    public static double Symmetric(double e, double d) => e > d ? e - d : e < -d ? e + d : 0;
}

/// <summary>Which rows of a pass the loss reads, and how.</summary>
public sealed class PersonaRows
{
    /// <summary>The response rows (indices into the pass's rows).</summary>
    public required int[] Rows { get; init; }

    /// <summary>Each response row's sequence (the absolute form averages within one).</summary>
    public required int[] Sequence { get; init; }

    /// <summary>Shift form: the base's projection of each response row on each trait, [row][trait] (null: the
    /// absolute form).</summary>
    public double[][]? Base { get; init; }

    /// <summary>Each response row's targets, [row][trait] (the spec's c on a persona anchor; 0 on a neutral one when
    /// the spec leaves the neutral prompts at the base).</summary>
    public required double[][] Targets { get; init; }

    /// <summary>Rows of neutral prompts left at the base: their dead zone is ±<see cref="NeutralAllowance"/> on every
    /// trait, not the trait's accepted band (null: none).</summary>
    public bool[]? Neutral { get; init; }

    /// <summary>The drift a neutral row may show either way, in gap units: aim·d (d the rules' drift allowance; the
    /// same aim a persona row's band is narrowed by), 0 in raw units.</summary>
    public double NeutralAllowance { get; init; }
}

/// <summary>What one tap's loss gave over the rows of a pass, for the step's log.</summary>
public sealed class PersonaTapFigures
{
    public double Loss;

    /// <summary>Per trait: Σ z over the response rows (z: the shift from the base, or the coefficient), Σ e (z − c)
    /// and the rows inside the aim band; and the rows counted.</summary>
    public double[] SumZ = [], SumResidual = [];
    public int[] Inside = [];
    public int Rows;

    /// <summary>Of those, the neutral rows and, per trait, the neutral rows inside their ±allowance (reported apart:
    /// in raw units their allowance is 0, and they would hide the persona rows' share).</summary>
    public int NeutralRows;
    public int[] NeutralInside = [];

    /// <summary>Per trait: the rows below the floor (and above the ceiling).</summary>
    public int[] OutsideBound = [];

    public static PersonaTapFigures For(int traits) =>
        new() { SumZ = new double[traits], SumResidual = new double[traits], Inside = new int[traits], OutsideBound = new int[traits], NeutralInside = new int[traits] };

    public void Add(PersonaTapFigures o)
    {
        Loss += o.Loss;
        Rows += o.Rows;
        NeutralRows += o.NeutralRows;
        for (int i = 0; i < SumZ.Length; i++)
        {
            SumZ[i] += o.SumZ[i];
            SumResidual[i] += o.SumResidual[i];
            Inside[i] += o.Inside[i];
            NeutralInside[i] += o.NeutralInside[i];
            OutsideBound[i] += o.OutsideBound[i];
        }
    }
}

/// <summary>
/// The activation loss and the floor on the host, in double, from the projections P = H·V̂ᵀ of a pass's rows at one
/// tap (docs/persona-vectors.md, section 4 A and F). Every term is a sum over rows (or sequences) divided by a
/// normaliser fixed for the step (N response rows, S sequences), so micro-batches and replicas add.
/// <list type="bullet">
/// <item>Shift form: e = (p − q)/g − c; L = λ/(2N) Σ_r Σ_i w·dz(e)²; ∂L/∂p = λ/N · w·dz(e)/g.</item>
/// <item>Absolute form: z̄_s = mean over the sequence's rows of (p − b)/g; L = λ/(2S) Σ_s Σ_i w·dz(z̄ − c)²;
/// ∂L/∂p_r = λ/S · 1/|R_s| · w·dz/g.</item>
/// <item>Floor: L = λ/(2N) Σ_r Σ_i w·max(0, τ − p)²/g²; ∂L/∂p = −λ/N · w·max(0, τ − p)/g². The ceiling mirrors it.</item>
/// </list>
/// The gradient on the residual is ∂L/∂P · V̂ (the caller's product).
/// </summary>
public static class PersonaLoss
{
    /// <summary>The loss at one tap and ∂L/∂P ([pass rows][traits], zero off the response rows).</summary>
    public static (PersonaTapFigures Figures, double[][] DP) Evaluate(IReadOnlyList<PersonaTraitTerm> traits, PersonaRows rows,
        Func<int, int, double> projection, int passRows, double lambda, int normaliserRows, int normaliserSequences)
    {
        int k = traits.Count;
        var figures = PersonaTapFigures.For(k);
        var dp = new double[passRows][];
        for (int r = 0; r < passRows; r++)
        {
            dp[r] = new double[k];
        }
        int n = rows.Rows.Length;
        figures.Rows = n;
        figures.NeutralRows = rows.Neutral?.Count(x => x) ?? 0;
        if (n == 0 || lambda == 0)
        {
            return (figures, dp);
        }
        double invN = normaliserRows > 0 ? 1.0 / normaliserRows : 0;
        double loss = 0;
        if (rows.Base is { } q)
        {
            for (int j = 0; j < n; j++)
            {
                int r = rows.Rows[j];
                for (int i = 0; i < k; i++)
                {
                    var t = traits[i];
                    double z = (projection(r, i) - q[j][i]) / t.Gap;
                    double e = z - rows.Targets[j][i];
                    bool neutral = rows.Neutral?[j] == true;
                    double d = neutral ? PersonaTraitTerm.Symmetric(e, rows.NeutralAllowance) : t.DeadZone(e);
                    figures.SumZ[i] += z;
                    figures.SumResidual[i] += e;
                    if (d == 0) (neutral ? figures.NeutralInside : figures.Inside)[i]++;
                    loss += lambda * t.Weight * d * d * 0.5 * invN;
                    dp[r][i] += lambda * invN * t.Weight * d / t.Gap;
                }
            }
        }
        else
        {
            // The absolute form: one mean a sequence.
            var bySeq = new SortedDictionary<int, List<int>>();
            for (int j = 0; j < n; j++)
            {
                if (!bySeq.TryGetValue(rows.Sequence[j], out var list))
                {
                    bySeq[rows.Sequence[j]] = list = new List<int>();
                }
                list.Add(j);
            }
            double invS = normaliserSequences > 0 ? 1.0 / normaliserSequences : 0;
            foreach (var (_, members) in bySeq)
            {
                for (int i = 0; i < k; i++)
                {
                    var t = traits[i];
                    double zSum = 0;
                    foreach (int j in members)
                    {
                        double z = (projection(rows.Rows[j], i) - t.BaseMean) / t.Gap;
                        zSum += z;
                        figures.SumZ[i] += z;
                    }
                    // A sequence's rows share its target (they are one reply's).
                    double c = rows.Targets[members[0]][i];
                    double e = zSum / members.Count - c;
                    bool neutral = rows.Neutral?[members[0]] == true;
                    double d = neutral ? PersonaTraitTerm.Symmetric(e, rows.NeutralAllowance) : t.DeadZone(e);
                    figures.SumResidual[i] += e * members.Count;
                    if (d == 0) (neutral ? figures.NeutralInside : figures.Inside)[i] += members.Count;
                    loss += lambda * t.Weight * d * d * 0.5 * invS;
                    double each = lambda * invS / members.Count * t.Weight * d / t.Gap;
                    foreach (int j in members)
                    {
                        dp[rows.Rows[j]][i] += each;
                    }
                }
            }
        }
        // The floor and the ceiling: one-sided, a row at a time.
        for (int i = 0; i < k; i++)
        {
            var t = traits[i];
            if (t.Floor is null && t.Ceiling is null)
            {
                continue;
            }
            double g2 = t.Gap * t.Gap;
            for (int j = 0; j < n; j++)
            {
                int r = rows.Rows[j];
                double p = projection(r, i);
                if (t.Floor is { } lo && p < lo)
                {
                    double m = lo - p;
                    loss += lambda * t.Weight * m * m * 0.5 * invN / g2;
                    dp[r][i] -= lambda * invN * t.Weight * m / g2;
                    figures.OutsideBound[i]++;
                }
                if (t.Ceiling is { } hi && p > hi)
                {
                    double m = p - hi;
                    loss += lambda * t.Weight * m * m * 0.5 * invN / g2;
                    dp[r][i] += lambda * invN * t.Weight * m / g2;
                    figures.OutsideBound[i]++;
                }
            }
        }
        figures.Loss = loss;
        return (figures, dp);
    }
}
