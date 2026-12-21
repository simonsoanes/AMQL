using System.Globalization;

namespace Amql.Persona;

/// <summary>The persona point at one tap: the solve's coefficients a, the shift Δ = V̂ᵀa, and how well posed it was.</summary>
/// <param name="TapIndex">The tap index (0 the embeddings).</param>
/// <param name="Traits">The traits in the order of <paramref name="Coefficients"/>.</param>
/// <param name="Coefficients">a: G a = g ⊙ c (or c in raw units).</param>
/// <param name="Shift">Δ^ℓ, hidden wide.</param>
/// <param name="Condition">The Gram's condition number (largest over smallest eigenvalue).</param>
/// <param name="Warnings">Pairs whose cosine is high enough to note (|cos| at or above the warning level).</param>
public sealed record PersonaShift(int TapIndex, string[] Traits, double[] Coefficients, double[] Shift, double Condition, IReadOnlyList<string> Warnings);

/// <summary>
/// The arithmetic of section 3: unit directions, the Gram solve that turns targets (projections) into the
/// smallest residual shift that moves every trait by its target, held traits included; composition of trait
/// vectors; and projectOut. Everything in double.
/// </summary>
public static class PersonaMath
{
    /// <summary>The condition number above which a spec is refused at a tap (about cos 0.9998 for two traits).</summary>
    public const double DefaultConditionLimit = 1e4;

    /// <summary>The |cos| from which a pair is noted.</summary>
    public const double CosineWarning = 0.9;

    public static double Dot(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        double s = 0;
        for (int i = 0; i < a.Length; i++)
        {
            s += a[i] * b[i];
        }
        return s;
    }

    public static double Dot(ReadOnlySpan<float> a, ReadOnlySpan<double> b)
    {
        double s = 0;
        for (int i = 0; i < a.Length; i++)
        {
            s += a[i] * b[i];
        }
        return s;
    }

    public static double Norm(ReadOnlySpan<double> a) => Math.Sqrt(Dot(a, a));

    /// <summary>The unit vector along <paramref name="v"/>, in double; zero for a zero vector.</summary>
    public static double[] Unit(ReadOnlySpan<float> v)
    {
        var d = new double[v.Length];
        for (int i = 0; i < d.Length; i++)
        {
            d[i] = v[i];
        }
        return Unit(d);
    }

    public static double[] Unit(double[] v)
    {
        double n = Norm(v);
        return n == 0 ? new double[v.Length] : v.Select(x => x / n).ToArray();
    }

    /// <summary>G = V̂ V̂ᵀ for unit rows.</summary>
    public static double[,] Gram(IReadOnlyList<double[]> dirs)
    {
        int k = dirs.Count;
        var g = new double[k, k];
        for (int i = 0; i < k; i++)
        {
            for (int j = i; j < k; j++)
            {
                g[i, j] = g[j, i] = Dot(dirs[i], dirs[j]);
            }
        }
        return g;
    }

    /// <summary>Solves G x = b for symmetric positive definite G by Cholesky; null when G is not positive definite.</summary>
    public static double[]? CholeskySolve(double[,] g, double[] b)
    {
        int k = b.Length;
        var l = new double[k, k];
        for (int i = 0; i < k; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double s = g[i, j];
                for (int p = 0; p < j; p++)
                {
                    s -= l[i, p] * l[j, p];
                }
                if (i == j)
                {
                    if (s <= 0)
                    {
                        return null;
                    }
                    l[i, i] = Math.Sqrt(s);
                }
                else
                {
                    l[i, j] = s / l[j, j];
                }
            }
        }
        var y = new double[k];
        for (int i = 0; i < k; i++)
        {
            double s = b[i];
            for (int p = 0; p < i; p++)
            {
                s -= l[i, p] * y[p];
            }
            y[i] = s / l[i, i];
        }
        var x = new double[k];
        for (int i = k - 1; i >= 0; i--)
        {
            double s = y[i];
            for (int p = i + 1; p < k; p++)
            {
                s -= l[p, i] * x[p];
            }
            x[i] = s / l[i, i];
        }
        return x;
    }

    /// <summary>The eigenvalues of a symmetric matrix (cyclic Jacobi), ascending.</summary>
    public static double[] SymmetricEigenvalues(double[,] m)
    {
        int n = m.GetLength(0);
        var a = (double[,])m.Clone();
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
            if (off < 1e-30)
            {
                break;
            }
            for (int p = 0; p < n; p++)
            {
                for (int q = p + 1; q < n; q++)
                {
                    if (Math.Abs(a[p, q]) < 1e-300)
                    {
                        continue;
                    }
                    double theta = (a[q, q] - a[p, p]) / (2 * a[p, q]);
                    double t = Math.Sign(theta == 0 ? 1 : theta) / (Math.Abs(theta) + Math.Sqrt(theta * theta + 1));
                    double c = 1 / Math.Sqrt(t * t + 1), s = t * c;
                    for (int r = 0; r < n; r++)
                    {
                        double arp = a[r, p], arq = a[r, q];
                        a[r, p] = c * arp - s * arq;
                        a[r, q] = s * arp + c * arq;
                    }
                    for (int r = 0; r < n; r++)
                    {
                        double apr = a[p, r], aqr = a[q, r];
                        a[p, r] = c * apr - s * aqr;
                        a[q, r] = s * apr + c * aqr;
                    }
                }
            }
        }
        return Enumerable.Range(0, n).Select(i => a[i, i]).Order().ToArray();
    }

    /// <summary>The condition number of a symmetric positive semi-definite matrix: infinity when singular.</summary>
    public static double Condition(double[,] g)
    {
        if (g.GetLength(0) == 0)
        {
            return 1;
        }
        var ev = SymmetricEigenvalues(g);
        double hi = ev[^1], lo = ev[0];
        return lo <= hi * 1e-15 ? double.PositiveInfinity : hi / lo;
    }

    /// <summary>
    /// The persona point at one tap (section 3): solve G a = g ⊙ c (raw units: G a = c) and Δ = V̂ᵀ a, the smallest
    /// shift that moves every trait's projection by its target, zeros included. Refused, with the pair named, when
    /// the Gram's condition is above <paramref name="conditionLimit"/>, and with the trait named when a trait has no
    /// direction or no gap at this tap.
    /// </summary>
    public static PersonaShift Solve(IReadOnlyList<(string Name, double Target)> targets, PersonaVectors vectors, int tapIndex,
        bool rawUnits = false, double conditionLimit = DefaultConditionLimit)
    {
        int k = targets.Count;
        var dirs = new double[k][];
        var rhs = new double[k];
        for (int i = 0; i < k; i++)
        {
            var (name, target) = targets[i];
            var v = vectors[name];
            dirs[i] = v.Direction(tapIndex);
            if (Norm(dirs[i]) == 0)
            {
                throw new PersonaSpecException($"trait \"{name}\" has no direction at tap {PersonaVectors.TapId(tapIndex)} (its mean difference is zero)");
            }
            double gap = v.Gap(tapIndex);
            if (!rawUnits && !(Math.Abs(gap) > 0))
            {
                throw new PersonaSpecException($"trait \"{name}\" has no gap at tap {PersonaVectors.TapId(tapIndex)}: its classes do not separate along it");
            }
            rhs[i] = rawUnits ? target : gap * target;
        }
        var g = Gram(dirs);
        double cond = Condition(g);
        var warnings = new List<string>();
        (int I, int J, double Cos) worst = (-1, -1, 0);
        for (int i = 0; i < k; i++)
        {
            for (int j = i + 1; j < k; j++)
            {
                double c = g[i, j];
                if (Math.Abs(c) > Math.Abs(worst.Cos))
                {
                    worst = (i, j, c);
                }
                if (Math.Abs(c) >= CosineWarning)
                {
                    warnings.Add(string.Create(CultureInfo.InvariantCulture,
                        $"\"{targets[i].Name}\" and \"{targets[j].Name}\" have cosine {c:F4} at tap {PersonaVectors.TapId(tapIndex)}: their targets are hard to tell apart"));
                }
            }
        }
        if (!(cond <= conditionLimit))
        {
            string pair = worst.I >= 0
                ? string.Create(CultureInfo.InvariantCulture, $"\"{targets[worst.I].Name}\" and \"{targets[worst.J].Name}\" (cosine {worst.Cos:F6})")
                : "its traits";
            throw new PersonaSpecException(string.Create(CultureInfo.InvariantCulture,
                $"at tap {PersonaVectors.TapId(tapIndex)} the traits' Gram has condition {cond:G3}, above {conditionLimit:G3}: {pair} point the same way, so their targets cannot be told apart"));
        }
        var a = CholeskySolve(g, rhs) ?? throw new PersonaSpecException($"at tap {PersonaVectors.TapId(tapIndex)} the traits' Gram is not positive definite");
        int hidden = vectors.Hidden;
        var shift = new double[hidden];
        for (int i = 0; i < k; i++)
        {
            for (int h = 0; h < hidden; h++)
            {
                shift[h] += a[i] * dirs[i][h];
            }
        }
        return new PersonaShift(tapIndex, targets.Select(t => t.Name).ToArray(), a, shift, cond, warnings);
    }

    /// <summary>
    /// The shifts that steer to <paramref name="targets"/> (gap units, or raw with <c>units: raw</c>) at the taps the
    /// spec's <c>taps.steer</c> chooses, as (tap id, shift) pairs in tap order, all-zero shifts left out:
    /// <c>all-incremental</c> (the default; the paper's J.3: at each tap the difference of its Δ and the previous tap's,
    /// so the sum reaching any tap is that tap's own Δ), <c>all</c> (Δ^ℓ at every tap), <c>best</c> (one tap: the chosen
    /// tap of the trait with the largest target) or a list of tap ids. The embeddings are never steered.
    /// </summary>
    public static List<(int TapId, double[] Shift)> SteerShifts(PersonaSpec spec, PersonaVectors vectors,
        IReadOnlyList<(string Name, double Target)> targets)
    {
        bool raw = spec.Units == "raw";
        int taps = vectors.TapCount;
        var steer = spec.Taps?.Steer;
        var result = new List<(int, double[])>();
        double[] Shift(int index) => Solve(targets, vectors, index, raw).Shift;
        void Add(int tapId, double[] shift)
        {
            if (shift.Any(x => x != 0))
            {
                result.Add((tapId, shift));
            }
        }
        if (steer?.List is { } list)
        {
            foreach (int id in list.Distinct().Order())
            {
                Add(id, Shift(PersonaVectors.IndexOf(id)));
            }
        }
        else if (steer?.Named == "all")
        {
            for (int t = 1; t < taps; t++)
            {
                Add(PersonaVectors.TapId(t), Shift(t));
            }
        }
        else if (steer?.Named == "best")
        {
            var lead = spec.Traits.Where(t => targets.Any(x => x.Name == t.Name && x.Target != 0) && vectors.Has(t.Name) && vectors[t.Name].Best is > 0)
                .OrderByDescending(t => Math.Abs(targets.First(x => x.Name == t.Name).Target)).FirstOrDefault()
                ?? throw new PersonaSpecException("taps.steer is best, but no moved trait has a chosen tap");
            int b = vectors[lead.Name].Best!.Value;
            Add(PersonaVectors.TapId(b), Shift(b));
        }
        else
        {
            var previous = new double[vectors.Hidden];
            for (int t = 1; t < taps; t++)
            {
                var d = Shift(t);
                Add(PersonaVectors.TapId(t), d.Zip(previous, (a, p) => a - p).ToArray());
                previous = d;
            }
        }
        return result;
    }

    /// <summary>Removes from <paramref name="v"/> its components along <paramref name="remove"/>, Gram–Schmidt in the
    /// order given (the removed directions are first made orthonormal in that order). Zero directions are skipped.</summary>
    public static double[] ProjectOut(double[] v, IReadOnlyList<double[]> remove)
    {
        var basis = new List<double[]>();
        foreach (var r in remove)
        {
            var u = (double[])r.Clone();
            foreach (var b in basis)
            {
                double c = Dot(u, b);
                for (int i = 0; i < u.Length; i++)
                {
                    u[i] -= c * b[i];
                }
            }
            double n = Norm(u);
            if (n > 1e-12 * Math.Max(1, Norm(r)))
            {
                basis.Add(u.Select(x => x / n).ToArray());
            }
        }
        var w = (double[])v.Clone();
        foreach (var b in basis)
        {
            double c = Dot(w, b);
            for (int i = 0; i < w.Length; i++)
            {
                w[i] -= c * b[i];
            }
        }
        return w;
    }

    /// <summary>A composed trait's raw vector at one tap: Σ scale·m of the terms, then projectOut.</summary>
    public static double[] Compose(IReadOnlyList<(float[] Raw, double Scale)> terms, IReadOnlyList<float[]> projectOut)
    {
        if (terms.Count == 0)
        {
            throw new PersonaSpecException("a composed trait needs at least one term");
        }
        var m = new double[terms[0].Raw.Length];
        foreach (var (raw, scale) in terms)
        {
            for (int i = 0; i < m.Length; i++)
            {
                m[i] += scale * raw[i];
            }
        }
        return ProjectOut(m, projectOut.Select(p => p.Select(x => (double)x).ToArray()).ToList());
    }
}
