using System.Numerics;

namespace ExactAlgebra;

/// <summary>
/// One real root: the point Lo = Hi when the root is rational, otherwise the open
/// interval (Lo, Hi) of docs/SPEC.md, section 6.
/// </summary>
public sealed record RootInterval(Rational Lo, Rational Hi, int Multiplicity);

/// <summary>A square-free primitive factor with its Sturm chain.</summary>
internal sealed class SturmFactor
{
    private List<BigInteger[]>? _chain;

    public SturmFactor(Polynomial factor, int multiplicity)
    {
        F = IntegerPolynomials.Primitive(factor);
        Multiplicity = multiplicity;
    }

    public BigInteger[] F { get; }
    public int Multiplicity { get; }
    public List<BigInteger[]> Chain => _chain ??= IntegerPolynomials.SturmChain(F);

    public static List<SturmFactor> Of(Polynomial p)
    {
        if (p.IsZero)
        {
            throw new ArgumentException("The zero polynomial has every number as a root.", nameof(p));
        }
        var list = new List<SturmFactor>();
        foreach (var f in SquareFree.Decompose(p).Factors)
        {
            list.Add(new SturmFactor(f.Factor, f.Multiplicity));
        }
        return list;
    }

    public int Variations(Rational x) => IntegerPolynomials.Variations(Chain, x);

    public bool IsRoot(Rational x) => IntegerPolynomials.SignAt(F, x) == 0;

    /// <summary>Roots r with lo &lt;= r &lt;= hi.</summary>
    public int CountClosed(Rational lo, Rational hi) => Variations(lo) - Variations(hi) + (IsRoot(lo) ? 1 : 0);

    /// <summary>Roots r with lo &lt; r &lt; hi.</summary>
    public int CountOpen(Rational lo, Rational hi) => Variations(lo) - Variations(hi) - (IsRoot(hi) ? 1 : 0);

    public int CountAll() =>
        IntegerPolynomials.VariationsAtInfinity(Chain, -1) - IntegerPolynomials.VariationsAtInfinity(Chain, 1);

    /// <summary>Every real root, in increasing order, each alone in a half-open interval (Lo, Hi].</summary>
    public List<RootLocation> Roots()
    {
        var found = new List<RootLocation>();
        var largest = BigInteger.Zero;
        foreach (var v in F)
        {
            largest = BigInteger.Max(largest, BigInteger.Abs(v));
        }
        // Cauchy: every root is below 1 + max|a_i| / |a_n| in absolute value.
        var bound = BigInteger.One;
        var limit = largest / BigInteger.Abs(F[^1]) + 2;
        while (bound < limit)
        {
            bound <<= 1;
        }
        Rational lo = -bound, hi = bound;
        Split(lo, hi, Variations(lo), Variations(hi), found);
        return found;
    }

    private void Split(Rational lo, Rational hi, int vLo, int vHi, List<RootLocation> found)
    {
        int count = vLo - vHi;
        if (count == 0)
        {
            return;
        }
        if (count == 1)
        {
            found.Add(new RootLocation(this, lo, hi));
            return;
        }
        var mid = (lo + hi) / 2;
        int vMid = Variations(mid);
        Split(lo, mid, vLo, vMid, found);
        Split(mid, hi, vMid, vHi, found);
    }
}

/// <summary>
/// One real root of a square-free factor, known either exactly or as the only
/// root in (Lo, Hi) with the factor nonzero at Hi, and narrowed on demand by
/// the sign of the factor.
/// </summary>
internal sealed class RootLocation
{
    private readonly BigInteger[] _f;
    private int _signAtHi;
    private bool _rationalityKnown;

    /// <summary>The only root of the factor in (lo, hi].</summary>
    public RootLocation(SturmFactor factor, Rational lo, Rational hi)
    {
        Factor = factor;
        _f = factor.F;
        Lo = lo;
        Hi = hi;
        _signAtHi = IntegerPolynomials.SignAt(_f, hi);
        if (_signAtHi == 0)
        {
            SetExact(hi);
        }
    }

    public static RootLocation At(SturmFactor factor, Rational value)
    {
        var location = new RootLocation(factor, value, value);
        location.SetExact(value);
        return location;
    }

    public SturmFactor Factor { get; }
    public Rational Lo { get; private set; }
    public Rational Hi { get; private set; }
    public bool Exact { get; private set; }

    private void SetExact(Rational value)
    {
        Lo = value;
        Hi = value;
        Exact = true;
        _rationalityKnown = true;
    }

    /// <summary>Cuts at a point strictly inside (Lo, Hi).</summary>
    public void CutAt(Rational x)
    {
        int s = IntegerPolynomials.SignAt(_f, x);
        if (s == 0)
        {
            SetExact(x);
        }
        else if (s == _signAtHi)
        {
            Hi = x;
        }
        else
        {
            Lo = x;
        }
    }

    public void Bisect() => CutAt((Lo + Hi) / 2);

    /// <summary>
    /// Settles whether the root is rational. A rational root of a primitive
    /// integer polynomial with leading coefficient L is m/L for an integer m,
    /// and an interval narrower than 1/L holds at most one such point.
    /// </summary>
    public bool IsRational()
    {
        if (!_rationalityKnown)
        {
            var lead = new Rational(BigInteger.Abs(_f[^1]));
            var width = Rational.One / lead;
            while (!Exact && Hi - Lo >= width)
            {
                Bisect();
            }
            if (!Exact)
            {
                var candidate = new Rational((Hi * lead).Floor()) / lead;
                if (candidate > Lo && candidate < Hi && IntegerPolynomials.SignAt(_f, candidate) == 0)
                {
                    SetExact(candidate);
                }
            }
            _rationalityKnown = true;
        }
        return Exact;
    }

    /// <summary>-1, 0 or 1 as the root is below, at or above x.</summary>
    public int CompareTo(Rational x)
    {
        if (Exact)
        {
            return Lo.CompareTo(x);
        }
        if (x <= Lo)
        {
            return 1;
        }
        if (x >= Hi)
        {
            return -1;
        }
        CutAt(x);
        return Exact ? 0 : x <= Lo ? 1 : -1;
    }
}

/// <summary>Counting and isolating real roots exactly (docs/SPEC.md, section 6).</summary>
public static class RealRoots
{
    /// <summary>The number of distinct real roots.</summary>
    public static int Count(Polynomial p)
    {
        int count = 0;
        foreach (var factor in SturmFactor.Of(p))
        {
            count += factor.CountAll();
        }
        return count;
    }

    /// <summary>The number of distinct real roots r with lo &lt;= r &lt;= hi.</summary>
    public static int Count(Polynomial p, Rational lo, Rational hi)
    {
        if (lo > hi)
        {
            throw new ArgumentException("The interval is empty: lo is above hi.");
        }
        int count = 0;
        foreach (var factor in SturmFactor.Of(p))
        {
            count += factor.CountClosed(lo, hi);
        }
        return count;
    }

    /// <summary>Every distinct real root, in increasing order, in the canonical form of the specification.</summary>
    public static IReadOnlyList<RootInterval> Isolate(Polynomial p, Rational maxWidth)
    {
        if (maxWidth.Sign <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(maxWidth), "The width must be positive.");
        }
        var factors = SturmFactor.Of(p);
        int level = 0;
        var scale = BigInteger.One;
        while (Rational.One / scale > maxWidth)
        {
            scale <<= 1;
            level++;
        }
        var result = new List<RootInterval>();
        foreach (var factor in factors)
        {
            foreach (var root in factor.Roots())
            {
                if (root.IsRational())
                {
                    result.Add(new RootInterval(root.Lo, root.Lo, factor.Multiplicity));
                    continue;
                }
                var cells = scale;
                while (true)
                {
                    var width = Rational.One / cells;
                    while (root.Hi - root.Lo > width)
                    {
                        root.Bisect();
                    }
                    var grid = new Rational((root.Lo * cells).Floor() + 1) / cells;
                    if (grid < root.Hi)
                    {
                        root.CutAt(grid);
                    }
                    var k = (root.Lo * cells).Floor();
                    var lo = new Rational(k) / cells;
                    var hi = new Rational(k + 1) / cells;
                    int inside = 0;
                    foreach (var other in factors)
                    {
                        inside += other.CountOpen(lo, hi);
                    }
                    if (inside == 1)
                    {
                        result.Add(new RootInterval(lo, hi, factor.Multiplicity));
                        break;
                    }
                    cells <<= 1;
                }
            }
        }
        result.Sort((a, b) => a.Lo != b.Lo ? a.Lo.CompareTo(b.Lo) : a.Hi.CompareTo(b.Hi));
        return result;
    }
}
