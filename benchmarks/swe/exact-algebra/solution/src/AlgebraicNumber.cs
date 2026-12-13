using System.Numerics;

namespace ExactAlgebra;

/// <summary>
/// A real algebraic number: the one real root of a polynomial in a closed
/// rational interval (docs/SPEC.md, section 7).
/// </summary>
public sealed class AlgebraicNumber : IComparable<AlgebraicNumber>
{
    private readonly RootLocation _root;

    /// <summary>The real root of p in [lo, hi]; there must be exactly one.</summary>
    public AlgebraicNumber(Polynomial p, Rational lo, Rational hi)
    {
        if (lo > hi)
        {
            throw new ArgumentException("The interval is empty: lo is above hi.");
        }
        SturmFactor? owner = null;
        int count = 0;
        foreach (var factor in SturmFactor.Of(p))
        {
            int here = factor.CountClosed(lo, hi);
            count += here;
            if (here > 0)
            {
                owner = factor;
            }
        }
        if (count != 1 || owner is null)
        {
            throw new ArgumentException($"The polynomial has {count} real roots in the interval, not exactly one.");
        }
        _root = owner.IsRoot(lo) ? RootLocation.At(owner, lo) : new RootLocation(owner, lo, hi);
    }

    /// <summary>-1, 0 or 1 as this number is less than, equal to or greater than the rational.</summary>
    public int CompareTo(Rational value) => _root.CompareTo(value);

    /// <summary>-1, 0 or 1: the sign of the number.</summary>
    public int Sign => CompareTo(Rational.Zero);

    /// <summary>Whether the number is rational.</summary>
    public bool IsRational => _root.IsRational();

    /// <summary>-1, 0 or 1 as this number is less than, equal to or greater than the other.</summary>
    public int CompareTo(AlgebraicNumber? other)
    {
        if (other is null)
        {
            return 1;
        }
        var a = _root;
        var b = other._root;
        if (ReferenceEquals(a, b))
        {
            return 0;
        }
        bool shared = false;
        while (true)
        {
            if (b.Exact)
            {
                return a.CompareTo(b.Lo);
            }
            if (a.Exact)
            {
                return -b.CompareTo(a.Lo);
            }
            if (a.Hi <= b.Lo)
            {
                return -1;
            }
            if (b.Hi <= a.Lo)
            {
                return 1;
            }
            if (!shared)
            {
                // Both are irrational or not yet pinned down, in overlapping open intervals. They are
                // equal exactly when the common divisor of the two factors has a root in the overlap,
                // and it has at most one there, so its sign at the two ends decides.
                shared = true;
                var g = IntegerPolynomials.Gcd(a.Factor.F, b.Factor.F);
                if (g.Length > 1)
                {
                    var lo = a.Lo > b.Lo ? a.Lo : b.Lo;
                    var hi = a.Hi < b.Hi ? a.Hi : b.Hi;
                    if (IntegerPolynomials.SignAt(g, lo) * IntegerPolynomials.SignAt(g, hi) < 0)
                    {
                        return 0;
                    }
                }
            }
            if (a.Hi - a.Lo >= b.Hi - b.Lo)
            {
                a.Bisect();
            }
            else
            {
                b.Bisect();
            }
        }
    }
}
