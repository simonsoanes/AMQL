using System.Numerics;

namespace ExactAlgebra;

/// <summary>Resultant and discriminant (docs/SPEC.md, section 3).</summary>
public static class Resultant
{
    /// <summary>The resultant of a and b: the determinant of their Sylvester matrix.</summary>
    public static Rational Of(Polynomial a, Polynomial b)
    {
        if (a.IsZero || b.IsZero)
        {
            return Rational.Zero;
        }
        var pa = IntegerPolynomials.Primitive(a);
        var pb = IntegerPolynomials.Primitive(b);
        var ca = a.LeadingCoefficient / new Rational(pa[^1]);
        var cb = b.LeadingCoefficient / new Rational(pb[^1]);
        return ca.Pow(b.Degree) * cb.Pow(a.Degree) * new Rational(IntegerPolynomials.Resultant(pa, pb));
    }

    /// <summary>The discriminant of a polynomial of degree at least 1.</summary>
    public static Rational Discriminant(Polynomial p)
    {
        if (p.Degree < 1)
        {
            throw new ArgumentException("The discriminant needs a polynomial of degree at least 1.", nameof(p));
        }
        var r = Of(p, p.Derivative()) / p.LeadingCoefficient;
        long n = p.Degree;
        return n * (n - 1) / 2 % 2 == 1 ? -r : r;
    }
}
