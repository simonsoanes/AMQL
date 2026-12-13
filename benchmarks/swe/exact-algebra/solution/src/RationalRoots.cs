using System.Numerics;

namespace ExactAlgebra;

/// <summary>A rational root and how many times it is a root.</summary>
public sealed record RationalRoot(Rational Root, int Multiplicity);

/// <summary>p = Content * product of (Den*x - Num)^Multiplicity over Roots * Remainder (docs/SPEC.md, section 5).</summary>
public sealed record RationalSplit(Rational Content, IReadOnlyList<RationalRoot> Roots, Polynomial Remainder);

/// <summary>Rational roots and the linear factors they give (docs/SPEC.md, section 5).</summary>
public static class RationalRoots
{
    /// <summary>Every rational root with its multiplicity, in increasing order.</summary>
    public static IReadOnlyList<RationalRoot> Find(Polynomial p)
    {
        var result = new List<RationalRoot>();
        foreach (var factor in SturmFactor.Of(p))
        {
            foreach (var root in factor.Roots())
            {
                if (root.IsRational())
                {
                    result.Add(new RationalRoot(root.Lo, factor.Multiplicity));
                }
            }
        }
        result.Sort((a, b) => a.Root.CompareTo(b.Root));
        return result;
    }

    /// <summary>The rational roots split off as linear factors, and what is left.</summary>
    public static RationalSplit Split(Polynomial p)
    {
        var roots = Find(p);
        var rest = p.Primitive();
        var scale = BigInteger.One;
        foreach (var root in roots)
        {
            var linear = new Polynomial(new[] { new Rational(-root.Root.Num), new Rational(root.Root.Den) });
            for (int i = 0; i < root.Multiplicity; i++)
            {
                rest = Polynomial.DivRem(rest, linear).Quotient;
                scale *= root.Root.Den;
            }
        }
        rest = rest.Primitive();
        var content = p.LeadingCoefficient / (new Rational(scale) * rest.LeadingCoefficient);
        return new RationalSplit(content, roots, rest);
    }
}
