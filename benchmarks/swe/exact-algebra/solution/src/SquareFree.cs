namespace ExactAlgebra;

/// <summary>One factor of a square-free decomposition: the product of all the irreducible factors of one multiplicity.</summary>
public sealed record SquareFreeFactor(Polynomial Factor, int Multiplicity);

/// <summary>p = Content * product of Factor^Multiplicity (docs/SPEC.md, section 4).</summary>
public sealed record SquareFreeDecomposition(Rational Content, IReadOnlyList<SquareFreeFactor> Factors);

/// <summary>Square-free decomposition by Yun's algorithm (docs/SPEC.md, section 4).</summary>
public static class SquareFree
{
    public static SquareFreeDecomposition Decompose(Polynomial p)
    {
        if (p.IsZero)
        {
            throw new ArgumentException("The zero polynomial has no square-free decomposition.", nameof(p));
        }
        var primitive = p.Primitive();
        var content = p.LeadingCoefficient / primitive.LeadingCoefficient;
        var factors = new List<SquareFreeFactor>();
        if (primitive.Degree > 0)
        {
            var derivative = primitive.Derivative();
            var g = PolynomialGcd.Gcd(primitive, derivative);
            var c = Polynomial.DivRem(primitive, g).Quotient;
            var d = Polynomial.DivRem(derivative, g).Quotient - c.Derivative();
            for (int i = 1; c.Degree > 0; i++)
            {
                var a = PolynomialGcd.Gcd(c, d);
                c = Polynomial.DivRem(c, a).Quotient;
                d = Polynomial.DivRem(d, a).Quotient - c.Derivative();
                if (a.Degree > 0)
                {
                    factors.Add(new SquareFreeFactor(a, i));
                }
            }
        }
        return new SquareFreeDecomposition(content, factors);
    }

    /// <summary>The square-free part: the product of the factors of Decompose(p), each taken once.</summary>
    public static Polynomial Part(Polynomial p)
    {
        if (p.IsZero)
        {
            throw new ArgumentException("The zero polynomial has no square-free part.", nameof(p));
        }
        var primitive = p.Primitive();
        var g = PolynomialGcd.Gcd(primitive, primitive.Derivative());
        return Polynomial.DivRem(primitive, g).Quotient.Primitive();
    }
}
