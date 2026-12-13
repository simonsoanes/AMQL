namespace ExactAlgebra;

/// <summary>The greatest common divisor of two polynomials over the rationals (docs/SPEC.md, section 2).</summary>
public static class PolynomialGcd
{
    /// <summary>The greatest common divisor in primitive form; Gcd(0, 0) is 0.</summary>
    public static Polynomial Gcd(Polynomial a, Polynomial b)
    {
        if (a.IsZero)
        {
            return b.Primitive();
        }
        if (b.IsZero)
        {
            return a.Primitive();
        }
        return IntegerPolynomials.ToPolynomial(
            IntegerPolynomials.Gcd(IntegerPolynomials.Primitive(a), IntegerPolynomials.Primitive(b)));
    }
}
