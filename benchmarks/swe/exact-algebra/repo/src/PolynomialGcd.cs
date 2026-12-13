namespace ExactAlgebra;

/// <summary>The greatest common divisor of two polynomials over the rationals (docs/SPEC.md, section 2).</summary>
public static class PolynomialGcd
{
    /// <summary>
    /// The greatest common divisor in primitive form; Gcd(0, 0) is 0.
    /// This is Euclid's algorithm with rational remainders: right, but its
    /// coefficients grow with every step.
    /// </summary>
    public static Polynomial Gcd(Polynomial a, Polynomial b)
    {
        while (!b.IsZero)
        {
            var r = Polynomial.DivRem(a, b).Remainder;
            a = b;
            b = r;
        }
        return a.Primitive();
    }
}
