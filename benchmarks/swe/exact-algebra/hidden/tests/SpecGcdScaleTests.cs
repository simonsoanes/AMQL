using System.Numerics;
using Xunit;

namespace ExactAlgebra.Tests;

public class SpecGcdScaleTests
{
    // Two polynomials of degree 60 with 900-digit coefficients and a small common factor: Euclid's
    // algorithm over the rationals walks 55 remainders whose coefficients keep growing.
    [Fact]
    public void SmallGcdUnderLargeCofactors()
    {
        var random = new SpecRandom(101);
        var u = random.Poly(55, 3000);
        var v = random.Poly(55, 3000);
        var g = Polynomial.Parse("3*x^5 - 2*x^4 + 7*x^2 - x + 11");
        Assert.Equal(g, PolynomialGcd.Gcd(g * u, g * v));
        Assert.Equal(g, PolynomialGcd.Gcd(g * v, g * g * u));
    }

    // The common factor itself has degree 20 and 1500-digit coefficients, under cofactors of degree 40.
    [Fact]
    public void LargeGcd()
    {
        var random = new SpecRandom(202);
        var g = random.Poly(20, 5000).Primitive();
        var u = random.Poly(40, 5000);
        var v = random.Poly(40, 5000);
        Assert.Equal(g, PolynomialGcd.Gcd(g * u, g * v));
    }

    // Degree 60 and 1000-digit coefficients with nothing in common; then a common factor that is not
    // monic under rational and negative scalings, where only the primitive form is the right answer.
    [Fact]
    public void CoprimeAndScaled()
    {
        var random = new SpecRandom(303);
        var u = random.Poly(60, 3300);
        var v = random.Poly(60, 3300);
        Assert.Equal(Polynomial.One, PolynomialGcd.Gcd(u, v));
        Assert.Equal(Polynomial.One, PolynomialGcd.Gcd(u.Scale(Rational.Parse("-3/7")), v.Scale(Rational.Parse("5/11"))));

        random = new SpecRandom(404);
        var s = random.Poly(45, 600);
        var t = random.Poly(45, 600);
        var g = Polynomial.Parse("6*x^5 - 4*x^4 + 9*x^3 + 15*x - 10");
        var a = (g * s).Scale(Rational.Parse("6/7"));
        var b = (g * t).Scale(Rational.Parse("-15/22"));
        Assert.Equal(g, PolynomialGcd.Gcd(a, b));
        Assert.Equal(g, PolynomialGcd.Gcd(b, a));
        Assert.Equal(a.Primitive(), PolynomialGcd.Gcd(a, Polynomial.Zero));
    }
}
