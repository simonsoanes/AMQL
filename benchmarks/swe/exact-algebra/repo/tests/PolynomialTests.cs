using Xunit;

namespace ExactAlgebra.Tests;

public class PolynomialTests
{
    [Theory]
    [InlineData("2*x^3 - 1/2*x + 7", "2*x^3 - 1/2*x + 7")]
    [InlineData("x - x^2", "-x^2 + x")]
    [InlineData("3x^2+x^2 - 4", "4*x^2 - 4")]
    [InlineData("x - x", "0")]
    [InlineData("-6/4", "-3/2")]
    public void ParsesAndPrints(string text, string expected) => Assert.Equal(expected, Polynomial.Parse(text).ToString());

    [Fact]
    public void Arithmetic()
    {
        var a = Polynomial.Parse("x^2 - 1");
        var b = Polynomial.Parse("1/2*x + 3");
        Assert.Equal("x^2 + 1/2*x + 2", (a + b).ToString());
        Assert.Equal("x^2 - 1/2*x - 4", (a - b).ToString());
        Assert.Equal("1/2*x^3 + 3*x^2 - 1/2*x - 3", (a * b).ToString());
        Assert.Equal("x^4 - 2*x^2 + 1", a.Pow(2).ToString());
        Assert.Equal(-1, Polynomial.Zero.Degree);
        Assert.Equal(Polynomial.Zero, a - a);
    }

    [Fact]
    public void EvaluatesExactly()
    {
        var p = Polynomial.Parse("3*x^3 - x + 1/7");
        Assert.Equal("1/56", p.Evaluate(Rational.Parse("1/2")).ToString());
        Assert.Equal(Rational.Zero, Polynomial.FromRoots(new Rational[] { 1, 2, Rational.Parse("5/3") }).Evaluate(Rational.Parse("5/3")));
    }

    [Fact]
    public void DividesWithRemainder()
    {
        var a = Polynomial.Parse("x^4 - 3*x^2 + x + 5");
        var b = Polynomial.Parse("2*x^2 - 1");
        var (q, r) = Polynomial.DivRem(a, b);
        Assert.Equal("1/2*x^2 - 5/4", q.ToString());
        Assert.Equal("x + 15/4", r.ToString());
        Assert.Equal(a, q * b + r);
        Assert.Throws<DivideByZeroException>(() => Polynomial.DivRem(a, Polynomial.Zero));
    }

    [Fact]
    public void Differentiates()
    {
        Assert.Equal("8*x^3 - 1/2", Polynomial.Parse("2*x^4 - 1/2*x + 9").Derivative().ToString());
        Assert.Equal(Polynomial.Zero, Polynomial.Constant(5).Derivative());
    }

    [Theory]
    [InlineData("-1/2*x^2 + 3/4", "2*x^2 - 3")]
    [InlineData("6*x^2 - 9*x + 12", "2*x^2 - 3*x + 4")]
    [InlineData("-5/3", "1")]
    [InlineData("0", "0")]
    public void PrimitiveForm(string text, string expected) => Assert.Equal(expected, Polynomial.Parse(text).Primitive().ToString());
}
