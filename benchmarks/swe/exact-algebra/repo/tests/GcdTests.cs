using Xunit;

namespace ExactAlgebra.Tests;

public class GcdTests
{
    [Theory]
    [InlineData("x^2 - 1", "x^2 - 2*x + 1", "x - 1")]
    [InlineData("x^3 - 2*x", "3/5*x^2 - 6/5", "x^2 - 2")]
    [InlineData("4*x^2 - 1", "-2*x - 1", "2*x + 1")]
    [InlineData("x^2 + 1", "x^3 - 2", "1")]
    [InlineData("0", "-3/2*x + 6", "x - 4")]
    [InlineData("0", "0", "0")]
    [InlineData("7", "0", "1")]
    public void SmallCases(string a, string b, string expected)
    {
        Assert.Equal(expected, PolynomialGcd.Gcd(Polynomial.Parse(a), Polynomial.Parse(b)).ToString());
        Assert.Equal(expected, PolynomialGcd.Gcd(Polynomial.Parse(b), Polynomial.Parse(a)).ToString());
    }

    [Fact]
    public void CommonFactorOfProducts()
    {
        var g = Polynomial.Parse("2*x^3 - x + 5");
        var a = g * Polynomial.Parse("x^2 + 1/3*x - 7");
        var b = g * Polynomial.Parse("-4*x^3 + x^2 + 2/9");
        Assert.Equal(g, PolynomialGcd.Gcd(a, b));
    }
}
