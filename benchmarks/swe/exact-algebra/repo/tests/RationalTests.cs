using System.Numerics;
using Xunit;

namespace ExactAlgebra.Tests;

public class RationalTests
{
    [Theory]
    [InlineData("6/8", "3/4")]
    [InlineData("6/-8", "-3/4")]
    [InlineData("-10/5", "-2")]
    [InlineData("0/7", "0")]
    [InlineData(" 12 / 18 ", "2/3")]
    public void ParsesAndNormalises(string text, string expected) => Assert.Equal(expected, Rational.Parse(text).ToString());

    [Fact]
    public void Arithmetic()
    {
        var a = Rational.Parse("1/3");
        var b = Rational.Parse("1/6");
        Assert.Equal("1/2", (a + b).ToString());
        Assert.Equal("1/6", (a - b).ToString());
        Assert.Equal("1/18", (a * b).ToString());
        Assert.Equal("2", (a / b).ToString());
        Assert.Equal("-1/3", (-a).ToString());
        Assert.Equal("1/27", a.Pow(3).ToString());
    }

    [Fact]
    public void StaysExactOnLargeValues()
    {
        var big = BigInteger.Pow(10, 60);
        var a = new Rational(big + 1, big);
        var b = new Rational(big, big - 1);
        Assert.True(a < b);
        Assert.Equal(new Rational(-1, big * (big - 1)), a - b);
    }

    [Theory]
    [InlineData("7/2", "3")]
    [InlineData("-7/2", "-4")]
    [InlineData("-4", "-4")]
    public void Floor(string text, string expected) => Assert.Equal(BigInteger.Parse(expected), Rational.Parse(text).Floor());

    [Fact]
    public void ComparesAndEquates()
    {
        Assert.Equal(Rational.Parse("2/4"), Rational.Parse("1/2"));
        Assert.Equal(default(Rational), Rational.Zero);
        Assert.True(Rational.Parse("-1/2") < Rational.Parse("-1/3"));
        Assert.Equal(-1, Rational.Parse("-5/9").Sign);
        Assert.Throws<DivideByZeroException>(() => Rational.One / Rational.Zero);
    }
}
