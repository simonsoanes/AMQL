using System.Numerics;
using Xunit;

namespace ExactAlgebra.Tests;

public class SpecSquareFreeTests
{
    private static Polynomial P(string text) => Polynomial.Parse(text);

    private static string Show(SquareFreeDecomposition d) =>
        d.Content + string.Concat(d.Factors.Select(f => $" | ({f.Factor})^{f.Multiplicity}"));

    private static Polynomial Rebuild(SquareFreeDecomposition d)
    {
        var p = Polynomial.Constant(d.Content);
        foreach (var f in d.Factors)
        {
            p *= f.Factor.Pow(f.Multiplicity);
        }
        return p;
    }

    [Theory]
    [InlineData("x^2 - 2*x + 1", "1 | (x - 1)^2")]
    [InlineData("x^2 - 2", "1 | (x^2 - 2)^1")]
    [InlineData("7/3", "7/3")]
    [InlineData("-5", "-5")]
    [InlineData("-3/2*x^5 - 3*x^4 + 33/8*x^3 + 39/8*x^2 - 6*x + 3/2", "-3/8 | (x - 1)^1 | (2*x^2 + 3*x - 2)^2")]
    [InlineData("x^5 - x^4 - 2*x^3 + 2*x^2 + x - 1", "1 | (x + 1)^2 | (x - 1)^3")]
    [InlineData("-4*x^4 + 4*x^2 - 1", "-1 | (2*x^2 - 1)^2")]
    [InlineData("1/6*x^3", "1/6 | (x)^3")]
    [InlineData("-2/3*x + 4/9", "-2/9 | (3*x - 2)^1")]
    [InlineData("972*x^12 + 648*x^11 - 1269*x^10 - 4365*x^9 - 3459*x^8 + 1267*x^7 + 5558*x^6 + 5742*x^5 + 3065*x^4 + 907*x^3 + 141*x^2 + 9*x",
        "1 | (x)^1 | (2*x^3 - x^2 - x - 3)^2 | (3*x + 1)^5")]
    public void SmallDecompositions(string p, string expected) => Assert.Equal(expected, Show(SquareFree.Decompose(P(p))));

    // Multiplicities 3 and 7 only: no factors are reported for the multiplicities in between.
    [Fact]
    public void GapsHighMultiplicitiesAndPart()
    {
        var p = (P("x^2 + 1").Pow(3) * P("x - 4").Pow(7)).Scale(Rational.Parse("-9/4"));
        Assert.Equal("-9/4 | (x^2 + 1)^3 | (x - 4)^7", Show(SquareFree.Decompose(p)));
        Assert.Equal(P("x^3 - 4*x^2 + x - 4"), SquareFree.Part(p));
        Assert.Equal(P("2*x^2 - 1"), SquareFree.Part(P("-4*x^4 + 4*x^2 - 1")));
        Assert.Equal(Polynomial.One, SquareFree.Part(P("-7/2")));
        Assert.ThrowsAny<ArgumentException>(() => SquareFree.Decompose(Polynomial.Zero));
        Assert.ThrowsAny<ArgumentException>(() => SquareFree.Part(Polynomial.Zero));

        // degree 80, multiplicities up to 30
        p = (P("x^2 - 2").Pow(7) * P("x^3 - x + 1").Pow(12) * P("2*x + 3").Pow(30)).Scale(Rational.Parse("-5/7"));
        var d = SquareFree.Decompose(p);
        Assert.Equal("-5/7" + " | (x^2 - 2)^7 | (x^3 - x + 1)^12 | (2*x + 3)^30", Show(d));
        Assert.Equal(P("4*x^6 + 6*x^5 - 12*x^4 - 14*x^3 + 14*x^2 + 4*x - 12").Primitive(), SquareFree.Part(p));
    }

    // Six random cubics with 12-digit coefficients, the i-th to the power i: degree 63.
    [Fact]
    public void SixFactorsAtScale()
    {
        var random = new SpecRandom(707);
        var factors = new List<Polynomial>();
        var p = Polynomial.Constant(Rational.Parse("3/11"));
        for (int i = 1; i <= 6; i++)
        {
            var f = random.Poly(3, 40).Primitive();
            factors.Add(f);
            p *= f.Pow(i);
        }
        var d = SquareFree.Decompose(p);
        Assert.Equal(Rational.Parse("3/11"), d.Content);
        Assert.Equal(6, d.Factors.Count);
        for (int i = 0; i < 6; i++)
        {
            Assert.Equal(factors[i], d.Factors[i].Factor);
            Assert.Equal(i + 1, d.Factors[i].Multiplicity);
        }
        Assert.Equal(p, Rebuild(d));
    }
}
