using System.Numerics;
using Xunit;

namespace ExactAlgebra.Tests;

public class SpecRationalRootTests
{
    private static Polynomial P(string text) => Polynomial.Parse(text);

    private static string Show(IReadOnlyList<RationalRoot> roots) =>
        string.Join("; ", roots.Select(r => r.Root + (r.Multiplicity == 1 ? "" : $" x{r.Multiplicity}")));

    /// <summary>"roots | content | remainder".</summary>
    private static string Show(RationalSplit split) => $"{Show(split.Roots)} | {split.Content} | {split.Remainder}";

    private static Polynomial Rebuild(RationalSplit split)
    {
        var p = Polynomial.Constant(split.Content) * split.Remainder;
        foreach (var r in split.Roots)
        {
            p *= new Polynomial(new[] { new Rational(-r.Root.Num), new Rational(r.Root.Den) }).Pow(r.Multiplicity);
        }
        return p;
    }

    [Theory]
    [InlineData("2*x^3 - 3*x^2 - 3*x + 2", "-1; 1/2; 2 | 1 | 1")]
    [InlineData("-21*x^5 - 77*x^4 + 329/3*x^3 - 371/3*x^2 + 392/3*x - 140/3", "-5; 2/3 x2 | -7/3 | x^2 + 1")]
    [InlineData("x^2 - 2", " | 1 | x^2 - 2")]
    [InlineData("x^4 - 5*x^2 + 6", " | 1 | x^4 - 5*x^2 + 6")]
    [InlineData("-1/2*x^3 + 1/2*x", "-1; 0; 1 | -1/2 | 1")]
    [InlineData("6*x^4 - 12*x^2", "0 x2 | 6 | x^2 - 2")]
    [InlineData("-56/3*x^8 - 84*x^7 - 154/3*x^6 - 35*x^5 + 84*x^4 + 7*x^3 + 56/3*x^2 - 35*x + 28/3", "-4; 1/2 x3 | -7/3 | x^4 + 2*x^3 + 3*x^2 + 2*x + 1")]
    [InlineData("x^4 - 4971/791*x^3 - 100/791*x^2 + 49710/791*x - 78100/791", "355/113; 22/7 | 1/791 | x^2 - 10")]
    [InlineData("12*x^3 + 8*x^2 - 3*x - 2", "-2/3; -1/2; 1/2 | 1 | 1")]
    [InlineData("x^3 - 1/8", "1/2 | 1/8 | 4*x^2 + 2*x + 1")]
    [InlineData("5/2", " | 5/2 | 1")]
    [InlineData("-3*x + 2", "2/3 | -1 | 1")]
    // then: irrational roots a hair away from rational ones, and rational roots a hair away from each other
    [InlineData("27*x^3 - 27*x^2 + 449999999999999999997/50000000000000000000*x - 49999999999999999999/50000000000000000000", "1/3 | 1/50000000000000000000 | 450000000000000000000*x^2 - 300000000000000000000*x + 49999999999999999999")]
    [InlineData("4*x^2 - 4*x + 99999999999999999999999999999999999999999999999999/100000000000000000000000000000000000000000000000000", "9999999999999999999999999/20000000000000000000000000; 10000000000000000000000001/20000000000000000000000000 | 1/100000000000000000000000000000000000000000000000000 | 1")]
    [InlineData("x^2 - 3124999999999999999992536822873553721/1562500000000000000000000000000000000", "-1767766952966368811/1250000000000000000; 1767766952966368811/1250000000000000000 | 1/1562500000000000000000000000000000000 | 1")]
    [InlineData("x^2 - 1999999999999999999995223566639074381440000000000000000000001/1000000000000000000000000000000000000000000000000000000000000", " | 1/1000000000000000000000000000000000000000000000000000000000000 | 1000000000000000000000000000000000000000000000000000000000000*x^2 - 1999999999999999999995223566639074381440000000000000000000001")]
    [InlineData("x^4 - 1999999999999/3000000000000*x^3 - 1000000000000000009/9000000000000000000000000000000*x^2 + 1999999999999000000000000000017999999999991/27000000000000000000000000000000000000000000*x - 37037037037000000000000000000333333333333/3000000000000000000000000000000000000000000", "333333333333/1000000000000; 1/3 | 1/27000000000000000000000000000000000000000000 | 9000000000000000000000000000000*x^2 - 1000000000000000000000000000009")]
    public void SplitsOffLinearFactors(string p, string expected)
    {
        var split = RationalRoots.Split(P(p));
        Assert.Equal(expected, Show(split));
        Assert.Equal(P(p), Rebuild(split));
        Assert.Equal(expected[..expected.IndexOf(" |")], Show(RationalRoots.Find(P(p))));
    }

    [Fact]
    public void Wilkinson20AndErrors()
    {
        var wilkinson = Polynomial.FromRoots(Enumerable.Range(1, 20).Select(i => (Rational)i));
        Assert.Equal(string.Join("; ", Enumerable.Range(1, 20)), Show(RationalRoots.Find(wilkinson)));
        Assert.Equal(string.Join("; ", Enumerable.Range(1, 20)) + " | -3/5 | 1", Show(RationalRoots.Split(wilkinson.Scale(Rational.Parse("-3/5")))));
        // roots i/(i+1), i = 1..20, the i-th with multiplicity 1 + i mod 3
        var p = Polynomial.One;
        var expected = new List<string>();
        for (int i = 1; i <= 20; i++)
        {
            p *= new Polynomial(new Rational[] { -i, i + 1 }).Pow(1 + i % 3);
            expected.Add($"{i}/{i + 1}" + (i % 3 == 0 ? "" : $" x{1 + i % 3}"));
        }
        p *= Polynomial.Parse("x^2 - x - 1");
        Assert.Equal(string.Join("; ", expected) + " | 1 | x^2 - x - 1", Show(RationalRoots.Split(p)));
        Assert.ThrowsAny<ArgumentException>(() => RationalRoots.Find(Polynomial.Zero));
        Assert.ThrowsAny<ArgumentException>(() => RationalRoots.Split(Polynomial.Zero));
    }

    // Numerators and denominators that are 31-digit primes: the leading and constant coefficients
    // have about 90 digits and cannot be factored, so their divisors cannot be listed.
    [Fact]
    public void CoefficientsThatCannotBeFactored()
    {
        var p1 = BigInteger.Parse("1000000000000000000000000000057");
        var p2 = BigInteger.Parse("300000000000000000000000000007");
        var p3 = BigInteger.Parse("7000000000000000000000000000061");
        var p4 = BigInteger.Parse("10000000000000001000000000000059");
        var a = Polynomial.FromIntegers(new[] { -p2, p1 });
        var b = Polynomial.FromIntegers(new[] { p4, p3 });
        var p = (a.Pow(2) * b * P("x^2 - 2") * P("x^3 - 3*x + 1")).Scale(Rational.Parse("-1/6"));
        var split = RationalRoots.Split(p);
        Assert.Equal("-10000000000000001000000000000059/7000000000000000000000000000061; 300000000000000000000000000007/1000000000000000000000000000057 x2 | -1/6 | x^5 - 5*x^3 + x^2 + 6*x - 2", Show(split));
        Assert.Equal(p, Rebuild(split));

        // (p1 x - p2)(p1 x - p2 - 1)(p3 x^2 - p4): two rational roots 1e-30 apart, and two irrational ones
        var q = a * Polynomial.FromIntegers(new[] { -p2 - 1, p1 }) * Polynomial.FromIntegers(new[] { -p4, BigInteger.Zero, p3 });
        Assert.Equal("300000000000000000000000000007/1000000000000000000000000000057; 300000000000000000000000000008/1000000000000000000000000000057 | 1 | 7000000000000000000000000000061*x^2 - 10000000000000001000000000000059", Show(RationalRoots.Split(q)));
    }
}
