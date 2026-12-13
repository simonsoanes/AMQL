using System.Numerics;
using Xunit;

namespace ExactAlgebra.Tests;

public class SpecResultantTests
{
    [Theory]
    [InlineData("x^2 - 1", "x - 2", "3")]
    [InlineData("x - 2", "x^2 - 1", "3")]
    [InlineData("x^3 - 2", "x^2 + 1", "5")]
    [InlineData("x^2 + 1", "x^3 - 2", "5")]
    [InlineData("x^3 - 2*x + 5", "x^3 + x^2 - 7", "-1459")]
    [InlineData("x^3 + x^2 - 7", "x^3 - 2*x + 5", "1459")]
    [InlineData("1/2*x^2 - 3", "2/3*x - 1", "-5/6")]
    [InlineData("2/3*x - 1", "1/2*x^2 - 3", "-5/6")]
    [InlineData("5", "x^2 + 1", "25")]
    [InlineData("x^2 + 1", "5", "25")]
    [InlineData("-2/3", "x^3 - x", "-8/27")]
    [InlineData("3", "7", "1")]
    [InlineData("x^3 - 2*x", "-5*x^5 + x - 1", "721")]
    [InlineData("-5*x^5 + x - 1", "x^3 - 2*x", "-721")]
    [InlineData("x^3 - 3*x + 2", "x^2 - 4*x + 3", "0")]
    [InlineData("-3*x^3 + 1/2*x - 4", "7/5*x^4 - x^3 + 2", "3279719/1000")]
    [InlineData("2*x^5 - x + 1/3", "-x^5 + 4*x^2 - 6", "-28277117/243")]
    [InlineData("3*x^4 + x^2 + 2", "2*x^4 - 5*x^3 + 1", "15734")]
    [InlineData("x^6 - 1", "x^4 - 1", "0")]
    [InlineData("x^5 + x + 1", "x^2", "1")]
    [InlineData("0", "x^2 + 1", "0")]
    [InlineData("4", "0", "0")]
    [InlineData("0", "0", "0")]
    public void SmallResultants(string a, string b, string expected) =>
        Assert.Equal(Rational.Parse(expected), Resultant.Of(Polynomial.Parse(a), Polynomial.Parse(b)));

    // Degrees 40 and 35 with 90-digit coefficients: the resultant is an integer of 22,604 bits.
    [Fact]
    public void LargeResultants()
    {
        var random = new SpecRandom(505);
        var a = random.Poly(40, 300);
        var b = random.Poly(35, 300);
        var r = Resultant.Of(a, b);
        Assert.True(r.IsInteger);
        Assert.Equal(-1, r.Sign);
        var magnitude = BigInteger.Abs(r.Num);
        Assert.Equal(22604L, magnitude.GetBitLength());
        Assert.Equal(BigInteger.Parse("92910002223899788678593694138364351995"), magnitude % (BigInteger.Pow(2, 127) - 1));
        Assert.Equal(BigInteger.Parse("8602247330828937018012504501263191581962"), magnitude % (BigInteger.Pow(10, 40) + 121));
        Assert.Equal(r, Resultant.Of(b, a)); // 40 * 35 is even
        // res(c*a, d*b) = c^deg b * d^deg a * res(a, b)
        var c = Rational.Parse("-2/3");
        var d = Rational.Parse("5/4");
        Assert.Equal(c.Pow(35) * d.Pow(40) * r, Resultant.Of(a.Scale(c), b.Scale(d)));

        // res(p, q) = lc(p)^deg q * lc(q)^deg p * product of (root of p - root of q)
        var rootsA = Enumerable.Range(1, 14).Select(i => new Rational(3 * i - 20, 7)).ToArray();
        var rootsB = Enumerable.Range(1, 11).Select(j => new Rational(2 * j * j - 9, 10)).ToArray();
        var lcA = Rational.Parse("-5/3");
        var lcB = Rational.Parse("7/2");
        var p = Polynomial.FromRoots(rootsA).Scale(lcA);
        var q = Polynomial.FromRoots(rootsB).Scale(lcB);
        var expected = lcA.Pow(rootsB.Length) * lcB.Pow(rootsA.Length);
        foreach (var alpha in rootsA)
        {
            foreach (var beta in rootsB)
            {
                expected *= alpha - beta;
            }
        }
        Assert.False(expected.IsZero);
        Assert.Equal(expected, Resultant.Of(p, q));
        Assert.Equal(expected, Resultant.Of(q, p)); // 14 * 11 is even
        Assert.Equal(Rational.Zero, Resultant.Of(p, q * Polynomial.Parse("7*x - 4")));
    }

    [Fact]
    public void Discriminants()
    {
        var small = new (string P, string Expected)[]
        {
            ("2*x^2 + 3*x - 5", "49"),
            ("x^3 - 2*x + 5", "-643"),
            ("x^3 - 3*x + 2", "0"),
            ("-1/2*x^4 + 3*x - 2/7", "-749117/1372"),
            ("3*x - 7", "1"),
            ("x^5 - x - 1", "2869"),
            ("-3*x^6 + x^4 - 2/3*x + 1", "95046464/9"),
            ("5*x^2 + 1", "-20"),
        };
        foreach (var (p, value) in small)
        {
            Assert.Equal(Rational.Parse(value), Resultant.Discriminant(Polynomial.Parse(p)));
        }

        // The polynomial with roots 1..20: the product of the squared differences of the roots.
        var wilkinson = Polynomial.FromRoots(Enumerable.Range(1, 20).Select(i => (Rational)i));
        var expected = BigInteger.One;
        for (int i = 1; i <= 20; i++)
        {
            for (int j = i + 1; j <= 20; j++)
            {
                expected *= (j - i) * (j - i);
            }
        }
        Assert.Equal(new Rational(expected), Resultant.Discriminant(wilkinson));
        // disc(c*p) = c^(2n-2) * disc(p)
        Assert.Equal(new Rational(expected) * Rational.Parse("-3/2").Pow(38), Resultant.Discriminant(wilkinson.Scale(Rational.Parse("-3/2"))));

        var random = new SpecRandom(606);
        var d = Resultant.Discriminant(random.Poly(30, 200));
        Assert.True(d.IsInteger);
        Assert.Equal(1, d.Sign);
        Assert.Equal(11776L, d.Num.GetBitLength());
        Assert.Equal(BigInteger.Parse("145712788886571718135551674228780775769"), d.Num % (BigInteger.Pow(2, 127) - 1));
        Assert.Equal(BigInteger.Parse("4957009997131238704808156921949810741305"), d.Num % (BigInteger.Pow(10, 40) + 121));

        Assert.ThrowsAny<ArgumentException>(() => Resultant.Discriminant(Polynomial.Constant(3)));
        Assert.ThrowsAny<ArgumentException>(() => Resultant.Discriminant(Polynomial.Zero));
    }
}
