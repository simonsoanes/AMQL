using System.Numerics;
using Xunit;

namespace ExactAlgebra.Tests;

public class SpecAlgebraicNumberTests
{
    private static Polynomial P(string text) => Polynomial.Parse(text);

    private static Rational Q(string text) => Rational.Parse(text);

    private static AlgebraicNumber N(string p, string lo, string hi) => new(P(p), Q(lo), Q(hi));

    [Fact]
    public void ComparesWithRationals()
    {
        var root2 = N("x^2 - 2", "1", "2");
        Assert.Equal(1, root2.CompareTo(Q("7/5")));
        Assert.Equal(-1, root2.CompareTo(Q("3/2")));
        Assert.Equal(1, root2.CompareTo(Q("1")));
        Assert.Equal(-1, root2.CompareTo(Q("2")));
        Assert.Equal(1, root2.CompareTo(Q("-5")));
        Assert.Equal(-1, root2.CompareTo(Q("100")));
        Assert.Equal(1, root2.CompareTo(Q("14142135623730950488016887242096980785696/10000000000000000000000000000000000000000")));
        Assert.Equal(-1, root2.CompareTo(Q("14142135623730950488016887242096980785697/10000000000000000000000000000000000000000")));
        Assert.Equal(1, root2.CompareTo(Q("7/5"))); // still right after the number has been narrowed
        Assert.Equal(1, root2.Sign);
        Assert.False(root2.IsRational);

        var minus = N("x^2 - 2", "-2", "0");
        Assert.Equal(-1, minus.Sign);
        Assert.Equal(-1, minus.CompareTo(Q("-7/5")));
        Assert.Equal(1, minus.CompareTo(Q("-3/2")));

        var half = N("2*x^3 - x^2 + 2*x - 1", "0", "1"); // (2x - 1)(x^2 + 1)
        Assert.True(half.IsRational);
        Assert.Equal(0, half.CompareTo(Q("1/2")));
        Assert.Equal(-1, half.CompareTo(Q("50000000000000000001/100000000000000000000")));
        Assert.Equal(1, half.Sign);

        var zero = N("x^3 - 2*x", "-1", "1");
        Assert.Equal(0, zero.Sign);
        Assert.True(zero.IsRational);
        Assert.Equal(0, zero.CompareTo(Rational.Zero));

        // a rational number only 10^-25 from 1/2: (2x - 1)^2 - 10^-50 has the roots 1/2 +- 10^-25/2
        var near = N("4*x^2 - 4*x + 99999999999999999999999999999999999999999999999999/100000000000000000000000000000000000000000000000000", "1/2", "1");
        Assert.True(near.IsRational);
        Assert.Equal(0, near.CompareTo(Q("10000000000000000000000001/20000000000000000000000000")));
        Assert.Equal(1, near.CompareTo(half));
        Assert.Equal(-1, half.CompareTo(near));
    }

    [Fact]
    public void TheIntervalMustHoldExactlyOneRoot()
    {
        Assert.ThrowsAny<ArgumentException>(() => N("0", "0", "1"));
        Assert.ThrowsAny<ArgumentException>(() => N("x^2 - 2", "2", "1"));
        Assert.ThrowsAny<ArgumentException>(() => N("x^2 - 2", "3/2", "2"));
        Assert.ThrowsAny<ArgumentException>(() => N("x^2 - 2", "-2", "2"));
        Assert.ThrowsAny<ArgumentException>(() => N("x^2 + 1", "-2", "2"));
        Assert.ThrowsAny<ArgumentException>(() => N("5", "-2", "2"));
        // the ends belong to the interval
        Assert.ThrowsAny<ArgumentException>(() => N("x^2 - 3*x + 2", "1", "2"));
        Assert.ThrowsAny<ArgumentException>(() => N("x^3 - 2*x", "0", "3/2"));
        Assert.Equal(0, N("x^3 - 2*x", "-1", "0").Sign);
        Assert.ThrowsAny<ArgumentException>(() => N("x^2 - 3*x + 2", "3/2", "3/2"));
        var one = N("x^2 - 3*x + 2", "1", "3/2");
        Assert.Equal(0, one.CompareTo(Q("1")));
        Assert.Equal(0, N("x^2 - 3*x + 2", "1", "1").CompareTo(one));
        Assert.Equal(0, N("x^2 - 3*x + 2", "0", "1").CompareTo(one));
        Assert.Equal(1, N("x^2 - 3*x + 2", "3/2", "2").CompareTo(one));
        // a repeated root is one root
        var triple = N("x^5 - 3*x^4 + x^3 + 5*x^2 - 6*x + 2", "0", "5/4"); // (x - 1)^3 (x^2 - 2)
        Assert.Equal(0, triple.CompareTo(one));
        Assert.True(triple.IsRational);
        Assert.ThrowsAny<ArgumentException>(() => N("x^5 - 3*x^4 + x^3 + 5*x^2 - 6*x + 2", "0", "3/2"));
        // Mignotte: two roots 1.4e-51 apart, either side of 10^-6
        Assert.ThrowsAny<ArgumentException>(() => N("x^15 - 2000000000000*x^2 + 4000000*x - 2", "0", "1"));
        Assert.Equal(-1, N("x^15 - 2000000000000*x^2 + 4000000*x - 2", "0", "1/1000000").CompareTo(Q("1/1000000")));
    }

    // The same number as a root of different polynomials, some with repeated factors.
    [Fact]
    public void SharedRoots()
    {
        var forms = new[]
        {
            N("x^2 - 2", "1", "2"),
            N("x^4 - 4", "1", "3/2"),
            N("x^4 - 10*x^2 + 16", "1", "2"),              // (x^2 - 2)(x^2 - 8)
            N("x^5 - 5*x^4 - 4*x^3 + 20*x^2 + 4*x - 20", "0", "2"), // (x^2 - 2)^2 (x - 5)
            N("3/7*x^3 - 3/7*x^2 - 6/7*x + 6/7", "5/4", "2"), // 3/7 (x - 1)(x^2 - 2)
            N("x^2 - 2", "141421356237309504880168872420969807856/100000000000000000000000000000000000000", "141421356237309504880168872420969807857/100000000000000000000000000000000000000"),
        };
        foreach (var a in forms)
        {
            foreach (var b in forms)
            {
                Assert.Equal(0, a.CompareTo(b));
            }
            Assert.False(a.IsRational);
        }
        var twice = N("x^4 - 10*x^2 + 16", "2", "3"); // 2 sqrt 2, a root of the same polynomial
        Assert.Equal(-1, forms[2].CompareTo(twice));
        Assert.Equal(1, twice.CompareTo(forms[3]));
        Assert.Equal(0, twice.CompareTo(N("x^2 - 8", "0", "3")));
        // the golden ratio, from x^2 - x - 1 and from (x^2 - x - 1)(x^2 + x - 1)
        Assert.Equal(0, N("x^2 - x - 1", "1", "2").CompareTo(N("x^4 - 3*x^2 + 1", "3/2", "2")));
        Assert.Equal(1, N("x^2 - x - 1", "1", "2").CompareTo(N("x^4 - 3*x^2 + 1", "0", "1")));
        Assert.Equal(0, N("x^2 - x - 1", "-1", "0").CompareTo(N("x^4 - 3*x^2 + 1", "-1", "-1/2")));
    }

    // p = x^2 - 2 and q = (x^2 - 2)(x^2 - 2 - 10^-60) have a common factor, yet q's root in the
    // second interval is the other one, 3.5e-61 above the square root of 2.
    [Fact]
    public void CommonFactorButDifferentRoots()
    {
        var tiny = new Rational(1, BigInteger.Pow(10, 60));
        var p = P("x^2 - 2");
        var q = p * (p - Polynomial.Constant(tiny));
        var between = Q("141421356237309504880168872420969807856967187537694807317667993/100000000000000000000000000000000000000000000000000000000000000");
        var root2 = new AlgebraicNumber(p, 1, 2);
        var above = new AlgebraicNumber(q, between, 2);
        var below = new AlgebraicNumber(q, 1, between);
        Assert.Equal(-1, root2.CompareTo(above));
        Assert.Equal(1, above.CompareTo(root2));
        Assert.Equal(0, root2.CompareTo(below));
        Assert.Equal(0, below.CompareTo(root2));
        Assert.Equal(-1, below.CompareTo(above));
        Assert.Equal(1, above.CompareTo(between));
        Assert.Equal(-1, below.CompareTo(between));
        Assert.Equal(0, above.CompareTo(new AlgebraicNumber(p - Polynomial.Constant(tiny), 0, 5)));
        Assert.ThrowsAny<ArgumentException>(() => new AlgebraicNumber(q, 1, 2));
        Assert.Equal(-1, new AlgebraicNumber(q.Pow(2), -2, -between).CompareTo(new AlgebraicNumber(p.Pow(3), -2, -1)));
    }

    // Seventeen numbers, every pair compared both ways: the order must be total and consistent.
    [Fact]
    public void OrdersAMixedSet()
    {
        var numbers = new[]
        {
            N("x^2 - 2", "1", "2"),
            N("x^4 - 4", "1", "3/2"),
            N("x^2 - 2000000000000000000000000000001/1000000000000000000000000000000", "1", "2"),
            N("1000000000000000*x^3 - 1414213562373095*x^2 + 1000000000000000*x - 1414213562373095", "1", "2"),
            N("70*x^3 - 99*x^2 - 140*x + 198", "141422/100000", "3/2"), // (70x - 99)(x^2 - 2)
            N("x^2 - 2", "-2", "-1"),
            N("x^3 - 2", "1", "2"),
            N("x^5 - x - 1", "1", "2"),
            N("x^15 - 2000000000000*x^2 + 4000000*x - 2", "0", "1/1000000"),
            N("x^15 - 2000000000000*x^2 + 4000000*x - 2", "1/1000000", "1/2"),
            N("1000000*x - 1", "0", "1"),
            N("x^4 - 10*x^2 + 1", "3", "4"),
            N("x^4 - 10*x^2 + 1", "0", "1"),
            N("x^2 - x - 1", "1", "2"),
            N("x^4 - 3*x^2 + 1", "3/2", "2"),
            N("x^3 - 2*x", "-1", "1"),
            N("x^4 - 3*x^2 + 1", "-2", "-1"),
        };
        int[] rank = { 10, 10, 11, 9, 12, 1, 8, 7, 3, 5, 4, 14, 6, 13, 13, 2, 0 };
        for (int round = 0; round < 2; round++)
        {
            for (int i = 0; i < numbers.Length; i++)
            {
                for (int j = 0; j < numbers.Length; j++)
                {
                    int got = numbers[i].CompareTo(numbers[j]);
                    Assert.True(got == Math.Sign(rank[i] - rank[j]), $"numbers[{i}] against numbers[{j}]: {got}");
                }
            }
        }
        var sorted = numbers.OrderBy(n => n, Comparer<AlgebraicNumber>.Create((a, b) => a.CompareTo(b))).ToArray();
        Assert.Same(numbers[16], sorted[0]);
        Assert.Same(numbers[11], sorted[16]);
    }

    // A root of a degree-13 polynomial f with 64-bit coefficients, given through f, f*g and f*h
    // (degree 25): equality has to come from the common factor, not from the polynomials being the same.
    [Fact]
    public void EqualityUnderLargeCofactors()
    {
        var random = new SpecRandom(809);
        var f = random.Poly(13, 64); // real roots near -1.478, -0.973, -0.494
        var g = random.Poly(12, 64); // -0.820, 0.488, 0.995, 1.536
        var h = random.Poly(12, 64); // -0.550, 1.122
        var viaF = new AlgebraicNumber(f, Q("-6/5"), Q("-3/5"));
        var viaFg = new AlgebraicNumber(f * g, -1, Q("-9/10"));
        var viaFh = new AlgebraicNumber(f * h, Q("-11/10"), Q("-19/20"));
        Assert.Equal(0, viaFg.CompareTo(viaFh));
        Assert.Equal(0, viaFh.CompareTo(viaF));
        Assert.Equal(0, viaF.CompareTo(viaFg));
        Assert.False(viaFg.IsRational);
        Assert.Equal(-1, viaFg.Sign);
        Assert.Equal(1, viaFg.CompareTo(Q("-9730801560518241396061/10000000000000000000000")));
        Assert.Equal(-1, viaFg.CompareTo(Q("-9730801560518241396060/10000000000000000000000")));

        var rootOfH = new AlgebraicNumber(f * h, 1, 2);
        Assert.Equal(0, rootOfH.CompareTo(new AlgebraicNumber(h, 0, 2)));
        Assert.Equal(-1, viaFg.CompareTo(rootOfH));
        var rootOfG = new AlgebraicNumber(g * h, Q("-9/10"), Q("-7/10"));
        Assert.Equal(0, rootOfG.CompareTo(new AlgebraicNumber(f * g, Q("-9/10"), Q("-7/10"))));
        Assert.Equal(-1, viaFh.CompareTo(rootOfG));
        Assert.Equal(0, new AlgebraicNumber(f * g, Q("-1/2"), 0).CompareTo(new AlgebraicNumber(f * h, Q("-1/2"), Q("-2/5"))));
        Assert.ThrowsAny<ArgumentException>(() => new AlgebraicNumber(f * h, Q("-3/5"), Q("-2/5")));
        Assert.ThrowsAny<ArgumentException>(() => new AlgebraicNumber(f * g, Q("-1/2"), Q("1/2")));
        Assert.ThrowsAny<ArgumentException>(() => new AlgebraicNumber(g * h, 0, Q("3/2")));
    }
}
