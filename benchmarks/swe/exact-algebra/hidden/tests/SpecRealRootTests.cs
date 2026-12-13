using System.Numerics;
using Xunit;

namespace ExactAlgebra.Tests;

public class SpecRealRootTests
{
    private static Polynomial P(string text) => Polynomial.Parse(text);

    private static Rational Q(string text) => Rational.Parse(text);

    /// <summary>"r" for a point, "(lo, hi)" for an interval, then " xM" for a multiplicity above 1; joined by "; ".</summary>
    private static string Show(IReadOnlyList<RootInterval> roots) => string.Join("; ", roots.Select(r =>
        (r.Lo == r.Hi ? r.Lo.ToString() : $"({r.Lo}, {r.Hi})") + (r.Multiplicity == 1 ? "" : $" x{r.Multiplicity}")));

    private static Polynomial Wilkinson() => Polynomial.FromRoots(Enumerable.Range(1, 20).Select(i => (Rational)i));

    public const string WilkinsonPerturbed =
        "(1048575/1048576, 1); (2, 2097153/1048576); (3145727/1048576, 3); (4, 4194305/1048576); (5242879/1048576, 5); (6291463/1048576, 786433/131072); (3669857/524288, 7339715/1048576); (2099057/262144, 8396229/1048576); (4675207/524288, 9350415/1048576); (21859567/1048576, 1366223/65536)";
    public const string Mignotte =
        "(187072209578355573530071658587684226515959365/187072209578355573530071658587684226515959365500928, 374144419156711147060143317175368453031918731/374144419156711147060143317175368453031918731001856); (374144419156711147060143317175368453031918731/374144419156711147060143317175368453031918731001856, 93536104789177786765035829293842113257979683/93536104789177786765035829293842113257979682750464); (9047/1024, 1131/128)";
    public const string Cluster =
        "(-1924927753344036092360270179821000455417/1361129467683753853853498429727072845824, -30798844053504577477764322877136007286671/21778071482940061661655974875633165533184) x2; (-30798844053504577477764322877136007286671/21778071482940061661655974875633165533184, -15399422026752288738882161438568003643335/10889035741470030830827987437816582766592) x3; 282842712474619/200000000000000; (15399422026752288738882161438568003643335/10889035741470030830827987437816582766592, 30798844053504577477764322877136007286671/21778071482940061661655974875633165533184) x3; (30798844053504577477764322877136007286671/21778071482940061661655974875633165533184, 1924927753344036092360270179821000455417/1361129467683753853853498429727072845824) x2";
    public const string CubeRootOfTwo =
        "(2024615067838801188892502499014608400419150988564679741915233/1606938044258990275541962092341162602522202993782792835301376, 1012307533919400594446251249507304200209575494282339870957617/803469022129495137770981046170581301261101496891396417650688)";
    public const string Quintic =
        "(1875785171883143040114617346869292931997300596637739063640219/1606938044258990275541962092341162602522202993782792835301376, 468946292970785760028654336717323232999325149159434765910055/401734511064747568885490523085290650630550748445698208825344)";
    public const string Chebyshev30 =
        "(-137250598163/137438953472, -1098004785303/1099511627776); (-8484178243/8589934592, -1085974815103/1099511627776); (-531023338787/549755813888, -1062046677573/1099511627776); (-513241267199/549755813888, -1026482534397/1099511627776); (-489836016885/549755813888, -979672033769/1099511627776); (-461064020665/549755813888, -922128041329/1099511627776); (-427240510551/549755813888, -854481021101/1099511627776); (-388736063997/549755813888, -777472127993/1099511627776); (-172986271889/274877906944, -691945087555/1099511627776); (-149709237985/274877906944, -598836951939/1099511627776); (-124791958341/274877906944, -499167833363/1099511627776); (-98507431887/274877906944, -394029727547/1099511627776); (-284574549581/1099511627776, -71143637395/274877906944); (-172001513297/1099511627776, -10750094581/68719476736); (-7192999055/137438953472, -57543992439/1099511627776); (57543992439/1099511627776, 7192999055/137438953472); (10750094581/68719476736, 172001513297/1099511627776); (71143637395/274877906944, 284574549581/1099511627776); (394029727547/1099511627776, 98507431887/274877906944); (499167833363/1099511627776, 124791958341/274877906944); (598836951939/1099511627776, 149709237985/274877906944); (691945087555/1099511627776, 172986271889/274877906944); (777472127993/1099511627776, 388736063997/549755813888); (854481021101/1099511627776, 427240510551/549755813888); (922128041329/1099511627776, 461064020665/549755813888); (979672033769/1099511627776, 489836016885/549755813888); (1026482534397/1099511627776, 513241267199/549755813888); (1062046677573/1099511627776, 531023338787/549755813888); (1085974815103/1099511627776, 8484178243/8589934592); (1098004785303/1099511627776, 137250598163/137438953472)";
    [Theory]
    [InlineData("x^2 - 2", "-2", "2", 2)]
    [InlineData("x^2 - 2", "0", "2", 1)]
    [InlineData("x^2 - 2", "3/2", "3/2", 0)]
    [InlineData("x^5 - 4*x^4 + 3*x^3 + 6*x^2 - 10*x + 4", "1", "2", 3)] // (x-1)^2 (x-2) (x^2-2): 1, sqrt 2 and 2
    [InlineData("x^5 - 4*x^4 + 3*x^3 + 6*x^2 - 10*x + 4", "1", "1", 1)]
    [InlineData("x^5 - 4*x^4 + 3*x^3 + 6*x^2 - 10*x + 4", "-2", "0", 1)]
    [InlineData("x^5 - 4*x^4 + 3*x^3 + 6*x^2 - 10*x + 4", "5/4", "2", 2)]
    [InlineData("x^5 - 4*x^4 + 3*x^3 + 6*x^2 - 10*x + 4", "3/2", "199/100", 0)]
    [InlineData("x^5 - 4*x^4 + 3*x^3 + 6*x^2 - 10*x + 4", "-100", "100", 4)]
    [InlineData("x^4 + 1", "-10", "10", 0)]
    [InlineData("-7/2", "-10", "10", 0)]
    [InlineData("x^3", "0", "0", 1)]
    [InlineData("x^3 - x", "-1", "1", 3)]
    [InlineData("x^3 - x", "-1/2", "1", 2)]
    [InlineData("x^4 + 4*x - 1", "-1000", "1000", 2)]
    [InlineData("x^4 + 4*x + 5", "-1000", "1000", 0)]
    [InlineData("x^6 - 6*x + 4", "-1000", "1000", 2)]
    [InlineData("x^7 + 7*x - 3", "-1000", "1000", 1)]
    [InlineData("x^5 + 5*x^2 - 2", "-1000", "1000", 3)]
    [InlineData("-x^6 + 3*x^2 + 1", "-1000", "1000", 2)]
    [InlineData("x^8 - 9*x^2 + 3*x + 1", "-1000", "1000", 4)]
    [InlineData("-2*x^9 - 5*x^3 + x - 1/3", "-1000", "1000", 1)]
    [InlineData("x^15 - 2000000000000*x^2 + 4000000*x - 2", "0", "1/1000000", 1)]
    [InlineData("x^15 - 2000000000000*x^2 + 4000000*x - 2", "0", "1", 2)]
    [InlineData("x^15 - 2000000000000*x^2 + 4000000*x - 2", "999999/1000000000000", "1000001/1000000000000", 2)]
    public void CountsInClosedIntervals(string p, string lo, string hi, int expected) =>
        Assert.Equal(expected, RealRoots.Count(P(p), Q(lo), Q(hi)));

    [Fact]
    public void CountsAllAndRejectsBadInput()
    {
        Assert.Equal(4, RealRoots.Count(P("x^5 - 4*x^4 + 3*x^3 + 6*x^2 - 10*x + 4")));
        Assert.Equal(0, RealRoots.Count(P("3")));
        Assert.Equal(0, RealRoots.Count(P("x^6 + x^2 + 1/5")));
        Assert.Equal(20, RealRoots.Count(Wilkinson()));
        Assert.Equal(20, RealRoots.Count(Wilkinson().Pow(3)));
        Assert.Equal(10, RealRoots.Count(Wilkinson() - P("x^19").Scale(new Rational(1, BigInteger.Pow(2, 23)))));
        Assert.Equal(7, RealRoots.Count(Wilkinson(), Q("7/2"), Q("10")));
        Assert.Equal(3, RealRoots.Count(P("x^15 - 2000000000000*x^2 + 4000000*x - 2")));
        Assert.ThrowsAny<ArgumentException>(() => RealRoots.Count(Polynomial.Zero));
        Assert.ThrowsAny<ArgumentException>(() => RealRoots.Count(Polynomial.Zero, 0, 1));
        Assert.ThrowsAny<ArgumentException>(() => RealRoots.Count(P("x"), 1, 0));
        Assert.ThrowsAny<ArgumentException>(() => RealRoots.Isolate(Polynomial.Zero, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => RealRoots.Isolate(P("x"), 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => RealRoots.Isolate(P("x"), Q("-1/2")));
        Assert.Equal("", Show(RealRoots.Isolate(P("4"), 1)));
    }

    // The canonical form on small cases: the grid level from the width, roots on grid points, a root
    // sharing a cell with another, multiplicities, order.
    [Theory]
    [InlineData("x^2 - 2", "1", "(-2, -1); (1, 2)")]
    [InlineData("x^2 - 2", "1/2", "(-3/2, -1); (1, 3/2)")]
    [InlineData("x^2 - 2", "3/10", "(-3/2, -5/4); (5/4, 3/2)")]
    [InlineData("x^2 - 2", "5", "(-2, -1); (1, 2)")]
    [InlineData("x^2 - 2", "1/1024", "(-1449/1024, -181/128); (181/128, 1449/1024)")]
    [InlineData("x^2 - 2", "1/1000", "(-1449/1024, -181/128); (181/128, 1449/1024)")]
    [InlineData("64*x^4 - 144*x^3 + 112*x^2 - 34*x + 3", "1", "(0, 1/2); 1/2; 3/4; (3/4, 1)")]
    [InlineData("64*x^4 - 144*x^3 + 112*x^2 - 34*x + 3", "1/100", "(9/64, 19/128); 1/2; 3/4; (109/128, 55/64)")]
    [InlineData("27*x^3 - 27*x^2 + 449999999999999999997/50000000000000000000*x - 49999999999999999999/50000000000000000000", "1/4", "(1431655765/4294967296, 5726623061/17179869184); 1/3; (2863311531/8589934592, 715827883/2147483648)")]
    [InlineData("x^9 + 6*x^8 + 7*x^7 - 22*x^6 - 57*x^5 - 22*x^4 + 45*x^3 + 78*x^2 + 108*x + 72", "1/16", "-2 x3; (-7/4, -27/16) x2; (27/16, 7/4) x2")]
    [InlineData("x^4 - 15/2*x^3 + 2*x^2 + 90*x - 168", "2", "(-4, -3); (3, 7/2); 7/2; 4")]
    [InlineData("x^3 - x^2 - 2*x + 1", "1/3", "(-5/4, -1); (1/4, 1/2); (7/4, 2)")]
    [InlineData("x^4 - 4000001/1000000*x^2 + 2000001/500000", "1/2", "(-1482911/1048576, -2965821/2097152); (-2965821/2097152, -741455/524288); (741455/524288, 2965821/2097152); (2965821/2097152, 1482911/1048576)")]
    [InlineData("5*x^4 + x^2 + 1/3", "1/2", "")]
    [InlineData("4*x^5 + 12*x^4 + x^3 - 24*x^2 - 18*x", "1", "-3/2 x2; (-3/2, -1); 0; (1, 2)")]
    [InlineData("-3/7*x^2 + 15/7", "1/7", "(-9/4, -17/8); (17/8, 9/4)")]
    [InlineData("x^4 - 4/3*x^3 + 2/3*x^2 - 4/27*x + 1/81", "1/2", "1/3 x4")]
    [InlineData("2*x^5 - 9*x^4 + 9*x^3 + 12*x^2 - 26*x + 12", "1", "(-2, -1); 1; (1, 3/2); 3/2; 2")]
    [InlineData("x^6 - 6*x^4 + 2000000000001/1000000000000*x^3 + 9*x^2 - 6000000000003/1000000000000*x + 1000000000001/1000000000000", "1/2", "(-2066405926179/1099511627776, -16531247409431/8796093022208); (-16531247409431/8796093022208, -8265623704715/4398046511104); (95464095243/274877906944, 190928190487/549755813888); (190928190487/549755813888, 23866023811/68719476736); (421137386301/274877906944, 1684549545205/1099511627776); (1684549545205/1099511627776, 842274772603/549755813888)")]
    public void CanonicalIntervals(string p, string maxWidth, string expected) =>
        Assert.Equal(expected, Show(RealRoots.Isolate(P(p), Q(maxWidth))));

    // The roots 1..20, where double arithmetic cannot even evaluate the polynomial; then the same
    // polynomial with 2^-23 taken off the x^19 coefficient, which leaves ten real roots.
    [Fact]
    public void Wilkinson20()
    {
        Assert.Equal(string.Join("; ", Enumerable.Range(1, 20)), Show(RealRoots.Isolate(Wilkinson(), 1)));
        Assert.Equal(string.Join("; ", Enumerable.Range(1, 20)), Show(RealRoots.Isolate(Wilkinson().Scale(Q("-3/7")), Q("1/1000000"))));
        var perturbed = Wilkinson() - P("x^19").Scale(new Rational(1, BigInteger.Pow(2, 23)));
        Assert.Equal(WilkinsonPerturbed, Show(RealRoots.Isolate(perturbed, new Rational(1, 1 << 20))));
    }

    // x^15 - 2 (10^6 x - 1)^2 has two real roots 1.4e-51 apart, either side of 10^-6.
    [Fact]
    public void MignotteSeparation()
    {
        var p = P("x^15") - P("1000000*x - 1").Pow(2).Scale(2);
        var roots = RealRoots.Isolate(p, Q("1/1000"));
        Assert.Equal(Mignotte, Show(roots));
        Assert.Equal(roots[0].Hi, roots[1].Lo);
        Assert.Equal(new Rational(1, BigInteger.Pow(2, 168)), roots[0].Hi - roots[0].Lo);
    }

    // (x^2 - 2)^3 (x^2 - 2 - 10^-40)^2 (x - 1.414213562373095)(x^2 + x + 1): the square roots of 2
    // and of 2 + 10^-40 are 3.5e-41 apart, and a rational root sits 5e-17 below the first.
    [Fact]
    public void ClusteredRootsWithMultiplicities()
    {
        var tiny = new Rational(1, BigInteger.Pow(10, 40));
        var p = P("x^2 - 2").Pow(3)
            * (P("x^2 - 2") - Polynomial.Constant(tiny)).Pow(2)
            * (Polynomial.X - Polynomial.Constant(Q("1414213562373095/1000000000000000")))
            * P("x^2 + x + 1");
        Assert.Equal(Cluster, Show(RealRoots.Isolate(p, Q("1/8"))));
        Assert.Equal(5, RealRoots.Count(p));
    }

    // Widths of 10^-60, and the 30 roots of the Chebyshev polynomial T30 to 2^-40.
    [Fact]
    public void NarrowWidthsAndManyRoots()
    {
        var width = new Rational(1, BigInteger.Pow(10, 60));
        Assert.Equal(CubeRootOfTwo, Show(RealRoots.Isolate(P("x^3 - 2"), width)));
        Assert.Equal(Quintic, Show(RealRoots.Isolate(P("x^5 - x - 1"), width)));
        // T0 = 1, T1 = x, T(n+1) = 2x T(n) - T(n-1)
        Polynomial previous = Polynomial.One, current = Polynomial.X;
        for (int n = 1; n < 30; n++)
        {
            (previous, current) = (current, P("2*x") * current - previous);
        }
        Assert.Equal(Chebyshev30, Show(RealRoots.Isolate(current, new Rational(1, BigInteger.Pow(2, 40)))));
    }
}
