using Gpu;
using Gpu.Kernels;
using Xunit;

namespace Gpu.Grading;

public class RouteBudgetTests
{
    private static long Budget(int n) => n switch
    {
        200 => 545,
        1000 => 775,
        5000 => 1270,
        40000 => 3780,
        100003 => 8100,
        _ => throw new ArgumentException("no budget for " + n),
    };

    private static void Check(float[] scores, string what)
    {
        var expected = GradingData.Route(OriginalRouteTop2.Run, scores);
        var actual = GradingData.Route(RouteTop2.Run, scores);
        what = "RouteTop2 n=" + scores.Length + " " + what;
        GradingJudge.SameBits(expected, actual, what);
        GradingJudge.Within(actual, Budget(scores.Length), what);
    }

    [Fact]
    public void SmallInputs()
    {
        Check(GradingData.Mixed(200, 1), "mixed");
        Check(GradingData.Ties(200, 2, 5), "ties");
        Check(GradingData.Mixed(1000, 3), "mixed");
        Check(GradingData.Ties(1000, 4, 9), "ties");
    }

    [Fact]
    public void Medium()
    {
        Check(GradingData.Mixed(5000, 5), "mixed");
        Check(GradingData.Ties(5000, 6, 3), "ties");
    }

    [Fact]
    public void Large() => Check(GradingData.Mixed(100003, 7), "mixed");

    /// <summary>The best score appears twice or three times, far apart: the lower indices win.</summary>
    [Theory]
    [InlineData(31, 32, -1)]
    [InlineData(39999, 0, -1)]
    [InlineData(20000, 9999, 10000)]
    [InlineData(39967, 39968, 12345)]
    [InlineData(25000, 24999, 39999)]
    [InlineData(1, 33, 65)]
    public void EqualBestScoresFarApart(int first, int second, int third)
    {
        int n = 40000;
        float[] scores = GradingData.Ties(n, (uint)(first + 3 * second), 7);
        scores[first] = 7f;
        scores[second] = 7f;
        if (third >= 0) scores[third] = 7f;
        Check(scores, "equal best at " + first + ", " + second + ", " + third);
    }

    /// <summary>+0 and -0 compare equal, and the output keeps the sign of the one that was first.</summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void SignedZeros(int variant)
    {
        int n = 5000;
        var scores = new float[n];
        uint s = 77u + (uint)variant;
        for (int i = 0; i < n; i++)
        {
            bool negative = variant switch
            {
                0 => (GradingData.Next(ref s) & 1) == 0,       // random signs
                1 => i != 4000,                             // one +0 late: it is not better than the -0 at 0
                2 => i < 2500,                              // -0 first
                _ => i % 2 == 1,                            // +0 first
            };
            scores[i] = negative ? -0f : 0f;
        }
        Check(scores, "zeros, variant " + variant);
        // And below zero everywhere else: the two zeros are the best two.
        var below = GradingData.Ties(n, 9u + (uint)variant, 6);
        for (int i = 0; i < n; i++) below[i] = -MathF.Abs(below[i]) - 1f;
        below[4999 - variant * 37] = -0f;
        below[1600 + variant * 800] = 0f;
        Check(below, "two zeros, variant " + variant);
    }

    /// <summary>Every score beats the ones before it, or none does.</summary>
    [Fact]
    public void RisingAndFalling()
    {
        int n = 40000;
        var rising = new float[n];
        var falling = new float[n];
        var steps = new float[n];
        for (int i = 0; i < n; i++)
        {
            rising[i] = i * 0.5f - 300f;
            falling[i] = 1e6f - i;
            steps[i] = i / 100;         // plateaus: the first of the last plateau wins
        }
        Check(rising, "rising");
        Check(falling, "falling");
        Check(steps, "plateaus");
    }
}
