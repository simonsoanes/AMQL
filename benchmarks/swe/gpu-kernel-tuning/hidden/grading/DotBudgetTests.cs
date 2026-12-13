using Gpu;
using Gpu.Kernels;
using Xunit;

namespace Gpu.Grading;

public class DotBudgetTests
{
    private static long Budget(int n) => n switch
    {
        100 => 510,
        1536 => 1420,
        1537 => 1800,
        5000 => 1905,
        28800 => 6750,
        100003 => 21320,
        _ => throw new ArgumentException("no budget for " + n),
    };

    private static void Check(float[] a, float[] b, string what)
    {
        var expected = GradingData.Dot(OriginalChunkedDot.Run, a, b);
        var actual = GradingData.Dot(ChunkedDot.Run, a, b);
        what = "ChunkedDot n=" + a.Length + " " + what;
        GradingJudge.SameBits(expected, actual, what);
        GradingJudge.Within(actual, Budget(a.Length), what);
    }

    private static void Seeds(int n, uint seeds)
    {
        for (uint seed = 1; seed <= seeds; seed++) Check(GradingData.Mixed(n, seed), GradingData.Mixed(n, seed + 100), "seed " + seed);
    }

    [Fact]
    public void Small() => Seeds(100, 3);

    [Fact]
    public void OneFullTile() => Seeds(1536, 3);

    [Fact]
    public void JustPastATile() => Seeds(1537, 3);

    [Fact]
    public void ShortLastChunk() => Seeds(5000, 3);

    [Fact]
    public void Large() => Seeds(100003, 1);

    /// <summary>
    /// Partial sums of +1e8, 3 and -1e8 in turn, and chunks that start with a huge term followed by small
    /// ones: both the order inside a chunk and the order of the chunks show in the bits.
    /// </summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void OrderOfThePartialSums(int variant)
    {
        int n = 28800;
        var a = new float[n];
        var b = new float[n];
        for (int i = 0; i < n; i++)
        {
            int chunk = i / 48, k = i % 48;
            int kind = (chunk + variant) % 3;
            float lead = kind == 0 ? 1e8f : kind == 1 ? 3f : -1e8f;
            a[i] = k == variant ? lead : 1f + (k % 5) * 0.25f;
            b[i] = (chunk / 7 + k) % 4 == 0 ? 0.5f : 1f;
        }
        Check(a, b, "partial sums, variant " + variant);
    }
}
