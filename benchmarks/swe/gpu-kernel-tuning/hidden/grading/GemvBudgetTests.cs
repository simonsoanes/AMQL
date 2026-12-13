using Gpu;
using Gpu.Kernels;
using Xunit;

namespace Gpu.Grading;

public class GemvBudgetTests
{
    private static void Check(int rows, int cols, long budget, int[] weights, float[] scales, float[] x, string what)
    {
        var expected = GradingData.Gemv(OriginalPackedGemv.Run, weights, scales, x, rows, cols);
        var actual = GradingData.Gemv(PackedGemv.Run, weights, scales, x, rows, cols);
        what = "PackedGemv " + rows + "x" + cols + " " + what;
        GradingJudge.SameBits(expected, actual, what);
        GradingJudge.Within(actual, budget, what);
    }

    private static void Seeds(int rows, int cols, long budget, uint seeds = 2)
    {
        for (uint seed = 1; seed <= seeds; seed++)
        {
            Check(rows, cols, budget, GradingData.Codes(rows, cols, seed), GradingData.Mixed(rows, seed + 10), GradingData.Mixed(cols, seed + 20), "seed " + seed);
        }
    }

    [Fact]
    public void RowsOfWholeSegments() => Seeds(96, 512, 1730);

    [Fact]
    public void RaggedRowsAndColumns() => Seeds(101, 203, 990);

    [Fact]
    public void JustPastATile() => Seeds(33, 393, 1350);

    [Fact]
    public void WideRows() => Seeds(37, 1000, 2750);

    [Fact]
    public void RowsWiderThanSharedMemory() => Seeds(3, 5000, 9040);

    [Fact]
    public void ManyNarrowRows() => Seeds(512, 40, 890);

    [Fact]
    public void ManyWideRows() => Seeds(200, 777, 5600, 1);

    /// <summary>Rows of zero weights, negative inputs and negative scales: the sign of a zero is part of the output.</summary>
    [Fact]
    public void SignedZeros()
    {
        int rows = 64, cols = 256;
        int[] weights = GradingData.Codes(rows, cols, 5);
        int wordsPerRow = PackedGemv.WordsPerRow(cols);
        for (int r = 0; r < rows; r++)
        {
            // Code 8 is weight 0. Every third row is all zero; every third starts with 40 zero weights.
            int zeroWords = r % 3 == 0 ? wordsPerRow : r % 3 == 1 ? 5 : 0;
            for (int j = 0; j < zeroWords; j++) weights[r * wordsPerRow + j] = unchecked((int)0x88888888);
        }
        float[] x = GradingData.Mixed(cols, 6);
        for (int c = 0; c < cols; c++) if (c < 48 || c % 5 == 0) x[c] = -MathF.Abs(x[c]);
        float[] scales = GradingData.Mixed(rows, 7);
        for (int r = 0; r < rows; r++) if (r % 2 == 0) scales[r] = -MathF.Abs(scales[r]) - 1f;
        Check(rows, cols, 960, weights, scales, x, "signed zeros");
        // Every input negative or -0: a row of zero weights adds up -0 terms only, and its sum is still +0.
        for (int c = 0; c < cols; c++) x[c] = c % 7 == 3 ? -0f : -MathF.Abs(x[c]) - 1e-3f;
        Check(rows, cols, 960, weights, scales, x, "negative inputs");
    }
}
