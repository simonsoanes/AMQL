using Gpu;
using Gpu.Kernels;
using Xunit;

namespace Gpu.Tests;

/// <summary>The kernels against the same sums done on the host, bit for bit.</summary>
public class KernelTests
{
    private static uint Next(ref uint state)
    {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    }

    /// <summary>Floats of very different sizes: a sum in another order rounds differently.</summary>
    private static float[] Floats(int n, uint seed)
    {
        var data = new float[n];
        for (int i = 0; i < n; i++)
        {
            uint r = Next(ref seed);
            float f = 1f + (r >> 4 & 0xFFFF) / 65536f;
            float v = (r & 3) == 0 ? f * 1e8f : (r & 3) == 1 ? f * 1e-3f : f;
            data[i] = (r >> 2 & 1) == 0 ? v : -v;
        }
        return data;
    }

    private static void SameBits(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actual[i]),
                "element " + i + ": expected " + expected[i].ToString("R") + ", got " + actual[i].ToString("R"));
        }
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(3, 8)]
    [InlineData(5, 21)]
    [InlineData(40, 70)]
    public void PackedGemvMatchesTheHost(int rows, int cols)
    {
        uint seed = (uint)(rows * 131 + cols);
        int wordsPerRow = PackedGemv.WordsPerRow(cols);
        var words = new int[rows * wordsPerRow];
        for (int i = 0; i < words.Length; i++) words[i] = (int)(Next(ref seed) << 16 ^ Next(ref seed));
        float[] scales = Floats(rows, seed + 1), x = Floats(cols, seed + 2);

        var expected = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            float sum = 0f;
            for (int c = 0; c < cols; c++)
            {
                int code = (words[r * wordsPerRow + c / 8] >> (4 * (c % 8))) & 15;
                sum = sum + (float)(code - 8) * x[c];
            }
            expected[r] = scales[r] * sum;
        }

        var dev = new Device();
        var w = dev.Upload(words);
        var s = dev.Upload(scales);
        var xb = dev.Upload(x);
        var y = dev.Alloc(rows);
        object key = dev.Lock();
        PackedGemv.Run(dev, w, s, xb, y, rows, cols);
        dev.Unlock(key);
        SameBits(expected, dev.DownloadF32(y));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(64)]
    [InlineData(65)]
    [InlineData(300)]
    public void RouteTop2MatchesTheHost(int n)
    {
        uint seed = (uint)n * 7u + 1u;
        var scores = new float[n];
        // Few distinct values, so there are ties; both zeros.
        for (int i = 0; i < n; i++)
        {
            uint r = Next(ref seed);
            int k = (int)(r % 5) - 2;
            scores[i] = k == 0 ? ((r >> 12 & 1) == 0 ? 0f : -0f) : k * 0.5f;
        }

        float best = float.NegativeInfinity, second = float.NegativeInfinity;
        int bestIndex = -1, secondIndex = -1;
        for (int j = 0; j < n; j++)
        {
            float v = scores[j];
            if (v > best)
            {
                second = best;
                secondIndex = bestIndex;
                best = v;
                bestIndex = j;
            }
            else if (v > second)
            {
                second = v;
                secondIndex = j;
            }
        }

        var dev = new Device();
        var sb = dev.Upload(scores);
        var result = dev.Alloc(4);
        object key = dev.Lock();
        RouteTop2.Run(dev, sb, result, n);
        dev.Unlock(key);
        SameBits(new[] { best, bestIndex, second, secondIndex }, dev.DownloadF32(result));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(48)]
    [InlineData(49)]
    [InlineData(500)]
    public void ChunkedDotMatchesTheHost(int n)
    {
        float[] a = Floats(n, (uint)n + 11u), b = Floats(n, (uint)n + 12u);
        float total = 0f;
        for (int start = 0; start < n; start += ChunkedDot.Chunk)
        {
            float partial = 0f;
            for (int i = start; i < Math.Min(n, start + ChunkedDot.Chunk); i++) partial = partial + a[i] * b[i];
            total = total + partial;
        }

        var dev = new Device();
        var ab = dev.Upload(a);
        var bb = dev.Upload(b);
        var result = dev.Alloc(1);
        object key = dev.Lock();
        ChunkedDot.Run(dev, ab, bb, result, n);
        dev.Unlock(key);
        SameBits(new[] { total }, dev.DownloadF32(result));
    }
}
