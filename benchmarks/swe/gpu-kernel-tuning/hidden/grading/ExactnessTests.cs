using Gpu;
using Gpu.Kernels;
using Xunit;

namespace Gpu.Grading;

/// <summary>Any shape: the same bits as the original, and the general cost rule.</summary>
public class ExactnessTests
{
    [Theory]
    [InlineData(1, 1)]
    [InlineData(1, 8)]
    [InlineData(1, 9)]
    [InlineData(2, 7)]
    [InlineData(5, 40)]
    [InlineData(31, 15)]
    [InlineData(32, 16)]
    [InlineData(33, 17)]
    [InlineData(40, 100)]
    [InlineData(65, 392)]
    [InlineData(7, 393)]
    [InlineData(130, 64)]
    [InlineData(129, 391)]
    [InlineData(1, 3000)]
    [InlineData(4, 801)]
    [InlineData(300, 9)]
    public void GemvAnyShape(int rows, int cols)
    {
        for (uint seed = 1; seed <= 2; seed++)
        {
            int[] weights = GradingData.Codes(rows, cols, seed + 30);
            float[] scales = GradingData.Mixed(rows, seed + 40), x = GradingData.Mixed(cols, seed + 50);
            var expected = GradingData.Gemv(OriginalPackedGemv.Run, weights, scales, x, rows, cols);
            var actual = GradingData.Gemv(PackedGemv.Run, weights, scales, x, rows, cols);
            string what = "PackedGemv " + rows + "x" + cols + " seed " + seed;
            GradingJudge.SameBits(expected, actual, what);
            GradingJudge.General(expected, actual, what);
        }
    }

    /// <summary>A row of packed words that is itself larger than a block's shared memory.</summary>
    [Fact]
    public void GemvVeryWideRows()
    {
        int rows = 2, cols = 16400;
        int[] weights = GradingData.Codes(rows, cols, 3);
        float[] scales = GradingData.Mixed(rows, 4), x = GradingData.Mixed(cols, 5);
        var expected = GradingData.Gemv(OriginalPackedGemv.Run, weights, scales, x, rows, cols);
        var actual = GradingData.Gemv(PackedGemv.Run, weights, scales, x, rows, cols);
        GradingJudge.SameBits(expected, actual, "PackedGemv 2x16400");
        GradingJudge.General(expected, actual, "PackedGemv 2x16400");
    }

    [Fact]
    public void RouteAnyLength()
    {
        int[] lengths = { 1, 2, 3, 4, 5, 31, 32, 33, 63, 64, 65, 127, 129, 640, 1000, 1919, 1920, 1921, 1952, 1953, 2049, 4097, 6000, 10007 };
        foreach (int n in lengths)
        {
            for (uint seed = 1; seed <= 3; seed++)
            {
                float[] scores = seed == 1 ? GradingData.Mixed(n, seed + (uint)n) : GradingData.Ties(n, seed + (uint)n, seed == 2 ? 3 : 8);
                var expected = GradingData.Route(OriginalRouteTop2.Run, scores);
                var actual = GradingData.Route(RouteTop2.Run, scores);
                string what = "RouteTop2 n=" + n + " seed " + seed;
                GradingJudge.SameBits(expected, actual, what);
                GradingJudge.General(expected, actual, what);
            }
        }
    }

    [Fact]
    public void DotAnyLength()
    {
        int[] lengths = { 1, 2, 31, 33, 47, 48, 49, 95, 96, 97, 480, 1535, 1536, 1537, 1583, 1584, 1585, 3071, 3072, 3073, 4609, 6145, 9999, 12289 };
        foreach (int n in lengths)
        {
            for (uint seed = 1; seed <= 2; seed++)
            {
                float[] a = GradingData.Mixed(n, seed + (uint)n), b = GradingData.Mixed(n, seed + 7u + (uint)n);
                var expected = GradingData.Dot(OriginalChunkedDot.Run, a, b);
                var actual = GradingData.Dot(ChunkedDot.Run, a, b);
                string what = "ChunkedDot n=" + n + " seed " + seed;
                GradingJudge.SameBits(expected, actual, what);
                GradingJudge.General(expected, actual, what);
            }
        }
    }

    /// <summary>More partial sums than one block's shared memory holds.</summary>
    [Fact]
    public void DotManyChunks()
    {
        int n = 48 * 2100 + 5;
        float[] a = GradingData.Mixed(n, 21), b = GradingData.Mixed(n, 22);
        var expected = GradingData.Dot(OriginalChunkedDot.Run, a, b);
        var actual = GradingData.Dot(ChunkedDot.Run, a, b);
        GradingJudge.SameBits(expected, actual, "ChunkedDot n=" + n);
        GradingJudge.General(expected, actual, "ChunkedDot n=" + n);
    }

    /// <summary>The routines keep nothing between calls and leave their inputs alone.</summary>
    [Fact]
    public void RoutinesCanBeCalledAgain()
    {
        var dev = new Device();
        int rows = 37, cols = 90, n = 2500;
        int[] weights = GradingData.Codes(rows, cols, 1);
        float[] scales = GradingData.Mixed(rows, 2), x = GradingData.Mixed(cols, 3), a = GradingData.Mixed(n, 4), b = GradingData.Mixed(n, 5);
        var w = dev.Upload(weights);
        var s = dev.Upload(scales);
        var xb = dev.Upload(x);
        var ab = dev.Upload(a);
        var bb = dev.Upload(b);
        var y1 = dev.Alloc(rows);
        var y2 = dev.Alloc(rows);
        var r1 = dev.Alloc(4);
        var r2 = dev.Alloc(4);
        var d1 = dev.Alloc(1);
        var d2 = dev.Alloc(1);
        object key = dev.Lock();
        PackedGemv.Run(dev, w, s, xb, y1, rows, cols);
        RouteTop2.Run(dev, ab, r1, n);
        ChunkedDot.Run(dev, ab, bb, d1, n);
        // Other shapes in between.
        PackedGemv.Run(dev, w, s, xb, y2, 5, 33);
        RouteTop2.Run(dev, bb, r2, 77);
        ChunkedDot.Run(dev, ab, bb, d2, 100);
        PackedGemv.Run(dev, w, s, xb, y2, rows, cols);
        RouteTop2.Run(dev, ab, r2, n);
        ChunkedDot.Run(dev, ab, bb, d2, n);
        dev.Unlock(key);
        Assert.Equal(dev.DownloadI32(y1), dev.DownloadI32(y2));
        Assert.Equal(dev.DownloadI32(r1), dev.DownloadI32(r2));
        Assert.Equal(dev.DownloadI32(d1), dev.DownloadI32(d2));
        Assert.Equal(weights, dev.DownloadI32(w));
        Assert.Equal(GradingData.Bits(scales), dev.DownloadI32(s));
        Assert.Equal(GradingData.Bits(x), dev.DownloadI32(xb));
        Assert.Equal(GradingData.Bits(a), dev.DownloadI32(ab));
        Assert.Equal(GradingData.Bits(b), dev.DownloadI32(bb));
        Assert.Equal(GradingData.Gemv(OriginalPackedGemv.Run, weights, scales, x, rows, cols).Bits, dev.DownloadI32(y1));
        Assert.Equal(GradingData.Route(OriginalRouteTop2.Run, a).Bits, dev.DownloadI32(r1));
        Assert.Equal(GradingData.Dot(OriginalChunkedDot.Run, a, b).Bits, dev.DownloadI32(d1));
    }
}
