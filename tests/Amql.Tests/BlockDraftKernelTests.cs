using System.Runtime.InteropServices;
using Amql.Inference;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The block drafter's kernels against host references: the two-tap convolution whose taps
/// each row adds to (written, then added to a residual), the best k of each row (ties to the
/// lower index), the path through each row's candidates scored with the pair table, and the
/// strided row copy the taps go through. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public class BlockDraftKernelTests
{
    private const string Lib = "amql_cuda";
    [DllImport(Lib)] private static extern int amqe_create(out IntPtr engine);
    [DllImport(Lib)] private static extern void amqe_destroy(IntPtr engine);
    [DllImport(Lib)] private static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_free(IntPtr ptr);
    [DllImport(Lib)] private static extern int amqe_upload(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_download(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_sync(IntPtr e);

    [DllImport(Lib)]
    private static extern int amqe_dyn_conv2(IntPtr e, IntPtr x, int ldx, IntPtr output, int ldo, int rows, int channels,
        IntPtr baseTaps, IntPtr dyn, int ldDyn, int group, int block, int accumulate);

    [DllImport(Lib)] private static extern long amqe_row_topk_scratch(int rows, int k);

    [DllImport(Lib)]
    private static extern int amqe_row_topk(IntPtr e, IntPtr x, long ldx, int rows, int n, int k, IntPtr outV, IntPtr outI, int ldo, IntPtr scratch);

    [DllImport(Lib)]
    private static extern int amqe_candidate_walk(IntPtr e, IntPtr vals, IntPtr ids, int ld, int k, IntPtr h, int rank,
        IntPtr pred, IntPtr succ, IntPtr anchor, int rows, IntPtr outIds, IntPtr outShares);

    [DllImport(Lib)]
    private static extern int amqe_copy_rows(IntPtr e, IntPtr dst, nuint dpitch, IntPtr src, nuint spitch, nuint width, int rows);

    private sealed class Device : IDisposable
    {
        public readonly IntPtr E;
        private readonly List<IntPtr> _owned = new();

        public Device()
        {
            Assert.Equal(0, amqe_create(out E));
        }

        public IntPtr Up<T>(T[] data) where T : unmanaged
        {
            nuint bytes = (nuint)Math.Max(16, data.LongLength * Marshal.SizeOf<T>());
            Assert.Equal(0, amqe_alloc(out IntPtr p, bytes));
            _owned.Add(p);
            var h = GCHandle.Alloc(data, GCHandleType.Pinned);
            try
            {
                Assert.Equal(0, amqe_upload(E, p, h.AddrOfPinnedObject(), (nuint)(data.LongLength * Marshal.SizeOf<T>())));
            }
            finally
            {
                h.Free();
            }
            return p;
        }

        public T[] Down<T>(IntPtr p, long count) where T : unmanaged
        {
            var data = new T[count];
            var h = GCHandle.Alloc(data, GCHandleType.Pinned);
            try
            {
                Assert.Equal(0, amqe_download(E, h.AddrOfPinnedObject(), p, (nuint)(count * Marshal.SizeOf<T>())));
            }
            finally
            {
                h.Free();
            }
            return data;
        }

        public void Dispose()
        {
            foreach (var p in _owned)
            {
                amqe_free(p);
            }
            amqe_destroy(E);
        }
    }

    private static float[] Randoms(Random rng, long n, double scale = 1) =>
        Enumerable.Range(0, (int)n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * scale)).ToArray();

    [Theory]
    [InlineData(8, 8, 256, 16)]
    [InlineData(16, 8, 128, 16)]
    [InlineData(5, 5, 64, 8)]
    public void The_Convolution_Matches_Its_Reference(int rows, int block, int channels, int group)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        var rng = new Random(rows * 7 + channels);
        int groups = channels / group, ldDyn = 4 * groups;
        var x = Randoms(rng, rows * channels);
        var baseTaps = Randoms(rng, 2 * channels);
        var dyn = Randoms(rng, rows * ldDyn, 0.5);
        var residual = Randoms(rng, rows * channels);
        using var d = new Device();
        IntPtr dx = d.Up(x), db = d.Up(baseTaps), dd = d.Up(dyn), dOut = d.Up(new float[rows * channels]), dRes = d.Up(residual);
        Assert.Equal(0, amqe_dyn_conv2(d.E, dx, channels, dOut, channels, rows, channels, db, dd, ldDyn, group, block, 0));
        Assert.Equal(0, amqe_dyn_conv2(d.E, dx, channels, dRes, channels, rows, channels, db, dd, ldDyn, group, block, 1));
        var written = d.Down<float>(dOut, rows * channels);
        var added = d.Down<float>(dRes, rows * channels);
        for (int t = 0; t < rows; t++)
        {
            for (int c = 0; c < channels; c++)
            {
                float v = (baseTaps[c] + dyn[t * ldDyn + c / group]) * x[t * channels + c];
                if (t % block != 0)
                {
                    v += (baseTaps[channels + c] + dyn[t * ldDyn + groups + c / group]) * x[(t - 1) * channels + c];
                }
                // The device fuses multiply-adds: a few units in the last place apart.
                Assert.True(MathF.Abs(v - written[t * channels + c]) <= 1e-5f * (1 + MathF.Abs(v)), $"row {t}, channel {c}");
                float sum = residual[t * channels + c] + v;
                Assert.True(MathF.Abs(sum - added[t * channels + c]) <= 1e-5f * (1 + MathF.Abs(sum)), $"row {t}, channel {c}");
            }
        }
    }

    [Theory]
    [InlineData(7, 248320, 16)]
    [InlineData(3, 1000, 16)]
    [InlineData(2, 70, 5)]
    public void The_Best_Of_Each_Row_Are_Found_In_Order(int rows, int n, int k)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        var rng = new Random(n + rows);
        // Coarse values so ties happen: a tie goes to the lower index.
        var x = Enumerable.Range(0, rows * n).Select(_ => (float)rng.Next(-2000, 2000) / 64f).ToArray();
        using var d = new Device();
        IntPtr dx = d.Up(x), dv = d.Up(new float[rows * k]), di = d.Up(new int[rows * k]);
        IntPtr scratch = d.Up(new float[amqe_row_topk_scratch(rows, k)]);
        Assert.Equal(0, amqe_row_topk(d.E, dx, n, rows, n, k, dv, di, k, scratch));
        var vals = d.Down<float>(dv, rows * k);
        var ids = d.Down<int>(di, rows * k);
        for (int r = 0; r < rows; r++)
        {
            var expect = Enumerable.Range(0, n).OrderByDescending(i => x[(long)r * n + i]).ThenBy(i => i).Take(k).ToArray();
            for (int j = 0; j < k; j++)
            {
                Assert.Equal(expect[j], ids[r * k + j]);
                Assert.Equal(x[(long)r * n + expect[j]], vals[r * k + j]);
            }
        }
    }

    [Fact]
    public void The_Path_Follows_The_Pair_Table()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        const int rows = 7, k = 16, rank = 256, vocab = 4096, anchor = 17;
        var rng = new Random(5);
        var ids = new int[rows * k];
        var vals = new float[rows * k];
        for (int j = 0; j < rows; j++)
        {
            var picked = Enumerable.Range(0, vocab).OrderBy(_ => rng.Next()).Take(k).ToArray();
            float top = 5f;
            for (int c = 0; c < k; c++)
            {
                ids[j * k + c] = picked[c];
                vals[j * k + c] = top -= (float)rng.NextDouble() * 0.3f;   // descending, as the top-k gives them
            }
        }
        var h = Randoms(rng, rows * rank, 0.3);
        // BF16 tables: the values the kernel reads are the rounded ones.
        ushort[] Bf16(float[] f) => f.Select(v => (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16)).ToArray();
        float Widen(ushort b) => BitConverter.UInt32BitsToSingle((uint)b << 16);
        var pred = Bf16(Randoms(rng, (long)vocab * rank, 0.5));
        var succ = Bf16(Randoms(rng, (long)vocab * rank, 0.5));
        using var d = new Device();
        IntPtr dv = d.Up(vals), di = d.Up(ids), dh = d.Up(h), dp = d.Up(pred), ds = d.Up(succ), da = d.Up(new[] { anchor });
        IntPtr dOut = d.Up(new int[rows]), dShare = d.Up(new float[rows]);
        Assert.Equal(0, amqe_candidate_walk(d.E, dv, di, k, k, dh, rank, dp, ds, da, rows, dOut, dShare));
        var got = d.Down<int>(dOut, rows);
        var shares = d.Down<float>(dShare, rows);
        int prev = anchor;
        int changed = 0;
        for (int j = 0; j < rows; j++)
        {
            var score = new double[k];
            for (int c = 0; c < k; c++)
            {
                double v = 0;
                for (int r = 0; r < rank; r++)
                {
                    v += (double)Widen(pred[(long)prev * rank + r]) * h[j * rank + r] * Widen(succ[(long)ids[j * k + c] * rank + r]);
                }
                score[c] = vals[j * k + c] + v;
            }
            int best = 0;
            for (int c = 1; c < k; c++)
            {
                if (score[c] > score[best])
                {
                    best = c;
                }
            }
            changed += best != 0 ? 1 : 0;
            Assert.Equal(ids[j * k + best], got[j]);
            double z = score.Sum(s => Math.Exp(s - score[best]));
            Assert.Equal(1 / z, shares[j], 3);
            prev = got[j];
        }
        Assert.True(changed > 0, "the pair table never changed a pick: the test does not test it");
    }

    [Fact]
    public void Rows_Copy_Between_Strides()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        const int rows = 9, src = 40, dst = 100, width = 24, at = 30;
        var x = Randoms(new Random(1), rows * src);
        using var d = new Device();
        IntPtr dx = d.Up(x), dy = d.Up(new float[rows * dst]);
        Assert.Equal(0, amqe_copy_rows(d.E, dy + at * 4, dst * 4, dx + 4 * 4, src * 4, width * 4, rows));
        Assert.Equal(0, amqe_sync(d.E));
        var y = d.Down<float>(dy, rows * dst);
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < dst; c++)
            {
                float expect = c >= at && c < at + width ? x[r * src + 4 + c - at] : 0f;
                Assert.Equal(expect, y[r * dst + c]);
            }
        }
    }
}
