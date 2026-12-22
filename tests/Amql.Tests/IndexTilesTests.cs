using System.Runtime.InteropServices;
using Amql.Inference;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// A prompt chunk's block scores in tiles on the tensor cores against the f32 GEMM a head
/// (amqe_index_select_rows with amqe_index_tiles on and off): the sums, and the lists chosen from them.
/// Skips without CUDA.
/// </summary>
[Collection("gpu")]
public class IndexTilesTests(ITestOutputHelper output)
{
    private const string Lib = "amql_cuda";
    [DllImport(Lib)] private static extern int amqe_create(out IntPtr engine);
    [DllImport(Lib)] private static extern void amqe_destroy(IntPtr engine);
    [DllImport(Lib)] private static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_free(IntPtr ptr);
    [DllImport(Lib)] private static extern int amqe_upload(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_download(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_index_tiles(int on);
    [DllImport(Lib)]
    private static extern int amqe_index_select_rows(IntPtr e, IntPtr q, int heads, int d, IntPtr blocks,
        IntPtr pos, int pos0, int row0, int rows, int ratio, int topK, float scale,
        IntPtr scores, long ldScores, IntPtr sel, IntPtr tmp, long tmpFloats);

    [Theory]
    [InlineData(4, 128, 4, 512, 20001, 1024)]   // the real shape
    [InlineData(4, 128, 4, 512, 1500, 1024)]    // a chunk that crosses the budget
    [InlineData(2, 8, 4, 16, 900, 77)]          // the fixtures' shape
    [InlineData(8, 40, 8, 32, 5003, 300)]       // a width no stage divides
    public void Tiled_Scores_Match_The_Gemm(int heads, int d, int ratio, int topK, int pos0, int rows)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        var rng = new Random(heads * d + pos0);
        float[] Random(long n)
        {
            var a = new float[n];
            for (long i = 0; i < n; i++) { a[i] = (float)(rng.NextDouble() * 4 - 2); }
            return a;
        }
        int blocks = (pos0 + rows) / ratio;
        Assert.Equal(0, amqe_create(out IntPtr engine));
        var owned = new List<IntPtr>();
        IntPtr Alloc(long bytes)
        {
            Assert.Equal(0, amqe_alloc(out IntPtr p, (nuint)bytes));
            owned.Add(p);
            return p;
        }
        void Copy(Array host, IntPtr device, bool toDevice)
        {
            var pin = GCHandle.Alloc(host, GCHandleType.Pinned);
            try
            {
                nuint bytes = (nuint)Buffer.ByteLength(host);
                Assert.Equal(0, toDevice ? amqe_upload(engine, device, pin.AddrOfPinnedObject(), bytes) : amqe_download(engine, pin.AddrOfPinnedObject(), device, bytes));
            }
            finally
            {
                pin.Free();
            }
        }
        IntPtr Up(Array host)
        {
            IntPtr p = Alloc(Buffer.ByteLength(host));
            Copy(host, p, true);
            return p;
        }
        int was = amqe_index_tiles(-1);
        try
        {
            IntPtr q = Up(Random((long)rows * heads * d)), keys = Up(Random((long)blocks * d)), pos = Up(new[] { pos0, 0, 0, 0 });
            long tmpFloats = (long)rows * heads * blocks + 64;
            IntPtr scores = Alloc(4L * rows * blocks), sel = Alloc(4L * rows * topK), tmp = Alloc(4 * tmpFloats);
            (float[] Scores, int[] Sel) Run(int on)
            {
                amqe_index_tiles(on);
                Copy(new float[(long)rows * blocks], scores, true);
                Assert.Equal(0, amqe_index_select_rows(engine, q, heads, d, keys, pos, pos0, 0, rows, ratio, topK, 1f / MathF.Sqrt(d),
                    scores, blocks, sel, tmp, tmpFloats));
                var s = new float[(long)rows * blocks];
                var l = new int[rows * topK];
                Copy(s, scores, false);
                Copy(l, sel, false);
                return (s, l);
            }
            var gemm = Run(0);
            var tiled = Run(1);
            double error = 0, energy = 0;
            long off = 0, listed = 0;
            for (int r = 0; r < rows; r++)
            {
                int nb = (pos0 + r + 1) / ratio;
                for (int j = 0; j < nb; j++)
                {
                    double e = (double)tiled.Scores[(long)r * blocks + j] - gemm.Scores[(long)r * blocks + j];
                    error += e * e;
                    energy += (double)gemm.Scores[(long)r * blocks + j] * gemm.Scores[(long)r * blocks + j];
                }
                var a = gemm.Sel.AsSpan(r * topK, topK).ToArray();
                listed += a.Count(b => b >= 0);
                off += a.Except(tiled.Sel.AsSpan(r * topK, topK).ToArray()).Count();
            }
            output.WriteLine($"relative error {Math.Sqrt(error / energy):E2}, blocks listed otherwise {off} of {listed}");
            Assert.True(energy > 0);
            Assert.True(Math.Sqrt(error / energy) < 1e-3, $"relative error {Math.Sqrt(error / energy):E2}");
            Assert.True(off <= listed / 200, $"{off} of {listed} blocks differ");
        }
        finally
        {
            amqe_index_tiles(was);
            foreach (var p in owned) { amqe_free(p); }
            amqe_destroy(engine);
        }
    }
}
