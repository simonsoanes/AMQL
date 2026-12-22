using System.Runtime.InteropServices;
using Amql.Inference;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Block-sparse prompt attention in 16-row tiles on the tensor cores (amqe_block_rows_tiled) against each row
/// over its own listed keys in f32 (amqe_block_rows_listed): random queries and caches of each form, lists that
/// overlap between neighbouring rows as an indexer's do, rows short of a tile and of a list. Skips without CUDA.
/// </summary>
[Collection("gpu")]
public class BlockTiledTests(ITestOutputHelper output)
{
    private const string Lib = "amql_cuda";
    [DllImport(Lib)] private static extern int amqe_create(out IntPtr engine);
    [DllImport(Lib)] private static extern void amqe_destroy(IntPtr engine);
    [DllImport(Lib)] private static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_free(IntPtr ptr);
    [DllImport(Lib)] private static extern int amqe_upload(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_download(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_set_kv_format(IntPtr e, int fmt);
    private delegate int Attend(IntPtr e, IntPtr q, IntPtr k, IntPtr v, IntPtr gate, IntPtr output, int pos0, int rows,
        int hq, int hkv, int d, float scale, float softcap, int exact, IntPtr sel, int topK, int ratio);
    [DllImport(Lib)]
    private static extern int amqe_block_rows_listed(IntPtr e, IntPtr q, IntPtr k, IntPtr v, IntPtr gate, IntPtr output, int pos0, int rows,
        int hq, int hkv, int d, float scale, float softcap, int exact, IntPtr sel, int topK, int ratio);
    [DllImport(Lib)]
    private static extern int amqe_block_rows_tiled(IntPtr e, IntPtr q, IntPtr k, IntPtr v, IntPtr gate, IntPtr output, int pos0, int rows,
        int hq, int hkv, int d, float scale, float softcap, int exact, IntPtr sel, int topK, int ratio);

    [Theory]
    [InlineData("nvfp4", 256, 16, 2, 4, 512, 20000, 1024)]   // the real shape, a long context
    [InlineData("nvfp4", 256, 16, 2, 4, 512, 0, 1024)]       // from the start: every row keeps every block, tails of 1 to 3
    [InlineData("nvfp4", 256, 16, 2, 4, 512, 1501, 203)]     // rows short of a tile, a chunk starting inside a block
    [InlineData("exact", 256, 16, 2, 4, 64, 900, 300)]       // NVFP4 after rows kept in f32
    [InlineData("half", 256, 16, 2, 4, 64, 900, 300)]        // and after rows kept in FP16
    [InlineData("f32", 128, 12, 4, 8, 32, 3000, 100)]        // three query heads a KV head
    [InlineData("nvfp4", 64, 4, 4, 32, 8, 5000, 65)]         // one, and a block a stage
    [InlineData("nvfp4", 128, 8, 1, 1, 40, 700, 130)]        // blocks of one key
    public void Tiles_Match_Each_Rows_Own_Keys(string form, int d, int hq, int hkv, int ratio, int topK, int pos0, int rows)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        var rng = new Random(d + pos0 + ratio);
        int keys = pos0 + rows, kvDim = hkv * d;
        float R(double s) => (float)((rng.NextDouble() * 2 - 1) * s);
        float[] Random(long n, double s)
        {
            var a = new float[n];
            for (long i = 0; i < n; i++) { a[i] = R(s); }
            return a;
        }
        bool fp4 = form != "f32";
        int kept = form is "exact" or "half" ? 700 : 0, exact = kept | (form == "half" ? 1 << 30 : 0);
        byte[] Cache()
        {
            var bytes = new MemoryStream();
            void Floats(int n, bool half)
            {
                for (int i = 0; i < n; i++)
                {
                    float v = R(1.5);
                    bytes.Write(half ? BitConverter.GetBytes((Half)v) : BitConverter.GetBytes(v));
                }
            }
            if (!fp4)
            {
                Floats(keys * kvDim, false);
                return bytes.ToArray();
            }
            Floats(kept * kvDim, form == "half");
            int head = (kvDim / 2 + kvDim / 16 + 3) & ~3, rowBytes = (head + 4 * hkv + 15) & ~15;
            var row = new byte[rowBytes];
            for (int r = kept; r < keys; r++)
            {
                rng.NextBytes(row.AsSpan(0, kvDim / 2));
                for (int b = 0; b < kvDim / 16; b++) { row[kvDim / 2 + b] = (byte)rng.Next(0x28, 0x40); }   // e4m3, 1/4 to 2
                for (int h = 0; h < hkv; h++) { BitConverter.TryWriteBytes(row.AsSpan(head + 4 * h), 0.3f + 0.1f * h); }
                bytes.Write(row);
            }
            return bytes.ToArray();
        }
        // Lists: every block while they fit, else a shared set the rows drift away from.
        var sel = new int[rows * topK];
        Array.Fill(sel, -1);
        var listed = new SortedSet<int>();
        for (int r = 0; r < rows; r++)
        {
            int nb = (pos0 + r + 1) / ratio;
            if (nb <= topK)
            {
                for (int b = 0; b < nb; b++) { sel[r * topK + b] = b; }
                continue;
            }
            for (int n = 0; n < topK / 16; n++) { if (listed.Count > 0) { listed.Remove(listed.ElementAt(rng.Next(listed.Count))); } }
            while (listed.Count < topK) { listed.Add(rng.Next(nb)); }
            listed.CopyTo(sel, r * topK);
        }

        Assert.Equal(0, amqe_create(out IntPtr engine));
        var owned = new List<IntPtr>();
        IntPtr Alloc(long bytes)
        {
            Assert.Equal(0, amqe_alloc(out IntPtr p, (nuint)bytes));
            owned.Add(p);
            return p;
        }
        IntPtr Up(Array host)
        {
            IntPtr p = Alloc(Buffer.ByteLength(host));
            var pin = GCHandle.Alloc(host, GCHandleType.Pinned);
            try { Assert.Equal(0, amqe_upload(engine, p, pin.AddrOfPinnedObject(), (nuint)Buffer.ByteLength(host))); }
            finally { pin.Free(); }
            return p;
        }
        try
        {
            Assert.Equal(0, amqe_set_kv_format(engine, fp4 ? 1 : 0));
            int width = hq * d;
            IntPtr q = Up(Random((long)rows * width, 2)), gate = Up(Random((long)rows * width, 3)), k = Up(Cache()), v = Up(Cache()), dSel = Up(sel);
            float[] Run(Attend attend)
            {
                IntPtr dst = Alloc(4L * rows * width);
                Assert.Equal(0, attend(engine, q, k, v, gate, dst, pos0, rows, hq, hkv, d, 1f / MathF.Sqrt(d), 0f, exact, dSel, topK, ratio));
                var got = new float[rows * width];
                var pin = GCHandle.Alloc(got, GCHandleType.Pinned);
                try { Assert.Equal(0, amqe_download(engine, pin.AddrOfPinnedObject(), dst, (nuint)(4L * got.Length))); }
                finally { pin.Free(); }
                return got;
            }
            var own = Run(amqe_block_rows_listed);
            var tiled = Run(amqe_block_rows_tiled);
            double worst = 0, energy = 0, error = 0;
            for (int i = 0; i < own.Length; i++)
            {
                Assert.True(float.IsFinite(tiled[i]), $"value {i} is {tiled[i]}");
                double e = (double)tiled[i] - own[i];
                worst = Math.Max(worst, Math.Abs(e));
                energy += (double)own[i] * own[i];
                error += e * e;
            }
            output.WriteLine($"{form} d {d} ratio {ratio} at {pos0}: relative error {Math.Sqrt(error / energy):E2}, worst {worst:E2}");
            Assert.True(energy > 0);
            Assert.True(Math.Sqrt(error / energy) < 2e-3 && worst < 5e-3, $"relative error {Math.Sqrt(error / energy):E2}, worst {worst:E2}");
        }
        finally
        {
            foreach (var p in owned) { amqe_free(p); }
            amqe_destroy(engine);
        }
    }
}
