using System.Runtime.InteropServices;
using Amql.Inference;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Indexed attention with a KV head's query heads together (block_attention_group_kernel in amql_sparse.cu)
/// against the kernel with a block a query head: the same values to rounding from a cache of f32, FP16 or
/// NVFP4 rows, or of both kinds; and a row's bits the same alone, among up to 8 rows of its sequence, and
/// as one sequence of a batch, which a verified draft relies on.
/// </summary>
[Collection("gpu")]
public class BlockGroupAttentionTests
{
    private const string Lib = "amql_cuda";
    [DllImport(Lib)] private static extern int amqe_create(out IntPtr engine);
    [DllImport(Lib)] private static extern void amqe_destroy(IntPtr engine);
    [DllImport(Lib)] private static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_free(IntPtr ptr);
    [DllImport(Lib)] private static extern int amqe_upload(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_download(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_set_kv_format(IntPtr e, int fmt);
    [DllImport(Lib)] private static extern long amqe_kv_row_bytes(int hkv, int d, int fmt);
    [DllImport(Lib)] private static extern void amqe_set_block_group(int on);
    [DllImport(Lib)] private static extern long amqe_block_attention_part(int rows, int hq, int d, int topK, int ratio);
    [DllImport(Lib)]
    private static extern int amqe_block_attention(IntPtr e, IntPtr q, IntPtr k, IntPtr v, IntPtr kTab, IntPtr vTab, IntPtr gate, IntPtr output,
        IntPtr pos, IntPtr poss, int row0, int rows, int hq, int hkv, int d, float scale, float softcap, IntPtr sel, int topK, int ratio, IntPtr part);

    [Theory]
    [InlineData(16, 2, 256, 900, "nvfp4")]     // eight heads a KV head, over more keys than are listed
    [InlineData(16, 2, 256, 901, "f32")]
    [InlineData(16, 2, 256, 902, "fp16")]
    [InlineData(16, 2, 256, 700, "mixed")]     // the first rows f32, the rest NVFP4
    [InlineData(16, 4, 256, 899, "nvfp4")]     // four
    [InlineData(8, 2, 128, 640, "mixed")]
    [InlineData(8, 1, 128, 903, "nvfp4")]
    [InlineData(8, 1, 128, 0, "nvfp4")]        // the first tokens of all: only the tail, then a block
    [InlineData(16, 2, 256, 3, "f32")]
    public void Grouped_Heads_Match_Heads_Alone(int hq, int hkv, int d, int position, string format)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        const int rows = 8, topK = 96, ratio = 4;
        int keys = position + rows, kvDim = hkv * d;
        var rng = new Random(hq * 31 + d + position);
        Assert.Equal(0, amqe_create(out var e));
        var held = new List<IntPtr>();
        IntPtr Dev<T>(T[] data) where T : unmanaged
        {
            nuint bytes = (nuint)(data.Length * Marshal.SizeOf<T>());
            Assert.Equal(0, amqe_alloc(out var p, bytes));
            held.Add(p);
            var h = GCHandle.Alloc(data, GCHandleType.Pinned);
            Assert.Equal(0, amqe_upload(e, p, h.AddrOfPinnedObject(), bytes));
            h.Free();
            return p;
        }
        float[] Randoms(int n, double by = 1) => Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * by)).ToArray();
        try
        {
            Assert.Equal(0, amqe_set_kv_format(e, format == "f32" ? 0 : 1));
            int plain = format switch { "nvfp4" => 0, "mixed" => position / 2, _ => keys };
            byte[] Cache()
            {
                var plainRows = format == "fp16"
                    ? MemoryMarshal.AsBytes(Randoms(plain * kvDim).Select(f => (Half)f).ToArray().AsSpan()).ToArray()
                    : MemoryMarshal.AsBytes(Randoms(plain * kvDim).AsSpan()).ToArray();
                if (plain == keys)
                {
                    return plainRows;
                }
                int row = (int)amqe_kv_row_bytes(hkv, d, 1), head = (kvDim / 2 + kvDim / 16 + 3) & ~3;
                var coded = new byte[(keys - plain) * row];
                rng.NextBytes(coded);
                for (int r = 0; r < keys - plain; r++)
                {
                    for (int b = 0; b < kvDim / 16; b++)
                    {
                        coded[r * row + kvDim / 2 + b] = (byte)rng.Next(0x20, 0x38);
                    }
                    MemoryMarshal.AsBytes(Randoms(hkv, 0.5).AsSpan()).CopyTo(coded.AsSpan(r * row + head));
                }
                return [.. plainRows, .. coded];
            }
            IntPtr k = Dev(Cache()), v = Dev(Cache()), q = Dev(Randoms(rows * hq * d)), gate = Dev(Randoms(rows * hq * d, 4));
            int exact = format switch { "nvfp4" or "f32" => 0, "fp16" => plain | 1 << 30, _ => plain };
            var sel = new int[rows * topK];
            Array.Fill(sel, -1);
            for (int r = 0; r < rows; r++)
            {
                int nb = (position + r + 1) / ratio;
                var chosen = Enumerable.Range(0, nb).OrderBy(_ => rng.Next()).Take(topK).Order().ToArray();
                chosen.CopyTo(sel, r * topK);
            }
            IntPtr list = Dev(sel), pos = Dev(new[] { position, exact, 0, 0 });
            IntPtr part = Dev(new byte[amqe_block_attention_part(rows, hq, d, topK, ratio) * 4]), output = Dev(new float[rows * hq * d]);
            nint wide = hq * d * 4;
            float[] Read(int n)
            {
                var a = new float[n * hq * d];
                var h = GCHandle.Alloc(a, GCHandleType.Pinned);
                Assert.Equal(0, amqe_download(e, h.AddrOfPinnedObject(), output, (nuint)(a.Length * 4)));
                h.Free();
                return a;
            }
            foreach (float softcap in new[] { 0f, 2f })
            {
                float[] Run(int from, int n)
                {
                    Assert.Equal(0, amqe_block_attention(e, q + from * wide, k, v, IntPtr.Zero, IntPtr.Zero, gate + from * wide, output, pos, IntPtr.Zero,
                        from, n, hq, hkv, d, 1f / MathF.Sqrt(d), softcap, list + from * topK * 4, topK, ratio, part));
                    return Read(n);
                }
                amqe_set_block_group(0);
                var alone = Run(0, rows);
                amqe_set_block_group(1);
                var grouped = Run(0, rows);
                double most = alone.Max(MathF.Abs);
                Assert.True(most > 1e-3);
                for (int i = 0; i < alone.Length; i++)
                {
                    Assert.True(Math.Abs(alone[i] - grouped[i]) <= 3e-6 * most, $"value {i}: {alone[i]} then {grouped[i]}, of at most {most}");
                }
                for (int r = 0; r < rows; r++)
                {
                    Assert.Equal(grouped[(r * hq * d)..((r + 1) * hq * d)], Run(r, 1));
                }
                Assert.Equal(grouped[(2 * hq * d)..(7 * hq * d)], Run(2, 5));

                // Each row as a sequence of its own, at its own position.
                IntPtr ks = Dev(Enumerable.Repeat(k, rows).ToArray()), vs = Dev(Enumerable.Repeat(v, rows).ToArray());
                IntPtr at = Dev(Enumerable.Range(0, rows).Select(r => Dev(new[] { position + r, exact, 0, 0 })).ToArray());
                Assert.Equal(0, amqe_block_attention(e, q, IntPtr.Zero, IntPtr.Zero, ks, vs, gate, output, IntPtr.Zero, at,
                    0, rows, hq, hkv, d, 1f / MathF.Sqrt(d), softcap, list, topK, ratio, part));
                Assert.Equal(grouped, Read(rows));
            }
        }
        finally
        {
            amqe_set_block_group(-1);
            held.ForEach(p => amqe_free(p));
            amqe_destroy(e);
        }
    }
}
