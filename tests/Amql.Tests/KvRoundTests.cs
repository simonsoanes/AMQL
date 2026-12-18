using System.Runtime.InteropServices;
using Amql.Train;

namespace Amql.Tests;

/// <summary>
/// Training's KV rounding (<see cref="KvRound"/>, <see cref="IBackend.KvRound"/>) against the
/// engine's cache: the engine's attention prep writes keys and values into a cache of each format
/// (f32, FP16 rows, NVFP4 rows), the test decodes the bytes, and they must be the managed
/// rounding exactly. Then the device rounding against the managed, and the straight-through
/// gradient. The engine tests need a GPU and the native library; without them they return.
/// </summary>
public class KvRoundTests
{
    private const string Lib = "amql_cuda";
    [DllImport(Lib)] private static extern int amqe_create(out IntPtr engine);
    [DllImport(Lib)] private static extern void amqe_destroy(IntPtr engine);
    [DllImport(Lib)] private static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_free(IntPtr ptr);
    [DllImport(Lib)] private static extern int amqe_upload(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_download(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_sync(IntPtr e);
    [DllImport(Lib)] private static extern int amqe_set_kv_format(IntPtr e, int fmt);
    [DllImport(Lib)] private static extern long amqe_kv_row_bytes(int hkv, int d, int fmt);
    [DllImport(Lib)]
    private static extern int amqe_attn_prep(IntPtr e, IntPtr qkv, int ldqkv, int rows, int hq, int hkv, int d, int gated,
        IntPtr q, IntPtr gate, IntPtr kCache, IntPtr vCache, IntPtr pos,
        IntPtr qNormW, float qNormOff, float qNormEps,
        IntPtr kNormW, float kNormOff, float kNormEps,
        IntPtr invFreq, int pairs, double ropeScale, int interleaved, int rope, float vNormEps);

    private const int Rows = 8, Heads = 2, HeadDim = 32, KvDim = Heads * HeadDim;

    /// <summary>Second blocks' E4M3 arguments (their |max| / 6 under a head scale of exactly 1): exact
    /// ties to an even code below and above, a subnormal, a subnormal tie, the subnormal-to-normal
    /// tie, the tie with zero, below zero's half, and the tie with the largest finite code.</summary>
    private static readonly float[] ScaleCases =
        [1.0625f, 1.1875f, 1f / 256, 1.5f / 512, 7.5f / 512, 1f / 1024, 0.4f / 1024, 432f];

    /// <summary>Keys and values over a wide range: ordinary rows, a head with one large value, an
    /// all-zero block, an all-zero head, values on E2M1's rounding thresholds, FP16's overflow and
    /// subnormals, and (rows 6 and 7) heads whose scale is exactly 1 (a 2688, 448·6, in the first
    /// block) and whose second block's scale is one of <see cref="ScaleCases"/>. With
    /// <paramref name="nan"/> a NaN among finite values, and with <paramref name="infinite"/> infinite
    /// heads, whose scale is ∞: training stores zeros for them, where the engine's reader gets
    /// 0·∞ = NaN, so only training's two backends are compared on them.</summary>
    private static float[] Values(int seed, bool nan = false, bool infinite = false)
    {
        var r = new Random(seed);
        var x = new float[Rows * 2 * KvDim];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (float)((r.NextDouble() * 2 - 1) * Math.Pow(10, r.NextDouble() * 3 - 1.5));
        }
        int At(int row, int kv, int head, int c) => row * 2 * KvDim + kv * KvDim + head * HeadDim + c;
        x[At(1, 0, 0, 3)] = 5000f;                                   // one large value: tiny block scales elsewhere
        for (int c = 0; c < 16; c++) x[At(2, 1, 1, c)] = 0f;          // a zero block
        for (int c = 0; c < HeadDim; c++) x[At(3, 0, 1, c)] = 0f;    // a zero head
        // A head whose max makes the block scale 1 (so x is its own E2M1 argument): the thresholds.
        float[] edges = [0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5f, -0.25f, -0.75f, -1.25f, -1.75f, -2.5f, -3.5f, -5f, 6f, -6f];
        for (int c = 0; c < 16; c++) x[At(4, 1, 0, c)] = edges[c];
        for (int c = 16; c < HeadDim; c++) x[At(4, 1, 0, c)] = edges[c - 16] * 0.999f;
        x[At(5, 0, 0, 0)] = 70000f;                                  // past FP16's largest
        x[At(5, 0, 0, 1)] = 3e-6f;                                   // an FP16 subnormal
        for (int i = 0; i < ScaleCases.Length; i++)
        {
            int row = 6 + i / 4, kv = i / 2 % 2, head = i % 2;
            float am = 6f * ScaleCases[i];
            for (int c = 0; c < 16; c++) x[At(row, kv, head, c)] = c == 0 ? 2688f : (float)(r.NextDouble() * 2 - 1);
            for (int c = 16; c < 32; c++) x[At(row, kv, head, c)] = c == 20 ? -am : am * (float)(r.NextDouble() * 2 - 1);
        }
        if (nan)
        {
            x[At(0, 0, 1, 5)] = float.NaN;                            // a NaN among finite values
        }
        if (infinite)
        {
            x[At(0, 1, 0, 7)] = float.PositiveInfinity;
            x[At(2, 0, 0, 20)] = float.NegativeInfinity;
        }
        return x;
    }

    [Theory]
    [InlineData(KvRounding.F32)]
    [InlineData(KvRounding.Fp16)]
    [InlineData(KvRounding.Nvfp4)]
    public void Managed_Rounding_Is_The_Engines_Cache(KvRounding format)
    {
        IntPtr e;
        try
        {
            if (amqe_create(out e) != 0)
            {
                return;   // no device
            }
        }
        catch (DllNotFoundException)
        {
            return;
        }
        catch (EntryPointNotFoundException)
        {
            return;
        }
        var buffers = new List<IntPtr>();
        IntPtr Alloc(long bytes)
        {
            Assert.Equal(0, amqe_alloc(out var p, (nuint)bytes));
            buffers.Add(p);
            return p;
        }
        try
        {
            var qkv = Values(3, nan: format == KvRounding.Nvfp4);
            bool fp4 = format != KvRounding.F32;
            Assert.Equal(0, amqe_set_kv_format(e, fp4 ? 1 : 0));
            long row = format switch
            {
                KvRounding.F32 => 4L * KvDim,
                KvRounding.Fp16 => 2L * KvDim,
                _ => amqe_kv_row_bytes(Heads, HeadDim, 1),
            };
            var dQkv = Alloc(qkv.Length * 4L);
            var kCache = Alloc(row * Rows);
            var vCache = Alloc(row * Rows);
            var pos = Alloc(16);
            Upload(e, dQkv, qkv);
            // Position 0; FP16 is every row exact at FP16 (bit 30), NVFP4 no exact rows.
            Upload(e, pos, new[] { 0, format == KvRounding.Fp16 ? (1 << 30) - 1 | 1 << 30 : 0, 0, 0 });
            Assert.Equal(0, amqe_attn_prep(e, dQkv, 2 * KvDim, Rows, 0, Heads, HeadDim, 0, IntPtr.Zero, IntPtr.Zero,
                kCache, vCache, pos, IntPtr.Zero, 0f, 0f, IntPtr.Zero, 0f, 0f, IntPtr.Zero, 0, 1.0, 0, 0, 0f));
            Assert.Equal(0, amqe_sync(e));
            var kBytes = Download(e, kCache, row * Rows);
            var vBytes = Download(e, vCache, row * Rows);

            var want = new float[HeadDim];
            for (int r = 0; r < Rows; r++)
            {
                for (int kv = 0; kv < 2; kv++)
                {
                    var bytes = (kv == 0 ? kBytes : vBytes).AsSpan((int)(r * row), (int)row);
                    for (int h = 0; h < Heads; h++)
                    {
                        KvRound.Head(format, qkv.AsSpan(r * 2 * KvDim + kv * KvDim + h * HeadDim, HeadDim), want);
                        for (int c = 0; c < HeadDim; c++)
                        {
                            float got = Decode(format, bytes, h, h * HeadDim + c);
                            Assert.True(BitConverter.SingleToInt32Bits(got) == BitConverter.SingleToInt32Bits(want[c]) || got == want[c],
                                $"{format} row {r} {(kv == 0 ? "key" : "value")} head {h} [{c}] of {qkv[r * 2 * KvDim + kv * KvDim + h * HeadDim + c]}: engine {got}, managed {want[c]}");
                        }
                    }
                }
            }
        }
        finally
        {
            foreach (var p in buffers)
            {
                amqe_free(p);
            }
            amqe_destroy(e);
        }
    }

    /// <summary>One cached value as the engine's readers decode it (kv_load_mixed, kv4_load).</summary>
    private static float Decode(KvRounding format, ReadOnlySpan<byte> row, int head, int col)
    {
        switch (format)
        {
            case KvRounding.F32:
                return BitConverter.ToSingle(row[(col * 4)..]);
            case KvRounding.Fp16:
                return (float)BitConverter.ToHalf(row[(col * 2)..]);
        }
        int headOff = ((KvDim / 2 + KvDim / 16) + 3) & ~3;
        float s = Amql.Safetensors.BitPattern.DecodeF8E4M3(row[KvDim / 2 + (col >> 4)]) * BitConverter.ToSingle(row[(headOff + 4 * head)..]);
        int code = (row[col >> 1] >> (col % 2 == 0 ? 0 : 4)) & 0xF;
        int m = code & 7;
        float v = m < 4 ? 0.5f * m : m == 4 ? 2f : m == 5 ? 3f : m == 6 ? 4f : 6f;
        return ((code & 8) != 0 ? -v : v) * s;
    }

    [Theory]
    [InlineData(KvRounding.Fp16)]
    [InlineData(KvRounding.Nvfp4)]
    public void Cuda_Matches_Managed(KvRounding format)
    {
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;
        }
        using var cpu = new CpuBackend(threads: 2);
        var x = Values(9, nan: format == KvRounding.Nvfp4, infinite: format == KvRounding.Nvfp4);
        float[] Round(IBackend b)
        {
            var tx = b.Alloc(Rows * 2, KvDim);
            var ty = b.Alloc(Rows * 2, KvDim);
            b.Upload(tx, x);
            b.KvRound(format, Heads, HeadDim, tx, ty);
            return ty.ToArray();
        }
        var c = Round(cpu);
        var g = Round(gpu);
        for (int i = 0; i < c.Length; i++)
        {
            Assert.True(BitConverter.SingleToInt32Bits(c[i]) == BitConverter.SingleToInt32Bits(g[i]) || c[i] == g[i],
                $"{format} [{i}] of {x[i]}: CPU {c[i]}, CUDA {g[i]}");
        }
    }

    [Fact]
    public void Scale_Cases_Round_As_Round_To_Nearest_Even()
    {
        // The codes the ScaleCases must take: ties to the even code, saturation, the subnormals.
        byte[] want = [0x38, 0x3A, 0x02, 0x02, 0x08, 0x00, 0x00, 0x7E];
        Assert.Equal(want, ScaleCases.Select(KvRound.E4m3).ToArray());
        Assert.Equal(0x7F, KvRound.E4m3(float.NaN));
        Assert.Equal(0x7E, KvRound.E4m3(float.PositiveInfinity));
    }

    [Fact]
    public void Gradient_Passes_Straight_Through()
    {
        using var b = new CpuBackend(threads: 2);
        using var tape = new Tape(b);
        var x = b.Alloc(Rows * 2, KvDim);
        b.Upload(x, Values(4));
        var vx = tape.Leaf(x, requiresGrad: true);
        var y = Ops.KvRound(tape, vx, KvRounding.Nvfp4, Heads, HeadDim);
        Assert.NotEqual(x.ToArray(), y.Value.ToArray());
        var dy = Enumerable.Range(0, Rows * 2 * KvDim).Select(i => (float)(i % 7 - 3)).ToArray();
        var g = b.Alloc(Rows * 2, KvDim);
        b.Upload(g, dy);
        tape.Backward(y, rootGrad: g);
        Assert.Equal(dy, vx.Grad!.ToArray());
    }

    private static void Upload<T>(IntPtr e, IntPtr dst, T[] values) where T : unmanaged
    {
        var h = GCHandle.Alloc(values, GCHandleType.Pinned);
        try
        {
            Assert.Equal(0, amqe_upload(e, dst, h.AddrOfPinnedObject(), (nuint)(values.Length * Marshal.SizeOf<T>())));
        }
        finally
        {
            h.Free();
        }
    }

    private static byte[] Download(IntPtr e, IntPtr src, long bytes)
    {
        var host = new byte[bytes];
        var h = GCHandle.Alloc(host, GCHandleType.Pinned);
        try
        {
            Assert.Equal(0, amqe_download(e, h.AddrOfPinnedObject(), src, (nuint)bytes));
        }
        finally
        {
            h.Free();
        }
        return host;
    }
}
