using System.Runtime.InteropServices;
using Amql.Inference;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// What a decode or verify step's kernels must keep: the split router is ready before any step is
/// recorded, whichever kernel routed the prompt; a wide 4-bit product of up to eight rows gives each
/// row the bits it has alone; and several copies in one launch move every byte. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public class DecodeKernelTests
{
    private const string Lib = "amql_cuda";
    [DllImport(Lib)] private static extern int amqe_create(out IntPtr engine);
    [DllImport(Lib)] private static extern void amqe_destroy(IntPtr engine);
    [DllImport(Lib)] private static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_free(IntPtr ptr);
    [DllImport(Lib)] private static extern int amqe_upload(IntPtr e, IntPtr dst, byte[] src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_download(IntPtr e, byte[] dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_copy_many(IntPtr e, IntPtr[] dst, IntPtr[] src, nuint[] bytes, int n);
    [DllImport(Lib)] private static extern int amqe_moe_route_splits(IntPtr e);
    [DllImport(Lib)] private static extern int amqe_set_row_invariant(IntPtr e, int on);
    [DllImport(Lib)] private static extern int amqe_route_tile(int on);
    [DllImport(Lib)] private static extern int amqe_route_tile_from(int from);
    [DllImport(Lib)] private static extern int amqe_route_gemm(int on);
    [DllImport(Lib)]
    private static extern int amqe_moe_route(IntPtr e, IntPtr w, int wType, int experts, int hidden, int topK,
        IntPtr x, int ldx, int rows, float normEps, IntPtr inScale, IntPtr expertScale, int normaliseSelected,
        IntPtr idx, IntPtr wt, IntPtr inNormW, float inNormOff, float inNormEps, IntPtr normed);
    [DllImport(Lib)]
    private static extern int amqe_linear(IntPtr e, IntPtr w, int wType, int n, int k, IntPtr x, int ldx, int rows, IntPtr y, int ldy,
        IntPtr bias, IntPtr residual, int ldr, float resScale, int act, int glu, IntPtr raw,
        IntPtr normW, float normOff, IntPtr normBias, float normEps, int normKind, IntPtr wScales, IntPtr rowScale);

    /// <summary>An engine and what it allocated, freed together.</summary>
    private sealed class Device : IDisposable
    {
        public IntPtr Engine { get; }
        private readonly List<IntPtr> _owned = [];

        public Device()
        {
            Assert.Equal(0, amqe_create(out IntPtr e));
            Engine = e;
        }

        public IntPtr Room(int bytes)
        {
            Assert.Equal(0, amqe_alloc(out IntPtr p, (nuint)bytes));
            _owned.Add(p);
            return p;
        }

        public IntPtr Up<T>(T[] data) where T : unmanaged
        {
            var bytes = MemoryMarshal.AsBytes(data.AsSpan()).ToArray();
            IntPtr p = Room(bytes.Length);
            Assert.Equal(0, amqe_upload(Engine, p, bytes, (nuint)bytes.Length));
            return p;
        }

        public byte[] Down(IntPtr p, int bytes)
        {
            var data = new byte[bytes];
            Assert.Equal(0, amqe_download(Engine, data, p, (nuint)bytes));
            return data;
        }

        public void Dispose()
        {
            _owned.ForEach(p => amqe_free(p));
            amqe_destroy(Engine);
        }
    }

    private static bool NoDevice()
    {
        CudaShim.Reset();
        return !CudaShim.Enabled;
    }

    [Theory]
    [InlineData("gemm")]
    [InlineData("tiles")]
    [InlineData("one block a row")]
    public void A_Prompt_Readies_The_Split_Router_Whichever_Kernel_Routes_It(string kernel)
    {
        if (NoDevice())
        {
            return;
        }
        const int experts = 64, hidden = 256, rows = 32, topK = 4;
        var rng = new Random(5);
        int tile = amqe_route_tile(-1), from = amqe_route_tile_from(-1), gemm = amqe_route_gemm(-1);
        using var d = new Device();
        try
        {
            amqe_route_gemm(kernel == "gemm" ? 1 : 0);
            amqe_route_tile(kernel == "tiles" ? 1 : 0);
            amqe_route_tile_from(kernel == "tiles" ? 1 : from);
            IntPtr w = d.Up(Enumerable.Range(0, experts * hidden).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray());
            IntPtr x = d.Up(Enumerable.Range(0, rows * hidden).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray());
            IntPtr idx = d.Room(rows * topK * 4), wt = d.Room(rows * topK * 4);
            Assert.Equal(0, amqe_moe_route_splits(d.Engine));
            Assert.Equal(0, amqe_moe_route(d.Engine, w, 1, experts, hidden, topK, x, hidden, rows, 0f,
                IntPtr.Zero, IntPtr.Zero, 0, idx, wt, IntPtr.Zero, 0f, 0f, IntPtr.Zero));
            // A step is recorded next, and nothing can be allocated while recording.
            Assert.Equal(1, amqe_moe_route_splits(d.Engine));
        }
        finally
        {
            amqe_route_tile(tile);
            amqe_route_tile_from(from);
            amqe_route_gemm(gemm);
        }
    }

    [Theory]
    [InlineData(512, 2048, false)]     // fits at every row count
    [InlineData(256, 4096, false)]     // four warps an output; eight rows do not fit together
    [InlineData(256, 6144, false)]     // from five rows, two launches
    [InlineData(256, 2048, true)]      // gate and up
    public void Each_Row_Of_A_Few_Row_4Bit_Product_Has_The_Bits_It_Has_Alone(int n, int k, bool glu)
    {
        if (NoDevice())
        {
            return;
        }
        const int most = 8;
        var rng = new Random(n + k);
        int outs = glu ? 2 * n : n;
        var packed = new byte[outs * k / 2];
        rng.NextBytes(packed);
        var scales = Enumerable.Range(0, outs * k / 16).Select(_ => (byte)(0x30 + rng.Next(16))).ToArray();
        using var d = new Device();
        Assert.Equal(0, amqe_set_row_invariant(d.Engine, 1));
        IntPtr w = d.Up(packed), s = d.Up(scales), rs = d.Up(Enumerable.Range(0, outs).Select(i => 0.01f + i * 1e-5f).ToArray());
        IntPtr x = d.Up(Enumerable.Range(0, most * k).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray());
        IntPtr res = d.Up(Enumerable.Range(0, most * n).Select(_ => (float)rng.NextDouble()).ToArray());
        IntPtr y = d.Room(most * n * 4), raw = d.Room(most * outs * 4);
        byte[] Run(int first, int rows)
        {
            Assert.Equal(0, amqe_linear(d.Engine, w, 2, n, k, x + first * k * 4, k, rows, y, n, IntPtr.Zero, res + first * n * 4, n, 0.5f,
                glu ? 1 : 0, glu ? 1 : 0, raw, IntPtr.Zero, 0f, IntPtr.Zero, 0f, 0, s, rs));
            return d.Down(y, rows * n * 4);
        }
        var alone = Enumerable.Range(0, most).Select(r => Run(r, 1)).ToArray();
        Assert.True(MemoryMarshal.Cast<byte, float>(alone[0]).ToArray().All(float.IsFinite));
        for (int rows = 2; rows <= most; rows++)
        {
            Assert.Equal(alone.Take(rows).SelectMany(b => b).ToArray(), Run(0, rows));
        }
    }

    [Fact]
    public void Copies_In_One_Launch_Move_Every_Byte_And_No_Other()
    {
        if (NoDevice())
        {
            return;
        }
        // More copies than a launch takes, of a block, several blocks and parts of one, some not whole 16s.
        var rng = new Random(9);
        int[] sizes = [.. Enumerable.Range(0, 300).Select(i => (i % 5) switch { 0 => 16, 1 => 32 * 1024, 2 => 100_000, 3 => 12, _ => 16 * rng.Next(0, 5000) })];
        int[] at = new int[sizes.Length];
        int total = 0;
        for (int i = 0; i < sizes.Length; i++)
        {
            at[i] = total;
            total += (sizes[i] + 15) / 16 * 16 + 16;   // a gap after each, which must stay as it was
        }
        var from = new byte[total];
        rng.NextBytes(from);
        using var d = new Device();
        IntPtr src = d.Up(from), dst = d.Up(new byte[total]);
        Assert.Equal(0, amqe_copy_many(d.Engine, [.. at.Select(a => dst + a)], [.. at.Select(a => src + a)], [.. sizes.Select(s => (nuint)s)], sizes.Length));
        var want = new byte[total];
        for (int i = 0; i < sizes.Length; i++)
        {
            from.AsSpan(at[i], sizes[i]).CopyTo(want.AsSpan(at[i]));
        }
        Assert.Equal(want, d.Down(dst, total));
    }
}
