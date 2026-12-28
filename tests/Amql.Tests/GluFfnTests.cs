using System.Runtime.InteropServices;
using Xunit;

namespace Amql.Tests;

/// <summary>A gated feed-forward layer in one call (amql_ffn.cu) gives what its two projections give, whole and a
/// strip of columns at a time, added to a residual and written. Skips without a CUDA device.</summary>
[Collection("gpu")]
public class GluFfnTests
{
    private const string Lib = "amql_cuda";
    [DllImport(Lib)] private static extern int amqe_create(out IntPtr engine);
    [DllImport(Lib)] private static extern void amqe_destroy(IntPtr engine);
    [DllImport(Lib)] private static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_free(IntPtr ptr);
    [DllImport(Lib)] private static extern int amqe_upload(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_download(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern long amqe_ffn_strip(long kb);
    [DllImport(Lib)] private static extern int amqe_dense_w4a4_rows(int rows);

    [DllImport(Lib)]
    private static extern int amqe_glu_ffn(IntPtr e, IntPtr up, IntPtr down, int inter, int k, int n,
        IntPtr x, int ldx, int rows, int act, int join, IntPtr y, int ldy, IntPtr mid, IntPtr raw);

    [DllImport(Lib)]
    private static extern int amqe_linear(IntPtr e, IntPtr w, int wType, int n, int k, IntPtr x, int ldx, int rows, IntPtr y, int ldy,
        IntPtr bias, IntPtr residual, int ldr, float resScale, int act, int glu, IntPtr raw,
        IntPtr normW, float normOff, IntPtr normBias, float normEps, int normKind, IntPtr wScales, IntPtr rowScale);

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

    [Theory]
    [InlineData(300, 65536, true, 1)]    // whole
    [InlineData(300, 1, true, 1)]        // 256 columns at a time
    [InlineData(300, 1200, false, 2)]    // 512 at a time
    [InlineData(17, 65536, false, 3)]
    public void One_Call_Gives_What_Two_Projections_Give(int rows, long stripKb, bool join, int act)
    {
        if (!Amql.Inference.CudaShim.Enabled)
        {
            return;
        }
        const int k = 320, inter = 1536, bf16 = 0;
        using var d = new Device();
        var random = new Random(5);
        float[] Values(int count, float scale) => Enumerable.Range(0, count).Select(_ => (float)(random.NextDouble() * 2 - 1) * scale).ToArray();
        ushort[] Bf16(float[] v) => v.Select(f => (ushort)(BitConverter.SingleToUInt32Bits(f) >> 16)).ToArray();
        IntPtr up = d.Up(Bf16(Values(2 * inter * k, 0.2f))), down = d.Up(Bf16(Values(k * inter, 0.1f)));
        IntPtr x = d.Up(Values(rows * k, 2f)), mid = d.Up(new float[rows * inter]), raw = d.Up(new float[rows * 2 * inter]);
        float[] start = Values(rows * k, 3f);
        IntPtr expected = d.Up(start), actual = d.Up(start);

        int Project(IntPtr w, int n, int cols, IntPtr from, IntPtr to, IntPtr residual, int activation, int glu) =>
            amqe_linear(d.E, w, bf16, n, cols, from, cols, rows, to, n, 0, residual, n, 1f, activation, glu, raw, 0, 0, 0, 0, 0, 0, 0);
        Assert.Equal(0, Project(up, inter, k, x, mid, 0, act, 1));
        Assert.Equal(0, Project(down, k, inter, mid, expected, join ? expected : 0, 0, 0));

        long was = amqe_ffn_strip(stripKb);
        try
        {
            Assert.Equal(1, amqe_glu_ffn(d.E, up, down, inter, k, k, x, k, rows, act, join ? 1 : 0, actual, k, mid, raw));
            amqe_ffn_strip(0);
            Assert.Equal(0, amqe_glu_ffn(d.E, up, down, inter, k, k, x, k, rows, act, join ? 1 : 0, actual, k, mid, raw));
        }
        finally
        {
            amqe_ffn_strip(was);
        }
        float[] want = d.Down<float>(expected, rows * k), got = d.Down<float>(actual, rows * k);
        float size = want.Max(MathF.Abs);
        Assert.True(size > 1f);
        // A product of other dimensions may add in another order: the last bits of f32, and of one BF16 rounding.
        Assert.True(want.Zip(got, (a, b) => MathF.Abs(a - b)).Max() < 2e-3f * size);
    }

    /// <summary>The 4-bit inputs a thread asks for (amql_moe.cu) change its own products over enough rows, and no others.</summary>
    [Fact]
    public void Four_Bit_Inputs_Are_The_Asking_Threads_Alone()
    {
        if (!Amql.Inference.CudaShim.Enabled || !Amql.Inference.GpuEngine.FourBitPromptsRun)
        {
            return;
        }
        const int k = 256, n = 384, rows = 40, nvfp4 = 2;
        using var d = new Device();
        var random = new Random(9);
        float[] Values(int count, float scale) => Enumerable.Range(0, count).Select(_ => (float)(random.NextDouble() * 2 - 1) * scale).ToArray();
        var m = Amql.Safetensors.Nvfp4.Quantize(Values(n * k, 0.2f), n, k);
        IntPtr w = d.Up(m.Elements), scales = d.Up(m.Scales.Select(Amql.Safetensors.BitPattern.EncodeF8E4M3).ToArray());
        IntPtr rowScale = d.Up(Enumerable.Repeat(m.Global, n).ToArray());
        IntPtr x = d.Up(Values(rows * k, 2f)), y = d.Up(new float[rows * n]), raw = d.Up(new float[rows * n]);
        float[] Product(int count)
        {
            Assert.Equal(0, amqe_linear(d.E, w, nvfp4, n, k, x, k, count, y, n, 0, 0, n, 1f, 0, 0, raw, 0, 0, 0, 0, 0, scales, rowScale));
            return d.Down<float>(y, count * n);
        }
        float[] sixteen = Product(rows), few = Product(12);
        Assert.Equal(0, amqe_dense_w4a4_rows(20));
        try
        {
            float[] four = Product(rows);
            Assert.NotEqual(sixteen, four);
            Assert.True(sixteen.Zip(four, (a, b) => (double)(a - b) * (a - b)).Sum() < 0.03 * sixteen.Sum(a => (double)a * a));
            Assert.Equal(few, Product(12));
            float[] other = [];
            var thread = new Thread(() => other = Product(rows));
            thread.Start();
            thread.Join();
            Assert.Equal(sixteen, other);
        }
        finally
        {
            Assert.Equal(20, amqe_dense_w4a4_rows(0));
        }
        Assert.Equal(sixteen, Product(rows));
    }
}
