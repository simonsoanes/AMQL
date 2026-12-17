using System.Runtime.InteropServices;
using Amql.Inference;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// amqe_linear over a weight stored as int8 rows (type 5: an integer an element, an f32
/// scale an output row). One to eight rows take the GEMV, which reads the integers against
/// f32 activations: held to the f32 product to float precision. More rows take the W8A8
/// GEMM: each activation row rounded to int8 against its own peak, integer products summed
/// exactly, then the token's and the row's scales. That is held to a host emulation of the
/// same rounding (the only differences are the activation's exp and the order f32 products
/// round in), and to the unrounded product (the cost of 8-bit activations). Plain, GLU with
/// SiLU, a bias, and a residual. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public class Int8LinearTests(ITestOutputHelper output)
{
    private const string Lib = "amql_cuda";
    [DllImport(Lib)] private static extern int amqe_create(out IntPtr engine);
    [DllImport(Lib)] private static extern void amqe_destroy(IntPtr engine);
    [DllImport(Lib)] private static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_free(IntPtr ptr);
    [DllImport(Lib)] private static extern int amqe_upload(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_download(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);

    [DllImport(Lib)]
    private static extern int amqe_linear(IntPtr e, IntPtr w, int wType, int n, int k,
        IntPtr x, int ldx, int rows, IntPtr y, int ldy,
        IntPtr bias, IntPtr residual, int ldr, float resScale, int act, int glu, IntPtr raw,
        IntPtr normW, float normOff, IntPtr normBias, float normEps, int normKind, IntPtr wScales, IntPtr rowScale);

    private const int Int8Rows = 5, None = 0, Silu = 1;

    [Theory]
    [InlineData(1, 384, 512, false, false, false)]
    [InlineData(4, 384, 512, true, true, false)]
    [InlineData(8, 256, 1024, false, false, true)]
    [InlineData(9, 384, 512, false, false, false)]
    [InlineData(64, 384, 512, true, true, false)]
    [InlineData(1024, 512, 2048, false, true, true)]
    [InlineData(300, 128, 4096, true, false, true)]
    public void Int8_Rows_Match_Their_Emulation(int rows, int n, int k, bool glu, bool bias, bool residual)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        var rng = new Random(rows * 31 + n + k);
        int outRows = glu ? 2 * n : n;
        var w = new sbyte[(long)outRows * k];
        for (int i = 0; i < w.Length; i++)
        {
            w[i] = (sbyte)rng.Next(-127, 128);
        }
        var rowScale = new float[outRows];
        for (int j = 0; j < outRows; j++)
        {
            rowScale[j] = (float)(0.002 + 0.01 * rng.NextDouble());
        }
        var x = new float[(long)rows * k];
        for (int i = 0; i < x.Length; i++)
        {
            // Mostly small values with an outlier or two a row, as activations come.
            double v = rng.NextDouble() * 2 - 1;
            x[i] = (float)(rng.Next(200) == 0 ? v * 12 : v);
        }
        var b = bias ? Enumerable.Range(0, outRows).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray() : null;
        var res = residual ? Enumerable.Range(0, rows * n).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray() : null;
        const float resScale = 0.75f;

        Assert.Equal(0, amqe_create(out IntPtr engine));
        var owned = new List<IntPtr>();
        IntPtr Up<T>(T[] data) where T : unmanaged
        {
            nuint bytes = (nuint)(data.LongLength * Marshal.SizeOf<T>());
            Assert.Equal(0, amqe_alloc(out IntPtr p, bytes));
            owned.Add(p);
            var h = GCHandle.Alloc(data, GCHandleType.Pinned);
            try
            {
                Assert.Equal(0, amqe_upload(engine, p, h.AddrOfPinnedObject(), bytes));
            }
            finally
            {
                h.Free();
            }
            return p;
        }
        try
        {
            IntPtr dW = Up(w), dScale = Up(rowScale), dX = Up(x);
            IntPtr dB = b is null ? IntPtr.Zero : Up(b);
            IntPtr dY = res is null ? Up(new float[rows * n]) : Up(res);
            IntPtr dRaw = Up(new float[(long)rows * outRows]);
            int rc = amqe_linear(engine, dW, Int8Rows, n, k, dX, k, rows, dY, n, dB, res is null ? IntPtr.Zero : dY, n, resScale,
                glu ? Silu : None, glu ? 1 : 0, dRaw, IntPtr.Zero, 0f, IntPtr.Zero, 0f, 0, IntPtr.Zero, dScale);
            Assert.Equal(0, rc);
            var y = new float[rows * n];
            var hy = GCHandle.Alloc(y, GCHandleType.Pinned);
            try
            {
                Assert.Equal(0, amqe_download(engine, hy.AddrOfPinnedObject(), dY, (nuint)(y.Length * 4)));
            }
            finally
            {
                hy.Free();
            }

            bool gemm = rows >= 9;
            double errEmu = 0, errRef = 0, norm = 0;
            var rounded = new sbyte[k];
            for (int r = 0; r < rows; r++)
            {
                float ts = 1f;
                if (gemm)
                {
                    float m = 0f;
                    for (int c = 0; c < k; c++)
                    {
                        m = MathF.Max(m, MathF.Abs(x[(long)r * k + c]));
                    }
                    float inv = m > 0f ? 127f / m : 0f;
                    ts = m / 127f;
                    for (int c = 0; c < k; c++)
                    {
                        float q = Math.Clamp(x[(long)r * k + c] * inv, -127f, 127f);
                        rounded[c] = (sbyte)MathF.Round(q, MidpointRounding.ToEven);
                    }
                }
                double Product(int row, bool emulate)
                {
                    if (emulate && gemm)
                    {
                        long acc = 0;
                        for (int c = 0; c < k; c++)
                        {
                            acc += w[(long)row * k + c] * rounded[c];
                        }
                        return (float)acc * ts * rowScale[row];
                    }
                    double s = 0;
                    for (int c = 0; c < k; c++)
                    {
                        s += w[(long)row * k + c] * (double)x[(long)r * k + c];
                    }
                    return s * rowScale[row];
                }
                for (int j = 0; j < n; j++)
                {
                    double Out(bool emulate)
                    {
                        double v;
                        if (glu)
                        {
                            double g = Product(j, emulate), u = Product(n + j, emulate);
                            if (b is not null) { g += b[j]; u += b[n + j]; }
                            v = g / (1 + Math.Exp(-g)) * u;
                        }
                        else
                        {
                            v = Product(j, emulate);
                            if (b is not null) v += b[j];
                        }
                        if (res is not null) v = res[r * n + j] + resScale * v;
                        return v;
                    }
                    double got = y[r * n + j], emu = Out(true), exact = Out(false);
                    errEmu += (got - emu) * (got - emu);
                    errRef += (got - exact) * (got - exact);
                    norm += exact * exact;
                }
            }
            double relEmu = Math.Sqrt(errEmu / norm), relRef = Math.Sqrt(errRef / norm);
            output.WriteLine($"{(gemm ? "W8A8 GEMM" : "GEMV")} rows {rows}: against the emulation rel RMS {relEmu:E2}, against the unrounded product {relRef:E2}");
            Assert.True(relEmu < 1e-5, $"rel RMS against the emulation {relEmu:E3}");
            // A row's step is its peak / 127, and these rows carry 12x outliers: 3-5% rel RMS
            // here. A gross check only; the cost on a model is measured by perplexity.
            Assert.True(relRef < (gemm ? 0.08 : 1e-5), $"rel RMS against the unrounded product {relRef:E3}");
        }
        finally
        {
            foreach (var p in owned)
            {
                amqe_free(p);
            }
            amqe_destroy(engine);
        }
    }
}
