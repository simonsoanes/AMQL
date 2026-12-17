using System.Runtime.InteropServices;
using Amql.Inference;
using Xunit;
using Xunit.Abstractions;
using static Amql.Tests.MoeW4a4Tests;

namespace Amql.Tests;

/// <summary>
/// A prompt chunk's dense NVFP4 projection with NVFP4 activations (W4A4, amqe_dense_w4a4)
/// through amqe_linear, against a host emulation of the same arithmetic: each token rounded
/// to E2M1 codes with an E4M3 scale per 16 values and an f32 scale a row (amax / 2688), the
/// products of the rounded values summed in double, then the epilogue (row scales, bias,
/// GLU, residual) in f32. Weight rows that are not a whole tile (n a multiple of 16, not of
/// 128) and token rows that are not a whole block, plain and GLU, run twice for the same
/// bits, and held to the unrounded product and to the 16-bit path. Skips without a CUDA
/// device or a build with the FP4 instruction (sm_120a, sm_121a).
/// </summary>
[Collection("gpu")]
public class DenseW4a4Tests(ITestOutputHelper output)
{
    private const string Lib = "amql_cuda";
    [DllImport(Lib)] private static extern int amqe_create(out IntPtr engine);
    [DllImport(Lib)] private static extern void amqe_destroy(IntPtr engine);
    [DllImport(Lib)] private static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_free(IntPtr ptr);
    [DllImport(Lib)] private static extern int amqe_upload(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_download(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_dense_w4a4(int on);

    [DllImport(Lib)]
    private static extern int amqe_linear(IntPtr e, IntPtr w, int wType, int n, int k,
        IntPtr x, int ldx, int rows, IntPtr y, int ldy,
        IntPtr bias, IntPtr residual, int ldr, float resScale, int act, int glu, IntPtr raw,
        IntPtr normW, float normOff, IntPtr normBias, float normEps, int normKind, IntPtr wScales, IntPtr rowScale);

    private const int Nvfp4 = 2, None = 0, Silu = 1;

    [Theory]
    [InlineData(1100, 400, 512, false, false, false)]   // n not a whole tile, rows not a whole block
    [InlineData(1024, 256, 1024, true, true, true)]     // GLU, bias, residual
    [InlineData(1037, 528, 256, false, true, true)]
    public void Dense_W4a4_Matches_Its_Host_Emulation(int rows, int n, int k, bool glu, bool bias, bool residual)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled || amqe_dense_w4a4(-1) < 0)
        {
            return;
        }
        var rng = new Random(rows * 13 + n + k);
        int outRows = glu ? 2 * n : n;
        var w = Fp4Matrix(rng, outRows, k);
        var rowScale = Enumerable.Range(0, outRows).Select(_ => (float)(0.5 + rng.NextDouble())).ToArray();
        var x = new float[(long)rows * k];
        for (int i = 0; i < x.Length; i++)
        {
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
        int was = amqe_dense_w4a4(-1);
        try
        {
            IntPtr dW = Up(w.Packed), dS = Up(w.Scales), dRs = Up(rowScale), dX = Up(x);
            IntPtr dB = b is null ? IntPtr.Zero : Up(b);
            IntPtr dRes = res is null ? IntPtr.Zero : Up(res);
            IntPtr dY = Up(new float[rows * n]);
            IntPtr dRaw = Up(new float[(long)rows * outRows]);
            float[] Run(int on)
            {
                amqe_dense_w4a4(on);
                int rc = amqe_linear(engine, dW, Nvfp4, n, k, dX, k, rows, dY, n, dB, dRes, n, resScale,
                    glu ? Silu : None, glu ? 1 : 0, dRaw, IntPtr.Zero, 0f, IntPtr.Zero, 0f, 0, dS, dRs);
                Assert.Equal(0, rc);
                var y = new float[rows * n];
                var h = GCHandle.Alloc(y, GCHandleType.Pinned);
                try
                {
                    Assert.Equal(0, amqe_download(engine, h.AddrOfPinnedObject(), dY, (nuint)(y.Length * 4)));
                }
                finally
                {
                    h.Free();
                }
                return y;
            }
            var a16 = Run(0);
            var w4 = Run(1);
            var again = Run(1);
            for (int i = 0; i < w4.Length; i++)
            {
                Assert.Equal(BitConverter.SingleToInt32Bits(w4[i]), BitConverter.SingleToInt32Bits(again[i]));
            }

            double errEmu = 0, errRef = 0, errA16 = 0, size = 0;
            int checkedValues = 0, off = 0;
            for (int r = 0; r < rows; r += 7)
            {
                var xr = new float[k];
                Array.Copy(x, (long)r * k, xr, 0, k);
                var (xq, xg) = Quantize(xr);
                for (int j = 0; j < n; j++)
                {
                    (double Want, double Exact, double Step) Out()
                    {
                        float Prod(int row) => (float)Dot(w, row, xq) * xg * rowScale[row];
                        double ProdX(int row) => Dot(w, row, xr) * rowScale[row];
                        double step = DotAbs(w, j, xq) * xg * rowScale[j];
                        if (glu)
                        {
                            float g = Prod(j), u = Prod(n + j);
                            double gx = ProdX(j), ux = ProdX(n + j);
                            if (b is not null) { g += b[j]; u += b[n + j]; gx += b[j]; ux += b[n + j]; }
                            double want = g / (1 + Math.Exp(-g)) * u, exact = gx / (1 + Math.Exp(-gx)) * ux;
                            step = step * Math.Abs(u) + DotAbs(w, n + j, xq) * xg * rowScale[n + j] * Math.Abs(g);
                            if (res is not null) { want = res[r * n + j] + resScale * want; exact = res[r * n + j] + resScale * exact; }
                            return (want, exact, step);
                        }
                        double v = Prod(j), vx = ProdX(j);
                        if (b is not null) { v += b[j]; vx += b[j]; }
                        if (res is not null) { v = res[r * n + j] + resScale * v; vx = res[r * n + j] + resScale * vx; }
                        return (v, vx, step);
                    }
                    var (wantV, exactV, stepV) = Out();
                    double got = w4[r * n + j];
                    Assert.True(double.IsFinite(got), $"row {r}, column {j}: {got}");
                    errEmu += (got - wantV) * (got - wantV);
                    errRef += (got - exactV) * (got - exactV);
                    errA16 += (a16[r * n + j] - exactV) * (a16[r * n + j] - exactV);
                    size += exactV * exactV;
                    if (Math.Abs(got - wantV) > 1e-4 * stepV + 1e-5 * Math.Abs(wantV) + 1e-6)
                    {
                        off++;
                    }
                    checkedValues++;
                }
            }
            double relEmu = Math.Sqrt(errEmu / size), relRef = Math.Sqrt(errRef / size), relA16 = Math.Sqrt(errA16 / size);
            output.WriteLine($"{checkedValues} values: against the emulation rel RMS {relEmu:E2} ({off} past f32 agreement); " +
                $"against the unrounded product W4A4 {relRef:E3}, A16 {relA16:E3}");
            Assert.True(relEmu < 1e-5, $"rel RMS against the emulation {relEmu:E3}");
            Assert.True(off <= checkedValues / 1000, $"{off} of {checkedValues} values past f32 agreement with the emulation");
            Assert.True(relRef < 0.35, $"rel RMS against the unrounded product {relRef:E3}");
        }
        finally
        {
            amqe_dense_w4a4(was);
            foreach (var p in owned)
            {
                amqe_free(p);
            }
            amqe_destroy(engine);
        }
    }
}
