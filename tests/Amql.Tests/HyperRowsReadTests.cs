using System.Runtime.InteropServices;
using Amql.Inference;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// A prompt's gated read in three passes over the residual (amqe_hyper_read_rows) against a host reference in
/// double: the gated write before it, the read, and the new write gates. Random weights in BF16, the rows and the
/// mix rounded to BF16 as the kernel does. Skips without CUDA.
/// </summary>
[Collection("gpu")]
public class HyperRowsReadTests
{
    private const string Lib = "amql_cuda";
    [DllImport(Lib)] private static extern int amqe_create(out IntPtr engine);
    [DllImport(Lib)] private static extern void amqe_destroy(IntPtr engine);
    [DllImport(Lib)] private static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_free(IntPtr ptr);
    [DllImport(Lib)] private static extern int amqe_upload(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_download(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)]
    private static extern int amqe_hyper_read_rows(IntPtr e, IntPtr x, long ldx, int rows, int streams, int hidden, int lowrank,
        IntPtr normW, float normOff, float normEps, IntPtr stacked, int stackedType, IntPtr up, int upType,
        IntPtr read, IntPtr injectOut, IntPtr branch, IntPtr mix, IntPtr scratch);

    // Round to nearest, ties to even.
    private static ushort Bf(float v)
    {
        uint b = BitConverter.SingleToUInt32Bits(v), h = b >> 16, rest = b & 0xFFFF;
        return (ushort)(rest > 0x8000 || (rest == 0x8000 && (h & 1) == 1) ? h + 1 : h);
    }

    private static float Of(ushort v) => BitConverter.UInt32BitsToSingle((uint)v << 16);

    [Theory]
    [InlineData(2048, 256, 1024, true)]   // the real shape, a whole chunk
    [InlineData(2048, 256, 1024, false)]
    [InlineData(2048, 256, 301, true)]    // a part of a block of rows
    [InlineData(64, 16, 9, true)]         // the fixtures' shape, the fewest rows
    [InlineData(1056, 40, 130, true)]     // a width of no power of two, a rank under a stage
    public void Rows_Read_Matches_The_Host(int hidden, int lowrank, int rows, bool write)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        const int streams = 4;
        const float off = 0.25f, eps = 1e-6f;
        int width = streams * hidden, outs = lowrank + streams;
        var rng = new Random(hidden + rows);
        float R(double scale) => (float)((rng.NextDouble() * 2 - 1) * scale);
        var x = new float[rows * width];
        for (int i = 0; i < x.Length; i++) { x[i] = R(1 + i / width % 5); }
        var branch = new float[rows * hidden];
        for (int i = 0; i < branch.Length; i++) { branch[i] = R(2); }
        var gates = new float[rows * streams];
        for (int i = 0; i < gates.Length; i++) { gates[i] = 1 + R(1); }
        var normW = new float[width];
        for (int i = 0; i < width; i++) { normW[i] = 1 + R(0.5); }
        var stacked = new ushort[outs * width];
        for (int i = 0; i < stacked.Length; i++) { stacked[i] = Bf(R(0.1)); }
        var up = new ushort[width * lowrank];
        for (int i = 0; i < up.Length; i++) { up[i] = Bf(R(0.2)); }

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
        var gotX = new float[x.Length];
        var got = new float[rows * hidden];
        var gotGates = new float[gates.Length];
        try
        {
            IntPtr dX = Up(x), dGates = Up(gates), dRead = Alloc(4L * got.Length);
            Assert.Equal(0, amqe_hyper_read_rows(engine, dX, width, rows, streams, hidden, lowrank, Up(normW), off, eps, Up(stacked), 0, Up(up), 0,
                dRead, dGates, write ? Up(branch) : IntPtr.Zero, Alloc(4L * rows * outs), Alloc(4L * rows * width)));
            Copy(gotX, dX, false);
            Copy(got, dRead, false);
            Copy(gotGates, dGates, false);
        }
        finally
        {
            foreach (var p in owned) { amqe_free(p); }
            amqe_destroy(engine);
        }

        var checkedRows = Enumerable.Range(0, Math.Min(rows, 12)).Select(i => (int)((long)i * (rows - 1) / Math.Max(1, Math.Min(rows, 12) - 1))).Distinct().ToArray();
        Parallel.ForEach(checkedRows, new ParallelOptions { MaxDegreeOfParallelism = 4 }, r =>
        {
            var n = new double[width];
            var nb = new double[width];
            for (int s = 0; s < streams; s++)
            {
                double ss = 0;
                for (int c = s * hidden; c < (s + 1) * hidden; c++)
                {
                    double v = x[r * width + c] + (write ? (double)branch[r * hidden + c - s * hidden] * gates[r * streams + s] : 0);
                    Assert.True(Math.Abs(v - gotX[r * width + c]) <= 2e-6 * (1 + Math.Abs(v)), $"row {r} residual {c}: {gotX[r * width + c]} for {v}");
                    n[c] = v;
                    ss += v * v;
                }
                double inv = 1 / Math.Sqrt(ss / hidden + eps);
                for (int c = s * hidden; c < (s + 1) * hidden; c++)
                {
                    n[c] *= inv * (normW[c] + (double)off);
                    nb[c] = Of(Bf((float)n[c]));
                }
            }
            var mix = new double[lowrank];
            for (int o = 0; o < outs; o++)
            {
                double v = 0;
                for (int c = 0; c < width; c++) { v += Of(stacked[(long)o * width + c]) * nb[c]; }
                v /= streams;
                if (o < lowrank)
                {
                    mix[o] = Of(Bf((float)(v / (1 + Math.Exp(-v)))));
                }
                else
                {
                    double g = 2 / (1 + Math.Exp(-v));
                    Assert.True(Math.Abs(g - gotGates[r * streams + o - lowrank]) < 2e-4, $"row {r} gate {o - lowrank}: {gotGates[r * streams + o - lowrank]} for {g}");
                }
            }
            for (int c = 0; c < hidden; c++)
            {
                double v = 0;
                for (int s = 0; s < streams; s++)
                {
                    double g = 0;
                    for (int l = 0; l < lowrank; l++) { g += Of(up[((long)s * hidden + c) * lowrank + l]) * mix[l]; }
                    v += n[s * hidden + c] / (1 + Math.Exp(-g));
                }
                v /= streams;
                Assert.True(Math.Abs(v - got[r * hidden + c]) < 1e-3, $"row {r} read {c}: {got[r * hidden + c]} for {v}");
            }
        });
    }
}
