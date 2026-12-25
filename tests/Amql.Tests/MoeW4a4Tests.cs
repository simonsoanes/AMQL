using System.Runtime.InteropServices;
using Amql.Inference;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// A prompt chunk's NVFP4 experts with NVFP4 activations (W4A4, amqe_moe_w4a4) against a
/// host emulation of the same arithmetic: each token rounded to E2M1 codes with an E4M3
/// scale per 16 values and an f32 scale a row (amax / 2688), the products of the rounded
/// values summed in double, the GLU rounded the same way before the down product. The
/// device sums in f32 and its exp and tanh are not the host's to the last bit, so a GLU
/// value near an E2M1 boundary can round the other way: almost every output matches to
/// f32 precision and the few that do not stay within a code step. Also held to the
/// unrounded product (the cost of rounding the activations) and run twice for the same
/// bits. Plans with runs of 1, 2 and 4 blocks, row scales, the softcapped GLU and a node's
/// share of the experts. Skips without a CUDA device or a build with the FP4 instruction
/// (sm_120a, sm_121a).
/// </summary>
[Collection("gpu")]
public class MoeW4a4Tests(ITestOutputHelper output)
{
    private const string Lib = "amql_cuda";
    [DllImport(Lib)] private static extern int amqe_create(out IntPtr engine);
    [DllImport(Lib)] private static extern void amqe_destroy(IntPtr engine);
    [DllImport(Lib)] private static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_free(IntPtr ptr);
    [DllImport(Lib)] private static extern int amqe_upload(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_download(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_moe_w4a4(int on);

    [DllImport(Lib)]
    private static extern int amqe_moe_experts(IntPtr e,
        IntPtr gateUp, int guType, IntPtr guScales, IntPtr guRowScale,
        IntPtr down, int dType, IntPtr dScales, IntPtr dRowScale,
        int experts, int hidden, int inter, int topK, int act,
        IntPtr x, int ldx, int rows, IntPtr idx, IntPtr wt,
        IntPtr order, IntPtr groups, IntPtr glu, IntPtr slots, out int mixed);

    [DllImport(Lib)]
    private static extern int amqe_moe_experts_range(IntPtr e,
        IntPtr gateUp, int guType, IntPtr guScales, IntPtr guRowScale,
        IntPtr down, int dType, IntPtr dScales, IntPtr dRowScale,
        int experts, int first, int hidden, int inter, int topK, int act,
        IntPtr x, int ldx, int rows, IntPtr idx, IntPtr wt, IntPtr local,
        IntPtr order, IntPtr groups, IntPtr glu, IntPtr slots, out int mixed);

    [DllImport(Lib)]
    private static extern int amqe_moe_experts_paired(IntPtr e,
        IntPtr gateUp, int guType, IntPtr guScales, IntPtr guRowScale,
        IntPtr down, int dType, IntPtr dScales, IntPtr dRowScale,
        int experts, int hidden, int inter, int topK, float gateCap, float upCap,
        IntPtr x, int ldx, int rows, IntPtr idx, IntPtr order, IntPtr groups, IntPtr slots);

    private const int Nvfp4 = 2, Silu = 1;
    private const float GateCap = 20f, UpCap = 15f;

    public enum Kind { Plain, RowScaled, Paired, Range }

    [Theory]
    [InlineData(64, 1100, false, Kind.Plain)]       // ~137 pairs an expert: runs of 4 blocks
    [InlineData(256, 1024, false, Kind.Plain)]      // ~32 pairs an expert: runs of 1 and 2
    [InlineData(64, 1200, true, Kind.Plain)]        // most pairs to a few experts
    [InlineData(64, 1100, false, Kind.RowScaled)]
    [InlineData(64, 1100, false, Kind.Paired)]
    [InlineData(64, 1100, true, Kind.Range)]
    [InlineData(256, 2500, false, Kind.Plain)]      // more rows than one grouping kernel holds
    [InlineData(256, 2500, true, Kind.RowScaled)]
    [InlineData(256, 2500, true, Kind.Range)]
    public void W4a4_Matches_Its_Host_Emulation(int experts, int rows, bool skewed, Kind kind)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled || amqe_moe_w4a4(-1) < 0)
        {
            return;
        }
        const int hidden = 256, inter = 128, topK = 8;
        var rng = new Random(experts * 7919 + rows + (int)kind);
        var gu = Fp4Matrix(rng, experts * 2 * inter, hidden);
        var dn = Fp4Matrix(rng, experts * hidden, inter);
        var x = new float[rows * hidden];
        for (int i = 0; i < x.Length; i++)
        {
            // Rows of different sizes, and a few large values a row, as activations have.
            x[i] = (float)((rng.NextDouble() * 2 - 1) * (1 + (i / hidden) % 5) * (rng.Next(64) == 0 ? 8 : 1));
        }
        var idx = new int[rows * topK];
        var wt = new float[rows * topK];
        for (int r = 0; r < rows; r++)
        {
            var picked = new HashSet<int>();
            for (int k = 0; k < topK; k++)
            {
                int e;
                do
                {
                    e = skewed && rng.Next(4) != 0 ? rng.Next(topK + 2) : rng.Next(experts);
                }
                while (!picked.Add(e));
                idx[r * topK + k] = e;
                wt[r * topK + k] = 1f / topK;
            }
        }
        float[]? guScale = null, dScale = null;
        if (kind == Kind.RowScaled)
        {
            guScale = Enumerable.Range(0, experts * 2 * inter).Select(_ => (float)(0.5 + rng.NextDouble())).ToArray();
            dScale = Enumerable.Range(0, experts * hidden).Select(_ => (float)(0.5 + rng.NextDouble())).ToArray();
        }
        const int first = 2;
        int count = experts / 2;

        Assert.Equal(0, amqe_create(out IntPtr engine));
        var owned = new List<IntPtr>();
        IntPtr Up<T>(T[] data) where T : unmanaged
        {
            nuint bytes = (nuint)(data.Length * Marshal.SizeOf<T>());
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
        IntPtr Scratch(long bytes)
        {
            Assert.Equal(0, amqe_alloc(out IntPtr p, (nuint)bytes));
            owned.Add(p);
            return p;
        }
        int was = amqe_moe_w4a4(-1);
        try
        {
            IntPtr dGu = Up(gu.Packed), dGuS = Up(gu.Scales), dDn = Up(dn.Packed), dDnS = Up(dn.Scales);
            IntPtr dGuR = guScale is null ? IntPtr.Zero : Up(guScale), dDnR = dScale is null ? IntPtr.Zero : Up(dScale);
            IntPtr dX = Up(x), dIdx = Up(idx), dWt = Up(wt);
            int pairs = rows * topK;
            IntPtr order = Scratch(3L * (pairs + experts) * 4), groups = Scratch(3L * (pairs + experts) * 4);
            IntPtr glu = Scratch((long)pairs * inter * 4), slots = Scratch((long)pairs * hidden * 4), local = Scratch(pairs * 4L);
            float[] Run(int w4a4)
            {
                amqe_moe_w4a4(w4a4);
                int rc, mixed = 0;
                switch (kind)
                {
                    case Kind.Paired:
                        rc = amqe_moe_experts_paired(engine, dGu, Nvfp4, dGuS, dGuR, dDn, Nvfp4, dDnS, dDnR,
                            experts, hidden, inter, topK, GateCap, UpCap, dX, hidden, rows, dIdx, order, groups, slots);
                        break;
                    case Kind.Range:
                        rc = amqe_moe_experts_range(engine, dGu, Nvfp4, dGuS, dGuR, dDn, Nvfp4, dDnS, dDnR,
                            count, first, hidden, inter, topK, Silu, dX, hidden, rows, dIdx, dWt, local, order, groups, glu, slots, out mixed);
                        break;
                    default:
                        rc = amqe_moe_experts(engine, dGu, Nvfp4, dGuS, dGuR, dDn, Nvfp4, dDnS, dDnR,
                            experts, hidden, inter, topK, Silu, dX, hidden, rows, dIdx, dWt, order, groups, glu, slots, out mixed);
                        break;
                }
                Assert.Equal(0, rc);
                Assert.Equal(0, mixed);
                var host = new float[pairs * hidden];
                var h = GCHandle.Alloc(host, GCHandleType.Pinned);
                try
                {
                    Assert.Equal(0, amqe_download(engine, h.AddrOfPinnedObject(), slots, (nuint)(host.Length * 4)));
                }
                finally
                {
                    h.Free();
                }
                return host;
            }

            var a16 = Run(0);
            var w4 = Run(1);
            var again = Run(1);
            for (int i = 0; i < w4.Length; i++)
            {
                Assert.Equal(BitConverter.SingleToInt32Bits(w4[i]), BitConverter.SingleToInt32Bits(again[i]));
            }

            // The emulation, every 5th pair of the experts this call computes.
            double errEmu = 0, errRef = 0, errA16 = 0, size = 0;
            int checkedValues = 0, off = 0;
            for (int p = 0; p < pairs; p += 5)
            {
                int e = idx[p], r = p / topK;
                if (kind == Kind.Range)
                {
                    e -= first;
                    if (e < 0 || e >= count)
                    {
                        for (int c = 0; c < hidden; c++)
                        {
                            Assert.Equal(0f, w4[p * hidden + c]);
                        }
                        continue;
                    }
                }
                var xr = new float[hidden];
                Array.Copy(x, r * hidden, xr, 0, hidden);
                var (xq, xg) = Quantize(xr);
                var hq = new float[inter];
                var hExact = new float[inter];
                for (int j = 0; j < inter; j++)
                {
                    int gRow, uRow;
                    if (kind == Kind.Paired) { gRow = e * 2 * inter + 2 * j; uRow = gRow + 1; }
                    else { gRow = e * 2 * inter + j; uRow = e * 2 * inter + inter + j; }
                    float g = (float)Dot(gu, gRow, xq) * xg, u = (float)Dot(gu, uRow, xq) * xg;
                    float gx = (float)Dot(gu, gRow, xr), ux = (float)Dot(gu, uRow, xr);
                    if (guScale is not null)
                    {
                        g *= guScale[gRow]; u *= guScale[uRow];
                        gx *= guScale[gRow]; ux *= guScale[uRow];
                    }
                    hq[j] = Glu(kind, g, u);
                    hExact[j] = Glu(kind, gx, ux);
                }
                var (hqq, hg) = Quantize(hq);
                for (int c = 0; c < hidden; c++)
                {
                    int row = e * hidden + c;
                    float want = (float)Dot(dn, row, hqq) * hg, exact = (float)Dot(dn, row, hExact);
                    if (dScale is not null) { want *= dScale[row]; exact *= dScale[row]; }
                    float got = w4[p * hidden + c];
                    Assert.True(float.IsFinite(got), $"pair {p}, column {c}: {got}");
                    double step = DotAbs(dn, row, hqq) * hg * (dScale?[row] ?? 1f);
                    errEmu += (double)(got - want) * (got - want);
                    errRef += (double)(got - exact) * (got - exact);
                    errA16 += (double)(a16[p * hidden + c] - exact) * (a16[p * hidden + c] - exact);
                    size += (double)exact * exact;
                    if (Math.Abs(got - want) > 1e-4 * step + 1e-6)
                    {
                        off++;
                    }
                    checkedValues++;
                }
            }
            Assert.True(checkedValues > 0);
            double relEmu = Math.Sqrt(errEmu / size), relRef = Math.Sqrt(errRef / size), relA16 = Math.Sqrt(errA16 / size);
            output.WriteLine($"{checkedValues} values: against the emulation rel RMS {relEmu:E2} ({off} past f32 agreement); " +
                $"against the unrounded product W4A4 {relRef:E3}, A16 {relA16:E3}");
            Assert.True(relEmu < 2e-3, $"rel RMS against the emulation {relEmu:E3}");
            Assert.True(off <= checkedValues / 50, $"{off} of {checkedValues} values past f32 agreement with the emulation");
            // Random codes and inputs are the worst case for 4-bit activations: ~15% rel RMS
            // through the plain GLU, ~26% through the softcapped one. A gross check only; the
            // cost on a real model is measured by perplexity, not here.
            Assert.True(relRef < 0.35, $"rel RMS against the unrounded product {relRef:E3}");
        }
        finally
        {
            amqe_moe_w4a4(was);
            foreach (var p in owned)
            {
                amqe_free(p);
            }
            amqe_destroy(engine);
        }
    }

    private static float Glu(Kind kind, float g, float u) => kind == Kind.Paired
        ? MathF.Tanh(g / GateCap) * GateCap / (1f + MathF.Exp(-g)) * (MathF.Tanh(u / UpCap) * UpCap)
        : g / (1f + MathF.Exp(-g)) * u;

    // ── the kernels' rounding, in f32 as they do it ─────────────────────────

    private static readonly float[] E2m1 = [0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f];

    private static float E4m3Value(int code)
    {
        int ex = (code >> 3) & 0xF, m = code & 7;
        return ex == 0 ? m / 8f * MathF.Pow(2f, -6) : (1f + m / 8f) * MathF.Pow(2f, ex - 7);
    }

    // Round to nearest E4M3 (ties to the even code), saturating at 448; non-negative input.
    private static int E4m3Code(float v)
    {
        if (!(v > 0f))
        {
            return 0;
        }
        int best = 0;
        float bestErr = float.MaxValue;
        for (int c = 0; c <= 0x7E; c++)
        {
            float err = MathF.Abs(E4m3Value(c) - v);
            if (err < bestErr || (err == bestErr && (c & 1) == 0))
            {
                best = c;
                bestErr = err;
            }
        }
        return best;
    }

    // Round to nearest E2M1 magnitude (ties to the even code), saturating at 6.
    private static float E2m1Round(float v)
    {
        float a = MathF.Abs(v);
        int best = 0;
        float bestErr = float.MaxValue;
        for (int c = 0; c < 8; c++)
        {
            float err = MathF.Abs(E2m1[c] - a);
            if (err < bestErr || (err == bestErr && (c & 1) == 0))
            {
                best = c;
                bestErr = err;
            }
        }
        return v < 0 ? -E2m1[best] : E2m1[best];
    }

    // A row as the kernels round it: the dequantized values without the row scale, and the row scale g.
    internal static (float[] Values, float G) Quantize(float[] row)
    {
        float amax = 0f;
        foreach (var v in row)
        {
            amax = MathF.Max(amax, MathF.Abs(v));
        }
        float g = amax * (1f / 2688f);
        float invG = g > 0f ? 1f / g : 0f;
        if (!float.IsFinite(invG))
        {
            invG = 0f;
        }
        var q = new float[row.Length];
        for (int b = 0; b < row.Length / 16; b++)
        {
            float m = 0f;
            for (int j = 0; j < 16; j++)
            {
                m = MathF.Max(m, MathF.Abs(row[16 * b + j]));
            }
            float sd = E4m3Value(E4m3Code(m * invG * (1f / 6f)));
            float sdg = sd * g;
            float inv = sdg > 0f ? 1f / sdg : 0f;
            if (!float.IsFinite(inv))
            {
                inv = 0f;
            }
            for (int j = 0; j < 16; j++)
            {
                q[16 * b + j] = E2m1Round(row[16 * b + j] * inv) * sd;
            }
        }
        return (q, g);
    }

    internal sealed record Fp4(byte[] Packed, byte[] Scales, int Cols);

    internal static Fp4 Fp4Matrix(Random rng, int rowCount, int cols)
    {
        var packed = new byte[(long)rowCount * cols / 2];
        rng.NextBytes(packed);
        var scales = new byte[(long)rowCount * cols / 16];
        for (int i = 0; i < scales.Length; i++)
        {
            scales[i] = (byte)(0x30 + rng.Next(16));
        }
        return new Fp4(packed, scales, cols);
    }

    private static float Element(Fp4 m, long at)
    {
        int nibble = (m.Packed[at >> 1] >> (int)((at & 1) * 4)) & 0xF;
        return E2m1[nibble & 7] * ((nibble & 8) != 0 ? -1f : 1f) * E4m3Value(m.Scales[at >> 4]);
    }

    internal static double Dot(Fp4 m, int row, float[] v)
    {
        double s = 0;
        for (int c = 0; c < m.Cols; c++)
        {
            s += (double)Element(m, (long)row * m.Cols + c) * v[c];
        }
        return s;
    }

    internal static double DotAbs(Fp4 m, int row, float[] v)
    {
        double s = 0;
        for (int c = 0; c < m.Cols; c++)
        {
            s += Math.Abs((double)Element(m, (long)row * m.Cols + c) * v[c]);
        }
        return s;
    }
}
