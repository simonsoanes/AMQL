using System.Runtime.InteropServices;
using Amql.Inference;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// A routed prompt's blocks laid out on the device (a counting sort of the pairs by
/// expert, no stream sync) against the host layout it replaces: the same blocks, runs
/// and pairs in each, so every pair's output must be the same bits. Packed NVFP4 and
/// MXFP4 experts on the fused FP4 GEMM, at shapes the arch-zoo fixtures are too small
/// to reach (its %64 gate): spread and skewed routing (runs of 2 and 4 blocks), a chunk
/// longer than one grouping (pieces), row scales, the softcapped GLU and a node's share
/// of the experts (tensor parallelism). One case is also held to an f32 reference on
/// the host. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public class MoeDevicePlanTests
{
    private const string Lib = "amql_cuda";
    [DllImport(Lib)] private static extern int amqe_create(out IntPtr engine);
    [DllImport(Lib)] private static extern void amqe_destroy(IntPtr engine);
    [DllImport(Lib)] private static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_free(IntPtr ptr);
    [DllImport(Lib)] private static extern int amqe_upload(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_download(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_moe_device_plan(int on);
    [DllImport(Lib)] private static extern int amqe_set_prefill_f32(IntPtr e, int f32);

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

    private const int Nvfp4 = 2, Mxfp4 = 3, Silu = 1;

    public enum Kind { Plain, RowScaled, Paired, Range }

    [Theory]
    [InlineData(Nvfp4, 64, 300, false, Kind.Plain)]
    [InlineData(Mxfp4, 64, 300, false, Kind.Plain)]
    [InlineData(Nvfp4, 64, 600, true, Kind.Plain)]       // most rows to a few experts: runs of 4 blocks
    [InlineData(Nvfp4, 256, 1700, false, Kind.Plain)]    // past one grouping's rows on most devices: pieces
    [InlineData(Mxfp4, 64, 400, true, Kind.RowScaled)]
    [InlineData(Nvfp4, 64, 300, false, Kind.Paired)]
    [InlineData(Nvfp4, 64, 500, true, Kind.Range)]
    public void Device_Plan_Gives_The_Host_Plans_Bits(int type, int experts, int rows, bool skewed, Kind kind)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        const int hidden = 128, inter = 64, topK = 8;
        var rng = new Random(experts * 7919 + rows + (int)kind);
        var gu = Fp4Matrix(rng, experts * 2 * inter, hidden, type);
        var dn = Fp4Matrix(rng, experts * hidden, inter, type);
        var x = new float[rows * hidden];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (float)(rng.NextDouble() * 2 - 1);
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
                    // Skewed: most pairs to the first topK + 2 experts, so they hold many blocks.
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
        int was = amqe_moe_device_plan(-1);
        try
        {
            IntPtr dGu = Up(gu.Packed), dGuS = Up(gu.Scales), dDn = Up(dn.Packed), dDnS = Up(dn.Scales);
            IntPtr dGuR = guScale is null ? IntPtr.Zero : Up(guScale), dDnR = dScale is null ? IntPtr.Zero : Up(dScale);
            IntPtr dX = Up(x), dIdx = Up(idx), dWt = Up(wt);
            int pairs = rows * topK;
            IntPtr order = Scratch(3L * (pairs + experts) * 4), groups = Scratch(3L * (pairs + experts) * 4);
            IntPtr glu = Scratch((long)pairs * inter * 4), slots = Scratch((long)pairs * hidden * 4), local = Scratch(pairs * 4L);

            // Range: this node holds experts [first, first + count) of the selection's.
            const int first = 2;
            int count = experts / 2;
            float[] Run(int devicePlan)
            {
                amqe_moe_device_plan(devicePlan);
                int rc, mixed = 0;
                switch (kind)
                {
                    case Kind.Paired:
                        rc = amqe_moe_experts_paired(engine, dGu, type, dGuS, dGuR, dDn, type, dDnS, dDnR,
                            experts, hidden, inter, topK, 20f, 15f, dX, hidden, rows, dIdx, order, groups, slots);
                        break;
                    case Kind.Range:
                        rc = amqe_moe_experts_range(engine, dGu, type, dGuS, dGuR, dDn, type, dDnS, dDnR,
                            count, first, hidden, inter, topK, Silu, dX, hidden, rows, dIdx, dWt, local, order, groups, glu, slots, out mixed);
                        break;
                    default:
                        rc = amqe_moe_experts(engine, dGu, type, dGuS, dGuR, dDn, type, dDnS, dDnR,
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

            var onHost = Run(0);
            var onDevice = Run(1);
            var again = Run(1);
            Assert.Contains(onHost, v => v != 0f);
            Assert.All(onHost, v => Assert.True(float.IsFinite(v)));
            for (int i = 0; i < onHost.Length; i++)
            {
                if (BitConverter.SingleToInt32Bits(onHost[i]) != BitConverter.SingleToInt32Bits(onDevice[i]))
                {
                    Assert.Fail($"pair {i / hidden}, column {i % hidden}: host plan {onHost[i]:R}, device plan {onDevice[i]:R}");
                }
                Assert.Equal(BitConverter.SingleToInt32Bits(onDevice[i]), BitConverter.SingleToInt32Bits(again[i]));
            }
            if (kind == Kind.Range)
            {
                // Pairs of another node's experts are left at zero.
                for (int p = 0; p < pairs; p++)
                {
                    int e = idx[p] - first;
                    if (e < 0 || e >= count)
                    {
                        Assert.Equal(0f, onDevice[p * hidden]);
                    }
                }
            }
            if (kind == Kind.Plain && type == Nvfp4 && !skewed && experts == 64)
            {
                // An f32 reference: BF16 inputs, f32 sums, the GLU rounded to BF16 as the kernels do.
                for (int p = 0; p < pairs; p += 37)
                {
                    int e = idx[p], r = p / topK;
                    var xin = new float[hidden];
                    for (int c = 0; c < hidden; c++)
                    {
                        xin[c] = Bf16(x[r * hidden + c]);
                    }
                    var act = new float[inter];
                    for (int j = 0; j < inter; j++)
                    {
                        float g = Dot(gu, e * 2 * inter + j, xin), u = Dot(gu, e * 2 * inter + inter + j, xin);
                        act[j] = Bf16(g / (1f + MathF.Exp(-g)) * u);
                    }
                    for (int c = 0; c < hidden; c++)
                    {
                        // A GLU value whose f32 sum lands the other side of a BF16 rounding
                        // moves its term by 2^-8 of itself: bounded by the terms' magnitude.
                        float want = Dot(dn, e * hidden + c, act), got = onDevice[p * hidden + c];
                        float size = DotAbs(dn, e * hidden + c, act);
                        Assert.True(MathF.Abs(want - got) <= 5e-3f * size + 1e-6f, $"pair {p}, column {c}: {got} vs reference {want} (terms {size})");
                    }
                }
            }
        }
        finally
        {
            amqe_moe_device_plan(was);
            foreach (var p in owned)
            {
                amqe_free(p);
            }
            amqe_destroy(engine);
        }
    }

    /// <summary>
    /// A prompt kept at f32 (the engine's exact prompts) takes the experts' own kernels, not the tensor cores. A chunk
    /// longer than one grouping of its experts (2,048 experts: a grouping holds at most a few hundred rows) once failed
    /// with -101; it now runs as pieces of rows. Each pair's output is held to a double-precision reference.
    /// </summary>
    [Fact]
    public void A_Prompt_At_F32_Longer_Than_One_Grouping_Runs_And_Matches_A_Reference()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        const int experts = 2048, hidden = 32, inter = 32, topK = 8, rows = 1200;
        var rng = new Random(20261229);
        var gu = Fp4Matrix(rng, experts * 2 * inter, hidden, Nvfp4);
        var dn = Fp4Matrix(rng, experts * hidden, inter, Nvfp4);
        var x = new float[rows * hidden];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (float)(rng.NextDouble() * 2 - 1);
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
                    e = rng.Next(experts);
                }
                while (!picked.Add(e));
                idx[r * topK + k] = e;
                wt[r * topK + k] = 1f / topK;
            }
        }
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
        try
        {
            Assert.Equal(0, amqe_set_prefill_f32(engine, 1));
            IntPtr dGu = Up(gu.Packed), dGuS = Up(gu.Scales), dDn = Up(dn.Packed), dDnS = Up(dn.Scales);
            IntPtr dX = Up(x), dIdx = Up(idx), dWt = Up(wt);
            int pairs = rows * topK;
            IntPtr order = Scratch(3L * (pairs + experts) * 4), groups = Scratch(3L * (pairs + experts) * 4);
            IntPtr glu = Scratch((long)pairs * inter * 4), slots = Scratch((long)pairs * hidden * 4);
            int rc = amqe_moe_experts(engine, dGu, Nvfp4, dGuS, IntPtr.Zero, dDn, Nvfp4, dDnS, IntPtr.Zero,
                experts, hidden, inter, topK, Silu, dX, hidden, rows, dIdx, dWt, order, groups, glu, slots, out int mixed);
            Assert.Equal(0, rc);
            Assert.Equal(0, mixed);
            var got = new float[pairs * hidden];
            var h = GCHandle.Alloc(got, GCHandleType.Pinned);
            try
            {
                Assert.Equal(0, amqe_download(engine, h.AddrOfPinnedObject(), slots, (nuint)(got.Length * 4)));
            }
            finally
            {
                h.Free();
            }
            // Every 7th pair, which reaches every piece: f32 inputs, the GLU as the kernels round it (BF16 at most).
            for (int p = 0; p < pairs; p += 7)
            {
                int e = idx[p], r = p / topK;
                var xin = x.AsSpan(r * hidden, hidden).ToArray();
                var act = new float[inter];
                for (int j = 0; j < inter; j++)
                {
                    float g = Dot(gu, e * 2 * inter + j, xin), u = Dot(gu, e * 2 * inter + inter + j, xin);
                    act[j] = g / (1f + MathF.Exp(-g)) * u;
                }
                for (int c = 0; c < hidden; c++)
                {
                    float want = Dot(dn, e * hidden + c, act), size = DotAbs(dn, e * hidden + c, act);
                    float have = got[p * hidden + c];
                    Assert.True(MathF.Abs(want - have) <= 5e-3f * size + 1e-5f, $"pair {p}, column {c}: {have} vs reference {want} (terms {size})");
                }
            }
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

    private sealed record Fp4(byte[] Packed, byte[] Scales, int Cols, int Type);

    // Random E2M1 codes; scales near 1 (E4M3 per 16 for NVFP4, E8M0 per 32 for MXFP4).
    private static Fp4 Fp4Matrix(Random rng, int rowCount, int cols, int type)
    {
        var packed = new byte[(long)rowCount * cols / 2];
        rng.NextBytes(packed);
        int block = type == Nvfp4 ? 16 : 32;
        var scales = new byte[(long)rowCount * cols / block];
        for (int i = 0; i < scales.Length; i++)
        {
            scales[i] = type == Nvfp4 ? (byte)(0x30 + rng.Next(16)) : (byte)(124 + rng.Next(5));
        }
        return new Fp4(packed, scales, cols, type);
    }

    private static readonly float[] E2m1 = [0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f];

    private static float Element(Fp4 m, long at)
    {
        int nibble = (m.Packed[at >> 1] >> (int)((at & 1) * 4)) & 0xF;
        float v = E2m1[nibble & 7] * ((nibble & 8) != 0 ? -1f : 1f);
        float scale;
        if (m.Type == Nvfp4)
        {
            int s = m.Scales[at >> 4];   // E4M3, normal and positive here
            scale = MathF.Pow(2f, ((s >> 3) & 0xF) - 7) * (1f + (s & 7) / 8f);
        }
        else
        {
            scale = MathF.Pow(2f, m.Scales[at >> 5] - 127);
        }
        return v * scale;
    }

    private static float Dot(Fp4 m, int row, float[] v)
    {
        double s = 0;
        for (int c = 0; c < m.Cols; c++)
        {
            s += (double)Element(m, (long)row * m.Cols + c) * v[c];
        }
        return (float)s;
    }

    private static float DotAbs(Fp4 m, int row, float[] v)
    {
        double s = 0;
        for (int c = 0; c < m.Cols; c++)
        {
            s += Math.Abs((double)Element(m, (long)row * m.Cols + c) * v[c]);
        }
        return (float)s;
    }

    private static float Bf16(float v)
    {
        uint bits = BitConverter.SingleToUInt32Bits(v);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return BitConverter.UInt32BitsToSingle(bits & 0xFFFF0000u);
    }
}
