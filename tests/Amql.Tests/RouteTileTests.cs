using System.Runtime.InteropServices;
using Amql.Inference;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// The prompt rows' router tiled rows a block (amqe_route_tile; AMQE_MOE_ROUTE_TILE=1) against the
/// one-block-a-row kernel and a host reference in double. The tiled kernel is the one-block kernel's
/// arithmetic by construction — the same lane-strided chunks of K, the same fma sequence a lane, the
/// same tail loop, the same warp_sum butterfly, the same moe_route_pick — so every pick and every
/// weight must be the same bits. The host reference in double checks both device paths the same way:
/// f32 rounding against the double picks moves a row only where the host itself is within f32 noise
/// of its boundary. Random data, rows of different scales, both weight policies, the model's own
/// shape. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public class RouteTileTests(ITestOutputHelper output)
{
    private const string Lib = "amql_cuda";
    [DllImport(Lib)] private static extern int amqe_create(out IntPtr engine);
    [DllImport(Lib)] private static extern void amqe_destroy(IntPtr engine);
    [DllImport(Lib)] private static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_free(IntPtr ptr);
    [DllImport(Lib)] private static extern int amqe_upload(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_download(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_route_tile(int on);
    [DllImport(Lib)] private static extern int amqe_route_tile_from(int from);
    [DllImport(Lib)] private static extern int amqe_route_gemm(int on);
    [DllImport(Lib)]
    private static extern int amqe_moe_route(IntPtr e, IntPtr w, int wType, int experts, int hidden, int topK,
        IntPtr x, int ldx, int rows, float normEps, IntPtr inScale, IntPtr expertScale, int normaliseSelected,
        IntPtr idx, IntPtr wt, IntPtr inNormW, float inNormOff, float inNormEps, IntPtr normed);

    [Theory]
    [InlineData(256, 2048, 1024, 0)]      // the model's own shape and a whole chunk
    [InlineData(256, 2048, 1024, 1)]
    [InlineData(64, 512, 400, 1)]         // a smaller router, an odd row count
    [InlineData(32, 256, 17, 0)]
    public void Route_Tile_Matches_The_One_Block_Kernel_Bit_For_Bit(int experts, int hidden, int rows, int normalise)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        const int topK = 8;
        var rng = new Random(experts * 7919 + rows + normalise);
        var w = new float[experts * hidden];
        for (int i = 0; i < w.Length; i++)
        {
            w[i] = (float)((rng.NextDouble() * 2 - 1) * 0.05);
        }
        var bf16 = Array.ConvertAll(w, ToBf16);
        var x = new float[rows * hidden];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (float)((rng.NextDouble() * 2 - 1) * (1 + (i / hidden) % 5) * (rng.Next(64) == 0 ? 8 : 1));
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
        int wasOn = amqe_route_tile(-1);
        int wasFrom = amqe_route_tile_from(-1);
        int wasGemm = amqe_route_gemm(0);   // the one-block kernel is what the tiles are held to
        amqe_route_tile_from(1);       // every row count engages the tiled kernel in this test
        try
        {
            IntPtr dW = Up(bf16), dX = Up(x), dIdx = Up(new int[rows * topK]), dWt = Up(new float[rows * topK]);
            (int[] idx, float[] wt) Run(int on)
            {
                amqe_route_tile(on);
                Assert.Equal(0, amqe_moe_route(engine, dW, 0, experts, hidden, topK, dX, hidden, rows, 0f,
                    IntPtr.Zero, IntPtr.Zero, normalise, dIdx, dWt, IntPtr.Zero, 0f, 0f, IntPtr.Zero));
                var idxOut = new int[rows * topK];
                var wtOut = new float[rows * topK];
                foreach (var (data, dst) in new (Array, IntPtr)[] { (idxOut, dIdx), (wtOut, dWt) })
                {
                    var h = GCHandle.Alloc(data, GCHandleType.Pinned);
                    try
                    {
                        Assert.Equal(0, amqe_download(engine, h.AddrOfPinnedObject(), dst, (nuint)(data.Length * 4)));
                    }
                    finally
                    {
                        h.Free();
                    }
                }
                return (idxOut, wtOut);
            }

            var (blockIdx, blockWt) = Run(0);
            var (tileIdx, tileWt) = Run(1);
            var (againIdx, againWt) = Run(1);
            amqe_route_gemm(1);
            var (gemmIdx, gemmWt) = Run(0);

            // The tiled kernel is the one-block kernel's arithmetic: the same bits, both runs.
            int picksOff = 0, weightsOff = 0;
            for (int i = 0; i < tileIdx.Length; i++)
            {
                if (tileIdx[i] != blockIdx[i])
                {
                    picksOff++;
                }
                if (BitConverter.SingleToInt32Bits(tileWt[i]) != BitConverter.SingleToInt32Bits(blockWt[i]))
                {
                    weightsOff++;
                }
                Assert.Equal(tileIdx[i], againIdx[i]);
                Assert.Equal(BitConverter.SingleToInt32Bits(tileWt[i]), BitConverter.SingleToInt32Bits(againWt[i]));
            }
            Assert.Equal(0, picksOff);
            Assert.Equal(0, weightsOff);

            // The host reference, in double: both device paths make its picks except where the
            // host itself is within f32 noise of its boundary.
            int HostCheck(int[] idx, float[] wt, string what)
            {
                int rowsOff = 0;
                for (int r = 0; r < rows; r++)
                {
                    var host = HostRow(r, experts, hidden, topK, bf16, x, normalise);
                    var hostSet = new HashSet<int>(host.Select(t => t.e));
                    bool rowOff = false;
                    for (int k = 0; k < topK; k++)
                    {
                        int e = idx[r * topK + k];
                        if (hostSet.Contains(e))
                        {
                            float want = host.First(t => t.e == e).p;
                            Assert.True(Math.Abs(wt[r * topK + k] - want) <= 2e-3 + 1e-4 * Math.Abs(want),
                                $"{what} row {r}: weight of expert {e} is {wt[r * topK + k]:G5}, the host's {want:G5}");
                        }
                        else
                        {
                            double boundary = host[topK - 1].prob;
                            double displaced = Probability(bf16, x, r, e, experts, hidden);
                            Assert.True(displaced >= boundary - 1e-4 * boundary - 1e-12,
                                $"{what} row {r}: picked expert {e}, whose probability {displaced:G4} is not near the host's boundary {boundary:G4}");
                            rowOff = true;
                        }
                    }
                    rowsOff += rowOff ? 1 : 0;
                }
                output.WriteLine($"{what}: {rowsOff} of {rows} rows pick outside the host's set (all near-ties)");
                return rowsOff;
            }
            int blockOff = HostCheck(blockIdx, blockWt, "one block a row");
            int tileOff = HostCheck(tileIdx, tileWt, "route tile");
            Assert.Equal(blockOff, tileOff);
            // The f32 GEMM sums in another order: held to the host as they are, not to their bits.
            int gemmOff = HostCheck(gemmIdx, gemmWt, "route GEMM");
            Assert.True(gemmOff <= Math.Max(2, rows / 50), $"{gemmOff} rows of {rows} off under the GEMM");
            Assert.True(blockOff <= Math.Max(2, rows / 50), $"{blockOff} rows of {rows} off under the one-block kernel");
        }
        finally
        {
            amqe_route_gemm(wasGemm);
            amqe_route_tile_from(wasFrom < 1 ? -1 : wasFrom);
            amqe_route_tile(wasOn);
            foreach (var p in owned)
            {
                amqe_free(p);
            }
            amqe_destroy(engine);
        }
    }

    /// <summary>One row's picks as the host reference makes them: (expert, unscaled probability,
    /// scaled weight), highest first.</summary>
    private static (int e, double prob, float p)[] HostRow(int r, int experts, int hidden, int topK, ushort[] bf16, float[] x, int normalise)
    {
        var scores = new double[experts];
        double m = double.NegativeInfinity;
        for (int e = 0; e < experts; e++)
        {
            double s = 0;
            for (int c = 0; c < hidden; c++)
            {
                s += (double)FromBf16(bf16[e * hidden + c]) * x[r * hidden + c];
            }
            scores[e] = s;
            m = Math.Max(m, s);
        }
        var p = Array.ConvertAll(scores, v => Math.Exp(v - m));
        double sum = p.Sum();
        var picks = new (int e, double prob, float p)[topK];
        double total = 0;
        for (int k = 0; k < topK; k++)
        {
            int bestE = experts;
            double best = double.NegativeInfinity;
            for (int e = 0; e < experts; e++)
            {
                if (p[e] > best || (p[e] == best && e < bestE))
                {
                    best = p[e];
                    bestE = e;
                }
            }
            picks[k] = (bestE, best, (float)best);
            total += best;
            p[bestE] = double.NegativeInfinity;
        }
        double scale = normalise == 1 ? (total > 0 ? 1 / total : 0) : 1 / sum;
        for (int k = 0; k < topK; k++)
        {
            picks[k].Item3 = (float)(picks[k].prob * scale);
        }
        return picks;
    }

    /// <summary>The unscaled softmax probability the host reference gives an expert it did not pick.</summary>
    private static double Probability(ushort[] bf16, float[] x, int r, int e, int experts, int hidden)
    {
        var scores = new double[experts];
        double m = double.NegativeInfinity;
        for (int e2 = 0; e2 < experts; e2++)
        {
            double acc = 0;
            for (int c = 0; c < hidden; c++)
            {
                acc += (double)FromBf16(bf16[e2 * hidden + c]) * x[r * hidden + c];
            }
            scores[e2] = acc;
            m = Math.Max(m, acc);
        }
        double sum = 0;
        for (int e2 = 0; e2 < experts; e2++)
        {
            scores[e2] = Math.Exp(scores[e2] - m);
            sum += scores[e2];
        }
        return scores[e] / sum;
    }

    internal static ushort ToBf16(float v)
    {
        int bits = BitConverter.SingleToInt32Bits(v);
        return (ushort)((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
    }

    internal static float FromBf16(ushort b) => BitConverter.Int32BitsToSingle(b << 16);
}