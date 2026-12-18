using System.Diagnostics;
using System.Runtime.InteropServices;
using Amql.Inference;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// A step's experts on the tensor cores (swap-AB, amql_moe.cu moe_tc_kernel): packed
/// NVFP4 and MXFP4 experts, held to an f64 reference on the host; a pair's output the
/// same bits whatever rows share its step (decode and verify agree); a node's share of
/// the experts (tensor parallelism). AMQL_MOE_TC_BENCH=1 also times it against the
/// CUDA-core kernels at Qwen4-35B-A3B's shapes. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public class MoeTcTests(ITestOutputHelper output)
{
    private const string Lib = "amql_cuda";
    [DllImport(Lib)] private static extern int amqe_create(out IntPtr engine);
    [DllImport(Lib)] private static extern void amqe_destroy(IntPtr engine);
    [DllImport(Lib)] private static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_free(IntPtr ptr);
    [DllImport(Lib)] private static extern int amqe_upload(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_download(IntPtr e, IntPtr dst, IntPtr src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_sync(IntPtr e);
    [DllImport(Lib)] private static extern int amqe_moe_tc(int on);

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

    private const int Nvfp4 = 2, Mxfp4 = 3, Silu = 1;

    [Theory]
    [InlineData(Nvfp4, 1, false)]
    [InlineData(Nvfp4, 5, false)]
    [InlineData(Nvfp4, 8, true)]
    [InlineData(Nvfp4, 12, false)]   // two column tiles
    [InlineData(Nvfp4, 16, true)]
    [InlineData(Mxfp4, 5, false)]
    [InlineData(Mxfp4, 16, true)]
    public void Matches_The_Reference(int type, int rows, bool rowScaled)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        const int experts = 24, hidden = 512, inter = 256, topK = 8;
        var rng = new Random(type * 1000 + rows * 10 + (rowScaled ? 1 : 0));
        var m = Model.Make(rng, type, experts, hidden, inter, rowScaled);
        var x = Activations(rng, rows, hidden);
        var idx = Route(rng, rows, topK, experts, shared: true);
        using var gpu = new Gpu(m);
        int was = amqe_moe_tc(1);
        try
        {
            var got = gpu.Run(x, idx, rows, topK, out int mixed);
            Assert.Equal(0, mixed);
            for (int p = 0; p < rows * topK; p++)
            {
                var (want, size) = m.Reference(x, p / topK, idx[p]);
                for (int c = 0; c < hidden; c++)
                {
                    float g = got[p * hidden + c];
                    Assert.True(MathF.Abs(g - want[c]) <= 1e-4f * size[c] + 1e-6f,
                        $"pair {p}, column {c}: {g:R} vs reference {want[c]:R} (terms {size[c]})");
                }
            }
        }
        finally
        {
            amqe_moe_tc(was);
        }
    }

    [Fact]
    public void A_Pairs_Bits_Do_Not_Depend_On_The_Other_Rows()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        const int experts = 16, hidden = 512, inter = 256, topK = 8, rows = 12;
        var rng = new Random(77);
        var m = Model.Make(rng, Nvfp4, experts, hidden, inter, rowScaled: true);
        var x = Activations(rng, rows, hidden);
        var idx = Route(rng, rows, topK, experts, shared: true);
        using var gpu = new Gpu(m);
        int was = amqe_moe_tc(1);
        try
        {
            var all = gpu.Run(x, idx, rows, topK, out _);
            foreach (int r in new[] { 0, 3, 7, 11 })
            {
                var alone = gpu.Run(x.AsSpan(r * hidden, hidden).ToArray(), idx.AsSpan(r * topK, topK).ToArray(), 1, topK, out _);
                for (int i = 0; i < topK * hidden; i++)
                {
                    Assert.Equal(BitConverter.SingleToInt32Bits(all[r * topK * hidden + i]), BitConverter.SingleToInt32Bits(alone[i]));
                }
                // And as the first of a two-row window.
                var two = gpu.Run([.. x.AsSpan(r * hidden, hidden), .. x.AsSpan(((r + 1) % rows) * hidden, hidden)],
                    [.. idx.AsSpan(r * topK, topK), .. idx.AsSpan(((r + 1) % rows) * topK, topK)], 2, topK, out _);
                for (int i = 0; i < topK * hidden; i++)
                {
                    Assert.Equal(BitConverter.SingleToInt32Bits(alone[i]), BitConverter.SingleToInt32Bits(two[i]));
                }
            }
        }
        finally
        {
            amqe_moe_tc(was);
        }
    }

    [Fact]
    public void A_Nodes_Share_Of_The_Experts()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        const int experts = 24, hidden = 512, inter = 256, topK = 8, rows = 5, first = 4, count = 10;
        var rng = new Random(5);
        var m = Model.Make(rng, Nvfp4, experts, hidden, inter, rowScaled: false);
        var x = Activations(rng, rows, hidden);
        var idx = Route(rng, rows, topK, experts, shared: true);
        using var gpu = new Gpu(m);
        int was = amqe_moe_tc(1);
        try
        {
            var full = gpu.Run(x, idx, rows, topK, out _);
            var part = gpu.RunRange(x, idx, rows, topK, first, count, out int mixed);
            Assert.Equal(0, mixed);
            for (int p = 0; p < rows * topK; p++)
            {
                bool mine = idx[p] >= first && idx[p] < first + count;
                for (int c = 0; c < hidden; c++)
                {
                    float want = mine ? full[p * hidden + c] : 0f;
                    Assert.Equal(BitConverter.SingleToInt32Bits(want), BitConverter.SingleToInt32Bits(part[p * hidden + c]));
                }
            }
        }
        finally
        {
            amqe_moe_tc(was);
        }
    }

    // Qwen4-35B-A3B's routed experts: 256 of 2,048 by 512, eight a row. Shared routing:
    // each row keeps half the experts of the row before (as a verify window's rows do).
    [Fact]
    public void Bench_Against_The_Cuda_Core_Kernels()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled || Environment.GetEnvironmentVariable("AMQL_MOE_TC_BENCH") != "1")
        {
            return;
        }
        const int experts = 256, hidden = 2048, inter = 512, topK = 8, iters = 400;
        var rng = new Random(1);
        var m = Model.Make(rng, Nvfp4, experts, hidden, inter, rowScaled: false, packedOnly: true);
        using var gpu = new Gpu(m);
        int was = amqe_moe_tc(-1);
        try
        {
            foreach (bool shared in new[] { true, false })
            {
                var only = Environment.GetEnvironmentVariable("AMQL_MOE_TC_BENCH_ROWS");
                foreach (int rows in only is null ? new[] { 1, 2, 4, 5, 8, 12, 16 } : only.Split(',').Select(int.Parse).ToArray())
                {
                    var x = Activations(rng, rows, hidden);
                    var idx = Route(rng, rows, topK, experts, shared);
                    int distinct = idx.Distinct().Count();
                    double Time(int tc)
                    {
                        amqe_moe_tc(tc);
                        gpu.Load(x, idx);
                        for (int i = 0; i < 20; i++)
                        {
                            gpu.Launch(rows, topK);
                        }
                        Assert.Equal(0, amqe_sync(gpu.Engine));
                        var sw = Stopwatch.StartNew();
                        for (int i = 0; i < iters; i++)
                        {
                            gpu.Launch(rows, topK);
                        }
                        Assert.Equal(0, amqe_sync(gpu.Engine));
                        return sw.Elapsed.TotalMicroseconds / iters;
                    }
                    double before = Time(0), after = Time(1);
                    double bytes = distinct * (2.0 * inter * hidden + (double)hidden * inter) * (0.5 + 1.0 / 16);
                    output.WriteLine($"{(shared ? "shared" : "random")} rows {rows,2} ({distinct,3} experts): " +
                        $"CUDA cores {before,7:F1} us, tensor cores {after,7:F1} us ({before / after:F2}x, {bytes / after / 1e3:F0} GB/s)");
                }
            }
        }
        finally
        {
            amqe_moe_tc(was);
        }
    }

    private static float[] Activations(Random rng, int rows, int hidden)
    {
        var x = new float[rows * hidden];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (float)(rng.NextDouble() * 2 - 1);
        }
        return x;
    }

    // Distinct experts a row; shared: each row keeps half of the row before's.
    private static int[] Route(Random rng, int rows, int topK, int experts, bool shared)
    {
        var idx = new int[rows * topK];
        for (int r = 0; r < rows; r++)
        {
            var picked = new List<int>();
            if (shared && r > 0)
            {
                for (int k = 0; k < topK / 2; k++)
                {
                    picked.Add(idx[(r - 1) * topK + rng.Next(topK)]);
                    picked = picked.Distinct().ToList();
                }
            }
            while (picked.Count < topK)
            {
                int e = rng.Next(experts);
                if (!picked.Contains(e))
                {
                    picked.Add(e);
                }
            }
            // Shuffled, so a row's slots are not in expert order.
            picked = picked.OrderBy(_ => rng.Next()).ToList();
            for (int k = 0; k < topK; k++)
            {
                idx[r * topK + k] = picked[k];
            }
        }
        return idx;
    }

    private sealed class Model
    {
        public required int Type, Experts, Hidden, Inter;
        public required byte[] Gu, GuS, Dn, DnS;
        public float[]? GuR, DnR;

        public static Model Make(Random rng, int type, int experts, int hidden, int inter, bool rowScaled, bool packedOnly = false)
        {
            int block = type == Nvfp4 ? 16 : 32;
            byte[] Bytes(long n)
            {
                var b = new byte[n];
                rng.NextBytes(b);
                return b;
            }
            byte[] Scales(long n)
            {
                var s = new byte[n];
                for (long i = 0; i < n; i++)
                {
                    s[i] = type == Nvfp4 ? (byte)(0x30 + rng.Next(16)) : (byte)(124 + rng.Next(5));
                }
                return s;
            }
            long gu = (long)experts * 2 * inter * hidden, dn = (long)experts * hidden * inter;
            var model = new Model
            {
                Type = type, Experts = experts, Hidden = hidden, Inter = inter,
                Gu = Bytes(gu / 2), GuS = Scales(gu / block), Dn = Bytes(dn / 2), DnS = Scales(dn / block),
            };
            if (rowScaled && !packedOnly)
            {
                model.GuR = Enumerable.Range(0, experts * 2 * inter).Select(_ => (float)(0.5 + rng.NextDouble())).ToArray();
                model.DnR = Enumerable.Range(0, experts * hidden).Select(_ => (float)(0.5 + rng.NextDouble())).ToArray();
            }
            return model;
        }

        private static readonly float[] E2m1 = [0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f];

        private double Element(byte[] packed, byte[] scales, long at)
        {
            int nibble = (packed[at >> 1] >> (int)((at & 1) * 4)) & 0xF;
            double v = E2m1[nibble & 7] * ((nibble & 8) != 0 ? -1 : 1);
            if (Type == Nvfp4)
            {
                int s = scales[at >> 4];   // E4M3, normal and positive here
                return v * Math.Pow(2, ((s >> 3) & 0xF) - 7) * (1 + (s & 7) / 8.0);
            }
            return v * Math.Pow(2, scales[at >> 5] - 127);
        }

        // The pair's expert output in f64, and each output's sum of |terms| (its rounding scale).
        public (float[] Out, float[] Size) Reference(float[] x, int row, int e)
        {
            var glu = new double[Inter];
            var gluSize = new double[Inter];
            for (int j = 0; j < Inter; j++)
            {
                double g = 0, u = 0, ga = 0, ua = 0;
                long gRow = (long)e * 2 * Inter + j, uRow = gRow + Inter;
                for (int c = 0; c < Hidden; c++)
                {
                    double xv = x[row * Hidden + c];
                    double tg = Element(Gu, GuS, gRow * Hidden + c) * xv, tu = Element(Gu, GuS, uRow * Hidden + c) * xv;
                    g += tg; u += tu; ga += Math.Abs(tg); ua += Math.Abs(tu);
                }
                if (GuR is not null)
                {
                    g *= GuR[gRow]; u *= GuR[uRow]; ga *= GuR[gRow]; ua *= GuR[uRow];
                }
                double s = 1 / (1 + Math.Exp(-g));
                glu[j] = g * s * u;
                gluSize[j] = Math.Abs(g * s) * ua + ga * Math.Abs(u);   // how far the inputs' rounding moves it
            }
            var outv = new float[Hidden];
            var size = new float[Hidden];
            for (int c = 0; c < Hidden; c++)
            {
                double o = 0, a = 0;
                long dRow = (long)e * Hidden + c;
                for (int j = 0; j < Inter; j++)
                {
                    double w = Element(Dn, DnS, dRow * Inter + j);
                    o += w * glu[j];
                    a += Math.Abs(w) * (Math.Abs(glu[j]) + gluSize[j]);
                }
                double rs = DnR is null ? 1 : DnR[dRow];
                outv[c] = (float)(o * rs);
                size[c] = (float)(a * rs);
            }
            return (outv, size);
        }
    }

    private sealed class Gpu : IDisposable
    {
        private readonly List<IntPtr> _owned = [];
        private readonly Model _m;
        private readonly IntPtr _gu, _guS, _dn, _dnS, _guR, _dnR;
        private IntPtr _x, _idx, _wt, _order, _groups, _glu, _slots, _local;
        private int _cap;
        public IntPtr Engine { get; }

        public Gpu(Model m)
        {
            _m = m;
            Assert.Equal(0, amqe_create(out IntPtr engine));
            Engine = engine;
            _gu = Up(m.Gu); _guS = Up(m.GuS); _dn = Up(m.Dn); _dnS = Up(m.DnS);
            _guR = m.GuR is null ? IntPtr.Zero : Up(m.GuR);
            _dnR = m.DnR is null ? IntPtr.Zero : Up(m.DnR);
        }

        private IntPtr Up<T>(T[] data) where T : unmanaged
        {
            nuint bytes = (nuint)((long)data.Length * Marshal.SizeOf<T>());
            Assert.Equal(0, amqe_alloc(out IntPtr p, bytes));
            _owned.Add(p);
            var h = GCHandle.Alloc(data, GCHandleType.Pinned);
            try
            {
                Assert.Equal(0, amqe_upload(Engine, p, h.AddrOfPinnedObject(), bytes));
            }
            finally
            {
                h.Free();
            }
            return p;
        }

        private IntPtr Scratch(long bytes)
        {
            Assert.Equal(0, amqe_alloc(out IntPtr p, (nuint)bytes));
            _owned.Add(p);
            return p;
        }

        public void Load(float[] x, int[] idx)
        {
            int pairs = idx.Length;
            if (pairs > _cap)
            {
                _cap = 128;
                Assert.True(pairs <= _cap);
                _x = Scratch((long)_cap * _m.Hidden * 4);
                _idx = Scratch(_cap * 4L);
                _wt = Scratch(_cap * 4L);
                _order = Scratch(3L * (_cap + _m.Experts) * 4);
                _groups = Scratch(3L * (_cap + _m.Experts) * 4);
                _glu = Scratch((long)_cap * _m.Inter * 4);
                _slots = Scratch((long)_cap * _m.Hidden * 4);
                _local = Scratch(_cap * 4L);
            }
            Copy(_x, x);
            Copy(_idx, idx);
            Copy(_wt, Enumerable.Repeat(1f / 8, pairs).ToArray());
        }

        private void Copy<T>(IntPtr dst, T[] data) where T : unmanaged
        {
            var h = GCHandle.Alloc(data, GCHandleType.Pinned);
            try
            {
                Assert.Equal(0, amqe_upload(Engine, dst, h.AddrOfPinnedObject(), (nuint)((long)data.Length * Marshal.SizeOf<T>())));
            }
            finally
            {
                h.Free();
            }
        }

        public int Launch(int rows, int topK)
        {
            int rc = amqe_moe_experts(Engine, _gu, _m.Type, _guS, _guR, _dn, _m.Type, _dnS, _dnR,
                _m.Experts, _m.Hidden, _m.Inter, topK, Silu, _x, _m.Hidden, rows, _idx, _wt, _order, _groups, _glu, _slots, out int mixed);
            Assert.Equal(0, rc);
            return mixed;
        }

        private float[] Slots(int pairs)
        {
            var host = new float[pairs * _m.Hidden];
            var h = GCHandle.Alloc(host, GCHandleType.Pinned);
            try
            {
                Assert.Equal(0, amqe_download(Engine, h.AddrOfPinnedObject(), _slots, (nuint)(host.Length * 4)));
            }
            finally
            {
                h.Free();
            }
            return host;
        }

        public float[] Run(float[] x, int[] idx, int rows, int topK, out int mixed)
        {
            Load(x, idx);
            mixed = Launch(rows, topK);
            return Slots(rows * topK);
        }

        // A node holding experts [first, first + count) of the stack.
        public float[] RunRange(float[] x, int[] idx, int rows, int topK, int first, int count, out int mixed)
        {
            Load(x, idx);
            int block = _m.Type == Nvfp4 ? 16 : 32;
            long gu = (long)first * 2 * _m.Inter * _m.Hidden, dn = (long)first * _m.Hidden * _m.Inter;
            Assert.Null(_m.GuR);
            int rc = amqe_moe_experts_range(Engine, _gu + (nint)(gu / 2), _m.Type, _guS + (nint)(gu / block), IntPtr.Zero,
                _dn + (nint)(dn / 2), _m.Type, _dnS + (nint)(dn / block), IntPtr.Zero,
                count, first, _m.Hidden, _m.Inter, topK, Silu, _x, _m.Hidden, rows, _idx, _wt, _local, _order, _groups, _glu, _slots, out mixed);
            Assert.Equal(0, rc);
            return Slots(rows * topK);
        }

        public void Dispose()
        {
            foreach (var p in _owned)
            {
                amqe_free(p);
            }
            amqe_destroy(Engine);
        }
    }
}
