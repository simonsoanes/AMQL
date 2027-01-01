using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Rowan (docs/rowan.md), the row-wise adaptive Nesterov optimiser of <c>amql-cli train</c>: the fused kernel against
/// its formulas in double and across the two backends (including the wide-row fallback), the constant-gradient gain
/// and the sparse-row momentum tail against independent scalar recurrences, the trust cap's semantics (floor, zero
/// init, lag against a current-norm oracle), the trainer's steps against an independent host implementation in double
/// written here from the design, pause and resume, options, a short run, and the measurements the design is judged by
/// (a quadratic A/B against AdamW on row- and column-scaled curvatures, and the optimizer kernel's own speed).
/// </summary>
public class TrainRowanTests
{
    private readonly ITestOutputHelper _output;

    public TrainRowanTests(ITestOutputHelper output) => _output = output;

    // ── helpers ──────────────────────────────────────────────────────────

    private static double[] Random(Random rng, int n, double scale = 1) =>
        Enumerable.Range(0, n).Select(_ => (rng.NextDouble() * 2 - 1) * scale).ToArray();

    private static float[] F(double[] v) => Array.ConvertAll(v, x => (float)x);

    private static Tensor Up(IBackend b, double[] v, int rows, int cols)
    {
        var t = b.Alloc(rows, cols);
        b.Upload(t, F(v));
        return t;
    }

    private static double[] Down(Tensor t) => Array.ConvertAll(t.ToArray(), x => (double)x);

    /// <summary>The largest absolute difference in units of <paramref name="unit"/>, with an f32 rounding floor.</summary>
    private static double Err(double[] a, double[] b, double unit)
    {
        double worst = 0;
        for (int i = 0; i < a.Length; i++)
        {
            worst = Math.Max(worst, (Math.Abs(a[i] - b[i]) - 1.2e-7 * Math.Abs(b[i])) / unit);
        }
        return worst;
    }

    private static double Unit(double[] v) => Math.Max(v.Max(Math.Abs), 1e-30);

    /// <summary>The step's parameters, as the kernel takes them.</summary>
    private readonly record struct Rp(double Lr, double B1, double B2, double Bias1, double Bias2, double Eps, double Trust, double Floor, double Decay);

    private static Rp Params(double lr, int step, double trust = 0.01, double b1 = 0.9, double b2 = 0.95, double eps = 1e-8, double wd = 0) =>
        new(lr, b1, b2, 1 - Math.Pow(b1, step), 1 - Math.Pow(b2, step), eps, trust, Rowan.RmsFloor, 1 - lr * wd);

    /// <summary>The host's Rowan state of one matrix weight, in double, flat row-major.</summary>
    private sealed class HostRowan
    {
        public required int M { get; init; }
        public required int N { get; init; }
        public double[] Mo = null!;
        public double[] R = null!;
        public double[] H = null!;

        public static HostRowan Of(int m, int n, double[] weights)
        {
            var h = new HostRowan { M = m, N = n, Mo = new double[m * n], R = new double[m], H = new double[m] };
            for (int j = 0; j < m; j++)
            {
                for (int c = 0; c < n; c++)
                {
                    h.H[j] += weights[j * n + c] * weights[j * n + c];
                }
            }
            return h;
        }
    }

    /// <summary>
    /// One whole step from the design's formulas, in double, sharing no code with the backends: the moments and
    /// look-ahead, the row second moment, the trust-capped scale (against the lagged h), the apply, then h from the
    /// pre-update weights. Returns the expected weights; <paramref name="lambdas"/> gets each row's λ.
    /// </summary>
    private static double[] HostStep(HostRowan h, double[] g, double[] before, Rp p, double[]? lambdas = null, bool lookahead = true)
    {
        int m = h.M, n = h.N;
        var u = new double[m * n];
        for (int j = 0; j < m; j++)
        {
            double q = 0;
            for (int c = 0; c < n; c++)
            {
                q += g[j * n + c] * g[j * n + c];
            }
            h.R[j] = p.B2 * h.R[j] + (1 - p.B2) * q / n;
            double su = 0;
            for (int c = 0; c < n; c++)
            {
                int e = j * n + c;
                h.Mo[e] = p.B1 * h.Mo[e] + (1 - p.B1) * g[e];
                u[e] = lookahead ? (p.B1 * h.Mo[e] + (1 - p.B1) * g[e]) / p.Bias1 : h.Mo[e] / p.Bias1;
                su += u[e] * u[e];
            }
            double denom = Math.Sqrt(h.R[j] / p.Bias2) + p.Eps;
            double unorm = Math.Sqrt(su);
            double lambda = 1;
            if (p.Trust > 0 && unorm > 0)
            {
                lambda = Math.Min(1, p.Trust * (Math.Sqrt(h.H[j]) + p.Floor * Math.Sqrt(n)) / (p.Lr * unorm / denom));
            }
            if (lambdas is not null)
            {
                lambdas[j] = lambda;
            }
            double s = denom > 0 ? p.Lr * lambda / denom : 0;
            double hn = 0;
            for (int c = 0; c < n; c++)
            {
                int e = j * n + c;
                hn += before[e] * before[e];
                u[e] = p.Decay * before[e] - s * u[e];
            }
            h.H[j] = hn;
        }
        return u;
    }

    private static void KernelStep(IBackend b, Tensor p, Tensor g, Tensor m, Tensor rv, Tensor hw, Rp q) =>
        b.RowanStep(p, g, m, rv, hw, (float)q.Lr, (float)q.B1, (float)q.B2, (float)q.Bias1, (float)q.Bias2,
            (float)q.Eps, (float)q.Trust, (float)q.Floor, (float)q.Decay);

    private static List<TrainSequence> Sequences(int seed = 9, int count = 24)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ =>
        {
            int n = 17 + rng.Next(8);
            var tokens = Enumerable.Range(0, n).Select(_ => rng.Next(40)).ToArray();
            return new TrainSequence(tokens, tokens.Select((_, i) => i >= 2).ToArray());
        }).ToList();
    }

    private static TrainOptions RowanOptions(int steps, double lr, double trust = 0.01) => new()
    {
        Optimizer = Optimizer.Rowan, Steps = steps, LearningRate = lr, MinLearningRate = lr, WarmupSteps = 0,
        Schedule = LrSchedule.Constant, Batch = 8, Accumulate = 1, SeqLen = 16, SaveEvery = 0, SaveMinutes = 0,
        EvalEvery = 0, Keep = 1, RowanTrust = trust,
    };

    private sealed class Loaded : IDisposable
    {
        public required Vindex3Container Container { get; init; }
        public required OperandStore Store { get; init; }
        public required TrainableModel Model { get; init; }

        public void Dispose()
        {
            Model.Dispose();
            Store.Dispose();
            Container.Dispose();
        }
    }

    private static Loaded Load(string container, IBackend? backend = null)
    {
        var c = Vindex3Container.Open(container);
        var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        return new Loaded { Container = c, Store = store, Model = new TrainableModel(plan, store, backend ?? new CpuBackend(2), new TrainSelection(), 32) };
    }

    /// <summary>The shape rule, written here: two stored dimensions, each at least 2, held whole.</summary>
    private static bool Matrix(Parameter p) =>
        p.Shape.Length == 2 && p.Shape[0] >= 2 && p.Shape[1] >= 2 && p.Updated.Length == p.Shape[0] * p.Shape[1];

    // ── 1. the fused kernel against its formulas, in double ──────────────

    [Theory]
    [InlineData(5, 7)]
    [InlineData(3, 11)]
    [InlineData(2, 2)]
    public void The_Kernel_Computes_Its_Formulas(int rows, int cols)
    {
        using var b = new CpuBackend(2);
        var rng = new Random(123 + rows * 31 + cols);
        var g0 = Random(rng, rows * cols, 0.3);
        var m0 = Random(rng, rows * cols, 0.1);
        var p0 = Random(rng, rows * cols, 0.5);
        var rv0 = Random(rng, rows, 0.05).Select(Math.Abs).ToArray();
        var hw0 = Random(rng, rows, 2).Select(Math.Abs).ToArray();
        // A rate the cap binds at, and a decay beside it.
        var q = Params(lr: 0.05, step: 4, trust: 0.01, wd: 0.1);
        var host = HostRowan.Of(rows, cols, p0);
        host.R = (double[])rv0.Clone();
        host.H = (double[])hw0.Clone();
        host.Mo = (double[])m0.Clone();
        var lambdas = new double[rows];
        var expected = HostStep(host, g0, p0, q, lambdas);
        Assert.Contains(lambdas, l => l < 1);     // the fixture must exercise the cap

        using var p = Up(b, p0, rows, cols);
        using var g = Up(b, g0, rows, cols);
        using var m = Up(b, m0, rows, cols);
        using var rv = Up(b, rv0, 1, rows);
        using var hw = Up(b, hw0, 1, rows);
        KernelStep(b, p, g, m, rv, hw, q);
        // f32 against double: the floor is the inputs' size, so a near-zero cancellation is not a failure.
        double floor = Math.Max(Unit(m0), Unit(g0));
        Assert.True(Err(Down(m), host.Mo, floor) <= 2e-6, "the momentum differs from the host's");
        Assert.True(Err(Down(p), expected, Math.Max(Unit(p0), 0.05)) <= 2e-6, "the applied weights differ from the host's");
        Assert.True(Err(Down(rv), host.R, Unit(host.R)) <= 2e-6, "r differs from the host's");
        Assert.True(Err(Down(hw), host.H, Unit(host.H)) <= 2e-6, "h differs from the host's");
        Assert.Equal(F(g0), g.ToArray());          // the gradient is read only

        // RowSquares initialise h.
        using (var sq = b.Alloc(1, rows))
        {
            b.RowSquares(p, sq);
            var want = new double[rows];
            var pm = Down(p);
            for (int j = 0; j < rows; j++)
            {
                for (int c = 0; c < cols; c++)
                {
                    want[j] += pm[j * cols + c] * pm[j * cols + c];
                }
            }
            Assert.True(Err(Down(sq), want, Unit(want)) <= 1e-6);
        }

        // A zero gradient and zero moments move nothing and divide by nothing, even with ε = 0.
        using (var pz = Up(b, p0, rows, cols))
        using (var gz = b.Zeros(rows, cols))
        using (var mz = b.Zeros(rows, cols))
        using (var rz = b.Zeros(1, rows))
        using (var hz = b.Zeros(1, rows))
        {
            KernelStep(b, pz, gz, mz, rz, hz, q with { Eps = 0, Decay = 1 });
            Assert.Equal(F(p0), pz.ToArray());
        }
        // ε = 0 with an underflowed r but live momentum: the scale is 0, not a NaN.
        using (var pz = Up(b, p0, rows, cols))
        using (var gz = b.Zeros(rows, cols))
        using (var mz = Up(b, m0, rows, cols))
        using (var rz = b.Zeros(1, rows))
        using (var hz = b.Zeros(1, rows))
        {
            KernelStep(b, pz, gz, mz, rz, hz, q with { Eps = 0, Decay = 1 });
            Assert.Equal(F(p0), pz.ToArray());
            Assert.All(Down(pz), v => Assert.True(double.IsFinite(v)));
        }
        // A zero rate moves nothing (decay 1).
        using (var pz = Up(b, p0, rows, cols))
        using (var gz = Up(b, g0, rows, cols))
        using (var mz = Up(b, m0, rows, cols))
        using (var rz = Up(b, rv0, 1, rows))
        using (var hz = Up(b, hw0, 1, rows))
        {
            KernelStep(b, pz, gz, mz, rz, hz, q with { Lr = 0, Decay = 1 });
            Assert.Equal(F(p0), pz.ToArray());
        }
    }

    // ── 2. the device against the CPU, including the wide-row fallback ───

    [Theory]
    [InlineData(6, 9)]
    [InlineData(300, 17)]       // a tall embedding's shape
    [InlineData(2, 13000)]      // wider than the shared-memory keep: the recompute path
    [InlineData(64, 64)]        // square (rows == cols): the same-width shape, no special case in the kernel
    public void The_Device_Kernel_Matches_The_Cpu(int rows, int cols)
    {
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            _output.WriteLine("skipped: no CUDA device");
            return;
        }
        using var cpu = new CpuBackend(2);
        var rng = new Random(77 + rows);
        var g0 = Random(rng, rows * cols, 0.3);
        var m0 = Random(rng, rows * cols, 0.1);
        var p0 = Random(rng, rows * cols, 0.5);
        var rv0 = Random(rng, rows, 0.05).Select(Math.Abs).ToArray();
        var hw0 = Random(rng, rows, 2).Select(Math.Abs).ToArray();
        var q = Params(lr: 0.05, step: 4, trust: 0.01, wd: 0.1);
        Tensor[] Run(IBackend b)
        {
            var p = Up(b, p0, rows, cols);
            var g = Up(b, g0, rows, cols);
            var m = Up(b, m0, rows, cols);
            var rv = Up(b, rv0, 1, rows);
            var hw = Up(b, hw0, 1, rows);
            var sq = b.Alloc(1, rows);
            b.RowSquares(p, sq);
            KernelStep(b, p, g, m, rv, hw, q);
            b.Synchronize();
            return [p, m, rv, hw, sq, g];
        }
        var cpuT = Run(cpu);
        var gpuT = Run(gpu);
        string[] names = ["p", "m", "r", "h", "rowSquares", "g (read only)"];
        for (int i = 0; i < names.Length; i++)
        {
            var a = Down(cpuT[i]);
            var c = Down(gpuT[i]);
            double e = Err(c, a, Unit(a));
            _output.WriteLine($"{rows}x{cols} {names[i]}: device vs cpu {e:G3} of its largest");
            // The elementwise arithmetic is f32 on both; only the row reductions' order differs.
            Assert.True(e <= 3e-5, $"{names[i]}: the device differs from the CPU by {e:G3} of its largest");
        }
        foreach (var t in cpuT.Concat(gpuT))
        {
            t.Dispose();
        }
    }

    [Fact]
    public void Selected_Range_Leaves_Frozen_Weights_And_Existing_Moments_Intact()
    {
        using var cpu = new CpuBackend(2);
        using var gpu = CudaBackend.TryCreate(out _);
        CheckRange(cpu);
        if (gpu is not null) CheckRange(gpu);

        static void CheckRange(IBackend b)
        {
            using var p = Up(b, [1, 2, 3, 4, 5, 6, 7, 8], 4, 2);
            using var g = Up(b, [0, 0, 1, 1, 1, 1, 0, 0], 4, 2);
            using var m = Up(b, [1, 1, 2, 2, 2, 2, 3, 3], 4, 2);
            using var v = Up(b, [1, 2, 3, 4], 1, 4);
            using var h = Up(b, [10, 20, 30, 40], 1, 4);
            b.RowanStep(p, g, m, v, h, .1f, .5f, .5f, 1, 1, 1e-8f, .01f, .01f, .99f, 1..3);
            b.Synchronize();
            Assert.Equal(new float[] { 1, 1, 1.5f, 1.5f, 1.5f, 1.5f, 3, 3 }, m.ToArray());
            Assert.Equal(new float[] { 1, 1.5f, 2, 4 }, v.ToArray());
            Assert.Equal(new float[] { 10, 25, 61, 40 }, h.ToArray());
            var weights = p.ToArray();
            Assert.Equal(new float[] { 1, 2, 7, 8 }, weights[..2].Concat(weights[6..]));
        }
    }

    // ── 3. the constant-gradient gain ────────────────────────────────────

    /// <summary>
    /// For a constant gradient G the look-ahead's gain over G is (1−β₁^(t+1))/(1−β₁ᵗ): 1.900 at step 1, 1.426 at
    /// step 2, 1.144 at step 5, 1.000 to f32 by step 20. This is the standard Nadam numerator's gain; dividing the
    /// whole numerator by 1−β₁^(t+1) instead gives unit gain at every step (the ablation variant). Checked against
    /// the kernel with the cap and decay off, epsilon accounted for.
    /// </summary>
    [Fact]
    public void The_Constant_Gradient_Gain_Is_The_Documented_One()
    {
        using var b = new CpuBackend(2);
        const int rows = 2, cols = 3;
        const double g = 0.3, lr = 1e-3, b1 = 0.9, eps = 1e-8;
        var p0 = Enumerable.Repeat(0.5, rows * cols).ToArray();
        using var p = Up(b, p0, rows, cols);
        using var gT = Up(b, Enumerable.Repeat(g, rows * cols).ToArray(), rows, cols);
        using var m = b.Zeros(rows, cols);
        using var rv = b.Zeros(1, rows);
        using var hw = b.Alloc(1, rows);
        b.RowSquares(p, hw);
        var before = p0;
        double denom = Math.Sqrt(g * g) + eps;      // r/bias2 is exactly g² for a constant gradient
        for (int t = 1; t <= 20; t++)
        {
            KernelStep(b, p, gT, m, rv, hw, Params(lr, t, trust: 0));
            if (t is not (1 or 2 or 5 or 20))
            {
                before = Down(p);
                continue;
            }
            double gain = (1 - Math.Pow(b1, t + 1)) / (1 - Math.Pow(b1, t));
            var after = Down(p);
            for (int e = 0; e < after.Length; e++)
            {
                double u = (before[e] - after[e]) / lr * denom;
                Assert.True(Math.Abs(u - gain * g) <= 2e-4 * gain * g, $"step {t}: gain {u / g:F4}, expected {gain:F4}");
            }
            // The unit-gain variant's algebra, in double: the whole numerator over 1−β₁^(t+1) is exactly G.
            double mt = (1 - Math.Pow(b1, t)) * g;
            double unit = (b1 * mt + (1 - b1) * g) / (1 - Math.Pow(b1, t + 1));
            Assert.True(Math.Abs(unit - g) <= 1e-12 * g);
            _output.WriteLine($"step {t}: look-ahead gain {gain:F4} (unit-gain variant: 1.0000)");
            before = after;
        }
    }

    // ── 4. sparse rows: the momentum tail, reactivation, decay, ε ────────

    /// <summary>
    /// Four rows of one weight against an independent scalar recurrence in double over 101 steps: a never-active
    /// row, an impulse followed by 100 zero steps, an impulse reactivated at step 61, and an always-active row.
    /// With decay (a never-active row still shrinks) and the cap on; the state is downloaded and re-uploaded at
    /// step 50 (inside the idle interval) and the run continues identically. Then the β₁² ≥ β₂ stress (the tail can
    /// grow until ε or the cap dominates) and a zero rate.
    /// </summary>
    [Fact]
    public void Sparse_Rows_Follow_The_Momentum_Tail()
    {
        using var b = new CpuBackend(2);
        const int rows = 4, cols = 5, steps = 101;
        var rng = new Random(42);
        var p0 = Random(rng, rows * cols, 0.4);
        double[] Grad(int t)
        {
            var g = new double[rows * cols];
            for (int c = 0; c < cols; c++)
            {
                if (t == 1)
                {
                    g[1 * cols + c] = 1.0;
                    g[2 * cols + c] = 1.0;
                }
                if (t == 61)
                {
                    g[2 * cols + c] = 0.5;
                }
                g[3 * cols + c] = 0.2;
            }
            return g;
        }
        var q0 = Params(lr: 1e-2, step: 1, trust: 0.01, wd: 0.1);
        var host = HostRowan.Of(rows, cols, p0);
        using var p = Up(b, p0, rows, cols);
        using var m = b.Zeros(rows, cols);
        using var rv = b.Zeros(1, rows);
        using var hw = b.Alloc(1, rows);
        b.RowSquares(p, hw);
        using var gT = b.Alloc(rows, cols);
        double worstP = 0, worstM = 0, worstR = 0, worstH = 0;
        double pUnit = Unit(p0), mUnit = 0, rUnit = 0, hUnit = Unit(host.H);
        for (int t = 1; t <= steps; t++)
        {
            var g = Grad(t);
            var before = Down(p);
            var q = q0 with { Bias1 = 1 - Math.Pow(q0.B1, t), Bias2 = 1 - Math.Pow(q0.B2, t) };
            var expected = HostStep(host, g, before, q);
            b.Upload(gT, F(g));
            KernelStep(b, p, gT, m, rv, hw, q);
            if (t == 50)
            {
                // A checkpoint inside the idle interval: the state round-trips through f32 exactly.
                var (ps, ms, rs, hs) = (p.ToArray(), m.ToArray(), rv.ToArray(), hw.ToArray());
                b.Upload(p, ps);
                b.Upload(m, ms);
                b.Upload(rv, rs);
                b.Upload(hw, hs);
            }
            var pm = Down(p);
            var mm = Down(m);
            var rm = Down(rv);
            var hm = Down(hw);
            mUnit = Math.Max(mUnit, Unit(host.Mo));
            rUnit = Math.Max(rUnit, Unit(host.R));
            worstP = Math.Max(worstP, Err(pm, expected, pUnit));
            worstM = Math.Max(worstM, Err(mm, host.Mo, mUnit));
            worstR = Math.Max(worstR, Err(rm, host.R, rUnit));
            worstH = Math.Max(worstH, Err(hm, host.H, hUnit));
            // The cap holds on every row, every step (decay's shrink beside it).
            for (int j = 0; j < rows; j++)
            {
                double moved = 0, hn = 0;
                for (int c = 0; c < cols; c++)
                {
                    double d = pm[j * cols + c] - before[j * cols + c];
                    moved += d * d;
                    hn += before[j * cols + c] * before[j * cols + c];
                }
                double allowed = q0.Trust * (Math.Sqrt(hn) + q0.Floor * Math.Sqrt(cols)) + q0.Lr * 0.1 * Math.Sqrt(hn);
                Assert.True(Math.Sqrt(moved) <= allowed * (1 + 1e-5) + 1e-9, $"step {t} row {j}: moved {Math.Sqrt(moved):G4}, allowed {allowed:G4}");
            }
        }
        _output.WriteLine($"101 steps: p {worstP:G3}, m {worstM:G3}, r {worstR:G3}, h {worstH:G3} of their units");
        Assert.True(worstP <= 5e-5 && worstM <= 5e-5 && worstR <= 5e-5 && worstH <= 5e-5, "the recurrence drifted from the host's");
        // The never-active row only decayed: its momentum and second moment are exactly zero.
        Assert.All(Down(m).Take(cols), v => Assert.Equal(0f, v));
        Assert.All(Down(rv).Take(1), v => Assert.Equal(0f, v));

        // β₁² ≥ β₂: the normalised tail can grow; it stays finite and the cap bounds every step.
        var qStress = Params(lr: 1e-2, step: 1, trust: 0.01, b1: 0.98, b2: 0.95);
        var host2 = HostRowan.Of(rows, cols, p0);
        using var p2 = Up(b, p0, rows, cols);
        using var m2 = b.Zeros(rows, cols);
        using var rv2 = b.Zeros(1, rows);
        using var hw2 = b.Alloc(1, rows);
        b.RowSquares(p2, hw2);
        double maxAbs = 0;
        for (int t = 1; t <= 200; t++)
        {
            var g = t == 1 ? Grad(1) : new double[rows * cols];
            var before = Down(p2);
            var q = qStress with { Bias1 = 1 - Math.Pow(qStress.B1, t), Bias2 = 1 - Math.Pow(qStress.B2, t) };
            var expected = HostStep(host2, g, before, q);
            b.Upload(gT, F(g));
            KernelStep(b, p2, gT, m2, rv2, hw2, q);
            var pm = Down(p2);
            maxAbs = Math.Max(maxAbs, pm.Max(Math.Abs));
            Assert.True(Err(pm, expected, pUnit) <= 5e-4, $"stress step {t} drifted");
            Assert.All(pm, v => Assert.True(double.IsFinite(v)));
        }
        _output.WriteLine($"β₁=0.98, β₂=0.95 stress: max |w| over 200 steps {maxAbs:F4} (start {pUnit:F4})");

        // Without decay a never-active row is exactly still.
        using var p3 = Up(b, p0, rows, cols);
        using var m3 = b.Zeros(rows, cols);
        using var rv3 = b.Zeros(1, rows);
        using var hw3 = b.Alloc(1, rows);
        b.RowSquares(p3, hw3);
        using var gz = b.Zeros(rows, cols);
        for (int t = 1; t <= 20; t++)
        {
            KernelStep(b, p3, gz, m3, rv3, hw3, Params(1e-2, t, trust: 0.01));
        }
        Assert.Equal(F(p0), p3.ToArray());
    }

    // ── 5. the trust cap's semantics ─────────────────────────────────────

    /// <summary>
    /// What the cap protects: the adaptive change is at most τ·(lagged row RMS + ω) in row RMS — a floor, not a
    /// uniform relative bound. A zero-initialised row learns (by at most τ·ω absolute RMS); with τ = 0 the same
    /// step is uncapped; and the lagged norm's λ against a current-norm oracle differs by O(τ), measured here.
    /// </summary>
    [Fact]
    public void The_Trust_Cap_Is_A_Floored_Relative_Bound()
    {
        using var b = new CpuBackend(2);
        const int rows = 3, cols = 8;
        var rng = new Random(7);
        var g = Random(rng, rows * cols, 0.3);
        var zero = new double[rows * cols];
        var q = Params(lr: 1e-2, step: 3, trust: 0.01);
        double allowance = q.Trust * q.Floor * Math.Sqrt(cols);   // ‖Δrow‖ for a zero row
        using (var p = Up(b, zero, rows, cols))
        using (var gT = Up(b, g, rows, cols))
        using (var m = b.Zeros(rows, cols))
        using (var rv = b.Zeros(1, rows))
        using (var hw = b.Zeros(1, rows))
        {
            KernelStep(b, p, gT, m, rv, hw, q);
            var pm = Down(p);
            for (int j = 0; j < rows; j++)
            {
                double norm = Math.Sqrt(pm.Skip(j * cols).Take(cols).Sum(v => v * v));
                Assert.True(norm > 0, "a zero row must learn");
                Assert.True(norm <= allowance * (1 + 1e-5), $"a zero row moved {norm:G4}, the floor allows {allowance:G4}");
            }
        }
        using (var p = Up(b, zero, rows, cols))
        using (var gT = Up(b, g, rows, cols))
        using (var m = b.Zeros(rows, cols))
        using (var rv = b.Zeros(1, rows))
        using (var hw = b.Zeros(1, rows))
        {
            KernelStep(b, p, gT, m, rv, hw, q with { Trust = 0 });
            var pm = Down(p);
            for (int j = 0; j < rows; j++)
            {
                double norm = Math.Sqrt(pm.Skip(j * cols).Take(cols).Sum(v => v * v));
                Assert.True(norm > allowance * 10, "with τ = 0 the step must be uncapped");
            }
        }
        // Lagged against current: 30 steps from random weights, the host's λ with h and with the current norm.
        var p0 = Random(rng, rows * cols, 0.2);
        var host = HostRowan.Of(rows, cols, p0);
        using (var p = Up(b, p0, rows, cols))
        using (var gT = Up(b, g, rows, cols))
        using (var m = b.Zeros(rows, cols))
        using (var rv = b.Zeros(1, rows))
        using (var hw = b.Alloc(1, rows))
        {
            b.RowSquares(p, hw);
            double worst = 0;
            var before = p0;
            for (int t = 1; t <= 30; t++)
            {
                var qt = q with { Bias1 = 1 - Math.Pow(q.B1, t), Bias2 = 1 - Math.Pow(q.B2, t) };
                var lagged = new double[rows];
                HostStep(host, g, before, qt, lagged);
                // The oracle: the same λ with the current pre-update norms (the host's before, not h).
                for (int j = 0; j < rows; j++)
                {
                    double hn = 0, su = 0, q2 = 0;
                    for (int c = 0; c < cols; c++)
                    {
                        hn += before[j * cols + c] * before[j * cols + c];
                    }
                    // Recompute the row's u and r as the host holds them after the step.
                    for (int c = 0; c < cols; c++)
                    {
                        double u = (qt.B1 * host.Mo[j * cols + c] + (1 - qt.B1) * g[j * cols + c]) / qt.Bias1;
                        su += u * u;
                        q2 += g[j * cols + c] * g[j * cols + c];
                    }
                    double denom = Math.Sqrt(host.R[j] / qt.Bias2) + qt.Eps;
                    double unorm = Math.Sqrt(su);
                    double current = unorm > 0
                        ? Math.Min(1, qt.Trust * (Math.Sqrt(hn) + qt.Floor * Math.Sqrt(cols)) / (qt.Lr * unorm / denom))
                        : 1;
                    worst = Math.Max(worst, Math.Abs(lagged[j] - current));
                }
                KernelStep(b, p, gT, m, rv, hw, qt);
                before = Down(p);
            }
            _output.WriteLine($"lagged vs current-norm λ over 30 steps: worst difference {worst:G3} (τ = {q.Trust})");
            Assert.True(worst <= 0.05, $"the lag moved the cap by {worst:G3}");
        }
    }

    // ── 6. the trainer against an independent host implementation ────────

    private sealed record StepCheck(int Step, double WorstUpdate, double WorstR, double WorstH, double WorstAdamW, int Bound, double MinLambda);

    /// <summary>
    /// Runs the trainer on the CPU backend and checks every step against the host. The fused kernel reads the
    /// gradient only, so both sides see the same clipped G directly.
    /// </summary>
    private List<StepCheck> CheckAgainstHost(TrainOptions o)
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        using var loaded = Load(container);
        var trainable = loaded.Model.Parameters.Trainable.ToList();
        var before = trainable.Select(p => Array.ConvertAll(p.Updated.ToArray(), x => (double)x)).ToList();
        var hosts = trainable.Select((p, i) => Matrix(p) ? HostRowan.Of((int)p.Shape[0], (int)p.Shape[1], before[i]) : null).ToList();
        var adamM = trainable.Select(p => new double[p.Elements]).ToList();
        var adamV = trainable.Select(p => new double[p.Elements]).ToList();
        var checks = new List<StepCheck>();
        var state = new TrainState { Model = "synth-hybrid", Options = o };
        void OnLog(string kind, object payload)
        {
            if (kind != "step")
            {
                return;
            }
            var record = (StepRecord)payload;
            int step = record.Step;
            double lr = record.Lr;
            var q = new Rp(lr, o.Beta1, o.Beta2, 1 - Math.Pow(o.Beta1, o.RowanUnitGain ? step + 1 : step),
                1 - Math.Pow(o.Beta2, step), o.Epsilon, o.RowanTrust, Rowan.RmsFloor, 1 - lr * o.WeightDecay);
            double worstUpdate = 0, worstR = 0, worstH = 0, worstAdam = 0;
            int bound = 0;
            double minLambda = 1;
            for (int i = 0; i < trainable.Count; i++)
            {
                var p = trainable[i];
                var after = Array.ConvertAll(p.Updated.ToArray(), x => (double)x);
                var grad = Array.ConvertAll(p.Grad!.ToArray(), x => (double)x);
                if (hosts[i] is not { } h)
                {
                    // The AdamW-stepped weights keep the standard bias correction under either gain form.
                    double adamBias1 = 1 - Math.Pow(o.Beta1, step);
                    double scale = 0;
                    var expected = new double[after.Length];
                    for (int e = 0; e < after.Length; e++)
                    {
                        adamM[i][e] = o.Beta1 * adamM[i][e] + (1 - o.Beta1) * grad[e];
                        adamV[i][e] = o.Beta2 * adamV[i][e] + (1 - o.Beta2) * grad[e] * grad[e];
                        double change = lr * (adamM[i][e] / adamBias1 / (Math.Sqrt(adamV[i][e] / q.Bias2) + o.Epsilon) + o.WeightDecay * before[i][e]);
                        expected[e] = before[i][e] - change;
                        scale = Math.Max(scale, Math.Abs(change));
                    }
                    for (int e = 0; e < after.Length; e++)
                    {
                        worstAdam = Math.Max(worstAdam, (Math.Abs(after[e] - expected[e]) - 1.2e-7 * Math.Abs(before[i][e])) / Math.Max(scale, 1e-30));
                    }
                }
                else
                {
                    var lambdas = new double[h.M];
                    var expected = HostStep(h, grad, before[i], q, lambdas);
                    bound += lambdas.Count(l => l < 1);
                    minLambda = Math.Min(minLambda, lambdas.Min());
                    for (int e = 0; e < after.Length; e++)
                    {
                        worstUpdate = Math.Max(worstUpdate, (Math.Abs(after[e] - expected[e]) - 1.2e-7 * Math.Abs(before[i][e])) / lr);
                    }
                    worstR = Math.Max(worstR, Err(Down(p.RowV!), h.R, Unit(h.R)));
                    worstH = Math.Max(worstH, Err(Down(p.RowW!), h.H, Unit(h.H)));
                }
                before[i] = after;
            }
            checks.Add(new StepCheck(step, worstUpdate, worstR, worstH, worstAdam, bound, minLambda));
        }
        var done = new Trainer(loaded.Model, state, Sequences(), [], Path.Combine(dir.Path, "run"), OnLog).Run(new PauseControl());
        Assert.True(done.Finished);
        Assert.Equal(o.Steps, checks.Count);
        foreach (var c in checks)
        {
            _output.WriteLine($"step {c.Step}: update error {c.WorstUpdate:G3} of lr, r {c.WorstR:G3}, h {c.WorstH:G3}, AdamW {c.WorstAdamW:G3}; cap bound {c.Bound} rows (min λ {c.MinLambda:G3})");
        }
        return checks;
    }

    [Theory]
    [InlineData(2e-3, 0.0)]
    [InlineData(2e-3, 0.01)]
    [InlineData(5e-3, 0.001)]
    public void Each_Step_Matches_An_Independent_Host_Rowan_In_Double(double lr, double trust)
    {
        var o = RowanOptions(steps: 8, lr, trust);
        o.WeightDecay = 0.1;
        var checks = CheckAgainstHost(o);
        Assert.True(checks.Sum(c => c.Bound) > 0 || trust == 0, "the trust cap never bound: the fixture must exercise it");
        // The trainer is f32 and the host double: the applied update agrees to about 1e-5 of lr, the row moments to
        // 1e-5 of their largest (the f32 rounding of r feeds the scale once, not cumulatively).
        foreach (var c in checks)
        {
            Assert.True(c.WorstUpdate <= 2e-3, $"step {c.Step}: an applied update differs from the host's by {c.WorstUpdate:G3} of lr");
            Assert.True(c.WorstR <= 1e-4, $"step {c.Step}: r differs from the host's by {c.WorstR:G3} of its largest");
            Assert.True(c.WorstH <= 1e-4, $"step {c.Step}: h differs from the host's by {c.WorstH:G3} of its largest");
            Assert.True(c.WorstAdamW <= 1e-4, $"step {c.Step}: an AdamW-stepped weight differs by {c.WorstAdamW:G3} of its largest change");
        }
    }

    [Fact]
    public void The_Unit_Gain_Look_Ahead_Also_Matches_The_Host()
    {
        var o = RowanOptions(steps: 8, lr: 2e-3);
        o.WeightDecay = 0.1;
        o.RowanUnitGain = true;
        var checks = CheckAgainstHost(o);
        foreach (var c in checks)
        {
            Assert.True(c.WorstUpdate <= 2e-3, $"step {c.Step}: an applied update differs from the host's by {c.WorstUpdate:G3} of lr");
            Assert.True(c.WorstR <= 1e-4 && c.WorstH <= 1e-4 && c.WorstAdamW <= 1e-4);
        }
    }

    // ── 6b. the gradient-concentration diagnostic ─────────────────────

    /// <summary>
    /// A synthetic matrix weight whose gradient is constructed to have a known concentration: one row where a
    /// single element carries almost the whole row (a high share), one perfectly uniform row (share exactly 1),
    /// and one zero-gradient row (skipped, counted as zeroed). The diagnostic must reproduce the independently
    /// computed shares to the last bit (it is pure double arithmetic over the same array the test uploaded).
    /// </summary>
    [Fact]
    public void The_Diagnostic_Measures_Gradient_Concentration()
    {
        using var b = new CpuBackend(2);
        const int rows = 4, cols = 64;
        var rng = new Random(77);
        var g = new double[rows * cols];
        // Row 0: one element dominates — share ≈ √cols (the concentrated case the factored moment is for).
        g[0 * cols + 3] = 1.0;
        for (int c = 0; c < cols; c++)
        {
            g[0 * cols + c] += (rng.NextDouble() * 2 - 1) * 0.001;
        }
        // Row 1: perfectly uniform — share exactly 1 (the "no outlier" reference).
        for (int c = 0; c < cols; c++)
        {
            g[1 * cols + c] = 0.5;
        }
        // Row 2: all zeros — skipped, counted as zeroed.
        // Row 3: mixed — a few large elements over a noise floor.
        for (int c = 0; c < cols; c++)
        {
            g[3 * cols + c] = (rng.NextDouble() * 2 - 1) * 0.01;
        }
        g[3 * cols + 5] = 2.0;
        g[3 * cols + 9] = -1.5;

        var w = SyntheticParameter(b, "diag/w", rows, cols, g);
        var rowan = new Rowan(b, [w], RowanOptions(steps: 2, lr: 1e-3));
        using (rowan)
        {
            var diag = rowan.Diagnose();
            Assert.Single(diag);
            var d = diag[0];
            Assert.Equal("synthetic/diag/w", d.Key);
            Assert.Equal((rows, cols), (d.Rows, d.Cols));
            // Three rows counted, one zeroed.
            Assert.Equal((3, 1), (d.Counted, d.Zeroed));

            // Independent reference: the same shares, computed here in double from the same gradient.
            double share(int row) =>
                Enumerable.Range(0, cols).Max(c => Math.Abs(g[row * cols + c])) /
                Math.Sqrt(Enumerable.Range(0, cols).Sum(c => g[row * cols + c] * g[row * cols + c]) / cols);
            double expected0 = share(0), expected1 = share(1), expected3 = share(3);
            double expectedMean = (expected0 + expected1 + expected3) / 3;
            Assert.Equal(expectedMean, d.MeanShare, 10);
            Assert.Equal(Math.Max(expected0, Math.Max(expected1, expected3)), d.MaxShare, 10);

            // The worst rows are reported in descending share order, with the right indices.
            Assert.Equal(3, d.Worst.Count);
            var worstByShare = d.Worst.OrderByDescending(x => x.Share).ToList();
            Assert.Equal(expected0, worstByShare[0].Share, 10);
            Assert.Equal(0, worstByShare[0].Index);
            Assert.Equal(expected3, worstByShare[1].Share, 10);
            Assert.Equal(3, worstByShare[1].Index);
            Assert.Equal(1, worstByShare[2].Index);

            // top=1 reports only the worst row.
            var top1 = rowan.Diagnose(top: 1);
            Assert.Single(top1[0].Worst);
            Assert.Equal(0, top1[0].Worst[0].Index);
        }
    }

    /// <summary>A matrix weight with the given gradient, built the way ParameterSet builds one (the Var constructor
    /// is internal, visible here through InternalsVisibleTo).</summary>
    private static Parameter SyntheticParameter(IBackend b, string key, int rows, int cols, double[] grad)
    {
        var value = b.Alloc(rows, cols);
        b.Upload(value, Enumerable.Repeat(0.1f, rows * cols).ToArray());
        var gradTensor = b.Alloc(rows, cols);
        b.Upload(gradTensor, F(grad));
        return new Parameter
        {
            Ref = new OperandRef("synthetic", key),
            Shape = [rows, cols],
            Var = new Var(value, true, gradTensor),
            Trainable = true,
            Grad = gradTensor,
        };
    }

    // ── 7. state: no dense second moment for a matrix weight ─────────────

    [Fact]
    public void Matrix_Weights_Hold_No_Dense_Second_Moment()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        void Check(IBackend b, string runDir)
        {
            using var loaded = Load(container, b);
            var trainable = loaded.Model.Parameters.Trainable.ToList();
            var o = RowanOptions(steps: 2, lr: 2e-3);
            var state = new TrainState { Model = "synth-hybrid", Options = o };
            new Trainer(loaded.Model, state, Sequences(), [], runDir, (_, _) => { }).Run(new PauseControl());
            int matrices = 0, adamws = 0;
            foreach (var p in trainable)
            {
                if (Matrix(p))
                {
                    matrices++;
                    Assert.Null(p.V);
                    Assert.NotNull(p.RowV);
                    Assert.NotNull(p.RowW);
                    Assert.Equal((1, (int)p.Shape[0]), (p.RowV!.Rows, p.RowV.Cols));
                    Assert.Equal((1, (int)p.Shape[0]), (p.RowW!.Rows, p.RowW.Cols));
                }
                else
                {
                    adamws++;
                    Assert.NotNull(p.V);
                    Assert.Null(p.RowV);
                    Assert.Null(p.RowW);
                }
            }
            Assert.True(matrices > 0 && adamws > 0);
        }
        using (var cpu = new CpuBackend(2))
        {
            Check(cpu, Path.Combine(dir.Path, "fresh"));
        }
        // And after a restore: the rowan branch allocates V only where the checkpoint has v:.
        using (var loaded = Load(container))
        {
            string latest = Trainer.LatestCheckpoint(Path.Combine(dir.Path, "fresh"))!;
            Trainer.Restore(loaded.Model, latest, moments: true);
            foreach (var p in loaded.Model.Parameters.Trainable)
            {
                Assert.Equal(Matrix(p), p.V is null);
                Assert.Equal(Matrix(p), p.RowV is not null);
            }
        }
    }

    // ── 8. pause and resume ──────────────────────────────────────────────

    private static TrainState RunTrainer(string container, string outDir, TrainOptions? fresh, int stopAfter, Action<Loaded>? end = null)
    {
        using var loaded = Load(container);
        TrainState state;
        if (fresh is null)
        {
            string latest = Trainer.LatestCheckpoint(outDir)!;
            state = Trainer.ReadState(latest);
            Trainer.Restore(loaded.Model, latest, moments: true);
        }
        else
        {
            state = new TrainState { Model = "synth-hybrid", Options = fresh };
        }
        var pause = new PauseControl();
        var trainer = new Trainer(loaded.Model, state, Sequences(), Sequences(seed: 4, count: 4), outDir, (kind, _) =>
        {
            if (kind == "step" && state.Step >= stopAfter)
            {
                pause.Request("test");
            }
        });
        var done = trainer.Run(pause);
        end?.Invoke(loaded);
        return done;
    }

    [Fact]
    public void A_Paused_And_Resumed_Run_Is_Bit_Identical_With_The_Trust_Cap()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        string straight = Path.Combine(dir.Path, "straight");
        string broken = Path.Combine(dir.Path, "broken");
        TrainOptions Options()
        {
            var o = RowanOptions(steps: 7, lr: 5e-3, trust: 0.001);
            (o.WeightDecay, o.EvalEvery, o.Schedule, o.WarmupSteps, o.MinLearningRate) = (0.01, 2, LrSchedule.Cosine, 1, 1e-4);
            return o;
        }
        float[][]? a = null, b = null;
        var s1 = RunTrainer(container, straight, Options(), 99, l => a = l.Model.Parameters.Trainable.Select(p => p.Value.ToArray()).ToArray());
        Assert.True(s1.Finished);
        var p1 = RunTrainer(container, broken, Options(), 2);
        Assert.Equal(2, p1.Step);

        // The checkpoint holds one moment of every trained weight, a second of the AdamW-stepped ones, and r and h
        // of each matrix weight — the lagged trust norms, so the resumed cap is exact.
        string checkpoint = Trainer.LatestCheckpoint(broken)!;
        using (var file = SafetensorsFile.Open(Path.Combine(checkpoint, Trainer.OptimizerFile)))
        {
            Assert.Equal(Rowan.Format, file.Metadata!["format"]);
            using var loaded = Load(container);
            int matrices = 0, adamws = 0;
            foreach (var p in loaded.Model.Parameters.Trainable)
            {
                Assert.Contains("m:" + p.Key, file.TensorNames);
                bool matrix = Matrix(p);
                Assert.Equal(!matrix, file.TensorNames.Contains("v:" + p.Key));
                Assert.Equal(matrix, file.TensorNames.Contains("rv:" + p.Key));
                Assert.Equal(matrix, file.TensorNames.Contains("wn:" + p.Key));
                matrices += matrix ? 1 : 0;
                adamws += matrix ? 0 : 1;
            }
            Assert.True(matrices > 0 && adamws > 0);
        }

        var p2 = RunTrainer(container, broken, null, 99, l => b = l.Model.Parameters.Trainable.Select(p => p.Value.ToArray()).ToArray());
        Assert.True(p2.Finished);
        Assert.Equal(Optimizer.Rowan, p2.Options.Optimizer);
        // The managed backend with two threads, every row sum one ordered sum: the two runs compute the same bits,
        // through the trust cap's lagged norms.
        Assert.Equal(s1.History.Select(h => h.Loss), p2.History.Select(h => h.Loss));
        Assert.Equal(s1.History.Select(h => h.GradNorm), p2.History.Select(h => h.GradNorm));
        Assert.Equal(s1.BestEval, p2.BestEval);
        Assert.Equal(a!.Length, b!.Length);
        for (int i = 0; i < a.Length; i++)
        {
            Assert.True(a[i].AsSpan().SequenceEqual(b[i]), $"weight {i} differs between the unbroken and the resumed run");
        }
    }

    // ── 9. options ───────────────────────────────────────────────────────

    private static TrainOptions FromCli(TrainOptions? saved, params string[] args)
    {
        var program = typeof(Amql.Cli.CliHelp).Assembly.GetType("Amql.Cli.Program")!;
        var method = program.GetMethod("TrainOptionsFrom", BindingFlags.NonPublic | BindingFlags.Static)!;
        try
        {
            return (TrainOptions)method.Invoke(null, [(string[])["container", .. args], saved])!;
        }
        catch (TargetInvocationException e) when (e.InnerException is not null)
        {
            throw e.InnerException;
        }
    }

    private static string Refused(TrainOptions? saved, params string[] args)
    {
        var e = Assert.ThrowsAny<Exception>(() => FromCli(saved, args));
        Assert.Equal("CliException", e.GetType().Name);
        return e.Message;
    }

    [Fact]
    public void The_Cli_Defaults_Validates_And_Refuses_Rowan_Options()
    {
        var rowan = FromCli(null, "--steps", "3", "--optimizer", "rowan");
        Assert.Equal(Optimizer.Rowan, rowan.Optimizer);
        // AdamW's betas and the trainer's rate: a Rowan run is drop-in comparable.
        Assert.Equal((0.9, 0.95, 1e-5, 0.01), (rowan.Beta1, rowan.Beta2, rowan.LearningRate, rowan.RowanTrust));

        var given = FromCli(null, "--optimizer", "rowan", "--rowan-trust", "0.05", "--lr", "3e-4");
        Assert.Equal((0.05, 3e-4), (given.RowanTrust, given.LearningRate));
        Assert.Equal(0, FromCli(null, "--optimizer", "rowan", "--rowan-trust", "0").RowanTrust);
        Assert.False(rowan.RowanUnitGain);
        Assert.True(FromCli(null, "--optimizer", "rowan", "--rowan-unit-gain").RowanUnitGain);
        Assert.Contains("--optimizer rowan", Refused(null, "--optimizer", "adamw", "--rowan-unit-gain"));
        // Rowan is the default, so its own options need no --optimizer.
        Assert.True(FromCli(null, "--rowan-unit-gain").RowanUnitGain);
        Assert.Equal(0.05, FromCli(null, "--rowan-trust", "0.05").RowanTrust);

        Assert.Contains("rowan", Refused(null, "--optimizer", "rowan-wrong"));
        Assert.Contains("--optimizer rowan", Refused(null, "--optimizer", "adamw", "--rowan-trust", "0.05"));
        Assert.Contains("--rowan-trust", Refused(null, "--optimizer", "rowan", "--rowan-trust", "-0.1"));
        Assert.Contains("tensor-parallel", Refused(null, "--optimizer", "rowan", "--tp", "a:1"));
        Assert.Contains("tensor-parallel", Refused(null, "--optimizer", "rowan", "--tp-local", "0,1"));
        // On-policy distillation and classify streams are ordinary gradients: allowed.
        Assert.EndsWith("teacher-container", FromCli(null, "--optimizer", "rowan", "--teacher", "teacher-container").Teacher);
        Assert.Throws<NotSupportedException>(() => Trainer.CheckRowan(new TrainOptions { Optimizer = Optimizer.Rowan }, tensorParallel: true));

        // On resume: the optimiser and the gain form are fixed; the trust cap may change (no saved state's meaning).
        var started = FromCli(null, "--optimizer", "rowan");
        Assert.Contains("cannot change", Refused(started, "--optimizer", "adamw"));
        Assert.Contains("cannot change", Refused(started, "--rowan-unit-gain"));
        Assert.Equal(0.02, FromCli(started, "--rowan-trust", "0.02").RowanTrust);
        var startedUnit = FromCli(null, "--optimizer", "rowan", "--rowan-unit-gain");
        Assert.True(FromCli(startedUnit, "--steps", "5").RowanUnitGain);

        // A state saved before Rowan existed reads its options as their defaults.
        var old = JsonSerializer.Deserialize<TrainOptions>("{}", new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase })!;
        Assert.Equal(0.01, old.RowanTrust);
        Assert.False(old.RowanUnitGain);

        // The diagnostic flags: off by default, fixed when a run starts (they change what it logs).
        Assert.False(rowan.RowanDiag);
        Assert.Equal(100, rowan.RowanDiagEvery);
        var diagOn = FromCli(null, "--optimizer", "rowan", "--rowan-diag");
        Assert.True(diagOn.RowanDiag);
        Assert.Equal(100, diagOn.RowanDiagEvery);
        Assert.Equal(25, FromCli(null, "--optimizer", "rowan", "--rowan-diag", "--rowan-diag-every", "25").RowanDiagEvery);
        Assert.Contains("--optimizer rowan", Refused(null, "--optimizer", "adamw", "--rowan-diag"));
        Assert.Contains("--optimizer rowan", Refused(null, "--optimizer", "adamw", "--rowan-diag-every", "10"));
        var diagStarted = FromCli(null, "--optimizer", "rowan", "--rowan-diag", "--rowan-diag-every", "50");
        Assert.Contains("cannot change", Refused(diagStarted, "--rowan-diag-every", "25"));
        // A run that started without the flag may not gain it on resume ("--rowan-diag" repeats it verbatim,
        // so what is refused is turning the every-n on a run that never set it); one that started with it keeps
        // its flag whatever the command line says — only a different every-n is refused.
        var plainStarted = FromCli(null, "--optimizer", "rowan");
        Assert.Contains("cannot change", Refused(plainStarted, "--rowan-diag-every", "7"));
        Assert.True(FromCli(diagStarted, "--steps", "9").RowanDiag);
        Assert.Equal(50, FromCli(diagStarted, "--steps", "9").RowanDiagEvery);
    }

    [Fact]
    public void Rowan_Is_The_Default_Except_Where_It_Is_Not_Built_And_A_Resume_Keeps_The_Optimiser_It_Started_With()
    {
        Assert.Equal(Optimizer.Rowan, FromCli(null, "--steps", "3").Optimizer);
        Assert.Equal(Optimizer.Rowan, FromCli(null, "--steps", "3", "--new").Optimizer);
        Assert.Equal(Optimizer.Rowan, FromCli(null, "--teacher", "teacher-container").Optimizer);
        Assert.Equal(Optimizer.AdamW, FromCli(null, "--optimizer", "adamw").Optimizer);
        // Where Rowan is not built, AdamW stays the default; asked for there, Rowan is still refused.
        var console = Console.Out;
        var said = new StringWriter();
        Console.SetOut(said);
        try
        {
            Assert.Equal(Optimizer.AdamW, FromCli(null, "--tp-local", "0,1").Optimizer);
        }
        finally
        {
            Console.SetOut(console);
        }
        Assert.Contains("optimiser: adamw, the default with --tp/--tp-local", said.ToString());
        Assert.Equal(Optimizer.AdamW, FromCli(null, "--precision", "bf16").Optimizer);
        Assert.Equal(Optimizer.AdamW, FromCli(null, "--optimizer-state", "8bit").Optimizer);
        Assert.Equal(Optimizer.AdamW, FromCli(null, "--nvfp4", "native").Optimizer);
        Assert.Equal(Optimizer.Rowan, FromCli(null, "--optimizer-state", "bf16").Optimizer);

        // A resumed run keeps the optimiser its checkpoint names, whichever the default is; another one is refused.
        var adamw = FromCli(null, "--optimizer", "adamw");
        Assert.Equal(Optimizer.AdamW, FromCli(adamw, "--steps", "9").Optimizer);
        Assert.Contains("cannot change", Refused(adamw, "--optimizer", "rowan"));
        var rowan = FromCli(null, "--steps", "3");
        Assert.Equal(Optimizer.Rowan, FromCli(rowan, "--steps", "9").Optimizer);
        Assert.Contains("cannot change", Refused(rowan, "--optimizer", "adamw"));
        // A checkpoint saved before the optimizer was recorded reads back as AdamW's, the optimiser it ran.
        var old = JsonSerializer.Deserialize<TrainOptions>("{}", new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase })!;
        Assert.Equal(Optimizer.AdamW, old.Optimizer);
        Assert.Equal(Optimizer.AdamW, FromCli(old, "--steps", "9").Optimizer);
    }

    // ── 10. a short run learns ───────────────────────────────────────────

    [Fact]
    public void A_Short_Run_Learns_Its_Own_Sequences()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        using var loaded = Load(container);
        var o = RowanOptions(steps: 30, lr: 2e-3);
        var state = new TrainState { Model = "synth-hybrid", Options = o };
        var losses = new List<double>();
        var done = new Trainer(loaded.Model, state, Sequences(), [], Path.Combine(dir.Path, "run"), (kind, payload) =>
        {
            if (kind == "step")
            {
                losses.Add(((StepRecord)payload).Loss);
            }
        }).Run(new PauseControl());
        Assert.True(done.Finished);
        _output.WriteLine($"loss {losses[0]:F3} → {losses[^1]:F3} over 30 steps (ln 40 = {Math.Log(40):F3})");
        Assert.True(losses[^1] < 1.0, $"the run ended at {losses[^1]:F3}");
        Assert.True(losses[^1] < losses[0] / 4, $"the loss barely moved: {losses[0]:F3} → {losses[^1]:F3}");
    }

    // ── 11. compact moments: BF16 M (docs/rowan.md, "Compact moments") ──

    /// <summary>A packed moment made from doubles: each element rounded to BF16, the halves in an f32 tensor.</summary>
    private static Tensor PackedUp(IBackend b, double[] v)
    {
        var halves = new ushort[(v.Length + 1) / 2 * 2];
        for (int i = 0; i < v.Length; i++)
        {
            halves[i] = Nvfp4Codec.EncodeBf16((float)v[i]);
        }
        var t = b.Alloc(1, (v.Length + 1) / 2);
        b.Upload(t, MemoryMarshal.Cast<ushort, float>(halves).ToArray());
        return t;
    }

    /// <summary>The packed moment's decoded values.</summary>
    private static double[] PackedDown(Tensor t, int n)
    {
        var halves = MemoryMarshal.Cast<float, ushort>(t.ToArray()).ToArray();
        return Array.ConvertAll(halves[..n], h => (double)Nvfp4Codec.DecodeBf16(h));
    }

    /// <summary>
    /// The BF16 form's step, in double with the quantisation modelled, sharing no code with the backends: M is
    /// rounded to storage as it is written and read back through it, and U is evaluated at the stored value — the
    /// state is what is quantised, the look-ahead and the trust cap see what was stored. r and h are as f32's.
    /// </summary>
    private static double[] HostStepBf16(HostRowan h, double[] g, double[] before, Rp p, double[]? lambdas = null)
    {
        int m = h.M, n = h.N;
        var u = new double[m * n];
        for (int j = 0; j < m; j++)
        {
            double q = 0;
            for (int c = 0; c < n; c++)
            {
                q += g[j * n + c] * g[j * n + c];
            }
            h.R[j] = p.B2 * h.R[j] + (1 - p.B2) * q / n;
            double su = 0;
            for (int c = 0; c < n; c++)
            {
                int e = j * n + c;
                double mi = p.B1 * h.Mo[e] + (1 - p.B1) * g[e];
                h.Mo[e] = Nvfp4Codec.DecodeBf16(Nvfp4Codec.EncodeBf16((float)mi));
                u[e] = (p.B1 * h.Mo[e] + (1 - p.B1) * g[e]) / p.Bias1;
                su += u[e] * u[e];
            }
            double denom = Math.Sqrt(h.R[j] / p.Bias2) + p.Eps;
            double unorm = Math.Sqrt(su);
            double lambda = 1;
            if (p.Trust > 0 && unorm > 0)
            {
                lambda = Math.Min(1, p.Trust * (Math.Sqrt(h.H[j]) + p.Floor * Math.Sqrt(n)) / (p.Lr * unorm / denom));
            }
            if (lambdas is not null)
            {
                lambdas[j] = lambda;
            }
            double s = denom > 0 ? p.Lr * lambda / denom : 0;
            double hn = 0;
            for (int c = 0; c < n; c++)
            {
                int e = j * n + c;
                hn += before[e] * before[e];
                u[e] = p.Decay * before[e] - s * u[e];
            }
            h.H[j] = hn;
        }
        return u;
    }

    /// <summary>
    /// The BF16 kernel against the formulas in double: the f32 arithmetic and the quantisation's rounding boundary
    /// can put one element on the far side of a BF16 step, so M is allowed to differ by one step of its own value
    /// (still asserted within 1% of the largest) and the weights by the rate's worth of such a flip — a formula
    /// error moves them by the rate itself.
    /// </summary>
    [Theory]
    [InlineData(5, 7)]
    [InlineData(6, 8)]
    public void The_Bf16_Kernel_Computes_Its_Formulas(int rows, int cols)
    {
        using var b = new CpuBackend(2);
        var rng = new Random(131 + rows * 31 + cols);
        var g0 = Random(rng, rows * cols, 0.3);
        var m0 = Random(rng, rows * cols, 0.1);
        var p0 = Random(rng, rows * cols, 0.5);
        var rv0 = Random(rng, rows, 0.05).Select(Math.Abs).ToArray();
        var hw0 = Random(rng, rows, 2).Select(Math.Abs).ToArray();
        var q = Params(lr: 0.05, step: 4, trust: 0.01, wd: 0.1);
        var host = HostRowan.Of(rows, cols, p0);
        host.R = (double[])rv0.Clone();
        host.H = (double[])hw0.Clone();
        host.Mo = Array.ConvertAll(m0, x => (double)Nvfp4Codec.DecodeBf16(Nvfp4Codec.EncodeBf16((float)x)));
        var lambdas = new double[rows];
        var expected = HostStepBf16(host, g0, p0, q, lambdas);
        Assert.Contains(lambdas, l => l < 1);     // the fixture must exercise the cap

        using var p = Up(b, p0, rows, cols);
        using var g = Up(b, g0, rows, cols);
        using var m = PackedUp(b, m0);
        using var rv = Up(b, rv0, 1, rows);
        using var hw = Up(b, hw0, 1, rows);
        b.RowanStepBf16(p, g, m, rv, hw, (float)q.Lr, (float)q.B1, (float)q.B2, (float)q.Bias1, (float)q.Bias2,
            (float)q.Eps, (float)q.Trust, (float)q.Floor, (float)q.Decay);
        double floor = Math.Max(Unit(m0), Unit(g0));
        var gotM = PackedDown(m, rows * cols);
        int flips = 0;
        for (int i = 0; i < gotM.Length; i++)
        {
            flips += gotM[i] != host.Mo[i] ? 1 : 0;
        }
        _output.WriteLine($"M: {flips} of {gotM.Length} elements on the far side of a rounding boundary");
        Assert.True(flips * 100.0 / gotM.Length <= 1, "more than 1% of M differs from the host's");
        Assert.True(Err(gotM, host.Mo, floor) <= 1e-2, "the momentum differs from the host's by more than one BF16 step");
        Assert.True(Err(Down(p), expected, Math.Max(Unit(p0), 0.05)) <= 1e-2, "the applied weights differ from the host's");
        Assert.True(Err(Down(rv), host.R, Unit(host.R)) <= 2e-6, "r differs from the host's");
        Assert.True(Err(Down(hw), host.H, Unit(host.H)) <= 2e-6, "h differs from the host's");
        Assert.Equal(F(g0), g.ToArray());          // the gradient is read only
    }

    /// <summary>The BF16 kernel on the device against the CPU's, including the wide-row recompute path: the same
    /// quantised arithmetic, so M agrees element for element except at a rounding boundary an f32 rounding of the
    /// momentum can cross (at most one BF16 step of its own value, and rare).</summary>
    [Theory]
    [InlineData(6, 9)]
    [InlineData(300, 17)]
    [InlineData(2, 13000)]      // wider than the shared-memory keep: the recompute path
    public void The_Bf16_Device_Kernel_Matches_The_Cpu(int rows, int cols)
    {
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            _output.WriteLine("skipped: no CUDA device");
            return;
        }
        using var cpu = new CpuBackend(2);
        var rng = new Random(79 + rows);
        var g0 = Random(rng, rows * cols, 0.3);
        var m0 = Random(rng, rows * cols, 0.1);
        var p0 = Random(rng, rows * cols, 0.5);
        var rv0 = Random(rng, rows, 0.05).Select(Math.Abs).ToArray();
        var hw0 = Random(rng, rows, 2).Select(Math.Abs).ToArray();
        var q = Params(lr: 0.05, step: 4, trust: 0.01, wd: 0.1);
        (Tensor P, Tensor G, Tensor M, Tensor Rv, Tensor Hw) Run(IBackend b)
        {
            var p = Up(b, p0, rows, cols);
            var g = Up(b, g0, rows, cols);
            var m = PackedUp(b, m0);
            var rv = Up(b, rv0, 1, rows);
            var hw = Up(b, hw0, 1, rows);
            b.RowanStepBf16(p, g, m, rv, hw, (float)q.Lr, (float)q.B1, (float)q.B2, (float)q.Bias1, (float)q.Bias2,
                (float)q.Eps, (float)q.Trust, (float)q.Floor, (float)q.Decay);
            b.Synchronize();
            return (p, g, m, rv, hw);
        }
        var c = Run(cpu);
        var d = Run(gpu);
        var cm = PackedDown(c.M, rows * cols);
        var dm = PackedDown(d.M, rows * cols);
        int flips = 0;
        for (int i = 0; i < cm.Length; i++)
        {
            flips += cm[i] != dm[i] ? 1 : 0;
        }
        _output.WriteLine($"{rows}x{cols} M: {flips} of {cm.Length} elements on the far side of a rounding boundary; " +
                          $"p {Err(Down(d.P), Down(c.P), Unit(Down(c.P))):G3}, r {Err(Down(d.Rv), Down(c.Rv), Unit(Down(c.Rv))):G3}, " +
                          $"h {Err(Down(d.Hw), Down(c.Hw), Unit(Down(c.Hw))):G3} of their largest");
        Assert.True(flips * 100.0 / cm.Length <= 1, $"M: {flips} of {cm.Length} elements differ across the backends");
        for (int i = 0; i < cm.Length; i++)
        {
            Assert.True(Math.Abs(cm[i] - dm[i]) <= Math.Pow(2, -7) * Math.Max(Math.Abs(cm[i]), Math.Abs(dm[i])),
                $"M[{i}]: {dm[i]:R} against {cm[i]:R}, more than one BF16 step apart");
        }
        Assert.True(Err(Down(d.P), Down(c.P), Unit(Down(c.P))) <= 5e-3, "the applied weights differ across the backends");
        Assert.True(Err(Down(d.Rv), Down(c.Rv), Unit(Down(c.Rv))) <= 3e-5, "r differs across the backends");
        Assert.True(Err(Down(d.Hw), Down(c.Hw), Unit(Down(c.Hw))) <= 3e-5, "h differs across the backends");
        foreach (var t in new[] { (Tensor)c.P, c.G, c.M, c.Rv, c.Hw, d.P, d.G, d.M, d.Rv, d.Hw })
        {
            t.Dispose();
        }
    }

    /// <summary>
    /// A run under <c>--optimizer-state bf16</c>: the matrices the rule packs hold their M as halves (no V), the
    /// small weights and the tables read by rows keep f32, the checkpoint writes the packed bytes under a
    /// <c>state_format</c> key, and a pause and resume is bit-identical with the unbroken run — the state round-trips
    /// exactly through its packed form.
    /// </summary>
    [Fact]
    public void The_Trainer_Packs_Bf16_Moments_Checkpoints_Them_And_Resumes_Bit_Identically()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        string straight = Path.Combine(dir.Path, "straight");
        string broken = Path.Combine(dir.Path, "broken");
        TrainOptions Options()
        {
            var o = RowanOptions(steps: 7, lr: 5e-3, trust: 0.001);
            (o.WeightDecay, o.EvalEvery, o.Schedule, o.WarmupSteps, o.MinLearningRate, o.OptimizerState) =
                (0.01, 2, LrSchedule.Cosine, 1, 1e-4, StateFormat.Bf16);
            return o;
        }
        float[][]? a = null, b = null;
        var s1 = RunTrainer(container, straight, Options(), 99, l => a = l.Model.Parameters.Trainable.Select(p => p.Value.ToArray()).ToArray());
        Assert.True(s1.Finished);
        void CheckPacked(TrainableModel model)
        {
            int packed = 0;
            foreach (var p in model.Parameters.Trainable)
            {
                bool matrix = Matrix(p);
                bool pack = matrix && p.Elements >= ParameterSet.CompactMinimum && !p.FullMoments;
                if (pack)
                {
                    packed++;
                    Assert.Equal(StateFormat.Bf16, p.MomentFormat);
                    Assert.Equal((1, (int)((p.Elements + 1) / 2)), (p.M!.Rows, p.M.Cols));
                    Assert.Null(p.V);
                }
                else
                {
                    Assert.Equal(StateFormat.F32, p.MomentFormat);
                    Assert.Equal((p.Value.Rows, p.Value.Cols), (p.M!.Rows, p.M.Cols));
                }
            }
            Assert.True(packed > 0, "the fixture packed nothing: the rule needs a matrix of 4096 elements or more");
        }
        var p1 = RunTrainer(container, broken, Options(), 2, l => CheckPacked(l.Model));
        Assert.Equal(2, p1.Step);

        string checkpoint = Trainer.LatestCheckpoint(broken)!;
        using (var file = SafetensorsFile.Open(Path.Combine(checkpoint, Trainer.OptimizerFile)))
        {
            Assert.Equal(Rowan.Format, file.Metadata!["format"]);
            Assert.Equal(nameof(StateFormat.Bf16), file.Metadata["state_format"]);
            using var loaded = Load(container);
            foreach (var p in loaded.Model.Parameters.Trainable)
            {
                var info = file.Tensors["m:" + p.Key];
                bool matrix = Matrix(p);
                bool pack = matrix && p.Elements >= ParameterSet.CompactMinimum && !p.FullMoments;
                Assert.Equal(pack ? Dtype.U8 : Dtype.F32, info.Dtype);
                Assert.Equal(!matrix, file.TensorNames.Contains("v:" + p.Key));
                if (matrix)
                {
                    Assert.Equal(Dtype.F32, file.Tensors["rv:" + p.Key].Dtype);
                    Assert.Equal(Dtype.F32, file.Tensors["wn:" + p.Key].Dtype);
                }
            }
        }

        var p2 = RunTrainer(container, broken, null, 99, l =>
        {
            CheckPacked(l.Model);
            b = l.Model.Parameters.Trainable.Select(p => p.Value.ToArray()).ToArray();
        });
        Assert.True(p2.Finished);
        Assert.Equal(Optimizer.Rowan, p2.Options.Optimizer);
        Assert.Equal(StateFormat.Bf16, p2.Options.OptimizerState);
        Assert.Equal(s1.History.Select(h => h.Loss), p2.History.Select(h => h.Loss));
        Assert.Equal(s1.History.Select(h => h.GradNorm), p2.History.Select(h => h.GradNorm));
        Assert.Equal(s1.BestEval, p2.BestEval);
        Assert.Equal(a!.Length, b!.Length);
        for (int i = 0; i < a.Length; i++)
        {
            Assert.True(a[i].AsSpan().SequenceEqual(b[i]), $"weight {i} differs between the unbroken and the resumed run");
        }
    }

    /// <summary>What a compact state refuses under Rowan: 8-bit blockwise (the next rung, not built), a β₁ whose
    /// momentum would not decay in BF16 (as AdamW's β₂ check refuses v's), and another optimiser altogether. The
    /// defaults (β₁ 0.9, β₂ 0.95) pass.</summary>
    [Theory]
    [InlineData(0.9, 0.95, StateFormat.Bf16, false)]
    [InlineData(0.999, 0.95, StateFormat.Bf16, true)]
    [InlineData(0.9, 0.95, StateFormat.Blockwise8, true)]
    [InlineData(0.9, 0.95, StateFormat.F32, false)]
    public void Compact_Moments_Are_Refused_Where_The_State_Would_Not_Decay(double beta1, double beta2, StateFormat state, bool refused)
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        using var loaded = Load(container);
        var o = RowanOptions(steps: 1, lr: 2e-3);
        (o.Beta1, o.Beta2, o.OptimizerState) = (beta1, beta2, state);
        var stateFile = new TrainState { Model = "synth-hybrid", Options = o };
        Trainer Make() => new(loaded.Model, stateFile, Sequences(), [], Path.Combine(dir.Path, "out"), (_, _) => { });
        if (refused)
        {
            var e = Assert.Throws<NotSupportedException>(Make);
            _output.WriteLine(e.Message);
            Assert.Contains(state == StateFormat.Blockwise8 ? "8-bit" : "beta1", e.Message);
        }
        else
        {
            Assert.True(Make().Run(new PauseControl()).Finished);
        }
    }

    /// <summary>The gate on the other optimisers keeps its meaning: a compact state is AdamW's and Rowan's.</summary>
    [Fact]
    public void A_Compact_State_Is_Refused_For_The_Other_Optimisers()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        using var loaded = Load(container);
        var o = RowanOptions(steps: 1, lr: 2e-3);
        o.Optimizer = Optimizer.Sven;
        o.OptimizerState = StateFormat.Bf16;
        var stateFile = new TrainState { Model = "synth-hybrid", Options = o };
        var e = Assert.Throws<NotSupportedException>(() => new Trainer(loaded.Model, stateFile, Sequences(), [], Path.Combine(dir.Path, "out"), (_, _) => { }));
        Assert.Contains("sven", e.Message);
    }

    // ── 12. the quadratic A/B against AdamW ──────────────────────────────

    /// <summary>
    /// Ill-conditioned quadratics whose curvature varies across rows (the structure the row moment captures) and,
    /// as the honest counterpart, across columns within each row (where one shared row scale must hurt):
    /// f(W) = ½ Σ s ‖W − T‖², s geometric from 1 to 1000, the start one unit of noise from the target. AdamW, Rowan
    /// (cap off, cap on, and the unit-gain look-ahead variant with the cap on) each at four rates, 600 steps: the
    /// first step at which the loss is 1% of the start's. Prints the table; asserts only finiteness and that both
    /// optimisers converge at some rate on the row-scaled problem.
    /// </summary>
    [Fact]
    public void Quadratic_A_B_Against_AdamW()
    {
        const int m = 32, n = 64, cap = 600;
        var rng = new Random(2026);
        var target = Random(rng, m * n);
        var start = Enumerable.Range(0, m * n).Select(i => target[i] + rng.NextDouble() * 2 - 1).ToArray();
        var sRow = Enumerable.Range(0, m).Select(j => Math.Pow(10, 3.0 * j / (m - 1))).ToArray();
        var sCol = Enumerable.Range(0, n).Select(c => Math.Pow(10, 3.0 * c / (n - 1))).ToArray();
        double Loss(double[] w, bool rows)
        {
            double l = 0;
            for (int j = 0; j < m; j++)
            {
                for (int c = 0; c < n; c++)
                {
                    double e = w[j * n + c] - target[j * n + c];
                    l += 0.5 * (rows ? sRow[j] : sCol[c]) * e * e;
                }
            }
            return l;
        }
        double initial = Loss(start, true), goal = initial / 100;
        _output.WriteLine($"quadratic: initial loss {initial:F0}, goal {goal:F1} (1%), {cap} steps a rate");
        var results = new List<(string Structure, string Method, double Lr, int Steps, double Final)>();
        using var b = new CpuBackend(4);
        foreach (bool rowScaled in new[] { true, false })
        {
            string structure = rowScaled ? "rows" : "cols";
            foreach (string method in new[] { "adamw", "rowan", "rowan+trust", "rowan-unit+trust", "rowan-nolook+trust" })
            {
                foreach (double lr in new[] { 0.003, 0.01, 0.03, 0.1 })
                {
                    if (method == "rowan-nolook+trust")
                    {
                        // The ablation's plain bias-corrected row momentum (no look-ahead), host-side in double.
                        var host = HostRowan.Of(m, n, start);
                        var wh = (double[])start.Clone();
                        int reachedN = -1;
                        double lossN = initial;
                        for (int t = 1; t <= cap; t++)
                        {
                            var gh = new double[m * n];
                            for (int j = 0; j < m; j++)
                            {
                                for (int c = 0; c < n; c++)
                                {
                                    gh[j * n + c] = (rowScaled ? sRow[j] : sCol[c]) * (wh[j * n + c] - target[j * n + c]);
                                }
                            }
                            wh = HostStep(host, gh, wh, Params(lr, t, trust: 0.01), lookahead: false);
                            if (t % 5 == 0 || t == cap)
                            {
                                lossN = Loss(wh, rowScaled);
                                if (reachedN < 0 && lossN <= goal)
                                {
                                    reachedN = t;
                                }
                                if (!double.IsFinite(lossN))
                                {
                                    break;
                                }
                            }
                        }
                        results.Add((structure, method, lr, reachedN, lossN));
                        _output.WriteLine($"{structure} {method,-17} lr {lr,-6}: {(reachedN < 0 ? $"not in {cap}" : $"{reachedN} steps"),-12} final {lossN:F1}  (host, double)");
                        continue;
                    }
                    using var w = Up(b, start, m, n);
                    using var g = b.Alloc(m, n);
                    using var mo = b.Zeros(m, n);
                    using var v = b.Zeros(m, n);
                    using var rv = b.Zeros(1, m);
                    using var hw = b.Alloc(1, m);
                    b.RowSquares(w, hw);
                    var grad = new float[m * n];
                    int reached = -1;
                    double loss = initial;
                    for (int t = 1; t <= cap; t++)
                    {
                        var wd = Down(w);
                        for (int j = 0; j < m; j++)
                        {
                            for (int c = 0; c < n; c++)
                            {
                                grad[j * n + c] = (float)((rowScaled ? sRow[j] : sCol[c]) * (wd[j * n + c] - target[j * n + c]));
                            }
                        }
                        b.Upload(g, grad);
                        float bias1 = (float)(1 - Math.Pow(0.9, method == "rowan-unit+trust" ? t + 1 : t));
                        float bias2 = (float)(1 - Math.Pow(0.95, t));
                        if (method == "adamw")
                        {
                            b.AdamW(w, g, mo, v, (float)lr, 0.9f, 0.95f, 1e-8f, 0f, bias1, bias2);
                        }
                        else
                        {
                            b.RowanStep(w, g, mo, rv, hw, (float)lr, 0.9f, 0.95f, bias1, bias2, 1e-8f,
                                method == "rowan" ? 0f : 0.01f, Rowan.RmsFloor, 1f);
                        }
                        if (t % 5 == 0 || t == cap)
                        {
                            loss = Loss(Down(w), rowScaled);
                            if (reached < 0 && loss <= goal)
                            {
                                reached = t;
                            }
                            if (!double.IsFinite(loss))
                            {
                                break;
                            }
                        }
                    }
                    results.Add((structure, method, lr, reached, loss));
                    _output.WriteLine($"{structure} {method,-17} lr {lr,-6}: {(reached < 0 ? $"not in {cap}" : $"{reached} steps"),-12} final {loss:F1}");
                }
            }
        }
        Assert.All(results, r => Assert.True(double.IsFinite(r.Final), $"{r.Structure} {r.Method} at {r.Lr} diverged to {r.Final}"));
        Assert.Contains(results, r => r.Structure == "rows" && r.Method == "adamw" && r.Steps > 0);
        Assert.Contains(results, r => r.Structure == "rows" && r.Method.StartsWith("rowan") && r.Steps > 0);
        int Best(string structure, string method) => results.Where(r => r.Structure == structure && r.Method == method && r.Steps > 0)
            .Select(r => r.Steps).DefaultIfEmpty(int.MaxValue).Min();
        foreach (string structure in new[] { "rows", "cols" })
        {
            _output.WriteLine($"{structure}: best steps to 1% — adamw {Best(structure, "adamw")}, rowan {Best(structure, "rowan")}, " +
                              $"rowan+trust {Best(structure, "rowan+trust")}, rowan-unit+trust {Best(structure, "rowan-unit+trust")}, " +
                              $"rowan-nolook+trust {Best(structure, "rowan-nolook+trust")}");
        }
    }

    // ── 13. the optimizer kernel's own speed ─────────────────────────────

    /// <summary>
    /// One AdamW kernel against Rowan's fused one on the same weight, both backends, three shapes (a square
    /// projection, a tall embedding, a narrow matrix): the per-step optimizer cost in isolation. Prints the
    /// milliseconds; asserts only that the results are finite.
    /// </summary>
    [Fact]
    public void The_Optimizer_Kernel_Speed_Against_AdamW()
    {
        const int iters = 40;
        var rng = new Random(5);
        foreach (var backend in new IBackend?[] { new CpuBackend(), CudaBackend.TryCreate(out _) })
        {
            if (backend is null)
            {
                _output.WriteLine("skipped CUDA: no device");
                continue;
            }
            using (backend)
            {
                foreach (var (rows, cols) in new[] { (2048, 2048), (16384, 1024), (64, 64) })
                {
                    var data = Random(rng, rows * cols, 0.1);
                    using var p = backend.Alloc(rows, cols);
                    using var g = backend.Alloc(rows, cols);
                    using var m = backend.Zeros(rows, cols);
                    using var v = backend.Zeros(rows, cols);
                    using var rv = backend.Zeros(1, rows);
                    using var hw = backend.Alloc(1, rows);
                    backend.Upload(p, F(data));
                    backend.Upload(g, F(data));
                    backend.RowSquares(p, hw);
                    backend.Synchronize();
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    for (int i = 0; i < iters; i++)
                    {
                        backend.AdamW(p, g, m, v, 1e-5f, 0.9f, 0.95f, 1e-8f, 0f, 0.5f, 0.3f);
                    }
                    backend.Synchronize();
                    double adamw = sw.Elapsed.TotalMilliseconds / iters;
                    sw.Restart();
                    for (int i = 0; i < iters; i++)
                    {
                        backend.RowanStep(p, g, m, rv, hw, 1e-5f, 0.9f, 0.95f, 0.5f, 0.3f, 1e-8f, 0.01f, Rowan.RmsFloor, 1f);
                    }
                    backend.Synchronize();
                    double rowan = sw.Elapsed.TotalMilliseconds / iters;
                    _output.WriteLine($"{backend.Describe()}: {rows}x{cols}, AdamW {adamw:F3} ms a step, Rowan {rowan:F3} ms ({adamw / rowan:F2}x)");
                    Assert.All(p.ToArray(), x => Assert.True(float.IsFinite(x)));
                }
            }
        }
    }
}
