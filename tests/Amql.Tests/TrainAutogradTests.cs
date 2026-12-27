using Amql.Train;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// Every differentiable operation's backward against central differences of its
/// forward (on the managed backend), and the CUDA backend against the managed one.
/// </summary>
public partial class TrainAutogradTests
{
    private static readonly CpuBackend Cpu = new(threads: 2);

    /// <summary>One op under test: its inputs' shapes and how to draw their values.</summary>
    private sealed record Case(string Name, (int Rows, int Cols)[] Shapes, Func<Tape, Var[], Var> Op,
        Func<int, int, Random, float>? Draw = null, int[]? Frozen = null);

    private static float[][] Inputs(Case c, int seed)
    {
        var rng = new Random(seed);
        return c.Shapes.Select((s, i) =>
        {
            var v = new float[s.Rows * s.Cols];
            for (int j = 0; j < v.Length; j++)
            {
                v[j] = c.Draw?.Invoke(i, j, rng) ?? (float)(rng.NextDouble() * 2 - 1);
            }
            return v;
        }).ToArray();
    }

    /// <summary>Σ y ⊙ R and, with gradients, each input's gradient.</summary>
    private static (double Loss, float[][]? Grads, float[] Output) Run(IBackend b, Case c, float[][] inputs, float[]? r, bool grads)
    {
        using var tape = new Tape(b) { Recording = grads };
        var vars = c.Shapes.Select((s, i) =>
        {
            var t = b.Alloc(s.Rows, s.Cols);
            b.Upload(t, inputs[i]);
            bool frozen = c.Frozen?.Contains(i) ?? false;
            return tape.Leaf(t, requiresGrad: grads && !frozen);
        }).ToArray();
        var y = c.Op(tape, vars);
        var output = y.Value.ToArray();
        r ??= output.Select((_, i) => (float)Math.Sin(i * 0.7 + 0.3)).ToArray();
        double loss = 0;
        for (int i = 0; i < output.Length; i++)
        {
            loss += (double)output[i] * r[i];
        }
        if (!grads)
        {
            return (loss, null, output);
        }
        var seed = b.Alloc(y.Rows, y.Cols);
        b.Upload(seed, r);
        tape.Backward(y, rootGrad: seed);
        seed.Dispose();
        var g = vars.Select(v => v.Grad?.ToArray() ?? new float[v.Value.Length]).ToArray();
        return (loss, g, output);
    }

    private static void GradCheck(Case c, int samples = 6, double h = 1e-2)
    {
        var inputs = Inputs(c, 17);
        var first = Run(Cpu, c, inputs, null, grads: true);
        var r = first.Output.Select((_, i) => (float)Math.Sin(i * 0.7 + 0.3)).ToArray();
        var rng = new Random(5);
        for (int i = 0; i < inputs.Length; i++)
        {
            if (c.Frozen?.Contains(i) ?? false)
            {
                continue;
            }
            for (int s = 0; s < Math.Min(samples, inputs[i].Length); s++)
            {
                int j = rng.Next(inputs[i].Length);
                float keep = inputs[i][j];
                inputs[i][j] = (float)(keep + h);
                double up = Run(Cpu, c, inputs, r, false).Loss;
                inputs[i][j] = (float)(keep - h);
                double down = Run(Cpu, c, inputs, r, false).Loss;
                inputs[i][j] = keep;
                double numeric = (up - down) / (2 * h);
                double analytic = first.Grads![i][j];
                double tol = 2e-2 + 3e-2 * Math.Abs(numeric);
                Assert.True(Math.Abs(numeric - analytic) <= tol,
                    $"{c.Name}: input {i}[{j}] analytic {analytic:G6} numeric {numeric:G6}");
            }
        }
    }

    private static CudaBackend? Gpu()
    {
        var gpu = CudaBackend.TryCreate(out _);
        return gpu;
    }

    private static void SameOnGpu(Case c)
    {
        using var gpu = Gpu();
        if (gpu is null)
        {
            return;
        }
        var inputs = Inputs(c, 23);
        var cpu = Run(Cpu, c, inputs, null, grads: true);
        var r = cpu.Output.Select((_, i) => (float)Math.Sin(i * 0.7 + 0.3)).ToArray();
        var dev = Run(gpu, c, inputs, r, grads: true);
        AssertClose(c.Name + " output", cpu.Output, dev.Output);
        for (int i = 0; i < inputs.Length; i++)
        {
            AssertClose($"{c.Name} grad {i}", cpu.Grads![i], dev.Grads![i]);
        }
    }

    private static void AssertClose(string what, float[] expected, float[] actual, double tol = 2e-3)
    {
        Assert.Equal(expected.Length, actual.Length);
        double scale = Math.Max(1e-3, expected.Max(v => Math.Abs((double)v)));
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tol * scale + 1e-5,
                $"{what}[{i}]: expected {expected[i]:G6}, got {actual[i]:G6}");
        }
    }

    // ── the cases ───────────────────────────────────────────────────────

    private static readonly IndexTensor? NoIndex = null;

    private static IEnumerable<Case> Cases()
    {
        yield return new Case("linear", new[] { (5, 7), (4, 7), (1, 4) }, (t, v) => Ops.Linear(t, v[0], v[1], v[2]));
        yield return new Case("linear-rows", new[] { (3, 6), (9, 6) }, (t, v) => Ops.Linear(t, v[0], v[1], outRows: 5));
        yield return new Case("add-mul", new[] { (3, 5), (3, 5) }, (t, v) => Ops.Mul(t, Ops.Add(t, v[0], v[1], 0.5f, 2f), v[1]));
        yield return new Case("scale", new[] { (3, 5) }, (t, v) => Ops.Scale(t, v[0], -1.5f));
        yield return new Case("rms", new[] { (4, 8), (1, 8) }, (t, v) => Ops.Norm(t, v[0], NormKind.Rms, 8, v[1], 1f, null, 1e-6));
        yield return new Case("rms-per-head", new[] { (3, 8), (1, 4) }, (t, v) => Ops.Norm(t, v[0], NormKind.Rms, 4, v[1], 0f, null, 1e-6));
        yield return new Case("layer", new[] { (4, 8), (1, 8), (1, 8) }, (t, v) => Ops.Norm(t, v[0], NormKind.Layer, 8, v[1], 0f, v[2], 1e-5));
        yield return new Case("unit-rms", new[] { (4, 8) }, (t, v) => Ops.Norm(t, v[0], NormKind.Rms, 8, null, 0f, null, 1e-6));
        yield return new Case("l2", new[] { (4, 8) }, (t, v) => Ops.L2Norm(t, v[0], 4, 1e-6));
        yield return new Case("glu-silu", new[] { (3, 6), (3, 6) }, (t, v) => Ops.Glu(t, ActKind.Silu, v[0], v[1]));
        yield return new Case("glu-gelu", new[] { (3, 6), (3, 6) }, (t, v) => Ops.Glu(t, ActKind.GeluTanh, v[0], v[1]));
        yield return new Case("sigmoid", new[] { (3, 6) }, (t, v) => Ops.Act(t, ActKind.Sigmoid, v[0]));
        yield return new Case("softcap", new[] { (3, 6) }, (t, v) => Ops.Softcap(t, Ops.Scale(t, v[0], 4f), 2.5f));
        yield return new Case("gather", new[] { (3, 6) }, (t, v) =>
            Ops.GatherCols(t, v[0], t.Own(t.Backend.Indices(new[] { 0, 1, 0, 1, 4, 5, 4, 5, 2 }))));
        yield return new Case("rows", new[] { (5, 4) }, (t, v) => Ops.Rows(t, v[0], t.Own(t.Backend.Indices(new[] { 3, 1, 3, 0 }))));
        yield return new Case("reshape", new[] { (4, 6) }, (t, v) => Ops.Mul(t, Ops.Reshape(t, v[0], 8, 3), Ops.Reshape(t, v[0], 8, 3)));
        yield return new Case("rope", new[] { (6, 16) }, (t, v) =>
        {
            var table = RopeTable.Build(t.Backend, new PositionPartialRope { Theta = 10000, RotaryFactor = 0.5 }, 8, false, 3);
            t.Own(table);
            var pos = t.Own(t.Backend.Indices(new[] { 0, 1, 2, 0, 1, 2 }));
            return Ops.Rope(t, v[0], table, pos, 2);
        });
        yield return new Case("rope-interleaved", new[] { (3, 8) }, (t, v) =>
        {
            var table = RopeTable.Build(t.Backend, PositionPolicy.CreateRope(100), 8, true, 3);
            t.Own(table);
            return Ops.Rope(t, v[0], table, t.Own(t.Backend.Indices(new[] { 0, 1, 2 })), 1);
        });
        // q [B·T, 4 heads·8], k/v [B·T, 2 heads·8]: GQA, two sequences.
        foreach (var (name, causal, window, cap) in new[] { ("attn", true, 0, 0f), ("attn-window", true, 2, 0f), ("attn-softcap", true, 0, 3f), ("attn-bidir", false, 0, 0f) })
        {
            yield return new Case(name, new[] { (10, 32), (10, 16), (10, 16) }, (t, v) =>
                Ops.Attention(t, v[0], v[1], v[2], new AttentionShape(2, 5, 4, 2, 8, 0.35f, cap, causal, window)));
        }
        // Only the last rows of each sequence queried (a block against its context): two sequences of
        // 7 keys, the last 3 rows queried; GQA, with and without a window that cuts into the context.
        foreach (var (name, window, cap) in new[] { ("attn-rect", 0, 0f), ("attn-rect-window", 4, 0f), ("attn-rect-softcap", 3, 3f) })
        {
            yield return new Case(name, new[] { (6, 32), (14, 16), (14, 16) }, (t, v) =>
                Ops.Attention(t, v[0], v[1], v[2], new AttentionShape(2, 7, 4, 2, 8, 0.35f, cap, true, window) { Queries = 3 }));
        }
        yield return new Case("conv-silu", new[] { (8, 3), (3, 4), (1, 3) }, (t, v) => Ops.CausalConv(t, v[0], v[1], v[2], 2, 4, 4, silu: true));
        yield return new Case("conv", new[] { (6, 5), (5, 2) }, (t, v) => Ops.CausalConv(t, v[0], v[1], null, 2, 3, 2, silu: false));
        yield return new Case("gates", new[] { (4, 3), (4, 3), (1, 3), (1, 3) }, (t, v) =>
        {
            var (g, beta) = Ops.DeltaGates(t, v[0], v[1], v[2], v[3], 3);
            return Ops.Mul(t, g, beta);
        });
        yield return new Case("grms", new[] { (6, 4), (6, 4), (1, 4) }, (t, v) => Ops.GatedRmsNorm(t, v[0], v[1], v[2], 4, 1e-6, false));
        yield return new Case("grms-sigmoid", new[] { (6, 4), (6, 4), (1, 4) }, (t, v) => Ops.GatedRmsNorm(t, v[0], v[1], v[2], 4, 1e-6, true));
        // Two sequences of 7, 2 heads, K 4, V 32, chunk 3 (the last chunk short): q, k, v, g, β.
        yield return new Case("delta", new[] { (14, 8), (14, 8), (14, 64), (14, 2), (14, 2) }, (t, v) =>
        {
            var q = Ops.L2Norm(t, v[0], 4, 1e-6);
            var k = Ops.L2Norm(t, v[1], 4, 1e-6);
            return Ops.Delta(t, q, k, v[2], v[3], v[4], new DeltaShape(2, 7, 2, 4, 32, 0.5f, 3));
        }, Draw: (input, _, rng) => input switch
        {
            3 => (float)(-rng.NextDouble() * 0.5),
            4 => (float)(0.2 + rng.NextDouble() * 0.6),
            _ => (float)(rng.NextDouble() * 2 - 1),
        });
        // A value head dim below the device kernel's 32 columns (small models): 2 heads, K 4, V 8.
        yield return new Case("delta-v8", new[] { (14, 8), (14, 8), (14, 16), (14, 2), (14, 2) }, (t, v) =>
        {
            var q = Ops.L2Norm(t, v[0], 4, 1e-6);
            var k = Ops.L2Norm(t, v[1], 4, 1e-6);
            return Ops.Delta(t, q, k, v[2], v[3], v[4], new DeltaShape(2, 7, 2, 4, 8, 0.5f, 3));
        }, Draw: (input, _, rng) => input switch
        {
            3 => (float)(-rng.NextDouble() * 0.5),
            4 => (float)(0.2 + rng.NextDouble() * 0.6),
            _ => (float)(rng.NextDouble() * 2 - 1),
        });
        foreach (var c in ExtraCases())
        {
            yield return c;
        }
    }

    public static IEnumerable<object[]> Names() => Cases().Select(c => new object[] { c.Name });

    [Theory]
    [MemberData(nameof(Names))]
    public void Backward_Matches_Finite_Differences(string name) => GradCheck(Cases().Single(c => c.Name == name));

    [Theory]
    [MemberData(nameof(Names))]
    public void Cuda_Matches_Cpu(string name) => SameOnGpu(Cases().Single(c => c.Name == name));

    [Fact]
    public void Recompute_Gives_The_Same_Gradients()
    {
        Var Segment(Tape t, Var x, Var w) => Ops.Glu(t, ActKind.Silu, Ops.Linear(t, x, w), Ops.Norm(t, Ops.Linear(t, x, w), NormKind.Rms, 6, null, 0, null, 1e-6));
        var c1 = new Case("plain", new[] { (4, 5), (6, 5) }, (t, v) => Ops.Scale(t, Segment(t, v[0], v[1]), 2f));
        var c2 = new Case("recomputed", new[] { (4, 5), (6, 5) }, (t, v) => Ops.Scale(t, Ops.Recompute(t, v[0], (ti, x) => Segment(ti, x, v[1])), 2f));
        var inputs = Inputs(c1, 3);
        var a = Run(Cpu, c1, inputs, null, true);
        var b = Run(Cpu, c2, inputs, null, true);
        AssertClose("output", a.Output, b.Output, 1e-6);
        AssertClose("dx", a.Grads![0], b.Grads![0], 1e-6);
        AssertClose("dw", a.Grads![1], b.Grads![1], 1e-6);
    }

    [Fact]
    public void Gemm_Transposes_Match_On_Both_Backends()
    {
        var rng = new Random(1);
        float[] R(int n) => Enumerable.Range(0, n).Select(_ => (float)rng.NextDouble()).ToArray();
        foreach (var (ta, tb) in new[] { (false, false), (true, false), (false, true), (true, true) })
        {
            int m = 3, n = 4, k = 5;
            var a = R(m * k);
            var bm = R(k * n);
            var expected = new float[m * n];
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                {
                    double s = 0;
                    for (int p = 0; p < k; p++)
                    {
                        float av = ta ? a[p * m + i] : a[i * k + p];
                        float bv = tb ? bm[j * k + p] : bm[p * n + j];
                        s += av * bv;
                    }
                    expected[i * n + j] = (float)s;
                }
            var gpu = Gpu();
            foreach (IBackend be in gpu is null ? new IBackend[] { Cpu } : new IBackend[] { Cpu, gpu })
            {
                using var at = be.Alloc(1, a.Length);
                be.Upload(at, a);
                using var bt = be.Alloc(1, bm.Length);
                be.Upload(bt, bm);
                using var ct = be.Zeros(m, n);
                be.Gemm(ta, tb, m, n, k, 1f, at, 0, ta ? m : k, bt, 0, tb ? k : n, 0f, ct, 0, n);
                AssertClose($"gemm {ta}/{tb} on {be.Kind}", expected, ct.ToArray(), 1e-5);
            }
            gpu?.Dispose();
        }
    }

    [Fact]
    public void Cross_Entropy_Gives_Loss_And_Gradient()
    {
        var logits = new float[] { 1, 2, 3, 0.5f, 0.5f, 0.5f };
        foreach (IBackend be in Gpu() is { } g ? new IBackend[] { Cpu, g } : new IBackend[] { Cpu })
        {
            using var l = be.Alloc(2, 3);
            be.Upload(l, logits);
            using var t = be.Indices(new[] { 2, -1 });
            using var w = be.Alloc(2, 1);
            be.Fill(w, 0.5f);
            using var loss = be.Alloc(2, 1);
            be.CrossEntropy(l, t, w, loss);
            var lv = loss.ToArray();
            double lse = Math.Log(Math.Exp(1) + Math.Exp(2) + Math.Exp(3));
            Assert.Equal(lse - 3, lv[0], 4);
            Assert.Equal(0, lv[1]);
            var grad = l.ToArray();
            Assert.Equal(0.5 * (Math.Exp(3 - lse) - 1), grad[2], 4);
            Assert.Equal(0, grad[4]);
        }
    }
}
