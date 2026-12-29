using System.Text.Json;
using Amql.Train;

namespace Amql.Tests;

/// <summary>
/// Training a loop adapter, the pieces that need no model (docs/loop-adapter-training.md): the bridge operations and
/// the loss against torch autograd (fixtures/loop_bridge_golden.json, from make_loop_bridge_golden.py) on both
/// backends, the loss's gradient against central differences and against the reference trainer's closed form, zero
/// gates giving the base exactly, the slot rule, the tensor names and counts, and the optimiser's groups and step.
/// </summary>
public sealed class LoopTrainingTests
{
    private static readonly CpuBackend Cpu = new(threads: 2);

    private static JsonElement Golden() => JsonDocument.Parse(
        File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", "loop_bridge_golden.json"))).RootElement;

    private static float[] F(JsonElement e) => e.EnumerateArray().Select(x => (float)x.GetDouble()).ToArray();

    public static IEnumerable<object[]> Backends() => [["cpu"], ["cuda"]];

    /// <summary>The backend, or null for CUDA where there is no device (the test then passes vacuously, as the other
    /// CUDA comparisons do; AMQL_REQUIRE_GPU=1 fails instead).</summary>
    private static IBackend? Of(string name)
    {
        if (name == "cpu")
        {
            return Cpu;
        }
        var gpu = CudaBackend.TryCreate(out var why);
        if (gpu is null && Environment.GetEnvironmentVariable("AMQL_REQUIRE_GPU") == "1")
        {
            Assert.Fail($"AMQL_REQUIRE_GPU=1 but no CUDA backend: {why}");
        }
        return gpu;
    }

    private static void Close(string what, float[] expected, float[] actual, double rel = 2e-5)
    {
        Assert.Equal(expected.Length, actual.Length);
        double scale = Math.Max(1e-3, expected.Max(v => Math.Abs((double)v)));
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= rel * scale + 1e-6, $"{what}[{i}]: torch {expected[i]:G8}, got {actual[i]:G8}");
        }
    }

    /// <summary>Leaves for a case's inputs (the named ones frozen), the op, then Σ y ⊙ R backwards; checks y and the gradients.</summary>
    private static void Check(IBackend b, JsonElement c, Dictionary<string, (int Rows, int Cols)> shapes, string[] frozen,
        Func<Tape, Dictionary<string, Var>, Var> op, string name)
    {
        using var tape = new Tape(b);
        var inputs = c.GetProperty("inputs");
        var vars = shapes.ToDictionary(kv => kv.Key, kv =>
        {
            var t = b.Alloc(kv.Value.Rows, kv.Value.Cols);
            b.Upload(t, F(inputs.GetProperty(kv.Key)));
            return tape.Leaf(t, requiresGrad: !frozen.Contains(kv.Key));
        });
        var y = op(tape, vars);
        Close($"{name} y", F(c.GetProperty("y")), y.Value.ToArray());
        var r = Enumerable.Range(0, (int)y.Value.Length).Select(i => (float)Math.Sin(0.7 * i + 0.3)).ToArray();
        using (var seed = b.Alloc(y.Rows, y.Cols))
        {
            b.Upload(seed, r);
            tape.Backward(y, rootGrad: seed);
        }
        foreach (var g in c.GetProperty("grads").EnumerateObject())
        {
            Close($"{name} d{g.Name}", F(g.Value), vars[g.Name].Grad!.ToArray());
        }
    }

    private static Dictionary<string, (int, int)> GateShapes(string prefix, int slots, int width) => new()
    {
        [prefix + ".base"] = (1, width), [prefix + ".by_pass"] = (slots, width), [prefix + ".by_left"] = (slots, width),
    };

    private static LoopGateWeights GateOf(Dictionary<string, Var> v, string prefix) =>
        new(v[prefix + ".base"], v[prefix + ".by_pass"], v[prefix + ".by_left"]);

    [Theory]
    [MemberData(nameof(Backends))]
    public void Bridge_Ops_Match_Torch_Autograd(string backend)
    {
        var b = Of(backend);
        if (b is null)
        {
            return;
        }
        try
        {
            var g = Golden();
            int hidden = g.GetProperty("hidden").GetInt32(), rows = g.GetProperty("rows").GetInt32(), slots = g.GetProperty("slots").GetInt32();
            int width = g.GetProperty("streams").GetInt32() * hidden, er = g.GetProperty("entry_rank").GetInt32(), mr = g.GetProperty("mixer_rank").GetInt32();
            double eps = g.GetProperty("eps").GetDouble();
            var cases = g.GetProperty("cases");

            var gate = cases.GetProperty("gate");
            Check(b, gate, GateShapes("", slots, width).ToDictionary(kv => kv.Key.TrimStart('.'), kv => kv.Value), [],
                (t, v) => LoopOps.Gate(t, v["base"], v["by_pass"], v["by_left"], gate.GetProperty("pass").GetInt32(), gate.GetProperty("left").GetInt32()), "gate");

            Check(b, cases.GetProperty("group_norm"), new() { ["x"] = (rows, width), ["w"] = (1, width) }, [],
                (t, v) => LoopOps.GroupRmsNorm(t, v["x"], v["w"], hidden, eps), "group_norm");

            Check(b, cases.GetProperty("rms_match"), new() { ["src"] = (rows, width), ["ref"] = (rows, width) }, ["ref"],
                (t, v) => LoopOps.RmsMatch(t, v["src"], v["ref"].Value, hidden, eps), "rms_match");

            var entry = cases.GetProperty("entry");
            var es = new Dictionary<string, (int, int)>
            {
                ["anchor"] = (rows, width), ["previous"] = (rows, width), ["entry.previous_norm"] = (1, width), ["entry.anchor_norm"] = (1, width),
                ["entry.down"] = (er, 2 * width), ["entry.up"] = (width, er),
            };
            foreach (var kv in GateShapes("entry.carry", slots, width).Concat(GateShapes("entry.inject", slots, width)))
            {
                es[kv.Key] = kv.Value;
            }
            Check(b, entry, es, ["anchor"], (t, v) => LoopOps.Entry(t, v["anchor"], v["previous"],
                new LoopEntryWeights(v["entry.previous_norm"], v["entry.anchor_norm"], v["entry.down"], v["entry.up"], GateOf(v, "entry.carry"), GateOf(v, "entry.inject")),
                entry.GetProperty("pass").GetInt32(), entry.GetProperty("left").GetInt32(), hidden, eps), "entry");

            var mixer = cases.GetProperty("mixer");
            var ms = new Dictionary<string, (int, int)>
            {
                ["x"] = (rows, width), ["previous"] = (rows, width), ["mixer.norm"] = (1, width), ["mixer.down"] = (mr, width), ["mixer.up"] = (width, mr),
            };
            foreach (var kv in GateShapes("mixer.gain", slots, width).Concat(GateShapes("mixer.scale", slots, width)))
            {
                ms[kv.Key] = kv.Value;
            }
            Check(b, mixer, ms, [], (t, v) => LoopOps.Mix(t, v["x"], v["previous"],
                new LoopMixerWeights(v["mixer.norm"], v["mixer.down"], v["mixer.up"], GateOf(v, "mixer.gain"), GateOf(v, "mixer.scale")),
                mixer.GetProperty("pass").GetInt32(), mixer.GetProperty("left").GetInt32(), hidden, eps), "mixer");
        }
        finally
        {
            if (b is CudaBackend gpu)
            {
                gpu.Dispose();
            }
        }
    }

    private sealed record LossCase(int N, int D, int Vocab, float[] Hidden, float[] Head, float[] Teacher, int[] Targets,
        float[] Ce, float[] Kl, float[] Stop, LoopLossOptions Options);

    private static LossCase LossFromGolden(JsonElement c) => new(c.GetProperty("n").GetInt32(), c.GetProperty("d").GetInt32(),
        c.GetProperty("vocab").GetInt32(), F(c.GetProperty("hidden")), F(c.GetProperty("head")), F(c.GetProperty("teacher_hidden")),
        c.GetProperty("targets").EnumerateArray().Select(x => x.GetInt32()).ToArray(), F(c.GetProperty("ce_mask")), F(c.GetProperty("kl_mask")),
        F(c.GetProperty("stop_mask")), new LoopLossOptions
        {
            KlWeight = c.GetProperty("kl_weight").GetDouble(), StopWeight = c.GetProperty("stop_weight").GetDouble(),
            TopK = c.GetProperty("top_k").GetInt32(), FocalGamma = c.GetProperty("focal_gamma").GetDouble(),
            StopTokens = c.GetProperty("stop_tokens").EnumerateArray().Select(x => x.GetInt32()).ToArray(), ChunkRows = 4,
        });

    private static (LoopLossResult Loss, float[]? Grad) RunLoss(IBackend b, LossCase c, float[] hidden, bool grad)
    {
        using var h = b.Alloc(c.N, c.D);
        b.Upload(h, hidden);
        using var ht = b.Alloc(c.N, c.D);
        b.Upload(ht, c.Teacher);
        using var w = b.Alloc(c.Vocab, c.D);
        b.Upload(w, c.Head);
        var head = Var.Constant(w);
        var teachers = LoopLoss.Teachers(b, ht, head, 1f, null, c.Targets, c.Options.TopK, c.Options.StopTokens, chunkRows: 4);
        var (loss, d) = LoopLoss.Head(b, h, head, 1f, null, c.Targets, teachers, c.Ce, c.Kl, c.Stop, c.Options, grad);
        var g = d?.ToArray();
        d?.Dispose();
        return (loss, g);
    }

    [Theory]
    [MemberData(nameof(Backends))]
    public void Loss_Matches_Torch_Autograd(string backend)
    {
        var b = Of(backend);
        if (b is null)
        {
            return;
        }
        try
        {
            var c = Golden().GetProperty("cases").GetProperty("loss");
            var lc = LossFromGolden(c);
            var (loss, grad) = RunLoss(b, lc, lc.Hidden, true);
            Assert.Equal(c.GetProperty("ce").GetDouble(), loss.Ce, 5);
            Assert.Equal(c.GetProperty("kl").GetDouble(), loss.Kl, 5);
            Assert.Equal(c.GetProperty("stop").GetDouble(), loss.Stop, 5);
            Assert.Equal(c.GetProperty("total").GetDouble(), loss.Total, 5);
            Close("loss dhidden", F(c.GetProperty("grad_hidden")), grad!, 1e-4);
        }
        finally
        {
            (b as CudaBackend)?.Dispose();
        }
    }

    [Fact]
    public void Loss_Gradient_Matches_Finite_Differences()
    {
        var lc = LossFromGolden(Golden().GetProperty("cases").GetProperty("loss"));
        var (_, grad) = RunLoss(Cpu, lc, lc.Hidden, true);
        var h = lc.Hidden.ToArray();
        for (int j = 0; j < h.Length; j += 3)
        {
            float keep = h[j];
            const float step = 1e-2f;
            h[j] = keep + step;
            double up = RunLoss(Cpu, lc, h, false).Loss.Total;
            h[j] = keep - step;
            double down = RunLoss(Cpu, lc, h, false).Loss.Total;
            h[j] = keep;
            double numeric = (up - down) / (2 * step);
            Assert.True(Math.Abs(numeric - grad![j]) <= 2e-3 + 2e-2 * Math.Abs(numeric), $"dhidden[{j}]: analytic {grad[j]:G6} numeric {numeric:G6}");
        }
    }

    /// <summary>One row's gradient on the logits, unfloored, is the reference trainer's closed form: CE's p − onehot,
    /// the KL's p − p₁ on the top K and p·(1 − r₁/r) off it, the hazard's p·(1 − q/P) on the stop tokens and
    /// p·(1 − (1 − q)/(1 − P)) off them.</summary>
    [Fact]
    public void Row_Gradient_Is_The_Reference_Closed_Form()
    {
        var rng = new Random(3);
        int v = 40, target = 7;
        int[] stops = [2, 11];
        var z = Enumerable.Range(0, v).Select(_ => (float)(rng.NextDouble() * 4 - 2)).ToArray();
        var zt = Enumerable.Range(0, v).Select(_ => (float)(rng.NextDouble() * 4 - 2)).ToArray();
        var teacher = LoopTeacherRow.From(zt, target, 6, stops);
        double ce = 0.7, kl = 0.3, stop = 0.2;
        var grad = new float[v];
        LoopLoss.Row(z, target, teacher, stops, grad, ce, kl, stop);

        var lp = LoopLoss.LogSoftmax(z);
        var p = lp.Select(Math.Exp).ToArray();
        var pt = LoopLoss.LogSoftmax(zt).Select(Math.Exp).ToArray();
        double restT = 1 - teacher.Top.Sum(i => pt[i]), rest = 1 - teacher.Top.Sum(i => p[i]);
        double q = stops.Sum(s => pt[s]), big = stops.Sum(s => p[s]);
        for (int i = 0; i < v; i++)
        {
            double e = ce * (p[i] - (i == target ? 1 : 0));
            e += kl * (teacher.Top.Contains(i) ? p[i] - pt[i] : p[i] * (1 - restT / rest));
            e += stop * (stops.Contains(i) ? p[i] * (1 - q / big) : p[i] * (1 - (1 - q) / (1 - big)));
            Assert.True(Math.Abs(e - grad[i]) <= 1e-6, $"logit {i}: closed form {e:G8}, got {grad[i]:G8}");
        }
    }

    /// <summary>With the student's top tokens holding all but 1e-7 of its mass the bucket's floor binds: the bucket term
    /// is then a constant and the gradient is the top-K term's alone (central differences agree).</summary>
    [Fact]
    public void Row_Gradient_Holds_Where_A_Floor_Binds()
    {
        int v = 12;
        var z = new float[v];
        for (int i = 0; i < v; i++)
        {
            z[i] = i < 3 ? 10f : -12f;
        }
        var zt = Enumerable.Range(0, v).Select(i => i < 3 ? 1f : 0.5f).ToArray();
        var teacher = LoopTeacherRow.From(zt, -1, 3, []);
        var grad = new float[v];
        LoopLoss.Row(z, -1, teacher, [], grad, 0, 1, 0);
        for (int i = 0; i < v; i++)
        {
            var zz = z.ToArray();
            zz[i] += 1e-3f;
            double up = LoopLoss.Row(zz, -1, teacher, [], Span<float>.Empty, 0, 1, 0).Kl;
            zz[i] -= 2e-3f;
            double down = LoopLoss.Row(zz, -1, teacher, [], Span<float>.Empty, 0, 1, 0).Kl;
            double numeric = (up - down) / 2e-3;
            Assert.True(Math.Abs(numeric - grad[i]) <= 1e-4 + 1e-3 * Math.Abs(numeric), $"logit {i}: analytic {grad[i]:G6} numeric {numeric:G6}");
        }
    }

    [Fact]
    public void Focal_Weight_Rises_With_The_One_Pass_Loss()
    {
        Assert.Equal(1.0, LoopLoss.Focal(0.5, 0));
        Assert.Equal(1 + 0.5 * Math.Tanh(1), LoopLoss.Focal(0.5, 2), 12);
        Assert.True(LoopLoss.Focal(0.5, 20) < 1.5 + 1e-12);
    }

    private static LoopBridgeShape Tiny(int slots = 2) => new(2, 6, 2, 4, 3, 2, [3, 5], slots, 1e-6);

    /// <summary>A new bridge's gates are all zero: the entry gives the anchor and a mixer its input bit for bit, and every
    /// gate already has a gradient (the reference's step-0 property).</summary>
    [Theory]
    [MemberData(nameof(Backends))]
    public void Zero_Gates_Give_The_Base_Exactly_And_Still_Learn(string backend)
    {
        var b = Of(backend);
        if (b is null)
        {
            return;
        }
        try
        {
            using var bridge = LoopBridge.Create(b, Tiny(), seed: 4);
            var rng = new Random(8);
            float[] Draw(int n) => Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 4 - 2)).ToArray();
            int rows = 5, width = bridge.Shape.Width, hidden = bridge.Shape.Hidden;
            var anchor = Draw(rows * width);
            using var tape = new Tape(b);
            Var Leaf(float[] values, bool grad)
            {
                var t = b.Alloc(rows, width);
                b.Upload(t, values);
                return tape.Leaf(t, grad);
            }
            var a = Leaf(anchor, false);
            var previous = Leaf(Draw(rows * width), true);
            var (p, left) = LoopOps.Slots(1, 3, bridge.Shape.Slots, 3);
            var x = LoopOps.Entry(tape, a, previous, bridge.Entry, p, left, hidden, bridge.Shape.Eps);
            Assert.Equal(anchor, x.Value.ToArray());
            var y = LoopOps.Mix(tape, x, previous, bridge.Mixers[3], p, left, hidden, bridge.Shape.Eps);
            Assert.Equal(anchor, y.Value.ToArray());
            var r = Enumerable.Range(0, rows * width).Select(i => (float)Math.Sin(0.7 * i + 0.3)).ToArray();
            using (var seed = b.Alloc(rows, width))
            {
                b.Upload(seed, r);
                tape.Backward(y, rootGrad: seed);
            }
            foreach (var name in new[] { "entry.carry.base", "entry.inject.base", "mixer.3.gain.base", "mixer.3.scale.base", "entry.carry.by_pass", "entry.carry.by_left" })
            {
                var g = bridge.Parameters.Single(q => q.Name == name).Var.Grad!.ToArray();
                Assert.True(g.Any(v => v != 0), $"{name} has no gradient at zero gates");
            }
            // Untouched slot rows stay zero: pass 1 of 3 reads by_pass row 0 and by_left row 1.
            var byPass = bridge.Parameters.Single(q => q.Name == "entry.carry.by_pass").Var.Grad!.ToArray();
            Assert.All(byPass.Skip(width), v => Assert.Equal(0f, v));
        }
        finally
        {
            (b as CudaBackend)?.Dispose();
        }
    }

    [Fact]
    public void Gate_Is_The_Served_Float_Arithmetic()
    {
        using var bridge = LoopBridge.Create(Cpu, Tiny(), seed: 2);
        var rng = new Random(1);
        var values = bridge.Values();
        foreach (var name in values.Keys.Where(k => k.StartsWith("entry.carry")))
        {
            values[name] = values[name].Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray();
        }
        bridge.Load(values);
        using var tape = new Tape(Cpu) { Recording = false };
        var c = bridge.Entry.Carry;
        var g = LoopOps.Gate(tape, c.Base, c.ByPass, c.ByLeft, 1, 0).Value.ToArray();
        int w = bridge.Shape.Width;
        for (int i = 0; i < w; i++)
        {
            float v = values["entry.carry.base"][i];
            v += values["entry.carry.by_pass"][w + i];
            v += values["entry.carry.by_left"][i];
            Assert.Equal(MathF.Tanh(v), g[i]);
        }
    }

    [Theory]
    [InlineData(2, 1, 2, 3, 0, 0)]
    [InlineData(3, 1, 2, 3, 0, 1)]
    [InlineData(3, 2, 2, 3, 1, 0)]
    [InlineData(5, 1, 2, 3, 0, 1)]   // more passes than trained: the slots clamp to the last trained
    [InlineData(5, 4, 2, 3, 1, 0)]
    [InlineData(8, 3, 7, 4, 2, 2)]
    [InlineData(3, 2, 0, 3, 0, 0)]   // no tables
    public void Slots_Clamp_To_The_Trained_Ones(int passes, int pass, int slots, int trained, int p, int left) =>
        Assert.Equal((p, left), LoopOps.Slots(pass, passes, slots, trained));

    /// <summary>The published shape (layers 12-27 of a 4 × 2048 residual, ranks 128, mixers before 15, 19, 23, 27, 7 slots)
    /// is 46 tensors and 12,812,288 values, the 46 and 12.8M of its model card.</summary>
    [Fact]
    public void A_Published_Shape_Has_Its_Card_Counts()
    {
        using var bridge = LoopBridge.Create(Cpu, new LoopBridgeShape(12, 28, 4, 2048, 128, 128, [15, 19, 23, 27], 7, 1e-6), seed: 1);
        Assert.Equal(46, bridge.Parameters.Count);
        Assert.Equal(12_812_288L, bridge.Count);
        Assert.Contains(bridge.Parameters, p => p.Name == "mixer.27.scale.by_left");
        Assert.Equal(bridge.Parameters.Count, bridge.Parameters.Select(p => p.Name).Distinct().Count());
    }

    [Fact]
    public void Shapes_Are_Refused_With_A_Reason()
    {
        Assert.Contains("outside the loop", (Tiny() with { Mixers = [9] }).Refusal());
        Assert.NotNull((Tiny() with { End = 2 }).Refusal());
        Assert.Null(Tiny().Refusal());
    }

    [Fact]
    public void Optimizer_Groups_Follow_The_Roles()
    {
        var o = new LoopOptimizerOptions();
        Assert.Equal(new LoopGroup(15, 0, LoopClipSet.Carry), LoopOptimizer.GroupOf(LoopRole.CarryBase, o, 4));
        Assert.Equal(new LoopGroup(1, 0, LoopClipSet.Gates), LoopOptimizer.GroupOf(LoopRole.InjectBase, o, 4));
        Assert.Equal(new LoopGroup(0.5, 0, LoopClipSet.Gates), LoopOptimizer.GroupOf(LoopRole.GainBase, o, 4));
        Assert.Equal(new LoopGroup(0.4, 0, LoopClipSet.Gates), LoopOptimizer.GroupOf(LoopRole.SlotTable, o, 4));
        Assert.Equal(new LoopGroup(0.4, 0, LoopClipSet.Gates), LoopOptimizer.GroupOf(LoopRole.ScaleBase, o, 4));
        Assert.Equal(new LoopGroup(0.4, 0, LoopClipSet.Gates), LoopOptimizer.GroupOf(LoopRole.Norm, o, 4));
        Assert.Equal(new LoopGroup(1, 0.01, LoopClipSet.Weights), LoopOptimizer.GroupOf(LoopRole.LowRank, o, 4));
        Assert.Equal(0.1, LoopOptimizer.Schedule(0, 100, 10, 0.1));
        Assert.Equal(1.0, LoopOptimizer.Schedule(9, 100, 10, 0.1));
        Assert.Equal(1.0, LoopOptimizer.Schedule(10, 100, 10, 0.1), 12);
        Assert.Equal(0.1, LoopOptimizer.Schedule(100, 100, 10, 0.1), 12);
    }

    /// <summary>One step from known gradients against AdamW written out here in double: each clip set clipped on its own,
    /// each tensor at its group's rate, decay on the low-rank reads only, gradients zeroed after.</summary>
    [Fact]
    public void Optimizer_Step_Is_Clipped_AdamW_By_Group()
    {
        using var bridge = LoopBridge.Create(Cpu, Tiny(), seed: 6);
        var o = new LoopOptimizerOptions { LearningRate = 1e-2, WarmupSteps = 0, ClipNorm = 0.5 };
        using var opt = new LoopOptimizer(bridge, o);
        var rng = new Random(2);
        var before = bridge.Values();
        var grads = new Dictionary<string, float[]>();
        foreach (var p in bridge.Parameters)
        {
            var g = Enumerable.Range(0, (int)p.Var.Value.Length).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
            Cpu.Upload(p.Var.Grad!, g);
            grads[p.Name] = g;
        }
        var norms = opt.Apply(totalSteps: 10);
        var after = bridge.Values();
        var setNorm = new Dictionary<LoopClipSet, double>();
        for (int i = 0; i < bridge.Parameters.Count; i++)
        {
            var set = opt.Groups[i].Clip;
            setNorm[set] = setNorm.GetValueOrDefault(set) + grads[bridge.Parameters[i].Name].Sum(x => (double)x * x);
        }
        for (int i = 0; i < bridge.Parameters.Count; i++)
        {
            var p = bridge.Parameters[i];
            var group = opt.Groups[i];
            double norm = Math.Sqrt(setNorm[group.Clip]);
            Assert.Equal(norm, norms[group.Clip], 4);
            double clip = norm > o.ClipNorm ? o.ClipNorm / (norm + 1e-6) : 1;
            double lr = o.LearningRate * group.RateMultiplier * LoopOptimizer.Schedule(0, 10, 0, o.MinRatio);
            for (int j = 0; j < before[p.Name].Length; j++)
            {
                double g = grads[p.Name][j] * clip;
                // Step 1: m̂ = g, v̂ = g², so the update is g / (|g| + ε).
                double expected = before[p.Name][j] - lr * (g / (Math.Abs(g) + o.Epsilon) + group.WeightDecay * before[p.Name][j]);
                Assert.True(Math.Abs(expected - after[p.Name][j]) <= 2e-6, $"{p.Name}[{j}]: expected {expected:G8}, got {after[p.Name][j]:G8}");
            }
            Assert.All(p.Var.Grad!.ToArray(), v => Assert.Equal(0f, v));
        }
        Assert.Equal(1, opt.Step);
    }
}
