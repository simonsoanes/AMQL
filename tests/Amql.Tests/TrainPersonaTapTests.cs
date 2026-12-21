using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// Piece 2 of docs/persona-vectors.md: <see cref="Ops.AddRow"/> on both backends, and offsets at the taps of
/// <see cref="TrainableModel"/> on the plain stack and the visit path. References: central differences, the CPU
/// backend against CUDA, the model with no hooks (bit for bit), and an output bias (an offset α·v at a layer's tap is
/// α·v added to that layer's down-projection bias, in the graph as it was).
/// </summary>
public class TrainPersonaTapTests(Xunit.Abstractions.ITestOutputHelper output)
{
    internal static float[] Random(int n, int seed, double scale = 1)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * scale)).ToArray();
    }

    internal static Tensor Upload(IBackend b, int rows, int cols, float[] values)
    {
        var t = b.Alloc(rows, cols);
        b.Upload(t, values);
        return t;
    }

    /// <summary>Σ c ⊙ AddRow(x, row[, mask]), its gradient on x, on one backend.</summary>
    private static (double Loss, float[] Value, float[] Dx) AddRowCase(IBackend b, float[] x, float[] row, float[]? mask, float[] c, int rows, int cols)
    {
        using var tape = new Tape(b);
        var xv = tape.Leaf(Upload(b, rows, cols, x));
        using var r = Upload(b, 1, cols, row);
        using var m = mask is null ? null : Upload(b, rows, 1, mask);
        var y = Ops.AddRow(tape, xv, r, m);
        var value = y.Value.ToArray();
        double loss = value.Select((v, i) => (double)v * c[i]).Sum();
        using var dy = Upload(b, rows, cols, c);
        tape.Backward(y, rootGrad: dy);
        return (loss, value, xv.Grad!.ToArray());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AddRow_Forward_And_Backward_Match_The_Host_And_Central_Differences(bool masked)
    {
        const int rows = 6, cols = 9;
        var x = Random(rows * cols, 1);
        var row = Random(cols, 2);
        var c = Random(rows * cols, 3);
        float[]? mask = masked ? [1, 0, 1, 1, 0, 1] : null;
        var cpu = new CpuBackend(2);
        var (_, value, dx) = AddRowCase(cpu, x, row, mask, c, rows, cols);
        for (int i = 0; i < value.Length; i++)
        {
            float expected = mask is null || mask[i / cols] == 1 ? x[i] + row[i % cols] : x[i];
            Assert.Equal(expected, value[i]);   // exactly: one add, or none
            Assert.Equal(c[i], dx[i]);
        }
        // Central differences of Σ c·y in x (linear: exact up to rounding).
        for (int i = 0; i < x.Length; i += 7)
        {
            var up = (float[])x.Clone();
            var down = (float[])x.Clone();
            up[i] += 1e-2f;
            down[i] -= 1e-2f;
            double numeric = (AddRowCase(cpu, up, row, mask, c, rows, cols).Loss - AddRowCase(cpu, down, row, mask, c, rows, cols).Loss) / 2e-2;
            Assert.True(Math.Abs(numeric - dx[i]) < 1e-3, $"x[{i}]: analytic {dx[i]}, numeric {numeric}");
        }
        var gpu = CudaBackend.TryCreate(out string? why);
        if (gpu is null)
        {
            output.WriteLine($"no CUDA: {why}");
            return;
        }
        output.WriteLine($"CUDA: {gpu.Describe()}");
        using (gpu)
        {
            var (_, gv, gdx) = AddRowCase(gpu, x, row, mask, c, rows, cols);
            Assert.Equal(value, gv);   // the same single add on the device
            Assert.Equal(dx, gdx);
        }
    }

    private static TokenBatch Batch(int seqs, int seq, int vocab, int seed)
    {
        var rng = new Random(seed);
        var ids = Enumerable.Range(0, seqs * seq).Select(_ => rng.Next(vocab)).ToArray();
        var targets = ids.Select((_, i) => i % seq < 3 ? -1 : rng.Next(vocab)).ToArray();
        return new TokenBatch { Ids = ids, Targets = targets, Batch = seqs, Seq = seq };
    }

    internal static TapHooks Offsets(IBackend b, int taps, int hidden, IReadOnlyDictionary<int, float[]> at, Tensor? mask = null)
    {
        var h = new TapHooks(taps) { RowMask = mask };
        foreach (var (tap, v) in at)
        {
            h.Offsets[tap] = Upload(b, 1, hidden, v);
        }
        return h;
    }

    private static void Release(TapHooks h)
    {
        foreach (var o in h.Offsets) o?.Dispose();
        h.RowMask?.Dispose();
    }

    /// <summary>The loss at a batch with the hooks set (or none) and every trainable gradient.</summary>
    private static (double Loss, Dictionary<string, float[]> Grads) Grads(TrainableModel model, TokenBatch batch, TapHooks? hooks)
    {
        model.Parameters.ZeroGrads();
        float w = 1f / batch.TargetCount;
        double loss = hooks is null ? model.Step(batch, w, true) : model.StepWith(batch, hooks, w, true);
        return (loss, model.Parameters.Trainable.ToDictionary(p => p.Key, p => p.Grad!.ToArray()));
    }

    [Fact]
    public void Without_Hooks_Or_With_Zero_Offsets_The_Step_Is_Bit_Identical()
    {
        using var dir = new TempDir();
        string path = TrainModelTests.WriteHybrid(dir.Path);
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var cpu = new CpuBackend(2);
        using var model = new TrainableModel(plan, store, cpu, new TrainSelection(), 16);
        var batch = Batch(2, 12, 40, 5);
        var (l0, g0) = Grads(model, batch, null);
        var empty = new TapHooks(model.TapCount);
        var (l1, g1) = Grads(model, batch, empty);
        var zero = Offsets(cpu, model.TapCount, plan.HiddenSize, new Dictionary<int, float[]> { [0] = new float[plan.HiddenSize], [2] = new float[plan.HiddenSize] });
        var (l2, g2) = Grads(model, batch, zero);
        Release(zero);
        Assert.Equal(l0, l1);
        Assert.Equal(l0, l2);
        foreach (var (key, g) in g0)
        {
            Assert.Equal(g, g1[key]);
            Assert.Equal(g, g2[key]);
        }
    }

    /// <summary>Weights to probe: a spread of the trainable ones, at the element with the largest gradient and two more.</summary>
    internal static void CheckAgainstCentralDifferences(TrainableModel model, IBackend cpu, Func<double> lossOnly, Dictionary<string, float[]> grads,
        Func<string, bool> probe, double h, double abs, double rel, int maxProbes = 12)
    {
        int probed = 0;
        var rng = new Random(11);
        foreach (var p in model.Parameters.Trainable.Where(p => probe(p.Key)).Take(maxProbes))
        {
            var values = p.Value.ToArray();
            var grad = grads[p.Key];
            int best = 0;
            for (int i = 1; i < grad.Length; i++) if (Math.Abs(grad[i]) > Math.Abs(grad[best])) best = i;
            foreach (int j in new[] { best, rng.Next(values.Length), rng.Next(values.Length) })
            {
                float keep = values[j];
                double Numeric(double step)
                {
                    values[j] = (float)(keep + step);
                    cpu.Upload(p.Value, values);
                    double up = lossOnly();
                    values[j] = (float)(keep - step);
                    cpu.Upload(p.Value, values);
                    double down = lossOnly();
                    values[j] = keep;
                    cpu.Upload(p.Value, values);
                    return (up - down) / (2 * step);
                }
                double numeric = Numeric(h);
                if (Math.Abs(numeric - grad[j]) > abs + rel * Math.Abs(numeric))
                {
                    // As TrainArchTests: f32 rounding in the loss over a small step, or curvature over a large one.
                    foreach (double other in new[] { h * 10, h / 4 })
                    {
                        double n2 = Numeric(other);
                        if (Math.Abs(n2 - grad[j]) < Math.Abs(numeric - grad[j])) numeric = n2;
                    }
                }
                Assert.True(Math.Abs(numeric - grad[j]) <= abs + rel * Math.Abs(numeric),
                    $"{p.Key}[{j}]: analytic {grad[j]:G6}, numeric {numeric:G6}");
            }
            probed++;
        }
        Assert.True(probed >= Math.Min(4, maxProbes), $"only {probed} weights probed");
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void Offsets_Gradients_Match_Central_Differences_On_The_Plain_Stack(bool recompute, bool masked)
    {
        using var dir = new TempDir();
        string path = TrainModelTests.WriteHybrid(dir.Path);
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var cpu = new CpuBackend(2);
        using var model = new TrainableModel(plan, store, cpu, new TrainSelection(), 16) { RecomputeLayers = recompute };
        var batch = Batch(2, 10, 40, 6);
        var mask = masked ? Upload(cpu, batch.Ids.Length, 1, Enumerable.Range(0, batch.Ids.Length).Select(i => i % batch.Seq >= 4 ? 1f : 0f).ToArray()) : null;
        int hidden = plan.HiddenSize;
        var hooks = Offsets(cpu, model.TapCount, hidden, new Dictionary<int, float[]> { [0] = Random(hidden, 21, 0.5), [1] = Random(hidden, 22, 0.5) }, mask);
        var (with, grads) = Grads(model, batch, hooks);
        var (without, _) = Grads(model, batch, null);
        Assert.NotEqual(without, with);   // the offsets act
        float w = 1f / batch.TargetCount;
        CheckAgainstCentralDifferences(model, cpu, () => model.StepWith(batch, hooks, w, false), grads,
            k => k.Contains("decoder_stack/0.") || k.Contains("decoder_stack/2.") || k.EndsWith("embedding/weight"), 2e-3, 2e-3, 3e-2);
        Release(hooks);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Offsets_Gradients_Match_Central_Differences_On_The_Visit_Path(bool recompute)
    {
        using var f = new TrainArchTests.Fixture("inkling2_loop");
        Assert.True(f.Plan.RunsByVisit);
        var cpu = new CpuBackend(2);
        using var model = f.Model(cpu, recompute);
        int hidden = f.Plan.HiddenSize;
        var batch = Batch(2, 10, f.Plan.Output!.VocabSize, 7);
        // A tap inside the loop's second pass and one before it: visits, not layers.
        int last = model.TapCount - 1;
        var hooks = Offsets(cpu, model.TapCount, hidden, new Dictionary<int, float[]> { [1] = Random(hidden, 31, 0.3), [last - 1] = Random(hidden, 32, 0.3) });
        var (with, grads) = Grads(model, batch, hooks);
        var (without, _) = Grads(model, batch, null);
        Assert.NotEqual(without, with);
        float w = 1f / batch.TargetCount;
        // Probes keep the experts the gradient was taken under (as TrainArchTests does): the choice is not differentiated.
        model.Choices = new TrainableModel.ChoiceLog();
        model.StepWith(batch, hooks, w, false);
        model.Choices.Replay = true;
        CheckAgainstCentralDifferences(model, cpu, () => model.StepWith(batch, hooks, w, false), grads, _ => true, 1e-3, 2e-4, 3e-2, maxProbes: 10);
        Release(hooks);
    }

    [Fact]
    public void Offsets_On_Cuda_Match_The_Cpu()
    {
        var gpu = CudaBackend.TryCreate(out string? why);
        if (gpu is null)
        {
            output.WriteLine($"no CUDA: {why}");
            return;
        }
        output.WriteLine($"CUDA: {gpu.Describe()}");
        using var dir = new TempDir();
        string path = TrainModelTests.WriteHybrid(dir.Path);
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var cpu = new CpuBackend(2);
        var batch = Batch(3, 10, 40, 8);
        int hidden = plan.HiddenSize;
        var maskValues = Enumerable.Range(0, batch.Ids.Length).Select(i => i % 3 == 0 ? 0f : 1f).ToArray();
        var at = new Dictionary<int, float[]> { [0] = Random(hidden, 41, 0.5), [2] = Random(hidden, 42, 0.5) };
        using var onCpu = new TrainableModel(plan, store, cpu, new TrainSelection(), 16);
        using var onGpu = new TrainableModel(plan, store, gpu, new TrainSelection(), 16);
        var hc = Offsets(cpu, onCpu.TapCount, hidden, at, Upload(cpu, batch.Ids.Length, 1, maskValues));
        var hg = Offsets(gpu, onGpu.TapCount, hidden, at, Upload(gpu, batch.Ids.Length, 1, maskValues));
        var (lc, gc) = Grads(onCpu, batch, hc);
        var (lg, gg) = Grads(onGpu, batch, hg);
        Assert.Equal(lc, lg, 4);
        foreach (var (key, a) in gc)
        {
            var b = gg[key];
            double scale = Math.Max(1e-4, a.Max(v => Math.Abs((double)v)));
            for (int i = 0; i < a.Length; i++)
            {
                Assert.True(Math.Abs(a[i] - b[i]) <= 3e-3 * scale + 1e-6, $"{key}[{i}]: cpu {a[i]:G6}, cuda {b[i]:G6}");
            }
        }
        Release(hc);
        Release(hg);
        gpu.Dispose();
    }

    [Fact]
    public void An_Offset_At_A_Layer_Equals_Adding_It_To_That_Layers_Output_Bias()
    {
        // A plain llama with biases: layer l's output is x + attn + (down·u + bias), so α·v added to the down bias is
        // α·v added at tap l, through the graph that existed before taps did.
        using var f = new TrainArchTests.Fixture("llama-bias");
        var cpu = new CpuBackend(2);
        int hidden = f.Plan.HiddenSize;
        const int layer = 1;
        var dense = f.Plan.Layers[layer].Ffn!.Dense!;
        Assert.NotNull(dense.DownBias);
        Assert.Null(f.Plan.Layers[layer].PostFfnNorm);
        Assert.Null(f.Plan.Layers[layer].OutputScale);
        Assert.Equal(1.0, f.Plan.ResidualScale);
        string biasKey = dense.DownBias!.ObjectId + "/" + dense.DownBias.TensorName;
        var v = Random(hidden, 51);
        const float alpha = 0.75f;
        var batch = Batch(2, 9, f.Plan.Output!.VocabSize, 9);

        using var offset = f.Model(cpu);
        var hooks = Offsets(cpu, offset.TapCount, hidden, new Dictionary<int, float[]> { [layer] = v.Select(x => alpha * x).ToArray() });
        offset.Hooks = hooks;
        var logitsOffset = offset.Logits(batch);
        offset.Hooks = null;
        var (lossOffset, gradsOffset) = Grads(offset, batch, hooks);

        using var biased = f.Model(cpu);
        var bias = biased.Parameters.Find(biasKey)!;
        var bv = bias.Value.ToArray();
        for (int i = 0; i < hidden; i++) bv[i] += alpha * v[i];
        cpu.Upload(bias.Value, bv);
        var logitsBias = biased.Logits(batch);
        var (lossBias, gradsBias) = Grads(biased, batch, null);

        for (int i = 0; i < logitsBias.Length; i++)
        {
            Assert.True(Math.Abs(logitsBias[i] - logitsOffset[i]) <= 1e-5 + 1e-5 * Math.Abs(logitsBias[i]), $"logit {i}: bias {logitsBias[i]}, offset {logitsOffset[i]}");
        }
        Assert.Equal(lossBias, lossOffset, 5);
        foreach (var (key, a) in gradsBias)
        {
            var b = gradsOffset[key];
            double scale = Math.Max(1e-6, a.Max(x => Math.Abs((double)x)));
            for (int i = 0; i < a.Length; i++)
            {
                Assert.True(Math.Abs(a[i] - b[i]) <= 1e-4 * scale + 1e-7, $"{key}[{i}]: bias {a[i]:G6}, offset {b[i]:G6}");
            }
        }
        Release(hooks);
    }
}
