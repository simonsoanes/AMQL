using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Single-branch layers, the delta rule with several writes per token and the
/// state loop with pass conditioning, on the tiny model of
/// <c>fixtures/arch-zoo/dory2</c> (made by <c>make_dory2_tiny.py</c>, whose
/// goldens are a float64 re-implementation of the reference). The zoo sweeps
/// (<see cref="ArchZooTests"/>) check its default logits and the export round
/// trip; here: the kernel against a plain reference, the plan's shape, other
/// loop counts, rewinding, and who refuses the plan.
/// </summary>
public class BranchLayerTests
{
    private static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", "dory2");

    private static string Encode(TempDir dir)
    {
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Fixture, containerDir, "tiny", new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        return containerDir;
    }

    private static float[][] GoldenForLoops(int loops)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Fixture, "golden.json")));
        return doc.RootElement.GetProperty("logits_by_loops").GetProperty(loops.ToString()).EnumerateArray()
            .Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();
    }

    private static Tensor2D Random(Random rng, int rows, int cols, double scale = 1.0)
    {
        var data = new float[rows * cols];
        for (int i = 0; i < data.Length; i++)
        {
            data[i] = (float)((rng.NextDouble() * 2 - 1) * scale);
        }
        return new Tensor2D(data, rows, cols);
    }

    /// <summary>The rule as the reference writes it, in double: per value head, decay once, the
    /// token's writes in order, then the read. Step-major inputs.</summary>
    private static double[] Reference(Tensor2D q, Tensor2D k, Tensor2D v, Tensor2D g, Tensor2D beta,
        int steps, int keyGroups, int heads, int kDim, int vDim, bool perKey)
    {
        int tokens = q.Rows, share = heads / keyGroups;
        var output = new double[tokens * heads * vDim];
        for (int h = 0; h < heads; h++)
        {
            int group = h / share;
            var s = new double[kDim, vDim];
            for (int t = 0; t < tokens; t++)
            {
                for (int kk = 0; kk < kDim; kk++)
                {
                    double decay = Math.Exp(perKey ? g.Data[t * g.Cols + h * kDim + kk] : g.Data[t * g.Cols + h]);
                    for (int d = 0; d < vDim; d++)
                    {
                        s[kk, d] *= decay;
                    }
                }
                double[] Unit(float[] data, int offset, double scale)
                {
                    double sum = 0;
                    for (int i = 0; i < kDim; i++)
                    {
                        sum += (double)data[offset + i] * data[offset + i];
                    }
                    return Enumerable.Range(0, kDim).Select(i => data[offset + i] / Math.Sqrt(sum + 1e-6) * scale).ToArray();
                }
                for (int step = 0; step < steps; step++)
                {
                    var key = Unit(k.Data, t * k.Cols + (step * keyGroups + group) * kDim, 1.0);
                    double b = beta.Data[t * beta.Cols + step * heads + h];
                    for (int d = 0; d < vDim; d++)
                    {
                        double pred = 0;
                        for (int kk = 0; kk < kDim; kk++)
                        {
                            pred += s[kk, d] * key[kk];
                        }
                        double delta = (v.Data[t * v.Cols + (step * heads + h) * vDim + d] - pred) * b;
                        for (int kk = 0; kk < kDim; kk++)
                        {
                            s[kk, d] += key[kk] * delta;
                        }
                    }
                }
                var query = Unit(q.Data, t * q.Cols + group * kDim, 1.0 / Math.Sqrt(kDim));
                for (int d = 0; d < vDim; d++)
                {
                    double o = 0;
                    for (int kk = 0; kk < kDim; kk++)
                    {
                        o += s[kk, d] * query[kk];
                    }
                    output[(t * heads + h) * vDim + d] = o;
                }
            }
        }
        return output;
    }

    private static (Tensor2D Q, Tensor2D K, Tensor2D V, Tensor2D G, Tensor2D Beta) Inputs(int tokens, int steps, int keyGroups, int heads,
        int kDim, int vDim, bool perKey, int seed)
    {
        var rng = new Random(seed);
        var q = Random(rng, tokens, keyGroups * kDim);
        var k = Random(rng, tokens, steps * keyGroups * kDim);
        var v = Random(rng, tokens, steps * heads * vDim);
        var g = Random(rng, tokens, perKey ? heads * kDim : heads, 0.5);
        var beta = Random(rng, tokens, steps * heads, 0.5);
        for (int i = 0; i < g.Data.Length; i++)
        {
            g.Data[i] = -Math.Abs(g.Data[i]);
        }
        for (int i = 0; i < beta.Data.Length; i++)
        {
            beta.Data[i] = 0.5f + beta.Data[i];
        }
        return (q, k, v, g, beta);
    }

    [Theory]
    [InlineData(3, 2, 8, false)]   // several writes, keys shared by groups of value heads
    [InlineData(3, 4, 4, false)]   // several writes, one key per head
    [InlineData(1, 4, 4, false)]   // the one-write rule
    [InlineData(1, 4, 4, true)]    // a log-decay per key channel
    [InlineData(2, 2, 4, true)]
    public void Delta_Steps_Kernel_Matches_The_Rule_Written_Out(int steps, int keyGroups, int heads, bool perKey)
    {
        const int tokens = 9, kDim = 6, vDim = 8;
        var (q, k, v, g, beta) = Inputs(tokens, steps, keyGroups, heads, kDim, vDim, perKey, seed: 11 + steps);
        var expected = Reference(q, k, v, g, beta, steps, keyGroups, heads, kDim, vDim, perKey);
        var actual = DeltaStepsKernel.Recurrent(q, k, v, g, beta, steps, keyGroups, heads, kDim, vDim, DeltaStepOrder.StepMajor, null, perKey);
        Assert.Equal(tokens, actual.Rows);
        Assert.Equal(heads * vDim, actual.Cols);
        double worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(expected[i] - actual.Data[i]));
        }
        Assert.True(worst < 2e-5, $"worst difference {worst:G4}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Delta_Steps_Kernel_Token_By_Token_Is_The_Whole_Sequence(bool perKey)
    {
        const int tokens = 7, steps = 3, keyGroups = 2, heads = 4, kDim = 6, vDim = 8;
        var (q, k, v, g, beta) = Inputs(tokens, steps, keyGroups, heads, kDim, vDim, perKey, seed: 5);
        var whole = DeltaStepsKernel.Recurrent(q, k, v, g, beta, steps, keyGroups, heads, kDim, vDim, DeltaStepOrder.StepMajor, null, perKey);
        var state = new LinearAttentionState(heads, kDim, vDim, channels: 1, convKernel: 1);
        Tensor2D Row(Tensor2D x, int t) => new(x.Row(t).ToArray(), 1, x.Cols);
        for (int t = 0; t < tokens; t++)
        {
            var one = DeltaStepsKernel.Recurrent(Row(q, t), Row(k, t), Row(v, t), Row(g, t), Row(beta, t), steps, keyGroups, heads, kDim, vDim,
                DeltaStepOrder.StepMajor, state, perKey);
            Assert.Equal(whole.Row(t).ToArray(), one.Data);
        }
    }

    [Fact]
    public void Delta_Steps_Kernel_Head_Major_Is_Step_Major_Reordered()
    {
        const int tokens = 5, steps = 3, heads = 4, kDim = 6, vDim = 8;
        var (q, k, v, g, beta) = Inputs(tokens, steps, heads, heads, kDim, vDim, false, seed: 3);
        Tensor2D HeadMajor(Tensor2D x, int dim)
        {
            var data = new float[x.Data.Length];
            for (int t = 0; t < tokens; t++)
            {
                for (int s = 0; s < steps; s++)
                {
                    for (int h = 0; h < heads; h++)
                    {
                        Array.Copy(x.Data, t * x.Cols + (s * heads + h) * dim, data, t * x.Cols + (h * steps + s) * dim, dim);
                    }
                }
            }
            return new Tensor2D(data, x.Rows, x.Cols);
        }
        var stepMajor = DeltaStepsKernel.Recurrent(q, k, v, g, beta, steps, heads, heads, kDim, vDim, DeltaStepOrder.StepMajor, null);
        var headMajor = DeltaStepsKernel.Recurrent(q, HeadMajor(k, kDim), HeadMajor(v, vDim), g, HeadMajor(beta, 1), steps, heads, heads, kDim, vDim,
            DeltaStepOrder.HeadMajor, null);
        Assert.Equal(stepMajor.Data, headMajor.Data);
    }

    [Fact]
    public void One_Step_Is_The_Existing_One_Write_Kernel()
    {
        const int tokens = 6, heads = 4, kDim = 6, vDim = 8;
        var (q, k, v, g, beta) = Inputs(tokens, 1, heads, heads, kDim, vDim, false, seed: 9);
        var mine = DeltaStepsKernel.Recurrent(q, k, v, g, beta, 1, heads, heads, kDim, vDim, DeltaStepOrder.StepMajor, null);
        var existing = GatedDeltaKernel.Recurrent(q, k, v, g, beta, heads, kDim, vDim, null);
        Assert.Equal(existing.Data, mine.Data);
    }

    [Fact]
    public void Gated_Group_Norm_Gates_Then_Normalises_Each_Group()
    {
        var rng = new Random(2);
        var x = Random(rng, 3, 12);
        var z = Random(rng, 3, 12);
        var weight = Random(rng, 1, 12).Data;
        var y = DeltaStepsKernel.GatedGroupNorm(x, z, weight, 1e-5, group: 4);
        for (int r = 0; r < 3; r++)
        {
            for (int start = 0; start < 12; start += 4)
            {
                var gated = Enumerable.Range(start, 4).Select(i => x.Data[r * 12 + i] * (z.Data[r * 12 + i] / (1.0 + Math.Exp(-z.Data[r * 12 + i])))).ToArray();
                double rms = Math.Sqrt(gated.Sum(a => a * a) / 4 + 1e-5);
                for (int i = 0; i < 4; i++)
                {
                    Assert.Equal(gated[i] / rms * weight[start + i], y.Data[r * 12 + start + i], 5);
                }
            }
        }
    }

    [Fact]
    public void Plan_Is_Single_Branches_Under_A_State_Loop()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);

        Assert.True(plan.RunsByVisit);
        Assert.Null(plan.DepthLoop);
        var loop = Assert.IsType<StateLoopOp>(plan.StateLoop);
        Assert.Equal((2, 6, 3, 4), (loop.Start, loop.End, loop.Passes, loop.MaxPasses));
        Assert.Equal(8 + 2 * 4, plan.Schedule.Count);
        Assert.Equal(LoopDepth.Visits(8, 2, 6, 3), plan.Schedule);

        string[] kinds = plan.Layers.Select(l => l.Attention is not null ? "softmax" : l.Branch!.DeltaSteps is not null ? "delta" : "ffn").ToArray();
        Assert.Equal(new[] { "delta", "ffn", "delta", "softmax", "ffn", "delta", "softmax", "ffn" }, kinds);
        Assert.All(plan.Layers, l => Assert.NotNull(l.Branch));
        Assert.All(plan.Layers.Take(2), l => Assert.Null(l.Branch!.Modulation));
        Assert.All(plan.Layers.Skip(2), l => Assert.NotNull(l.Branch!.Modulation));
        Assert.Equal(Activation.ReluSquared, plan.Layers[1].Ffn!.Dense!.Activation);
        var delta = plan.Layers[0].Branch!.DeltaSteps!;
        Assert.Equal((3, 2, 8, 8, 8, 32), (delta.Steps, delta.KeyGroups, delta.KeyDim, delta.ValueHeads, delta.ValueDim, delta.NormGroup));
        Assert.Null(GenericRuntime.BranchPathRefusal(plan));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(4)]
    public void Other_Loop_Counts_Match_Their_Goldens(int loops)
    {
        var (ids, _) = ArchZooTests.Golden("dory2");
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = LoopDepth.WithPasses(Planner.Plan(container, "target", store), loops);
        Assert.Equal(8 + (loops - 1) * 4, plan.Schedule.Count);
        using var session = new DecodeSession(plan, store) { AllowGpuEngine = false };
        var rows = new float[ids.Length][];
        rows[0] = session.Prefill([ids[0]]).FirstRow().ToArray();
        for (int t = 1; t < ids.Length; t++)
        {
            rows[t] = session.Step(ids[t]).FirstRow().ToArray();
        }
        double worst = ArchZooTests.WorstDiff(rows, GoldenForLoops(loops));
        Assert.True(worst < 2e-3, $"{loops} loops: worst logit diff {worst:G4}");
    }

    [Fact]
    public void More_Loops_Than_The_Conditioning_Knows_Are_Refused()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.Null(LoopDepth.Refusal(plan, 4));
        Assert.Contains("at most 4", LoopDepth.Refusal(plan, 5));
        Assert.Throws<UnsupportedOperatorException>(() => LoopDepth.WithPasses(plan, 0));
    }

    [Fact]
    public void Prefill_Of_Several_Tokens_Is_Token_By_Token_And_A_Rewind_Repeats()
    {
        var (ids, golden) = ArchZooTests.Golden("dory2");
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);

        using var session = new DecodeSession(plan, store) { AllowGpuEngine = false };
        var last = session.Prefill(ids[..8]).FirstRow().ToArray();
        Assert.True(ArchZooTests.WorstDiff([last], [golden[7]]) < 2e-3);

        // The runtime's own state: step, save, step on, take back, step again.
        var runtime = new GenericRuntime(plan, store);
        runtime.ResetSession();
        float[] Step(int token) => runtime.FinalNormAndHead(runtime.StepForward(token)).Row(0).ToArray();
        for (int t = 0; t < 6; t++)
        {
            Step(ids[t]);
        }
        var saved = runtime.SaveRowState();
        var first = Enumerable.Range(6, 4).Select(t => Step(ids[t])).ToArray();
        runtime.RestoreRowState(saved);
        var second = Enumerable.Range(6, 4).Select(t => Step(ids[t])).ToArray();
        Assert.Equal(first, second);
        Assert.True(ArchZooTests.WorstDiff(second, golden[6..10]) < 2e-3);
    }
}
