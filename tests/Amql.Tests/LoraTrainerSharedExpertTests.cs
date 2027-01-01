using System.Text.Json;
using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// lora-train on a routed FFN's shared expert (docs/ariadne-self-improvement.md, S10 A), on the two smallest
/// arch-zoo fixtures with that structure: qwen2_moe (routed experts, a shared expert and its sigmoid gate, a
/// single-stream residual) and qwen4_exp-tiny (the same FFN in a four-stream gated residual with a final read, as
/// the production model has). The gradient is checked against central differences of the runtime's own loss; the
/// trained adapter is served as the server composes it.
/// <para>Not covered here: an earlier layer's gradient (the direct residual path, an approximation the trainer
/// measures and logs), the GPU (these run on the managed CPU path), and the real model.</para>
/// </summary>
[Collection("gpu")]
public sealed class LoraTrainerSharedExpertTests
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    private static string Encode(TempDir dir, string fixture)
    {
        string containerDir = Path.Combine(dir.Path, fixture);
        ModelToContainer.Encode(Path.Combine(Zoo, fixture), containerDir, fixture,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        return containerDir;
    }

    private static List<LoraExample> Examples(string prefix, int count, int offset) =>
        Enumerable.Range(0, count).Select(i => new LoraExample($"{prefix}{i}",
            new[] { 5, 17, 33 + (i + offset) % 7, 60 }, new[] { 90, 101 - (i + offset) % 3, 90 })).ToList();

    [Theory]
    [InlineData("qwen2_moe")]
    [InlineData("qwen4_exp-tiny")]
    public void The_Last_Layers_Shared_Expert_Gradient_Matches_Central_Differences(string fixture)
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir, fixture));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        int last = plan.Layers.Count - 1;
        Assert.Null(plan.Layers[last].Ffn!.Dense);
        var site = LoraTrainer.SiteOf(plan, last, out var why);
        Assert.True(site is not null, why);
        Assert.NotNull(site.Gate);
        Assert.Equal(plan.Layers[last].Ffn!.Routed!.SharedExpert!.Down, site.Ffn.Down);
        Assert.Equal(fixture == "qwen4_exp-tiny", plan.FinalMixer is not null);

        var rng = new Random(7);
        float[] Values(int n, double size) => Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * size)).ToArray();
        var lora = new LoraLayer
        {
            Layer = last, Down = site.Ffn.Down, Hidden = plan.HiddenSize, Inter = site.Ffn.IntermediateSize, Rank = 4, Scale = 2,
            A = Values(4 * site.Ffn.IntermediateSize, 0.3), B = Values(plan.HiddenSize * 4, 0.3),
        };
        var loras = new List<LoraLayer> { lora };
        var examples = Examples("g", 3, 0);
        using var session = LoraTrainer.OpenSession(plan, store, null, loras);
        var rt = session.Runtime;
        var cache = examples.Select(e => LoraTrainer.Prefix(rt, e, last)).ToList();
        double Loss() => examples.Select((e, i) => LoraTrainer.LossAndGrad(rt, plan, e, cache[i], last, loras, null).Loss).Sum();

        var grads = new List<(float[] A, float[] B)> { (new float[lora.A.Length], new float[lora.B.Length]) };
        for (int i = 0; i < examples.Count; i++)
            LoraTrainer.LossAndGrad(rt, plan, examples[i], cache[i], last, loras, grads);
        var g = grads[0].A.Concat(grads[0].B).ToArray();
        Assert.True(LoraTrainer.SumSq(g) > 1e-8, "the gradient should not vanish");

        double[] Unit(double[] d)
        {
            double n = Math.Sqrt(d.Sum(x => x * x));
            return d.Select(x => x / n).ToArray();
        }
        var directions = new List<double[]>
        {
            Unit(g.Select((_, j) => j < lora.A.Length ? rng.NextDouble() * 2 - 1 : 0).ToArray()),
            Unit(g.Select((_, j) => j >= lora.A.Length ? rng.NextDouble() * 2 - 1 : 0).ToArray()),
            Unit(g.Select(x => (double)x).ToArray()),
        };
        var a0 = (float[])lora.A.Clone();
        var b0 = (float[])lora.B.Clone();
        void Move(double[] d, double h)
        {
            for (int j = 0; j < a0.Length; j++)
                lora.A[j] = (float)(a0[j] + h * d[j]);
            for (int j = 0; j < b0.Length; j++)
                lora.B[j] = (float)(b0[j] + h * d[a0.Length + j]);
        }
        const double step = 1e-2;
        foreach (var d in directions)
        {
            double predicted = g.Select((x, j) => x * d[j]).Sum();
            Move(d, step);
            double plus = Loss();
            Move(d, -step);
            double minus = Loss();
            Move(d, 0);
            double measured = (plus - minus) / (2 * step);
            // The dense trainer's own tolerance: 0.1% of the derivative, plus 1e-6.
            Assert.True(Math.Abs(predicted - measured) <= 1e-3 * Math.Max(1e-3, Math.Abs(measured)) + 1e-6,
                $"{fixture}: predicted {predicted}, measured {measured}");
        }
    }

    /// <summary>The S5 acceptance for a shared expert: train (over another LoRA, or over none), then serve the
    /// container with the LoRAs as the server composes them; the losses are the ones the run reported.</summary>
    [Theory]
    [InlineData("qwen2_moe", false)]
    [InlineData("qwen2_moe", true)]
    [InlineData("qwen4_exp-tiny", false)]
    [InlineData("qwen4_exp-tiny", true)]
    public void A_Shared_Expert_Lora_Served_Gives_The_Reported_Losses(string fixture, bool withOver)
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir, fixture));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        int last = plan.Layers.Count - 1;
        string bDir = Path.Combine(dir.Path, "b");
        Directory.CreateDirectory(bDir);
        IReadOnlyList<LoraAdapter>? over = null;
        string? aDir = null;
        if (withOver)
        {
            // Over the trained shared expert's own down-projection and its gate/up, the router and a layer below.
            var shared = plan.Layers[last].Ffn!.Routed!.SharedExpert!;
            var refs = new[] { shared.Down, shared.Up, shared.Gate!, plan.Layers[last].Ffn!.Routed!.Router, plan.Layers[0].Ffn!.Routed!.SharedExpert!.Down };
            var targets = refs.Select(r => (r.ObjectId, r.TensorName, Shape: store.TensorInfo(r.ObjectId, r.TensorName).Shape))
                .Select(t => (t.ObjectId, t.TensorName, t.Shape[0], t.Shape[1])).ToList();
            aDir = AdapterHotSwapTests.WriteLora(Path.Combine(dir.Path, "a"), targets, 1.5, 21);
            over = TrainedLora.ReadOver(aDir, bDir);
        }
        var train = Examples("t", 4, 0);
        var eval = Examples("e", 3, 2);
        var log = new List<JsonElement>();
        var report = LoraTrainer.Train(container, "target", train, eval,
            new LoraTrainOptions { Steps = 30, Rank = 4, LearningRate = 1e-2, GradChecks = 1, EvalEvery = 10, TargetLoss = 0, Optimizer = LoraOptimizer.Adam },   // margins set under Adam
            entry => log.Add(JsonSerializer.SerializeToElement(entry)), null, over);
        var trained = Assert.Single(report.Layers);
        Assert.Equal(last, trained.Layer);
        Assert.Equal(plan.Layers[last].Ffn!.Routed!.SharedExpert!.Down, trained.Down);
        Assert.True(report.FinalLoss < report.InitialLoss / 2, $"loss {report.InitialLoss} -> {report.FinalLoss}");
        TrainedLora.Save(bDir, report.Layers, container.Index.Model, over is null ? null : TrainedLora.OverJson(over));

        var b = LoraAdapter.Load(bDir, "b");
        b.ValidateAgainst(store);
        var served = new List<(LoraAdapter, double)>();
        if (aDir is not null)
        {
            var a = LoraAdapter.Load(aDir, "a");
            a.ValidateAgainst(store);
            served.Add((a, 1.0));
        }
        served.Add((b, 1.0));
        var patch = LoraAdapter.Compose(served);
        double servedTrain = Served(plan, store, patch, train), servedEval = Served(plan, store, patch, eval);
        // f32 sums in another order (one merged delta, decode step by step): far below what training moves.
        Assert.True(Math.Abs(servedTrain - report.FinalLoss) <= 1e-5, $"served train loss {servedTrain}, reported final {report.FinalLoss}");
        Assert.True(Math.Abs(servedEval - report.EvalAfter.Average(c => c.Loss)) <= 1e-5,
            $"served held-out loss {servedEval}, reported {report.EvalAfter.Average(c => c.Loss)}");
        if (aDir is not null)
        {
            // Not vacuous: B served without A gives other losses.
            double withoutA = Served(plan, store, LoraAdapter.Compose([(b, 1.0)]), train);
            Assert.True(Math.Abs(withoutA - report.FinalLoss) > 1e-2, $"B alone {withoutA}, with A {report.FinalLoss}");
        }
    }

    [Fact]
    public void A_Layer_Below_The_Ngram_Embedding_Or_Without_A_Shared_Expert_Is_Refused()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir, "qwen4_exp-tiny"));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        int ngram = Enumerable.Range(0, plan.Layers.Count).First(l => plan.Layers[l].Ngram is not null);
        var e = Assert.Throws<MergeException>(() => LoraTrainer.Train(container, "target", Examples("t", 1, 0), [],
            new LoraTrainOptions { Steps = 1, Layers = [ngram] }, _ => { }));
        Assert.Contains($"layer {ngram} reads token ids", e.Message);

        // A model whose routed FFN has no shared expert: nothing for the LoRA to sit on.
        using var olmoe = Vindex3Container.Open(Encode(dir, "olmoe"));
        e = Assert.Throws<MergeException>(() => LoraTrainer.Train(olmoe, "target", Examples("t", 1, 0), [],
            new LoraTrainOptions { Steps = 1 }, _ => { }));
        Assert.Contains("no dense FFN or shared expert reaching the residual directly: its FFN is routed experts with no shared expert", e.Message);
    }

    /// <summary>Mean per-token cross-entropy of each completion, decoded step by step as a served model decodes.</summary>
    internal static double Served(ComponentOpPlan plan, OperandStore store, WeightPatch? patch, IReadOnlyList<LoraExample> examples)
    {
        using var session = new DecodeSession(plan, store, patch) { AllowGpuEngine = false };
        double mean = 0;
        foreach (var e in examples)
        {
            session.Reset();
            var logits = session.Prefill(e.Prompt);
            double loss = 0;
            for (int t = 0; t < e.Completion.Length; t++)
            {
                if (t > 0)
                    logits = session.Step(e.Completion[t - 1]);
                var row = logits.Row(0);
                float max = float.NegativeInfinity;
                foreach (var v in row)
                    max = Math.Max(max, v);
                double sum = 0;
                foreach (var v in row)
                    sum += Math.Exp(v - max);
                loss += max + Math.Log(sum) - row[e.Completion[t]];
            }
            mean += loss / e.Completion.Length / examples.Count;
        }
        return mean;
    }
}
