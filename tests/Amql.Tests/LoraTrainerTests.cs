using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Tests for <c>amql-cli lora-train</c>: LoRA on FFN down-projections with a
/// hand-written backward pass. The finite-difference check the trainer logs is
/// the proof that the backward pass is right for the last layer.
/// </summary>
[Collection("gpu")]
public class LoraTrainerTests
{
    private static string WriteContainer(TempDir dir)
    {
        var modelDir = Path.Combine(dir.Path, "model");
        SyntheticCheckpoint.WriteWithDims(modelDir, vocab: 12, hidden: 16, layers: 4,
            numQHeads: 2, numKvHeads: 1, headDim: 8, intermediate: 64);
        var containerPath = Path.Combine(dir.Path, "container");
        ModelToContainer.Encode(modelDir, containerPath, "synth-lora");
        return containerPath;
    }

    private static (LoraTrainReport Report, List<JsonElement> Log) Train(LoraTrainOptions options)
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(WriteContainer(dir));
        var log = new List<JsonElement>();
        var train = new[] { new LoraExample("one", new[] { 1, 2, 3, 4 }, new[] { 7, 9, 7 }) };
        var report = LoraTrainer.Train(container, "target", train, Array.Empty<LoraExample>(), options,
            entry => log.Add(JsonSerializer.SerializeToElement(entry, new JsonSerializerOptions
            {
                PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
                NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals,
            })));
        return (report, log);
    }

    [Fact]
    public void The_Last_Layer_Gradient_Matches_Finite_Differences()
    {
        var (_, log) = Train(new LoraTrainOptions { Steps = 1, Rank = 4, GradChecks = 2, ExtraDecodeTokens = 0 });
        var checks = log.Where(e => e.GetProperty("kind").GetString() == "gradcheck").ToList();
        Assert.Equal(2, checks.Count);
        foreach (var c in checks)
        {
            double predicted = c.GetProperty("predicted").GetDouble(), measured = c.GetProperty("measured").GetDouble();
            Assert.True(Math.Abs(predicted - measured) <= 1e-3 * Math.Max(1e-3, Math.Abs(measured)) + 1e-6,
                $"predicted {predicted}, measured {measured}");
        }
    }

    [Fact]
    public void Minibatches_With_Keep_Best_Return_The_Best_Evaluated_Adapter()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(WriteContainer(dir));
        var train = Enumerable.Range(0, 6).Select(i => new LoraExample($"t{i}", new[] { 1, 2, 3 + i % 3 }, new[] { 7, 9, 7 })).ToArray();
        var eval = new[] { new LoraExample("e", new[] { 1, 2, 4 }, new[] { 9, 7, 9 }) };
        var log = new List<JsonElement>();
        var report = LoraTrainer.Train(container, "target", train, eval,
            new LoraTrainOptions { Steps = 40, Rank = 4, LearningRate = 3e-2, GradChecks = 0, EvalEvery = 5, BatchSize = 2, KeepBest = true, Decode = false, TargetLoss = 0 },
            entry => log.Add(JsonSerializer.SerializeToElement(entry)));
        var evals = log.Where(e => e.GetProperty("kind").GetString() == "eval" && e.GetProperty("set").GetString() == "eval")
            .Select(e => e.GetProperty("loss").GetDouble()).ToList();
        Assert.Equal(9, evals.Count); // step 0, then every 5 steps
        Assert.Equal(evals.Skip(1).Min(), report.EvalAfter.Average(c => c.Loss), 9);
        Assert.Equal(40, log.Count(e => e.GetProperty("kind").GetString() == "step"));
    }

    [Fact]
    public void Training_Fits_One_Example()
    {
        var (report, _) = Train(new LoraTrainOptions { Steps = 200, Rank = 4, LearningRate = 1e-2, GradChecks = 0, EvalEvery = 50 });
        Assert.True(report.FinalLoss < report.InitialLoss / 4, $"loss {report.InitialLoss} -> {report.FinalLoss}");
        Assert.Single(report.Layers);
        Assert.Equal(3, report.Layers[0].Layer);
    }

    // ── over existing LoRAs (--over) ────────────────────────────────────

    /// <summary>A LoRA that overlaps the trained down-projection of layer 3, changes that layer's FFN input
    /// (gate, up), a layer below (attention q, down of layer 1) and the tied embedding/head.</summary>
    private static string WriteOver(string dir, ComponentOpPlan plan, OperandStore store, int seed)
    {
        var dense3 = plan.Layers[3].Ffn!.Dense!;
        var refs = new[] { dense3.Down, dense3.Up, dense3.Gate!, plan.Layers[1].Ffn!.Dense!.Down, plan.Layers[0].Attention!.QProj, plan.Output!.Projection };
        var targets = refs.Select(r => (r.ObjectId, r.TensorName, store.TensorInfo(r.ObjectId, r.TensorName).Shape))
            .Select(t => (t.ObjectId, t.TensorName, t.Shape[0], t.Shape[1])).Distinct().ToList();
        return AdapterHotSwapTests.WriteLora(dir, targets, 1.5, seed);
    }

    private static List<LoraExample> Examples(string prefix, int count, int offset) =>
        Enumerable.Range(0, count).Select(i => new LoraExample($"{prefix}{i}", new[] { 1, 2, 3 + (i + offset) % 5 }, new[] { 7, 9 - (i + offset) % 2, 7 })).ToList();

    [Fact]
    public void With_An_Over_Lora_The_Trained_Gradient_Matches_Central_Differences()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(WriteContainer(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var over = LoraAdapter.Load(WriteOver(Path.Combine(dir.Path, "a"), plan, store, 11));
        var patch = LoraTrainer.OverPatch([over], store);
        Assert.NotNull(patch);

        // The trained LoRA on layer 3's down-projection (exact gradient), away from zero so A's gradient counts too.
        var dense = plan.Layers[3].Ffn!.Dense!;
        var rng = new Random(5);
        float[] Values(int n, double size) => Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * size)).ToArray();
        var lora = new LoraLayer
        {
            Layer = 3, Down = dense.Down, Hidden = plan.HiddenSize, Inter = dense.IntermediateSize, Rank = 4, Scale = 2,
            A = Values(4 * dense.IntermediateSize, 0.3), B = Values(plan.HiddenSize * 4, 0.3),
        };
        var examples = Examples("g", 3, 0);
        var loras = new List<LoraLayer> { lora };

        double Loss(DecodeSession session)
        {
            var caches = examples.Select(e => LoraTrainer.Prefix(session.Runtime, e, 3)).ToList();
            return examples.Select((e, i) => LoraTrainer.LossAndGrad(session.Runtime, plan, e, caches[i], 3, loras, null).Loss).Sum();
        }

        using var session = LoraTrainer.OpenSession(plan, store, patch, loras);
        using (var bare = LoraTrainer.OpenSession(plan, store, null, loras))
            Assert.True(Math.Abs(Loss(session) - Loss(bare)) > 1e-2, "the over-LoRA should change the loss");

        var rt = session.Runtime;
        var cache = examples.Select(e => LoraTrainer.Prefix(rt, e, 3)).ToList();
        var grads = new List<(float[] A, float[] B)> { (new float[lora.A.Length], new float[lora.B.Length]) };
        for (int i = 0; i < examples.Count; i++)
            LoraTrainer.LossAndGrad(rt, plan, examples[i], cache[i], 3, loras, grads);
        var g = grads[0].A.Concat(grads[0].B).ToArray();

        // Three unit directions over (A, B): random in A only, random in B only, and the gradient's own.
        var directions = new List<double[]>();
        double[] Unit(double[] d)
        {
            double n = Math.Sqrt(d.Sum(x => x * x));
            return d.Select(x => x / n).ToArray();
        }
        directions.Add(Unit(g.Select((_, j) => j < lora.A.Length ? rng.NextDouble() * 2 - 1 : 0).ToArray()));
        directions.Add(Unit(g.Select((_, j) => j >= lora.A.Length ? rng.NextDouble() * 2 - 1 : 0).ToArray()));
        directions.Add(Unit(g.Select(x => (double)x).ToArray()));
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
            double plus = Loss(session);
            Move(d, -step);
            double minus = Loss(session);
            Move(d, 0);
            double measured = (plus - minus) / (2 * step);
            // The tolerance of the trainer's own check above: 0.1% of the derivative, plus 1e-6.
            Assert.True(Math.Abs(predicted - measured) <= 1e-3 * Math.Max(1e-3, Math.Abs(measured)) + 1e-6,
                $"predicted {predicted}, measured {measured}");
        }
    }

    [Fact]
    public void Training_Over_No_Lora_Is_Training_As_Before()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(WriteContainer(dir));
        var options = new LoraTrainOptions { Steps = 8, Rank = 4, Layers = new[] { 1, 3 }, LearningRate = 1e-2, EvalEvery = 4 };
        LoraTrainReport Run(IReadOnlyList<LoraAdapter>? over) =>
            LoraTrainer.Train(container, "target", Examples("t", 4, 0), Examples("e", 2, 3), options, _ => { }, null, over);
        var before = Run(null);
        var empty = Run([]);
        Assert.Equal(before.FinalLoss, empty.FinalLoss);
        Assert.Equal(before.InitialLoss, empty.InitialLoss);
        for (int i = 0; i < before.Layers.Count; i++)
        {
            Assert.Equal(before.Layers[i].A, empty.Layers[i].A);
            Assert.Equal(before.Layers[i].B, empty.Layers[i].B);
        }
    }
}
