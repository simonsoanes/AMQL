using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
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

    // Proves null and empty --over are equivalent (both compose to no patch), NOT that training is unchanged from
    // before --over existed: both arms run the same trainer. The golden "as before" check is a separate test.
    [Fact]
    public void Null_And_Empty_Over_Give_The_Same_Training()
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

    /// <summary>The acceptance of docs/ariadne-self-improvement.md S5: train B over A, serve the container with
    /// A and B as the server composes them, and the losses are the ones the run reported.</summary>
    [Fact]
    public void A_Lora_Trained_Over_Another_Served_Beside_It_Gives_The_Reported_Losses()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(WriteContainer(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        string aDir = WriteOver(Path.Combine(dir.Path, "a"), plan, store, 13);
        string bDir = Path.Combine(dir.Path, "b");
        Directory.CreateDirectory(bDir);
        var over = TrainedLora.ReadOver(aDir, bDir);
        var trainedOver = TrainedLora.OverJson(over);
        var frozen = Factors(over[0]);
        var train = Examples("t", 4, 0);
        var eval = Examples("e", 3, 2);
        var log = new List<JsonElement>();
        var report = LoraTrainer.Train(container, "target", train, eval,
            // Adam: the not-vacuous margin below was set under it (Rowan, the default since 2027-01-01, has its own tests).
            new LoraTrainOptions { Steps = 30, Rank = 4, Layers = new[] { 2, 3 }, LearningRate = 1e-2, GradChecks = 0, EvalEvery = 10, TargetLoss = 0, Optimizer = LoraOptimizer.Adam },
            entry => log.Add(JsonSerializer.SerializeToElement(entry)), null, over);
        Assert.Equal(new[] { 2, 3 }, report.Layers.Select(l => l.Layer));
        Assert.Contains(log, e => e.GetProperty("kind").GetString() == "over");
        TrainedLora.Save(bDir, report.Layers, container.Index.Model, trainedOver);

        // As a model's settings load them (ModelHost): each folder read under its name, checked, composed at weight 1.
        var a = LoraAdapter.Load(aDir, "a");
        var b = LoraAdapter.Load(bDir, "b");
        a.ValidateAgainst(store);
        b.ValidateAgainst(store);
        // No update reached A: its factors as training held them, and as its folder holds them, are as they were read.
        Assert.Equal(frozen, Factors(over[0]));
        Assert.Equal(frozen, Factors(a));

        double Served(WeightPatch? patch, IReadOnlyList<LoraExample> examples)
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
        var both = LoraAdapter.Compose([(a, 1.0), (b, 1.0)]);
        double servedTrain = Served(both, train), servedEval = Served(both, eval);
        double reportedEval = report.EvalAfter.Average(c => c.Loss);
        // f32 sums in another order (one merged delta, decode step by step): far below what training moves.
        Assert.True(Math.Abs(servedTrain - report.FinalLoss) <= 1e-5, $"served train loss {servedTrain}, reported final {report.FinalLoss}");
        Assert.True(Math.Abs(servedEval - reportedEval) <= 1e-5, $"served held-out loss {servedEval}, reported {reportedEval}");
        Assert.True(report.FinalLoss < report.InitialLoss / 2, $"loss {report.InitialLoss} -> {report.FinalLoss}");
        // Not vacuous: B served without A gives other losses.
        double withoutA = Served(LoraAdapter.Compose([(b, 1.0)]), train);
        Assert.True(Math.Abs(withoutA - report.FinalLoss) > 1e-2, $"B alone {withoutA}, with A {report.FinalLoss}");

        var config = JsonNode.Parse(File.ReadAllText(Path.Combine(bDir, LoraAdapter.ConfigFile)))!.AsObject();
        var recorded = Assert.Single(config["trained_over"]!.AsArray())!.AsObject();
        Assert.Equal("a", (string?)recorded["name"]);
        Assert.Equal(Path.GetFullPath(aDir), (string?)recorded["path"]);
        Assert.Equal(Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(Path.Combine(aDir, LoraAdapter.TensorsFile)))),
            (string?)recorded["sha256"]![LoraAdapter.TensorsFile]);
        Assert.Equal(AdapterFiles.Sha256Of(aDir), (string?)recorded["adapter_sha256"]);
    }

    /// <summary>
    /// Dense training is bit-for-bit what it was before the shared-expert case (S10) was added: the golden values were
    /// captured from the trainer at 68c9721, before that change, with AMQL_GPU=0 (the managed path on the CPU). They
    /// cover the gradient of a non-zero LoRA on two layers (LoraGrads, HeadLossGrad) and an 8-step run (forward path,
    /// Adam, evaluation). A different CPU's float summation order is not expected to differ (the kernels are
    /// deterministic per row), but this golden is a statement about this code on x64, not about other hardware.
    /// </summary>
    [Fact]
    public void Dense_Training_Is_Bit_Identical_To_The_Pre_Shared_Expert_Trainer()
    {
        if (CudaShim.Enabled)
            return; // the golden is the managed CPU path's; GEMMs on a GPU round differently
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(WriteContainer(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var rng = new Random(17);
        float[] Values(int n) => Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * 0.3)).ToArray();
        var loras = new[] { 1, 3 }.Select(l => new LoraLayer
        {
            Layer = l, Down = plan.Layers[l].Ffn!.Dense!.Down, Hidden = plan.HiddenSize, Inter = plan.Layers[l].Ffn!.Dense!.IntermediateSize,
            Rank = 4, Scale = 2, A = Values(4 * plan.Layers[l].Ffn!.Dense!.IntermediateSize), B = Values(plan.HiddenSize * 4),
        }).ToList();
        var examples = Examples("g", 3, 0);
        var grads = loras.Select(l => (A: new float[l.A.Length], B: new float[l.B.Length])).ToList();
        double loss = 0;
        using (var session = LoraTrainer.OpenSession(plan, store, null, loras))
        {
            foreach (var e in examples)
                loss += LoraTrainer.LossAndGrad(session.Runtime, plan, e, LoraTrainer.Prefix(session.Runtime, e, 1), 1, loras, grads).Loss;
        }
        string Hash(IEnumerable<float[]> arrays) =>
            Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(arrays.SelectMany(a => a).SelectMany(BitConverter.GetBytes).ToArray()));
        string grad = $"{BitConverter.DoubleToInt64Bits(loss):x16} {Hash(grads.SelectMany(g => new[] { g.A, g.B }))}";
        Assert.True(grad == Golden.Grad, "gradient: " + grad);

        var report = LoraTrainer.Train(container, "target", Examples("t", 4, 0), Examples("e", 2, 3),
            new LoraTrainOptions { Steps = 8, Rank = 4, Layers = new[] { 1, 3 }, LearningRate = 1e-2, EvalEvery = 4, Optimizer = LoraOptimizer.Adam }, _ => { });   // the recorded run was Adam's
        string run = $"{BitConverter.DoubleToInt64Bits(report.InitialLoss):x16} {BitConverter.DoubleToInt64Bits(report.FinalLoss):x16} " +
            Hash(report.Layers.SelectMany(l => new[] { l.A, l.B }));
        Assert.True(run == Golden.Run, "run: " + run);
    }

    private static class Golden
    {
        public const string Grad = "4045e6c8b466c12c ff847a9635d2dedb0bef600c39f700ac8c267f1530ba1db367a15fa2152edef4";
        public const string Run = "4013ac7a877ac758 401752daeb6e8bda 13108b5d4f687ce5e9929cc2aae4a092cc417c7314347dec37a0d2ffbc707d28";
    }

    /// <summary>Every A and B of a LoRA, copied out in order.</summary>
    private static float[] Factors(LoraAdapter lora) => lora.Targets.SelectMany(t => t.A.Concat(t.B)).ToArray();

    [Fact]
    public void Over_Loras_That_Cannot_Be_Served_Beside_The_Trained_One_Are_Refused()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(WriteContainer(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        string a = WriteOver(Path.Combine(dir.Path, "a"), plan, store, 1);
        string again = WriteOver(Path.Combine(dir.Path, "x", "a"), plan, store, 2);
        string Refusal(string list, string outDir) => Assert.ThrowsAny<Exception>(() => TrainedLora.ReadOver(list, outDir)).Message;

        Assert.Contains("--over " + Path.Combine(dir.Path, "none"), Refusal(Path.Combine(dir.Path, "none"), Path.Combine(dir.Path, "b")));
        Assert.Contains("empty entry", Refusal(a + ",", Path.Combine(dir.Path, "b")));
        Assert.Contains("twice", Refusal(a + "," + again, Path.Combine(dir.Path, "b")));
        Assert.Contains("also --out", Refusal(a, a));
        Assert.Contains("folder name 'a'", Refusal(a, Path.Combine(dir.Path, "y", "a")));
        Assert.Equal(2, TrainedLora.ReadOver(a + "," + WriteOver(Path.Combine(dir.Path, "c"), plan, store, 3), Path.Combine(dir.Path, "b")).Count);

        // A target the model does not have at that shape: the trainer refuses it, naming the LoRA.
        string wrong = AdapterHotSwapTests.WriteLora(Path.Combine(dir.Path, "wrong"), [("nope", "w", 3, 4)], 1, 1);
        var e = Assert.Throws<MergeException>(() => LoraTrainer.Train(container, "target", Examples("t", 1, 0), [],
            new LoraTrainOptions { Steps = 1 }, _ => { }, null, [LoraAdapter.Load(wrong)]));
        Assert.Contains("--over " + wrong, e.Message);
    }
}
