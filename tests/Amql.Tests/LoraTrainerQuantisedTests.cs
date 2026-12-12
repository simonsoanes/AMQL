using System.Text.Json;
using System.Text.RegularExpressions;
using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Safetensors;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// lora-train on a quantised container laid out as the production model is (S10 B): qwen4_exp-tiny with every
/// matrix stored as BF16, then quantised to NVFP4 by nearest rounding (no GPU) with the shared experts kept at BF16,
/// so the routed experts and the attention projections are FP4 and the LoRA's down-projection is BF16. Trained in
/// the lean working set (weights as stored, read as used), the adapter is served as the server composes it.
/// <para>Not covered: the real 35B container, the GPU (the lean set puts dense matrices on the device when CUDA is
/// on; these run with it off), and memory actually held on a large model (the choice is tested as arithmetic).</para>
/// </summary>
[Collection("gpu")]
public sealed class LoraTrainerQuantisedTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private static List<LoraExample> Examples(string prefix, int count, int offset) =>
        Enumerable.Range(0, count).Select(i => new LoraExample($"{prefix}{i}",
            new[] { 5, 17, 33 + (i + offset) % 7, 60 }, new[] { 90, 101 - (i + offset) % 3, 90 })).ToList();

    private string QuantisedContainer() => QuantisedContainer(_dir.Path);

    /// <summary>A Qwen4 fixture as the production model is laid out: experts and attention NVFP4 (nearest rounding),
    /// the shared experts BF16. Written under <paramref name="root"/>. qwen4_exp-tiny by default; the device engine
    /// needs <c>qwen4_exp-gdn-tiny</c>, the same model with linear-attention heads of 64 (the engine's kernels take
    /// key heads of 64 or 128).</summary>
    internal static string QuantisedContainer(string root, string fixture = "qwen4_exp-tiny")
    {
        string source = Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", fixture);
        string copy = Path.Combine(root, "bf16-checkpoint");
        Directory.CreateDirectory(copy);
        foreach (var file in Directory.EnumerateFiles(source).Where(f => Path.GetFileName(f) != "model.safetensors"))
            File.Copy(file, Path.Combine(copy, Path.GetFileName(file)));
        using (var st = SafetensorsFile.Open(Path.Combine(source, "model.safetensors")))
        {
            var tensors = st.TensorNames.Order(StringComparer.Ordinal).Select(n =>
            {
                var info = st.GetTensor(n);
                if (info.Shape.Length != 2 || info.Dtype != Dtype.F32)
                    return new TensorPayload { Name = n, Dtype = info.Dtype, Shape = info.Shape, Data = st.ReadBytes(info) };
                var values = st.DecodeF32(info);
                var bytes = new byte[values.Length * 2];
                for (int i = 0; i < values.Length; i++)
                    BitConverter.TryWriteBytes(bytes.AsSpan(i * 2), BitPattern.EncodeBf16(values[i]));
                return new TensorPayload { Name = n, Dtype = Dtype.BF16, Shape = info.Shape, Data = bytes };
            }).ToList();
            SafetensorsWriter.Write(Path.Combine(copy, "model.safetensors"), tensors);
        }
        string bf16 = Path.Combine(root, "bf16");
        ModelToContainer.Encode(copy, bf16, "qwen4-tiny", new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        string quantised = Path.Combine(root, "nvfp4");
        QuantiseContainer.Transform(bf16, quantised, new QuantiseOptions(Fp4Format.Nvfp4)
        {
            Rounding = Fp4Rounding.Nearest,
            Keep = new Regex(@"\.shared_expert\."),
        });
        return quantised;
    }

    [Fact]
    public void A_Shared_Expert_Lora_Trained_Lean_On_An_Nvfp4_Container_Serves_The_Reported_Losses()
    {
        using var container = Vindex3Container.Open(QuantisedContainer());
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        int last = plan.Layers.Count - 1;
        var routed = plan.Layers[last].Ffn!.Routed!;
        // The production layout: routed experts and attention at 4 bits, the shared expert as BF16.
        Assert.Equal(Dtype.FP4, store.DtypeOf(routed.Router.ObjectId, $"{routed.ExpertDownPrefix}0.{routed.ExpertDownStem}"));
        Assert.Equal(Dtype.BF16, store.DtypeOf(routed.SharedExpert!.Down.ObjectId, routed.SharedExpert.Down.TensorName));
        Assert.True(store.IsScaled(routed.Router.ObjectId, $"{routed.ExpertDownPrefix}0.{routed.ExpertDownStem}"));

        // In the lean set a routed expert is held as its 4-bit packs, not widened.
        using (var lean = new DecodeSession(plan, store, null, WeightWorkingSet.Lean) { AllowGpuEngine = false })
        {
            var expert = lean.Runtime.Weights.ExpertMatrix(new OperandRef(routed.Router.ObjectId, $"{routed.ExpertDownPrefix}0.{routed.ExpertDownStem}"),
                routed.HiddenSize, routed.ExpertIntermediateSize);
            Assert.NotNull(expert.Scaled);
        }

        var train = Examples("t", 4, 0);
        var eval = Examples("e", 3, 2);
        var log = new List<JsonElement>();
        var options = new LoraTrainOptions
        {
            Steps = 30, Rank = 4, LearningRate = 1e-2, GradChecks = 2, EvalEvery = 10, TargetLoss = 0, WorkingSet = WeightWorkingSet.Lean,
        };
        var report = LoraTrainer.Train(container, "target", train, eval, options, entry => log.Add(JsonSerializer.SerializeToElement(entry)));
        var memory = Assert.Single(log, e => e.GetProperty("kind").GetString() == "memory");
        Assert.Equal("Lean", memory.GetProperty("workingSet").GetString());
        var checks = log.Where(e => e.GetProperty("kind").GetString() == "gradcheck").ToList();
        Assert.Equal(2, checks.Count);
        foreach (var c in checks)
        {
            double predicted = c.GetProperty("predicted").GetDouble(), measured = c.GetProperty("measured").GetDouble();
            Assert.True(Math.Abs(predicted - measured) <= 1e-3 * Math.Max(1e-3, Math.Abs(measured)) + 1e-6,
                $"predicted {predicted}, measured {measured}");
        }
        Assert.True(report.FinalLoss < report.InitialLoss / 2, $"loss {report.InitialLoss} -> {report.FinalLoss}");
        Assert.Equal(routed.SharedExpert.Down, Assert.Single(report.Layers).Down);

        string bDir = Path.Combine(_dir.Path, "b");
        Directory.CreateDirectory(bDir);
        TrainedLora.Save(bDir, report.Layers, container.Index.Model, null);
        var b = LoraAdapter.Load(bDir, "b");
        b.ValidateAgainst(store);
        var patch = LoraAdapter.Compose([(b, 1.0)]);
        // Served on the managed path in its default working set (resident f32, FP4 widened exactly).
        double servedTrain = LoraTrainerSharedExpertTests.Served(plan, store, patch, train);
        double servedEval = LoraTrainerSharedExpertTests.Served(plan, store, patch, eval);
        Assert.True(Math.Abs(servedTrain - report.FinalLoss) <= 1e-5, $"served train loss {servedTrain}, reported final {report.FinalLoss}");
        Assert.True(Math.Abs(servedEval - report.EvalAfter.Average(c => c.Loss)) <= 1e-5,
            $"served held-out loss {servedEval}, reported {report.EvalAfter.Average(c => c.Loss)}");
    }

    /// <summary>
    /// What a hot swap needs from the weights, checked on the host side (the device engine itself needs a GPU): a LoRA
    /// composed as the server composes it, on a BF16 shared expert beside NVFP4 experts and attention, gives the device
    /// the shared expert as BF16 bits of the stored size (so <c>GpuEngine.CheckLayout</c>'s buffer-by-buffer sizes are
    /// unchanged), leaves every 4-bit tensor as stored, and with the patch taken away gives back the stored bits
    /// exactly. A delta on a 4-bit tensor instead takes it out of the 4-bit form (a change of layout, refused in place).
    /// <para>Unverified here: the engine's StageWeights/ApplyWeights/OverwriteWeights on a device.</para>
    /// </summary>
    [Fact]
    public void A_Shared_Expert_Lora_Keeps_The_Device_Layout_And_Its_Removal_Restores_The_Stored_Bits()
    {
        using var container = Vindex3Container.Open(QuantisedContainer());
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        int last = plan.Layers.Count - 1;
        var routed = plan.Layers[last].Ffn!.Routed!;
        var down = routed.SharedExpert!.Down;
        int hidden = plan.HiddenSize, inter = routed.SharedExpert.IntermediateSize;
        var rng = new Random(3);
        float[] Values(int n) => Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * 0.3)).ToArray();
        string dir = Path.Combine(_dir.Path, "hot");
        Directory.CreateDirectory(dir);
        TrainedLora.Save(dir, [new LoraLayer { Layer = last, Down = down, Hidden = hidden, Inter = inter, Rank = 4, Scale = 2, A = Values(4 * inter), B = Values(hidden * 4) }],
            container.Index.Model, null);
        var patch = LoraAdapter.Compose([(LoraAdapter.Load(dir, "hot"), 1.0)]);
        Assert.True(patch.KeepStoredPrecision);

        using var session = new DecodeSession(plan, store, null, WeightWorkingSet.ResidentF32) { AllowGpuEngine = false };
        var plain = session.Runtime.Weights.Over(store, null);
        var patched = session.Runtime.Weights.Over(store, patch);
        var removed = patched.Over(store, null);

        var (bits0, f0) = plain.DeviceSource(down, hidden, inter);
        var (bits1, f1) = patched.DeviceSource(down, hidden, inter);
        var (bits2, _) = removed.DeviceSource(down, hidden, inter);
        Assert.Null(f0);
        Assert.Null(f1);
        Assert.Equal(bits0!.Length, bits1!.Length);
        Assert.NotEqual(bits0, bits1);
        Assert.Equal(bits0, bits2);
        var (_, stored) = store.ResolveBf16(down.ObjectId, down.TensorName, SegmentRead.Once);
        Assert.Equal(stored, bits0);

        var expert = new OperandRef(routed.Router.ObjectId, $"{routed.ExpertDownPrefix}0.{routed.ExpertDownStem}");
        Assert.NotNull(patched.StoredFp4(expert));
        // A delta on a 4-bit tensor: it is no longer read as stored, so the device would hold it in another form.
        var onExpert = WeightPatch.FromEntries([new WeightPatchEntry(expert.ObjectId, expert.TensorName, [hidden, routed.ExpertIntermediateSize],
            new float[hidden * routed.ExpertIntermediateSize])], keepStoredPrecision: true);
        var fp4Patched = session.Runtime.Weights.Over(store, onExpert);
        Assert.Null(fp4Patched.StoredFp4(expert));
        Assert.Null(fp4Patched.DeviceRawFp4(expert));
        Assert.NotNull(fp4Patched.DeviceSource(expert, hidden, routed.ExpertIntermediateSize).F32);
    }

    /// <summary>The head under the lean working set stays as its stored BF16 bits through a training step: the
    /// loader hands it back as bits (WeightLoader.LeanFromStore, HoldAsBf16Always) and the head's backward reads it a
    /// row at a time (Tensor2D.CopyRowTo), so nothing widens it whole. On the CPU; with CUDA the lean set may hold it
    /// on the device, where CopyRowTo reads the host bits back once (kept as bits beside the device copy).</summary>
    [Fact]
    public void The_Head_Stays_Bf16_Bits_Through_A_Lean_Training_Step()
    {
        if (CudaShim.Enabled)
        {
            return;
        }
        using var container = Vindex3Container.Open(QuantisedContainer());
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var head = plan.Output!.Projection;
        Assert.Equal(Dtype.BF16, store.DtypeOf(head.ObjectId, head.TensorName));
        int last = plan.Layers.Count - 1;
        var site = LoraTrainer.SiteOf(plan, last, out _)!;
        var rng = new Random(5);
        float[] Values(int n) => Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * 0.3)).ToArray();
        var loras = new List<LoraLayer>
        {
            new() { Layer = last, Down = site.Ffn.Down, Hidden = plan.HiddenSize, Inter = site.Ffn.IntermediateSize, Rank = 4, Scale = 2,
                    A = Values(4 * site.Ffn.IntermediateSize), B = Values(plan.HiddenSize * 4) },
        };
        using var session = LoraTrainer.OpenSession(plan, store, null, loras, WeightWorkingSet.Lean);
        var rt = session.Runtime;
        var example = Examples("h", 1, 0)[0];
        var prefix = LoraTrainer.Prefix(rt, example, last);
        var grads = new List<(float[] A, float[] B)> { (new float[loras[0].A.Length], new float[loras[0].B.Length]) };
        LoraTrainer.LossAndGrad(rt, plan, example, prefix, last, loras, grads);
        var held = rt.Weights.Matrix(head, plan.Output.VocabSize, plan.Output.HiddenSize);
        Assert.NotNull(held.Bf16Bits);   // null once Data has widened it
        Assert.True(LoraTrainer.SumSq(grads[0].B) > 0);
    }

    [Fact]
    public void Lean_And_Resident_F32_Train_The_Same_Adapter()
    {
        using var container = Vindex3Container.Open(QuantisedContainer());
        LoraTrainReport Run(WeightWorkingSet set) => LoraTrainer.Train(container, "target", Examples("t", 3, 0), Examples("e", 2, 1),
            new LoraTrainOptions { Steps = 6, Rank = 4, LearningRate = 1e-2, GradChecks = 0, EvalEvery = 3, TargetLoss = 0, Decode = false, WorkingSet = set },
            _ => { });
        var f32 = Run(WeightWorkingSet.ResidentF32);
        var lean = Run(WeightWorkingSet.Lean);
        Assert.True(Math.Abs(f32.InitialLoss - lean.InitialLoss) <= 1e-6, $"initial {f32.InitialLoss} vs {lean.InitialLoss}");
        Assert.True(Math.Abs(f32.FinalLoss - lean.FinalLoss) <= 1e-5, $"final {f32.FinalLoss} vs {lean.FinalLoss}");
        double worst = f32.Layers[0].B.Zip(lean.Layers[0].B, (x, y) => Math.Abs(x - y)).Max();
        Assert.True(worst <= 1e-4, $"B differs by up to {worst}");
    }

    [Fact]
    public void The_Working_Set_Is_Chosen_By_Memory_And_Refused_When_Nothing_Fits()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(QuantisedContainer());
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var examples = Examples("t", 2, 0);
        long prefix = examples.Sum(e => (long)(e.Prompt.Length + e.Completion.Length - 1)) * plan.ResidualWidth * 4;
        long f32 = container.WidenedF32Bytes() + prefix;
        const long leanRam = 1L << 20;   // a small lean target, so the arithmetic shows below the f32 size
        Assert.True(leanRam + prefix < f32);
        WeightWorkingSet Choose(long budget, WeightWorkingSet? asked = null) =>
            LoraTrainer.ChooseWorkingSet(container, plan, examples, null, new LoraTrainOptions { WorkingSet = asked }, budget, null, leanRam);

        Assert.Equal(WeightWorkingSet.ResidentF32, Choose(f32));
        Assert.Equal(WeightWorkingSet.Lean, Choose(f32 - 1));
        Assert.Equal(WeightWorkingSet.Lean, Choose(leanRam + prefix));
        var e = Assert.Throws<MergeException>(() => Choose(leanRam + prefix - 1));
        Assert.Contains("over this host's", e.Message);
        Assert.Contains("cached prefixes", e.Message);
        e = Assert.Throws<MergeException>(() => Choose(f32 - 1, WeightWorkingSet.ResidentF32));
        Assert.Contains("(ResidentF32 was asked for)", e.Message);
        Assert.Throws<MergeException>(() => Choose(f32, WeightWorkingSet.Mxfp4));
    }
}
