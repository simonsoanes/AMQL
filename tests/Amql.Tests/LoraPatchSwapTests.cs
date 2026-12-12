using Amql.Cli;
using Amql.Inference;
using Amql.Merge;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// A LoRA change that rewrites only the device buffers it changes (GpuEngine.Patch.cs; docs/server.md, "LoRA
/// adapters"). What can be shown without a device runs everywhere: which tensors two patches differ in, and that the
/// loader tells the engine's build of every operand it is asked for. The engine tests need a GPU and are skipped
/// without one; they are named <c>_Gpu_Unverified</c> because they have not yet run on one.
/// </summary>
[Collection("gpu")]
public sealed class LoraPatchSwapTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private static WeightPatchEntry Entry(string tensor, params float[] delta) => new("o", tensor, [1, delta.Length], delta);

    [Fact]
    public void The_Tensors_Two_Patches_Differ_In_Are_Those_Added_Taken_Away_Or_Changed()
    {
        var a = WeightPatch.FromEntries([Entry("same", 1, 2), Entry("gone", 1), Entry("moved", 1, 2)], keepStoredPrecision: true);
        var b = WeightPatch.FromEntries([Entry("same", 1, 2), Entry("moved", 1, 2.0000002f), Entry("new", 3)], keepStoredPrecision: true);
        Assert.Equal(new[] { "gone", "moved", "new" }, WeightPatch.ChangedBetween(a, b).Select(k => k.TensorName).Order());
        Assert.Empty(WeightPatch.ChangedBetween(a, a));
        Assert.Empty(WeightPatch.ChangedBetween(null, null));
        Assert.Equal(new[] { "gone", "moved", "same" }, WeightPatch.ChangedBetween(a, null).Select(k => k.TensorName).Order());
        Assert.Equal(new[] { "moved", "new", "same" }, WeightPatch.ChangedBetween(null, b).Select(k => k.TensorName).Order());
        // Compared bit for bit: -0 is not 0, and a NaN is the NaN it was.
        var z = WeightPatch.FromEntries([Entry("t", 0f)], keepStoredPrecision: true);
        var nz = WeightPatch.FromEntries([Entry("t", -0f)], keepStoredPrecision: true);
        Assert.Single(WeightPatch.ChangedBetween(z, nz));
        var nan = WeightPatch.FromEntries([Entry("t", float.NaN)], keepStoredPrecision: true);
        Assert.Empty(WeightPatch.ChangedBetween(nan, WeightPatch.FromEntries([Entry("t", float.NaN)], keepStoredPrecision: true)));
        // Another shape, the same values.
        var wide = WeightPatch.FromEntries([new WeightPatchEntry("o", "t", [2, 1], [0f, 0f])], keepStoredPrecision: true);
        Assert.Single(WeightPatch.ChangedBetween(WeightPatch.FromEntries([new WeightPatchEntry("o", "t", [1, 2], [0f, 0f])], keepStoredPrecision: true), wide));
        // Whether a BF16 matrix is rounded back after its delta changes every tensor either names.
        var f32 = WeightPatch.FromEntries([Entry("same", 1, 2)]);
        Assert.Single(WeightPatch.ChangedBetween(f32, WeightPatch.FromEntries([Entry("same", 1, 2)], keepStoredPrecision: true)));
    }

    /// <summary>The seam the engine's buffer map is recorded through: every loader method the engine reads a weight
    /// by (and the only ones whose answer a patch changes) tells the probe which operand it was asked for, patched or
    /// not, whatever it then answers.</summary>
    [Fact]
    public void Every_Read_The_Engine_Makes_Through_The_Loader_Is_Probed()
    {
        using var container = Vindex3Container.Open(LoraTrainerQuantisedTests.QuantisedContainer(_dir.Path));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var routed = plan.Layers[^1].Ffn!.Routed!;
        var down = routed.SharedExpert!.Down;
        int hidden = plan.HiddenSize, inter = routed.SharedExpert.IntermediateSize;
        var expert = new OperandRef(routed.Router.ObjectId, $"{routed.ExpertDownPrefix}0.{routed.ExpertDownStem}");
        var norm = routed.SharedExpertGate!;   // a vector the engine reads whole
        foreach (var patch in new WeightPatch?[] { null, WeightPatch.FromEntries([new WeightPatchEntry(down.ObjectId, down.TensorName, [hidden, inter], new float[hidden * inter])], keepStoredPrecision: true) })
        {
            var weights = new WeightLoader(store, patch);
            var seen = new List<OperandRef>();
            weights.PatchProbe += seen.Add;
            void Asked(OperandRef operand, Action read)
            {
                seen.Clear();
                read();
                Assert.Contains(operand, seen);
            }
            Asked(down, () => weights.DeviceSource(down, hidden, inter));
            Asked(down, () => weights.DeviceBf16Bytes(down, hidden, inter));
            Asked(down, () => weights.DeviceRawFp4(down));
            Asked(down, () => weights.StoredFp4(down));
            Asked(down, () => weights.StoredRawFp4(down));
            Asked(down, () => weights.StoredMxfp8(down, hidden, inter));
            Asked(down, () => weights.StoredValues(down, hidden, inter));
            Asked(expert, () => weights.StoredFp4(expert));
            Asked(expert, () => weights.DeviceRawFp4(expert));
            Asked(norm, () => weights.Vector(norm, hidden));
            Asked(norm, () => weights.Vector(norm, hidden));   // cached: still told
        }
    }

    // ── on the GPU (not yet run) ──────────────────────────────────────

    private static bool Gpu()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    private static readonly int[] Prompt = [5, 17, 33, 60, 90, 101, 7, 12];

    private static float[] Logits(GpuEngine engine) => engine.Prefill(engine.NewSequence(), Prompt);

    private static GpuEngine Engine(ComponentOpPlan plan, WeightLoader weights)
    {
        var engine = GpuEngine.TryCreate(plan, weights, out var why) ?? throw new InvalidOperationException(why);
        engine.ExactPrefill = true;
        return engine;
    }

    private WeightPatch SharedExpertLora(Vindex3Container container, ComponentOpPlan plan, out OperandRef down)
    {
        var routed = plan.Layers[^1].Ffn!.Routed!;
        down = routed.SharedExpert!.Down;
        int hidden = plan.HiddenSize, inter = routed.SharedExpert.IntermediateSize;
        var rng = new Random(3);
        float[] Values(int n) => Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * 0.3)).ToArray();
        string dir = Path.Combine(_dir.Path, "lora");
        Directory.CreateDirectory(dir);
        TrainedLora.Save(dir, [new LoraLayer { Layer = plan.Layers.Count - 1, Down = down, Hidden = hidden, Inter = inter, Rank = 4, Scale = 2, A = Values(4 * inter), B = Values(hidden * 4) }],
            container.Index.Model, null);
        return LoraAdapter.Compose([(LoraAdapter.Load(dir, "lora"), 1.0)]);
    }

    /// <summary>
    /// UNVERIFIED: not yet run on a GPU. On the NVFP4 fixture with BF16 shared experts, a shared-expert LoRA put into
    /// a serving engine by the targeted path writes only the shared expert's down-projection buffer; afterwards every
    /// weight buffer holds exactly the bytes a fresh load with the LoRA holds and the logits are those of that load bit
    /// for bit; taking it out gives back the first engine's buffers and logits bit for bit.
    /// </summary>
    [Fact]
    public void A_Shared_Expert_Lora_Patched_In_And_Out_Matches_A_Fresh_Load_Bit_For_Bit_Gpu_Unverified()
    {
        if (!Gpu())
        {
            return;
        }
        using var container = Vindex3Container.Open(LoraTrainerQuantisedTests.QuantisedContainer(_dir.Path));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var patch = SharedExpertLora(container, plan, out var down);
        int hidden = plan.HiddenSize, inter = plan.Layers[^1].Ffn!.Routed!.SharedExpert!.IntermediateSize;

        IReadOnlyList<string> freshDigests;
        float[] expected;
        using (var fresh = Engine(plan, new WeightLoader(store, patch)))
        {
            freshDigests = fresh.WeightDigests();
            expected = Logits(fresh);
        }
        var base_ = new WeightLoader(store);
        using var live = Engine(plan, base_);
        var baseDigests = live.WeightDigests();
        float[] before = Logits(live);
        Assert.NotEqual(before, expected);

        using (var prepared = live.PreparePatch(base_.Over(store, patch), out var why))
        {
            Assert.True(prepared is not null, why);
            Assert.Equal(1, prepared!.Tensors);
            Assert.Equal(1, prepared.Buffers);
            Assert.Equal((long)hidden * inter * 2, prepared.Bytes);
            live.ApplyPatch(prepared);
        }
        var withDigests = live.WeightDigests();
        Assert.Equal(freshDigests, withDigests);
        Assert.Single(Enumerable.Range(0, baseDigests.Count), i => baseDigests[i] != withDigests[i]);
        Assert.Equal(expected, Logits(live));

        using (var prepared = live.PreparePatch(base_.Over(store, null), out var why))
        {
            Assert.True(prepared is not null, why);
            Assert.Equal(1, prepared!.Buffers);
            live.ApplyPatch(prepared);
        }
        Assert.Equal(baseDigests, live.WeightDigests());
        Assert.Equal(before, Logits(live));

        // The same patch again: nothing changes, nothing is written.
        using (var none = live.PreparePatch(base_.Over(store, null), out _))
        {
            Assert.Equal(0, none!.Buffers);
        }
        // Another store (a container update) is never patched.
        using var again = container.CreateOperandStore();
        Assert.Null(live.PreparePatch(new WeightLoader(again, patch), out var other));
        Assert.Contains("another store", other);
    }

    /// <summary>UNVERIFIED: not yet run on a GPU. A sequence being decoded when the change lands goes on decoding
    /// (its keys and values, computed with the old weights, are kept by the engine; the server drops kept prompt
    /// states as after any swap).</summary>
    [Fact]
    public void A_Sequence_Mid_Decode_Goes_On_After_A_Patch_Gpu_Unverified()
    {
        if (!Gpu())
        {
            return;
        }
        using var container = Vindex3Container.Open(LoraTrainerQuantisedTests.QuantisedContainer(_dir.Path));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var patch = SharedExpertLora(container, plan, out _);
        var base_ = new WeightLoader(store);
        using var live = Engine(plan, base_);
        var seq = live.NewSequence();
        int token = Sampler.ArgMax(live.Prefill(seq, Prompt));
        token = Sampler.ArgMax(live.Step(new[] { seq }, new[] { token })[0]);
        using (var prepared = live.PreparePatch(base_.Over(store, patch), out var why) ?? throw new InvalidOperationException(why))
        {
            live.ApplyPatch(prepared);
        }
        for (int i = 0; i < 4; i++)
        {
            var logits = live.Step(new[] { seq }, new[] { token })[0];
            Assert.All(logits, v => Assert.True(float.IsFinite(v)));
            token = Sampler.ArgMax(logits);
        }
    }
}
