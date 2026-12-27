using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Train;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Training entry points on a device engine that runs a looped plan by visits, now that such an engine steps
/// several sequences together (GpuEngine.VisitBatch.cs, its BatchRefusal null): LoRA training refuses it by name
/// before reading anything, and the on-policy sampler (TokenPolicy), which steps its sequences in groups, gives each
/// sequence what it gives alone. On the tiny looped fixture; skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class LoopedTrainingGpuTests
{
    private readonly ITestOutputHelper _output;

    public LoopedTrainingGpuTests(ITestOutputHelper output) => _output = output;

    private static readonly ArchMapper.EncodeOptions NoVision = new() { IncludeVision = false, IncludeMtp = false };

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    private sealed class Looped : IDisposable
    {
        private readonly TempDir _dir = new();
        public Vindex3Container Container { get; }
        public OperandStore Store { get; }
        public ComponentOpPlan Plan { get; }

        /// <param name="fixture">An arch-zoo fixture run by visits: inkling2_loop (a softcapped head, which the LoRA
        /// trainer's plan check refuses before it looks at the engine) or dory2 (no softcapping).</param>
        public Looped(string fixture = "inkling2_loop")
        {
            string source = Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", fixture);
            string containerDir = Path.Combine(_dir.Path, "c");
            ModelToContainer.Encode(source, containerDir, "looped", NoVision);
            Container = Vindex3Container.Open(containerDir);
            Store = Container.CreateOperandStore();
            Plan = Planner.Plan(Container, "target", Store);
        }

        public void Dispose()
        {
            Store.Dispose();
            Container.Dispose();
            _dir.Dispose();
        }
    }

    /// <summary>
    /// A LoRA cannot be trained on a looped engine: the engine says why (no per-row FFN seam on the visit path), a
    /// run on a lent engine stops with that reason before its first turn, and the kept-lower-layers path names
    /// visits rather than answering from BatchRefusal, which is null here. On the Dory 2 fixture, which has no logit
    /// softcapping, so that the run gets past the plan check (which refuses a softcapped head, as every Inkling 2
    /// import has) to the engine's.
    /// </summary>
    [Fact]
    public void Lora_Training_Refuses_A_Looped_Engine_By_Name()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var m = new Looped("dory2");
        Assert.True(m.Plan.RunsByVisit);
        Assert.Null(m.Plan.Output!.LogitSoftcapping);
        using var engine = GpuEngine.TryCreate(m.Plan, new WeightLoader(m.Store), out var why);
        Assert.True(engine is not null, why);
        Assert.Null(engine.BatchRefusal);   // it batches: the refusals below must not rest on this
        Assert.False(engine.SavesMarks);
        Assert.Contains("visit", engine.LoraTrainingRefusal);
        for (int layer = 0; layer < 3; layer++)
        {
            Assert.Contains("visits", engine.LowerLayersRefusal(layer));
        }

        int turns = 0;
        var lease = new LoraEngineLease(engine, m.Plan, work =>
        {
            turns++;
            work();
        });
        var train = new List<LoraExample> { new("a", [5, 17, 33, 60, 8, 3], [9, 31, 12]) };
        var options = new LoraTrainOptions { Steps = 2, Rank = 2, Seed = 1, ExtraDecodeTokens = 0 };
        var e = Assert.Throws<MergeException>(() => LoraTrainer.Train(lease, train, [], options, _ => { }));
        _output.WriteLine(e.Message);
        Assert.Contains("visit", e.Message);
        Assert.Equal(0, turns);
        Assert.Empty(engine.Loras);
    }

    /// <summary>
    /// The on-policy sampler on the looped engine: items scored in one call (one group stepped together) equal each
    /// scored alone, to the bit, and samples drawn together are rescored to their own log-probabilities. Before
    /// batched visit steps a group of more than one threw ("a batch of sequences").
    /// </summary>
    [Fact]
    public void The_On_Policy_Sampler_Groups_A_Looped_Models_Sequences_As_Lone_Ones()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var m = new Looped();
        using var policy = TokenPolicy.Open(m.Plan, m.Store, null, gpu: true);
        Assert.True(policy.Device == "gpu", policy.Refusal);
        var (ids, _) = ArchZooTests.Golden("inkling2_loop");
        int[] Tokens(int count, int from) => Enumerable.Range(0, count).Select(i => ids[(from + i * 7) % ids.Length]).ToArray();
        var items = new List<(int[] Prompt, int[] Completion)>
        {
            (Tokens(3, 0), Tokens(6, 11)),
            (Tokens(21, 1), Tokens(9, 14)),
            (Tokens(40, 2), Tokens(4, 17)),
        };

        var together = policy.Score(items);
        for (int i = 0; i < items.Count; i++)
        {
            var alone = policy.Score([items[i]])[0];
            Assert.Equal(alone.Length, together[i].Length);
            for (int j = 0; j < alone.Length; j++)
            {
                Assert.True(BitConverter.SingleToInt32Bits(alone[j]) == BitConverter.SingleToInt32Bits(together[i][j]),
                    $"item {i} token {j}: together {together[i][j]:G9}, alone {alone[j]:G9}");
            }
        }

        var prompt = items[1].Prompt;
        var samples = policy.Sample([prompt, prompt, prompt], [6, 6, 6], new HashSet<int>(), new Random(4));
        var rescored = policy.Score(samples.Select(s => (prompt, s.Tokens)).ToList());
        for (int i = 0; i < samples.Count; i++)
        {
            Assert.Equal(6, samples[i].Tokens.Length);
            for (int j = 0; j < 6; j++)
            {
                Assert.True(Math.Abs(samples[i].Logprobs[j] - rescored[i][j]) <= 1e-4, $"sample {i} token {j}: {samples[i].Logprobs[j]} vs {rescored[i][j]}");
            }
        }
        _output.WriteLine($"scored {items.Count} items together and alone; sampled {samples.Count}: {string.Join(" | ", samples.Select(s => string.Join(",", s.Tokens)))}");
    }

    /// <summary>
    /// The on-policy trainer puts each step's weights into its sampler (TokenPolicy.Update: GpuEngine.OverwriteWeights,
    /// built into the engine's own buffers). On the looped engine that path was not reached before batched visit
    /// steps (a group of samples threw first). New weights put in place score as an engine built with them, to the
    /// bit, and differ from the old ones.
    /// </summary>
    [Fact]
    public void New_Weights_In_A_Looped_Sampler_Score_As_A_Fresh_One()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var m = new Looped();
        using var model = new TrainableModel(m.Plan, m.Store, new CpuBackend(2), new TrainSelection(), 32);
        var rng = new Random(7);
        var entries = new List<WeightPatchEntry>();
        foreach (var p in model.Parameters.Trainable)
        {
            var values = m.Store.ResolveWidened(p.Ref, SegmentRead.Once).Values;
            var delta = values.Select(v => (float)((rng.NextDouble() * 2 - 1) * 0.1 * (Math.Abs(v) + 0.05))).ToArray();
            entries.Add(new WeightPatchEntry(p.Ref.ObjectId, p.Ref.TensorName, p.Shape, delta));
        }
        var patch = WeightPatch.FromEntries(entries);
        var (ids, _) = ArchZooTests.Golden("inkling2_loop");
        int[] Tokens(int count, int from) => Enumerable.Range(0, count).Select(i => ids[(from + i * 7) % ids.Length]).ToArray();
        var items = new List<(int[] Prompt, int[] Completion)> { (Tokens(5, 0), Tokens(6, 11)), (Tokens(30, 1), Tokens(5, 14)) };

        using var updated = TokenPolicy.Open(m.Plan, m.Store, WeightPatch.FromEntries(entries.Select(e =>
            new WeightPatchEntry(e.ObjectId, e.TensorName, e.Shape, new float[e.Delta!.Length])).ToList()), gpu: true);
        Assert.True(updated.Device == "gpu", updated.Refusal);
        var before = updated.Score(items);
        updated.Update(patch);
        var after = updated.Score(items);
        using var fresh = TokenPolicy.Open(m.Plan, m.Store, patch, gpu: true);
        var expected = fresh.Score(items);
        bool moved = false;
        for (int i = 0; i < items.Count; i++)
        {
            for (int j = 0; j < expected[i].Length; j++)
            {
                Assert.True(BitConverter.SingleToInt32Bits(after[i][j]) == BitConverter.SingleToInt32Bits(expected[i][j]),
                    $"item {i} token {j}: updated {after[i][j]:G9}, fresh {expected[i][j]:G9}");
                moved |= before[i][j] != after[i][j];
            }
        }
        Assert.True(moved, "the new weights changed no score");
        _output.WriteLine($"{entries.Count} tensors patched; first item before {string.Join(",", before[0].Select(v => v.ToString("F4")))} after {string.Join(",", after[0].Select(v => v.ToString("F4")))}");
    }
}
