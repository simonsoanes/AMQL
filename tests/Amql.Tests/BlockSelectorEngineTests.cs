using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Safetensors;
using Amql.Train;
using Amql.Train.Block;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// A block drafter with DFlash 2's path selector made by <c>attach</c> (<see cref="BlockFromMtpOptions.SelectorRank"/>),
/// trained-looking codebooks written back by <see cref="Attach.BlockDrafterWeights"/>, then the engine's drafts (its
/// candidate walk) against the trainer's on the same taps. Skipped without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class BlockSelectorEngineTests : IDisposable
{
    private readonly string _kvFormat = Set();

    private static string Set()
    {
        string was = GpuEngine.RequestedKvFormat;
        GpuEngine.RequestedKvFormat = "f32";
        return was;
    }

    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    [Fact]
    public void A_Selector_Written_Back_Drafts_In_The_Engine_As_In_The_Trainer()
    {
        const string family = "qwen4_exp-mtp-tiny";
        using var dir = new TempDir();
        string path = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", family), path, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = true });
        Attach.BlockDrafterFromMtp(path, new BlockFromMtpOptions
        {
            Layers = 1, TargetLayers = [0, 1], Block = 4, Window = 32, TopK = 4, Experts = 2, MaskToken = 0, SelectorRank = 8,
        });

        // The drafter's tensors as a trainer reads them; the successor codebook made non-zero, so the walk matters.
        Dictionary<string, float[]> weights;
        BlockDraftPolicy policy;
        int hidden, layers, vocab;
        float[] head, embed;
        double? multiplier;
        float? softcap;
        string kvFormat;
        {
            using var container = Vindex3Container.Open(path);
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, "target", store);
            var drafter = BlockDrafterPlan.Build(container.Graph!, store, plan)!;
            policy = drafter.Policy;
            Assert.Equal(8, policy.Rank);
            Assert.NotNull(drafter.SelectorProjection);
            hidden = plan.HiddenSize;
            layers = drafter.Layers.Count;
            vocab = plan.Output!.VocabSize;
            head = store.ResolveWidened(plan.Output.Projection).Values.AsSpan(0, vocab * hidden).ToArray();
            embed = store.ResolveWidened(plan.Embedding!.Table).Values.AsSpan(0, vocab * hidden).ToArray();
            multiplier = plan.Output.Multiplier;
            softcap = plan.Output.LogitSoftcapping;
            kvFormat = GpuEngine.BlockKvFormatFor(plan, policy.HeadDim);
            weights = store.TensorNames(BlockDrafterPlan.Stack)
                .Where(n => !n.EndsWith("_scale", StringComparison.Ordinal) && !n.EndsWith("_scale_2", StringComparison.Ordinal))
                .ToDictionary(n => n, n => store.ResolveWidened(BlockDrafterPlan.Stack, n).Values, StringComparer.Ordinal);
            Assert.All(weights[BlockDrafterTrainer.SelectorSuccessors], v => Assert.Equal(0f, v));
        }
        var r = new Random(4);
        foreach (string name in new[] { BlockDrafterTrainer.SelectorSuccessors, BlockDrafterTrainer.SelectorPredecessors })
        {
            // Large enough to move the walk away from each row's best unary token.
            weights[name] = weights[name].Select(_ => (float)(3.0 * (r.NextDouble() * 2 - 1))).ToArray();
        }
        Attach.BlockDrafterWeights(path, weights, null);

        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        using var c2 = Vindex3Container.Open(path);
        using var s2 = c2.CreateOperandStore();
        // The codebooks come back as written (BF16).
        var back = s2.ResolveWidened(BlockDrafterPlan.Stack, BlockDrafterTrainer.SelectorSuccessors).Values;
        for (int i = 0; i < back.Length; i++)
        {
            Assert.Equal(BitPattern.DecodeBf16(BitPattern.EncodeBf16(weights[BlockDrafterTrainer.SelectorSuccessors][i])), back[i]);
        }
        using var session = new DecodeSession(Planner.Plan(c2, "target", s2), s2) { ExactGpuPrefill = true };
        var (ids, _) = ArchZooTests.Golden(family);
        session.Prefill(new[] { ids[0] });
        var engine = session.DeviceEngine()!;
        Assert.True(engine.DraftsInBlocks);

        // A greedy reply, tapped, with every position an anchor.
        var source = new BlockTapSource(engine, policy.Block, (_, _) => throw new InvalidOperationException());
        var seq = source.Greedy(ids.Take(6).ToArray(), new HashSet<int>(), 24, new Random(1))!;
        var ex = seq.Take(int.MaxValue, source.TapWidth);
        Assert.True(ex.Anchors.Length > 8);

        var engineDrafts = new List<int[]>();
        foreach (int s in ex.Anchors)
        {
            var g = engine.NewSequence();
            try
            {
                engine.Prefill(g, ex.Tokens[..s]);
                engineDrafts.Add(engine.Draft(g, ex.Tokens[s], policy.Block - 1));
            }
            finally
            {
                engine.Release(g);
            }
        }
        using var backend = CudaBackend.TryCreate(out _)!;
        var bf16Weights = weights.ToDictionary(kv => kv.Key, kv => kv.Value.Select(v => BitPattern.DecodeBf16(BitPattern.EncodeBf16(v))).ToArray());
        using var trainer = new BlockDrafterTrainer(backend, policy, hidden, policy.TapLayers.Count, bf16Weights, head, vocab, multiplier, softcap,
            idsIn => idsIn.SelectMany(t => embed.AsSpan(t * hidden, hidden).ToArray()).ToArray(), layers, 64) { KvFormat = KvRound.Parse(kvFormat) };
        var mine = trainer.Drafts(ex);
        int each = policy.Block - 1, same = 0, rows = 0, walked = 0;
        for (int a = 0; a < ex.Anchors.Length; a++)
        {
            for (int j = 0; j < each; j++)
            {
                rows++;
                if (j < engineDrafts[a].Length && engineDrafts[a][j] == mine[a * each + j]) same++;
            }
        }
        // Drafts the selector moved off each row's best unary token: the unary argmax of the same rows.
        using (var argmaxOnly = new BlockDrafterTrainer(backend, new BlockDraftPolicy
               {
                   Block = policy.Block, MaskToken = policy.MaskToken, TapLayers = policy.TapLayers, Window = policy.Window, Heads = policy.Heads,
                   KvHeads = policy.KvHeads, HeadDim = policy.HeadDim, Intermediate = policy.Intermediate, RopeTheta = policy.RopeTheta,
                   RotaryDim = policy.RotaryDim, RopeInterleaved = policy.RopeInterleaved, OutputGate = policy.OutputGate, ScoreScale = policy.ScoreScale,
                   NormEps = policy.NormEps, ConvGroup = policy.ConvGroup, TopK = policy.TopK, Rank = 0,
               }, hidden, policy.TapLayers.Count, bf16Weights.Where(kv => !kv.Key.StartsWith("candidate_selector.")).ToDictionary(), head, vocab,
               multiplier, softcap, idsIn => idsIn.SelectMany(t => embed.AsSpan(t * hidden, hidden).ToArray()).ToArray(), layers, 64)
               { KvFormat = KvRound.Parse(kvFormat) })
        {
            var unary = argmaxOnly.Drafts(ex);
            walked = mine.Zip(unary).Count(p => p.First != p.Second);
        }
        Assert.True(walked > 0, "the selector moved no draft off the unary best: the walk is not being tested");
        Assert.True(same >= rows * 95 / 100, $"engine and trainer agree on {same} of {rows} drafts ({walked} moved by the selector)");
    }
}
