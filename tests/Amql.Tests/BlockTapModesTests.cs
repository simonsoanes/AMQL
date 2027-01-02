using Amql.Cli;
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
/// Where a block drafter's training taps come from (<see cref="BlockTapMode"/>) and the agreement check that compares
/// the engine and the trainer from the engine's own taps (docs/block-drafter-generation.md, section 8), on a tiny
/// model with a block drafter. Skipped without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class BlockTapModesTests : IDisposable
{
    private const string Family = "qwen4_exp-mtp-tiny";
    private readonly string _kvFormat = Set();

    private static string Set()
    {
        string was = GpuEngine.RequestedKvFormat;
        GpuEngine.RequestedKvFormat = "f32";
        return was;
    }

    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    private static string Container(TempDir dir)
    {
        string path = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", Family), path, Family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = true });
        Attach.BlockDrafterFromMtp(path, new BlockFromMtpOptions { Layers = 1, TargetLayers = [0, 1], Block = 4, Window = 32, MaskToken = 0 });
        return path;
    }

    private static float[] Widen(ushort[] taps) => taps.Select(BitPattern.DecodeBf16).ToArray();

    [Fact]
    public void OnlineCaptureCanStartWithoutAnAttachedDrafter()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled) return;
        using var dir = new TempDir();
        string path = Path.Combine(dir.Path, "base");
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", Family), path, Family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        using var session = new DecodeSession(Planner.Plan(container, "target", store), store);
        var (ids, _) = ArchZooTests.Golden(Family);
        session.Prefill([ids[0]]);
        var engine = session.DeviceEngine()!;
        Assert.False(engine.HasDrafter);
        Assert.NotEmpty(engine.OnlineTapLayers);
        using var gpu = CudaBackend.TryCreate(out var why);
        Assert.True(gpu is not null, why);
        using var taps = gpu.Zeros(16, engine.OnlineTapLayers.Count * engine.HiddenWidth);
        gpu.Synchronize();
        int[] reply = engine.OnlineDraftReply(ids.Take(6).ToArray(), new HashSet<int>(), 10, taps.Device, engine.OnlineTapLayers, taps.Cols, 16, default);
        // A buffer of another width, or of as many other layers, is refused before anything is written.
        Assert.Throws<ArgumentException>(() => engine.OnlineDraftReply(ids.Take(6).ToArray(), new HashSet<int>(), 10, taps.Device,
            engine.OnlineTapLayers, taps.Cols + engine.HiddenWidth, 16, default));
        Assert.Throws<ArgumentException>(() => engine.OnlineDraftReply(ids.Take(6).ToArray(), new HashSet<int>(), 10, taps.Device,
            engine.OnlineTapLayers.Select(l => l == engine.OnlineTapLayers[^1] ? l - 1 : l).ToArray(), taps.Cols, 16, default));
        Assert.Equal(16, reply.Length);
        Assert.All(taps.ToArray().Chunk(taps.Cols), row => Assert.Contains(row, x => float.IsFinite(x) && x != 0));
    }

    private static double RelativeRms(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double d = 0, r = 0;
        for (int i = 0; i < a.Length; i++)
        {
            d += (double)(a[i] - b[i]) * (a[i] - b[i]);
            r += (double)b[i] * b[i];
        }
        return r > 0 ? Math.Sqrt(d / r) : 0;
    }

    [Fact]
    public void Each_Mode_Taps_Every_Row_And_Serving_Takes_A_Replys_Taps_From_Its_Decode()
    {
        using var dir = new TempDir();
        string path = Container(dir);
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        using var session = new DecodeSession(Planner.Plan(container, "target", store), store);
        var (ids, _) = ArchZooTests.Golden(Family);
        session.Prefill(new[] { ids[0] });
        var engine = session.DeviceEngine()!;
        Assert.True(engine.DraftsInBlocks);
        engine.ExactPrefill = false;
        int[] prompt = ids.Take(6).ToArray();
        var none = new HashSet<int>();

        var source = new BlockTapSource(engine, 4, (_, _) => throw new InvalidOperationException());
        var whole = source.Greedy(prompt, none, 24, new Random(1))!;
        source.Mode = BlockTapMode.Exact;
        var exact = source.Greedy(prompt, none, 24, new Random(1))!;
        Assert.False(engine.ExactPrefill);   // put back as it was
        source.Mode = BlockTapMode.Serving;
        var serving = source.Greedy(prompt, none, 24, new Random(1))!;
        Assert.Null(engine.BlockTapProbe);
        Assert.Null(engine.BlockStepTapProbe);

        // The same greedy reply each time; every row tapped.
        Assert.Equal(whole.Tokens, exact.Tokens);
        Assert.Equal(whole.Tokens, serving.Tokens);
        int width = source.TapWidth, n = whole.Tokens.Length;
        using (var gpu = CudaBackend.TryCreate(out var why))
        {
            Assert.True(gpu is not null, why);
            using var direct = gpu.Alloc(n, width);
            var directTokens = engine.OnlineDraftReply(prompt, none, 24, direct.Device, engine.OnlineTapLayers, width, n, default);
            Assert.Equal(serving.Tokens, directTokens);
            Assert.True(RelativeRms(direct.ToArray(), Widen(serving.Taps)) < 0.03);
            using var parts = DrafterJob.OpenTrainer(path, gpu, new DrafterJobOptions
            {
                MaxPositions = n, Optimizer = BlockOptimizer.Rowan,
            }, onlineEngine: engine);
            var trainer = parts.Trainer;
            var step = trainer.RunOnline(ptr =>
            {
                trainer.OnlinePromptLength = prompt.Length;
                return engine.OnlineDraftReply(prompt, none, 24, ptr, parts.Policy.TapLayers, trainer.TapWidth, n, default);
            }, n, 2);
            Assert.Equal(24 - parts.Policy.Block + 1, step.Anchors);
            Assert.True(double.IsFinite(step.Loss));
            trainer.Update(1e-4f);
            Assert.Equal(1, trainer.Steps);
            Assert.All(trainer.Parameters, p =>
            {
                Assert.Null(p.V);
                Assert.NotNull(p.RowV);
            });
            trainer.SaveState(dir.Path);
            trainer.LoadState(dir.Path);
            Assert.True(engine.DraftsInBlocks);
        }
        Assert.Equal((long)n * width, serving.Taps.LongLength);
        Assert.Equal((long)n * width, exact.Taps.LongLength);
        var w = Widen(whole.Taps);
        var s = Widen(serving.Taps);
        var x = Widen(exact.Taps);
        Assert.All(s, v => Assert.True(float.IsFinite(v)));
        Assert.Contains(s.AsSpan(prompt.Length * width).ToArray(), v => v != 0f);
        // Serving's reply rows come from the decode's steps: close to a prompt pass's, not the same numbers.
        double replyApart = RelativeRms(s.AsSpan(prompt.Length * width), w.AsSpan(prompt.Length * width));
        Assert.True(replyApart < 0.05, $"the decode's taps are {replyApart:E2} apart from the prompt pass's");
        Assert.True(RelativeRms(x, w) < 0.05);

        // A text: the prompt in one pass, the reply in passes of a verify's rows; the model's choices from the trainer's
        // head, here a stand-in that reads nothing.
        var text = new BlockTapSource(engine, 4, (_, rows) => new int[rows]) { Mode = BlockTapMode.Serving, ServingRows = 3 };
        int[] tokens = whole.Tokens;
        var t = text.Text(tokens, prompt.Length, new Random(2))!;
        Assert.Equal((long)tokens.Length * width, t.Taps.LongLength);
        Assert.Null(engine.BlockTapProbe);
        var tw = Widen(t.Taps);
        // The prompt rows of a text come from the same prompt pass as a greedy reply's.
        for (int i = 0; i < prompt.Length * width; i++)
        {
            Assert.Equal(s[i], tw[i]);
        }
        Assert.True(RelativeRms(tw.AsSpan(prompt.Length * width), w.AsSpan(prompt.Length * width)) < 0.05);
    }

    [Fact]
    public void The_Agreement_Check_Compares_From_The_Engines_Own_Taps_And_Says_How_Far_The_Held_Out_Ones_Are()
    {
        using var dir = new TempDir();
        string path = Container(dir);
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
        }
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        using var c2 = Vindex3Container.Open(path);
        using var s2 = c2.CreateOperandStore();
        using var session = new DecodeSession(Planner.Plan(c2, "target", s2), s2);
        var (ids, _) = ArchZooTests.Golden(Family);
        session.Prefill(new[] { ids[0] });
        var engine = session.DeviceEngine()!;
        var source = new BlockTapSource(engine, policy.Block, (_, _) => throw new InvalidOperationException());
        var ex = source.Greedy(ids.Take(6).ToArray(), new HashSet<int>(), 24, new Random(1))!.Take(int.MaxValue, source.TapWidth);
        Assert.True(ex.Anchors.Length > 8);

        using var backend = CudaBackend.TryCreate(out _)!;
        var bf16Weights = weights.ToDictionary(kv => kv.Key, kv => kv.Value.Select(v => BitPattern.DecodeBf16(BitPattern.EncodeBf16(v))).ToArray());
        using var trainer = new BlockDrafterTrainer(backend, policy, hidden, policy.TapLayers.Count, bf16Weights, head, vocab, multiplier, softcap,
            idsIn => idsIn.SelectMany(t => embed.AsSpan(t * hidden, hidden).ToArray()).ToArray(), layers, 64) { KvFormat = KvRound.Parse(kvFormat) };
        var a = DrafterJob.Agreement(engine, trainer, policy, [ex]);
        Assert.Null(engine.BlockTapProbe);
        Assert.Equal((long)ex.Anchors.Length * (policy.Block - 1), a.All);
        Assert.True(a.Same >= a.All * 95 / 100, $"engine and trainer agree on {a.Same} of {a.All} drafts from the same taps");
        Assert.NotNull(a.TapsApart);
        Assert.True(a.TapsApart < 0.05, $"the held-out taps are {a.TapsApart:E2} apart from the engine's");
    }

    [Fact]
    public void A_Reply_At_A_Temperature_Draws_From_The_Softmax_And_At_Zero_Takes_The_Best()
    {
        float[] logits = [1f, 2f, 0.5f, 2f - 1e-3f];
        var rng = new Random(4);
        Assert.Equal(1, BlockTapSource.Pick(logits, 0, rng));
        foreach (double t in new[] { 0.8, 2.0 })
        {
            var counts = new int[logits.Length];
            const int draws = 200_000;
            for (int i = 0; i < draws; i++) counts[BlockTapSource.Pick(logits, t, rng)]++;
            var e = logits.Select(l => Math.Exp(l / t)).ToArray();
            for (int v = 0; v < logits.Length; v++)
            {
                double want = e[v] / e.Sum(), got = counts[v] / (double)draws;
                Assert.True(Math.Abs(got - want) < 0.005, $"temperature {t}, token {v}: drawn {got:F4}, softmax {want:F4}");
            }
        }
    }
}
