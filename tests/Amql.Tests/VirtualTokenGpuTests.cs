using System.Runtime.InteropServices;
using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Server;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Prompt- and prefix-tuning adapters on the device engine and the batch path (docs/prompt-prefix-tuning.md,
/// "Serving"; GpuEngine.VirtualTokens.cs, GenerationRun.Virtual.cs, BatchScheduler.Virtual.cs). On the host: the ids that
/// stand for an adapter's positions, its span, the prompt and settings the batch path runs, and a kept residual counted
/// past them. On the device (skipped without a CUDA device, and never touched with AMQL_GPU=off): the engine against
/// <see cref="GenericRuntime.PrimeVirtualTokens"/>, a prefix made of real tokens' cached rows against those tokens in
/// the prompt (f32 and NVFP4 caches), and served replies with an adapter kept apart from those without.
/// </summary>
[Collection("gpu")]
public sealed class VirtualTokenGpuTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    private readonly TempDir _dir = new();

    public VirtualTokenGpuTests(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        GpuEngine.RequestedKvFormat = _kvFormat;
        _dir.Dispose();
    }

    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    private static readonly ArchMapper.EncodeOptions NoVision = new() { IncludeVision = false, IncludeMtp = false };

    /// <summary>Whether the device parts run: never with AMQL_GPU=off (CUDA is not even probed then).</summary>
    private bool Gpu()
    {
        if (Environment.GetEnvironmentVariable("AMQL_GPU") == "off")
        {
            _output.WriteLine("skipped: AMQL_GPU=off");
            return false;
        }
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            _output.WriteLine("skipped: no CUDA device");
        }
        return CudaShim.Enabled;
    }

    private (Vindex3Container Container, OperandStore Store, ComponentOpPlan Plan) Open(string family)
    {
        string dir = Path.Combine(_dir.Path, family);
        if (!Directory.Exists(dir))
        {
            ModelToContainer.Encode(Path.Combine(Zoo, family), dir, family, NoVision);
        }
        var c = Vindex3Container.Open(dir);
        var store = c.CreateOperandStore();
        return (c, store, Planner.Plan(c, "target", store));
    }

    private static int[] Prompt(string family, int length, int skip = 0)
    {
        var (ids, _) = ArchZooTests.Golden(family);
        return Enumerable.Range(skip, length).Select(i => ids[i % ids.Length]).ToArray();
    }

    private static float[] Gaussian(int n, Random rng, double scale) =>
        Enumerable.Range(0, n).Select(_ => (float)(scale * Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()))).ToArray();

    private static VirtualTokenAdapter RandomPrompt(ComponentOpPlan plan, int tokens, int seed) =>
        VirtualTokenAdapter.ForPrompt("rows", plan, null, Gaussian(tokens * plan.HiddenSize, new Random(seed), 1.0));

    private static VirtualTokenAdapter RandomPrefix(ComponentOpPlan plan, int tokens, int seed)
    {
        var rng = new Random(seed);
        var layers = VirtualTokenAdapter.PrefixLayers(plan)
            .Select(l => new VirtualPrefixLayer(l.Layer, l.KvDim, Gaussian(tokens * l.KvDim, rng, 1.5), Gaussian(tokens * l.KvDim, rng, 1.5))).ToList();
        return VirtualTokenAdapter.ForPrefix("lead", plan, null, tokens, layers);
    }

    /// <summary>A prefix of the keys and values the managed runtime caches for <paramref name="tokens"/> at positions 0
    /// onwards: what those tokens at the prompt's start leave in each softmax layer.</summary>
    private static VirtualTokenAdapter ManagedPrefix(ComponentOpPlan plan, OperandStore store, int[] tokens)
    {
        var rt = new GenericRuntime(plan, store);
        var positions = Enumerable.Range(0, tokens.Length).ToArray();
        var hidden = rt.Embed(tokens);
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            hidden = rt.RunLayerInternal(hidden, l, positions, positions, appendKv: true);
        }
        var layers = VirtualTokenAdapter.PrefixLayers(plan).Select(l => new VirtualPrefixLayer(l.Layer, l.KvDim,
            rt.Kv.Keys(l.Layer).SelectMany(r => r).ToArray(), rt.Kv.Values(l.Layer).SelectMany(r => r).ToArray())).ToList();
        return VirtualTokenAdapter.ForPrefix("managed", plan, null, tokens.Length, layers);
    }

    /// <summary>A prefix of the rows the device keeps exact at the start of <paramref name="seq"/>'s caches (f32).</summary>
    private static VirtualTokenAdapter DevicePrefix(GpuEngine engine, ComponentOpPlan plan, GpuSequence seq, int tokens)
    {
        float[] Rows(int layer, bool values, int kvDim)
        {
            var bytes = engine.DownloadKvRows(seq, layer, values, tokens);
            if (seq.ExactF16)
            {
                Assert.True(bytes.Length >= tokens * kvDim * 2, $"layer {layer}: {bytes.Length} bytes are not {tokens} FP16 rows");
                return MemoryMarshal.Cast<byte, Half>(bytes.AsSpan(0, tokens * kvDim * 2)).ToArray().Select(h => (float)h).ToArray();
            }
            Assert.True(bytes.Length >= tokens * kvDim * 4, $"layer {layer}: {bytes.Length} bytes are not {tokens} f32 rows");
            return MemoryMarshal.Cast<byte, float>(bytes.AsSpan(0, tokens * kvDim * 4)).ToArray();
        }
        var layers = VirtualTokenAdapter.PrefixLayers(plan).Select(l => new VirtualPrefixLayer(l.Layer, l.KvDim, Rows(l.Layer, false, l.KvDim), Rows(l.Layer, true, l.KvDim))).ToList();
        return VirtualTokenAdapter.ForPrefix("device", plan, null, tokens, layers);
    }

    private static double Worst(ReadOnlySpan<float> a, ReadOnlySpan<float> b, out double scale)
    {
        Assert.Equal(b.Length, a.Length);
        scale = 1;
        double worst = 0;
        for (int i = 0; i < a.Length; i++)
        {
            Assert.True(float.IsFinite(a[i]), $"logit {i} is {a[i]}");
            scale = Math.Max(scale, Math.Abs(b[i]));
            worst = Math.Max(worst, Math.Abs((double)a[i] - b[i]));
        }
        return worst;
    }

    private void AssertClose(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected, string where, double tolerance)
    {
        double worst = Worst(actual, expected, out double scale);
        _output.WriteLine($"{where}: worst |Δlogit| {worst:G3} (largest {scale:G3})");
        Assert.True(worst <= tolerance * scale, $"{where}: worst logit diff {worst:G4} (largest logit {scale:G4})");
    }

    private static void AssertDiffers(ReadOnlySpan<float> a, ReadOnlySpan<float> b, string where)
    {
        double worst = Worst(a, b, out double scale);
        Assert.True(worst > 1e-3 * scale, $"{where}: the adapter changed nothing ({worst:G3})");
    }

    /// <summary>The managed reference: the adapter primed, the prompt, then greedy steps (their logits).</summary>
    private static List<float[]> Managed(ComponentOpPlan plan, OperandStore store, VirtualTokenAdapter? adapter, int[] prompt, int steps)
    {
        using var session = new DecodeSession(plan, store) { AllowGpuEngine = false, VirtualTokens = adapter };
        var rows = new List<float[]> { session.Prefill(prompt).FirstRow().ToArray() };
        for (int s = 0; s < steps; s++)
        {
            rows.Add(session.Step(Sampler.ArgMax(rows[^1])).FirstRow().ToArray());
        }
        return rows;
    }

    /// <summary>The device: <paramref name="start"/> reads the prompt on a fresh sequence, then the greedy steps
    /// <paramref name="follow"/> chooses (its argmax, so both sides step the same tokens); without one, as many of its
    /// own as <paramref name="steps"/>.</summary>
    private static List<float[]> Device(GpuEngine engine, Func<GpuSequence, float[]> start, IReadOnlyList<float[]>? follow, int steps = 0)
    {
        var seq = engine.NewSequence();
        try
        {
            var rows = new List<float[]> { start(seq) };
            int count = follow?.Count - 1 ?? steps;
            for (int s = 1; s <= count; s++)
            {
                rows.Add(engine.Step([seq], [Sampler.ArgMax((follow ?? rows)[s - 1])])[0]);
            }
            return rows;
        }
        finally
        {
            engine.Release(seq);
        }
    }

    // ── on the host ─────────────────────────────────────────────────────────

    [Fact]
    public void Ids_Stand_Below_Every_Image_And_Follow_The_Adapters_Kind_And_Values()
    {
        var (c, store, plan) = Open("qwen3");
        using (c)
        using (store)
        {
            var prompt = RandomPrompt(plan, 6, 1);
            var ids = prompt.Ids();
            Assert.Equal(6, ids.Length);
            Assert.All(ids, id => Assert.True(VirtualTokenAdapter.IsVirtualId(id) && id < 0));
            Assert.Equal(ids.Length, ids.Distinct().Count());
            Assert.Equal(ids, prompt.Ids());
            Assert.Equal(ids, VirtualTokenAdapter.ForPrompt("other name", plan, null, prompt.Prompt!).Ids());   // the values, not the name
            Assert.NotEqual(ids, RandomPrompt(plan, 6, 2).Ids());
            Assert.NotEqual(ids[0], RandomPrefix(plan, 6, 1).Ids()[0]);
            Assert.NotEqual(ids, RandomPrompt(plan, 7, 1).Ids()[..6]);

            // An image's ids are −1 down to −2^30: never a virtual token's.
            var image = new PreparedImage { Across = 2, Down = 2, Patches = [], Tokens = 64, Key = 12345 };
            Assert.All(image.Ids(), id => Assert.False(VirtualTokenAdapter.IsVirtualId(id)));
            Assert.False(VirtualTokenAdapter.IsVirtualId(-1));
            Assert.False(VirtualTokenAdapter.IsVirtualId(-(1 << 30)));
            Assert.True(VirtualTokenAdapter.IsVirtualId(int.MinValue));

            var span = GpuEngine.VirtualPromptSpan(prompt);
            Assert.True(span.Virtual);
            Assert.Equal((0, 6, 0, 0), (span.Start, span.Tokens, span.Across, span.Down));
            Assert.Same(prompt.Prompt, span.Features);
            Assert.Empty(GpuEngine.VirtualPromptSpan(prompt, read: false).Features);
            Assert.Throws<ArgumentException>(() => GpuEngine.VirtualPromptSpan(RandomPrefix(plan, 2, 3)));
        }
    }

    [Fact]
    public void A_Kept_Residual_Counts_From_The_Prompts_First_Token()
    {
        var capture = new ResidualCapture(1, at => at is 0 or 2) { Skip = 3 };
        capture.Take(0, Enumerable.Range(0, 12).Select(i => (float)i).ToArray(), 2);   // positions 0..5, the prompt's 0..2
        Assert.Equal([0, 2], capture.Rows.Keys.Order());
        Assert.Equal([6f, 7f], capture.Rows[0]);
        Assert.Equal([10f, 11f], capture.Rows[2]);
    }

    [Fact]
    public void The_Batch_Path_Prompt_Starts_With_The_Adapters_Ids_And_Moves_What_Counts_Positions()
    {
        string lm = Path.Combine(_dir.Path, "lm");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), lm, "qwen-lm-tiny");
        ComponentOpPlan plan;
        using (var c = Vindex3Container.Open(lm))
        using (var store = c.CreateOperandStore())
        {
            plan = Planner.Plan(c, "target", store);
        }
        var rows = RandomPrompt(plan, 4, 5);
        var lead = RandomPrefix(plan, 3, 6);

        // What WithVirtualTokens does needs a generator; on the host the model is served one request at a time, where
        // the engine's refusals are not asked, so only the request's own are.
        if (Environment.GetEnvironmentVariable("AMQL_GPU") != "off")
        {
            _output.WriteLine("skipped: loads a model, so runs with AMQL_GPU=off only (the device parts are the GPU tests)");
            return;
        }
        using var host = ModelHost.Load("lm", lm);
        var g = host.Generator!;
        Assert.Null(g.Batch);
        int[] prompt = [5, 6, 7, 8, 9];
        var image = new PromptImage(2, new ServedImage(new PreparedImage { Across = 1, Down = 1, Patches = [], Tokens = 1, Key = 7 }));
        var residual = new ResidualCapture(0, _ => true);
        var p = new GenerationParams(4, 0f, 1f, 0, []) { Images = [image], Residual = residual };
        var (ids, moved) = g.WithVirtualTokens(prompt, p, rows);
        Assert.Equal(rows.Ids().Concat(prompt), ids);
        Assert.Equal(2 + rows.Tokens, moved.Images![0].Start);
        Assert.Same(image.Image, moved.Images[0].Image);
        Assert.Equal(rows.Tokens, residual.Skip);

        // A prefix beside a loop adapter's further passes is refused, with the way out.
        var looped = new GenerationParams(4, 0f, 1f, 0, []) { Passes = 2 };
        Assert.Null(g.BatchVirtualRefusal(rows, looped));
        Assert.Contains("loop", g.BatchVirtualRefusal(lead, looped));
        Assert.Throws<InvalidOperationException>(() => g.WithVirtualTokens(prompt, looped, lead));

        // The adapter the reply runs: the one it names, else the default, unless it asked for none.
        Assert.Same(lead, g.VirtualTokensFor(new GenerationParams(4, 0f, 1f, 0, []) { VirtualTokens = lead }));
        Assert.Null(g.VirtualTokensFor(new GenerationParams(4, 0f, 1f, 0, []) { NoVirtualTokens = true }));
    }

    // ── on the device ───────────────────────────────────────────────────────

    public static TheoryData<string> Families() => new() { "qwen3", "gemma3_text", "qwen3_5-gdn", "llama" };

    /// <summary>Families plus one with hyper-connections and an n-gram embedding (its prefix over block-sparse attention
    /// has a test of its own, <see cref="Prefix_Over_Block_Sparse_Attention_On_The_Device_Matches_The_Managed_Runtime"/>).</summary>
    public static TheoryData<string> PromptFamilies() => new() { "qwen3", "gemma3_text", "qwen3_5-gdn", "llama", "qwen4_exp-gdn-tiny" };

    public static TheoryData<string> SoftmaxFamilies() => new() { "qwen3", "gemma3_text", "llama" };

    /// <summary>(a) A prompt adapter on the device against <see cref="GenericRuntime.PrimeVirtualTokens"/>: the prompt's
    /// logits and three greedy steps after it. gemma3_text scales its embeddings (the rows must not be), qwen3_5-gdn has
    /// linear-attention layers (they read the rows as tokens).</summary>
    [Theory]
    [MemberData(nameof(PromptFamilies))]
    public void Prompt_Adapter_On_The_Device_Matches_The_Managed_Runtime(string family)
    {
        var (c, store, plan) = Open(family);
        using (c)
        using (store)
        {
            var adapter = RandomPrompt(plan, 5, 11);
            var prompt = Prompt(family, 9);
            var reference = Managed(plan, store, adapter, prompt, 3);
            AssertDiffers(reference[0], Managed(plan, store, null, prompt, 0)[0], $"{family}: managed, with vs without");
            if (!Gpu())
            {
                return;
            }
            GpuEngine.RequestedKvFormat = "f32";
            using var engine = GpuEngine.TryCreate(plan, new WeightLoader(store), out var why);
            Assert.True(engine is not null, why);
            engine.ExactPrefill = true;
            Assert.Null(engine.VirtualTokensRefusal(VirtualTuning.Prompt));
            var got = Device(engine, seq => engine.PrefillVirtual(seq, adapter, prompt), reference);
            for (int i = 0; i < got.Count; i++)
            {
                AssertClose(got[i], reference[i], $"{family}: prompt adapter, row {i}", 1e-3);
            }
        }
    }

    /// <summary>(b) A prefix adapter on the device against <see cref="GenericRuntime.PrimeVirtualTokens"/>. gemma3_text's
    /// windowed layers (window 4) hold the prefix in their ring and let it go as the window passes it.</summary>
    [Theory]
    [MemberData(nameof(Families))]
    public void Prefix_Adapter_On_The_Device_Matches_The_Managed_Runtime(string family)
    {
        var (c, store, plan) = Open(family);
        using (c)
        using (store)
        {
            var adapter = RandomPrefix(plan, 5, 12);
            var prompt = Prompt(family, 9);
            var reference = Managed(plan, store, adapter, prompt, 3);
            AssertDiffers(reference[0], Managed(plan, store, null, prompt, 0)[0], $"{family}: managed, with vs without");
            if (!Gpu())
            {
                return;
            }
            GpuEngine.RequestedKvFormat = "f32";
            using var engine = GpuEngine.TryCreate(plan, new WeightLoader(store), out var why);
            Assert.True(engine is not null, why);
            engine.ExactPrefill = true;
            Assert.Null(engine.VirtualTokensRefusal(VirtualTuning.Prefix));
            var got = Device(engine, seq =>
            {
                var logits = engine.PrefillVirtual(seq, adapter, prompt);
                Assert.Equal(adapter.Tokens + prompt.Length, seq.Position);
                return logits;
            }, reference);
            for (int i = 0; i < got.Count; i++)
            {
                AssertClose(got[i], reference[i], $"{family}: prefix adapter, row {i}", 1e-3);
            }
        }
    }

    /// <summary>
    /// (b2) A prefix over block-sparse attention (qwen4_exp-gdn-tiny: blocks of 2 positions, a budget of 2 blocks) on the
    /// device against the managed runtime, on a prompt far past the budget: every query keeps the prefix's blocks on top
    /// of its budget and scores only the blocks after them (GenericRuntime.SelectSparseKeys). Checked: each prompt row's
    /// block list against the managed one, the prompt's logits and greedy steps; then the same steps on a fork, on a
    /// sequence restored from a saved mark (told it holds the prefix, as the batch scheduler tells it), the two stepped
    /// together; and a batch of one sequence with the prefix and one without, read in shared prompt passes and stepped
    /// together, each against its own reference.
    /// </summary>
    [Fact]
    public void Prefix_Over_Block_Sparse_Attention_On_The_Device_Matches_The_Managed_Runtime()
    {
        const string family = "qwen4_exp-gdn-tiny";
        const int steps = 4;
        var (c, store, plan) = Open(family);
        using (c)
        using (store)
        {
            var ix = plan.Layers.Select(l => l.Attention?.Indexer).First(x => x is not null)!;
            int ratio = ix.CompressRatio, topK = ix.BlockTopK, p = 2 * ratio, forced = p / ratio, width = topK + forced;
            var adapter = RandomPrefix(plan, p, 13);
            Assert.Null(adapter.Refusal(plan, null));
            var prompt = Prompt(family, 12 * ratio);             // 12 blocks of its own: far past a budget of topK
            var other = Prompt(family, 10 * ratio + 1, skip: 3);

            // The managed reference, with each prompt row's blocks and scores.
            var managedLists = new Dictionary<(int Layer, int Position), (int[] Blocks, double[]? Scores)>();
            var reference = new List<float[]>();
            using (var session = new DecodeSession(plan, store) { AllowGpuEngine = false, VirtualTokens = adapter })
            {
                session.Runtime.SparseSelectionTrace = (layer, position, blocks, scores) =>
                {
                    lock (managedLists)
                    {
                        managedLists[(layer, position)] = (blocks, scores);
                    }
                };
                reference.Add(session.Prefill(prompt).FirstRow().ToArray());
                session.Runtime.SparseSelectionTrace = null;
                for (int s = 0; s < steps; s++)
                {
                    reference.Add(session.Step(Sampler.ArgMax(reference[^1])).FirstRow().ToArray());
                }
            }
            Assert.Contains(managedLists.Values, v => v.Scores is not null);   // rows past the budget
            var plain = Managed(plan, store, null, other, steps);
            AssertDiffers(reference[0], Managed(plan, store, null, prompt, 0)[0], $"{family}: managed, with vs without");
            if (!Gpu())
            {
                return;
            }
            GpuEngine.RequestedKvFormat = "f32";
            using var engine = GpuEngine.TryCreate(plan, new WeightLoader(store), out var why);
            Assert.True(engine is not null, why);
            engine.ExactPrefill = true;
            Assert.Null(engine.VirtualTokensRefusal(VirtualTuning.Prefix));
            long planned = p + Math.Max(prompt.Length, other.Length) + steps + 1;

            void Steps(GpuSequence[] seqs, List<float[]>[] refs, string where)
            {
                for (int s = 1; s <= steps; s++)
                {
                    var rows = engine.Step(seqs, refs.Select(r => Sampler.ArgMax(r[s - 1])).ToArray());
                    for (int k = 0; k < seqs.Length; k++)
                    {
                        AssertClose(rows[k], refs[k][s], $"{family}: {where}, sequence {k}, step {s}", 1e-3);
                    }
                }
            }

            var seq = engine.NewSequence();
            GpuSequence? fork = null, restored = null, a = null, b = null;
            try
            {
                // One sequence: its lists as the prompt is read, against the managed ones.
                var deviceLists = new List<(int Layer, int From, int[] Lists)>();
                engine.BlockListProbe = (layer, from, lists) => deviceLists.Add((layer, from, (int[])lists.Clone()));
                engine.PrimeVirtualPrefix(seq, adapter, planned);
                Assert.Equal(p, seq.Position);
                Assert.Equal(p, seq.SparsePrefix);
                float[] first;
                try
                {
                    first = engine.Prefill(seq, prompt);
                }
                finally
                {
                    engine.BlockListProbe = null;
                }
                AssertClose(first, reference[0], $"{family}: prefix over sparse attention, prompt", 1e-3);
                int compared = 0, past = 0;
                foreach (var (layer, from, lists) in deviceLists)
                {
                    Assert.Equal(0, lists.Length % width);
                    for (int r = 0; r < lists.Length / width; r++)
                    {
                        int position = from + r;
                        var got = lists.Skip(r * width).Take(width).Where(bl => bl >= 0).ToArray();
                        Assert.True(managedLists.TryGetValue((layer, position), out var want), $"layer {layer}, position {position}: no managed list");
                        Assert.All(Enumerable.Range(0, Math.Min(forced, (position + 1) / ratio)), bl => Assert.Contains(bl, got));
                        SameBlocks(got, want, forced, $"layer {layer}, position {position}");
                        compared++;
                        past += want.Scores is not null ? 1 : 0;
                    }
                }
                _output.WriteLine($"{family}: {compared} device block lists match the managed ones, {past} of them past the budget");
                Assert.True(past > 0, "no device row passed the budget");

                // Carried: a fork, and a sequence restored from a saved mark that is told it holds the prefix.
                engine.Mark(seq);
                using var page = new MemoryStream();
                engine.SaveMark(seq, page);
                fork = engine.Fork(seq);
                Assert.Equal(p, fork.SparsePrefix);
                Steps([seq], [reference], "alone");
                page.Position = 0;
                restored = engine.RestoreMark(page);
                Assert.Equal(0, restored.SparsePrefix);   // a saved mark does not say
                engine.HoldVirtualPrefix(restored, adapter);
                Assert.Equal(p, restored.SparsePrefix);
                Steps([fork, restored], [reference, reference], "fork and restored, stepped together");

                // Mixed: one with the prefix and one without, read in shared passes and stepped together.
                a = engine.NewSequence();
                b = engine.NewSequence();
                engine.PrimeVirtualPrefix(a, adapter, planned);
                long shared = engine.SharedPrefillPasses;
                var firsts = engine.PrefillMany([a, b], [prompt, other]);
                _output.WriteLine($"{family}: {engine.SharedPrefillPasses - shared} shared prompt passes");
                AssertClose(firsts[0], reference[0], $"{family}: shared passes, with the prefix", 1e-3);
                AssertClose(firsts[1], plain[0], $"{family}: shared passes, without", 1e-3);
                Steps([a, b], [reference, plain], "batch of one with the prefix and one without");
                engine.Reset(a);
                Assert.Equal(0, a.SparsePrefix);
            }
            finally
            {
                foreach (var s in new[] { seq, fork, restored, a, b })
                {
                    if (s is not null)
                    {
                        engine.Release(s);
                    }
                }
            }
        }
    }

    /// <summary>A device block list against the managed one: the same blocks, or where they differ, only blocks chosen
    /// by score whose managed scores tie the last one chosen to within rounding (the device sums in another order).</summary>
    private static void SameBlocks(int[] got, (int[] Blocks, double[]? Scores) want, int forced, string where)
    {
        if (got.SequenceEqual(want.Blocks))
        {
            return;
        }
        Assert.True(want.Scores is not null, $"{where}: every key kept, yet [{string.Join(",", got)}] vs [{string.Join(",", want.Blocks)}]");
        Assert.Equal(want.Blocks.Length, got.Length);
        double last = want.Blocks.Where(bl => bl >= forced).Min(bl => want.Scores![bl]);
        foreach (int bl in got.Except(want.Blocks).Concat(want.Blocks.Except(got)))
        {
            Assert.True(bl >= forced && Math.Abs(want.Scores![bl] - last) <= 1e-4 * Math.Max(1, Math.Abs(last)),
                $"{where}: block {bl} differs ([{string.Join(",", got)}] vs [{string.Join(",", want.Blocks)}])");
        }
    }

    /// <summary>(c) The cache convention: a prefix made of the keys and values the managed runtime caches for real tokens
    /// gives, on the device, the logits of those tokens written at the prompt's start (f32 cache). And one made of the
    /// device's own cached rows gives the same to within the order of the sums.</summary>
    [Theory]
    [MemberData(nameof(SoftmaxFamilies))]
    public void Prefix_Of_Real_Tokens_Rows_Is_Those_Tokens_In_The_Prompt(string family)
    {
        var (c, store, plan) = Open(family);
        using (c)
        using (store)
        {
            var lead = Prompt(family, 5);
            var rest = Prompt(family, 8, skip: 5);
            var whole = lead.Concat(rest).ToArray();
            var managed = ManagedPrefix(plan, store, lead);
            // On the host first: the managed runtime agrees with itself (what the CPU tests of the format check).
            var cpuWhole = Managed(plan, store, null, whole, 2);
            var cpuPrefix = Managed(plan, store, managed, rest, 2);
            AssertClose(cpuPrefix[0], cpuWhole[0], $"{family}: managed prefix vs managed prompt", 1e-4);
            if (!Gpu())
            {
                return;
            }
            GpuEngine.RequestedKvFormat = "f32";
            using var engine = GpuEngine.TryCreate(plan, new WeightLoader(store), out var why);
            Assert.True(engine is not null, why);
            engine.ExactPrefill = true;
            var written = Device(engine, seq => engine.Prefill(seq, whole), cpuWhole);
            var primed = Device(engine, seq => engine.PrefillVirtual(seq, managed, rest), cpuWhole);
            for (int i = 0; i < written.Count; i++)
            {
                AssertClose(primed[i], written[i], $"{family}: device, managed rows as a prefix vs the tokens, row {i}", 1e-3);
            }
            var seqOwn = engine.NewSequence();
            try
            {
                engine.Prefill(seqOwn, lead);
                var own = DevicePrefix(engine, plan, seqOwn, lead.Length);
                var fromOwn = Device(engine, seq => engine.PrefillVirtual(seq, own, rest), cpuWhole);
                for (int i = 0; i < written.Count; i++)
                {
                    AssertClose(fromOwn[i], written[i], $"{family}: device, its own rows as a prefix vs the tokens, row {i}", 1e-4);
                }
            }
            finally
            {
                engine.Release(seqOwn);
            }
        }
    }

    /// <summary>(d) The same on an NVFP4 cache: the prefix is kept among the sequence's exact rows (f32, or FP16), and a
    /// prefix of the device's own exact rows for real tokens gives the logits of those tokens read with as many exact
    /// rows. Then the managed rows, which differ from the device's by rounding, to the looser tolerance four-bit rows
    /// after them allow.</summary>
    [Theory]
    [InlineData("qwen3", false)]
    [InlineData("qwen3", true)]
    [InlineData("llama", false)]
    public void Prefix_On_An_Nvfp4_Cache_Is_Kept_Exact(string family, bool f16)
    {
        var (c, store, plan) = Open(family);
        using (c)
        using (store)
        {
            if (!Gpu())
            {
                return;
            }
            var lead = Prompt(family, 5);
            var rest = Prompt(family, 8, skip: 5);
            var whole = lead.Concat(rest).ToArray();
            GpuEngine.RequestedKvFormat = "nvfp4";
            using var engine = GpuEngine.TryCreate(plan, new WeightLoader(store), out var why);
            Assert.True(engine is not null, why);
            Assert.True(engine.KvFormat == "nvfp4", engine.KvFormatRefusal);
            engine.ExactPrefill = true;
            var own = (VirtualTokenAdapter?)null;
            var written = Device(engine, seq =>
            {
                // The rows as the sequence holds them at this exactness: under FP16 exact rows the lead's later rows
                // read rounded earlier ones, so its deeper layers' keys differ from an f32 run's.
                engine.SetExactRows(seq, lead.Length, f16);
                var logits = engine.Prefill(seq, whole);
                own = DevicePrefix(engine, plan, seq, lead.Length);
                return logits;
            }, null, steps: 2);
            var writtenRows = Device(engine, seq =>
            {
                engine.SetExactRows(seq, lead.Length, f16);
                return engine.Prefill(seq, whole);
            }, written);
            var primed = Device(engine, seq =>
            {
                if (f16)
                {
                    engine.SetExactRows(seq, 1, f16: true);   // fewer than the prefix: it raises them, keeping FP16
                }
                var logits = engine.PrefillVirtual(seq, own!, rest);
                Assert.True(seq.ExactRows >= lead.Length, $"{seq.ExactRows} exact rows for a prefix of {lead.Length}");
                Assert.Equal(f16, seq.ExactF16);
                return logits;
            }, written);
            for (int i = 0; i < writtenRows.Count; i++)
            {
                AssertClose(primed[i], writtenRows[i], $"{family}{(f16 ? " fp16" : "")}: nvfp4, device rows as a prefix vs the tokens, row {i}", 1e-4);
            }
            var managed = ManagedPrefix(plan, store, lead);
            var fromManaged = Device(engine, seq => engine.PrefillVirtual(seq, managed, rest), written);
            AssertClose(fromManaged[0], writtenRows[0], $"{family}: nvfp4, managed rows as a prefix vs the tokens", 2e-2);
        }
    }

    /// <summary>(e) Served in batches: replies with a prompt adapter, with a prefix and with neither, each asked twice and
    /// in turns with prompt reuse on, give what each gives with reuse off, and the adapters change the reply. So no reply
    /// took up a state another made under another adapter (or none). The usage leaves the adapter's positions out.</summary>
    [Fact]
    public void Served_In_Batches_A_Reply_With_An_Adapter_Keeps_Apart_From_One_Without()
    {
        if (!Gpu() || !TextGenerator.BatchingEnabled)
        {
            return;
        }
        GpuEngine.RequestedKvFormat = "f32";
        using var model = new ServerClusterTests.ChatModel();   // qwen-lm-tiny's heads are too narrow for the engine
        using var host = ModelHost.Load("lm", model.Lm);
        var g = host.Generator!;
        Assert.True(g.Batch is not null, g.BatchRefusal);
        var rows = RandomPrompt(g.Plan, 4, 21);
        var lead = RandomPrefix(g.Plan, 3, 22);
        Assert.Null(host.VirtualTokensRefusalFor(VirtualTuning.Prompt));
        Assert.Null(host.VirtualTokensRefusalFor(VirtualTuning.Prefix));
        List<ChatMessage> talk =
        [
            new("system", "You keep a list. " + string.Join(" ", Enumerable.Range(0, 40).Select(i => $"item {i} is here."))),
            new("user", "What is item 7?"),
        ];
        var prompt = g.EncodePrompt(talk, false);
        GenerationResult Say(VirtualTokenAdapter? adapter) => g.Generate(prompt,
            new GenerationParams(6, 0f, 1f, 0, []) { VirtualTokens = adapter, NoVirtualTokens = adapter is null }, null, CancellationToken.None, logprobsTopK: 2);
        string Key(GenerationResult r) => string.Join(",", r.Tokens) + "|" + string.Join(",", r.Logprobs!.Select(l => l.TokenLogprob.ToString("F3") + ":" +
            string.Join("/", l.TopLogprobs.Select(t => $"{t.Token}={t.Logprob:F3}"))));   // the runners-up: the tiny model is sure of its tokens

        bool reuse = BatchScheduler.PrefixReuse;
        var fresh = new Dictionary<string, string>();
        try
        {
            BatchScheduler.PrefixReuse = false;
            foreach (var (name, adapter) in new[] { ("plain", (VirtualTokenAdapter?)null), ("rows", rows), ("lead", lead) })
            {
                var r = Say(adapter);
                Assert.Equal(prompt.Length, r.PromptTokens);
                fresh[name] = Key(r);
            }
        }
        finally
        {
            BatchScheduler.PrefixReuse = reuse;
        }
        Assert.NotEqual(fresh["plain"], fresh["rows"]);
        Assert.NotEqual(fresh["plain"], fresh["lead"]);
        BatchScheduler.PrefixReuse = true;
        try
        {
            foreach (var (name, adapter) in new[] { ("plain", (VirtualTokenAdapter?)null), ("rows", rows), ("plain", null), ("lead", lead), ("lead", lead), ("rows", rows), ("plain", null) })
            {
                var r = Say(adapter);
                _output.WriteLine($"{name}: {r.CachedTokens} of {r.PromptTokens} prompt tokens reused");
                Assert.Equal(prompt.Length, r.PromptTokens);
                Assert.InRange(r.CachedTokens, 0, prompt.Length);
                Assert.Equal(fresh[name], Key(r));
            }
        }
        finally
        {
            BatchScheduler.PrefixReuse = reuse;
        }
    }
}
