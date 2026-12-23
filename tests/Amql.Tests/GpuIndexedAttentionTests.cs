using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// A model whose softmax attention has a block-sparse indexer: the arch-zoo qwen3 fixture
/// with an indexer added to every layer (random projection and norm weights, the attention's
/// rotary) and its graph declaring the indexer's geometry. Small blocks and a small budget, so
/// prompts of a few dozen tokens already drop blocks.
/// </summary>
public static class IndexedFixture
{
    public const int Heads = 2, HeadDim = 16, Budget = 8, Ratio = 4;   // two blocks of four a query, and the tail

    public static string Encode(TempDir dir, string name = "c", int heads = Heads, int headDim = HeadDim, int budget = Budget,
        int ratio = Ratio, float spread = 1f, string family = "qwen3", bool mtp = false)
    {
        string source = Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", family);
        string hf = Path.Combine(dir.Path, name + "-hf");
        Directory.CreateDirectory(hf);
        foreach (var file in Directory.EnumerateFiles(source).Where(f => !f.EndsWith(".safetensors", StringComparison.Ordinal)))
        {
            File.Copy(file, Path.Combine(hf, Path.GetFileName(file)));
        }
        List<TensorPayload> tensors;
        int hidden;
        int[] attentionLayers;   // the softmax layers (a mixed stack's linear-attention layers have no indexer)
        using (var file = SafetensorsFile.Open(Path.Combine(source, "model.safetensors")))
        {
            tensors = file.TensorNames.Select(n =>
            {
                var info = file.GetTensor(n);
                return new TensorPayload { Name = n, Dtype = info.Dtype, Shape = info.Shape, Data = file.ReadBytes(n) };
            }).ToList();
            hidden = (int)file.GetTensor("model.embed_tokens.weight").Shape[1];
            attentionLayers = tensors.Where(t => t.Name.EndsWith(".self_attn.q_proj.weight", StringComparison.Ordinal))
                .Select(t => int.Parse(t.Name.Split('.')[2])).Order().ToArray();
        }
        var random = new Random(20261202);
        float Normal() => (float)(Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()));
        TensorPayload F32(string tensor, float[] values, params long[] shape) =>
            new() { Name = tensor, Dtype = Dtype.F32, Shape = shape, Data = SyntheticModel.ToBytes(values) };
        foreach (int l in attentionLayers)
        {
            string p = $"model.layers.{l}.self_attn.indexer.";
            int rows = (heads + 1) * headDim;
            tensors.Add(F32(p + "index_qk_proj.weight",
                Enumerable.Range(0, rows * hidden).Select(_ => spread * Normal() / MathF.Sqrt(hidden)).ToArray(), rows, hidden));
            tensors.Add(F32(p + "q_layernorm.weight", Enumerable.Range(0, headDim).Select(_ => 1f + 0.2f * Normal()).ToArray(), headDim));
            tensors.Add(F32(p + "k_layernorm.weight", Enumerable.Range(0, headDim).Select(_ => 1f + 0.2f * Normal()).ToArray(), headDim));
        }
        SafetensorsWriter.Write(Path.Combine(hf, "model.safetensors"), tensors);

        string containerDir = Path.Combine(dir.Path, name);
        ModelToContainer.Encode(hf, containerDir, family + "-indexed",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = mtp });
        string graphPath = Path.Combine(containerDir, "system_graph.json");
        var graph = JsonNode.Parse(File.ReadAllText(graphPath))!.AsObject();
        var target = graph["components"]!.AsArray().First(c => (string?)c!["id"] == "target")!;
        target["execution"]!.AsObject()["sparse_attention"] = new JsonObject
        {
            ["heads"] = heads, ["kv_heads"] = 1, ["head_dim"] = headDim, ["budget"] = budget, ["compress_ratio"] = ratio,
        };
        File.WriteAllText(graphPath, graph.ToJsonString());
        return containerDir;
    }

    /// <summary>The plain fixture (no indexer), for the same model without one.</summary>
    public static string EncodePlain(TempDir dir, string name = "plain")
    {
        string containerDir = Path.Combine(dir.Path, name);
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", "qwen3"), containerDir, "qwen3",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        return containerDir;
    }

    public static int[] Prompt(int length, int salt = 0, string family = "qwen3")
    {
        var (ids, _) = ArchZooTests.Golden(family);
        return Enumerable.Range(0, length).Select(i => ids[(i * 7 + salt * 3 + i / ids.Length) % ids.Length]).ToArray();
    }

    /// <summary>The largest logit difference relative to the reference's largest logit (at least 1).</summary>
    public static double Diff(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
    {
        double scale = 1.0, worst = 0;
        foreach (var v in expected)
        {
            scale = Math.Max(scale, Math.Abs(v));
        }
        for (int i = 0; i < expected.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs((double)actual[i] - expected[i]));
        }
        return worst / scale;
    }
}

/// <summary>
/// The device engine's block-sparse attention (native/amql_cuda/amql_sparse.cu,
/// GpuEngine.Indexed.cs) against the managed path (GenericRuntime.SparseAttention.cs): logits,
/// every layer's attention output, and every row's block list, over prompts shorter than a
/// block, on block boundaries and long enough that each query drops blocks, through decode,
/// mark/rewind, verify/accept, a batch, a fork and a saved mark. Exact prompts and f32 KV, held
/// to the tolerance of <see cref="GpuEngineTests"/> (1e-3 of the largest logit). Skips without
/// a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class GpuIndexedAttentionTests : IDisposable
{
    private const double Tolerance = 1e-3;
    private readonly ITestOutputHelper _out;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;

    public GpuIndexedAttentionTests(ITestOutputHelper output)
    {
        _out = output;
        GpuEngine.RequestedKvFormat = "f32";
    }

    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    [Fact]
    public void Plan_Has_The_Indexer_And_The_Engine_Takes_It()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(IndexedFixture.Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.All(plan.Layers, l => Assert.NotNull(l.Attention!.Indexer));
        Assert.Equal(2, plan.Layers[0].Attention!.Indexer!.BlockTopK);
        Assert.Null(GpuEngine.Unsupported(plan));
    }

    /// <summary>Prompts below one block, on block boundaries, at the budget, past it and over two
    /// prompt chunks; then greedy steps across block boundaries. qwen3_5-gdn: an output gate, a
    /// partial rotary, and linear-attention layers between the indexed ones.</summary>
    [Theory]
    [InlineData("qwen3")]
    [InlineData("qwen3_5-gdn")]
    public void Prompts_And_Steps_Match_The_Managed_Path(string family)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(IndexedFixture.Encode(dir, family: family));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.Null(GpuEngine.Unsupported(plan));
        double worstAll = 0;
        foreach (int length in new[] { 1, 3, 4, 8, 12, 13, 40, 800 })
        {
            var prompt = IndexedFixture.Prompt(length, family: family);
            using var gpu = new DecodeSession(plan, store) { ExactGpuPrefill = true };
            using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
            var a = gpu.Prefill(prompt).FirstRow().ToArray();
            var b = cpu.Prefill(prompt).FirstRow().ToArray();
            Assert.Equal("gpu", gpu.Backend);
            double worst = IndexedFixture.Diff(a, b);
            for (int step = 0; step < 9; step++)
            {
                int next = Sampler.ArgMax(b);
                a = gpu.Step(next).FirstRow().ToArray();
                b = cpu.Step(next).FirstRow().ToArray();
                worst = Math.Max(worst, IndexedFixture.Diff(a, b));
            }
            _out.WriteLine($"{family}: prompt {length}, 9 steps: worst logit diff {worst:G3} of the largest logit");
            Assert.True(worst <= Tolerance, $"prompt {length}: worst {worst:G4}");
            worstAll = Math.Max(worstAll, worst);
        }
        _out.WriteLine($"worst over all: {worstAll:G3}");
    }

    /// <summary>Layer by layer: each layer's attention output (the output projection's input) for
    /// every prompt row, and every row's block list, against the managed path's. Lists that differ
    /// must differ by a tie: the blocks swapped score within 1e-4 of each other on the managed path.</summary>
    [Theory]
    [InlineData(40, "qwen3")]
    [InlineData(800, "qwen3")]
    [InlineData(800, "qwen3_5-gdn")]
    public void Each_Layer_Selects_And_Attends_As_The_Managed_Path(int length, string family)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(IndexedFixture.Encode(dir, family: family));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        int layers = plan.Layers.Count, topK = IndexedFixture.Budget / IndexedFixture.Ratio;
        var indexed = Enumerable.Range(0, layers).Where(l => plan.Layers[l].Attention?.Indexer is not null).ToArray();
        int qDim = plan.Layers[indexed[0]].Attention!.QDim;
        var prompt = IndexedFixture.Prompt(length, family: family);

        using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
        var cpuContext = Enumerable.Range(0, layers).Select(_ => new List<float>()).ToArray();
        var cpuBlocks = new Dictionary<(int, int), (int[] Blocks, double[]? Scores)>();
        cpu.Runtime.AttentionContextCapture = (layer, t) => cpuContext[layer].AddRange(t.Data.AsSpan(0, t.Rows * t.Cols).ToArray());
        cpu.Runtime.SparseSelectionTrace = (layer, p, blocks, scores) => cpuBlocks[(layer, p)] = (blocks, scores);
        var b = cpu.Prefill(prompt).FirstRow().ToArray();

        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        var engine = session.DeviceEngine()!;
        engine.ExactPrefill = true;
        var gpuContext = Enumerable.Range(0, layers).Select(_ => new List<float>()).ToArray();
        var gpuBlocks = new Dictionary<(int, int), int[]>();
        engine.MixerInputRows = GpuEngine.ChunkRows;
        engine.MixerInputTap = (layer, rows) => gpuContext[layer].AddRange(rows);
        engine.BlockListProbe = (layer, from, lists) =>
        {
            for (int r = 0; r < lists.Length / topK; r++)
            {
                gpuBlocks[(layer, from + r)] = lists.AsSpan(r * topK, topK).ToArray().Where(x => x >= 0).ToArray();
            }
        };
        var seq = engine.NewSequence();
        float[] a;
        try
        {
            a = engine.Prefill(seq, prompt);
        }
        finally
        {
            engine.MixerInputTap = null;
            engine.BlockListProbe = null;
            engine.Release(seq);
        }
        double logits = IndexedFixture.Diff(a, b);

        int compared = 0, differing = 0, dropping = 0;
        double worstTie = 0;
        foreach (var ((layer, p), cpuSel) in cpuBlocks)
        {
            var gpuSel = gpuBlocks[(layer, p)];
            compared++;
            dropping += cpuSel.Scores is null ? 0 : 1;
            if (gpuSel.SequenceEqual(cpuSel.Blocks))
            {
                continue;
            }
            differing++;
            var scores = cpuSel.Scores!;
            double kth = cpuSel.Blocks.Min(x => scores[x]);
            foreach (int x in gpuSel.Except(cpuSel.Blocks).Concat(cpuSel.Blocks.Except(gpuSel)))
            {
                worstTie = Math.Max(worstTie, Math.Abs(scores[x] - kth) / Math.Max(1.0, Math.Abs(kth)));
            }
        }
        double worstContext = 0;
        // The managed path hands out the context before an output gate, the engine the projection's input
        // after it: a gated attention's layers are held to their block lists and the logits only.
        foreach (int l in indexed.Where(l => !plan.Layers[l].Attention!.OutputGate))
        {
            Assert.Equal(cpuContext[l].Count, gpuContext[l].Count);
            Assert.Equal(length * qDim, gpuContext[l].Count);
            double scale = Math.Max(1.0, cpuContext[l].Max(x => Math.Abs(x)));
            for (int k = 0; k < cpuContext[l].Count; k++)
            {
                worstContext = Math.Max(worstContext, Math.Abs(gpuContext[l][k] - cpuContext[l][k]) / scale);
            }
        }
        _out.WriteLine($"{family}, prompt {length}: {compared} rows' block lists over {indexed.Length} layers ({dropping} dropping blocks), " +
                       $"{differing} differ (worst score gap {worstTie:G3}); attention outputs worst {worstContext:G3}; logits {logits:G3}");
        Assert.Equal(length * indexed.Length, compared);
        Assert.True(dropping > 0, "no row dropped a block");
        Assert.True(worstTie <= 1e-4, $"block lists differ by more than a tie: {worstTie:G4}");
        Assert.True(worstContext <= Tolerance, $"attention outputs differ by {worstContext:G4}");
        Assert.True(logits <= Tolerance, $"logits differ by {logits:G4}");
    }

    /// <summary>A mark inside a block, steps across two block boundaries, a rewind, and a different
    /// continuation: the same logits as a fresh managed sequence over the prefix and the new tokens.</summary>
    [Fact]
    public void Rewind_Across_A_Block_Boundary_Matches_A_Fresh_Sequence()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(IndexedFixture.Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        var engine = session.DeviceEngine()!;
        engine.ExactPrefill = true;
        var prefix = IndexedFixture.Prompt(30);   // the mark at 30: inside the block 28..31
        var seq = engine.NewSequence();
        try
        {
            engine.Prefill(seq, prefix);
            engine.Mark(seq);
            foreach (int t in IndexedFixture.Prompt(9, salt: 1))
            {
                engine.Step(new[] { seq }, new[] { t });   // past 32 and 36: two blocks complete, then are rewound
            }
            engine.Rewind(seq);
            var continuation = IndexedFixture.Prompt(5, salt: 2);
            var a = engine.Prefill(seq, continuation);
            using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
            var b = cpu.Prefill(prefix.Concat(continuation).ToArray()).FirstRow().ToArray();
            double worst = IndexedFixture.Diff(a, b);
            for (int step = 0; step < 6; step++)
            {
                int next = Sampler.ArgMax(b);
                a = engine.Step(new[] { seq }, new[] { next })[0];
                b = cpu.Step(next).FirstRow().ToArray();
                worst = Math.Max(worst, IndexedFixture.Diff(a, b));
            }
            _out.WriteLine($"rewind across blocks: worst {worst:G3}");
            Assert.True(worst <= Tolerance, $"worst {worst:G4}");
        }
        finally
        {
            engine.Release(seq);
        }
    }

    /// <summary>A verify of four rows across a block boundary, accepting two, then steps.</summary>
    /// <summary>A sequence slimmed while kept (its verify snapshots freed), rewound to its mark
    /// and verified again gives what one never slimmed gives.</summary>
    [Fact]
    public void Slimmed_Sequence_Verifies_After_Rewind()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(IndexedFixture.Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        var engine = session.DeviceEngine()!;
        engine.ExactPrefill = true;
        var prompt = IndexedFixture.Prompt(42);
        var rows = IndexedFixture.Prompt(4, salt: 3);
        float[][] Run(bool slim)
        {
            var seq = engine.NewSequence();
            try
            {
                engine.Prefill(seq, prompt.AsSpan(0, 30));
                engine.Mark(seq);
                engine.Prefill(seq, prompt.AsSpan(30));
                engine.Verify(seq, rows);   // allocates the snapshots
                engine.Accept(seq, 1);
                if (slim)
                {
                    engine.Slim(seq);
                }
                engine.Rewind(seq);
                engine.Prefill(seq, prompt.AsSpan(30));
                engine.Verify(seq, rows);
                return Enumerable.Range(0, 4).Select(r => engine.HostLogits(r).ToArray()).ToArray();
            }
            finally
            {
                engine.Release(seq);
            }
        }
        var kept = Run(slim: false);
        var slimmed = Run(slim: true);
        for (int r = 0; r < 4; r++)
        {
            Assert.Equal(kept[r], slimmed[r]);
        }
    }

    [Fact]
    public void Verify_And_Accept_Match_Steps()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(IndexedFixture.Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        var engine = session.DeviceEngine()!;
        engine.ExactPrefill = true;
        var prompt = IndexedFixture.Prompt(42);
        var rows = IndexedFixture.Prompt(4, salt: 3);   // positions 42..45: block 40..43 completes inside
        var seq = engine.NewSequence();
        try
        {
            engine.Prefill(seq, prompt);
            engine.Verify(seq, rows);
            var verified = Enumerable.Range(0, 4).Select(r => engine.HostLogits(r).ToArray()).ToArray();
            engine.Accept(seq, 2);
            using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
            cpu.Prefill(prompt);
            double worst = 0;
            for (int r = 0; r < 4; r++)
            {
                worst = Math.Max(worst, IndexedFixture.Diff(verified[r], cpu.Step(rows[r]).FirstRow()));
            }
            using var cpu2 = new DecodeSession(plan, store) { AllowGpuEngine = false };
            var b = cpu2.Prefill(prompt.Concat(rows.Take(2)).ToArray()).FirstRow().ToArray();
            for (int step = 0; step < 5; step++)
            {
                int next = Sampler.ArgMax(b);
                var a = engine.Step(new[] { seq }, new[] { next })[0];
                b = cpu2.Step(next).FirstRow().ToArray();
                worst = Math.Max(worst, IndexedFixture.Diff(a, b));
            }
            _out.WriteLine($"verify 4, accept 2, 5 steps: worst {worst:G3}");
            Assert.True(worst <= Tolerance, $"worst {worst:G4}");
        }
        finally
        {
            engine.Release(seq);
        }
    }

    /// <summary>Three sequences of different lengths stepping as one batch (one dropping blocks,
    /// one within its budget, one long), then a fork of the long one stepping apart from it.</summary>
    [Fact]
    public void A_Batch_And_A_Fork_Match_Their_Own_Sequences()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(IndexedFixture.Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        var engine = session.DeviceEngine()!;
        engine.ExactPrefill = true;
        var prompts = new[] { IndexedFixture.Prompt(5, 1), IndexedFixture.Prompt(37, 2), IndexedFixture.Prompt(700, 3) };
        var seqs = prompts.Select(_ => engine.NewSequence()).ToArray();
        var cpus = prompts.Select(_ => new DecodeSession(plan, store) { AllowGpuEngine = false }).ToArray();
        GpuSequence? fork = null;
        try
        {
            var next = new int[3];
            for (int s = 0; s < 3; s++)
            {
                engine.Prefill(seqs[s], prompts[s]);
                next[s] = Sampler.ArgMax(cpus[s].Prefill(prompts[s]).FirstRow());
            }
            double worst = 0;
            for (int step = 0; step < 8; step++)
            {
                var a = engine.Step(seqs, next);
                for (int s = 0; s < 3; s++)
                {
                    var b = cpus[s].Step(next[s]).FirstRow().ToArray();
                    worst = Math.Max(worst, IndexedFixture.Diff(a[s], b));
                    next[s] = Sampler.ArgMax(b);
                }
            }
            _out.WriteLine($"batch of 3, 8 steps: worst {worst:G3}");
            Assert.True(worst <= Tolerance, $"batch: worst {worst:G4}");

            // The fork stands where the long sequence stands; each then takes its own tokens.
            fork = engine.Fork(seqs[2]);
            using var cpuFork = new DecodeSession(plan, store) { AllowGpuEngine = false };
            var history = prompts[2].ToList();
            // Rebuild the long sequence's tokens on the managed path: the prompt and the 8 tokens stepped.
            using (var replay = new DecodeSession(plan, store) { AllowGpuEngine = false })
            {
                int t = Sampler.ArgMax(replay.Prefill(prompts[2]).FirstRow());
                for (int step = 0; step < 8; step++)
                {
                    history.Add(t);
                    t = Sampler.ArgMax(replay.Step(t).FirstRow());
                }
            }
            cpuFork.Prefill(history.ToArray());
            double forkWorst = 0;
            int mine = next[2], theirs = (next[2] + 1) % plan.Output!.VocabSize;
            for (int step = 0; step < 6; step++)
            {
                var both = engine.Step(new[] { seqs[2], fork }, new[] { mine, theirs });
                var bMine = cpus[2].Step(mine).FirstRow().ToArray();
                var bTheirs = cpuFork.Step(theirs).FirstRow().ToArray();
                forkWorst = Math.Max(forkWorst, Math.Max(IndexedFixture.Diff(both[0], bMine), IndexedFixture.Diff(both[1], bTheirs)));
                mine = Sampler.ArgMax(bMine);
                theirs = Sampler.ArgMax(bTheirs);
            }
            _out.WriteLine($"fork, 6 steps apart: worst {forkWorst:G3}");
            Assert.True(forkWorst <= Tolerance, $"fork: worst {forkWorst:G4}");
        }
        finally
        {
            foreach (var s in seqs)
            {
                engine.Release(s);
            }
            if (fork is not null)
            {
                engine.Release(fork);
            }
            foreach (var c in cpus)
            {
                c.Dispose();
            }
        }
    }

    /// <summary>A mark inside a block saved to a stream and restored as a new sequence: the
    /// restored one steps exactly as the sequence rewound to the mark, and as the managed path.</summary>
    [Fact]
    public void A_Saved_Mark_Restores_The_Index()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(IndexedFixture.Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        var engine = session.DeviceEngine()!;
        engine.ExactPrefill = true;
        var prompt = IndexedFixture.Prompt(45);
        var seq = engine.NewSequence();
        GpuSequence? restored = null;
        try
        {
            engine.Prefill(seq, prompt);
            engine.Mark(seq);
            using var page = new MemoryStream();
            engine.SaveMark(seq, page);
            Assert.Equal(engine.MarkBytes(seq), page.Length);
            foreach (int t in IndexedFixture.Prompt(6, salt: 4))
            {
                engine.Step(new[] { seq }, new[] { t });
            }
            engine.Rewind(seq);
            page.Position = 0;
            restored = engine.RestoreMark(page);
            using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
            var b = cpu.Prefill(prompt).FirstRow().ToArray();
            double worst = 0;
            for (int step = 0; step < 6; step++)
            {
                int next = Sampler.ArgMax(b);
                var both = engine.Step(new[] { seq, restored }, new[] { next, next });
                Assert.Equal(both[0], both[1]);
                b = cpu.Step(next).FirstRow().ToArray();
                worst = Math.Max(worst, IndexedFixture.Diff(both[1], b));
            }
            _out.WriteLine($"restored mark, 6 steps: worst {worst:G3}, bit-equal to the rewound sequence");
            Assert.True(worst <= Tolerance, $"worst {worst:G4}");
        }
        finally
        {
            engine.Release(seq);
            if (restored is not null)
            {
                engine.Release(restored);
            }
        }
    }

    /// <summary>With a budget covering every position, the block-sparse attention keeps every key:
    /// in each KV format it must read the cache as the dense attention does, so the model with the
    /// indexer and the model without agree to rounding (their attention sums in another order).</summary>
    [Theory]
    [InlineData("f32")]
    [InlineData("fp16")]
    [InlineData("nvfp4")]
    public void A_Budget_Covering_Everything_Equals_Dense_Attention_In_Each_Kv_Format(string format)
    {
        if (!GpuAvailable())
        {
            return;
        }
        GpuEngine.RequestedKvFormat = format;
        using var dir = new TempDir();
        using var indexed = Vindex3Container.Open(IndexedFixture.Encode(dir, budget: 4096));
        using var plain = Vindex3Container.Open(IndexedFixture.EncodePlain(dir));
        using var indexedStore = indexed.CreateOperandStore();
        using var plainStore = plain.CreateOperandStore();
        var indexedPlan = Planner.Plan(indexed, "target", indexedStore);
        var plainPlan = Planner.Plan(plain, "target", plainStore);
        double worst = 0;
        foreach (int length in new[] { 3, 40, 800 })
        {
            var prompt = IndexedFixture.Prompt(length);
            using var a = new DecodeSession(indexedPlan, indexedStore) { ExactGpuPrefill = true };
            using var b = new DecodeSession(plainPlan, plainStore) { ExactGpuPrefill = true };
            var la = a.Prefill(prompt).FirstRow().ToArray();
            var lb = b.Prefill(prompt).FirstRow().ToArray();
            Assert.Equal(format, a.DeviceEngine()!.KvFormat);
            worst = Math.Max(worst, IndexedFixture.Diff(la, lb));
            for (int step = 0; step < 5; step++)
            {
                int next = Sampler.ArgMax(lb);
                la = a.Step(next).FirstRow().ToArray();
                lb = b.Step(next).FirstRow().ToArray();
                worst = Math.Max(worst, IndexedFixture.Diff(la, lb));
            }
        }
        _out.WriteLine($"{format}: indexed (budget covering all) against dense, worst {worst:G3}");
        Assert.True(worst <= 1e-4, $"{format}: worst {worst:G4}");
    }

    /// <summary>
    /// NVFP4 KV with blocks dropped: the managed path keeps f32 KV, so it is no reference here
    /// (on this fixture's 16-wide heads one E4M3 scale covers a head, and the dense model too
    /// moves by most of a logit; both are printed). What must hold is that the engine reads
    /// the rows it wrote alike on every path: a prompt read at once and the same tokens stepped
    /// one by one (the decode step's captured graph) give the same logits to rounding. That
    /// the block-sparse kernels read NVFP4 rows as the dense ones do is the budget test above.
    /// </summary>
    [Fact]
    public void Nvfp4_Kv_Prompt_And_Steps_Read_The_Same_Rows()
    {
        if (!GpuAvailable())
        {
            return;
        }
        GpuEngine.RequestedKvFormat = "nvfp4";
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(IndexedFixture.Encode(dir));
        using var plain = Vindex3Container.Open(IndexedFixture.EncodePlain(dir));
        using var store = container.CreateOperandStore();
        using var plainStore = plain.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var plainPlan = Planner.Plan(plain, "target", plainStore);
        var prompt = IndexedFixture.Prompt(60);
        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        var engine = session.DeviceEngine()!;
        engine.ExactPrefill = true;
        Assert.Equal("nvfp4", engine.KvFormat);
        var whole = engine.NewSequence();
        var stepped = engine.NewSequence();
        try
        {
            var a = engine.Prefill(whole, prompt);
            float[] b = engine.Prefill(stepped, prompt[..1]);
            for (int t = 1; t < prompt.Length; t++)
            {
                b = engine.Step(new[] { stepped }, new[] { prompt[t] })[0];
            }
            double worst = IndexedFixture.Diff(a, b);
            for (int step = 0; step < 5; step++)
            {
                int next = Sampler.ArgMax(b);
                var both = engine.Step(new[] { whole, stepped }, new[] { next, next });
                worst = Math.Max(worst, IndexedFixture.Diff(both[0], both[1]));
                b = both[1];
            }

            // For the record: how far NVFP4 KV moves this fixture from the managed path's f32, with the indexer and without.
            using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
            using var cpuPlain = new DecodeSession(plainPlan, plainStore) { AllowGpuEngine = false };
            using var gpuPlain = new DecodeSession(plainPlan, plainStore) { ExactGpuPrefill = true };
            double indexedOff = IndexedFixture.Diff(a, cpu.Prefill(prompt).FirstRow());
            double denseOff = IndexedFixture.Diff(gpuPlain.Prefill(prompt).FirstRow(), cpuPlain.Prefill(prompt).FirstRow());
            _out.WriteLine($"nvfp4: prompt at once against stepped, worst {worst:G3}; against the managed path's f32 KV: " +
                           $"indexed {indexedOff:G3}, the same model without the indexer {denseOff:G3}");
            Assert.True(worst <= Tolerance, $"nvfp4: worst {worst:G4}");
        }
        finally
        {
            engine.Release(whole);
            engine.Release(stepped);
        }
    }

    /// <summary>The block-sparse model in FP16 KV against the managed path (which keeps f32):
    /// within FP16's rounding.</summary>
    [Theory]
    [InlineData("fp16", 5e-3)]
    public void Kv_Formats_Stay_Near_The_Managed_Path(string format, double tolerance)
    {
        if (!GpuAvailable())
        {
            return;
        }
        GpuEngine.RequestedKvFormat = format;
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(IndexedFixture.Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var prompt = IndexedFixture.Prompt(60);
        using var gpu = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
        var a = gpu.Prefill(prompt).FirstRow().ToArray();
        var b = cpu.Prefill(prompt).FirstRow().ToArray();
        Assert.Equal(format, gpu.DeviceEngine()!.KvFormat);
        double worst = IndexedFixture.Diff(a, b);
        for (int step = 0; step < 5; step++)
        {
            int next = Sampler.ArgMax(b);
            a = gpu.Step(next).FirstRow().ToArray();
            b = cpu.Step(next).FirstRow().ToArray();
            worst = Math.Max(worst, IndexedFixture.Diff(a, b));
        }
        _out.WriteLine($"{format} KV against the managed path: worst {worst:G3}");
        Assert.True(worst <= tolerance, $"{format}: worst {worst:G4}");
    }
}
