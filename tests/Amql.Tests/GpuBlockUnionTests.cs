using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Block-sparse prompt chunks attending with work bounded by the budget (GpuEngine.LongContext.cs):
/// each row over its own listed keys (amqe_block_rows_listed, "tile 0" below), or tile by tile
/// over each tile's union of blocks (amqe_block_rows_attention), with the indexer's scores through one
/// GEMM (amqe_index_select_rows): the scenarios of <see cref="GpuIndexedAttentionTests"/> run
/// again with such a path taking every prompt chunk (as it does past
/// <see cref="GpuEngine.BlockListedFrom"/> positions), tiles of 16 rows (several tiles a chunk, a
/// partial last one) and 64; then prompts of several chunks against the managed path and the
/// dense masked attention, through steps, a mark and rewind, and each KV format. Skips without
/// a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class GpuBlockUnionTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly int _from = GpuEngine.BlockUnionFrom, _tile = GpuEngine.BlockUnionTile, _listed = GpuEngine.BlockListedFrom;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;

    public GpuBlockUnionTests(ITestOutputHelper output)
    {
        _out = output;
        GpuEngine.RequestedKvFormat = "f32";
    }

    public void Dispose()
    {
        GpuEngine.BlockUnionFrom = _from;
        GpuEngine.BlockUnionTile = _tile;
        GpuEngine.BlockListedFrom = _listed;
        GpuEngine.RequestedKvFormat = _kvFormat;
    }

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    /// <summary>Every prompt chunk through a bounded path: tile 0 the per-row listed keys
    /// (amqe_block_rows_listed), else the union attention in tiles of that many rows.</summary>
    private static void Union(int tile)
    {
        GpuEngine.BlockListedFrom = tile == 0 ? 0 : -1;
        GpuEngine.BlockUnionFrom = tile == 0 ? -1 : 0;
        GpuEngine.BlockUnionTile = Math.Max(1, tile);
    }

    /// <summary>Every prompt chunk through the dense masked attention.</summary>
    private static void Dense()
    {
        GpuEngine.BlockListedFrom = -1;
        GpuEngine.BlockUnionFrom = -1;
    }

    [Theory]
    [InlineData(0)]
    [InlineData(16)]
    [InlineData(64)]
    public void The_Indexed_Scenarios_Hold_With_The_Union_Path(int tile)
    {
        if (!GpuAvailable())
        {
            return;
        }
        Union(tile);
        using (var t = new GpuIndexedAttentionTests(_out))
        {
            t.Prompts_And_Steps_Match_The_Managed_Path("qwen3");
        }
        Union(tile);
        using (var t = new GpuIndexedAttentionTests(_out))
        {
            t.Prompts_And_Steps_Match_The_Managed_Path("qwen3_5-gdn");
        }
        foreach (var (length, family) in new[] { (40, "qwen3"), (800, "qwen3"), (800, "qwen3_5-gdn") })
        {
            Union(tile);
            using var t = new GpuIndexedAttentionTests(_out);
            t.Each_Layer_Selects_And_Attends_As_The_Managed_Path(length, family);
        }
        Union(tile);
        using (var t = new GpuIndexedAttentionTests(_out))
        {
            t.Rewind_Across_A_Block_Boundary_Matches_A_Fresh_Sequence();
            t.Verify_And_Accept_Match_Steps();
            t.Slimmed_Sequence_Verifies_After_Rewind();
            t.A_Batch_And_A_Fork_Match_Their_Own_Sequences();
            t.A_Saved_Mark_Restores_The_Index();
        }
        foreach (var format in new[] { "f32", "fp16", "nvfp4" })
        {
            Union(tile);
            using var t = new GpuIndexedAttentionTests(_out);
            t.A_Budget_Covering_Everything_Equals_Dense_Attention_In_Each_Kv_Format(format);
        }
        if (tile != 0)
        {
            // Not for the listed path: its prompt logits match the dense mask's to 1.5e-6 (see
            // Short_Prompts_Match_The_Dense_Mask), but that difference flips a near tie in one
            // step's top k of this fixture (0.0015 at the third step, back to 1e-6 after).
            Union(tile);
            using var t = new GpuIndexedAttentionTests(_out);
            t.Nvfp4_Kv_Prompt_And_Steps_Read_The_Same_Rows();
        }
        Union(tile);
        using (var t = new GpuIndexedAttentionTests(_out))
        {
            t.Kv_Formats_Stay_Near_The_Managed_Path("fp16", 5e-3);
        }
    }

    /// <summary>A prompt of several chunks with a budget of 16 blocks: the union path against the
    /// managed path (logits through steps), and against the dense masked attention on the device
    /// (the same keys and softmax summed in another order), in f32, FP16 and NVFP4 KV.</summary>
    [Theory]
    [InlineData("qwen3_5-gdn", "f32", 0)]
    [InlineData("qwen3", "f32", 0)]
    [InlineData("qwen3_5-gdn", "fp16", 0)]
    [InlineData("qwen3_5-gdn", "nvfp4", 0)]
    [InlineData("qwen3_5-gdn", "f32", 16)]
    [InlineData("qwen3_5-gdn", "f32", 64)]
    [InlineData("qwen3", "f32", 64)]
    [InlineData("qwen3_5-gdn", "fp16", 64)]
    [InlineData("qwen3_5-gdn", "nvfp4", 64)]
    [InlineData("qwen3_5-gdn", "f32", 0, 1024)]
    [InlineData("qwen3_5-gdn", "fp16", 0, 1024)]
    [InlineData("qwen3_5-gdn", "nvfp4", 0, 1024)]
    public void Long_Prompts_Match_The_Managed_Path_And_The_Dense_Mask(string family, string format, int tile, int budget = 64)
    {
        if (!GpuAvailable())
        {
            return;
        }
        GpuEngine.RequestedKvFormat = format;
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(IndexedFixture.Encode(dir, budget: budget, family: family));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var prompt = IndexedFixture.Prompt(2600, family: family);   // a budget of 1,024 keys: several passes of the listed path

        float[][] Run(bool bounded)
        {
            if (bounded)
            {
                Union(tile);
            }
            else
            {
                Dense();
            }
            using var gpu = new DecodeSession(plan, store) { ExactGpuPrefill = true };
            Assert.Equal(format, gpu.DeviceEngine()!.KvFormat);
            var rows = new List<float[]> { gpu.Prefill(prompt).FirstRow().ToArray() };
            for (int step = 0; step < 9; step++)
            {
                rows.Add(gpu.Step(Sampler.ArgMax(rows[^1])).FirstRow().ToArray());
            }
            return rows.ToArray();
        }
        var union = Run(bounded: true);
        var dense = Run(bounded: false);
        double againstDense = 0;
        for (int i = 0; i < union.Length; i++)
        {
            againstDense = Math.Max(againstDense, IndexedFixture.Diff(union[i], dense[i]));
        }
        double againstManaged = double.NaN;
        if (format == "f32")
        {
            using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
            var b = cpu.Prefill(prompt).FirstRow().ToArray();
            againstManaged = IndexedFixture.Diff(union[0], b);
            for (int step = 0; step < 9; step++)
            {
                b = cpu.Step(Sampler.ArgMax(union[step])).FirstRow().ToArray();
                againstManaged = Math.Max(againstManaged, IndexedFixture.Diff(union[step + 1], b));
            }
        }
        _out.WriteLine($"{family}, {format} KV, tiles of {tile}, budget {budget}, 2,600 tokens: bounded path against the dense mask {againstDense:G3}, " +
                       $"against the managed path {againstManaged:G3}");
        Assert.True(againstDense <= 1e-4, $"against the dense mask: {againstDense:G4}");
        Assert.True(format != "f32" || againstManaged <= 1e-3, $"against the managed path: {againstManaged:G4}");
    }

    /// <summary>Short prompts with a budget of two blocks: each bounded path against the dense
    /// masked attention, prompt by prompt, in each KV format.</summary>
    [Theory]
    [InlineData("f32")]
    [InlineData("fp16")]
    [InlineData("nvfp4")]
    public void Short_Prompts_Match_The_Dense_Mask(string format)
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
        foreach (int tile in new[] { 0, 16 })
        {
            double worst = 0;
            int worstAt = 0;
            foreach (int length in new[] { 9, 12, 16, 20, 33, 47, 60, 61, 64, 100 })
            {
                var prompt = IndexedFixture.Prompt(length);
                float[] Logits(bool bounded)
                {
                    if (bounded)
                    {
                        Union(tile);
                    }
                    else
                    {
                        Dense();
                    }
                    using var gpu = new DecodeSession(plan, store) { ExactGpuPrefill = true };
                    return gpu.Prefill(prompt).FirstRow().ToArray();
                }
                double d = IndexedFixture.Diff(Logits(true), Logits(false));
                if (d > worst)
                {
                    worst = d;
                    worstAt = length;
                }
            }
            _out.WriteLine($"{format}, tile {tile}: bounded against the dense mask, worst {worst:G3} (prompt {worstAt})");
            Assert.True(worst <= 1e-4, $"{format}, tile {tile}: worst {worst:G4} at {worstAt}");
        }
    }

    /// <summary>The Qwen4-shaped fixture with heads of 32 (the NVFP4 cache's 16-byte key loads take
    /// heads of a multiple of 32), its text alone: the listed path against the dense mask in
    /// each KV format, and in f32 against the managed path, over a prompt that drops blocks.</summary>
    [Theory]
    [InlineData("f32")]
    [InlineData("fp16")]
    [InlineData("nvfp4")]
    public void Wide_Heads_Match_The_Dense_Mask(string format)
    {
        if (!GpuAvailable())
        {
            return;
        }
        GpuEngine.RequestedKvFormat = format;
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        string family = "qwen4_exp-vl-tiny";
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", family), containerDir, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        string? refusal = GpuEngine.Unsupported(plan);
        Assert.True(refusal is null, refusal);
        var (ids, _) = ArchZooTests.Golden(family);
        var prompt = Enumerable.Range(0, 700).Select(i => ids[(i * 7 + i / ids.Length) % ids.Length]).ToArray();
        float[][] Run(bool listed)
        {
            if (listed)
            {
                Union(0);
            }
            else
            {
                Dense();
            }
            using var gpu = new DecodeSession(plan, store) { ExactGpuPrefill = true };
            var rows = new List<float[]> { gpu.Prefill(prompt).FirstRow().ToArray() };
            for (int step = 0; step < 4; step++)
            {
                rows.Add(gpu.Step(Sampler.ArgMax(rows[^1])).FirstRow().ToArray());
            }
            return rows.ToArray();
        }
        var a = Run(listed: true);
        var d = Run(listed: false);
        double againstDense = 0;
        for (int i = 0; i < a.Length; i++)
        {
            againstDense = Math.Max(againstDense, IndexedFixture.Diff(a[i], d[i]));
        }
        double againstManaged = double.NaN;
        if (format == "f32")
        {
            using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
            againstManaged = IndexedFixture.Diff(a[0], cpu.Prefill(prompt).FirstRow().ToArray());
        }
        _out.WriteLine($"{family}, {format} KV, 700 tokens: listed against the dense mask {againstDense:G3}, against the managed path {againstManaged:G3}");
        Assert.True(againstDense <= 1e-4, $"against the dense mask: {againstDense:G4}");
        Assert.True(format != "f32" || againstManaged <= 1e-3, $"against the managed path: {againstManaged:G4}");
    }

    /// <summary>A mark after two chunks, a third chunk and steps, a rewind, and another chunk and
    /// steps: the same logits as a fresh managed sequence over the prefix and the new tokens.</summary>
    [Theory]
    [InlineData(0)]
    [InlineData(32)]
    public void A_Rewind_Between_Long_Chunks_Matches_A_Fresh_Sequence(int tile)
    {
        if (!GpuAvailable())
        {
            return;
        }
        Union(tile);
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(IndexedFixture.Encode(dir, budget: 64, family: "qwen3_5-gdn"));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        var engine = session.DeviceEngine()!;
        engine.ExactPrefill = true;
        var prefix = IndexedFixture.Prompt(1030, family: "qwen3_5-gdn");   // a mark inside a block
        var seq = engine.NewSequence();
        try
        {
            engine.Prefill(seq, prefix);
            engine.Mark(seq);
            engine.Prefill(seq, IndexedFixture.Prompt(600, salt: 1, family: "qwen3_5-gdn"));
            foreach (int t in IndexedFixture.Prompt(5, salt: 2, family: "qwen3_5-gdn"))
            {
                engine.Step(new[] { seq }, new[] { t });
            }
            engine.Rewind(seq);
            var continuation = IndexedFixture.Prompt(700, salt: 3, family: "qwen3_5-gdn");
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
            _out.WriteLine($"tile {tile}: rewind between long chunks: worst {worst:G3}");
            Assert.True(worst <= 1e-3, $"worst {worst:G4}");
        }
        finally
        {
            engine.Release(seq);
        }
    }
}
