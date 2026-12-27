using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// A stack of doubly-stochastic stream sites round window-and-memory attention
/// and clamped routed experts, imported from the fixture <c>deepseek-v41-tiny</c>.
/// Its golden is the released inference code itself, run on the CPU over random
/// weights (<c>fixtures/make_deepseek_v41_tiny.py</c>). The model rounds its
/// activations to FP8 and FP4, so a last-bit difference can move a value a whole
/// grid step: the same choices and a small median are what agreement looks like,
/// and the worst logit is looser than for a model without that rounding.
/// </summary>
public class WindowMemoryStackTests
{
    internal const string Fixture = "deepseek-v41-tiny";
    internal static string Source => Path.Combine(AppContext.BaseDirectory, "fixtures", Fixture);
    private static readonly ArchMapper.EncodeOptions TextOnly = new() { IncludeVision = false, IncludeMtp = false };

    internal static string Encode(TempDir dir, string? source = null)
    {
        string target = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(source ?? Source, target, Fixture, TextOnly);
        return target;
    }

    internal static JsonElement Golden()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Source, "golden.json")));
        return doc.RootElement.Clone();
    }

    internal static int[] Ids() => Ints(Golden().GetProperty("ids"));
    private static int[] Ints(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    internal static float[][] GoldenLogits() => Golden().GetProperty("logits").EnumerateArray()
        .Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();

    private static float[][] Rows(Tensor2D x) => Enumerable.Range(0, x.Rows).Select(r => x.Row(r).ToArray()).ToArray();

    internal static (double Median, double Worst) Differences(float[][] a, float[][] b)
    {
        Assert.Equal(a.Length, b.Length);
        var all = a.Zip(b).SelectMany(p => p.First.Zip(p.Second, (x, y) => Math.Abs((double)x - y))).Order().ToArray();
        Assert.All(all, v => Assert.True(double.IsFinite(v)));
        return (all[all.Length / 2], all[^1]);
    }

    [Fact]
    public void Prompt_Logits_And_Choices_Match_The_Released_Code()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var selected = new SortedDictionary<int, List<int[]>>();
        var routed = new SortedDictionary<int, List<int[]>>();
        void Into(SortedDictionary<int, List<int[]>> to, int layer, int row, int[] values)
        {
            var list = to.TryGetValue(layer, out var l) ? l : to[layer] = [];
            Assert.Equal(row, list.Count);
            list.Add(values.Order().ToArray());
        }
        using var session = new DecodeSession(plan, store) { AllowGpuEngine = false };
        session.Runtime.MemorySelectionTrace = (layer, row, entries) => Into(selected, layer, row, entries);
        session.Runtime.ClampedExpertTrace = (layer, row, experts) => Into(routed, layer, row, experts);
        var logits = Rows(session.PrefillLogits(Ids()));
        var golden = Golden();
        foreach (var (name, found) in new[] { ("selected", selected), ("routed", routed) })
        {
            var want = golden.GetProperty(name).EnumerateObject().ToDictionary(p => int.Parse(p.Name), p => p.Value.EnumerateArray().Select(Ints).ToArray());
            Assert.Equal(want.Keys.Order(), found.Keys);
            foreach (var (layer, rows) in want)
            {
                Assert.Equal(rows, found[layer]);
            }
        }
        var (median, worst) = Differences(logits, GoldenLogits());
        Assert.True(median < 1e-3 && worst < 7.5e-3, $"logits differ by {median:G3} (median), {worst:G3} (worst)");
    }

    [Theory]
    [InlineData(1)]
    [InlineData(17)]
    [InlineData(32)]
    public void Steps_After_A_Prompt_Match_One_Pass(int prompt)
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var ids = Ids();
        using var whole = new DecodeSession(plan, store) { AllowGpuEngine = false };
        var expected = Rows(whole.PrefillLogits(ids));
        using var session = new DecodeSession(plan, store) { AllowGpuEngine = false };
        for (int round = 0; round < 2; round++)
        {
            var rows = Rows(session.PrefillLogits(ids[..prompt])).ToList();
            rows.AddRange(ids[prompt..].Select(id => session.Step(id).Row(0).ToArray()));
            var (median, worst) = Differences(rows.ToArray(), expected);
            Assert.True(median < 1e-3 && worst < 5e-2, $"prompt {prompt}: {median:G3} (median), {worst:G3} (worst)");
            session.Reset();
        }
    }

    [Fact]
    public void The_Import_Computes_The_Hash_The_Released_Code_Computes()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var golden = Golden();
        var (classes, count) = NgramTokenClasses.FromTokenizer(Path.Combine(Source, "tokenizer.json"));
        Assert.Equal(golden.GetProperty("class_count").GetInt32(), count);
        Assert.Equal(Ints(golden.GetProperty("token_classes")), classes);
        var layers = plan.Layers.Select(l => l.StreamMix!.Ngram).OfType<NgramEmbeddingOp>().ToArray();
        Assert.Equal(2, layers.Length);
        var ids = Ids();
        for (int i = 0; i < layers.Length; i++)
        {
            var op = layers[i];
            Assert.Equal(golden.GetProperty("hash_multipliers")[i].EnumerateArray().Select(v => v.GetInt64()), op.Surface.Multipliers![i]);
            Assert.NotNull(op.InputQuant);
            var layout = NgramHashing.For(op.Surface, i);
            Assert.Equal(golden.GetProperty("hash_moduli")[i].EnumerateArray().SelectMany(v => v.EnumerateArray()).Select(v => v.GetInt64()), layout.HeadVocabSizes);
            var history = Enumerable.Repeat(op.Surface.EosTokenId, op.Surface.NgramSize - 1).Concat(ids.Select(t => classes[t])).ToArray();
            for (int t = 0; t < ids.Length; t++)
            {
                var rows = new long[op.Surface.NgramHeads];
                int at = op.Surface.NgramSize - 1 + t;
                NgramHashing.Rows(layout, op.Surface, history.AsSpan(0, at), history[at], rows);
                Assert.Equal(golden.GetProperty("hashed_rows")[i][t].EnumerateArray().Select(v => v.GetInt64()), rows);
            }
        }
    }

    /// <summary>A table too large for its scales to be held whole reads each row's with the row: the same values.</summary>
    [Fact]
    public void Table_Rows_Read_With_Their_Own_Scales_Are_The_Same()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        long limit = OperandStore.ScaleGridLimit;
        float[] Read()
        {
            using var store = container.CreateOperandStore();
            var op = Planner.Plan(container, "target", store).Layers.Select(l => l.StreamMix!.Ngram).OfType<NgramEmbeddingOp>().First();
            var rows = Enumerable.Range(0, 100).Select(i => (long)i * 7 % op.Surface.VocabSizeBase).ToArray();
            var values = new float[rows.Length * op.RowWidth];
            store.ReadRowsWidened(op.Shards[0], rows, values);
            Assert.Throws<ContainerException>(() => store.ReadRowsWidened(op.Shards[0], [long.MaxValue / 4096], values));
            return values;
        }
        try
        {
            var whole = Read();
            OperandStore.ScaleGridLimit = 0;
            Assert.Equal(whole, Read());
            Assert.Contains(whole, v => v != 0);
        }
        finally
        {
            OperandStore.ScaleGridLimit = limit;
        }
    }

    [Theory]
    // (seed, bound) -> numpy.random.default_rng(seed).integers(0, bound, 4), doubled and one added
    [InlineData(10007UL, new[] { 76632096046245, 4839876093313, 35959672319349, 73987337458391 })]
    [InlineData(140098UL, new[] { 67716810739261, 51510806800915, 30921347202721, 82619226485591 })]
    public void The_Generator_Is_Numpys(ulong seed, long[] expected)
    {
        long bound = long.MaxValue / 99092 / 2;
        var rng = new NumpyGenerator(seed);
        Assert.Equal(expected, Enumerable.Range(0, 4).Select(_ => rng.Integer(bound) * 2 + 1));
    }

    [Fact]
    public void Activations_Round_To_Nearest_Even()
    {
        float[] x = [0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5f, -0.75f, -5f, 6f];
        Assert.Equal([0f, 1f, 1f, 2f, 2f, 4f, 4f, -1f, -4f, 6f], x.Select(ActivationQuant.E2M1));
        // The largest subnormal is 7/512; halfway from it to the smallest normal, 8/512, goes to the even code.
        Assert.Equal([8f / 512, 7f / 512, -8f / 512, 448f, 16f], new[] { 7.5f / 512, 7.4f / 512, -7.6f / 512, 440f, 16.9f }.Select(ActivationQuant.E4M3));
        // One block a scale: 7 needs 2 (7 / 6, up to a power of two), so 1 is a half and stays, 0.4 becomes 0.
        var row = new float[32];
        (row[0], row[1], row[2]) = (7f, 1f, 0.4f);
        ActivationQuant.Round(row, 32, BlockQuantSpec.Fp4Pow2());
        Assert.Equal([8f, 1f, 0f], row[..3]);
    }

    [Fact]
    public void The_Newest_Block_Is_Always_A_Candidate()
    {
        float[] scores = [5, 0, 0, 4, 9, 0, 1, 1, 0];
        Assert.Equal([2, 4], IndexScoreKernel.BestBlocks(scores, 2, 2));
        Assert.Equal([0, 2, 4], IndexScoreKernel.BestBlocks(scores, 3, 2));
        Assert.Equal([0, 3, 4], IndexScoreKernel.TopK(scores, 9, 3, null));
        Assert.Equal([0, 6], IndexScoreKernel.TopK(scores, 7, 2, [true, true, false, false, false, false, true, true]));
    }

    // ── what the import refuses ──────────────────────────────────────────────

    private static string Edited(TempDir dir, Action<JsonNode> edit)
    {
        string copy = Path.Combine(dir.Path, "source");
        Directory.CreateDirectory(copy);
        foreach (string file in Directory.GetFiles(Source))
        {
            File.Copy(file, Path.Combine(copy, Path.GetFileName(file)));
        }
        string path = Path.Combine(copy, "config.json");
        var config = JsonNode.Parse(File.ReadAllText(path))!;
        edit(config);
        File.WriteAllText(path, config.ToJsonString());
        return copy;
    }

    [Theory]
    [InlineData("scoring_func", "\"sigmoid\"")]
    [InlineData("hidden_act", "\"gelu\"")]
    [InlineData("topk_method", "\"greedy\"")]
    [InlineData("norm_topk_prob", "false")]
    [InlineData("num_key_value_heads", "2")]
    [InlineData("n_shared_experts", "2")]
    [InlineData("tie_word_embeddings", "true")]
    [InlineData("swiglu_limit", "0")]
    [InlineData("engram_compressed_vocab_size", "265")]
    [InlineData("hidden_size", "96")]
    [InlineData("index_source_layer_ids", "[3]")]
    public void A_Config_The_Import_Does_Not_Model_Is_Refused(string key, string value)
    {
        using var dir = new TempDir();
        string source = Edited(dir, c => c["text_config"]![key] = JsonNode.Parse(value));
        var error = Assert.Throws<ModelConfigException>(() => Encode(dir, source));
        Assert.Contains(key switch
        {
            "engram_compressed_vocab_size" => "266 classes",
            "hidden_size" => "expected BF16",
            "index_source_layer_ids" => "layer 1 reads a memory",
            _ => key,
        }, error.Message);
    }

    [Theory]
    [InlineData("expert_dtype", "\"fp8\"")]
    [InlineData("activation_scheme", "\"static\"")]
    [InlineData("weight_block_size", "[16, 16]")]
    public void A_Quantisation_The_Import_Does_Not_Model_Is_Refused(string key, string value)
    {
        using var dir = new TempDir();
        string source = Edited(dir, c => c["quantization_config"]![key] = JsonNode.Parse(value));
        Assert.Contains(key, Assert.Throws<ModelConfigException>(() => Encode(dir, source)).Message);
    }

    [Fact]
    public void Parts_That_Do_Not_Run_Are_Refused_Unless_Left_Out()
    {
        using var dir = new TempDir();
        var error = Assert.Throws<ModelConfigException>(() => ModelToContainer.Encode(Source, Path.Combine(dir.Path, "c"), Fixture));
        Assert.Contains("--no-vision", error.Message);
        Assert.Contains("--no-mtp", error.Message);
    }

    [Fact]
    public void Layers_Run_In_Order_Over_The_Tokens_That_Follow()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var runtime = new GenericRuntime(Planner.Plan(container, "target", store), store);
        var x = runtime.Embed([1, 2]);
        Assert.Throws<UnsupportedOperatorException>(() => runtime.RunLayerInternal(x, 0, [5, 6], [5, 6], appendKv: true));
        x = runtime.RunLayerInternal(x, 0, [0, 1], [0, 1], appendKv: true);
        Assert.Throws<UnsupportedOperatorException>(() => runtime.RunLayerInternal(x, 2, [0, 1], [0, 1], appendKv: true));
    }
}
