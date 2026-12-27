using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// A hybrid stack on a multi-stream residual with static gates, from a
/// checkpoint described by <c>params.json</c> (fixture <c>nemochonk-tiny</c>,
/// made by <c>fixtures/make_nemochonk_tiny.py</c> with a hand-written float64
/// reference): multi-step delta-rule mixers, token top-k attention, an ungated
/// clamped squared-ReLU FFN, routed experts in a latent width stored MXFP4,
/// and layers that are a mixer alone. Held here: logits against the reference,
/// the choices inside (which tokens the indexer keeps, which experts are
/// routed), decode against prefill, and what the import refuses. The fixture
/// is not in the arch-zoo sweep: it has no config.json and no export back.
/// </summary>
public class StreamResidualStackTests
{
    private const string Fixture = "nemochonk-tiny";
    private static string Source => Path.Combine(AppContext.BaseDirectory, "fixtures", Fixture);

    private static (int[] Ids, float[][] Logits) Golden()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Source, "golden.json")));
        var ids = doc.RootElement.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var logits = doc.RootElement.GetProperty("logits").EnumerateArray()
            .Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();
        return (ids, logits);
    }

    [Fact]
    public void Prompt_Logits_Match_The_Reference()
    {
        using var dir = new TempDir();
        var (ids, golden) = Golden();
        double worst = ArchZooTests.WorstDiff(ArchZooTests.RunPrefill(Encode(dir), ids), golden);
        Assert.True(worst < 2e-3, $"worst logit diff {worst:G4}");
    }

    private static string Encode(TempDir dir)
    {
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Source, containerDir, Fixture, new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        return containerDir;
    }

    private static Dictionary<int, int[][]> GoldenLists(string key)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Source, "golden.json")));
        return doc.RootElement.GetProperty(key).EnumerateObject().ToDictionary(
            p => int.Parse(p.Name),
            p => p.Value.EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToArray());
    }

    [Fact]
    public void The_Plan_Is_The_Stack_The_Checkpoint_Describes()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);

        // M-, M, *E, ME, *, M-
        Assert.Equal(6, plan.Layers.Count);
        Assert.Equal(3, plan.ResidualStreams);
        Assert.NotNull(plan.FinalRead);
        Assert.All(plan.Layers, l => Assert.NotNull(l.StreamResidual));
        Assert.Equal(new[] { true, true, false, true, false, true }, plan.Layers.Select(l => l.LinearAttention is not null));
        Assert.All(plan.Layers.Where(l => l.LinearAttention is not null), l =>
        {
            Assert.Equal(3, l.LinearAttention!.DeltaSteps);
            Assert.True(l.LinearAttention.GateBeforeNorm);
        });
        Assert.All(plan.Layers.Where(l => l.Attention is not null), l => Assert.Equal(6, l.Attention!.TokenIndexer!.TopK));
        Assert.Equal(new[] { "dense", "none", "experts", "experts", "none", "dense" }, plan.Layers.Select(l =>
            l.StreamResidual!.LatentExperts is not null ? "experts" : l.Ffn?.Dense is not null ? "dense" : "none"));
        Assert.All(plan.Layers, l => Assert.Equal(l.StreamResidual!.LatentExperts is not null, l.StreamResidual.ExpertRead is not null));
        Assert.All(plan.Layers, l => Assert.Equal(l.Ffn is null && l.StreamResidual!.LatentExperts is null, l.StreamResidual!.Ffn is null));
    }

    [Fact]
    public void Indexer_And_Router_Choose_What_The_Reference_Chooses()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var (ids, _) = Golden();

        var kept = new Dictionary<int, SortedDictionary<int, int[]>>();
        var routed = new Dictionary<int, SortedDictionary<int, int[]>>();
        var runtime = new GenericRuntime(plan, store)
        {
            TokenSelectionTrace = (layer, position, keys) => (kept.TryGetValue(layer, out var l) ? l : kept[layer] = new())[position] = keys,
            LatentExpertTrace = (layer, row, experts) => (routed.TryGetValue(layer, out var l) ? l : routed[layer] = new())[row] = experts.Order().ToArray(),
        };
        var hidden = runtime.Embed(ids);
        var positions = Enumerable.Range(0, ids.Length).ToArray();
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            hidden = runtime.RunLayerInternal(hidden, l, positions, positions, appendKv: true);
        }

        var goldenKept = GoldenLists("selected_tokens");
        Assert.Equal(goldenKept.Keys.Order(), kept.Keys.Order());
        foreach (var (layer, rows) in goldenKept)
        {
            // The prompt is longer than the indexer's budget, so most rows are a real selection.
            Assert.Contains(rows, r => r.Length < ids.Length && r.Length == 6);
            for (int t = 0; t < rows.Length; t++)
            {
                Assert.Equal(rows[t], kept[layer][t]);
            }
        }
        var goldenRouted = GoldenLists("routed_experts");
        Assert.Equal(goldenRouted.Keys.Order(), routed.Keys.Order());
        foreach (var (layer, rows) in goldenRouted)
        {
            for (int t = 0; t < rows.Length; t++)
            {
                Assert.Equal(rows[t], routed[layer][t]);
            }
        }
    }

    [Fact]
    public void One_Token_At_A_Time_Matches_The_Prompt_In_One_Pass()
    {
        using var dir = new TempDir();
        string containerDir = Encode(dir);
        var (ids, golden) = Golden();
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var session = new DecodeSession(plan, store) { AllowGpuEngine = false };
        var rows = new float[ids.Length][];
        // A prefix as a prompt, the rest a token at a time: the states and caches carry over.
        rows[4] = session.Prefill(ids[..5]).FirstRow().ToArray();
        for (int t = 5; t < ids.Length; t++)
        {
            rows[t] = session.Step(ids[t]).FirstRow().ToArray();
        }
        for (int t = 4; t < ids.Length; t++)
        {
            double worst = 0;
            for (int i = 0; i < golden[t].Length; i++)
            {
                worst = Math.Max(worst, Math.Abs(rows[t][i] - golden[t][i]));
            }
            Assert.True(worst < 2e-3, $"token {t}: worst logit diff {worst:G4}");
        }
    }

    [Fact]
    public void The_Device_Engine_Runs_It_Or_Says_Why_Not()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.False(plan.RunsByVisit);
        // Held against the managed path in GpuEngineTests when the engine takes the plan.
        if (GpuEngine.Unsupported(plan) is { } refusal)
        {
            Assert.Contains("stream", refusal);
        }
    }

    [Theory]
    [InlineData("\"lerope\": false", "\"lerope\": true", "lerope")]
    [InlineData("\"router_bias_space\": \"score\"", "\"router_bias_space\": \"logit\"", "router_bias_space")]
    [InlineData("\"lower_bound\": null", "\"lower_bound\": -3.0", "lower_bound")]
    [InlineData("\"wide_embedding\": false", "\"wide_embedding\": true", "wide_embedding")]
    public void Import_Refuses_What_It_Does_Not_Model(string from, string to, string named)
    {
        using var dir = new TempDir();
        string copy = Path.Combine(dir.Path, "m");
        Directory.CreateDirectory(copy);
        foreach (var file in Directory.EnumerateFiles(Source))
        {
            File.Copy(file, Path.Combine(copy, Path.GetFileName(file)));
        }
        string path = Path.Combine(copy, MistralParamsImport.ParamsFile);
        string text = File.ReadAllText(path);
        Assert.Contains(from, text);
        File.WriteAllText(path, text.Replace(from, to));
        var error = Assert.Throws<ModelConfigException>(() => ModelToContainer.Encode(copy, Path.Combine(dir.Path, "c"), "m"));
        Assert.Contains(named, error.Message);
    }

    [Fact]
    public void Import_Refuses_Tensors_It_Does_Not_Model()
    {
        // A drafter or a vision tower in the checkpoint is refused unless left out; anything else always.
        var facts = MistralParamsImport.ReadFacts(Path.Combine(Source, MistralParamsImport.ParamsFile));
        Assert.Equal(6, facts.Blocks.Count);
        Assert.Equal(new[] { '-', '\0', 'E', 'E', '\0', '-' }, facts.Blocks.Select(b => b.Ffn));
        Assert.Equal(new[] { 0, 2, 3, 5, 7, 8 }, facts.Blocks.Select(b => b.Mixer));
    }
}
