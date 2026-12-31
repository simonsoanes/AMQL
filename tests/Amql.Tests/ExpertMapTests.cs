using System.Text.Json;
using Amql.Inference;
using Amql.Server;

namespace Amql.Tests;

/// <summary>Expert hints (docs/expert-hints.md): the map, what concepts compose to, and the request's field. No device.</summary>
public sealed class ExpertMapTests
{
    private static ExpertMap Map(float strength = 1) => new(2, 3, strength, false,
        [new("mathematics", "subject"), new("python", "code"), new("rust", "code")],
        [1, -1, 0, 2, 0, -2, /* python */ 0, 1, -1, 0, 0, 0, /* rust */ 1, 0, -1, 0, 0, 0],
        new Dictionary<string, string> { ["maths"] = "mathematics", ["coding"] = "programming", ["gone"] = "nowhere" },
        new Dictionary<string, List<string>> { ["programming"] = ["python", "rust", "cobol"] });

    private static ExpertHint? Hint(ExpertMap map, params (string, float)[] weights) => map.Compose(weights.Select(w => KeyValuePair.Create(w.Item1, w.Item2)));

    [Fact]
    public void Concepts_add_up_by_weight_and_the_strength()
    {
        var hint = Hint(Map(0.5f), ("mathematics", 1), ("python", 0.5f))!;
        Assert.Equal([0.5f, -0.25f, -0.25f], hint.ByLayer[0]!);
        Assert.Equal([1f, 0f, -1f], hint.ByLayer[1]!);
        Assert.False(hint.Weighs);
    }

    [Fact]
    public void An_alias_a_group_and_any_case_name_the_same_concepts()
    {
        var map = Map();
        Assert.Equal(Hint(map, ("mathematics", 1))!.Key, Hint(map, ("MATHS", 1))!.Key);
        Assert.Equal([0.5f, 0.5f, -1f], Hint(map, ("programming", 1))!.ByLayer[0]!);   // its members evenly; cobol is not in the map
        Assert.Equal(Hint(map, ("programming", 1))!.Key, Hint(map, ("coding", 1))!.Key);
        Assert.False(map.Knows("gone"));
    }

    [Fact]
    public void Nothing_known_or_nothing_left_is_no_hint_and_values_are_held()
    {
        var map = Map();
        Assert.Null(Hint(map, ("astrology", 1)));
        Assert.Null(Hint(map, ("mathematics", 0)));
        Assert.Null(Hint(map, ("mathematics", 1), ("maths", -1)));
        Assert.Null(Hint(map, ("mathematics", float.NaN)));
        var most = Hint(map, ("mathematics", 50))!;
        Assert.Equal(ExpertMap.MostValue, most.ByLayer[1]![0]);
        Assert.Equal(Hint(map, ("mathematics", 2))!.Key, most.Key);
    }

    [Fact]
    public void Order_does_not_change_the_key()
    {
        var map = Map();
        Assert.Equal(Hint(map, ("python", 0.5f), ("mathematics", 1))!.Key, Hint(map, ("mathematics", 1), ("python", 0.5f))!.Key);
    }

    [Fact]
    public void Values_lean_to_the_experts_a_concept_uses_more_and_move_nothing_else()
    {
        var values = ExpertMap.ValuesOf([[0.9, 0.1, 0.5], [0.1, 0.9, 0.5]], 1, 3);
        Assert.True(values[0] > 0.5 && values[1] < -0.5 && Math.Abs(values[2]) < 0.2);
        Assert.Equal(0, values[..3].Sum(), 4);
        Assert.Equal(0, values[3..].Sum(), 4);
        Assert.All(values, v => Assert.InRange(v, -2 * ExpertMap.MostValue, 2 * ExpertMap.MostValue));
    }

    [Fact]
    public void A_map_is_kept_in_the_container()
    {
        string container = Directory.CreateTempSubdirectory("amql-expert-map-").FullName;
        try
        {
            Assert.Null(ExpertMap.Of(container));
            Map(0.25f).Save(ExpertMap.FolderOf(container));
            var read = ExpertMap.Of(container)!;
            Assert.Equal((2, 3, 0.25f, 3), (read.Layers, read.Experts, read.Strength, read.Concepts.Count));
            Assert.Equal(Hint(Map(0.25f), ("coding", 1), ("maths", 0.5f))!.ByLayer, Hint(read, ("coding", 1), ("maths", 0.5f))!.ByLayer);
            File.WriteAllBytes(Path.Combine(ExpertMap.FolderOf(container), "map.bin"), new byte[4]);
            Assert.Throws<InvalidDataException>(() => ExpertMap.Of(container));
        }
        finally
        {
            Directory.Delete(container, true);
        }
    }

    private static ExpertHintRequest? Read(string json)
    {
        using var doc = JsonDocument.Parse(json);
        return ExpertHintRequest.Read(doc.RootElement);
    }

    [Fact]
    public void A_request_names_concepts_with_weights_or_as_a_list()
    {
        Assert.Null(Read("""{"model":"m"}"""));
        Assert.Null(Read("""{"amql":{"lora":"x"}}"""));
        Assert.Null(Read("""{"amql":{"experts":null}}"""));
        Assert.Null(Read("""{"amql":{"experts":{}}}"""));
        Assert.Equal([KeyValuePair.Create("maths", 1f), KeyValuePair.Create("history", -0.5f)], Read("""{"amql":{"experts":{"maths":1,"history":-0.5}}}""")!.Weights);
        Assert.Equal([KeyValuePair.Create("maths", 1f)], Read("""{"amql":{"experts":["maths"]}}""")!.Weights);
        Assert.Equal(2f, Read("""{"amql":{"experts":{"maths":99}}}""")!.Weights[0].Value);
        foreach (string bad in new[] { "\"maths\"", "3", "[1]", "[\"\"]", """{"maths":"lots"}""" })
        {
            Assert.Equal(400, Assert.Throws<ApiException>(() => Read("{\"amql\":{\"experts\":" + bad + "}}")).Status);
        }
    }
}
