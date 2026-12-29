using System.Text;
using System.Text.Json.Nodes;
using Amql.Inference.DynamicAdapters;

namespace Amql.Cli;

/// <summary>
/// A bake's samples saved to a file, so trainers can be compared on the same data
/// (docs/lora-exact-gradients-plan.md, stage 0). For development only: the server writes one only when started with
/// <c>--dynamic-keep-samples</c>, never by default, and the inference cluster runs without it. A file holds the
/// prefix's system prompt and tools exactly as clients sent them, and the model's replies to turns that were not a
/// client's. JSON lines: a header with the prefix and the promotion, then one candidate a line as the store writes them.
/// </summary>
public static class DynamicSampleFile
{
    public const string Kind = "amql-dynamic-samples";

    /// <summary>The largest file <see cref="Read"/> takes.</summary>
    public const long MaxBytes = 512L << 20;

    public static void Write(string path, DynamicSampled sampled)
    {
        var header = new JsonObject
        {
            ["kind"] = Kind,
            ["version"] = 1,
            ["prefix"] = sampled.Prefix.ToJson(),
            ["promotion"] = new JsonObject
            {
                ["baked"] = new JsonArray(sampled.Promotion.Baked.Select(b => (JsonNode?)JsonValue.Create(b)).ToArray()),
                ["seen_by_tool"] = new JsonObject(sampled.Promotion.SeenByTool.OrderBy(p => p.Key, StringComparer.Ordinal)
                    .Select(p => KeyValuePair.Create(p.Key, (JsonNode?)JsonValue.Create(p.Value)))),
                ["head_scenarios"] = new JsonArray(sampled.Promotion.HeadScenarios.Order(StringComparer.Ordinal)
                    .Select(h => (JsonNode?)JsonValue.Create(h)).ToArray()),
            },
            ["candidates"] = sampled.Candidates.Count,
        };
        string tmp = path + ".tmp";
        using (var w = new StreamWriter(tmp, false, new UTF8Encoding(false)))
        {
            w.WriteLine(header.ToJsonString());
            foreach (var c in sampled.Candidates)
            {
                w.WriteLine(c.ToJsonLine());
            }
        }
        File.Move(tmp, path, overwrite: true);
    }

    public static DynamicSampled Read(string path)
    {
        if (new FileInfo(path).Length > MaxBytes)
        {
            throw new FormatException($"{Path.GetFileName(path)} is over {MaxBytes >> 20} MiB");
        }
        using var r = new StreamReader(path, Encoding.UTF8);
        var header = JsonNode.Parse(r.ReadLine() ?? throw new FormatException($"{path} is empty")) as JsonObject;
        if (header?["kind"]?.GetValue<string>() != Kind)
        {
            throw new FormatException($"{path} is not a saved sample set (no \"kind\": \"{Kind}\" header)");
        }
        var prefix = DynamicPrefix.FromJson(header["prefix"] ?? throw new FormatException($"{path}: the header has no prefix"));
        // The hash names the prefix a version serves: it must be the one of this system prompt and these tools.
        if (ScenarioHash.Prefix(prefix.System, prefix.Tools).Hash != prefix.Hash)
        {
            throw new FormatException($"{Path.GetFileName(path)}: the prefix's hash is not the hash of its system prompt and tools");
        }
        var promotion = header["promotion"] as JsonObject ?? throw new FormatException($"{path}: the header has no promotion");
        static FormatException Bad() => new("the header's promotion holds an entry that is not text or a count");
        var baked = (promotion["baked"] as JsonArray ?? []).Select(n => n?.GetValue<string>() ?? throw Bad()).ToList();
        var seen = (promotion["seen_by_tool"] as JsonObject ?? []).ToDictionary(p => p.Key, p => p.Value?.GetValue<long>() ?? throw Bad(), StringComparer.Ordinal);
        var head = (promotion["head_scenarios"] as JsonArray ?? []).Select(n => n?.GetValue<string>() ?? throw Bad()).ToHashSet(StringComparer.Ordinal);
        var candidates = new List<DynamicCandidate>();
        int line = 1;
        while (r.ReadLine() is { } text)
        {
            line++;
            if (string.IsNullOrWhiteSpace(text))
            {
                continue;
            }
            candidates.Add(DynamicCandidate.Parse(text) ?? throw new FormatException($"{path}:{line} is not a candidate"));
        }
        int expected = header["candidates"]?.GetValue<int>() ?? throw new FormatException($"{path}: the header gives no candidate count");
        if (expected != candidates.Count)
        {
            throw new FormatException($"{path} holds {candidates.Count} candidates, its header says {expected}: cut short?");
        }
        return new DynamicSampled(prefix, candidates, new DynamicPromotion(baked, seen, head));
    }
}
