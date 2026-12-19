using System.Text;
using System.Text.Json.Nodes;
using Amql.Inference.DynamicAdapters;
using Xunit;

namespace Amql.Tests;

public sealed class DynamicAdapterStoreTests
{
    private const string Tools = """
        [
          {"type":"function","function":{"name":"get_weather","description":"Weather for a city.",
            "parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}},
          {"type":"function","function":{"name":"search","description":"Search the web.",
            "parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}
        ]
        """;

    private static JsonArray ToolsArray(string json = Tools) => (JsonArray)JsonNode.Parse(json)!;

    private static DynamicPrefix MakePrefix(string system = "You are a helpful assistant.") =>
        ScenarioHash.Prefix(system, ToolsArray());

    private static DynamicCandidate MakeCandidate(DynamicPrefix prefix, int i, DateTime at, string tool = "get_weather", string pad = "")
    {
        var args = new JsonObject { ["city"] = $"City {i}", ["days"] = i };
        var (hash, label) = ScenarioHash.Scenario(prefix.Hash, [(tool, args)]);
        return new DynamicCandidate(
            at,
            hash,
            label,
            new JsonArray(new JsonObject { ["role"] = "user", ["content"] = $"Weather {i}? {pad}" }),
            $"reply {i}",
            [i, i + 1],
            new JsonArray(new JsonObject { ["name"] = tool, ["arguments"] = args.DeepClone() }),
            10 + i,
            2);
    }

    private static long DiskSegmentBytes(string root) =>
        Directory.EnumerateFiles(Path.Combine(root, DynamicAdapterStore.CandidatesFolder), "*.jsonl", SearchOption.AllDirectories)
            .Sum(f => new FileInfo(f).Length);

    // ---- hashing ------------------------------------------------------------------------------------------

    [Fact]
    public void PrefixHash_IgnoresPresentationDifferences()
    {
        var a = ScenarioHash.Prefix("Line one\nLine two", ToolsArray());
        var reordered = ToolsArray("""
            [{"function":{"parameters":{"properties":{"q":{"type":"string"}},"type":"object"},"description":"Search the web.","name":"search"},"type":"function"},
             {"type":"function","function":{"name":"get_weather","description":"Weather for a city.","parameters":{"required":["city"],"type":"object","properties":{"days":{"type":"integer"},"city":{"type":"string"}}}}}]
            """);
        var b = ScenarioHash.Prefix("\r\n\r\nLine one  \t\r\nLine two\r\n\r\n", reordered);
        Assert.Equal(a.Hash, b.Hash);
        Assert.Equal(24, a.Hash.Length);
        Assert.Equal(["get_weather", "search"], b.ToolNames);
        Assert.Equal("Line one\nLine two", b.System);

        // The bare form of a tool is the same tool.
        var bare = ToolsArray("""
            [{"name":"search","description":"Search the web.","parameters":{"type":"object","properties":{"q":{"type":"string"}}}},
             {"type":"function","function":{"name":"get_weather","description":"Weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}]
            """);
        Assert.Equal(a.Hash, ScenarioHash.Prefix("Line one\nLine two", bare).Hash);
    }

    [Fact]
    public void PrefixHash_ChangesWithWordingSchemaOrToolSet()
    {
        var a = ScenarioHash.Prefix("Line one\nLine two", ToolsArray());
        Assert.NotEqual(a.Hash, ScenarioHash.Prefix("Line one\nLine 2", ToolsArray()).Hash);

        var schema = ToolsArray();
        schema[1]!["function"]!["parameters"]!["properties"]!["q"]!["type"] = "number";
        Assert.NotEqual(a.Hash, ScenarioHash.Prefix("Line one\nLine two", schema).Hash);

        var added = ToolsArray();
        added.Add(JsonNode.Parse("""{"type":"function","function":{"name":"clock","parameters":{}}}"""));
        Assert.NotEqual(a.Hash, ScenarioHash.Prefix("Line one\nLine two", added).Hash);
    }

    [Fact]
    public void CanonicalJson_SortsKeysRecursively()
    {
        Assert.Equal("""{"a":[{"x":1,"y":2}],"b":null,"c":true}""",
            ScenarioHash.CanonicalJson(JsonNode.Parse("""{ "c": true, "b": null, "a": [ { "y": 2, "x": 1 } ] }""")));
        Assert.Equal("null", ScenarioHash.CanonicalJson(null));
    }

    [Theory]
    [InlineData("""{"city":"Paris","days":3,"tags":["a","b"]}""", "{city:string,days:number,tags:[string]}")]
    [InlineData("""{"z":{"b":false,"a":null},"a":[1,"x",2,{"k":[]}]}""", "{a:[number|string|{k:[]}],z:{a:null,b:boolean}}")]
    [InlineData("[]", "[]")]
    [InlineData("\"s\"", "string")]
    [InlineData("{}", "{}")]
    public void ArgumentShape_DescribesStructure(string json, string shape) =>
        Assert.Equal(shape, ScenarioHash.ArgumentShape(JsonNode.Parse(json)));

    [Fact]
    public void ScenarioHash_IgnoresValuesNotNames()
    {
        string p = MakePrefix().Hash;
        var a = ScenarioHash.Scenario(p, [("get_weather", JsonNode.Parse("""{"city":"Paris","days":3}"""))]);
        var b = ScenarioHash.Scenario(p, [("get_weather", JsonNode.Parse("""{"days":9,"city":"Oslo"}"""))]);
        var c = ScenarioHash.Scenario(p, [("get_weather", JsonNode.Parse("""{"town":"Paris","days":3}"""))]);
        var d = ScenarioHash.Scenario(p, [("get_weather", JsonNode.Parse("""{"city":"Paris","days":"3"}"""))]);
        var e = ScenarioHash.Scenario(p, [("search", JsonNode.Parse("""{"city":"Paris","days":3}"""))]);
        var none = ScenarioHash.Scenario(p, []);
        Assert.Equal(a, b);
        Assert.Equal("get_weather{city:string,days:number}", a.Label);
        Assert.NotEqual(a.Hash, c.Hash);
        Assert.NotEqual(a.Hash, d.Hash);
        Assert.NotEqual(a.Hash, e.Hash);
        Assert.Equal("(reply)", none.Label);
        var two = ScenarioHash.Scenario(p, [("search", JsonNode.Parse("""{"q":"x"}""")), ("get_weather", JsonNode.Parse("""{"city":"x"}"""))]);
        Assert.Equal("search{q:string} + get_weather{city:string}", two.Label);
        Assert.NotEqual(a.Hash, ScenarioHash.Scenario(MakePrefix("Other").Hash, [("get_weather", JsonNode.Parse("""{"city":"Paris","days":3}"""))]).Hash);
    }

    // ---- candidates ---------------------------------------------------------------------------------------

    [Fact]
    public void RecordAndRead_RoundTrips()
    {
        using var tmp = new TempDir();
        var prefix = MakePrefix("Réponds en français. 日本語も");
        var at = new DateTime(2026, 12, 19, 10, 0, 0, DateTimeKind.Utc);
        var c = MakeCandidate(prefix, 1, at) with
        {
            Reply = "Il fait beau à Paris — 晴れ",
            Extra = new JsonObject { ["source"] = "test" },
        };
        using (var store = new DynamicAdapterStore(tmp.Path))
        {
            store.Record(prefix, c);
            var read = store.Read(prefix.Hash).Single();
            Assert.Equal(at, read.At);
            Assert.Equal(c.Scenario, read.Scenario);
            Assert.Equal(c.Label, read.Label);
            Assert.Equal(c.Reply, read.Reply);
            Assert.Equal([1, 2], read.ReplyTokens!);
            Assert.Equal("get_weather", read.Calls![0]!["name"]!.GetValue<string>());
            Assert.Equal("City 1", read.Calls[0]!["arguments"]!["city"]!.GetValue<string>());
            Assert.Equal(11, read.PromptTokens);
            Assert.Equal(2, read.CompletionTokens);
            Assert.Equal("test", read.Extra!["source"]!.GetValue<string>());
            Assert.Equal("Weather 1? ", read.Messages[0]!["content"]!.GetValue<string>());
            Assert.Equal(prefix.Hash, store.ReadPrefix(prefix.Hash)!.Hash);
            Assert.Equal(prefix.System, store.ReadPrefix(prefix.Hash)!.System);
            Assert.Equal([prefix.Hash], store.Prefixes());
            var info = Assert.Single(store.Scenarios(prefix.Hash));
            Assert.Equal(1, info.Seen);
            Assert.Equal(1, info.Stored);
            Assert.Equal(c.Label, info.Label);
        }
        string file = Directory.EnumerateFiles(tmp.Path, "*.jsonl", SearchOption.AllDirectories).Single();
        string text = File.ReadAllText(file, Encoding.UTF8);
        Assert.Contains("à Paris — 晴れ", text);
        Assert.EndsWith("\n", text);
        Assert.Single(text.TrimEnd('\n').Split('\n'));
    }

    [Fact]
    public void SecondInstance_ReadsWhileFirstWrites_AndSkipsTruncatedLine()
    {
        using var tmp = new TempDir();
        var prefix = MakePrefix();
        var t0 = new DateTime(2026, 12, 19, 0, 0, 0, DateTimeKind.Utc);
        using var writer = new DynamicAdapterStore(tmp.Path);
        for (int i = 0; i < 5; i++)
        {
            writer.Record(prefix, MakeCandidate(prefix, i, t0.AddSeconds(i)));
        }
        Assert.Equal(5, DynamicAdapterStore.ReadFrom(tmp.Path, prefix.Hash).Count());
        using (var reader = new DynamicAdapterStore(tmp.Path))
        {
            Assert.Equal(Enumerable.Range(0, 5).Select(i => $"reply {i}"), reader.Read(prefix.Hash).Select(c => c.Reply));
            var info = Assert.Single(reader.Scenarios(prefix.Hash));
            Assert.Equal(5, info.Stored);
        }
        writer.Record(prefix, MakeCandidate(prefix, 5, t0.AddSeconds(5)));
        Assert.Equal(6, DynamicAdapterStore.ReadFrom(tmp.Path, prefix.Hash).Count());

        // A half-written line (another process stopped mid-write) is skipped.
        string scenario = MakeCandidate(prefix, 0, t0).Scenario;
        string partial = Path.Combine(tmp.Path, DynamicAdapterStore.CandidatesFolder, prefix.Hash, scenario, "29991231235959999-0000.jsonl");
        string full = MakeCandidate(prefix, 99, t0).ToJsonLine();
        File.WriteAllText(partial, full + "\n" + full[..(full.Length / 2)]);
        var all = DynamicAdapterStore.ReadFrom(tmp.Path, prefix.Hash, scenario).ToList();
        Assert.Equal(7, all.Count);
        Assert.Equal("reply 99", all[^1].Reply);
        Assert.Null(DynamicCandidate.Parse(full[..(full.Length / 2)]));
        Assert.Null(DynamicCandidate.Parse("   "));
    }

    [Fact]
    public void PerScenarioCap_KeepsNewest_AndSeenCountsAll()
    {
        using var tmp = new TempDir();
        var limits = new DynamicAdapterLimits { MaxPerScenario = 8, TrimEveryBytes = 1L << 30 };
        var prefix = MakePrefix();
        var t0 = new DateTime(2026, 12, 19, 0, 0, 0, DateTimeKind.Utc);
        using var store = new DynamicAdapterStore(tmp.Path, limits);
        for (int i = 0; i < 80; i++)
        {
            store.Record(prefix, MakeCandidate(prefix, i, t0.AddSeconds(i)));
            var info = Assert.Single(store.Scenarios(prefix.Hash));
            Assert.True(info.Stored <= limits.MaxPerScenario + limits.SegmentLines, $"stored {info.Stored} after {i + 1}");
            Assert.Equal(i + 1, info.Seen);
        }
        var replies = store.Read(prefix.Hash).Select(c => c.Reply).ToList();
        Assert.Equal("reply 79", replies[^1]);
        Assert.Equal(Enumerable.Range(80 - replies.Count, replies.Count).Select(i => $"reply {i}"), replies);
        Assert.Equal(DiskSegmentBytes(tmp.Path), store.CandidateBytes);
    }

    [Fact]
    public void ByteCap_HoldsUnderContinuousRecording()
    {
        using var tmp = new TempDir();
        var limits = new DynamicAdapterLimits
        {
            MaxCandidateBytes = 64 << 10,
            SegmentBytes = 4 << 10,
            TrimEveryBytes = 16 << 10,
            MaxPerScenario = 64,
        };
        string pad = new('x', 300);
        var t0 = new DateTime(2026, 12, 19, 0, 0, 0, DateTimeKind.Utc);
        var prefixes = Enumerable.Range(0, 3).Select(i => MakePrefix($"System {i}")).ToList();
        string[] tools = ["get_weather", "search", "lookup", "clock"];
        long maxLine = 0;
        using var store = new DynamicAdapterStore(tmp.Path, limits);
        int n = 0;
        for (int batch = 0; batch < 60; batch++)
        {
            for (int k = 0; k < 10; k++, n++)
            {
                var p = prefixes[n % prefixes.Count];
                var c = MakeCandidate(p, n, t0.AddSeconds(n), tools[(n / 3) % tools.Length], pad);
                maxLine = Math.Max(maxLine, Encoding.UTF8.GetByteCount(c.ToJsonLine()) + 1);
                store.Record(p, c);
            }
            long disk = DiskSegmentBytes(tmp.Path);
            Assert.Equal(disk, store.CandidateBytes);
            int scenarios = prefixes.Sum(p => store.Scenarios(p.Hash).Count);
            long allowance = scenarios * (limits.SegmentBytes + maxLine);
            Assert.True(disk <= limits.MaxCandidateBytes + allowance, $"disk {disk} after batch {batch}");
            Assert.True(disk <= limits.MaxCandidateBytes, $"disk {disk} over the cap after batch {batch}");
        }
        // Seen survives the trimming of the segments.
        Assert.Equal(n, prefixes.Sum(p => store.Scenarios(p.Hash).Sum(s => s.Seen)));
        // The newest candidate is still there.
        var last = prefixes[(n - 1) % prefixes.Count];
        Assert.Contains(store.Read(last.Hash), c => c.Reply == $"reply {n - 1}");
    }

    [Fact]
    public void ScenarioCap_EvictsLeastRecentlySeen()
    {
        using var tmp = new TempDir();
        var limits = new DynamicAdapterLimits { MaxScenariosPerPrefix = 2 };
        var prefix = MakePrefix();
        var t0 = new DateTime(2026, 12, 19, 0, 0, 0, DateTimeKind.Utc);
        using var store = new DynamicAdapterStore(tmp.Path, limits);
        var a = MakeCandidate(prefix, 0, t0, "get_weather");
        var b = MakeCandidate(prefix, 1, t0.AddSeconds(1), "search");
        store.Record(prefix, a);
        store.Record(prefix, b);
        store.Record(prefix, MakeCandidate(prefix, 2, t0.AddSeconds(2), "get_weather")); // a is seen again
        var c = MakeCandidate(prefix, 3, t0.AddSeconds(3), "clock");
        store.Record(prefix, c);
        var hashes = store.Scenarios(prefix.Hash).Select(s => s.Hash).ToHashSet();
        Assert.Equal(new HashSet<string> { a.Scenario, c.Scenario }, hashes);
        Assert.False(Directory.Exists(Path.Combine(tmp.Path, DynamicAdapterStore.CandidatesFolder, prefix.Hash, b.Scenario)));
    }

    [Fact]
    public void PrefixCap_EvictsLeastRecentlySeen()
    {
        using var tmp = new TempDir();
        var limits = new DynamicAdapterLimits { MaxPrefixes = 2 };
        var t0 = new DateTime(2026, 12, 19, 0, 0, 0, DateTimeKind.Utc);
        var p0 = MakePrefix("zero");
        var p1 = MakePrefix("one");
        var p2 = MakePrefix("two");
        using var store = new DynamicAdapterStore(tmp.Path, limits);
        store.Record(p0, MakeCandidate(p0, 0, t0));
        store.Record(p1, MakeCandidate(p1, 1, t0.AddSeconds(1)));
        store.Record(p0, MakeCandidate(p0, 2, t0.AddSeconds(2)));
        store.Record(p2, MakeCandidate(p2, 3, t0.AddSeconds(3)));
        Assert.Equal(new[] { p0.Hash, p2.Hash }.OrderBy(h => h, StringComparer.Ordinal), store.Prefixes());
        Assert.False(Directory.Exists(Path.Combine(tmp.Path, DynamicAdapterStore.CandidatesFolder, p1.Hash)));
    }

    [Fact]
    public void Reopen_RestoresAccounting()
    {
        using var tmp = new TempDir();
        var limits = new DynamicAdapterLimits { MaxPerScenario = 8 };
        var prefix = MakePrefix();
        var t0 = new DateTime(2026, 12, 19, 0, 0, 0, DateTimeKind.Utc);
        long bytes;
        IReadOnlyList<DynamicScenarioInfo> before;
        using (var store = new DynamicAdapterStore(tmp.Path, limits))
        {
            for (int i = 0; i < 37; i++)
            {
                store.Record(prefix, MakeCandidate(prefix, i, t0.AddSeconds(i), i % 2 == 0 ? "get_weather" : "search"));
            }
            // The open segments may hold a scenario past its cap until the next trim; opening trims too.
            store.Trim();
            bytes = store.CandidateBytes;
            before = store.Scenarios(prefix.Hash);
        }
        using (var again = new DynamicAdapterStore(tmp.Path, limits))
        {
            Assert.Equal(bytes, again.CandidateBytes);
            Assert.Equal(DiskSegmentBytes(tmp.Path), again.CandidateBytes);
            Assert.Equal(before, again.Scenarios(prefix.Hash));
            Assert.Equal(37, again.Scenarios(prefix.Hash).Sum(s => s.Seen));
            again.Record(prefix, MakeCandidate(prefix, 37, t0.AddSeconds(37)));
            Assert.Equal(38, again.Scenarios(prefix.Hash).Sum(s => s.Seen));
        }
    }

    // ---- adapters and registry ----------------------------------------------------------------------------

    private static string Bake(DynamicAdapterStore store, string prefixHash)
    {
        string dir = store.NewVersion(prefixHash);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), "{}");
        return Path.GetFileName(dir);
    }

    [Fact]
    public void Versions_ActivateKeepsAndPrunes()
    {
        using var tmp = new TempDir();
        string p = MakePrefix().Hash;
        using var store = new DynamicAdapterStore(tmp.Path, new DynamicAdapterLimits { KeepVersions = 2 });
        Assert.Null(store.Active(p));
        string v1 = Bake(store, p);
        Assert.Equal("v0001", v1);
        Assert.Null(store.Active(p));
        store.Activate(p, v1, ["get_weather"], new JsonObject { ["loss"] = 0.5 });
        var active = store.Active(p)!;
        Assert.Equal("v0001", active.Version);
        Assert.Equal(["get_weather"], active.BakedTools);
        Assert.Equal(0.5, active.Info!["loss"]!.GetValue<double>());
        Assert.True(File.Exists(Path.Combine(active.Dir, DynamicAdapterStore.DynamicFile)));

        string v2 = Bake(store, p);
        Assert.Equal("v0002", v2);
        store.Activate(p, v2, ["get_weather", "search"]);
        string v3 = Bake(store, p);
        Assert.Equal("v0003", v3);
        store.Activate(p, v3, ["search"]);
        Assert.Equal("v0003", store.Active(p)!.Version);
        string adapters = Path.Combine(tmp.Path, DynamicAdapterStore.AdaptersFolder, p);
        Assert.False(Directory.Exists(Path.Combine(adapters, v1)));
        Assert.True(Directory.Exists(Path.Combine(adapters, v2)));
        Assert.True(Directory.Exists(Path.Combine(adapters, v3)));
        Assert.Equal("v0004", Path.GetFileName(store.NewVersion(p)));
        Assert.Single(store.ActiveAdapters());

        var registry = JsonNode.Parse(File.ReadAllText(Path.Combine(tmp.Path, DynamicAdapterStore.RegistryFile)))!;
        Assert.Equal("amql-dynamic-adapters-v1", registry["format"]!.GetValue<string>());
        Assert.Equal("v0003", registry["prefixes"]![p]!["active"]!.GetValue<string>());
        Assert.Equal(2, registry["prefixes"]![p]!["versions"]!.AsArray().Count);
    }

    [Fact]
    public void Reject_RollsBackToPrevious()
    {
        using var tmp = new TempDir();
        string p = MakePrefix().Hash;
        using var store = new DynamicAdapterStore(tmp.Path);
        string v1 = Bake(store, p);
        store.Activate(p, v1, ["get_weather"]);
        string v2 = Bake(store, p);
        store.Activate(p, v2, ["get_weather", "search"]);
        store.Reject(p, v2, "worse on the held-out set");
        Assert.Equal(v1, store.Active(p)!.Version);
        Assert.False(Directory.Exists(Path.Combine(tmp.Path, DynamicAdapterStore.AdaptersFolder, p, v2)));
        Assert.Equal("v0003", Path.GetFileName(store.NewVersion(p)));
        var versions = JsonNode.Parse(File.ReadAllText(Path.Combine(tmp.Path, DynamicAdapterStore.RegistryFile)))!["prefixes"]![p]!["versions"]!.AsArray();
        var rejected = versions.Single(v => v!["version"]!.GetValue<string>() == v2)!;
        Assert.Equal("rejected", rejected["state"]!.GetValue<string>());
        Assert.Equal("worse on the held-out set", rejected["reason"]!.GetValue<string>());

        store.Reject(p, v1, "also worse");
        Assert.Null(store.Active(p));

        string v4 = Bake(store, p);
        store.Activate(p, v4, ["search"]);
        Assert.True(store.Deactivate(p));
        Assert.Null(store.Active(p));
        Assert.False(store.Deactivate(p));
        Assert.True(Directory.Exists(Path.Combine(tmp.Path, DynamicAdapterStore.AdaptersFolder, p, v4)));
    }

    [Fact]
    public void Refresh_PicksUpAnotherInstance_AndCorruptRegistryIsEmpty()
    {
        using var tmp = new TempDir();
        string p = MakePrefix().Hash;
        using var server = new DynamicAdapterStore(tmp.Path);
        Assert.False(server.Refresh());
        using (var bake = new DynamicAdapterStore(tmp.Path))
        {
            string v1 = Bake(bake, p);
            bake.Activate(p, v1, ["get_weather"]);
        }
        Assert.Null(server.Active(p));
        Assert.True(server.Refresh());
        Assert.Equal("v0001", server.Active(p)!.Version);
        Assert.False(server.Refresh());

        File.WriteAllText(Path.Combine(tmp.Path, DynamicAdapterStore.RegistryFile), "{ not json");
        using var corrupt = new DynamicAdapterStore(tmp.Path);
        Assert.Empty(corrupt.ActiveAdapters());
        Assert.True(server.Refresh());
        Assert.Null(server.Active(p));
    }
}
