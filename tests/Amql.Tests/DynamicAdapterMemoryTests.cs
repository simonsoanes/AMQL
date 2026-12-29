using System.Text;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Inference.DynamicAdapters;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The scan for text a store that keeps none must not have written: every file under a root, as bytes, and any log
/// text, searched for each secret's UTF-8 bytes (and its JSON-escaped form).
/// </summary>
internal static class LeakScan
{
    public static List<string> Files(string root, IEnumerable<string> secrets)
    {
        var found = new List<string>();
        if (!Directory.Exists(root))
        {
            return found;
        }
        var list = secrets.ToList();
        foreach (string file in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories))
        {
            byte[] bytes = File.ReadAllBytes(file);
            foreach (string secret in list)
            {
                if (Contains(bytes, secret))
                {
                    found.Add($"{Path.GetRelativePath(root, file)}: {secret}");
                }
            }
        }
        return found;
    }

    public static List<string> Text(string text, IEnumerable<string> secrets) =>
        secrets.Where(s => text.Contains(s, StringComparison.Ordinal) || text.Contains(Escaped(s), StringComparison.Ordinal)).ToList();

    private static bool Contains(byte[] haystack, string secret) =>
        haystack.AsSpan().IndexOf(Encoding.UTF8.GetBytes(secret)) >= 0 || haystack.AsSpan().IndexOf(Encoding.UTF8.GetBytes(Escaped(secret))) >= 0;

    private static string Escaped(string s) => System.Text.Json.JsonSerializer.Serialize(s)[1..^1];
}

/// <summary>
/// A store that keeps no text (<see cref="DynamicCandidateStorage.Memory"/>): below the collect threshold a prefix is
/// a hash and a count; from it on, its text and candidates are held in memory under their time limits and caps, and
/// the disk holds hashes, counts and adapter weights only, before and after a restart.
/// </summary>
public sealed class DynamicAdapterMemoryTests
{
    internal const string System = "You are Zephyrine's parcel desk, reference QX7781.";

    internal const string ToolsJson = """
        [{"type":"function","function":{"name":"lookup_qxparcel","description":"Finds a qxparcel by its tracking code.",
          "parameters":{"type":"object","properties":{"qx_tracking_code":{"type":"string","description":"The code printed on the qxlabel."}},"required":["qx_tracking_code"]}}},
         {"type":"function","function":{"name":"cancel_qxorder","description":"Cancels a qxorder outright.",
          "parameters":{"type":"object","properties":{"qx_order_ref":{"type":"string"}},"required":["qx_order_ref"]}}}]
        """;

    /// <summary>Every text of the test's traffic that must never reach a file.</summary>
    internal static readonly string[] Secrets =
    [
        "Zephyrine", "QX7781", "lookup_qxparcel", "cancel_qxorder", "Finds a qxparcel", "qx_tracking_code", "qxlabel", "qx_order_ref",
        "Cancels a qxorder", "Prudence Quillfeather", "QXVAL31337", "Certainly Prudence",
    ];

    internal static DynamicPrefix Prefix() => ScenarioHash.Prefix(System, (JsonArray)JsonNode.Parse(ToolsJson)!);

    internal static DynamicCandidate Call(DynamicPrefix prefix, int i, string tool = "lookup_qxparcel")
    {
        var args = tool == "lookup_qxparcel" ? new JsonObject { ["qx_tracking_code"] = $"QXVAL31337-{i}" } : new JsonObject { ["qx_order_ref"] = $"QXVAL31337-{i}" };
        var (hash, label) = ScenarioHash.Scenario(prefix.Hash, [(tool, args)]);
        return new DynamicCandidate(DateTime.UtcNow, hash, label,
            new JsonArray(new JsonObject { ["role"] = "user", ["content"] = $"Prudence Quillfeather asks after parcel {i}" }),
            $"<tool_call>{tool} QXVAL31337-{i}</tool_call>", [1, 2, 3],
            new JsonArray(new JsonObject { ["name"] = tool, ["arguments"] = args }), 50, 3);
    }

    private static DynamicCandidate Plain(DynamicPrefix prefix, int i)
    {
        var (hash, label) = ScenarioHash.Scenario(prefix.Hash, []);
        return new DynamicCandidate(DateTime.UtcNow, hash, label,
            new JsonArray(new JsonObject { ["role"] = "user", ["content"] = $"Prudence Quillfeather says hello {i}" }),
            "Certainly Prudence.", [4], new JsonArray(), 40, 1);
    }

    internal static DynamicAdapterLimits Memory(int collectAfter = 1) => new()
    {
        Storage = DynamicCandidateStorage.Memory,
        CollectAfter = collectAfter,
        CandidateLifetime = TimeSpan.FromMinutes(30),
        PrefixIdle = TimeSpan.FromMinutes(10),
    };

    private static List<string> Files(string root) =>
        Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories).Select(f => Path.GetRelativePath(root, f).Replace('\\', '/')).Order(StringComparer.Ordinal).ToList();

    [Fact]
    public void Below_the_threshold_a_prefix_is_only_a_hash_and_a_count_in_memory_and_on_disk()
    {
        using var tmp = new TempDir();
        var prefix = Prefix();
        using var store = new DynamicAdapterStore(tmp.Path, Memory(collectAfter: 3));

        Assert.False(store.Sighted(prefix));
        Assert.False(store.Sighted(prefix));
        Assert.False(store.Record(prefix, Call(prefix, 1)));   // a reply under the threshold is not kept
        var counts = store.Counts(prefix.Hash)!;
        Assert.Equal(2, counts.Seen);
        Assert.False(counts.Collecting);
        Assert.False(counts.TextHeld);
        Assert.Equal(0, counts.Held);
        Assert.Equal(0, counts.Scenarios);
        Assert.Equal(0, counts.LabelsHeld);
        Assert.Null(store.ReadPrefix(prefix.Hash));
        Assert.Empty(store.Read(prefix.Hash));
        Assert.Empty(store.Scenarios(prefix.Hash));
        Assert.Equal(0, store.CandidateBytes);

        store.FlushCounts();
        Assert.Equal([$"counts/{prefix.Hash}.json"], Files(tmp.Path));
        Assert.Empty(LeakScan.Files(tmp.Path, Secrets));
        var file = JsonNode.Parse(File.ReadAllText(Path.Combine(tmp.Path, "counts", prefix.Hash + ".json")))!;
        Assert.Equal(DynamicAdapterStore.CountsFormat, file["format"]!.GetValue<string>());
        Assert.Equal(2, file["seen"]!.GetValue<long>());
        Assert.Empty(file["scenarios"]!.AsArray());

        // The third request starts collection: its text and its reply are held, in memory.
        Assert.True(store.Sighted(prefix));
        Assert.True(store.Record(prefix, Call(prefix, 2)));
        counts = store.Counts(prefix.Hash)!;
        Assert.True(counts.Collecting);
        Assert.True(counts.TextHeld);
        Assert.Equal(1, counts.Held);
        Assert.Equal(System, store.ReadPrefix(prefix.Hash)!.System);
        Assert.Equal("lookup_qxparcel", Assert.Single(store.Scenarios(prefix.Hash)).Tool);

        store.FlushCounts();
        Assert.Equal([$"counts/{prefix.Hash}.json"], Files(tmp.Path));
        Assert.Empty(LeakScan.Files(tmp.Path, Secrets));
        file = JsonNode.Parse(File.ReadAllText(Path.Combine(tmp.Path, "counts", prefix.Hash + ".json")))!;
        var scenario = Assert.Single(file["scenarios"]!.AsArray())!;
        Assert.Equal(ScenarioHash.ToolHash(prefix.Hash, "lookup_qxparcel"), scenario["tool"]!.GetValue<string>());
        Assert.Equal(1, scenario["seen"]!.GetValue<long>());
    }

    [Fact]
    public void Candidates_expire_after_their_minutes_and_a_prefix_seen_again_keeps_its_text_until_it_goes_idle()
    {
        using var tmp = new TempDir();
        var prefix = Prefix();
        var t0 = new DateTime(2026, 12, 19, 9, 0, 0, DateTimeKind.Utc);
        var now = t0;
        using var store = new DynamicAdapterStore(tmp.Path, Memory(), () => now);

        void At(double minutes) => now = t0.AddMinutes(minutes);
        At(0);
        Assert.True(store.Sighted(prefix));
        store.Record(prefix, Call(prefix, 1));
        At(8);
        store.Sighted(prefix);
        store.Record(prefix, Call(prefix, 2));
        At(16);
        store.Sighted(prefix);
        store.Record(prefix, Plain(prefix, 3));
        At(24);
        store.Sighted(prefix);
        Assert.Equal(3, store.Counts(prefix.Hash)!.Held);

        // At 31 minutes the first candidate is past its 30, though the prefix is seen all along; expiry runs on a write.
        At(31);
        store.Sighted(prefix);
        Assert.Equal(2, store.Counts(prefix.Hash)!.Held);
        Assert.True(store.Counts(prefix.Hash)!.TextHeld);
        At(39);
        store.Expire();
        Assert.Equal(1, store.Counts(prefix.Hash)!.Held);   // the one recorded at 16
        Assert.Equal("Certainly Prudence.", Assert.Single(store.Read(prefix.Hash)).Reply);
        Assert.True(store.Counts(prefix.Hash)!.TextHeld);   // seen 8 minutes ago

        // Not seen for more than 10 minutes: the text, the candidates and the labels go; the counts stay.
        At(41.5);
        store.Expire();
        var counts = store.Counts(prefix.Hash)!;
        Assert.False(counts.TextHeld);
        Assert.False(counts.Collecting);
        Assert.Equal(0, counts.Held);
        Assert.Equal(0, counts.LabelsHeld);
        Assert.Equal(0, store.CandidateBytes);
        Assert.Equal(5, counts.Seen);
        Assert.Equal(2, counts.Scenarios);
        Assert.Null(store.ReadPrefix(prefix.Hash));
        Assert.All(store.Scenarios(prefix.Hash), s => Assert.Equal("", s.Label));
        Assert.Equal(2, store.Scenarios(prefix.Hash).Single(s => s.Seen == 2).Seen);

        // Its next request collects again, from nothing held.
        At(50);
        Assert.True(store.Sighted(prefix));
        Assert.True(store.Counts(prefix.Hash)!.TextHeld);
        Assert.Equal(0, store.Counts(prefix.Hash)!.Held);
    }

    [Fact]
    public void Counts_survive_a_restart_and_the_tool_of_a_scenario_resolves_once_the_text_is_held_again()
    {
        using var tmp = new TempDir();
        var prefix = Prefix();
        using (var store = new DynamicAdapterStore(tmp.Path, Memory(collectAfter: 2)))
        {
            store.Sighted(prefix);
            store.Sighted(prefix);
            store.Sighted(prefix);
            for (int i = 0; i < 5; i++)
            {
                store.Record(prefix, Call(prefix, i));
            }
            store.Record(prefix, Plain(prefix, 9));
        }
        Assert.Empty(LeakScan.Files(tmp.Path, Secrets));

        using var again = new DynamicAdapterStore(tmp.Path, Memory(collectAfter: 2));
        var counts = again.Counts(prefix.Hash)!;
        Assert.Equal(3, counts.Seen);
        Assert.False(counts.TextHeld);
        var weather = again.Scenarios(prefix.Hash).Single(s => s.Seen == 5);
        Assert.Equal(0, weather.Stored);
        Assert.Equal("", weather.Label);
        Assert.Null(weather.Tool);   // its hash, until a request brings the tools back

        Assert.True(again.Sighted(prefix));
        weather = again.Scenarios(prefix.Hash).Single(s => s.Seen == 5);
        Assert.Equal("lookup_qxparcel", weather.Tool);
        Assert.Empty(again.Read(prefix.Hash));   // no candidate survives a restart
        // The promotion counts the traffic from before the restart.
        Assert.Equal(["lookup_qxparcel"], DynamicBake.Promote(again.ReadPrefix(prefix.Hash)!, again.Scenarios(prefix.Hash), null, minSeen: 5).Baked);
        again.FlushCounts();
        Assert.Empty(LeakScan.Files(tmp.Path, Secrets));
    }

    [Fact]
    public void A_version_registers_its_baked_tools_by_hash_and_a_registry_with_names_still_reads()
    {
        using var tmp = new TempDir();
        var prefix = Prefix();
        string disk = Path.Combine(tmp.Path, "disk");
        string memory = Path.Combine(tmp.Path, "memory");

        // A store that keeps text: names, as before.
        using (var store = new DynamicAdapterStore(disk))
        {
            string dir = store.NewVersion(prefix.Hash);
            File.WriteAllText(Path.Combine(dir, "adapter_config.json"), "{}");
            store.Activate(prefix.Hash, Path.GetFileName(dir), ["lookup_qxparcel"]);
            Assert.Equal(["lookup_qxparcel"], store.Active(prefix.Hash)!.BakedTools);
        }
        Assert.Contains("lookup_qxparcel", File.ReadAllText(Path.Combine(disk, "registry.json")));

        // Opened as a store that keeps none, the names still read and resolve; a write turns them into hashes.
        using (var store = new DynamicAdapterStore(disk, Memory()))
        {
            var active = store.Active(prefix.Hash)!;
            Assert.Equal(["lookup_qxparcel"], BakedTools.Names(prefix, active.BakedTools));
            Assert.True(DynamicBake.UpToDate(active, ["lookup_qxparcel"]));
            string dir = store.NewVersion(prefix.Hash);
            File.WriteAllText(Path.Combine(dir, "adapter_config.json"), "{}");
            store.Activate(prefix.Hash, Path.GetFileName(dir), ["lookup_qxparcel", "cancel_qxorder"]);
        }
        Assert.DoesNotContain("qxparcel", File.ReadAllText(Path.Combine(disk, "registry.json")));

        using (var store = new DynamicAdapterStore(memory, Memory()))
        {
            string dir = store.NewVersion(prefix.Hash);
            File.WriteAllText(Path.Combine(dir, "adapter_config.json"), "{}");
            store.SaveReady(prefix.Hash, Path.GetFileName(dir), ["lookup_qxparcel"], new JsonObject { ["gate"] = "passed" });
            store.Activate(prefix.Hash, Path.GetFileName(dir), ["lookup_qxparcel"]);
            var active = store.Active(prefix.Hash)!;
            string hash = ScenarioHash.ToolHash(prefix.Hash, "lookup_qxparcel");
            Assert.Equal(["#" + hash], active.BakedTools);
            Assert.Equal(["lookup_qxparcel"], BakedTools.Names(prefix, active.BakedTools));
            Assert.True(DynamicBake.UpToDate(active, ["lookup_qxparcel"]));
            Assert.False(DynamicBake.UpToDate(active, ["lookup_qxparcel", "cancel_qxorder"]));
            var registration = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, DynamicAdapterStore.DynamicFile)))!;
            Assert.Equal(hash, registration["baked_tool_hashes"]![0]!.GetValue<string>());
            Assert.Null(registration["baked_tools"]);
            var registry = JsonNode.Parse(File.ReadAllText(Path.Combine(memory, "registry.json")))!;
            Assert.Equal(hash, registry["prefixes"]![prefix.Hash]!["versions"]![0]!["tool_hashes"]![0]!.GetValue<string>());
        }
        using (var reopened = new DynamicAdapterStore(memory, Memory()))
        {
            Assert.Equal(["lookup_qxparcel"], BakedTools.Names(prefix, reopened.Active(prefix.Hash)!.BakedTools));
        }
        Assert.Empty(LeakScan.Files(memory, Secrets));
    }

    [Fact]
    public void The_memory_keeps_to_its_caps()
    {
        using var tmp = new TempDir();
        var prefix = Prefix();
        var other = ScenarioHash.Prefix("Another desk entirely.", (JsonArray)JsonNode.Parse(ToolsJson)!);
        var limits = Memory() with { MaxPerScenario = 3, MaxPrefixes = 1 };
        using var store = new DynamicAdapterStore(tmp.Path, limits);
        store.Sighted(prefix);
        for (int i = 0; i < 5; i++)
        {
            store.Record(prefix, Call(prefix, i));
        }
        Assert.Equal(3, store.Counts(prefix.Hash)!.Held);
        Assert.Equal(["QXVAL31337-2", "QXVAL31337-3", "QXVAL31337-4"],
            store.Read(prefix.Hash).Select(c => c.Calls![0]!["arguments"]!["qx_tracking_code"]!.GetValue<string>()));
        Assert.Equal(5, store.Scenarios(prefix.Hash).Single().Seen);

        // One prefix holds text at a time: the least recently seen goes back to its counts.
        store.Sighted(other);
        Assert.False(store.Counts(prefix.Hash)!.TextHeld);
        Assert.True(store.Counts(other.Hash)!.TextHeld);

        // The byte budget: the oldest go first.
        using var small = new DynamicAdapterStore(Path.Combine(tmp.Path, "small"), Memory() with { MaxCandidateBytes = 900 });
        small.Sighted(prefix);
        for (int i = 0; i < 10; i++)
        {
            small.Record(prefix, Call(prefix, i));
            Assert.True(small.CandidateBytes <= 900);
        }
        Assert.Contains(small.Read(prefix.Hash), c => c.Calls![0]!["arguments"]!["qx_tracking_code"]!.GetValue<string>() == "QXVAL31337-9");
    }

    [Fact]
    public void Deleting_a_prefixs_candidates_and_closing_the_store_let_go_of_its_text()
    {
        using var tmp = new TempDir();
        var prefix = Prefix();
        var store = new DynamicAdapterStore(tmp.Path, Memory());
        store.Sighted(prefix);
        store.Record(prefix, Call(prefix, 1));
        store.FlushCounts();
        Assert.True(store.DeleteCandidates(prefix.Hash));
        Assert.Null(store.Counts(prefix.Hash));
        Assert.Null(store.ReadPrefix(prefix.Hash));
        Assert.False(File.Exists(Path.Combine(tmp.Path, "counts", prefix.Hash + ".json")));

        store.Sighted(prefix);
        store.Record(prefix, Call(prefix, 2));
        store.Dispose();
        Assert.Null(store.Counts(prefix.Hash));
        Assert.Equal(0, store.CandidateBytes);
        Assert.Empty(LeakScan.Files(tmp.Path, Secrets));
    }

    [Fact]
    public void The_offline_bake_refuses_a_store_that_keeps_its_candidates_in_memory()
    {
        using var tmp = new TempDir();
        var prefix = Prefix();
        using (var store = new DynamicAdapterStore(tmp.Path, Memory()))
        {
            store.Sighted(prefix);
            store.Record(prefix, Call(prefix, 1));
        }
        Assert.True(DynamicBake.KeepsNoCandidates(tmp.Path));
        var e = Assert.ThrowsAny<Exception>(() => DynamicBake.Bake(new DynamicBakeSettings { Root = tmp.Path, ContainerDir = Path.Combine(tmp.Path, "none") }, TextWriter.Null));
        Assert.Contains("keeps no candidates on disk", e.Message);

        // A store that records on disk is baked offline as before.
        using var diskDir = new TempDir();
        using (var store = new DynamicAdapterStore(diskDir.Path))
        {
            store.Sighted(prefix);
            store.Record(prefix, Call(prefix, 1));
        }
        Assert.False(DynamicBake.KeepsNoCandidates(diskDir.Path));
    }
    [Fact]
    public void A_prefixs_sample_schedule_is_kept_with_its_counts_and_read_back_after_a_restart()
    {
        using var tmp = new TempDir();
        string root = Path.Combine(tmp.Path, "schedule");
        var prefix = Prefix();
        var next = new DateTime(2027, 1, 2, 3, 4, 5, DateTimeKind.Utc);
        using (var store = new DynamicAdapterStore(root, new DynamicAdapterLimits { Storage = DynamicCandidateStorage.Memory }))
        {
            Assert.Null(store.SampleSchedule(prefix.Hash));
            store.ScheduleSample(prefix.Hash, next, 2);   // not counted yet: nothing kept
            Assert.Null(store.SampleSchedule(prefix.Hash));
            store.Sighted(prefix);
            store.ScheduleSample(prefix.Hash, next, 2);
            Assert.Equal((next, 2), store.SampleSchedule(prefix.Hash));
            store.FlushCounts();
        }
        string text = File.ReadAllText(Path.Combine(root, "counts", prefix.Hash + ".json"));
        Assert.Contains("\"sample_failures\": 2", text);
        Assert.Empty(LeakScan.Text(text, Secrets));
        using (var reopened = new DynamicAdapterStore(root, new DynamicAdapterLimits { Storage = DynamicCandidateStorage.Memory }))
        {
            Assert.Equal((next, 2), reopened.SampleSchedule(prefix.Hash));
        }
    }
}
