using System.Text.Json.Nodes;
using Amql.Inference.DynamicAdapters;

namespace Amql.Tests;

/// <summary>
/// A purge in the store (<see cref="DynamicAdapterStore.Purge"/>): every version, folder, candidate, text and count of
/// the prefix goes, in both candidate storages, and the registry keeps only a mark of when, which a version kept after
/// it clears.
/// </summary>
public sealed class DynamicAdapterPurgeTests
{
    private static DynamicAdapterLimits Limits(DynamicCandidateStorage storage) => storage == DynamicCandidateStorage.Memory
        ? DynamicAdapterMemoryTests.Memory()
        : new DynamicAdapterLimits { Storage = DynamicCandidateStorage.Disk, CollectAfter = 1 };

    // A version folder with a stand-in LoRA file: the store registers it without reading it.
    private static string Version(DynamicAdapterStore store, string prefix)
    {
        string dir = store.NewVersion(prefix);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), "{}");
        return Path.GetFileName(dir);
    }

    private static List<string> Files(string root) =>
        Directory.Exists(root)
            ? Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories).Select(f => Path.GetRelativePath(root, f).Replace('\\', '/')).Order(StringComparer.Ordinal).ToList()
            : [];

    [Theory]
    [InlineData(DynamicCandidateStorage.Disk)]
    [InlineData(DynamicCandidateStorage.Memory)]
    public void A_purge_removes_every_version_folder_candidate_and_count_of_the_prefix_and_no_other(DynamicCandidateStorage storage)
    {
        using var tmp = new TempDir();
        var prefix = DynamicAdapterMemoryTests.Prefix();
        var other = ScenarioHash.Prefix("Another desk entirely.", (JsonArray)JsonNode.Parse(DynamicAdapterMemoryTests.ToolsJson)!);
        using var store = new DynamicAdapterStore(tmp.Path, Limits(storage));
        foreach (var p in new[] { prefix, other })
        {
            for (int i = 0; i < 3; i++)
            {
                Assert.True(store.Sighted(p));
                Assert.True(store.Record(p, DynamicAdapterMemoryTests.Call(p, i)));
            }
        }
        store.FlushCounts();
        // Every state a version can have: previous, active, ready and rejected.
        string v1 = Version(store, prefix.Hash);
        store.Activate(prefix.Hash, v1, ["lookup_qxparcel"]);
        string v2 = Version(store, prefix.Hash);
        store.Activate(prefix.Hash, v2, ["lookup_qxparcel"]);
        string v3 = Version(store, prefix.Hash);
        store.SaveReady(prefix.Hash, v3, ["lookup_qxparcel"]);
        string v4 = Version(store, prefix.Hash);
        store.Reject(prefix.Hash, v4, "failed its gate");
        Directory.CreateDirectory(Path.Combine(tmp.Path, DynamicAdapterStore.RejectedRunsFolder, prefix.Hash, v4));
        File.WriteAllText(Path.Combine(tmp.Path, DynamicAdapterStore.RejectedRunsFolder, prefix.Hash, v4, "train.log.jsonl"), "{}");
        string kept = Version(store, other.Hash);
        store.Activate(other.Hash, kept, ["lookup_qxparcel"]);
        Assert.Equal(["active", "previous", "ready", "rejected"], store.Versions(prefix.Hash).Select(v => v.State).Order(StringComparer.Ordinal));
        Assert.Contains(Files(tmp.Path), f => f.Contains(prefix.Hash, StringComparison.Ordinal) && f.StartsWith(DynamicAdapterStore.CountsFolder + "/", StringComparison.Ordinal));
        var otherFiles = Files(tmp.Path).Where(f => f.Contains(other.Hash, StringComparison.Ordinal)).ToList();

        var report = store.Purge(prefix.Hash);
        Assert.True(report.Existed);
        Assert.Equal(4, report.Versions);
        Assert.True(report.WasActive);
        Assert.True(report.Folders);
        Assert.True(report.Candidates);

        // Nothing of the prefix is left: no version, file, candidate, text or count.
        Assert.Empty(store.Versions(prefix.Hash));
        Assert.Null(store.Active(prefix.Hash));
        Assert.Null(store.Counts(prefix.Hash));
        Assert.DoesNotContain(prefix.Hash, store.Prefixes());
        Assert.DoesNotContain(prefix.Hash, store.CountedPrefixes());
        Assert.Empty(store.Read(prefix.Hash));
        Assert.Empty(store.Scenarios(prefix.Hash));
        Assert.Null(store.ReadPrefix(prefix.Hash));
        Assert.DoesNotContain(Files(tmp.Path), f => f.Contains(prefix.Hash, StringComparison.Ordinal));
        Assert.False(Directory.Exists(Path.Combine(tmp.Path, DynamicAdapterStore.AdaptersFolder, prefix.Hash)));
        // The other prefix keeps all it had.
        Assert.Equal(otherFiles, Files(tmp.Path).Where(f => f.Contains(other.Hash, StringComparison.Ordinal)).ToList());
        Assert.Equal(kept, store.Active(other.Hash)!.Version);
        Assert.Equal(3, store.Counts(other.Hash)!.Seen);

        // The registry keeps the mark, across a re-read by another store as a restart would.
        var at = store.PurgedAt(prefix.Hash);
        Assert.NotNull(at);
        Assert.Equal([prefix.Hash], store.Purged().Select(x => x.Prefix));
        var registry = JsonNode.Parse(File.ReadAllText(Path.Combine(tmp.Path, DynamicAdapterStore.RegistryFile)))!["prefixes"]![prefix.Hash]!;
        Assert.Empty(registry["versions"]!.AsArray());
        Assert.Null(registry["active"]);
        using (var again = new DynamicAdapterStore(tmp.Path, Limits(storage)))
        {
            Assert.Equal(at, again.PurgedAt(prefix.Hash));
            Assert.Empty(again.Versions(prefix.Hash));
            Assert.Null(again.Counts(prefix.Hash));
        }

        // Purged again: nothing existed, and the mark moves on.
        var twice = store.Purge(prefix.Hash);
        Assert.False(twice.Existed);
        Assert.True(store.PurgedAt(prefix.Hash) >= at);

        // A version kept after it takes the next number, never a purged one's; the prefix leaves the purged list, and
        // the mark stays to refuse a peer's older copies.
        var marked = store.PurgedAt(prefix.Hash);
        string next = Version(store, prefix.Hash);
        Assert.Equal("v0005", next);
        store.SaveReady(prefix.Hash, next, ["lookup_qxparcel"]);
        Assert.Equal(marked, store.PurgedAt(prefix.Hash));
        Assert.Empty(store.Purged());
        Assert.Equal("ready", Assert.Single(store.Versions(prefix.Hash)).State);
    }

    [Fact]
    public void A_purge_of_a_prefix_never_seen_finds_nothing_and_marks_it()
    {
        using var tmp = new TempDir();
        using var store = new DynamicAdapterStore(tmp.Path, Limits(DynamicCandidateStorage.Memory));
        var report = store.Purge("0123456789abcdef");
        Assert.False(report.Existed);
        Assert.NotNull(store.PurgedAt("0123456789abcdef"));
        Assert.Empty(store.ActiveAdapters());
        Assert.Throws<ArgumentException>(() => store.Purge("not..a..hash"));
    }
}
