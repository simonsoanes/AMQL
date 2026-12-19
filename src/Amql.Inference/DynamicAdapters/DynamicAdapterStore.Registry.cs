using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Inference.DynamicAdapters;

/// <summary>
/// The adapter versions and <c>registry.json</c>:
/// <c>{"format":"amql-dynamic-adapters-v1","prefixes":{"&lt;hash&gt;":{"active":"v0002","versions":[{"version","state","tools"|"tool_hashes","at","info"|"reason"}]}}}</c>,
/// where a version's state is <c>active</c>, <c>previous</c>, <c>ready</c> (baked and verified, not served until it is
/// activated) or <c>rejected</c>. The registry is written
/// atomically and re-read when another process (the bake command) has changed it; a missing or corrupt one
/// reads as empty.
/// </summary>
public sealed partial class DynamicAdapterStore
{
    /// <summary>The registry's format tag.</summary>
    public const string RegistryFormat = "amql-dynamic-adapters-v1";

    private const string StateActive = "active";
    private const string StatePrevious = "previous";
    private const string StateRejected = "rejected";
    private const string StateReady = "ready";
    private const int KeepRejected = 8;

    private readonly Dictionary<string, PrefixRegistry> _registry = new(StringComparer.Ordinal);
    private DateTime _registryWrite;
    private long _registryLength = -1;

    private string RegistryPath => Path.Combine(Root, RegistryFile);

    private string VersionDir(string prefixHash, string version) => Path.Combine(Root, AdaptersFolder, prefixHash, version);

    /// <summary>
    /// Creates and returns the folder of a prefix's next version (<c>v0001</c>, <c>v0002</c>, ...: one past the
    /// highest on disk or in the registry). Nothing is registered until <see cref="Activate"/>.
    /// </summary>
    public string NewVersion(string prefixHash)
    {
        RequireName(prefixHash, nameof(prefixHash));
        lock (_gate)
        {
            RefreshLocked();
            int highest = 0;
            string dir = Path.Combine(Root, AdaptersFolder, prefixHash);
            if (Directory.Exists(dir))
            {
                foreach (string d in Directory.EnumerateDirectories(dir))
                {
                    highest = Math.Max(highest, VersionNumber(Path.GetFileName(d)));
                }
            }
            if (_registry.TryGetValue(prefixHash, out var reg))
            {
                highest = Math.Max(highest, reg.Highest);
                foreach (var v in reg.Versions)
                {
                    highest = Math.Max(highest, VersionNumber(v.Version));
                }
            }
            string path = VersionDir(prefixHash, VersionName(highest + 1));
            Directory.CreateDirectory(path);
            return path;
        }
    }

    /// <summary>
    /// Makes a version the prefix's active one: writes its <c>dynamic.json</c>, marks it active (the active one
    /// before becomes previous), then deletes the versions beyond it and the <c>KeepVersions - 1</c> most
    /// recent previous ones, with unregistered folders numbered below it (abandoned bakes).
    /// </summary>
    public void Activate(string prefixHash, string version, IReadOnlyList<string> bakedTools, JsonObject? info = null)
    {
        RequireName(prefixHash, nameof(prefixHash));
        RequireName(version, nameof(version));
        lock (_gate)
        {
            string dir = VersionDir(prefixHash, version);
            if (!Directory.Exists(dir))
            {
                throw new DirectoryNotFoundException($"No dynamic adapter version folder at {dir}.");
            }
            RefreshLocked();
            DateTime now = DateTime.UtcNow;
            var dynamic = new JsonObject
            {
                ["prefix"] = prefixHash,
                ["version"] = version,
            };
            BakedTools.Write(dynamic, "baked_tools", "baked_tool_hashes", prefixHash, bakedTools, InMemory);
            dynamic["activated_at"] = now.ToString("o", CultureInfo.InvariantCulture);
            dynamic["info"] = info?.DeepClone();
            WriteAtomic(Path.Combine(dir, DynamicFile), dynamic.ToJsonString(Indented));

            var reg = GetOrAddRegistry(prefixHash);
            foreach (var v in reg.Versions.Where(v => v.State == StateActive))
            {
                v.State = StatePrevious;
            }
            reg.Versions.RemoveAll(v => v.Version == version);
            reg.Versions.Add(new VersionEntry
            {
                Version = version,
                State = StateActive,
                Tools = Kept(prefixHash, bakedTools),
                At = now,
                Info = (JsonObject?)info?.DeepClone(),
            });
            reg.Active = version;

            int keepPrevious = Math.Max(0, Limits.KeepVersions - 1);
            var drop = reg.Versions.Where(v => v.State == StatePrevious)
                .OrderByDescending(v => v.At).ThenByDescending(v => VersionNumber(v.Version))
                .Skip(keepPrevious).ToList();
            foreach (var v in drop)
            {
                TryDeleteDirectory(VersionDir(prefixHash, v.Version));
                reg.Versions.Remove(v);
            }
            int activeNumber = VersionNumber(version);
            var kept = reg.Versions.Where(v => v.State != StateRejected).Select(v => v.Version).ToHashSet(StringComparer.Ordinal);
            foreach (string d in Directory.EnumerateDirectories(Path.Combine(Root, AdaptersFolder, prefixHash)))
            {
                string name = Path.GetFileName(d);
                int n = VersionNumber(name);
                if (n > 0 && n < activeNumber && !kept.Contains(name))
                {
                    TryDeleteDirectory(d);
                }
            }
            SaveRegistry();
        }
    }

    /// <summary>
    /// Keeps a baked and verified version without serving it: writes its <c>dynamic.json</c> and registers it as
    /// <c>ready</c>, to be made active later (<see cref="Activate"/>). The active version is unchanged. A prefix keeps
    /// at most <see cref="DynamicAdapterLimits.KeepVersions"/> ready versions: the oldest go, folders and all.
    /// </summary>
    public void SaveReady(string prefixHash, string version, IReadOnlyList<string> bakedTools, JsonObject? info = null)
    {
        RequireName(prefixHash, nameof(prefixHash));
        RequireName(version, nameof(version));
        lock (_gate)
        {
            string dir = VersionDir(prefixHash, version);
            if (!Directory.Exists(dir))
            {
                throw new DirectoryNotFoundException($"No dynamic adapter version folder at {dir}.");
            }
            RefreshLocked();
            DateTime now = DateTime.UtcNow;
            var dynamic = new JsonObject
            {
                ["prefix"] = prefixHash,
                ["version"] = version,
            };
            BakedTools.Write(dynamic, "baked_tools", "baked_tool_hashes", prefixHash, bakedTools, InMemory);
            dynamic["ready_at"] = now.ToString("o", CultureInfo.InvariantCulture);
            dynamic["info"] = info?.DeepClone();
            WriteAtomic(Path.Combine(dir, DynamicFile), dynamic.ToJsonString(Indented));
            var reg = GetOrAddRegistry(prefixHash);
            reg.Versions.RemoveAll(v => v.Version == version);
            reg.Versions.Add(new VersionEntry
            {
                Version = version,
                State = StateReady,
                Tools = Kept(prefixHash, bakedTools),
                At = now,
                Info = (JsonObject?)info?.DeepClone(),
            });
            var drop = reg.Versions.Where(v => v.State == StateReady)
                .OrderByDescending(v => v.At).ThenByDescending(v => VersionNumber(v.Version))
                .Skip(Math.Max(1, Limits.KeepVersions)).ToList();
            foreach (var v in drop)
            {
                TryDeleteDirectory(VersionDir(prefixHash, v.Version));
                reg.Versions.Remove(v);
            }
            SaveRegistry();
        }
    }

    /// <summary>
    /// Puts the files of a version baked elsewhere (a peer's: <c>adapter_config.json</c>, <c>adapter_model.safetensors</c>
    /// and the rest, no <c>.jsonl</c> logs) in its folder, replacing what a version of that name held. On disk, the
    /// prefix's record (<c>prefix.json</c>), when the peer sent one, is kept too, so it is listed and can be baked again
    /// here; a store that keeps no text keeps none. Registers nothing: <see cref="SaveReady"/> or <see cref="Activate"/>
    /// does that.
    /// </summary>
    public string ImportVersion(string prefixHash, DynamicPrefix? prefix, string version, string sourceDir)
    {
        RequireName(prefixHash, nameof(prefixHash));
        RequireName(version, nameof(version));
        if (prefix is not null && prefix.Hash != prefixHash)
        {
            throw new ArgumentException($"The record is of prefix {prefix.Hash}, not {prefixHash}.", nameof(prefix));
        }
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (prefix is not null && !InMemory)
            {
                GetOrAddPrefix(prefix);
            }
            string dir = VersionDir(prefixHash, version);
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, recursive: true);
            }
            Directory.CreateDirectory(dir);
            // The registration (dynamic.json) is written again by SaveReady or Activate; one from a store that keeps names
            // is not copied into one that keeps none, nor is a prefix record.
            foreach (string file in Directory.EnumerateFiles(sourceDir).Where(f => !f.EndsWith(SegmentExtension, StringComparison.OrdinalIgnoreCase) &&
                         Path.GetFileName(f) != PrefixFile && !(InMemory && Path.GetFileName(f) == DynamicFile)))
            {
                File.Copy(file, Path.Combine(dir, Path.GetFileName(file)), overwrite: true);
            }
            return dir;
        }
    }

    /// <summary>A prefix's registered versions (active, previous, ready and rejected), newest first.</summary>
    public IReadOnlyList<DynamicVersionInfo> Versions(string prefixHash)
    {
        lock (_gate)
        {
            return _registry.TryGetValue(prefixHash, out var reg)
                ? reg.Versions.OrderByDescending(v => VersionNumber(v.Version))
                    .Select(v => new DynamicVersionInfo(v.Version, v.State, v.At, v.Tools.ToList(), (JsonObject?)v.Info?.DeepClone(), v.Reason,
                        VersionDir(prefixHash, v.Version)))
                    .ToList()
                : [];
        }
    }

    /// <summary>
    /// Rejects a version: deletes its folder and records it as rejected with the reason (the last eight are
    /// kept). When it was the active one the most recent previous version becomes active again (the rollback);
    /// with none, the prefix has no active version.
    /// </summary>
    public void Reject(string prefixHash, string version, string reason)
    {
        RequireName(prefixHash, nameof(prefixHash));
        RequireName(version, nameof(version));
        lock (_gate)
        {
            RefreshLocked();
            TryDeleteDirectory(VersionDir(prefixHash, version));
            var reg = GetOrAddRegistry(prefixHash);
            bool wasActive = reg.Active == version;
            reg.Versions.RemoveAll(v => v.Version == version);
            reg.Versions.Add(new VersionEntry
            {
                Version = version,
                State = StateRejected,
                At = DateTime.UtcNow,
                Reason = reason,
            });
            if (wasActive)
            {
                reg.Active = null;
                var back = reg.Versions.Where(v => v.State == StatePrevious && Directory.Exists(VersionDir(prefixHash, v.Version)))
                    .OrderByDescending(v => v.At).ThenByDescending(v => VersionNumber(v.Version))
                    .FirstOrDefault();
                if (back is not null)
                {
                    back.State = StateActive;
                    reg.Active = back.Version;
                }
            }
            var rejected = reg.Versions.Where(v => v.State == StateRejected).OrderByDescending(v => v.At).Skip(KeepRejected).ToList();
            foreach (var v in rejected)
            {
                reg.Versions.Remove(v);
            }
            SaveRegistry();
        }
    }

    /// <summary>Leaves a prefix with no active version (its folders are kept as previous); false when none was active.</summary>
    public bool Deactivate(string prefixHash)
    {
        RequireName(prefixHash, nameof(prefixHash));
        lock (_gate)
        {
            RefreshLocked();
            if (!_registry.TryGetValue(prefixHash, out var reg) || reg.Active is null)
            {
                return false;
            }
            foreach (var v in reg.Versions.Where(v => v.State == StateActive))
            {
                v.State = StatePrevious;
            }
            reg.Active = null;
            SaveRegistry();
            return true;
        }
    }

    /// <summary>The most purge marks the registry keeps: past it, the oldest go.</summary>
    public const int KeepPurged = 1024;

    /// <summary>
    /// Removes everything the store holds of a prefix: every version (active, previous, ready, rejected) from the
    /// registry, its folder under <c>adapters/</c> with every version's files, a kept rejected run's files
    /// (<c>rejected-runs/&lt;hash&gt;</c>), its candidates and record, its counts file, and in memory its text and held
    /// candidates. The registry keeps only a mark of when it was purged (<see cref="PurgedAt"/>), so a version made
    /// before then that a peer sends is refused; it stays when versions are kept after it (it is listed by
    /// <see cref="Purged"/> only while there are none). The mark is written even when nothing was held, and a purge
    /// again moves it to now. Version numbers go on from the highest the prefix had, so no later version takes the
    /// name of a purged one. What existed is returned; a file another process holds is left for the next trim.
    /// </summary>
    public DynamicPurgeReport Purge(string prefixHash)
    {
        RequireName(prefixHash, nameof(prefixHash));
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            RefreshLocked();
            int versions = 0, highest = 0;
            bool active = false;
            if (_registry.TryGetValue(prefixHash, out var reg))
            {
                versions = reg.Versions.Count;
                active = reg.Active is not null;
                highest = Math.Max(reg.Highest, reg.Versions.Select(v => VersionNumber(v.Version)).DefaultIfEmpty(0).Max());
            }
            string adapters = Path.Combine(Root, AdaptersFolder, prefixHash);
            bool folders = Directory.Exists(adapters);
            if (folders)
            {
                highest = Math.Max(highest, Directory.EnumerateDirectories(adapters).Select(d => VersionNumber(Path.GetFileName(d))).DefaultIfEmpty(0).Max());
            }
            TryDeleteDirectory(adapters);
            string rejectedRuns = Path.Combine(Root, RejectedRunsFolder, prefixHash);
            folders |= Directory.Exists(rejectedRuns);
            TryDeleteDirectory(rejectedRuns);
            bool candidates = DeleteCandidatesLocked(prefixHash);
            _registry[prefixHash] = new PrefixRegistry { Purged = DateTime.UtcNow, Highest = highest };
            var marks = _registry.Where(r => r.Value.Purged is not null && r.Value.Versions.Count == 0)
                .OrderByDescending(r => r.Value.Purged).Skip(KeepPurged).Select(r => r.Key).ToList();
            foreach (string old in marks)
            {
                _registry.Remove(old);
            }
            SaveRegistry();
            return new DynamicPurgeReport(prefixHash, versions, active, folders, candidates);
        }
    }

    /// <summary>When the prefix was last purged, or null when it never was.</summary>
    public DateTime? PurgedAt(string prefixHash)
    {
        lock (_gate)
        {
            RefreshLocked();
            return _registry.TryGetValue(prefixHash, out var reg) ? reg.Purged : null;
        }
    }

    /// <summary>Every purged prefix that has had no version since, with when.</summary>
    public IReadOnlyList<(string Prefix, DateTime At)> Purged()
    {
        lock (_gate)
        {
            return _registry.Where(r => r.Value.Purged is not null && r.Value.Versions.Count == 0)
                .OrderBy(r => r.Key, StringComparer.Ordinal).Select(r => (r.Key, r.Value.Purged!.Value)).ToList();
        }
    }

    /// <summary>The folder under the root where a bake keeps a rejected run's files, by prefix and version.</summary>
    public const string RejectedRunsFolder = "rejected-runs";

    /// <summary>A prefix's active version, or null.</summary>
    public DynamicAdapterEntry? Active(string prefixHash)
    {
        lock (_gate)
        {
            return _registry.TryGetValue(prefixHash, out var reg) ? ToEntry(prefixHash, reg) : null;
        }
    }

    /// <summary>Every prefix's active version, by prefix.</summary>
    public IReadOnlyList<DynamicAdapterEntry> ActiveAdapters()
    {
        lock (_gate)
        {
            return _registry.OrderBy(r => r.Key, StringComparer.Ordinal)
                .Select(r => ToEntry(r.Key, r.Value))
                .OfType<DynamicAdapterEntry>()
                .ToList();
        }
    }

    /// <summary>Re-reads <c>registry.json</c> when its write time or length changed since it was last read; true when it did.</summary>
    public bool Refresh()
    {
        lock (_gate)
        {
            return RefreshLocked();
        }
    }

    private bool RefreshLocked()
    {
        var info = new FileInfo(RegistryPath);
        DateTime write = info.Exists ? info.LastWriteTimeUtc : default;
        long length = info.Exists ? info.Length : -1;
        if (write == _registryWrite && length == _registryLength)
        {
            return false;
        }
        LoadRegistry();
        return true;
    }

    private DynamicAdapterEntry? ToEntry(string prefixHash, PrefixRegistry reg)
    {
        if (reg.Active is null)
        {
            return null;
        }
        var v = reg.Versions.FirstOrDefault(x => x.Version == reg.Active);
        return new DynamicAdapterEntry(prefixHash, reg.Active, VersionDir(prefixHash, reg.Active),
            v?.Tools ?? [], (JsonObject?)v?.Info?.DeepClone());
    }

    private PrefixRegistry GetOrAddRegistry(string prefixHash)
    {
        if (!_registry.TryGetValue(prefixHash, out var reg))
        {
            reg = new PrefixRegistry();
            _registry[prefixHash] = reg;
        }
        return reg;
    }

    private void LoadRegistry()
    {
        _registry.Clear();
        var info = new FileInfo(RegistryPath);
        _registryWrite = info.Exists ? info.LastWriteTimeUtc : default;
        _registryLength = info.Exists ? info.Length : -1;
        if (!info.Exists)
        {
            return;
        }
        try
        {
            if (JsonNode.Parse(ReadShared(RegistryPath)) is not JsonObject root ||
                root["prefixes"] is not JsonObject prefixes)
            {
                return;
            }
            foreach (var (hash, node) in prefixes)
            {
                if (!IsName(hash) || node is not JsonObject p)
                {
                    continue;
                }
                var reg = new PrefixRegistry
                {
                    Active = p["active"]?.GetValue<string>(),
                    Purged = p["purged"]?.GetValue<string>() is { } purged
                        ? DateTime.Parse(purged, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind).ToUniversalTime()
                        : null,
                    Highest = p["highest"]?.GetValue<int>() ?? 0,
                };
                if (p["versions"] is JsonArray versions)
                {
                    foreach (var vn in versions.OfType<JsonObject>())
                    {
                        reg.Versions.Add(new VersionEntry
                        {
                            Version = vn["version"]?.GetValue<string>() ?? "",
                            State = vn["state"]?.GetValue<string>() ?? StatePrevious,
                            Tools = BakedTools.Read(vn, "tools", "tool_hashes") ?? [],
                            At = vn["at"]?.GetValue<string>() is { } at
                                ? DateTime.Parse(at, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind).ToUniversalTime()
                                : default,
                            Info = vn["info"] is JsonObject i ? (JsonObject)i.DeepClone() : null,
                            Reason = vn["reason"]?.GetValue<string>(),
                        });
                    }
                }
                reg.Versions.RemoveAll(v => !IsName(v.Version));
                if (reg.Active is not null && !IsName(reg.Active))
                {
                    reg.Active = null;
                }
                _registry[hash] = reg;
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or FormatException or InvalidOperationException)
        {
            _registry.Clear();
        }
    }

    private void SaveRegistry()
    {
        var prefixes = new JsonObject();
        foreach (var (hash, reg) in _registry.OrderBy(r => r.Key, StringComparer.Ordinal))
        {
            var versions = new JsonArray();
            foreach (var v in reg.Versions.OrderBy(v => VersionNumber(v.Version)).ThenBy(v => v.Version, StringComparer.Ordinal))
            {
                var obj = new JsonObject
                {
                    ["version"] = v.Version,
                    ["state"] = v.State,
                };
                BakedTools.Write(obj, "tools", "tool_hashes", hash, v.Tools, InMemory);
                obj["at"] = v.At.ToString("o", CultureInfo.InvariantCulture);
                if (v.State == StateRejected)
                {
                    obj["reason"] = v.Reason;
                }
                else if (v.Info is not null)
                {
                    obj["info"] = v.Info.DeepClone();
                }
                versions.Add(obj);
            }
            var entry = new JsonObject
            {
                ["active"] = reg.Active,
                ["versions"] = versions,
            };
            // A purged prefix's mark: when, and the highest version number it had then.
            if (reg.Purged is { } purged)
            {
                entry["purged"] = purged.ToString("o", CultureInfo.InvariantCulture);
                entry["highest"] = reg.Highest;
            }
            prefixes[hash] = entry;
        }
        var root = new JsonObject
        {
            ["format"] = RegistryFormat,
            ["prefixes"] = prefixes,
        };
        WriteAtomic(RegistryPath, root.ToJsonString(Indented));
        var info = new FileInfo(RegistryPath);
        _registryWrite = info.LastWriteTimeUtc;
        _registryLength = info.Length;
    }

    // The baked tools as the registry keeps them: as given on disk, as hash tokens in a store that keeps no text.
    private List<string> Kept(string prefixHash, IReadOnlyList<string> tools) =>
        InMemory ? BakedTools.Tokens(prefixHash, tools) : tools.ToList();

    private static string VersionName(int n) => "v" + n.ToString("D4", CultureInfo.InvariantCulture);

    private static int VersionNumber(string name) =>
        name.Length > 1 && name[0] == 'v' && int.TryParse(name.AsSpan(1), NumberStyles.None, CultureInfo.InvariantCulture, out int n) ? n : 0;

    /// <summary>The ready, active or previous version a prefix could be served from: the named one (null: the newest
    /// ready one), or null when there is none such.</summary>
    public DynamicVersionInfo? Servable(string prefixHash, string? version)
    {
        var all = Versions(prefixHash).Where(v => v.State is StateReady or StateActive or StatePrevious && Directory.Exists(v.Dir));
        return version is null ? all.FirstOrDefault(v => v.State == StateReady) : all.FirstOrDefault(v => v.Version == version);
    }

    private sealed class PrefixRegistry
    {
        public string? Active { get; set; }
        public List<VersionEntry> Versions { get; } = [];
        public DateTime? Purged { get; set; }
        public int Highest { get; set; }
    }

    private sealed class VersionEntry
    {
        public string Version { get; set; } = "";
        public string State { get; set; } = StatePrevious;
        public List<string> Tools { get; set; } = [];
        public DateTime At { get; set; }
        public JsonObject? Info { get; set; }
        public string? Reason { get; set; }
    }
}

/// <summary>A registered version of a prefix's adapter: its state (<c>active</c>, <c>previous</c>, <c>ready</c> or
/// <c>rejected</c>), when it got it, the tools it bakes (names, or <see cref="BakedTools"/> hash tokens), what its bake
/// recorded, why it was rejected, and its folder.</summary>
public sealed record DynamicVersionInfo(string Version, string State, DateTime At, IReadOnlyList<string> Tools, JsonObject? Info, string? Reason, string Dir);

/// <summary>What a purge found of a prefix: how many versions were registered, whether one was active, whether
/// version folders were on disk, and whether candidates or counts were held.</summary>
public sealed record DynamicPurgeReport(string Prefix, int Versions, bool WasActive, bool Folders, bool Candidates)
{
    /// <summary>Whether anything at all of the prefix was held.</summary>
    public bool Existed => Versions > 0 || WasActive || Folders || Candidates;
}
