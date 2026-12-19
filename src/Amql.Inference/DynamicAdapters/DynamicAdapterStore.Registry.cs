using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Inference.DynamicAdapters;

/// <summary>
/// The adapter versions and <c>registry.json</c>:
/// <c>{"format":"amql-dynamic-adapters-v1","prefixes":{"&lt;hash&gt;":{"active":"v0002","versions":[{"version","state","tools","at","info"|"reason"}]}}}</c>,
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
                ["baked_tools"] = ToArray(bakedTools),
                ["activated_at"] = now.ToString("o", CultureInfo.InvariantCulture),
                ["info"] = info?.DeepClone(),
            };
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
                Tools = bakedTools.ToList(),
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
                ["baked_tools"] = ToArray(bakedTools),
                ["ready_at"] = now.ToString("o", CultureInfo.InvariantCulture),
                ["info"] = info?.DeepClone(),
            };
            WriteAtomic(Path.Combine(dir, DynamicFile), dynamic.ToJsonString(Indented));
            var reg = GetOrAddRegistry(prefixHash);
            reg.Versions.RemoveAll(v => v.Version == version);
            reg.Versions.Add(new VersionEntry
            {
                Version = version,
                State = StateReady,
                Tools = bakedTools.ToList(),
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
    /// and the rest) in its folder, replacing what a version of that name held, and keeps the prefix's record
    /// (<c>prefix.json</c>) so it is listed and can be baked again here. Registers nothing: <see cref="SaveReady"/> or
    /// <see cref="Activate"/> does that.
    /// </summary>
    public string ImportVersion(DynamicPrefix prefix, string version, string sourceDir)
    {
        RequireName(prefix.Hash, nameof(prefix));
        RequireName(version, nameof(version));
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            GetOrAddPrefix(prefix);
            string dir = VersionDir(prefix.Hash, version);
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, recursive: true);
            }
            Directory.CreateDirectory(dir);
            foreach (string file in Directory.EnumerateFiles(sourceDir))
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
                var reg = new PrefixRegistry { Active = p["active"]?.GetValue<string>() };
                if (p["versions"] is JsonArray versions)
                {
                    foreach (var vn in versions.OfType<JsonObject>())
                    {
                        reg.Versions.Add(new VersionEntry
                        {
                            Version = vn["version"]?.GetValue<string>() ?? "",
                            State = vn["state"]?.GetValue<string>() ?? StatePrevious,
                            Tools = vn["tools"] is JsonArray t ? t.Select(x => x?.GetValue<string>() ?? "").ToList() : [],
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
                    ["tools"] = ToArray(v.Tools),
                    ["at"] = v.At.ToString("o", CultureInfo.InvariantCulture),
                };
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
            prefixes[hash] = new JsonObject
            {
                ["active"] = reg.Active,
                ["versions"] = versions,
            };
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

    private static JsonArray ToArray(IEnumerable<string> items) =>
        new(items.Select(s => (JsonNode?)JsonValue.Create(s)).ToArray());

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
/// <c>rejected</c>), when it got it, the tools it bakes, what its bake recorded, why it was rejected, and its folder.</summary>
public sealed record DynamicVersionInfo(string Version, string State, DateTime At, IReadOnlyList<string> Tools, JsonObject? Info, string? Reason, string Dir);
