using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text.Json.Nodes;
using Amql.MicroModel.Engine;
using Amql.MicroModel.Runtimes;

namespace Amql.MicroModel.Hosting;

/// <summary>A version of a micromodel: an immutable artifact on disk.</summary>
public sealed record MicroVersion(int Version, string Sha256, long Bytes, DateTime CreatedUtc, long Steps, IReadOnlyList<int> Widths);

/// <summary>A channel bound to a model: the slot to run and its shape.</summary>
public sealed record MicroBinding(string Key, int Version, MicroSlot Slot)
{
    public bool Live => Slot.IsLive;
    public int Inputs => Slot.InputCount;
    public int Outputs => Slot.OutputCount;
}

/// <summary>Limits of one host.</summary>
public sealed record MicroHostOptions
{
    /// <summary>Micromodels open at once.</summary>
    public int MaxModels { get; init; } = 4096;

    /// <summary>Bytes the live models on the CPU may take (weights, optimizer state, replay rings), all together.</summary>
    public long MaxCpuBytes { get; init; } = 8L << 30;

    /// <summary>Frozen versions of one model kept resident (the least recently bound beyond this are let go; a
    /// channel bound to one is told it is stale and binds again).</summary>
    public int MaxFrozenPerModel { get; init; } = 4;

    /// <summary>How often a live model that learnt since its last checkpoint is checkpointed (written to its
    /// container at a tick boundary); zero or less: only at the other snapshot points.</summary>
    public TimeSpan CheckpointInterval { get; init; } = TimeSpan.FromSeconds(60);
}

/// <summary>
/// The micromodels a server has open, each from its container (<see cref="MicroModelContainer"/>) in the model
/// store: a live model that learns from what it is sent, plus immutable versions snapshotted from it, one of
/// which may be promoted (what clients that ask for "promoted", and the manifest, get). Which containers are
/// open, under which ids, is the server's model list's business (<see cref="Open"/>, <see cref="Close"/>).
/// <para>The replay buffer and the optimizer's moments are not persisted: a model opened again resumes learning
/// from its checkpointed weights with an empty buffer. The live weights reach the disk only at a tick
/// boundary (<see cref="Checkpoint(string)"/>, a snapshot, a close, the host's end), each file written
/// atomically: a copy of the container (a backup, an upload to another server) holds weights some whole
/// tick produced, never weights in the middle of one.</para>
/// <para>Work from any number of callers (connections) is combined into one engine tick: whoever arrives
/// while a tick runs is queued, and the next tick takes everything queued that fits one tick
/// (<see cref="MicroTickBudget"/>); the rest waits for the tick after. A caller's work that cannot fit any
/// tick fails alone, before anything of it runs.</para>
/// </summary>
public sealed class MicroModelHost : IDisposable
{
    private readonly MicroModelEngine _engine;
    private readonly bool _ownsEngine;
    private readonly MicroHostOptions _options;
    private readonly object _lock = new();
    private readonly Dictionary<string, Entry> _models = new(StringComparer.Ordinal);
    private readonly ConcurrentQueue<Work> _queue = new();
    private Work? _carry;
    private int _combining;
    private readonly MicroTick _combined = new();
    private readonly List<Work> _batch = [];
    private long _ticks;
    private long _combinedTicks;
    private volatile bool _closing;
    private bool _disposed;

    private sealed record Work(MicroTick Tick, TaskCompletionSource Done, long Enqueued);

    /// <summary>Each slot's model's latency ring, so a call's time is recorded without a search.</summary>
    private readonly System.Runtime.CompilerServices.ConditionalWeakTable<MicroSlot, LatencyRing> _latencyOf = new();

    private sealed class Entry
    {
        public required MicroModelSpec Spec;
        /// <summary>The id it is served under (its folder may have been named otherwise when it was made).</summary>
        public required string Key;
        public required string SchemaHash;
        public required MicroSlot Live;
        public required string Dir;
        public List<MicroVersion> Versions = [];
        public int Promoted;
        public DateTime CreatedUtc;
        public long CpuBytes;
        public readonly Dictionary<int, (MicroSlot Slot, long LastBound)> Frozen = [];
        /// <summary>The live counters at the last checkpoint: different now means it learnt since (dirty).</summary>
        public (long Observed, long Steps) Saved = (-1, -1);
        public readonly LatencyRing Latency = new();
    }

    /// <param name="ownsEngine">Whether disposing the host frees <paramref name="engine"/> too (always, for one it makes).</param>
    public MicroModelHost(MicroModelEngine? engine = null, MicroHostOptions? options = null, bool ownsEngine = false)
    {
        _ownsEngine = engine is null || ownsEngine;
        _engine = engine ?? new MicroModelEngine();
        _options = options ?? new MicroHostOptions();
        if (_options.CheckpointInterval > TimeSpan.Zero)
        {
            _checkpointTimer = new Timer(_ => CheckpointDirty(), null, _options.CheckpointInterval, _options.CheckpointInterval);
        }
    }

    private readonly Timer? _checkpointTimer;

    /// <summary>The last periodic checkpoint that failed, and why (null after one that worked).</summary>
    public string? LastCheckpointError { get; private set; }

    /// <summary>Checkpoints every open model that learnt since its last checkpoint (the periodic checkpoint).</summary>
    public int CheckpointDirty()
    {
        int written = 0;
        lock (_lock)
        {
            if (_disposed || _closing)
            {
                return 0;
            }
            foreach (var e in _models.Values)
            {
                var b = e.Live.Book!;
                if (e.Saved == (b.Observed, b.Steps))
                {
                    continue;
                }
                try
                {
                    CheckpointLocked(e);
                    written++;
                    LastCheckpointError = null;
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidOperationException)
                {
                    LastCheckpointError = $"{e.Key}: {ex.Message}";
                }
            }
        }
        return written;
    }

    public MicroModelEngine Engine => _engine;

    /// <summary>Engine ticks run, and how many of them combined work from more than one caller.</summary>
    public (long Ticks, long Combined) TickCounts => (Interlocked.Read(ref _ticks), Interlocked.Read(ref _combinedTicks));

    // ── opening and closing containers ──────────────────────────────────────────────────────────

    /// <summary>
    /// Opens the micromodel container in <paramref name="dir"/> as <paramref name="key"/> (its model id): the live
    /// model starts from the checkpoint, else the newest version (checked against its sha256), else a fresh network.
    /// Opening the same folder under the same key again does nothing.
    /// </summary>
    public void Open(string key, string dir)
    {
        if (!MicroModelSpec.IsValidKey(key))
        {
            throw new MicroModelException(400, "invalid_micromodel", MicroModelSpec.KeyRule);
        }
        dir = Path.GetFullPath(dir);
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed || _closing, this);
            if (_models.TryGetValue(key, out var open))
            {
                if (string.Equals(open.Dir, dir, OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
                {
                    return;
                }
                throw new MicroModelException(409, "micromodel_exists", $"'{key}' is open from {open.Dir}");
            }
            if (_models.FirstOrDefault(m => string.Equals(m.Value.Dir, dir, OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
                is { Value: not null } other)
            {
                // two live models over one container would overwrite each other's checkpoint and versions
                throw new MicroModelException(409, "container_in_use", $"{dir} is already open as '{other.Key}'");
            }
            if (_models.Count >= _options.MaxModels)
            {
                throw new MicroModelException(409, "too_many_micromodels", $"this server has {_options.MaxModels} micromodels open, its most");
            }
            var spec = MicroModelContainer.ReadSpec(dir);
            var meta = MicroModelContainer.ReadMeta(dir);
            var versions = meta.Versions.ToList();
            int promoted = meta.Promoted;
            var schemaHash = spec.Schema.Hash;

            MlpNetwork net = spec.NewNetwork();
            string livePath = Path.Combine(dir, MicroModelContainer.LiveFile);
            if (File.Exists(livePath) && MicroModelArtifact.Read(File.ReadAllBytes(livePath)) is { Network: { } n } live &&
                live.Descriptor.FeatureSchemaHash == schemaHash)
            {
                net = n;
            }
            else if (versions.Count > 0)
            {
                net = ReadVersion(dir, key, versions[^1]).Network ?? net;
            }
            long cpuBytes = CpuBytes(net, spec);
            long cpuNow = _models.Values.Sum(e => e.CpuBytes);
            MicroSlot slot;
            try
            {
                slot = _engine.AddLive(net, spec.Learning, spec.Device);
            }
            catch (InvalidOperationException e)
            {
                throw new MicroModelException(409, "placement_impossible", e.Message);
            }
            if (slot.Device == MicroDevice.Cpu && cpuNow + cpuBytes > _options.MaxCpuBytes)
            {
                _engine.Remove(slot);
                throw new MicroModelException(409, "placement_impossible",
                    $"'{key}' needs {cpuBytes >> 20} MB on the CPU and the open micromodels hold {cpuNow >> 20} of {_options.MaxCpuBytes >> 20} MB");
            }
            var c = meta.Counters;
            slot.Book!.Restore(c["observed"]?.GetValue<long>() ?? 0, c["steps"]?.GetValue<long>() ?? 0,
                c["error_ema"]?.GetValue<double>() ?? double.NaN, c["growths"]?.GetValue<int>() ?? 0);
            var entry = new Entry
            {
                Spec = spec, SchemaHash = schemaHash, Live = slot, Dir = dir, Versions = versions, Promoted = promoted,
                CpuBytes = slot.Device == MicroDevice.Cpu ? cpuBytes : 0,
                Key = key,
                CreatedUtc = meta.CreatedUtc,
            };
            _models[key] = entry;
            _latencyOf.AddOrUpdate(slot, entry.Latency);
            if (File.Exists(livePath))
            {
                entry.Saved = (slot.Book!.Observed, slot.Book.Steps);
            }
            else
            {
                CheckpointLocked(entry);   // never checkpointed: a copy of the container from now on holds its weights
            }
        }
    }

    /// <summary>What a live model may take on the CPU at most: weights, gradient and moments of the network grown as far
    /// as its growth rule allows (a rollback puts back a version of no more layers), and its replay ring. Taken
    /// whole when it opens, so a model that grows (or is rolled back) never takes the host past its cap.</summary>
    private static long CpuBytes(MlpNetwork net, MicroModelSpec spec)
    {
        long parameters = net.ParameterCount;
        if (spec.Learning.Growth is { } g)
        {
            var widths = net.Widths.ToList();
            while (widths.Count - 2 < g.MaxHiddenLayers && widths.Count - 1 < MlpNetwork.MaxLayers)
            {
                int last = widths.Count >= 3 ? widths[^2] : g.NeuronsPerNewLayer;
                widths.Insert(widths.Count - 1, Math.Max(g.NeuronsPerNewLayer, last));
            }
            long grown = 0;
            for (int i = 0; i + 1 < widths.Count; i++)
            {
                grown += (widths[i] + 1L) * widths[i + 1];
            }
            parameters = Math.Max(parameters, grown);
        }
        return 16L * parameters + 4L * spec.Learning.ReplayCapacity * (spec.Features.Count + spec.Outputs.Count + 1);
    }

    /// <summary>Checkpoints the model and lets it go (its slots leave the engine; channels bound to it are told it
    /// is gone). The container stays. False when it was not open.</summary>
    public bool Close(string key)
    {
        lock (_lock)
        {
            if (!_models.TryGetValue(key, out var e))
            {
                return false;
            }
            try
            {
                if (!_disposed)
                {
                    CheckpointLocked(e);
                }
            }
            finally
            {
                if (!_disposed)
                {
                    _engine.Remove(e.Live);
                    foreach (var (slot, _) in e.Frozen.Values)
                    {
                        _engine.Remove(slot);
                    }
                }
                _models.Remove(key);
            }
            return true;
        }
    }

    /// <summary>The keys open now.</summary>
    public IReadOnlyList<string> Keys
    {
        get
        {
            lock (_lock)
            {
                return _models.Keys.Order(StringComparer.Ordinal).ToArray();
            }
        }
    }

    public bool IsOpen(string key)
    {
        lock (_lock)
        {
            return _models.ContainsKey(key);
        }
    }

    /// <summary>The container an open model is served from.</summary>
    public string DirOf(string key)
    {
        lock (_lock)
        {
            return Find(key).Dir;
        }
    }

    public MicroModelSpec Spec(string key)
    {
        lock (_lock)
        {
            return Find(key).Spec;
        }
    }

    public IReadOnlyList<MicroVersion> Versions(string key)
    {
        lock (_lock)
        {
            return Find(key).Versions.ToArray();
        }
    }

    public int PromotedVersion(string key)
    {
        lock (_lock)
        {
            return Find(key).Promoted;
        }
    }

    /// <summary>A model's description: its spec, schema hash, live state (with its counters and latencies) and versions.</summary>
    public JsonObject Describe(string key)
    {
        lock (_lock)
        {
            var e = Find(key);
            var s = e.Live;
            var b = s.Book!;
            var o = e.Spec.ToJson();
            o["key"] = key;
            o["object"] = "micromodel";
            o["schema_hash"] = e.SchemaHash;
            o["created"] = e.CreatedUtc.ToString("O");
            var (p50, p99, samples) = e.Latency.Percentiles();
            o["live"] = new JsonObject
            {
                ["state"] = "loaded",
                ["device"] = s.Device == MicroDevice.Gpu ? "gpu" : "cpu",
                ["widths"] = new JsonArray(s.Widths.Select(w => (JsonNode?)w).ToArray()),
                ["ticks"] = s.Ticks,
                ["observed"] = b.Observed,
                ["buffered"] = b.Count,
                ["steps"] = b.Steps,
                ["predictions"] = s.Predictions,
                ["loss"] = float.IsFinite(b.LastLoss) ? b.LastLoss : null,
                ["error_ema"] = double.IsNaN(b.ErrorEma) ? null : b.ErrorEma,
                ["growths"] = b.Growths,
                ["latency_us"] = samples == 0 ? null : new JsonObject { ["p50"] = p50, ["p99"] = p99, ["samples"] = samples },
                ["last_error"] = s.LastError,
            };
            o["versions"] = new JsonArray(e.Versions.Select(v => (JsonNode?)VersionJson(key, v)).ToArray());
            o["promoted"] = e.Promoted == 0 ? null : e.Promoted;
            return o;
        }
    }

    public static JsonObject VersionJson(string key, MicroVersion v) => new()
    {
        ["version"] = v.Version,
        ["sha256"] = v.Sha256,
        ["bytes"] = v.Bytes,
        ["created"] = v.CreatedUtc.ToString("O"),
        ["steps"] = v.Steps,
        ["widths"] = new JsonArray(v.Widths.Select(w => (JsonNode?)w).ToArray()),
        ["artifact"] = $"/amql/micromodels/{key}/versions/{v.Version}/artifact",
    };

    /// <summary>Freezes the live weights as the next version (and checkpoints them); optionally promotes it.</summary>
    public MicroVersion Snapshot(string key, bool promote = false)
    {
        lock (_lock)
        {
            var e = Find(key);
            var net = _engine.ReadNetwork(e.Live);
            int n = e.Versions.Count == 0 ? 1 : e.Versions[^1].Version + 1;
            var bytes = Artifact(e, n, net).Write();
            string sha = ContentAddressedArtifactCache.ComputeSha256Hex(bytes);
            MicroModelContainer.WriteAtomic(Path.Combine(e.Dir, MicroModelContainer.VersionsFolder, $"{n}.amm"), bytes);
            var v = new MicroVersion(n, sha, bytes.Length, DateTime.UtcNow, e.Live.Book!.Steps, net.Widths.ToArray());
            e.Versions.Add(v);
            if (promote)
            {
                e.Promoted = n;
            }
            CheckpointLocked(e);
            return v;
        }
    }

    /// <summary>
    /// Takes a version another server froze (docs/micromodels.md, "On every peer"): its artifact under the number it
    /// has there, and optionally promotes it. The artifact must be this model's (its key, that number, this schema)
    /// and hold a network. A version this model already has under that number is left as it is when the bytes are the
    /// same, and refused (409 <c>version_conflict</c>) when they differ: two servers froze different weights under one
    /// number. The live model is not touched. Returns whether anything changed.
    /// </summary>
    public bool Receive(string key, int version, byte[] bytes, bool promote, long? steps = null, DateTime? createdUtc = null)
    {
        if (version < 1)
        {
            throw new MicroModelException(400, "invalid_request", "a version is 1 or more");
        }
        string sha = ContentAddressedArtifactCache.ComputeSha256Hex(bytes);
        lock (_lock)
        {
            var e = Find(key);
            if (e.Versions.FirstOrDefault(v => v.Version == version) is { } have)
            {
                if (have.Sha256 != sha)
                {
                    throw new MicroModelException(409, "version_conflict",
                        $"'{key}' already has a version {version} with other weights (sha256 {have.Sha256}, not {sha}): two servers froze different versions under one number");
                }
                if (!promote || e.Promoted == version)
                {
                    return false;
                }
                e.Promoted = version;
                SaveMeta(e);
                return true;
            }
            MicroModelArtifact art;
            try
            {
                art = MicroModelArtifact.Read(bytes);
            }
            catch (Exception ex) when (ex is InvalidDataException or System.Text.Json.JsonException or ArgumentException or FormatException or
                                           EndOfStreamException or InvalidOperationException or KeyNotFoundException or NullReferenceException)
            {
                throw new MicroModelException(400, "invalid_artifact", $"the body is not a micromodel artifact: {ex.Message}");
            }
            var d = art.Descriptor;
            if (art.Network is null || d.ModelKey != key || d.Version != version)
            {
                throw new MicroModelException(400, "invalid_artifact",
                    $"the artifact is version {d.Version} of '{d.ModelKey}', not version {version} of '{key}' with a network");
            }
            if (d.FeatureSchemaHash != e.SchemaHash || d.InputDimension != e.Spec.Features.Count || d.OutputDimension != e.Spec.Outputs.Count)
            {
                throw new MicroModelException(409, "schema_mismatch",
                    $"the artifact's schema {d.FeatureSchemaHash} is not this model's {e.SchemaHash}: another micromodel has this key here");
            }
            MicroModelContainer.WriteAtomic(Path.Combine(e.Dir, MicroModelContainer.VersionsFolder, $"{version}.amm"), bytes);
            e.Versions.Add(new MicroVersion(version, sha, bytes.Length, createdUtc ?? DateTime.UtcNow, steps ?? 0, art.Network.Widths.ToArray()));
            // kept in order: the next snapshot takes the number after the last
            e.Versions.Sort((a, b) => a.Version.CompareTo(b.Version));
            if (promote)
            {
                e.Promoted = version;
            }
            SaveMeta(e);
            return true;
        }
    }

    public void Promote(string key, int version)
    {
        lock (_lock)
        {
            var e = Find(key);
            _ = VersionOf(e, version);
            e.Promoted = version;
            SaveMeta(e);
        }
    }

    /// <summary>Puts version <paramref name="version"/>'s weights back into the live model (the replay buffer stays).</summary>
    public void Rollback(string key, int version)
    {
        lock (_lock)
        {
            var e = Find(key);
            var art = ReadVersion(e.Dir, key, VersionOf(e, version));
            try
            {
                _engine.ResetNetwork(e.Live, art.Network!);
            }
            catch (InvalidOperationException ex)
            {
                throw new MicroModelException(409, "placement_impossible", ex.Message);
            }
        }
    }

    /// <summary>Version <paramref name="version"/>'s artifact bytes, checked against its content address.</summary>
    public byte[] ReadArtifact(string key, int version, out string sha256)
    {
        string dir;
        MicroVersion v;
        lock (_lock)
        {
            var e = Find(key);
            v = VersionOf(e, version);
            dir = e.Dir;
        }
        var bytes = ReadVersionBytes(dir, key, v);
        sha256 = v.Sha256;
        return bytes;
    }

    private static byte[] ReadVersionBytes(string dir, string key, MicroVersion v) => MicroModelContainer.ReadVersionBytes(dir, key, v);

    private static MicroModelArtifact ReadVersion(string dir, string key, MicroVersion v) => MicroModelArtifact.Read(ReadVersionBytes(dir, key, v));

    /// <summary>The descriptors of every promoted version (Ariadne's manifest, §6): what a client caches.</summary>
    public JsonObject Manifest()
    {
        lock (_lock)
        {
            var models = new JsonArray();
            foreach (var (key, e) in _models.OrderBy(m => m.Key, StringComparer.Ordinal))
            {
                if (e.Promoted == 0)
                {
                    continue;
                }
                models.Add(ManifestEntry(key, e.Spec, VersionOf(e, e.Promoted)));
            }
            return new JsonObject { ["generated"] = DateTime.UtcNow.ToString("O"), ["models"] = models };
        }
    }

    private static JsonObject ManifestEntry(string key, MicroModelSpec s, MicroVersion v) => new()
    {
        ["model_key"] = key,
        ["version"] = v.Version,
        ["runtime"] = "adaptive_mlp",
        ["feature_schema_id"] = s.Schema.SchemaId,
        ["feature_schema_hash"] = s.Schema.Hash,
        ["input_dimension"] = s.Features.Count,
        ["output_dimension"] = s.Outputs.Count,
        ["output_kind"] = MicroModelArtifact.KindName(s.Kind),
        ["artifact_uri"] = $"/amql/micromodels/{key}/versions/{v.Version}/artifact",
        ["artifact_sha256"] = v.Sha256,
        ["artifact_bytes"] = v.Bytes,
        ["max_staleness_hours"] = s.MaxStalenessHours,
        ["decision_threshold"] = s.Kind == MicroModelOutputKind.BinaryGate ? s.DecisionThreshold : null,
    };

    // ── a model that is not open: read from its container, nothing loaded ───────────────────────

    /// <summary>The manifest entry of a container that is not open (null when it promotes no version).</summary>
    public static JsonObject? ManifestEntry(string key, string dir)
    {
        var meta = MicroModelContainer.ReadMeta(dir);
        return meta.Promoted == 0 ? null : ManifestEntry(key, MicroModelContainer.ReadSpec(dir), meta.Versions.First(v => v.Version == meta.Promoted));
    }

    /// <summary>What <see cref="Describe"/> answers for a model that is not open: its spec, versions and the counters at
    /// its last checkpoint, with <c>live.state</c> "unloaded".</summary>
    public static JsonObject DescribeClosed(string key, string dir)
    {
        var spec = MicroModelContainer.ReadSpec(dir);
        var meta = MicroModelContainer.ReadMeta(dir);
        var o = spec.ToJson();
        o["key"] = key;
        o["object"] = "micromodel";
        o["schema_hash"] = spec.Schema.Hash;
        o["created"] = meta.CreatedUtc.ToString("O");
        var live = (JsonObject)meta.Counters.DeepClone();
        live["state"] = "unloaded";
        o["live"] = live;
        o["versions"] = new JsonArray(meta.Versions.Select(v => (JsonNode?)VersionJson(key, v)).ToArray());
        o["promoted"] = meta.Promoted == 0 ? null : meta.Promoted;
        return o;
    }

    /// <summary>The versions of a model that is not open, and the promoted one (0 for none).</summary>
    public static (IReadOnlyList<MicroVersion> Versions, int Promoted) VersionsClosed(string dir)
    {
        var meta = MicroModelContainer.ReadMeta(dir);
        return (meta.Versions, meta.Promoted);
    }

    /// <summary>A version's artifact from a container that is not open, sha-checked.</summary>
    public static byte[] ReadArtifactClosed(string key, string dir, int version, out string sha256)
    {
        var v = MicroModelContainer.ReadMeta(dir).Versions.FirstOrDefault(x => x.Version == version)
                ?? throw new MicroModelException(404, "version_not_found", $"'{key}' has no version {version}");
        sha256 = v.Sha256;
        return MicroModelContainer.ReadVersionBytes(dir, key, v);
    }

    /// <summary>Writes every open model's live weights to its checkpoint (at a tick boundary).</summary>
    public void Checkpoint()
    {
        lock (_lock)
        {
            foreach (var e in _models.Values)
            {
                CheckpointLocked(e);
            }
        }
    }

    /// <summary>
    /// For a copy of a container (a backup): when <paramref name="dir"/> is open here, checkpoints it and holds every
    /// write to it (checkpoints, snapshots, promotions) until the returned hold is disposed, so the copy is one
    /// consistent state. Ticks go on meanwhile; they touch only memory. Null when it is not open (nothing writes it).
    /// Dispose the hold on the thread that took it.
    /// </summary>
    public IDisposable? HoldContainer(string dir)
    {
        dir = Path.GetFullPath(dir).TrimEnd('/', '\\');
        var cmp = OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
        Monitor.Enter(_lock);
        try
        {
            var e = _models.Values.FirstOrDefault(m => string.Equals(Path.GetFullPath(m.Dir).TrimEnd('/', '\\'), dir, cmp));
            if (e is null || _disposed)
            {
                Monitor.Exit(_lock);
                return null;
            }
            CheckpointLocked(e);
            return new Hold(_lock);
        }
        catch
        {
            Monitor.Exit(_lock);
            throw;
        }
    }

    private sealed class Hold(object gate) : IDisposable
    {
        private int _released;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _released, 1) == 0)
            {
                Monitor.Exit(gate);
            }
        }
    }

    /// <summary>Writes one model's live weights to its checkpoint (at a tick boundary).</summary>
    public void Checkpoint(string key)
    {
        lock (_lock)
        {
            CheckpointLocked(Find(key));
        }
    }

    private void CheckpointLocked(Entry e)
    {
        // weights and counters read together at one tick boundary, so the checkpoint's counters are its weights'
        var state = _engine.ReadState(e.Live);
        MicroModelContainer.WriteAtomic(Path.Combine(e.Dir, MicroModelContainer.LiveFile), Artifact(e, 0, state.Network).Write());
        SaveMeta(e, state);
    }

    // ── data plane ──────────────────────────────────────────────────────────────────────────────

    /// <summary>
    /// Resolves a model for a channel: <paramref name="version"/> -1 is the live model, 0 the promoted
    /// version, n version n. The caller's feature schema hash must equal the model's (the interlock: a client
    /// built for other features is refused, never fed wrong inputs).
    /// </summary>
    public MicroBinding Bind(string key, string? schemaHash, int version)
    {
        if (string.IsNullOrEmpty(schemaHash))
        {
            throw new MicroModelException(400, "schema_hash_required", "binding needs the caller's feature schema hash (schema_hash)");
        }
        lock (_lock)
        {
            if (!_models.TryGetValue(key, out var e))
            {
                throw new MicroModelException(404, "micromodel_not_found", $"no micromodel '{key}'");
            }
            if (!FeatureSchemaHash.Matches(e.SchemaHash, schemaHash))
            {
                throw new MicroModelException(409, "schema_mismatch", $"'{key}' was built for feature schema {e.SchemaHash}, not {schemaHash}");
            }
            if (version == MicroWire.Live)
            {
                return new MicroBinding(key, MicroWire.Live, e.Live);
            }
            int n = version == MicroWire.Promoted ? e.Promoted : version;
            if (n == 0)
            {
                throw new MicroModelException(404, "no_promoted_version", $"'{key}' has no promoted version");
            }
            var v = VersionOf(e, n);
            long now = Environment.TickCount64;
            if (e.Frozen.TryGetValue(n, out var held) && !held.Slot.Removed)
            {
                e.Frozen[n] = (held.Slot, now);
                return new MicroBinding(key, n, held.Slot);
            }
            var model = (IMicroModelVector)ReadVersion(e.Dir, key, v).Materialize();
            MicroSlot slot;
            try
            {
                slot = _engine.AddFrozen(model, e.Spec.Device == MicroDevice.Cpu ? MicroDevice.Cpu : MicroDevice.Auto);
            }
            catch (InvalidOperationException ex)
            {
                throw new MicroModelException(409, "placement_impossible", ex.Message);
            }
            e.Frozen[n] = (slot, now);
            _latencyOf.AddOrUpdate(slot, e.Latency);
            while (e.Frozen.Count > Math.Max(1, _options.MaxFrozenPerModel))
            {
                var oldest = e.Frozen.Where(f => f.Key != n).MinBy(f => f.Value.LastBound);
                _engine.Remove(oldest.Value.Slot);
                e.Frozen.Remove(oldest.Key);
            }
            return new MicroBinding(key, n, slot);
        }
    }

    /// <summary>
    /// Runs a tick's work combined with whatever else is queued. Completes when its predictions are written; fails
    /// alone (with <see cref="ArgumentException"/>) when the work could not fit any tick, before any of it ran.
    /// </summary>
    public Task RunAsync(MicroTick tick)
    {
        ArgumentNullException.ThrowIfNull(tick);
        if (_closing)
        {
            return Task.FromException(new MicroModelException(503, "shutting_down", "the server is stopping"));
        }
        var work = new Work(tick, new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously), Stopwatch.GetTimestamp());
        _queue.Enqueue(work);
        Drain();
        return work.Done.Task;
    }

    /// <summary>Tests: holds the combiner (work queues up, as behind a running tick), then releases it to run what queued.</summary>
    internal void HoldCombiner(bool hold)
    {
        if (hold)
        {
            while (Interlocked.CompareExchange(ref _combining, 1, 0) != 0)
            {
                Thread.Yield();
            }
            return;
        }
        Interlocked.Exchange(ref _combining, 0);
        Drain();
    }

    /// <summary>Tests: runs after a batch is put together and before the engine runs it (a model removed in between).</summary>
    internal Action? BeforeEngineRun;

    /// <summary>Runs a tick's work (combined with any queued); returns when it is done.</summary>
    public void Run(MicroTick tick) => RunAsync(tick).GetAwaiter().GetResult();

    /// <summary>
    /// Runs one combined tick when no other thread is, then hands any work still queued to the thread pool instead of
    /// running it here: the caller whose work was in the tick returns at once, never held up running other callers'.
    /// </summary>
    private void Drain()
    {
        if (Interlocked.CompareExchange(ref _combining, 1, 0) != 0)
        {
            return;   // the combiner running now (or the one it hands off to) takes it
        }
        try
        {
            RunOneBatch();
        }
        finally
        {
            // A full fence: the release must be seen before the queue is read again, or a caller that enqueued while
            // this thread ran (and saw the combiner busy) would be left waiting with no combiner to take its work.
            Interlocked.Exchange(ref _combining, 0);
        }
        if (Volatile.Read(ref _carry) is not null || !_queue.IsEmpty)
        {
            ThreadPool.UnsafeQueueUserWorkItem(static h => h.Drain(), this, preferLocal: false);
        }
    }

    private void RunOneBatch()
    {
        _batch.Clear();
        _combined.Clear();
        var budget = _engine.NewBudget();
        while (_batch.Count < 4096)
        {
            Work? w = _carry;
            if (w is not null)
            {
                _carry = null;
            }
            else if (!_queue.TryDequeue(out w))
            {
                break;
            }
            bool fits;
            string? why;
            try
            {
                fits = budget.TryAdd(w.Tick, out why);
            }
            catch (Exception e)
            {
                w.Done.TrySetException(e);   // a model of its own was removed: it alone fails
                continue;
            }
            if (fits)
            {
                _batch.Add(w);
                _combined.AddFrom(w.Tick);
            }
            else if (_batch.Count == 0)
            {
                w.Done.TrySetException(new ArgumentException(why));   // too large for any tick
            }
            else
            {
                _carry = w;   // the next tick starts with it
                break;
            }
        }
        if (_batch.Count == 0)
        {
            return;
        }
        Interlocked.Increment(ref _ticks);
        if (_batch.Count > 1)
        {
            Interlocked.Increment(ref _combinedTicks);
        }
        BeforeEngineRun?.Invoke();
        try
        {
            _engine.Run(_combined);
        }
        catch (InvalidOperationException) when (_batch.Any(w => UsesRemoved(w.Tick)))
        {
            // A model was removed after the batch was checked (deleted, closed, a frozen version let go). The engine
            // checks a tick whole before changing anything, so nothing ran: the callers that used a removed model
            // fail, and the others run as one tick without them.
            var keep = new List<Work>();
            foreach (var w in _batch)
            {
                if (UsesRemoved(w.Tick))
                {
                    w.Done.TrySetException(new MicroModelException(410, "micromodel_gone", "the model was removed while the call waited"));
                }
                else
                {
                    keep.Add(w);
                }
            }
            _batch.Clear();
            _combined.Clear();
            foreach (var w in keep)
            {
                _batch.Add(w);
                _combined.AddFrom(w.Tick);
            }
            if (_batch.Count == 0)
            {
                return;
            }
            try
            {
                _engine.Run(_combined);
            }
            catch (Exception e)
            {
                foreach (var w in _batch)
                {
                    w.Done.TrySetException(e);
                }
                return;
            }
        }
        catch (Exception e)
        {
            // Nothing of the tick ran (the engine checks a tick whole and undoes a failed launch): every caller in it
            // fails, and none is run again on its own (which would apply its work twice).
            foreach (var w in _batch)
            {
                w.Done.TrySetException(e);
            }
            return;
        }
        long end = Stopwatch.GetTimestamp();
        foreach (var w in _batch)
        {
            // a call's time, queueing included, under the first model it used
            var first = w.Tick.Predicts.Count > 0 ? w.Tick.Predicts[0].Slot
                : w.Tick.Observes.Count > 0 ? w.Tick.Observes[0].Slot
                : w.Tick.Trains.Count > 0 ? w.Tick.Trains[0] : null;
            if (first is not null && _latencyOf.TryGetValue(first, out var ring))
            {
                ring.Add((end - w.Enqueued) * 1_000_000 / Stopwatch.Frequency);
            }
            w.Done.TrySetResult();
        }
    }


    private static bool UsesRemoved(MicroTick t) =>
        t.Predicts.Any(p => p.Slot.Removed) || t.Observes.Any(o => o.Slot.Removed) || t.Trains.Any(s => s.Removed);

    // ── persistence ─────────────────────────────────────────────────────────────────────────────

    private Entry Find(string key) =>
        _models.TryGetValue(key, out var e) ? e : throw new MicroModelException(404, "micromodel_not_found", $"no micromodel '{key}'");

    private static MicroVersion VersionOf(Entry e, int version) =>
        e.Versions.FirstOrDefault(v => v.Version == version)
        ?? throw new MicroModelException(404, "version_not_found", $"'{e.Key}' has no version {version}");

    private static MicroModelArtifact Artifact(Entry e, int version, MlpNetwork net)
    {
        var s = e.Spec;
        var d = new MicroModelDescriptor(e.Key, version, MicroModelRuntime.AdaptiveMlp, s.Schema.SchemaId, e.SchemaHash,
            s.Features.Count, s.Outputs.Count, s.Kind, null, null, 0, s.MaxStalenessHours,
            s.Kind == MicroModelOutputKind.BinaryGate ? s.DecisionThreshold : null);
        return new MicroModelArtifact(d, s.Features, s.Outputs, net, null);
    }

    private void SaveMeta(Entry e) => SaveMeta(e, null);

    private static void SaveMeta(Entry e, MicroSlotState? state)
    {
        var b = e.Live.Book!;
        var (observed, steps, ema, growths) = state is { } st ? (st.Observed, st.Steps, st.ErrorEma, st.Growths)
            : e.Saved.Observed >= 0 ? (e.Saved.Observed, e.Saved.Steps, b.ErrorEma, b.Growths) : (b.Observed, b.Steps, b.ErrorEma, b.Growths);
        var o = new JsonObject
        {
            ["created"] = e.CreatedUtc.ToString("O"),
            ["promoted"] = e.Promoted,
            ["versions"] = new JsonArray(e.Versions.Select(v => (JsonNode?)VersionJson(e.Key, v)).ToArray()),
            ["counters"] = new JsonObject
            {
                ["observed"] = observed,
                ["steps"] = steps,
                ["error_ema"] = double.IsNaN(ema) ? null : ema,
                ["growths"] = growths,
            },
        };
        MicroModelContainer.WriteAtomic(Path.Combine(e.Dir, MicroModelContainer.Meta), MicroModelContainer.Utf8(o));
        if (state is { } written)
        {
            e.Saved = (written.Observed, written.Steps);
        }
    }

    /// <summary>
    /// Stops taking work, lets the ticks already queued finish, waits for their training, checkpoints every model
    /// (so the checkpoint is the state after the last tick) and frees the engine when the host made it. A server
    /// closes its streams before this.
    /// </summary>
    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed || _closing)
            {
                return;
            }
            _closing = true;
        }
        _checkpointTimer?.Dispose();
        var until = DateTime.UtcNow.AddSeconds(10);
        while ((Volatile.Read(ref _combining) != 0 || Volatile.Read(ref _carry) is not null || !_queue.IsEmpty) && DateTime.UtcNow < until)
        {
            if (Interlocked.CompareExchange(ref _combining, 1, 0) == 0)
            {
                try
                {
                    RunOneBatch();
                }
                finally
                {
                    Interlocked.Exchange(ref _combining, 0);
                }
            }
            else
            {
                Thread.Sleep(1);
            }
        }
        lock (_lock)
        {
            try
            {
                _engine.Quiesce();
                foreach (var e in _models.Values)
                {
                    CheckpointLocked(e);
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or ObjectDisposedException)
            {
                Console.Error.WriteLine($"[micromodels] checkpoint on shutdown failed: {e.Message}");
            }
            _disposed = true;
        }
        if (_ownsEngine)
        {
            _engine.Dispose();
        }
    }
}

/// <summary>The last latencies of a model's ticks (microseconds, from the caller's request to its predictions), for its p50 and p99.</summary>
internal sealed class LatencyRing
{
    private readonly long[] _us = new long[1024];
    private int _n, _at;

    public void Add(long us)
    {
        lock (_us)
        {
            _us[_at] = us;
            _at = (_at + 1) % _us.Length;
            _n = Math.Min(_n + 1, _us.Length);
        }
    }

    public (long P50, long P99, int Samples) Percentiles()
    {
        long[] v;
        lock (_us)
        {
            v = _us.AsSpan(0, _n).ToArray();
        }
        if (v.Length == 0)
        {
            return (0, 0, 0);
        }
        Array.Sort(v);
        return (v[(v.Length - 1) / 2], v[Math.Min(v.Length - 1, (int)Math.Ceiling(v.Length * 0.99) - 1)], v.Length);
    }
}
