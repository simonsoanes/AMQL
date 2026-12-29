using System.Runtime.CompilerServices;
using Amql.Inference;
using Amql.MicroModel.Engine;
using Amql.MicroModel.Hosting;
using Amql.Vindex3;

namespace Amql.Server;

/// <summary>Where a served model is in its life. Requests are served only in <see cref="Loaded"/>; a
/// request for a model in any other state waits for (or starts) the load it needs, except
/// <see cref="Waiting"/>, which answers at once.</summary>
public enum ModelState
{
    /// <summary>Listed, nothing held: the next request (or <c>POST …/load</c>) loads it.</summary>
    Unloaded,

    /// <summary>Its engines are being built (and its cluster formed); requests wait for this one load.</summary>
    Loading,

    /// <summary>Serving.</summary>
    Loaded,

    /// <summary>Taking no new requests; freed once those in flight have finished.</summary>
    Unloading,

    /// <summary>The last load failed (a model with no distribution); <see cref="ServedModel.Error"/> says why.
    /// The next request tries the load again.</summary>
    Failed,

    /// <summary>A distributed model that is wanted but not formed (its nodes cannot be reached, refuse, or
    /// lack room; or its cluster ended): the server tries again in the background, and a request gets 503
    /// <c>model_waiting_for_cluster</c> at once.</summary>
    Waiting,
}

/// <summary>Turns a model's settings into a loaded <see cref="ModelHost"/>.</summary>
public interface IModelLoader
{
    /// <summary>The container the model is served from (a 4-bit copy is resolved, and built the first time, here).</summary>
    string ResolvePath(ConfiguredModel spec);

    /// <summary>Loads (and warms) the model from <paramref name="path"/>; <paramref name="sessions"/> is the
    /// distributed engine's session factory, or null for the local one.</summary>
    ModelHost Load(ConfiguredModel spec, string path, Func<ComponentOpPlan, OperandStore, DecodeSession>? sessions);
}

/// <summary>The loader amql-server uses: <c>--gpu-format</c>, the container's shipped adapters (unless the
/// model names its own) and the bare <c>--adapter</c> lists, warmed unless <c>--no-warm</c>.</summary>
public sealed class LocalModelLoader(string? gpuFormat = null, IReadOnlyList<(string? Id, string[] Dirs)>? extraAdapters = null, bool warm = true)
    : IModelLoader
{
    public string ResolvePath(ConfiguredModel spec)
    {
        string path = Resolved(spec);
        if (!Path.GetFullPath(path).Equals(Path.GetFullPath(spec.Path), StringComparison.OrdinalIgnoreCase))
        {
            ModelSettings.Carry(spec.Path, path);   // the copy is served as its original says
        }
        return path;
    }

    // About what its weights take: the container's files, without states kept there.
    private static long WeightBytes(string path)
    {
        try
        {
            return Directory.Exists(path) ? new DirectoryInfo(path).EnumerateFiles().Sum(f => f.Length) +
                new DirectoryInfo(path).EnumerateDirectories().Where(d => d.Name != "kv-cache").Sum(d => d.EnumerateFiles("*", SearchOption.AllDirectories).Sum(f => f.Length)) : 0;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return 0;
        }
    }

    private string Resolved(ConfiguredModel spec) => MicroModelContainer.Is(spec.Path) ? spec.Path : (spec.Format ?? gpuFormat) switch
    {
        "nvfp4" => Amql.Merge.Fp4Cache.Resolve(spec.Path, Amql.Merge.Fp4Format.Nvfp4, line => Console.WriteLine($"  {spec.Id}: {line}")),
        "mxfp4" => Amql.Merge.Fp4Cache.Resolve(spec.Path, Amql.Merge.Fp4Format.Mxfp4, line => Console.WriteLine($"  {spec.Id}: {line}")),
        _ => spec.Path,
    };

    public ModelHost Load(ConfiguredModel spec, string path, Func<ComponentOpPlan, OperandStore, DecodeSession>? sessions)
    {
        Console.WriteLine($"loading {spec.Id} from {path} …");
        BatchScheduler.MakeRoom(WeightBytes(path));
        // A model given no adapters runs the ones its container carries; "adapters": [] runs none.
        // Adapters changed while it served are its whole list: --adapter's are not added again.
        var adapters = (spec.Adapters ?? Amql.Entail.ShippedAdapters.List(path).ToList())
            .Concat(spec.ExactAdapters ? [] : (extraAdapters ?? []).Where(a => a.Id is null || a.Id == spec.Id).SelectMany(a => a.Dirs)).ToList();
        var host = ModelHost.Load(spec.Id, path, adapters, spec.Defaults, spec.KvDir, spec.Context, sessions, spec.Loras, spec.Trained);
        if (warm)
        {
            try
            {
                host.Warm();
            }
            catch
            {
                host.Dispose();
                throw;
            }
        }
        return host;
    }
}

/// <summary>One node of a distribution as its model reports it (<c>cluster.nodes</c>).</summary>
/// <param name="State"><c>ready</c>, <c>lost</c>, <c>unreachable</c>, <c>refused</c> or <c>failed</c>; null before anything is known.</param>
/// <param name="Capacity">What the node gives the model: the distribution's figure, else what it offered or was planned for.</param>
/// <param name="Bytes">What it holds of the model while formed.</param>
public sealed record ClusterNodeReport(string? State, string? Error, long? Capacity, long? Bytes);

/// <summary>One model the server lists: its settings, its state and, while loaded, its engines. Every
/// field that changes is read and written under <see cref="Sync"/>.</summary>
public sealed class ServedModel
{
    internal readonly object Sync = new();

    internal ServedModel(ConfiguredModel spec) => Spec = spec;

    public string Id => Spec.Id;

    /// <summary>What loading it (again) uses.</summary>
    public ConfiguredModel Spec { get; internal set; }

    public ModelState State { get; internal set; }

    /// <summary>Why it failed (state <see cref="ModelState.Failed"/>) or why it is waiting; null otherwise.</summary>
    public string? Error { get; internal set; }

    /// <summary>Its engines while loaded (or unloading, for the requests still in flight).</summary>
    public ModelHost? Host
    {
        get => _host;
        internal set
        {
            _host = value;
            if (value is not null)
            {
                value.Served = this;
            }
        }
    }

    private ModelHost? _host;

    /// <summary>Weights trained in the server and not saved, held while the model is not loaded (an unload, a
    /// reload to put them in): its next load builds its weights with them, over the same container. Under
    /// <see cref="Sync"/>.</summary>
    internal TrainedWeights? Trained { get; set; }

    /// <summary>What it served when it was last loaded; null before its first load.</summary>
    public Capability? Capabilities { get; internal set; }

    /// <summary>Its notes from its last load.</summary>
    public IReadOnlyList<string> Notes { get; internal set; } = Array.Empty<string>();

    /// <summary>Its cluster while it is loaded with a distribution.</summary>
    public IDistributedModel? Cluster { get; internal set; }

    /// <summary>Requests holding it now.</summary>
    public int InFlight { get; internal set; }
    internal ModelHost? Retired;
    internal int RetiredReaders;

    /// <summary>Its container is a micromodel (<see cref="MicroModelContainer"/>): loading it opens it in the registry's
    /// <see cref="ModelRegistry.MicroHost"/>, and the inference endpoints refuse it.
    /// The answer is kept for the path it was read for (a request does not read the index each time).</summary>
    public bool IsMicromodel
    {
        get
        {
            var known = _micro;
            string path = Spec.Path;
            if (known is not null && known.Value.Path == path)
            {
                return known.Value.Is;
            }
            bool isMicro = MicroModelContainer.Is(path);
            if (Directory.Exists(path))
            {
                _micro = (path, isMicro);   // a container not there yet is asked again
            }
            return isMicro;
        }
    }

    private volatile StrongBox<(string Path, bool Is)>? _microBox;
    private (string Path, bool Is)? _micro
    {
        get => _microBox?.Value;
        set => _microBox = value is { } v ? new StrongBox<(string Path, bool Is)>(v) : null;
    }

    public DateTime LastUsedUtc { get; internal set; } = DateTime.UtcNow;

    public DateTime? LoadedUtc { get; internal set; }

    /// <summary>Asked to be loaded and not unloaded since: a distributed model that is wanted is kept trying
    /// for (desired state); the state file records it for every model.</summary>
    public bool Wanted { get; internal set; }

    // ── its cluster's formation (a model with a distribution) ──

    /// <summary>Attempts to form its cluster since it last began waiting (or the attempt it took).</summary>
    public int ClusterAttempts { get; internal set; }

    /// <summary>When the next attempt is due, while waiting.</summary>
    public DateTime? NextAttemptUtc { get; internal set; }

    /// <summary>Why the last attempt failed, or why the cluster ended.</summary>
    public string? ClusterLastError { get; internal set; }

    /// <summary>When the cluster's current state began.</summary>
    public DateTime ClusterSinceUtc { get; internal set; } = DateTime.UtcNow;

    /// <summary>The last failure cannot heal by waiting (retried at the slowest rate).</summary>
    public bool ClusterRefused { get; internal set; }

    /// <summary>Each node by address, as last seen (a probe, a formed cluster, a failure).</summary>
    public IReadOnlyDictionary<string, ClusterNodeReport> ClusterNodes { get; internal set; } = new Dictionary<string, ClusterNodeReport>();

    /// <summary>A background attempt to form it is under way (it stays <see cref="ModelState.Waiting"/> meanwhile).</summary>
    public bool Attempting { get; internal set; }

    internal CancellationTokenSource? RetryTimer;
    internal string? LastLogged;
    internal string? LastReachability;

    /// <summary>The load or unload under way, which requests wait on.</summary>
    internal Task? Transition;

    /// <summary>Completed when the last request in flight ends while unloading.</summary>
    internal TaskCompletionSource? Drained;

    /// <summary>Set while the model's container is being updated in place (<see cref="ModelRegistry.UpdateFilesAsync"/>):
    /// requests wait on it instead of loading the files being replaced.</summary>
    internal TaskCompletionSource? Held;

    /// <summary>Deleted: no new request reaches it; it goes once unloaded.</summary>
    internal bool Removed;
}

/// <summary>A request's hold on a loaded model: while any is held the model is not freed. Disposing it
/// (at the end of the response) releases the hold.</summary>
public sealed class ModelLease : IDisposable
{
    private readonly ModelRegistry _registry;
    private int _released;

    internal ModelLease(ModelRegistry registry, ServedModel model, ModelHost host)
    {
        _registry = registry;
        Model = model;
        Host = host;
    }

    public ServedModel Model { get; }
    public ModelHost Host { get; }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _released, 1) == 0)
        {
            _registry.Release(Model, Host);
        }
    }
}

/// <summary>
/// The models amql-server lists, loaded and unloaded while it runs. <c>--model</c> and <c>--config</c>
/// fill it at start; <c>PUT</c>/<c>DELETE /v1/models/{id}</c> and <c>…/load</c>, <c>…/unload</c> change it.
/// A model with a distribution loads through the cluster backend (formed at load, released at unload);
/// one without loads on this host as it always has.
/// <para>Unloading never frees engines a request is using: the model takes no new requests (they wait,
/// then load it again), and is freed when the last one in flight ends. A request for an unloaded or
/// failed model loads it; concurrent requests wait for that one load.</para>
/// <para>A distributed model is desired state (docs/tensor-parallel.md, "Operating a cluster"): once asked
/// to load it stays wanted until it is unloaded, deleted or its distribution removed. While wanted and
/// not formed it is <see cref="ModelState.Waiting"/> and is tried again in the background (1 s doubling to
/// 30 s, with jitter; a refusal that waiting cannot heal at 30 s); a cluster that ends puts it back to
/// waiting, and the retry forms it again without any request.</para>
/// </summary>
public sealed partial class ModelRegistry : IClusterHost, IAsyncDisposable
{
    private readonly List<ServedModel> _models = new();
    private readonly IModelLoader _loader;
    private readonly Dictionary<string, ConfiguredModel> _startSpecs = new(StringComparer.Ordinal);
    private readonly HashSet<string> _removedStart = new(StringComparer.Ordinal);
    private volatile bool _disposing;
    private readonly Lazy<MicroModelHost> _microHost;

    /// <summary>How often a loaded micromodel that learnt since its last checkpoint is written to its container
    /// (<c>--micro-checkpoint</c>, default 60 s; zero: only at snapshots, closes, backups and the server's end).</summary>
    public static TimeSpan MicroCheckpointInterval { get; set; } = TimeSpan.FromSeconds(60);

    /// <summary>The micromodel engine, made when the first micromodel loads: its GPU pool's device budget is at most
    /// 1 GiB and at most <c>--gpu-memory</c> (0 there, or <c>--cpu</c>: micromodels run on the CPU).</summary>
    private static MicroModelHost MakeMicroHost()
    {
        long budget = 1L << 30;
        var gpu = GpuMode.Auto;
        if (Amql.Inference.ComputeBudget.GpuMemoryBytes is { } g)
        {
            budget = Math.Min(budget, g);
            if (g == 0)
            {
                gpu = GpuMode.Off;
            }
        }
        var engine = new MicroModelEngine(new MicroEngineOptions { Gpu = gpu, GpuMemoryBudget = Math.Max(budget, 1) });
        return new MicroModelHost(engine, new MicroHostOptions { CheckpointInterval = MicroCheckpointInterval }, ownsEngine: true);
    }

    /// <summary>
    /// For a hand-over to a successor process: every open micromodel is checkpointed and closed in the engine, so
    /// nothing writes its container after this, and the successor (which may start before this process has fully
    /// exited) opens each from its final state. The list still shows them loaded, so the state file the successor
    /// reads brings them back loaded. Returns how many were closed.
    /// </summary>
    public int CloseMicromodelsForHandover()
    {
        if (!_microHost.IsValueCreated)
        {
            return 0;
        }
        int closed = 0;
        foreach (var key in _microHost.Value.Keys)
        {
            if (_microHost.Value.Close(key))
            {
                closed++;
            }
        }
        return closed;
    }

    /// <summary>
    /// Writes every loaded model's kept conversations to disk for the process that takes over (models that keep them:
    /// <c>--kv-restart</c>, <c>--kv-disk</c>), before it starts, so it finds them when it loads. A model whose state
    /// cannot be written is logged and left: its prompts are read again. Returns how many conversations were written.
    /// </summary>
    public int SaveConversationsForHandover()
    {
        int saved = 0;
        foreach (var m in Models)
        {
            ModelHost? host;
            lock (m.Sync)
            {
                host = m.State == ModelState.Loaded ? m.Host : null;
            }
            try
            {
                saved += host?.SaveKept() ?? 0;
            }
            catch (Exception e)
            {
                Log($"{m.Id}: its kept conversations could not be saved for the successor: {e.Message}");
            }
        }
        return saved;
    }

    /// <summary>Holds a loaded micromodel's container still for a copy (checkpointed first); null for anything else.</summary>
    public IDisposable? HoldMicromodel(string path) =>
        _microHost.IsValueCreated && MicroModelContainer.Is(path) ? _microHost.Value.HoldContainer(path) : null;

    /// <summary>Whether a micromodel has ever loaded here (the engine exists).</summary>
    public bool MicroHostMade => _microHost.IsValueCreated;

    /// <summary>Where the micromodels this registry lists run when loaded: one engine (and GPU pool) for all of them,
    /// made when the first one loads.</summary>
    public MicroModelHost MicroHost => _microHost.Value;

    /// <summary>Writes every loaded micromodel's live weights to its container (a tick boundary): before a backup, so the
    /// copy holds the weights as of now. Nothing when none has loaded.</summary>
    public void CheckpointMicromodels()
    {
        if (_microHost.IsValueCreated)
        {
            _microHost.Value.Checkpoint();
        }
    }

    public ModelRegistry(IModelLoader loader, IClusterBackend? backend = null, ClusterKeyRing? keys = null)
    {
        _loader = loader;
        _microHost = new(MakeMicroHost, LazyThreadSafetyMode.ExecutionAndPublication);
        Backend = backend ?? ClusterBackends.Create();
        Keys = keys ?? new ClusterKeyRing();
        _idleTimer = new Timer(_ => _ = ReleaseIdleAsync(), null, IdleCheck, IdleCheck);
    }

    public IClusterBackend Backend { get; }
    public ClusterKeyRing Keys { get; }

    /// <summary>This server's name for itself that stays the same across its restarts, given to the nodes it
    /// coordinates (a node still holding a shard of this server's previous life frees it at the next join):
    /// <c>--cluster-name</c>, else the machine's name and the server's HTTP addresses. Null: none.</summary>
    public string? Lineage { get; set; }

    /// <summary>Where run-time changes are kept across restarts (<c>--state</c>); null: nowhere.</summary>
    public ServerStateFile? StateFile { get; set; }

    /// <summary>The server's peers (<see cref="PeerList"/>): the list saved at run time goes in the state file with the
    /// models. Null: no peers recorded.</summary>
    public PeerList? Peers { get; set; }

    /// <summary>What the models' conversations go to other servers through, and come from them: given to every model
    /// loaded and to be loaded. Null: they stay here.</summary>
    internal KvPeers? KvPeers
    {
        get => _kvPeers;
        set
        {
            _kvPeers = value;
            foreach (var m in Models)
            {
                Share(m.Host);
            }
        }
    }

    private KvPeers? _kvPeers;

    /// <summary>What hands replies to the server's peers, and takes theirs. Null: every reply is written here.</summary>
    internal ReplyPeers? ReplyPeers { get; set; }

    private void Share(ModelHost? host)
    {
        if (_kvPeers is { } peers)
        {
            host?.UsePeers(peers);
        }
    }

    /// <summary>Leaves the loaded models' kept conversations with a peer before the process that takes over starts
    /// (<see cref="Server.KvPeers"/>): it, or the peer, goes on from them, and what a peer has is not written to disk.
    /// Returns how many a peer keeps now.</summary>
    internal async Task<int> HandConversationsToPeersAsync(TimeSpan within)
    {
        var clock = System.Diagnostics.Stopwatch.StartNew();
        int handed = 0;
        foreach (var m in Models)
        {
            ModelHost? host;
            lock (m.Sync)
            {
                host = m.State == ModelState.Loaded ? m.Host : null;
            }
            if (host is null || within - clock.Elapsed is var left && left <= TimeSpan.Zero)
            {
                continue;
            }
            try
            {
                handed += await host.HandOverAsync(within - clock.Elapsed);
            }
            catch (Exception e)
            {
                Log($"{m.Id}: its kept conversations could not be left with a peer: {e.Message}");
            }
        }
        return handed;
    }

    /// <summary>The retry's first wait and its longest (tests shorten them).</summary>
    public TimeSpan RetryFirst { get; set; } = TimeSpan.FromSeconds(1);
    public TimeSpan RetryLongest { get; set; } = TimeSpan.FromSeconds(30);

    /// <summary>The models in the order they were added (a snapshot).</summary>
    public IReadOnlyList<ServedModel> Models
    {
        get
        {
            lock (_models)
            {
                return _models.Where(m => !m.Removed).ToList();
            }
        }
    }

    public ServedModel? Find(string id)
    {
        lock (_models)
        {
            return _models.FirstOrDefault(m => m.Id == id && !m.Removed);
        }
    }

    /// <summary>Lists a model, unloaded, or loaded with <paramref name="loaded"/> (already built by the caller).</summary>
    public ServedModel Add(ConfiguredModel spec, ModelHost? loaded = null)
    {
        spec = ModelAdapters.With(spec);
        var m = new ServedModel(spec);
        if (loaded is not null)
        {
            loaded.ContainerFolder = spec.Path;
            Share(loaded);
            m.Host = loaded;
            m.State = ModelState.Loaded;
            m.Capabilities = loaded.Capabilities;
            m.Notes = loaded.Notes;
            m.LoadedUtc = DateTime.UtcNow;
            m.Wanted = true;
        }
        lock (_models)
        {
            if (_models.Any(x => x.Id == spec.Id && !x.Removed))
            {
                throw new ApiException(409, $"a model with the id '{spec.Id}' is already listed", code: "model_exists");
            }
            _models.Add(m);
        }
        return m;
    }

    /// <summary>Lists a model of the start settings (<c>--model</c>, <c>--config</c>): the state file records
    /// it only when it changes at run time.</summary>
    public ServedModel AddFromStart(ConfiguredModel spec)
    {
        var m = Add(spec);
        lock (_models)
        {
            _startSpecs[spec.Id] = m.Spec;
        }
        return m;
    }

    /// <summary>Records a start model the state file says was deleted at run time (it is not listed).</summary>
    public void ForgetStart(string id)
    {
        lock (_models)
        {
            _removedStart.Add(id);
        }
    }

    /// <summary>Replaces a listed model's settings before anything loaded it (the state file's, at start).</summary>
    public void Respec(ServedModel m, ConfiguredModel spec)
    {
        lock (m.Sync)
        {
            m.Spec = spec;
        }
    }

    /// <summary>Points a model at another folder of the same container (a new version of it) without touching
    /// what is loaded: the next load reads the new folder.</summary>
    public void Repath(ServedModel m, string path)
    {
        lock (m.Sync)
        {
            m.Spec = m.Spec with { Path = path };
        }
        SaveState();
    }

    /// <summary>Replaces a model's settings as they stand (a container update that also changes its adapter lists).</summary>
    internal void Rewrite(ServedModel m, ConfiguredModel spec)
    {
        lock (m.Sync)
        {
            m.Spec = spec;
        }
        ModelAdapters.Record(spec, onlyIfRecorded: true);   // an adapter folded in or dropped is not run again beside it
        SaveState();
    }

    /// <summary>Records the adapters a loaded model runs now (changed while it serves), so loading it again,
    /// here or after a restart, runs the same ones and no others.</summary>
    /// <param name="off">Changes the list of its adapters switched off, when given.</param>
    public void Readapt(ServedModel m, ModelHost host, Func<IReadOnlyList<OffAdapter>, IReadOnlyList<OffAdapter>>? off = null)
    {
        ConfiguredModel spec;
        lock (m.Sync)
        {
            m.Spec = spec = m.Spec with { Adapters = host.AdapterDirs.ToList(), ExactAdapters = true, Loras = host.LoraSpecs,
                Off = off is null ? m.Spec.Off : off(m.Spec.Off ?? []) };
        }
        ModelAdapters.Record(spec);
        SaveState();
    }

    /// <summary>The folder a model's settings are loaded from (a 4-bit copy built beside the container the first time).</summary>
    public string ResolvePath(ConfiguredModel spec) => _loader.ResolvePath(spec);

    /// <summary>The settings an already-loaded host was loaded with, so it can be loaded again.</summary>
    public static ConfiguredModel SpecOf(ModelHost host) => new(host.Id, host.Path, host.AdapterDirs, host.OwnDefaults)
    {
        KvDir = host.KvDir,
        Context = host.Context,
        ExactAdapters = true,
        Loras = host.LoraSpecs,
    };

    /// <summary>Adds a model, or replaces the settings of a listed one; a loaded one is unloaded (after its
    /// requests in flight) and the next load uses the new settings. Whether it was added.</summary>
    public async Task<(ServedModel Model, bool Created)> PutAsync(ConfiguredModel spec, CancellationToken cancel)
    {
        spec = ModelAdapters.With(spec);
        ServedModel? existing;
        lock (_models)
        {
            existing = _models.FirstOrDefault(m => m.Id == spec.Id && !m.Removed);
            if (existing is null)
            {
                var m = new ServedModel(spec);
                _models.Add(m);
                _removedStart.Remove(spec.Id);
            }
        }
        if (existing is null)
        {
            SaveState();
            return (Find(spec.Id)!, true);
        }
        await ReplaceSpecAsync(existing, _ => spec, cancel);
        return (existing, false);
    }

    /// <summary>Sets or clears a model's distribution; a loaded model is unloaded so that its next load
    /// uses it (released from its old cluster, or its local engines freed). A wanted model is formed again
    /// with the new distribution in the background; removing the distribution ends the wanting.</summary>
    public Task SetDistributionAsync(ServedModel m, ClusterSpec? distribution, CancellationToken cancel) =>
        ReplaceSpecAsync(m, spec => spec with { Distribution = distribution }, cancel);

    private async Task ReplaceSpecAsync(ServedModel m, Func<ConfiguredModel, ConfiguredModel> change, CancellationToken cancel)
    {
        // The settings change first: any load from here on (a request arriving while the old engines
        // drain) uses the new ones.
        lock (m.Sync)
        {
            m.Spec = change(m.Spec);
            if (m.Spec.Distribution is null)
            {
                m.Wanted = false;   // removing the distribution ends the wanting
            }
            m.ClusterNodes = new Dictionary<string, ClusterNodeReport>();
        }
        await UnloadAsync(m, ifIdle: false, cancel);
        lock (m.Sync)
        {
            if (m.State == ModelState.Failed)
            {
                m.State = ModelState.Unloaded;
                m.Error = null;
            }
            if (m.State == ModelState.Unloaded && m.Wanted && m.Spec.Distribution is not null && !m.Removed)
            {
                // Still wanted: formed again over the new distribution, in the background.
                m.ClusterAttempts = 0;
                m.ClusterRefused = false;
                m.LastLogged = null;
                m.LastReachability = null;
                EnterWaiting(m, null);
                BeginAttempt(m);
            }
        }
        SaveState();
    }

    /// <summary>Unlists a model: new requests get 404, those in flight finish, then it is freed (and its
    /// cluster released). False when there is no such model.</summary>
    public async Task<bool> RemoveAsync(string id, CancellationToken cancel)
    {
        ServedModel? m;
        lock (_models)
        {
            m = _models.FirstOrDefault(x => x.Id == id && !x.Removed);
            if (m is null)
            {
                return false;
            }
            lock (m.Sync)
            {
                m.Removed = true;
                m.Wanted = false;
            }
            if (_startSpecs.Remove(id))
            {
                _removedStart.Add(id);
            }
        }
        await UnloadAsync(m, ifIdle: false, cancel);
        lock (_models)
        {
            _models.Remove(m);
        }
        SaveState();
        return true;
    }

    /// <summary>Holds the model for a request, loading it first when it is not loaded (one load, however
    /// many requests wait on it). Throws 503 <c>model_load_failed</c> when the load it waited on failed,
    /// 503 <c>model_waiting_for_cluster</c> (with <c>Retry-After</c>) when the model is waiting for its
    /// cluster, 404 when the model was deleted meanwhile.</summary>
    public Task<ModelLease> AcquireAsync(ServedModel m, CancellationToken cancel) => AcquireAsync(m, cancel, micro: false);

    /// <param name="micro">Whether a micromodel may be held (to load it: such a lease has no <see cref="ModelLease.Host"/>).
    /// Otherwise a micromodel is refused with 400 <c>model_is_micromodel</c>: it has no inference engines.</param>
    private async Task<ModelLease> AcquireAsync(ServedModel m, CancellationToken cancel, bool micro)
    {
        bool started = false;
        while (true)
        {
            Task wait;
            bool loading;
            lock (m.Sync)
            {
                if (m.Removed)
                {
                    throw NotFound(m.Id);
                }
                if (!micro && m.IsMicromodel)
                {
                    // refused before anything is loaded: a chat or embeddings request never opens a micromodel
                    throw new ApiException(400, $"'{m.Id}' is a micromodel: it is used through /amql/micromodels/{m.Id} (docs/micromodels.md)",
                        code: "model_is_micromodel", param: "model");
                }
                if (m.Held is { } held)
                {
                    // Its container is being updated, or an idle adapter change (when=idle) is waiting for the
                    // replies in flight to end: wait for it, then serve. The model stays loaded for the change.
                    wait = held.Task;
                    loading = false;
                    goto Wait;
                }
                switch (m.State)
                {
                    case ModelState.Loaded:
                        m.InFlight++;
                        m.LastUsedUtc = DateTime.UtcNow;
                        return new ModelLease(this, m, m.Host!);
                    case ModelState.Waiting:
                        throw WaitingFor(m);
                    case ModelState.Unloaded or ModelState.Failed:
                        StartLoad(m);
                        started = true;
                        break;
                }
                wait = m.Transition!;
                loading = m.State == ModelState.Loading;
            }
            Wait:
            if (started)
            {
                SaveState();
                started = false;
            }
            await wait.WaitAsync(cancel);
            if (loading)
            {
                lock (m.Sync)
                {
                    if (m.State == ModelState.Failed)
                    {
                        throw LoadFailed(m);
                    }
                }
            }
        }
    }

    /// <summary>Runs an adapter change once the model is idle (<c>when=idle</c>, docs/server.md): new requests
    /// wait as during a reload (the same <see cref="ServedModel.Held"/> hold), the change runs when no reply is
    /// in flight, then they are released. The model stays loaded throughout. 409 <c>model_busy</c> when it is
    /// not idle within <paramref name="within"/> — the change is not run then, so the adapters and the
    /// fingerprint are left as they were. The caller holds the per-model adapter gate, so no other adapter
    /// change races it; the requests it waits for are generations, which take no such gate.</summary>
    public async Task<T> ChangeWhenIdleAsync<T>(ServedModel m, TimeSpan within, Func<ModelHost, Task<T>> change, CancellationToken cancel)
    {
        var held = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        TaskCompletionSource? drained = null;
        ModelHost host;
        lock (m.Sync)
        {
            if (m.Removed)
            {
                throw NotFound(m.Id);
            }
            if (m.State != ModelState.Loaded || m.Host is null)
            {
                throw new ApiException(409, $"the model '{m.Id}' is not loaded: load it first", code: "model_not_loaded");
            }
            if (m.Held is not null)
            {
                throw new ApiException(409, $"the model '{m.Id}' is already being updated", code: "model_updating");
            }
            host = m.Host;
            m.Held = held;   // new requests wait on this until the change is done
            if (m.InFlight > 0)
            {
                drained = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                m.Drained = drained;   // Release signals it when the last reply in flight ends
            }
        }
        try
        {
            if (drained is not null)
            {
                var done = await Task.WhenAny(drained.Task, Task.Delay(within, cancel));
                if (done != drained.Task)
                {
                    cancel.ThrowIfCancellationRequested();
                    throw new ApiException(409, $"the model '{m.Id}' still had a reply in flight after {within.TotalSeconds:0.#} s", code: "model_busy");
                }
            }
            return await change(host);
        }
        finally
        {
            lock (m.Sync)
            {
                if (ReferenceEquals(m.Held, held))
                {
                    m.Held = null;
                }
                if (m.State == ModelState.Loaded && drained is not null && ReferenceEquals(m.Drained, drained))
                {
                    m.Drained = null;
                }
            }
            held.TrySetResult();   // release the requests that waited
        }
    }

    /// <summary>Loads the model if it is not loaded, and waits until it is. A waiting model is tried now.
    /// Throws as <see cref="AcquireAsync"/>.</summary>
    public async Task LoadAsync(ServedModel m, CancellationToken cancel)
    {
        await RetryNowAsync(m, cancel);
        using var lease = await AcquireAsync(m, cancel, micro: true);
    }

    /// <summary>Makes a distributed model wanted and, when it is waiting, tries to form it now (cancelling the
    /// scheduled attempt), waiting for that attempt; an unloaded one starts loading. Nothing for a model
    /// already loaded or one without a distribution.</summary>
    public async Task RetryNowAsync(ServedModel m, CancellationToken cancel)
    {
        Task? wait = null;
        lock (m.Sync)
        {
            if (m.Removed || m.Spec.Distribution is null)
            {
                return;
            }
            switch (m.State)
            {
                case ModelState.Waiting:
                    m.Wanted = true;
                    if (!m.Attempting)
                    {
                        BeginAttempt(m);
                    }
                    wait = m.Transition;
                    break;
                case ModelState.Unloaded or ModelState.Failed:
                    StartLoad(m);
                    wait = m.Transition;
                    break;
                case ModelState.Loading:
                    wait = m.Transition;
                    break;
            }
        }
        SaveState();
        if (wait is not null)
        {
            try
            {
                await wait.WaitAsync(cancel);
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                // The attempt reports through the model's state.
            }
        }
    }

    /// <summary>Frees the model's engines (and releases its cluster), keeping it listed. It takes no new
    /// requests from now on and is freed when those in flight have ended; with <paramref name="ifIdle"/>
    /// it is refused (409 <c>model_busy</c>) while any are. A model loading is unloaded once loaded; one
    /// waiting stops waiting. With <paramref name="endWanting"/> (an operator's unload) a distributed model
    /// is no longer tried for.</summary>
    public async Task UnloadAsync(ServedModel m, bool ifIdle, CancellationToken cancel, bool endWanting = false)
    {
        if (endWanting)
        {
            lock (m.Sync)
            {
                m.Wanted = false;
            }
            SaveState();
        }
        while (true)
        {
            Task wait;
            bool done;
            lock (m.Sync)
            {
                switch (m.State)
                {
                    case ModelState.Unloaded or ModelState.Failed:
                        return;
                    case ModelState.Waiting:
                        CancelRetry(m);
                        if (!m.Attempting)
                        {
                            m.State = ModelState.Unloaded;
                            m.Error = null;
                            m.NextAttemptUtc = null;
                            m.ClusterSinceUtc = DateTime.UtcNow;
                            return;
                        }
                        // An attempt is forming it: it gives up what it formed when the model is no longer wanted,
                        // deleted or respecified; otherwise it is loaded and unloaded on the next turn.
                        done = false;
                        wait = m.Transition!;
                        break;
                    case ModelState.Loaded:
                        if (ifIdle && m.InFlight > 0)
                        {
                            throw new ApiException(409, $"the model '{m.Id}' has {m.InFlight} request(s) in flight", code: "model_busy");
                        }
                        BeginUnload(m, null);
                        done = true;
                        wait = m.Transition!;
                        break;
                    case ModelState.Unloading:
                        done = true;
                        wait = m.Transition!;
                        break;
                    default:   // loading: unload what it loads
                        done = false;
                        wait = m.Transition!;
                        break;
                }
            }
            await wait.WaitAsync(cancel);
            if (done)
            {
                return;
            }
        }
    }

    /// <summary>
    /// Replaces the files of a container that <paramref name="models"/> are served from, with as short an outage as
    /// the engines allow: each model stops taking new requests (they wait, they are not refused), finishes those in
    /// flight and is unloaded; <paramref name="replace"/> swaps the files; the models that were loaded (or loading)
    /// are loaded again from the new files and warmed. When a load fails, every model is unloaded,
    /// <paramref name="rollback"/> puts the old files back, those models are loaded again from them and the failure
    /// is thrown (422 <c>update_failed</c>). Answers how long requests were held, the outage.
    /// </summary>
    public async Task<TimeSpan> UpdateFilesAsync(IReadOnlyList<ServedModel> models, Func<Task> replace, Func<Task> rollback,
        CancellationToken cancel)
    {
        var loaded = new List<ServedModel>();
        foreach (var m in models)
        {
            lock (m.Sync)
            {
                if (m.Held is not null)
                {
                    throw new ApiException(409, $"the model '{m.Id}' is already being updated", code: "model_updating");
                }
                m.Held = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                if (m.State is ModelState.Loaded or ModelState.Loading || (m.State == ModelState.Waiting && m.Wanted))
                {
                    loaded.Add(m);
                }
            }
        }
        var started = System.Diagnostics.Stopwatch.StartNew();
        try
        {
            foreach (var m in models)
            {
                await UnloadAsync(m, ifIdle: false, CancellationToken.None);
            }
            Log($"update: {string.Join(", ", models.Select(m => m.Id))} drained and unloaded in {started.ElapsedMilliseconds} ms");
            try
            {
                await replace();
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                // The files could not be swapped (the replace put the old ones back): serve those again.
                string? again = await ReloadAsync(loaded);
                throw new ApiException(500, $"the container's files could not be swapped ({e.Message}); the models " +
                    (again is null ? "are serving the previous files again" : $"could not be reloaded: {again}"), "server_error", "update_swap_failed");
            }
            if (await ReloadAsync(loaded) is { } failure)
            {
                foreach (var m in models)
                {
                    await UnloadAsync(m, ifIdle: false, CancellationToken.None);
                }
                await rollback();
                string? again = await ReloadAsync(loaded);
                throw new ApiException(422, $"the updated container did not load ({failure}); the previous files were put back" +
                    (again is null ? " and the models reloaded from them" : $", but reloading them failed too: {again}"),
                    code: "update_failed");
            }
            Log($"update: {string.Join(", ", models.Select(m => m.Id))} serving the new files after {started.ElapsedMilliseconds} ms");
            return started.Elapsed;
        }
        finally
        {
            foreach (var m in models)
            {
                TaskCompletionSource? held;
                lock (m.Sync)
                {
                    held = m.Held;
                    m.Held = null;
                }
                held?.TrySetResult();
            }
            SaveState();
        }
    }

    /// <summary>
    /// Loads a model again with <paramref name="next"/> as its trained weights (null: none), for a model that cannot
    /// swap its weights while it serves (ModelHost.InSitu.cs): requests wait meanwhile, as for a container update, and
    /// a failed load puts the weights it had back. Answers how long requests were held.
    /// </summary>
    internal Task<TimeSpan> ReloadTrainedAsync(ServedModel m, TrainedWeights? next, CancellationToken cancel)
    {
        TrainedWeights? previous = null;
        return UpdateFilesAsync([m], () =>
        {
            lock (m.Sync)
            {
                previous = m.Trained;
                m.Trained = next;
            }
            return Task.CompletedTask;
        }, () =>
        {
            lock (m.Sync)
            {
                m.Trained = previous;
            }
            return Task.CompletedTask;
        }, cancel);
    }

    // Loads each model, bypassing the hold that keeps requests off it; the first failure, or null.
    private async Task<string?> ReloadAsync(IReadOnlyList<ServedModel> models)
    {
        string? failure = null;
        foreach (var m in models)
        {
            Task wait;
            lock (m.Sync)
            {
                if (m.Removed)
                {
                    continue;
                }
                if (m.State is ModelState.Unloaded or ModelState.Failed)
                {
                    StartLoad(m);
                }
                wait = m.Transition ?? Task.CompletedTask;
            }
            try
            {
                await wait;
            }
            catch (Exception e)
            {
                failure ??= $"{m.Id}: {e.Message}";
            }
            lock (m.Sync)
            {
                if (m.State == ModelState.Failed)
                {
                    failure ??= $"{m.Id}: {m.Error}";
                }
            }
        }
        return failure;
    }

    /// <summary>Unloads the least recently used local model with no request in flight; its id, or null.</summary>
    public async Task<string?> UnloadIdleModelAsync(CancellationToken cancel)
    {
        foreach (var m in Models.Where(Idle).OrderBy(m => m.LastUsedUtc))
        {
            try
            {
                await UnloadAsync(m, ifIdle: true, cancel);
                Log($"{m.Id}: unloaded to make room for a cluster this host joins");
                return m.Id;
            }
            catch (ApiException e) when (e.Code == "model_busy")
            {
                // A request arrived meanwhile: the next one.
            }
        }
        return null;

        static bool Idle(ServedModel m)
        {
            lock (m.Sync)
            {
                // A model trained in the server's process is in use for as long as the run goes.
                return m.State == ModelState.Loaded && m.Cluster is null && m.InFlight == 0 && m.Host is not { TrainsInSitu: true };
            }
        }
    }

    internal void Release(ServedModel m, ModelHost host)
    {
        lock (m.Sync)
        {
            if (!ReferenceEquals(m.Retired, host) || --m.RetiredReaders != 0)
            {
                Finish();
                return;
            }
        }
        // Keep this lease counted until teardown completes so unload waits too.
        try { host.Dispose(); }
        catch (Exception ex) { ServerApp.Log($"retiring {m.Id}: {ex.Message}"); }
        lock (m.Sync)
        {
            m.Retired = null;
            Finish();
        }

        void Finish()
        {
            m.InFlight--;
            m.LastUsedUtc = DateTime.UtcNow;
            if (m.InFlight == 0)
            {
                m.Drained?.TrySetResult();
            }
        }
    }

    // Under m.Sync: a load a caller waits for (state Loading).
    private void StartLoad(ServedModel m)
    {
        CancelRetry(m);
        m.State = ModelState.Loading;
        m.Error = null;
        m.Wanted = true;
        var spec = m.Spec;
        if (spec.Distribution is not null)
        {
            m.ClusterSinceUtc = DateTime.UtcNow;
            m.ClusterAttempts = 0;
        }
        m.Transition = Task.Run(() => LoadCore(m, spec, background: false));
    }

    // Under m.Sync, state Waiting: an attempt in the background; the model stays Waiting (requests get 503).
    private void BeginAttempt(ServedModel m)
    {
        CancelRetry(m);
        m.Attempting = true;
        m.NextAttemptUtc = null;
        var spec = m.Spec;
        m.Transition = Task.Run(() => LoadCore(m, spec, background: true));
    }

    // Under m.Sync.
    private void EnterWaiting(ServedModel m, string? error)
    {
        if (m.State != ModelState.Waiting)
        {
            m.ClusterSinceUtc = DateTime.UtcNow;
        }
        m.State = ModelState.Waiting;
        m.Error = error;
    }

    // Under m.Sync.
    private static void CancelRetry(ServedModel m)
    {
        if (m.RetryTimer is { } timer)
        {
            m.RetryTimer = null;
            timer.Cancel();
        }
    }

    /// <summary>How long to wait before attempt number <paramref name="failures"/> + 1: 1 s doubling to 30 s
    /// (the longest at once for a refusal waiting cannot heal), ±20% jitter so nodes restarted together
    /// are not all asked at the same instant.</summary>
    internal TimeSpan RetryDelay(int failures, bool refused)
    {
        double first = RetryFirst.TotalSeconds, longest = RetryLongest.TotalSeconds;
        double seconds = refused ? longest : Math.Min(longest, first * Math.Pow(2, Math.Max(0, failures - 1)));
        return TimeSpan.FromSeconds(seconds * (0.8 + 0.4 * Random.Shared.NextDouble()));
    }

    // Under m.Sync, state Waiting.
    private void ScheduleRetry(ServedModel m)
    {
        CancelRetry(m);
        if (_disposing)
        {
            return;
        }
        var delay = RetryDelay(m.ClusterAttempts, m.ClusterRefused);
        m.NextAttemptUtc = DateTime.UtcNow + delay;
        var timer = new CancellationTokenSource();
        m.RetryTimer = timer;
        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(delay, timer.Token);
                lock (m.Sync)
                {
                    if (m.RetryTimer != timer || m.State != ModelState.Waiting || !m.Wanted || m.Removed || m.Attempting || _disposing)
                    {
                        return;
                    }
                    m.RetryTimer = null;
                    BeginAttempt(m);
                }
            }
            catch (OperationCanceledException)
            {
                // Cancelled: tried now, unloaded, or replaced.
            }
            catch (Exception e)
            {
                Log($"{m.Id}: the cluster retry failed: {e.Message}");
            }
        });
    }

    private async Task LoadCore(ServedModel m, ConfiguredModel spec, bool background)
    {
        try
        {
            await LoadCoreInner(m, spec, background);
        }
        catch (Exception e)
        {
            // Nothing escapes a load (a pool thread): the model reports it.
            Log($"{m.Id}: the load failed unexpectedly: {e}");
            lock (m.Sync)
            {
                m.Attempting = false;
                if (m.State is ModelState.Loading or ModelState.Waiting)
                {
                    if (spec.Distribution is not null && m.Wanted && !m.Removed)
                    {
                        m.ClusterLastError = e.Message;
                        EnterWaiting(m, e.Message);
                        ScheduleRetry(m);
                    }
                    else
                    {
                        m.State = ModelState.Failed;
                        m.Error = e.Message;
                    }
                }
            }
        }
    }

    private async Task LoadCoreInner(ServedModel m, ConfiguredModel spec, bool background)
    {
        if (MicroModelContainer.Is(spec.Path))
        {
            LoadMicro(m, spec);
            return;
        }
        IDistributedModel? cluster = null;
        ModelHost? host = null;
        string? endedEarly = null;
        try
        {
            string path = _loader.ResolvePath(spec);
            // The length the container's settings ask for, where neither the server's entry nor its command line gives one.
            var context = spec.Context ?? (ContextExtension.Requested is null ? ModelSettings.Load(path).Context : null);
            if (spec.Distribution is { } d)
            {
                lock (m.Sync)
                {
                    m.ClusterAttempts++;
                }
                if (!Backend.Available)
                {
                    throw new ClusterException(NoClusterBackend.ReasonOf(Backend), lasting: true);
                }
                // Its LoRAs, composed and checked here before any node is asked: one that cannot go in never forms a cluster.
                WeightPatch? loras;
                try
                {
                    loras = ModelHost.DistributedLoraPatch(path, context, spec.Loras);
                }
                catch (Exception e) when (e is LoraMergeException or InvalidDataException or IOException or ContainerException)
                {
                    throw new ClusterException($"its LoRA adapters cannot be added: {e.Message}", lasting: true);
                }
                var key = d.ResolveKey(Keys);
                await ProbeFirstAsync(m, d, key, path);
                if (!background)
                {
                    Log($"{spec.Id}: forming its cluster over {string.Join(", ", d.Nodes.Select(n => n.Address))}");
                }
                cluster = await Backend.FormAsync(new ClusterFormRequest(spec.Id, path, context, d.Context, d.Nodes, d.Capacity, key,
                    ModelHost.DeviceGate) { Lineage = Lineage, Patch = loras }, CancellationToken.None);
                var formed = cluster;
                cluster.Ended += reason =>
                {
                    try
                    {
                        lock (m.Sync)
                        {
                            if (m.Cluster != formed)
                            {
                                endedEarly ??= reason;
                                return;
                            }
                        }
                        OnClusterEnded(m, formed, reason);
                    }
                    catch (Exception e)
                    {
                        Log($"{m.Id}: taking its cluster's end failed: {e.Message}");
                    }
                };
            }
            TrainedWeights? trained;
            lock (m.Sync)
            {
                trained = cluster is null ? m.Trained : null;
                m.Trained = null;
            }
            host = _loader.Load(spec with { Context = context, Trained = trained }, path, cluster is null ? null : cluster.CreateSession);
            host.ContainerFolder = spec.Path;
            if (cluster is { RunsOnBatchScheduler: true } && host.Generator?.Batch is null)
            {
                throw new ClusterException("a distributed model is served by the batch scheduler alone, and this one " +
                    (host.Generator is { } g ? $"would not batch ({g.BatchRefusal})" : "does not generate (only chat models run across nodes)"),
                    lasting: true);
            }
        }
        catch (Exception e)
        {
            try
            {
                host?.Dispose();
            }
            catch (Exception freeing)
            {
                Log($"{spec.Id}: freeing a failed load failed: {freeing.Message}");
            }
            if (cluster is not null)
            {
                await ReleaseCluster(spec.Id, cluster);
            }
            Failed(m, spec, e);
            return;
        }

        bool unwanted;
        string? ended;
        lock (m.Sync)
        {
            m.Attempting = false;
            unwanted = m.Removed || _disposing || (spec.Distribution is not null && !m.Wanted) || !ReferenceEquals(spec, m.Spec) && background;
            if (!unwanted)
            {
                Share(host);
                m.Host = host;
                m.Cluster = cluster;
                m.Capabilities = host.Capabilities;
                m.Notes = host.Notes;
                m.State = ModelState.Loaded;
                m.Error = null;
                m.LoadedUtc = m.LastUsedUtc = DateTime.UtcNow;
                if (cluster is not null)
                {
                    m.ClusterSinceUtc = DateTime.UtcNow;
                    m.ClusterLastError = null;
                    m.ClusterRefused = false;
                    m.NextAttemptUtc = null;
                    m.LastLogged = null;
                    m.ClusterNodes = NodesOf(spec.Distribution!, cluster, m.ClusterNodes);
                }
            }
            else
            {
                m.State = ModelState.Unloaded;
                m.Error = null;
                m.NextAttemptUtc = null;
            }
            ended = endedEarly;
        }
        if (unwanted)
        {
            host.Dispose();
            if (cluster is not null)
            {
                await ReleaseCluster(spec.Id, cluster);
            }
            return;
        }
        Log($"{spec.Id}: loaded{(cluster is null ? "" : $" across {cluster.Nodes.Count} nodes")}");
        if (ended is not null)
        {
            OnClusterEnded(m, cluster!, ended);
        }
    }

    /// <summary>Loads a micromodel: its container opened in <see cref="MicroHost"/> under the model's id.</summary>
    private void LoadMicro(ServedModel m, ConfiguredModel spec)
    {
        try
        {
            if (spec.Distribution is not null)
            {
                throw new InvalidOperationException("a micromodel runs on one server: it has no distribution");
            }
            MicroHost.Open(spec.Id, spec.Path);
        }
        catch (Exception e) when (e is MicroModelException or InvalidOperationException or IOException or InvalidDataException or
                                       UnauthorizedAccessException or System.Text.Json.JsonException or ArgumentException)
        {
            Failed(m, spec, e);
            return;
        }
        bool unwanted;
        lock (m.Sync)
        {
            m.Attempting = false;
            unwanted = m.Removed || _disposing;
            if (!unwanted)
            {
                var slot = MicroHost.Describe(spec.Id)["live"]?["device"]?.GetValue<string>();
                m.Host = null;
                m.Capabilities = Capability.Micromodel;
                m.Notes = [$"micromodel on the {slot?.ToUpperInvariant() ?? "CPU"}"];
                m.State = ModelState.Loaded;
                m.Error = null;
                m.LoadedUtc = m.LastUsedUtc = DateTime.UtcNow;
            }
            else
            {
                m.State = ModelState.Unloaded;
                m.Error = null;
            }
        }
        if (unwanted)
        {
            MicroHost.Close(spec.Id);
            return;
        }
        Log($"{spec.Id}: loaded (micromodel)");
    }

    /// <summary>A load or an attempt failed: a wanted distributed model waits (and is tried again), any other fails.</summary>
    private void Failed(ServedModel m, ConfiguredModel spec, Exception e)
    {
        bool refused = e is ClusterException { Lasting: true };
        string? node = (e as ClusterException)?.Node;
        lock (m.Sync)
        {
            m.Attempting = false;
            if (spec.Distribution is not null && m.Wanted && !m.Removed && !_disposing)
            {
                // Logged when the reason changes, not at every attempt.
                if (m.LastLogged != e.Message)
                {
                    m.LastLogged = e.Message;
                    Log($"{spec.Id}: waiting for its cluster{(refused ? " (refused: an operator must change a node or this host)" : "")}: {e.Message}");
                }
                m.ClusterLastError = e.Message;
                m.ClusterRefused = refused;
                if (node is not null)
                {
                    var nodes = new Dictionary<string, ClusterNodeReport>(m.ClusterNodes);
                    var was = nodes.GetValueOrDefault(node);
                    nodes[node] = new ClusterNodeReport(refused ? "refused" : "failed", e.Message, was?.Capacity, null);
                    m.ClusterNodes = nodes;
                }
                EnterWaiting(m, e.Message);
                ScheduleRetry(m);
            }
            else if (spec.Distribution is not null && (!m.Wanted || m.Removed || _disposing))
            {
                m.State = ModelState.Unloaded;
                m.Error = null;
            }
            else
            {
                Log($"{spec.Id}: load failed: {e.Message}");
                m.State = ModelState.Failed;
                m.Error = e.Message;
            }
        }
    }

    /// <summary>Asks the distribution's nodes what they are before forming (when the backend can): a node
    /// that cannot be reached or refuses is reported, and the attempt ends there. A change in the nodes'
    /// reachability is logged once.</summary>
    private async Task ProbeFirstAsync(ServedModel m, ClusterSpec d, ClusterKey key, string path)
    {
        IReadOnlyList<ClusterProbe>? probes;
        try
        {
            probes = await Backend.ProbeAsync(d.Nodes.Select(n => n.Address).ToList(), key, path, CancellationToken.None);
        }
        catch (NotSupportedException)
        {
            probes = null;
        }
        if (probes is null)
        {
            return;
        }
        var nodes = new Dictionary<string, ClusterNodeReport>();
        foreach (var (peer, probe) in d.Nodes.Zip(probes))
        {
            nodes[peer.Address] = new ClusterNodeReport(probe.State, probe.Error, peer.Capacity ?? probe.CapacityBytes, null);
        }
        string reachability = string.Join(", ", probes.Select(p => $"{p.Address} {p.State}"));
        lock (m.Sync)
        {
            m.ClusterNodes = nodes;
            if (m.LastReachability != reachability)
            {
                if (m.LastReachability is not null || probes.Any(p => p.State != "ready"))
                {
                    Log($"{m.Id}: its nodes: {string.Join("; ", probes.Select(p => $"{p.Address} {p.State}{(p.Error is null ? "" : $" ({p.Error})")}"))}");
                }
                m.LastReachability = reachability;
            }
        }
        var down = probes.Where(p => p.State != "ready").ToList();
        if (down.Count > 0)
        {
            bool refused = down.Any(p => p.State == "refused");
            throw new ClusterException(string.Join("; ", down.Select(p => $"{p.Address} {(p.State == "unreachable" ? "cannot be reached" : "refused")}: {p.Error}")),
                lasting: refused);
        }
    }

    /// <summary>Each node of a formed cluster, by the distribution's address.</summary>
    private static Dictionary<string, ClusterNodeReport> NodesOf(ClusterSpec d, IDistributedModel cluster, IReadOnlyDictionary<string, ClusterNodeReport> before)
    {
        var nodes = new Dictionary<string, ClusterNodeReport>();
        var states = cluster.Nodes;
        for (int i = 0; i < d.Nodes.Count; i++)
        {
            var peer = d.Nodes[i];
            var state = i + 1 < states.Count ? states[i + 1] : null;
            nodes[peer.Address] = new ClusterNodeReport(state?.State ?? before.GetValueOrDefault(peer.Address)?.State, null,
                peer.Capacity ?? state?.Capacity, state?.BytesHeld);
        }
        return nodes;
    }

    /// <summary>The cluster of a loaded model ended on its own (a link dropped, a member left): the model is
    /// unloaded after its requests in flight (which fail with the engine's error) and, still wanted, goes back
    /// to waiting: the retry forms it again when every node is back.</summary>
    private void OnClusterEnded(ServedModel m, IDistributedModel cluster, string reason)
    {
        lock (m.Sync)
        {
            if (m.Cluster != cluster || m.State != ModelState.Loaded)
            {
                return;
            }
            Log($"{m.Id}: its cluster ended: {reason}");
            try
            {
                if (m.Spec.Distribution is { } d)
                {
                    m.ClusterNodes = NodesOf(d, cluster, m.ClusterNodes);
                }
            }
            catch (Exception)
            {
                // The report keeps what it had.
            }
            BeginUnload(m, $"cluster ended: {reason}");
        }
    }

    // Under m.Sync, in state Loaded.
    private void BeginUnload(ServedModel m, string? failure)
    {
        m.State = ModelState.Unloading;
        // A concurrent idle change may already be waiting on the same readers.
        m.Drained = m.InFlight == 0 ? null : m.Drained is { Task.IsCompleted: false } pending
            ? pending : new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var drained = m.Drained?.Task ?? Task.CompletedTask;
        m.Transition = Task.Run(() => UnloadCore(m, drained, failure));
    }

    private async Task UnloadCore(ServedModel m, Task drained, string? failure)
    {
        await drained;
        ModelHost? host;
        IDistributedModel? cluster;
        lock (m.Sync)
        {
            host = m.Host;
            cluster = m.Cluster;
        }
        try
        {
            // Weights trained in the server and not saved go to its next load over the same container
            // (ModelHost.InSitu.cs); a load over other weights drops them.
            if (host?.TrainedState is { } trained)
            {
                lock (m.Sync)
                {
                    m.Trained = trained;
                }
            }
            host?.Dispose();
            if (host is null && _microHost.IsValueCreated)
            {
                // a micromodel: checkpointed and let go (its container stays)
                _microHost.Value.Close(m.Id);
            }
        }
        catch (Exception e)
        {
            Log($"{m.Id}: freeing its engines failed: {e.Message}");
        }
        if (cluster is not null)
        {
            await ReleaseCluster(m.Id, cluster);
        }
        bool waiting;
        lock (m.Sync)
        {
            m.Host = null;
            m.Cluster = null;
            m.Drained = null;
            m.LoadedUtc = null;
            waiting = failure is not null && m.Spec.Distribution is not null && m.Wanted && !m.Removed && !_disposing;
            if (waiting)
            {
                m.ClusterAttempts = 0;
                m.ClusterLastError = failure;
                m.ClusterRefused = false;
                m.LastLogged = null;
                EnterWaiting(m, failure);
                ScheduleRetry(m);
            }
            else
            {
                m.State = failure is null ? ModelState.Unloaded : ModelState.Failed;
                m.Error = failure;
                if (cluster is not null)
                {
                    m.ClusterSinceUtc = DateTime.UtcNow;
                }
            }
        }
        Log($"{m.Id}: unloaded{(failure is null ? "" : $" ({failure})")}{(waiting ? "; waiting for its cluster, retried in the background" : "")}");
    }

    private static async Task ReleaseCluster(string id, IDistributedModel cluster)
    {
        try
        {
            await cluster.ReleaseAsync(CancellationToken.None);
        }
        catch (Exception e)
        {
            Log($"{id}: releasing its cluster failed: {e.Message}");
        }
        try
        {
            await cluster.DisposeAsync();
        }
        catch (Exception e)
        {
            Log($"{id}: closing its cluster failed: {e.Message}");
        }
    }

    // ── the state file ──────────────────────────────────────────────────

    /// <summary>What the state file holds now: every model (start models only with their wanting, unless
    /// changed at run time) and the start models deleted.</summary>
    public ServerState CurrentState()
    {
        List<ServedModel> models;
        Dictionary<string, ConfiguredModel> start;
        List<string> removed;
        lock (_models)
        {
            models = _models.Where(m => !m.Removed).ToList();
            start = new Dictionary<string, ConfiguredModel>(_startSpecs, StringComparer.Ordinal);
            removed = _removedStart.Order(StringComparer.Ordinal).ToList();
        }
        var entries = new List<StateEntry>();
        foreach (var m in models)
        {
            ConfiguredModel spec;
            bool wanted;
            lock (m.Sync)
            {
                (spec, wanted) = (m.Spec, m.Wanted);
            }
            bool fromStart = start.TryGetValue(m.Id, out var given);
            bool changed = !fromStart || Same(given!, spec) is false;
            entries.Add(new StateEntry(m.Id, fromStart, changed ? spec : null, wanted));
        }
        return new ServerState(entries, removed, Peers?.Saved);

        static bool Same(ConfiguredModel a, ConfiguredModel b) =>
            ServerConfig.ToJson(a, out bool ka).ToJsonString() == ServerConfig.ToJson(b, out bool kb).ToJsonString() &&
            ka == kb && ReferenceEquals(a.Distribution?.Key, b.Distribution?.Key);
    }

    /// <summary>Writes the state file (when there is one and something changed). Never throws: false when it could
    /// not be written (logged), true otherwise.</summary>
    public bool SaveState()
    {
        if (StateFile is not { } file || _disposing)
        {
            return true;
        }
        try
        {
            return file.Write(CurrentState());
        }
        catch (Exception e)
        {
            Log($"state file {file.Path}: not written: {e.Message}");
            return false;
        }
    }

    // ── errors ──────────────────────────────────────────────────────────

    internal static ApiException NotFound(string id) =>
        new(404, $"The model '{id}' does not exist", code: "model_not_found", param: "model");

    private static ApiException LoadFailed(ServedModel m) =>
        new(503, $"the model '{m.Id}' could not be loaded: {m.Error}", "server_error", "model_load_failed");

    /// <summary>503 for a model waiting for its cluster: the reason, and when the next attempt is due.</summary>
    internal static ApiException WaitingFor(ServedModel m)
    {
        // Under m.Sync.
        int after = m.NextAttemptUtc is { } next ? Math.Max(1, (int)Math.Ceiling((next - DateTime.UtcNow).TotalSeconds)) : 1;
        return new ApiException(503, $"the model '{m.Id}' is waiting for its cluster: {m.Error ?? m.ClusterLastError ?? "forming"}", "server_error",
            "model_waiting_for_cluster") { RetryAfterSeconds = after };
    }

    private static void Log(string line) => Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} {line}");

    /// <summary>Unloads every model (after its requests) and releases every cluster, at shutdown. What is
    /// wanted stays wanted in the state file: the next start brings it back.</summary>
    public async ValueTask DisposeAsync()
    {
        SaveState();
        _disposing = true;
        _idleTimer.Dispose();
        foreach (var m in Models)
        {
            lock (m.Sync)
            {
                CancelRetry(m);
            }
        }
        foreach (var m in Models)
        {
            try
            {
                await UnloadAsync(m, ifIdle: false, CancellationToken.None);
            }
            catch (Exception e)
            {
                Log($"{m.Id}: unloading at shutdown failed: {e.Message}");
            }
        }
        if (_microHost.IsValueCreated)
        {
            _microHost.Value.Dispose();
        }
    }
}
