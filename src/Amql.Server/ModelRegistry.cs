using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Server;

/// <summary>Where a served model is in its life. Requests are served only in <see cref="Loaded"/>; a
/// request for a model in any other state waits for (or starts) the load it needs.</summary>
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

    /// <summary>The last load failed, or its cluster ended; <see cref="ServedModel.Error"/> says why. The
    /// next request tries the load again.</summary>
    Failed,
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
    public string ResolvePath(ConfiguredModel spec) => (spec.Format ?? gpuFormat) switch
    {
        "nvfp4" => Amql.Merge.Fp4Cache.Resolve(spec.Path, Amql.Merge.Fp4Format.Nvfp4, line => Console.WriteLine($"  {spec.Id}: {line}")),
        "mxfp4" => Amql.Merge.Fp4Cache.Resolve(spec.Path, Amql.Merge.Fp4Format.Mxfp4, line => Console.WriteLine($"  {spec.Id}: {line}")),
        _ => spec.Path,
    };

    public ModelHost Load(ConfiguredModel spec, string path, Func<ComponentOpPlan, OperandStore, DecodeSession>? sessions)
    {
        Console.WriteLine($"loading {spec.Id} from {path} …");
        // A model given no adapters runs the ones its container carries; "adapters": [] runs none.
        var adapters = (spec.Adapters ?? Amql.Entail.ShippedAdapters.List(path).ToList())
            .Concat((extraAdapters ?? []).Where(a => a.Id is null || a.Id == spec.Id).SelectMany(a => a.Dirs)).ToList();
        var host = ModelHost.Load(spec.Id, path, adapters, spec.Defaults, spec.KvDir, spec.Context, sessions);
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

    /// <summary>Why it failed (state <see cref="ModelState.Failed"/>); null otherwise.</summary>
    public string? Error { get; internal set; }

    /// <summary>Its engines while loaded (or unloading, for the requests still in flight).</summary>
    public ModelHost? Host { get; internal set; }

    /// <summary>What it served when it was last loaded; null before its first load.</summary>
    public Capability? Capabilities { get; internal set; }

    /// <summary>Its notes from its last load.</summary>
    public IReadOnlyList<string> Notes { get; internal set; } = Array.Empty<string>();

    /// <summary>Its cluster while it is loaded with a distribution.</summary>
    public IDistributedModel? Cluster { get; internal set; }

    /// <summary>Requests holding it now.</summary>
    public int InFlight { get; internal set; }

    public DateTime LastUsedUtc { get; internal set; } = DateTime.UtcNow;

    public DateTime? LoadedUtc { get; internal set; }

    /// <summary>The load or unload under way, which requests wait on.</summary>
    internal Task? Transition;

    /// <summary>Completed when the last request in flight ends while unloading.</summary>
    internal TaskCompletionSource? Drained;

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
            _registry.Release(Model);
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
/// </summary>
public sealed class ModelRegistry : IClusterHost, IAsyncDisposable
{
    private readonly List<ServedModel> _models = new();
    private readonly IModelLoader _loader;

    public ModelRegistry(IModelLoader loader, IClusterBackend? backend = null, ClusterKeyRing? keys = null)
    {
        _loader = loader;
        Backend = backend ?? ClusterBackends.Create();
        Keys = keys ?? new ClusterKeyRing();
    }

    public IClusterBackend Backend { get; }
    public ClusterKeyRing Keys { get; }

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
        var m = new ServedModel(spec);
        if (loaded is not null)
        {
            m.Host = loaded;
            m.State = ModelState.Loaded;
            m.Capabilities = loaded.Capabilities;
            m.Notes = loaded.Notes;
            m.LoadedUtc = DateTime.UtcNow;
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

    /// <summary>The settings an already-loaded host was loaded with, so it can be loaded again.</summary>
    public static ConfiguredModel SpecOf(ModelHost host) => new(host.Id, host.Path, host.AdapterDirs, host.Defaults)
    {
        KvDir = host.KvDir,
        Context = host.Context,
    };

    /// <summary>Adds a model, or replaces the settings of a listed one; a loaded one is unloaded (after its
    /// requests in flight) and the next load uses the new settings. Whether it was added.</summary>
    public async Task<(ServedModel Model, bool Created)> PutAsync(ConfiguredModel spec, CancellationToken cancel)
    {
        ServedModel? existing;
        lock (_models)
        {
            existing = _models.FirstOrDefault(m => m.Id == spec.Id && !m.Removed);
            if (existing is null)
            {
                var m = new ServedModel(spec);
                _models.Add(m);
                return (m, true);
            }
        }
        await ReplaceSpecAsync(existing, _ => spec, cancel);
        return (existing, false);
    }

    /// <summary>Sets or clears a model's distribution; a loaded model is unloaded so that its next load
    /// uses it (released from its old cluster, or its local engines freed).</summary>
    public Task SetDistributionAsync(ServedModel m, ClusterSpec? distribution, CancellationToken cancel) =>
        ReplaceSpecAsync(m, spec => spec with { Distribution = distribution }, cancel);

    private async Task ReplaceSpecAsync(ServedModel m, Func<ConfiguredModel, ConfiguredModel> change, CancellationToken cancel)
    {
        // The settings change first: any load from here on (a request arriving while the old engines
        // drain) uses the new ones.
        lock (m.Sync)
        {
            m.Spec = change(m.Spec);
        }
        await UnloadAsync(m, ifIdle: false, cancel);
        lock (m.Sync)
        {
            if (m.State == ModelState.Failed)
            {
                m.State = ModelState.Unloaded;
                m.Error = null;
            }
        }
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
            }
        }
        await UnloadAsync(m, ifIdle: false, cancel);
        lock (_models)
        {
            _models.Remove(m);
        }
        return true;
    }

    /// <summary>Holds the model for a request, loading it first when it is not loaded (one load, however
    /// many requests wait on it). Throws 503 <c>model_load_failed</c> when the load it waited on failed,
    /// 404 when the model was deleted meanwhile.</summary>
    public async Task<ModelLease> AcquireAsync(ServedModel m, CancellationToken cancel)
    {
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
                switch (m.State)
                {
                    case ModelState.Loaded:
                        m.InFlight++;
                        m.LastUsedUtc = DateTime.UtcNow;
                        return new ModelLease(this, m, m.Host!);
                    case ModelState.Unloaded or ModelState.Failed:
                        StartLoad(m);
                        break;
                }
                wait = m.Transition!;
                loading = m.State == ModelState.Loading;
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

    /// <summary>Loads the model if it is not loaded, and waits until it is. Throws as <see cref="AcquireAsync"/>.</summary>
    public async Task LoadAsync(ServedModel m, CancellationToken cancel)
    {
        using var lease = await AcquireAsync(m, cancel);
    }

    /// <summary>Frees the model's engines (and releases its cluster), keeping it listed. It takes no new
    /// requests from now on and is freed when those in flight have ended; with <paramref name="ifIdle"/>
    /// it is refused (409 <c>model_busy</c>) while any are. A model loading is unloaded once loaded.</summary>
    public async Task UnloadAsync(ServedModel m, bool ifIdle, CancellationToken cancel)
    {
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
                    case ModelState.Loaded:
                        if (ifIdle && m.InFlight > 0)
                        {
                            throw new ApiException(409, $"the model '{m.Id}' has {m.InFlight} request(s) in flight", code: "model_busy");
                        }
                        BeginUnload(m, null);
                        done = true;
                        break;
                    case ModelState.Unloading:
                        done = true;
                        break;
                    default:   // loading: unload what it loads
                        done = false;
                        break;
                }
                wait = m.Transition!;
            }
            await wait.WaitAsync(cancel);
            if (done)
            {
                return;
            }
        }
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
                return m.State == ModelState.Loaded && m.Cluster is null && m.InFlight == 0;
            }
        }
    }

    internal void Release(ServedModel m)
    {
        lock (m.Sync)
        {
            m.InFlight--;
            if (m.InFlight == 0)
            {
                m.Drained?.TrySetResult();
            }
        }
    }

    // Under m.Sync.
    private void StartLoad(ServedModel m)
    {
        m.State = ModelState.Loading;
        m.Error = null;
        var spec = m.Spec;
        m.Transition = Task.Run(() => LoadCore(m, spec));
    }

    private async Task LoadCore(ServedModel m, ConfiguredModel spec)
    {
        IDistributedModel? cluster = null;
        ModelHost? host = null;
        string? endedEarly = null;
        try
        {
            string path = _loader.ResolvePath(spec);
            if (spec.Distribution is { } d)
            {
                if (!Backend.Available)
                {
                    throw new ClusterException(NoClusterBackend.ReasonOf(Backend));
                }
                var key = d.ResolveKey(Keys);
                Log($"{spec.Id}: forming its cluster over {string.Join(", ", d.Nodes.Select(n => n.Address))}");
                cluster = await Backend.FormAsync(new ClusterFormRequest(spec.Id, path, spec.Context, d.Context, d.Nodes, d.Capacity, key,
                    ModelHost.DeviceGate), CancellationToken.None);
                var formed = cluster;
                cluster.Ended += reason =>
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
                };
            }
            host = _loader.Load(spec, path, cluster is null ? null : cluster.CreateSession);
            if (cluster is { RunsOnBatchScheduler: true } && host.Generator?.Batch is null)
            {
                throw new ClusterException("a distributed model is served by the batch scheduler alone, and this one " +
                    (host.Generator is { } g ? $"would not batch ({g.BatchRefusal})" : "does not generate (only chat models run across nodes)"));
            }
        }
        catch (Exception e)
        {
            host?.Dispose();
            if (cluster is not null)
            {
                await ReleaseCluster(spec.Id, cluster);
            }
            Log($"{spec.Id}: load failed: {e.Message}");
            lock (m.Sync)
            {
                m.State = ModelState.Failed;
                m.Error = e.Message;
            }
            return;
        }

        bool removed;
        string? ended;
        lock (m.Sync)
        {
            removed = m.Removed;
            if (!removed)
            {
                m.Host = host;
                m.Cluster = cluster;
                m.Capabilities = host.Capabilities;
                m.Notes = host.Notes;
                m.State = ModelState.Loaded;
                m.LoadedUtc = m.LastUsedUtc = DateTime.UtcNow;
            }
            else
            {
                m.State = ModelState.Unloaded;
            }
            ended = endedEarly;
        }
        if (removed)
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

    /// <summary>The cluster of a loaded model ended on its own (a link dropped, a member left): the model is
    /// unloaded after its requests in flight and marked failed with the reason; its next request forms the
    /// cluster again.</summary>
    private void OnClusterEnded(ServedModel m, IDistributedModel cluster, string reason)
    {
        lock (m.Sync)
        {
            if (m.Cluster != cluster || m.State != ModelState.Loaded)
            {
                return;
            }
            Log($"{m.Id}: its cluster ended: {reason}");
            BeginUnload(m, $"cluster ended: {reason}");
        }
    }

    // Under m.Sync, in state Loaded.
    private void BeginUnload(ServedModel m, string? failure)
    {
        m.State = ModelState.Unloading;
        m.Drained = m.InFlight > 0 ? new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously) : null;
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
            host?.Dispose();
        }
        catch (Exception e)
        {
            Log($"{m.Id}: freeing its engines failed: {e.Message}");
        }
        if (cluster is not null)
        {
            await ReleaseCluster(m.Id, cluster);
        }
        lock (m.Sync)
        {
            m.Host = null;
            m.Cluster = null;
            m.Drained = null;
            m.LoadedUtc = null;
            m.State = failure is null ? ModelState.Unloaded : ModelState.Failed;
            m.Error = failure;
        }
        Log($"{m.Id}: unloaded{(failure is null ? "" : $" ({failure})")}");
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

    internal static ApiException NotFound(string id) =>
        new(404, $"The model '{id}' does not exist", code: "model_not_found", param: "model");

    private static ApiException LoadFailed(ServedModel m) =>
        new(503, $"the model '{m.Id}' could not be loaded: {m.Error}", "server_error", "model_load_failed");

    private static void Log(string line) => Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} {line}");

    /// <summary>Unloads every model (after its requests) and releases every cluster, at shutdown.</summary>
    public async ValueTask DisposeAsync()
    {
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
    }
}
