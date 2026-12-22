using System.Text.Json.Nodes;
using Amql.MicroModel.Hosting;
using Amql.MicroModel.Server;

namespace Amql.Server;

public static partial class ServerApp
{
    /// <summary>
    /// <c>/amql/micromodels</c> (docs/micromodels.md): small models that learn in real time. A micromodel is a model
    /// like any other: a container in the model store (<see cref="MicroModelContainer"/>), listed in the model list
    /// (<c>/v1/models</c>, the state file, backups, provisioning), loaded and unloaded by it. These routes are its own
    /// operations; creating one makes its container in <c>--model-store</c> and lists it. Open streams close when the
    /// server begins to stop, before the models are unloaded (checkpointed).
    /// </summary>
    private static void MapMicroModels(WebApplication app, ModelRegistry registry, ServerSettings settings)
    {
        var stopping = new CancellationTokenSource();
        app.Lifetime.ApplicationStopping.Register(stopping.Cancel);
        var catalog = new RegistryMicroModelCatalog(registry, settings);
        MicroModelRoutes.Map(app, () => catalog, new MicroModelRouteOptions
        {
            Manager = ctx => ManagementRoutes.Manager(ctx, settings),
            Peers = new MicroModelPeers(settings),
            Stopping = stopping.Token,
        });
    }

    /// <summary>A micromodel's line in the model list: its shape and versions from its container, and its live counters while loaded.</summary>
    private static JsonObject MicroSummary(string id, string path, MicroModelHost? host)
    {
        var o = new JsonObject();
        try
        {
            if (host is not null && host.IsOpen(id))
            {
                var d = host.Describe(id);
                o["inputs"] = (d["features"] as JsonArray)?.Count;
                o["outputs"] = (d["outputs"] as JsonArray)?.Count;
                o["output_kind"] = d["kind"]?.DeepClone();
                o["schema_hash"] = d["schema_hash"]?.DeepClone();
                o["versions"] = (d["versions"] as JsonArray)?.Count ?? 0;
                o["promoted"] = d["promoted"]?.DeepClone();
                o["live"] = d["live"]?.DeepClone();
                return o;
            }
            var spec = MicroModelContainer.ReadSpec(path);
            o["inputs"] = spec.Features.Count;
            o["outputs"] = spec.Outputs.Count;
            o["output_kind"] = spec.ToJson()["kind"]?.DeepClone();
            o["schema_hash"] = spec.Schema.Hash;
        }
        catch (Exception e) when (e is IOException or InvalidDataException or MicroModelException or System.Text.Json.JsonException or UnauthorizedAccessException)
        {
            o["error"] = e.Message;
        }
        return o;
    }
}

/// <summary>
/// The server's model list as the micromodel catalog: a micromodel exists when a listed model's container is one; it is
/// opened by loading that model (the registry's load, as any model), created as a container in <c>--model-store</c>
/// listed like a <c>PUT /v1/models/{id}</c>, deleted as an unlisting plus its container.
/// </summary>
internal sealed class RegistryMicroModelCatalog(ModelRegistry registry, ServerSettings settings) : IMicroModelCatalog
{
    public MicroModelHost Host => registry.MicroHost;

    public bool IsOpen(string key) => registry.MicroHostMade && registry.MicroHost.IsOpen(key);

    public IReadOnlyList<string> Keys =>
        registry.Models.Where(m => m.IsMicromodel).Select(m => m.Id).Order(StringComparer.Ordinal).ToArray();

    private ServedModel Find(string key) =>
        registry.Find(key) is { IsMicromodel: true } m ? m
            : throw new MicroModelException(404, "micromodel_not_found",
                registry.Find(key) is null ? $"no micromodel '{key}'" : $"'{key}' is a model, not a micromodel");

    /// <summary>How long a micromodel that failed to load is not tried again (a client binding in a loop would
    /// otherwise reload it, and fail, on every request).</summary>
    internal static TimeSpan RetryAfterFailure { get; set; } = TimeSpan.FromSeconds(10);

    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, (DateTime At, string Why)> _failed = new(StringComparer.Ordinal);

    public async ValueTask EnsureOpenAsync(string key, CancellationToken cancel)
    {
        if (IsOpen(key))
        {
            return;
        }
        var m = Find(key);
        if (_failed.TryGetValue(key, out var last) && DateTime.UtcNow - last.At < RetryAfterFailure)
        {
            throw new MicroModelException(503, "model_load_failed",
                $"'{key}' could not be loaded: {last.Why} (tried again {RetryAfterFailure.TotalSeconds:0} s after the last failure)");
        }
        try
        {
            await registry.LoadAsync(m, cancel);
        }
        catch (ApiException e)
        {
            if (e.Status >= 500)
            {
                _failed[key] = (DateTime.UtcNow, e.Message);
            }
            throw new MicroModelException(e.Status, e.Code ?? "model_load_failed", e.Message);
        }
        if (!IsOpen(key))
        {
            _failed[key] = (DateTime.UtcNow, m.Error ?? "unknown");
            throw new MicroModelException(503, "model_load_failed", $"'{key}' could not be loaded: {m.Error}");
        }
        _failed.TryRemove(key, out _);
    }

    public string DirOf(string key) => Path.GetFullPath(Find(key).Spec.Path);

    public async ValueTask CreateAsync(MicroModelSpec spec, CancellationToken cancel)
    {
        spec.Validate();
        string store = settings.ModelStore
            ?? throw new MicroModelException(501, "no_model_store", "creating a micromodel needs a model store: start the server with --model-store <folder>");
        ModelStoreRoutes.CheckName(spec.Key);
        if (registry.Find(spec.Key) is not null)
        {
            throw new MicroModelException(409, "model_exists", $"a model with the id '{spec.Key}' is already listed");
        }
        string dir = Path.Combine(store, spec.Key);
        if (Directory.Exists(dir) || ModelStoreRoutes.Versions(store, spec.Key).Count > 0)
        {
            throw new MicroModelException(409, "container_exists", $"the store already holds a container named '{spec.Key}'");
        }
        MicroModelContainer.Create(dir, spec);
        try
        {
            var (model, _) = await registry.PutAsync(new ConfiguredModel(spec.Key, dir, null, new ModelDefaults()), cancel);
            await registry.LoadAsync(model, cancel);
            if (!registry.MicroHost.IsOpen(spec.Key))
            {
                throw new MicroModelException(409, "placement_impossible", $"'{spec.Key}' could not be loaded: {model.Error}");
            }
        }
        catch
        {
            await registry.RemoveAsync(spec.Key, CancellationToken.None);
            Directory.Delete(dir, recursive: true);
            throw;
        }
        ServerApp.Log($"micromodels: created '{spec.Key}' in {dir}");
    }

    public async ValueTask DeleteAsync(string key, CancellationToken cancel)
    {
        var m = Find(key);
        string dir = Path.GetFullPath(m.Spec.Path);
        await registry.RemoveAsync(key, cancel);
        // its container goes too when it is in the store, with the store's other versions of it (name@n, left by an
        // upload that replaced it), each unless something else is served from it
        if (settings.ModelStore is { } store &&
            dir.StartsWith(Path.GetFullPath(store).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
        {
            var (name, _) = ModelStoreRoutes.VersionOf(Path.GetFileName(dir));
            var dirs = ModelStoreRoutes.Versions(store, name).Select(v => Path.GetFullPath(v.Dir)).Append(dir)
                .Distinct(StringComparer.OrdinalIgnoreCase);
            foreach (var d in dirs)
            {
                if (Directory.Exists(d) && MicroModelContainer.Is(d) &&
                    !registry.Models.Any(o => string.Equals(Path.GetFullPath(o.Spec.Path), d, StringComparison.OrdinalIgnoreCase)))
                {
                    Directory.Delete(d, recursive: true);
                }
            }
        }
        ServerApp.Log($"micromodels: deleted '{key}'");
    }
}
