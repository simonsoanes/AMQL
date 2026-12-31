using System.IO.Compression;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;

namespace Amql.Server;

/// <summary>
/// A model's adapters, changed while it serves (docs/server.md, "Adapters at run time"):
/// <list type="bullet">
/// <item><c>GET /v1/models/{id}/adapters</c>: the Entail adapters beside it and the LoRAs in its weights.</item>
/// <item><c>PUT /v1/models/{id}/adapters/{name}</c>: adds one, or replaces one of that name. The body is a zip of
/// the adapter's folder (<c>Content-Type: application/zip</c>; <c>?kind=</c> and <c>?weight=</c> in the query),
/// kept in the model's container under <c>adapters/models/{id}/</c>; or JSON <c>{"path"}</c> (a folder on this host) or
/// <c>{"store"}</c> (a folder of the model store), with <c>"kind"</c> and <c>"weight"</c>.</item>
/// <item><c>DELETE /v1/models/{id}/adapters/{name}</c>: takes it away (<c>?kind=</c> when both kinds have that name).</item>
/// <item><c>PUT /v1/models/{id}/adapters/{name}/enabled</c> (<c>{"enabled"}</c>): switches one off, keeping its files and
/// a LoRA's weight, or on again. Those the model has and does not run are listed as <c>inactive</c>
/// (<see cref="InactiveAdapters"/>).</item>
/// </list>
/// <para><c>kind</c> is <c>entail</c> or <c>lora</c>; left out, a folder with <c>adapter_config.json</c> and
/// <c>adapter_model.safetensors</c> is a LoRA and any other an Entail adapter. A Hugging Face PEFT LoRA is converted
/// to amql-lora-v1 for the model's weights (<see cref="PeftLora"/>) before it is added. A LoRA's <c>weight</c> scales its
/// update (1 by default). The model is loaded if it is not; nothing is unloaded. The change is recorded in the
/// model's settings, so loading it again (or a restart) runs the same adapters. These routes are managed as the
/// model routes are: the API key when one is set, else callers on this machine only.</para>
/// <para>On a server with peers (<c>--peers</c>), a successful PUT or DELETE is repeated on every peer model of
/// the same container (<see cref="AdapterPeers"/>), unless the request carries <c>?peers=none</c>; the answer
/// gains a <c>peers</c> list. <c>POST /v1/models/{id}/adapters/sync</c> makes every peer model of the same
/// container carry exactly this model's adapters (docs/server.md, "Adapters on every peer").</para>
/// </summary>
internal static class AdapterRoutes
{
    /// <summary>The model store's folder that held adapters sent to the server, one folder per model, before they were
    /// kept in the model's container (<see cref="ModelAdapters"/>). One still running from there is swept when it goes.</summary>
    public const string FormerFolder = ".adapters";

    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    // One change at a time per model: a LoRA change rebuilds the weights.
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, SemaphoreSlim> Locks = new(StringComparer.Ordinal);
    internal static SemaphoreSlim ChangesFor(string id) => Locks.GetOrAdd(id, _ => new SemaphoreSlim(1, 1));

    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings)
    {
        app.MapGet("/v1/models/{id}/adapters", (HttpContext ctx, string id) =>
        {
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            ModelHost? host;
            lock (model.Sync)
            {
                host = model.State == ModelState.Loaded ? model.Host : null;
            }
            return Results.Json(Listed(model, host), Json);
        });

        // The concepts "amql": {"experts": ...} takes for this model (docs/expert-hints.md). Read from its container, loaded or not.
        app.MapGet("/v1/models/{id}/experts", (HttpContext ctx, string id) =>
        {
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            ModelHost? host;
            lock (model.Sync)
            {
                host = model.State == ModelState.Loaded ? model.Host : null;
            }
            Amql.Inference.ExpertMap? map = host?.ExpertMap;
            string? note = host?.ExpertMapNote;
            if (host is null)
            {
                try
                {
                    map = Amql.Inference.ExpertMap.Of(model.Spec.Path);
                }
                catch (Exception e) when (e is IOException or InvalidDataException or System.Text.Json.JsonException)
                {
                    note = e.Message;
                }
            }
            return Results.Json(new
            {
                model = model.Id,
                loaded = host is not null,
                available = map is not null,
                note,
                concepts = map?.Concepts.Select(c => new { name = c.Name, kind = c.Kind }) ?? [],
                groups = map?.Groups,
                aliases = map?.Aliases,
            }, Json);
        });

        // The self-train router (EntailRouter): which one a model routes its Entail adapters by, and turning it off.
        app.MapGet("/v1/models/{id}/router", (HttpContext ctx, string id) =>
        {
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            ModelHost? host;
            lock (model.Sync)
            {
                host = model.State == ModelState.Loaded ? model.Host : null;
            }
            var router = host?.Router;
            return Results.Json(new JsonObject
            {
                ["model"] = id, ["routing"] = router is not null, ["dir"] = router?.Dir,
                ["classes"] = router is null ? null : new JsonArray(router.Classes.Select(c => (JsonNode?)c).ToArray()),
            }, Json);
        });

        app.MapDelete("/v1/models/{id}/router", (HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            ModelHost? host;
            lock (model.Sync)
            {
                host = model.State == ModelState.Loaded ? model.Host : null;
            }
            bool removed = host?.RemoveRouter() ?? false;
            return Results.Json(new JsonObject { ["model"] = id, ["routing"] = false, ["removed"] = removed }, Json);
        });

        app.MapPut("/v1/models/{id}/adapters/{name}", async (HttpContext ctx, string id, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            ModelStoreRoutes.CheckName(name);
            bool propagate = Propagate(ctx, settings);
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            var gate = Locks.GetOrAdd(id, _ => new SemaphoreSlim(1, 1));
            await gate.WaitAsync(ctx.RequestAborted);
            try
            {
                var (dir, kind, weight, uploaded) = await Source(ctx, settings, model, name);
                return await AddAsync(ctx, registry, settings, model, name, dir, kind, weight, uploaded, propagate);
            }
            finally
            {
                gate.Release();
            }
        });

        app.MapDelete("/v1/models/{id}/adapters/{name}", async (HttpContext ctx, string id, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            bool propagate = Propagate(ctx, settings);
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            string? kind = Kind(ctx.Request.Query["kind"].FirstOrDefault());
            var gate = Locks.GetOrAdd(id, _ => new SemaphoreSlim(1, 1));
            await gate.WaitAsync(ctx.RequestAborted);
            try
            {
                return await RemoveAsync(ctx, registry, settings, model, name, kind, propagate, keep: false);
            }
            finally
            {
                gate.Release();
            }
        });

        // Switched off, an adapter stops running and is kept (its files, and a LoRA's weight); switched on, it runs again.
        app.MapPut("/v1/models/{id}/adapters/{name}/enabled", async (HttpContext ctx, string id, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            bool propagate = Propagate(ctx, settings);
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            string? kind = Kind(ctx.Request.Query["kind"].FirstOrDefault());
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            if (!doc!.RootElement.TryGetProperty("enabled", out var ev) || ev.ValueKind is not (JsonValueKind.True or JsonValueKind.False))
            {
                throw new ApiException(400, "'enabled' is true or false", param: "enabled");
            }
            var gate = Locks.GetOrAdd(id, _ => new SemaphoreSlim(1, 1));
            await gate.WaitAsync(ctx.RequestAborted);
            try
            {
                var (listed, inactive) = Both(model);
                if (listed.Any(a => a.Name == name && (kind is null || a.Kind == kind)) == ev.GetBoolean())
                {
                    // Already as asked, unless it is an adapter the model does not have at all.
                    return ev.GetBoolean() || inactive.Any(a => a.Name == name && (kind is null || a.Kind == kind))
                        ? Results.Json(Listed(model, HostOf(model)), Json) : throw NotThere(id, name, kind);
                }
                if (!ev.GetBoolean())
                {
                    return await RemoveAsync(ctx, registry, settings, model, name, kind, propagate, keep: true);
                }
                var off = inactive.FirstOrDefault(a => a.Name == name && (kind is null || a.Kind == kind)) ?? throw NotThere(id, name, kind);
                return await AddAsync(ctx, registry, settings, model, name, off.Dir, off.Kind, off.Weight, uploaded: false, propagate);
            }
            finally
            {
                gate.Release();
            }
        });

        // Reconcile: every peer model of this model's container carries exactly this model's adapters.
        // Only on request — never at load, so a restarted head does not wipe its peers.
        app.MapPost("/v1/models/{id}/adapters/sync", async (HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            var gate = Locks.GetOrAdd(id, _ => new SemaphoreSlim(1, 1));
            await gate.WaitAsync(ctx.RequestAborted);
            try
            {
                using var lease = await registry.AcquireAsync(model, ctx.RequestAborted);
                var host = lease.Host;
                var peers = await AdapterPeers.SyncAsync(settings, host);
                ServerApp.Log($"adapters: {id}: sync to {settings.Peers.Count} peer(s), fingerprint {host.Fingerprint}");
                return Results.Json(new JsonObject
                {
                    ["model"] = host.Id,
                    ["fingerprint"] = host.Fingerprint,
                    ["peers"] = peers,
                }, Json);
            }
            finally
            {
                gate.Release();
            }
        });
    }

    private static ModelHost? HostOf(ServedModel model)
    {
        lock (model.Sync)
        {
            return model.State == ModelState.Loaded ? model.Host : null;
        }
    }

    // The adapters the model runs (or will run when loaded), and those it has and does not.
    private static (List<(string Name, string Kind)> Runs, List<InactiveAdapter> Inactive) Both(ServedModel model)
    {
        var host = HostOf(model);
        var spec = model.Spec;
        var entail = host is not null ? host.AdapterNames
            : (spec.Adapters ?? Amql.Entail.ShippedAdapters.List(spec.Path)).Select(TextGenerator.LiveAdapterName);
        var loras = host is not null ? host.Loras.Select(l => l.Name) : (spec.Loras ?? []).Select(l => TextGenerator.LiveAdapterName(l.Path));
        return ([.. entail.Select(n => (n, "entail")), .. loras.Select(n => (n, "lora"))], InactiveAdapters.Of(model, host));
    }

    private static IReadOnlyList<OffAdapter> Without(IReadOnlyList<OffAdapter> off, string name) =>
        off.Where(a => TextGenerator.LiveAdapterName(a.Path) != name).ToList();

    private static ApiException NotThere(string id, string name, string? kind) =>
        new(404, $"{id} has no {(kind is null ? "" : kind + " ")}adapter named '{name}'", code: "adapter_not_found", param: "name");

    /// <summary>What the model runs (or will run when loaded), with those it has and does not run as <c>inactive</c>.</summary>
    internal static JsonObject Listed(ServedModel model, ModelHost? host)
    {
        var listed = host is null ? Listed(model) : Listed(host);
        listed["inactive"] = InactiveAdapters.ToJson(InactiveAdapters.Of(model, host));
        return listed;
    }

    /// <summary>Whether a folder is an upload no longer run, waiting to be deleted.</summary>
    internal static bool Leaving(string dir) => Superseded.ContainsKey(Path.GetFullPath(dir).TrimEnd('/', '\\'));

    // Runs the adapter in dir beside the model or in its weights (the caller holds the model's gate).
    private static async Task<IResult> AddAsync(HttpContext ctx, ModelRegistry registry, ServerSettings settings, ServedModel model, string name,
        string dir, string? kind, double weight, bool uploaded, bool propagate)
    {
        string id = model.Id;
        var (when, within) = When(ctx);
        kind ??= LoraAdapter.IsLora(dir) ? "lora" : "entail";

        // The change itself, run on the host once it is held: immediately (a lease), or once idle
        // (when=idle, the registry holds new requests off and waits for those in flight to end).
        ModelHost? applied = null;
        async Task<(JsonObject Answer, int Status)> Apply(ModelHost host)
        {
            applied = host;
            // One switched off under this name is replaced too, unless it is the one switched on.
            var before = Folders(host, name).Concat(InactiveAdapters.Of(model, host).Where(a => a.Name == name).Select(a => a.Dir)).ToList();
            AdapterChange change;
            try
            {
                if (kind == "lora" && PeftLora.IsPeft(dir))
                {
                    // A Hugging Face PEFT LoRA: written as amql-lora-v1 for this model's weights, in the upload's
                    // own folder, or in a new one of the container's when it was named by a folder.
                    string to = uploaded ? dir : UploadDir(host.ContainerFolder, id, name);
                    var converted = await Task.Run(() => host.ConvertPeft(dir, to));
                    ServerApp.Log($"adapters: {id}: PEFT LoRA '{name}' converted, {converted.Targets.Count} targets, into {to}");
                    dir = to;
                }
                change = await Task.Run(() => kind == "lora" ? host.AddLora(name, dir, weight) : host.AddEntail(name, dir));
            }
            catch (LoraMergeException e)
            {
                throw new ApiException(409, $"{id}: {e.Message}", code: "lora_target_format");
            }
            catch (WeightLayoutException e)
            {
                throw new ApiException(409, $"{id}: the {kind} adapter '{name}' would change how its weights are laid out on the device, " +
                    $"so it cannot go in while it serves (load the model with it instead): {e.Message}", code: "adapters_fixed");
            }
            catch (InvalidOperationException e)
            {
                throw new ApiException(409, $"{id}: {kind} adapters cannot be changed while it serves: {e.Message}", code: "adapters_fixed");
            }
            catch (Exception e) when (e is InvalidDataException or IOException or Amql.Vindex3.ContainerException or Amql.Entail.EntailException)
            {
                throw new ApiException(400, $"{id}: the {kind} adapter '{name}' was not added: {e.Message}", code: "invalid_adapter");
            }
            // A name in the other kind's list goes, so a name means one adapter.
            if (kind == "lora" ? host.AdapterNames.Contains(name) && host.EntailChangeRefusal is null && host.RemoveEntail(name)
                               : host.Loras.Any(l => l.Name == name) && host.RemoveLora(name) is not null)
            {
                ServerApp.Log($"adapters: {id}: '{name}' was the other kind; that one is taken away");
            }
            registry.Readapt(model, host, off => Without(off, name));
            Sweep(settings, id, before, host);
            ServerApp.Log($"adapters: {id}: {kind} '{name}' {(change.Replaced ? "replaced" : "added")} from {dir}" + Swapped(change.Swap));
            var answer = Listed(model, host);
            answer["changed"] = Changed(change, "added");
            return (answer, change.Replaced ? 200 : 201);
        }

        JsonObject answer;
        int status;
        try
        {
            if (when == "idle")
            {
                (answer, status) = await registry.ChangeWhenIdleAsync(model, within, Apply, ctx.RequestAborted);
            }
            else
            {
                using var lease = await registry.AcquireAsync(model, ctx.RequestAborted);
                (answer, status) = await Apply(lease.Host);
            }
        }
        catch when (uploaded && applied?.AdapterDirs.Concat(applied.Loras.Select(l => l.Dir)).Contains(dir) != true)
        {
            // A refused upload leaves nothing behind in the store: its folder runs nowhere.
            try
            {
                Directory.Delete(dir, recursive: true);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
            throw;
        }
        // The change stands; the peers are told under the same gate, so two changes reach them in order.
        if (propagate && applied is { } changedHost)
        {
            answer["peers"] = await AdapterPeers.PutAsync(settings, changedHost, name, dir, kind, weight, when, within);
        }
        return Results.Json(answer, Json, statusCode: status);
    }

    // Stops running the adapter (the caller holds the model's gate). With keep it is switched off: its files and weight stay.
    private static async Task<IResult> RemoveAsync(HttpContext ctx, ModelRegistry registry, ServerSettings settings, ServedModel model, string name,
        string? kind, bool propagate, bool keep)
    {
        string id = model.Id;
        var (when, within) = When(ctx);

        ModelHost? applied = null;
        async Task<JsonObject> Apply(ModelHost host)
        {
            applied = host;
            var before = Folders(host, name);
            double weightThen = host.Loras.FirstOrDefault(l => l.Name == name) is { Name: not null } l ? l.Weight : 1.0;
            AdapterChange? change = null;
            try
            {
                if (kind != "lora" && host.AdapterNames.Contains(name))
                {
                    if (host.RemoveEntail(name))
                    {
                        change = new AdapterChange("entail", name, false, null);
                    }
                }
                else if (kind != "entail")
                {
                    change = await Task.Run(() => host.RemoveLora(name));
                }
            }
            catch (InvalidOperationException e)
            {
                throw new ApiException(409, $"{id}: adapters cannot be changed while it serves: {e.Message}", code: "adapters_fixed");
            }
            if (change is null && !keep && InactiveAdapters.Of(model, host).FirstOrDefault(a => a.Name == name && (kind is null || a.Kind == kind)) is { } idle)
            {
                // Not run, only kept: forgotten, and deleted when it was sent to the server.
                if (idle.Origin == "built_in")
                {
                    throw new ApiException(409, $"{id} does not run '{name}'; it is built into the container, which keeps it", code: "adapter_built_in", param: "name");
                }
                registry.Readapt(model, host, off => Without(off, name));
                Sweep(settings, id, [idle.Dir], host);
                ServerApp.Log($"adapters: {id}: {idle.Kind} '{name}', which was off, {(idle.Origin == "added" ? "deleted" : "forgotten")}");
                var left = Listed(model, host);
                left["changed"] = Changed(new AdapterChange(idle.Kind, name, false, null), "removed");
                return left;
            }
            if (change is null)
            {
                throw new ApiException(404, $"{id} runs no {(kind is null ? "" : kind + " ")}adapter named '{name}'", code: "adapter_not_found", param: "name");
            }
            registry.Readapt(model, host, off => keep && before.Count > 0
                ? [.. Without(off, name), new OffAdapter(before[0], change.Kind, change.Kind == "lora" ? weightThen : 1.0)] : Without(off, name));
            if (!keep)
            {
                Sweep(settings, id, before, host);
            }
            ServerApp.Log($"adapters: {id}: {change.Kind} '{name}' {(keep ? "switched off" : "taken away")}" + Swapped(change.Swap));
            var answer = Listed(model, host);
            answer["changed"] = Changed(change, keep ? "switched_off" : "removed");
            return answer;
        }

        JsonObject answer;
        if (when == "idle")
        {
            answer = await registry.ChangeWhenIdleAsync(model, within, Apply, ctx.RequestAborted);
        }
        else
        {
            using var lease = await registry.AcquireAsync(model, ctx.RequestAborted);
            answer = await Apply(lease.Host);
        }
        if (propagate && applied is { } changedHost)
        {
            answer["peers"] = await AdapterPeers.DeleteAsync(settings, changedHost, name, kind, when, within);
        }
        return Results.Json(answer, Json);
    }

    // Whether a successful change is repeated on the peers: the server has some and the request does not
    // carry ?peers=none. Checked before the change, so a bad value is refused with nothing changed.
    internal static bool Propagate(HttpContext ctx, ServerSettings settings)
    {
        string? peers = ctx.Request.Query["peers"].FirstOrDefault();
        if (peers is not (null or "" or "none"))
        {
            throw new ApiException(400, $"peers is none, not '{peers}'", param: "peers");
        }
        return settings.Peers.Count > 0 && peers != "none";
    }

    /// <summary>
    /// Loads a trained LoRA (an <c>adapter.zip</c>) into a served model when it is next idle, as a PUT with <c>when=idle</c>
    /// would, into a new folder of the container's. Used by a self-train routine whose candidate passed and was asked to load.
    /// </summary>
    internal static async Task<string> LoadLoraWhenIdle(ModelRegistry registry, ServerSettings settings, string id, string name, string zip,
        TimeSpan within, CancellationToken cancel)
    {
        var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
        var gate = Locks.GetOrAdd(id, _ => new SemaphoreSlim(1, 1));
        await gate.WaitAsync(cancel);
        try
        {
            string container;
            lock (model.Sync)
            {
                container = model.Host?.ContainerFolder ?? throw new ApiException(409, $"{id} is not loaded", code: "model_not_loaded");
            }
            string dir = UploadDir(container, id, name);
            System.IO.Compression.ZipFile.ExtractToDirectory(zip, dir);
            try
            {
                return await registry.ChangeWhenIdleAsync(model, within, host =>
                {
                    var before = Folders(host, name);
                    var change = host.AddLora(name, dir, 1.0);
                    registry.Readapt(model, host);
                    Sweep(settings, id, before, host);
                    ServerApp.Log($"adapters: {id}: lora '{name}' {(change.Replaced ? "replaced" : "added")} from {dir} (self-train)");
                    return Task.FromResult(dir);
                }, cancel);
            }
            catch
            {
                Directory.Delete(dir, recursive: true);
                throw;
            }
        }
        finally
        {
            gate.Release();
        }
    }

    /// <summary>A new folder for an adapter sent to a model, in the model's container.</summary>
    private static string UploadDir(string container, string id, string name)
    {
        string root = ModelAdapters.Root(container, id);
        try
        {
            Directory.CreateDirectory(root);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            throw new ApiException(409, $"{id}: its adapters are kept in its container, and {root} cannot be made: {e.Message}", code: "container_not_writable");
        }
        // Each upload a folder of its own: the one it replaces is still open while replies run it.
        return Path.Combine(root, $"{name}@{DateTime.UtcNow:yyyyMMddHHmmssfff}");
    }

    /// <summary>The adapter's folder, kind and weight, from the request: a zip kept in the container, or a folder named.</summary>
    private static async Task<(string Dir, string? Kind, double Weight, bool Uploaded)> Source(HttpContext ctx, ServerSettings settings, ServedModel model, string name)
    {
        var query = ctx.Request.Query;
        if (ctx.Request.ContentType?.StartsWith("application/zip", StringComparison.OrdinalIgnoreCase) == true)
        {
            if (ctx.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } limit)
            {
                limit.MaxRequestBodySize = null;   // an Entail adapter is a container of its own
            }
            string dir = UploadDir(model.Spec.Path, model.Id, name);
            string zip = dir + ".zip", unpacked = dir + ".unpacked";
            try
            {
                await using (var file = File.Create(zip))
                {
                    await ctx.Request.Body.CopyToAsync(file, ctx.RequestAborted);
                }
                try
                {
                    // Entries that would land outside the folder are refused by the extractor.
                    ZipFile.ExtractToDirectory(zip, unpacked);
                }
                catch (InvalidDataException e)
                {
                    throw new ApiException(400, $"the body is not a zip archive: {e.Message}", code: "invalid_adapter");
                }
                // A zip of the folder itself holds one folder: the adapter is in it.
                Directory.Move(Directory.GetFiles(unpacked).Length == 0 && Directory.GetDirectories(unpacked) is [var only] ? only : unpacked, dir);
            }
            finally
            {
                File.Delete(zip);
                if (Directory.Exists(unpacked))
                {
                    Directory.Delete(unpacked, recursive: true);
                }
            }
            return (dir, Kind(query["kind"].FirstOrDefault()), Weight(query["weight"].FirstOrDefault()), true);
        }

        using var doc = await ManagementRoutes.Body(ctx, required: true);
        var body = doc!.RootElement;
        string? Text(string key) => body.TryGetProperty(key, out var v) ? v.ValueKind == JsonValueKind.String ? v.GetString()
            : throw new ApiException(400, $"'{key}' is a string", param: key) : null;
        string? kind = Kind(Text("kind"));
        double weight = body.TryGetProperty("weight", out var w) ? w.ValueKind == JsonValueKind.Number ? w.GetDouble()
            : throw new ApiException(400, "'weight' is a number", param: "weight") : 1.0;
        string folder;
        if (Text("path") is { } path)
        {
            // A folder of this host: named only by a caller on this machine, or one holding the API key.
            folder = Path.GetFullPath(path);
        }
        else if (Text("store") is { } stored)
        {
            ModelStoreRoutes.CheckName(stored);
            string store = settings.ModelStore ?? throw new ApiException(501, "this server has no model store: start it with --model-store <folder>",
                "not_implemented", "no_model_store");
            folder = ModelStoreRoutes.CurrentDir(store, stored);
        }
        else
        {
            throw new ApiException(400, "send the adapter as a zip (Content-Type: application/zip), or name it with {\"path\"} or {\"store\"}");
        }
        if (!Directory.Exists(folder))
        {
            throw new ApiException(400, $"there is no folder {folder}", code: "invalid_adapter", param: "path");
        }
        // An adapter is known by its folder's name (loaded again, that is all there is to go by).
        if (TextGenerator.LiveAdapterName(folder) != name)
        {
            throw new ApiException(400, $"an adapter named by its folder is called as the folder is: '{TextGenerator.LiveAdapterName(folder)}', not '{name}'",
                code: "invalid_adapter", param: "name");
        }
        return (folder, kind, weight, false);
    }

    private static string? Kind(string? kind) => kind?.ToLowerInvariant() switch
    {
        null or "" => null,
        "entail" => "entail",
        "lora" => "lora",
        _ => throw new ApiException(400, $"kind is entail or lora, not '{kind}'", param: "kind"),
    };

    private static double Weight(string? text) =>
        text is null ? 1.0
        : double.TryParse(text, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double w) && double.IsFinite(w) ? w
        : throw new ApiException(400, $"weight is a number, not '{text}'", param: "weight");

    // when=idle waits for the replies in flight to end before changing the adapters (within_s seconds, 30 by
    // default, at most 300). Absent when, the change is immediate as before; within_s without when is ignored.
    private const double WithinDefault = 30, WithinMax = 300;

    private static (string? When, TimeSpan Within) When(HttpContext ctx)
    {
        string? when = ctx.Request.Query["when"].FirstOrDefault();
        if (when is null or "")
        {
            return (null, TimeSpan.Zero);
        }
        if (when != "idle")
        {
            throw new ApiException(400, $"when is idle, not '{when}'", param: "when");
        }
        string? text = ctx.Request.Query["within_s"].FirstOrDefault();
        double seconds = text is null or "" ? WithinDefault
            : double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double s) && double.IsFinite(s) && s > 0 ? Math.Min(s, WithinMax)
            : throw new ApiException(400, $"within_s is a positive number of seconds, not '{text}'", param: "within_s");
        return ("idle", TimeSpan.FromSeconds(seconds));
    }

    /// <summary>A model id as a folder name: anything but letters, digits and <c>. _ - +</c> becomes <c>_</c>.</summary>
    internal static string Safe(string id) => string.Concat(id.Select(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-' or '+' ? c : '_'));

    // The folders of the adapters of that name the model runs.
    private static List<string> Folders(ModelHost host, string name) =>
        host.AdapterNames.Zip(host.AdapterDirs).Where(a => a.First == name).Select(a => a.Second)
            .Concat(host.Loras.Where(l => l.Name == name).Select(l => l.Dir)).Select(d => Path.GetFullPath(d).TrimEnd('/', '\\')).ToList();

    // Uploads this server stopped running and could not delete yet (a reply in flight still read them).
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, byte> Superseded = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>Deletes the uploads among <paramref name="before"/> the model no longer runs (as far as the disk lets it:
    /// one whose adapter is still read by a reply in flight goes at a later sweep). Only what this server ran:
    /// another serving the same container keeps its own uploads in the same folder.</summary>
    private static void Sweep(ServerSettings settings, string id, List<string> before, ModelHost host)
    {
        var roots = new List<string> { ModelAdapters.Root(host.ContainerFolder, id) };
        if (settings.ModelStore is { } store)
        {
            roots.Add(Path.Combine(store, FormerFolder, Safe(id)));
        }
        foreach (string dir in before.Where(d => Path.GetFileName(d).Contains('@') && roots.Any(r => ModelAdapters.Same(Path.GetDirectoryName(d)!, r))))
        {
            Superseded[dir] = 0;
        }
        var used = host.AdapterDirs.Concat(host.Loras.Select(l => l.Dir)).ToList();
        foreach (string dir in Superseded.Keys.Where(d => roots.Any(r => ModelAdapters.Same(Path.GetDirectoryName(d)!, r))))
        {
            // Run again, or switched off since: kept.
            if (used.Any(u => ModelAdapters.Same(u, dir)))
            {
                Superseded.TryRemove(dir, out _);
                continue;
            }
            try
            {
                if (Directory.Exists(dir))
                {
                    Directory.Delete(dir, recursive: true);
                }
                Superseded.TryRemove(dir, out _);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
        }
    }

    private static string Swapped(WeightSwap? swap) => swap is null ? ""
        : $" (weights rebuilt, {swap.Mode}; built in {swap.Built.TotalSeconds:0.0} s, device held {swap.Held.TotalMilliseconds:0.0} ms" +
          (swap.Mode == "patched" ? $"; {swap.Buffers} buffers, {swap.Bytes} bytes" : "") +
          (swap.NotStaged is { } ns ? $"; {ns}" : "") + (swap.NotPatched is { } np ? $"; not patched: {np}" : "") + ")";

    private static JsonObject Changed(AdapterChange change, string verb)
    {
        var o = new JsonObject
        {
            ["kind"] = change.Kind,
            ["name"] = change.Name,
            ["action"] = change.Replaced ? "replaced" : verb,
        };
        if (change.Swap is { } swap)
        {
            o["weights"] = new JsonObject
            {
                ["mode"] = swap.Mode,
                ["built_ms"] = Math.Round(swap.Built.TotalMilliseconds),
                ["held_ms"] = Math.Round(swap.Held.TotalMilliseconds, 1),
                ["not_staged"] = swap.NotStaged,
                ["buffers"] = swap.Buffers,
                ["bytes"] = swap.Bytes,
                ["tensors"] = swap.Tensors,
                ["not_patched"] = swap.NotPatched,
            };
        }
        return o;
    }

    internal static JsonObject Listed(ModelHost host) => new()
    {
        ["object"] = "list",
        ["model"] = host.Id,
        ["loaded"] = true,
        ["fingerprint"] = host.Fingerprint,
        ["entail"] = new JsonArray(host.Entails.Select(a => (JsonNode?)new JsonObject
            { ["name"] = a.Name, ["path"] = a.Dir, ["sha256"] = a.Sha256, ["revision"] = Revision(a.Dir) }).ToArray()),
        ["lora"] = new JsonArray(host.Loras.Select(l => (JsonNode?)new JsonObject
            { ["name"] = l.Name, ["path"] = l.Dir, ["weight"] = l.Weight, ["sha256"] = l.Sha256, ["revision"] = Revision(l.Dir) }).ToArray()),
        ["entail_fixed"] = host.EntailChangeRefusal,
        ["lora_fixed"] = host.LoraChangeRefusal,
        ["hot_training"] = new JsonObject { ["available"] = host.HotTrainingRefusal is null, ["reason"] = host.HotTrainingRefusal },
    };

    // Not loaded: what its settings will load.
    internal static JsonObject Listed(ServedModel model)
    {
        var spec = model.Spec;
        return new JsonObject
        {
            ["object"] = "list",
            ["model"] = model.Id,
            ["loaded"] = false,
            ["entail"] = spec.Adapters is { } a
                ? new JsonArray(a.Select(d => (JsonNode?)new JsonObject
                    { ["name"] = TextGenerator.LiveAdapterName(d), ["path"] = d, ["sha256"] = AdapterFiles.Sha256Of(d), ["revision"] = Revision(d) }).ToArray())
                : null,   // the container's own, read at load
            ["lora"] = new JsonArray((spec.Loras ?? []).Select(l => (JsonNode?)new JsonObject
                { ["name"] = TextGenerator.LiveAdapterName(l.Path), ["path"] = l.Path, ["weight"] = l.Weight, ["sha256"] = AdapterFiles.Sha256Of(l.Path), ["revision"] = Revision(l.Path) }).ToArray()),
        };
    }

    // The folder's revision.json, parsed; null when absent, invalid or unreadable — never fails the list.
    private static JsonNode? Revision(string dir)
    {
        try
        {
            string path = Path.Combine(dir, AdapterFiles.RevisionFile);
            return File.Exists(path) ? JsonNode.Parse(File.ReadAllText(path)) : null;
        }
        catch (Exception e) when (e is JsonException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }
}
