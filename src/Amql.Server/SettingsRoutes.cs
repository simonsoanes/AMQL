using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Vindex3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

/// <summary>
/// The settings a model carries in its container (<see cref="ModelSettings"/>; docs/server.md, "Settings a model carries"):
/// <list type="bullet">
/// <item><c>GET /v1/models/{id}/settings</c>: every setting there is, with its title, help and limits, what is set, and
/// where something else decides instead.</item>
/// <item><c>PUT /v1/models/{id}/settings</c>: <c>{"settings": {"key": value, …}}</c>; null clears one, and what is not named
/// stays. Written to the container, applied to the running model at once but for those read as it loads (the answer's
/// <c>needs_reload</c>; <c>"reload": true</c> loads it again), and repeated on the peers that serve the container.</item>
/// <item>The same two under <c>/amql/containers/{name}/settings</c> for a container of the model store.</item>
/// </list>
/// </summary>
internal static class SettingsRoutes
{
    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings)
    {
        app.MapGet("/v1/models/{id}/settings", (HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            return Results.Json(Describe(registry.Find(id) ?? throw ModelRegistry.NotFound(id)), Json);
        });

        app.MapPut("/v1/models/{id}/settings", async (HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            bool propagate = AdapterRoutes.Propagate(ctx, settings);
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            bool reload = ManagementRoutes.Flag(doc!.RootElement, "reload");
            var changes = Changes(doc.RootElement);
            string dir = model.Spec.Path.NotMicromodel(id);
            var now = Change(dir, changes);
            // The change is made; what follows is finished whether or not the caller waits for it.
            foreach (var other in registry.Models)
            {
                ModelHost? running;
                lock (other.Sync)
                {
                    running = other.Host;
                }
                if (running is not null && SameFolder(other.Spec.Path, dir))
                {
                    running.Apply(now);
                }
            }
            ModelHost? host;
            lock (model.Sync)
            {
                host = model.State == ModelState.Loaded ? model.Host : null;
            }
            ServerApp.Log($"{id}: settings changed: {string.Join(", ", changes.Select(c => $"{c.Key} = {c.Value?.ToJsonString() ?? "not set"}"))}");
            JsonArray? peers = propagate && host is not null ? await OnPeers(settings, host, changes, reload) : null;
            if (reload && host is not null && Waiting(host).Count > 0)
            {
                await registry.UnloadAsync(model, ifIdle: false, CancellationToken.None);
                await registry.LoadAsync(model, CancellationToken.None);
            }
            var answer = Describe(model);
            if (peers is not null)
            {
                answer["peers"] = peers;
            }
            return Results.Json(answer, Json);
        });

        app.MapGet("/amql/containers/{name}/settings", (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var answer = Read(ExploreRoutes.StoreDir(settings, name));
            answer["container"] = name;
            return Results.Json(answer, Json);
        });

        app.MapPut("/amql/containers/{name}/settings", async (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            string dir = ExploreRoutes.StoreDir(settings, name);
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            Change(dir, Changes(doc!.RootElement));
            var answer = Read(dir);
            answer["container"] = name;
            return Results.Json(answer, Json);
        });
    }

    private static bool SameFolder(string a, string b) => string.Equals(Path.TrimEndingDirectorySeparator(Path.GetFullPath(a)),
        Path.TrimEndingDirectorySeparator(Path.GetFullPath(b)), OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);

    private static List<KeyValuePair<string, JsonNode?>> Changes(JsonElement body)
    {
        if (!body.TryGetProperty("settings", out var given) || given.ValueKind != JsonValueKind.Object)
        {
            throw new ApiException(400, "give the settings to change: {\"settings\": {\"key\": value}}", param: "settings");
        }
        return JsonNode.Parse(given.GetRawText())!.AsObject().Select(p => KeyValuePair.Create(p.Key, p.Value)).ToList();
    }

    private static ModelSettings Change(string dir, IEnumerable<KeyValuePair<string, JsonNode?>> changes)
    {
        try
        {
            return ModelSettings.Change(dir, changes);
        }
        catch (FormatException e)
        {
            throw new ApiException(400, e.Message, param: "settings");
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            throw new ApiException(500, $"the settings could not be written into the container: {e.Message}", "server_error", "container_not_writable");
        }
        catch (ContainerException e)
        {
            throw new ApiException(422, e.Message, code: "container_unreadable");
        }
    }

    private static JsonObject Read(string dir, Func<ModelSetting, (JsonNode? Value, string From)?>? inUse = null)
    {
        try
        {
            return ModelSettings.DescribeDir(dir, inUse);
        }
        catch (Exception e) when (e is ContainerException or IOException or JsonException)
        {
            throw new ApiException(422, $"{dir} could not be read as a container: {e.Message}", code: "container_unreadable");
        }
    }

    /// <summary>The settings that a running model read as it loaded and that have changed since.</summary>
    private static IReadOnlyList<string> Waiting(ModelHost host) =>
        host.Settings.Differing(host.LoadedSettings).Where(k => ModelSettings.Find(k)!.NeedsReload).ToList();

    private static JsonObject Describe(ServedModel model)
    {
        ModelHost? host;
        lock (model.Sync)
        {
            host = model.State == ModelState.Loaded ? model.Host : null;
        }
        var spec = model.Spec;
        var answer = Read(spec.Path.NotMicromodel(model.Id), s => Instead(s.Key, spec));
        answer["model"] = model.Id;
        answer["loaded"] = host is not null;
        answer["needs_reload"] = new JsonArray((host is null ? [] : Waiting(host)).Select(k => (JsonNode)k).ToArray());
        return answer;
    }

    /// <summary>What decides a setting here instead of the container: the server's own entry for the model, or for what is
    /// fixed at load its command line. Null when the container's value is used.</summary>
    private static (JsonNode? Value, string From)? Instead(string key, ConfiguredModel spec)
    {
        const string entry = "this server's own entry for the model", flags = "this server's command line";
        var d = spec.Defaults;
        return key switch
        {
            "think" when d.Think is { } v => (v, entry),
            "thinking_budget" when d.ThinkingBudget is { } v => (v, entry),
            "max_tokens" when d.MaxTokens is { } v => (v, entry),
            "temperature" when d.Temperature is { } v => (v, entry),
            "top_p" when d.TopP is { } v => (v, entry),
            "top_k" when d.TopK is { } v => (v, entry),
            "idle_minutes" when spec.IdleMinutes is { } v => (v, entry),
            "max_context" when spec.Context is { } v => (v.Length, entry),
            "rope_extend" when spec.Context is { } v => (v.Method, entry),
            "max_context" when ContextExtension.Requested is { } v => (v.Length, flags),
            "rope_extend" when ContextExtension.Requested is { } v => (v.Method, flags),
            "kv_format" when GpuEngine.KvFormatAsked => (GpuEngine.RequestedKvFormat, flags),
            "ngram_format" when GpuEngine.NgramFormatAsked => (GpuEngine.NgramFormat, flags),
            _ => null,
        };
    }

    private static Task<JsonArray> OnPeers(ServerSettings settings, ModelHost host, List<KeyValuePair<string, JsonNode?>> changes, bool reload)
    {
        string body = new JsonObject
        {
            ["settings"] = new JsonObject(changes.Select(c => KeyValuePair.Create(c.Key, c.Value?.DeepClone()))),
            ["reload"] = reload,
        }.ToJsonString();
        return AdapterPeers.OnEveryPeer(settings, host, TimeSpan.Zero, async (http, baseUrl, address, model) =>
        {
            using var content = new StringContent(body, Encoding.UTF8, "application/json");
            using var answer = await http.PutAsync($"{baseUrl}/v1/models/{Uri.EscapeDataString(model)}/settings?peers=none", content);
            return answer.IsSuccessStatusCode ? AdapterPeers.Result(address, model, "changed")
                : AdapterPeers.Result(address, model, "failed", detail: $"PUT settings answered {(int)answer.StatusCode}"
                    + ((int)answer.StatusCode == 404 ? " (an older build has no settings)" : ""));
        });
    }
}
