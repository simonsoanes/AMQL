using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

/// <summary>
/// A model's dynamic adapters (docs/server.md, "Dynamic adapters"):
/// <list type="bullet">
/// <item><c>GET /v1/models/{id}/dynamic-adapters</c>: the mode, whether it serves and why not, its store and
/// limits, its counts, and each prefix with its active version and its scenarios.</item>
/// <item><c>POST /v1/models/{id}/dynamic-adapters/refresh</c>: reads the registry now (after an offline bake) and
/// loads or stops serving versions to match; answers as GET.</item>
/// <item><c>DELETE /v1/models/{id}/dynamic-adapters/{prefix}</c>: leaves the prefix with no active version
/// (<c>?candidates=true</c> also deletes its candidates); answers as GET.</item>
/// </list>
/// The two that change anything are managed as the adapter routes are. A model that is not loaded, or whose mode
/// is off, answers a short state.
/// </summary>
internal static class DynamicAdapterRoutes
{
    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings)
    {
        app.MapGet("/v1/models/{id}/dynamic-adapters", (string id) =>
        {
            var (spec, host, dynamic) = Find(registry, settings, id);
            return Results.Json(dynamic?.Status() ?? Short(id, spec, host, settings), Json);
        });

        app.MapPost("/v1/models/{id}/dynamic-adapters/refresh", async (HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var (spec, host, dynamic) = Find(registry, settings, id);
            if (dynamic is null)
            {
                return Results.Json(Short(id, spec, host, settings), Json);
            }
            await Task.Run(() => dynamic.Refresh(asked: true));
            return Results.Json(dynamic.Status(), Json);
        });

        app.MapDelete("/v1/models/{id}/dynamic-adapters/{prefix}", async (HttpContext ctx, string id, string prefix) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var (spec, host, dynamic) = Find(registry, settings, id);
            if (dynamic is null)
            {
                throw new ApiException(409, $"{id} has no dynamic adapters now (it is not loaded, or their mode is off)", code: "dynamic_adapters_off");
            }
            bool candidates = ctx.Request.Query["candidates"].FirstOrDefault() is { } c &&
                (c.Equals("true", StringComparison.OrdinalIgnoreCase) || c == "1");
            bool deactivated, deleted = false;
            try
            {
                deactivated = dynamic.Store.Deactivate(prefix);
                if (candidates)
                {
                    deleted = dynamic.Store.DeleteCandidates(prefix);
                }
            }
            catch (ArgumentException e)
            {
                throw new ApiException(400, e.Message, param: "prefix");
            }
            if (!deactivated && !deleted)
            {
                throw new ApiException(404, $"{id} has no active dynamic adapter{(candidates ? " or candidates" : "")} for prefix '{prefix}'",
                    code: "dynamic_adapter_not_found", param: "prefix");
            }
            await Task.Run(() => dynamic.Refresh(asked: true));
            ServerApp.Log($"dynamic adapters: {id}: prefix {prefix} " + (deactivated ? "deactivated" : "had no active version") +
                (deleted ? ", its candidates deleted" : ""));
            var answer = dynamic.Status();
            answer["changed"] = new JsonObject { ["prefix"] = prefix, ["deactivated"] = deactivated, ["candidates_deleted"] = deleted };
            return Results.Json(answer, Json);
        });
    }

    // The model's host when it is loaded, and its dynamic adapters when their mode is not off.
    private static (ConfiguredModel Spec, ModelHost? Host, DynamicAdapterHost? Dynamic) Find(ModelRegistry registry, ServerSettings settings, string id)
    {
        var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
        ModelHost? host;
        ConfiguredModel spec;
        lock (model.Sync)
        {
            host = model.State == ModelState.Loaded ? model.Host : null;
            spec = model.Spec;
        }
        return (spec, host, host?.DynamicAdapters(settings));
    }

    private static JsonObject Short(string id, ConfiguredModel spec, ModelHost? host, ServerSettings settings)
    {
        var mode = DynamicAdapterHost.ModeOf((host?.Defaults ?? spec.Defaults).DynamicAdapters) ?? settings.DynamicAdapters.Mode;
        return new JsonObject
        {
            ["model"] = id,
            ["loaded"] = host is not null,
            ["mode"] = host is null || host.Generator is not null ? DynamicAdapterHost.ModeName(mode) : "off",
            ["serving"] = false,
            ["serving_refusal"] = host is null ? "the model is not loaded"
                : host.Generator is null ? "the model does not chat"
                : mode == DynamicAdapterMode.Off ? "the mode is off"
                : "the store could not be opened (see the log)",
        };
    }
}
