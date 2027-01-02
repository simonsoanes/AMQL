using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;

namespace Amql.Server;

// ── Prompt- and prefix-tuning adapters on a served model (docs/prompt-prefix-tuning.md, "Serving") ─────────────
//
//   GET    /v1/models/{id}/virtual-tokens          what the model holds, its default, and whether it runs them
//   PUT    /v1/models/{id}/virtual-tokens/{name}   {"path": "<adapter folder on the server>"}: hold it (kept over restarts)
//   DELETE /v1/models/{id}/virtual-tokens/{name}   take one given over the API off again
//
// A chat request picks one with "amql": {"virtual_tokens": "<name>"} ("none": not even the container's default).

/// <summary>The virtual-token adapter a request picks.</summary>
internal static class VirtualTokenRequest
{
    /// <summary>The request's pick: an adapter, or <c>None</c> for the model alone; (null, false) when it picks
    /// nothing (the container's default runs, if any). A name the model does not hold, or a model that cannot run one,
    /// is a 400 that says why.</summary>
    public static (VirtualTokenAdapter? Adapter, bool None) Read(JsonElement body, ModelHost host)
    {
        if (body.ValueKind != JsonValueKind.Object || !body.TryGetProperty("amql", out var own) || own.ValueKind != JsonValueKind.Object ||
            !own.TryGetProperty("virtual_tokens", out var v) || v.ValueKind == JsonValueKind.Null)
        {
            return (null, false);
        }
        if (v.ValueKind != JsonValueKind.String || v.GetString() is not { Length: > 0 } name)
        {
            throw new ApiException(400, "'amql.virtual_tokens' is the name of one virtual-token adapter, or \"none\"", param: "amql.virtual_tokens");
        }
        if (name == "none")
        {
            return (null, true);
        }
        if (host.VirtualTokensRefusal is { } why)
        {
            throw new ApiException(400, $"model '{host.Id}' runs no virtual-token adapter: {why}", code: "adapter_unavailable", param: "amql.virtual_tokens");
        }
        var adapter = host.VirtualTokensNamed(name) ?? throw new ApiException(400,
            $"model '{host.Id}' has no virtual-token adapter named '{name}' ({(host.VirtualTokenAdapters is { Count: > 0 } all ? "it has " + string.Join(", ", all.Select(a => a.Adapter.Name)) : "it has none")})",
            code: "adapter_not_found", param: "amql.virtual_tokens");
        if (host.VirtualTokensRefusalFor(adapter.Tuning) is { } refused)
        {
            throw new ApiException(400, $"model '{host.Id}' runs no {(adapter.Tuning == VirtualTuning.Prompt ? "prompt" : "prefix")} adapter, as '{name}' is: {refused}",
                code: "adapter_unavailable", param: "amql.virtual_tokens");
        }
        return (adapter, false);
    }
}

internal static class VirtualTokenRoutes
{
    private static readonly JsonSerializerOptions Json = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings)
    {
        app.MapGet("/v1/models/{id}/virtual-tokens", (string id) => Results.Json(Listed(Loaded(registry, id)), Json));

        app.MapPut("/v1/models/{id}/virtual-tokens/{name}", async (HttpContext ctx, string id, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            CheckName(name);
            var host = Loaded(registry, id);
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            var body = doc!.RootElement;
            string path = body.TryGetProperty("path", out var p) && p.ValueKind == JsonValueKind.String && p.GetString() is { Length: > 0 } given
                ? Path.GetFullPath(given)
                : throw new ApiException(400, "name the adapter's folder on the server: {\"path\": \"...\"}", param: "path");
            if (!VirtualTokenAdapter.Is(path))
            {
                throw new ApiException(400, $"{path} holds no {VirtualTokenAdapter.PromptFormat} or {VirtualTokenAdapter.PrefixFormat} adapter", code: "invalid_adapter", param: "path");
            }
            VirtualTokenAdapter added;
            try
            {
                added = host.AddVirtualTokens(name, path);
            }
            catch (InvalidDataException e)
            {
                throw new ApiException(400, e.Message, code: "invalid_adapter", param: "path");
            }
            ServerApp.Log($"{id}: virtual-token adapter '{name}' ({added.Format}, {added.Tokens} tokens) added");
            return Results.Json(Listed(host), Json);
        });

        app.MapDelete("/v1/models/{id}/virtual-tokens/{name}", (HttpContext ctx, string id, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            CheckName(name);
            var host = Loaded(registry, id);
            if (!host.RemoveVirtualTokens(name))
            {
                throw new ApiException(404, host.VirtualTokensNamed(name) is not null
                    ? $"'{name}' is baked into {id}'s container: take it out with amql-cli virtual-tokens unbake"
                    : $"{id} has no virtual-token adapter named '{name}' given over the API", code: "adapter_not_found", param: "name");
            }
            ServerApp.Log($"{id}: virtual-token adapter '{name}' removed");
            return Results.Json(Listed(host), Json);
        });
    }

    private static void CheckName(string name)
    {
        if (name.Length == 0 || name == "none" || name is "." or ".." || name.Any(c => !(char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-' or '+')))
        {
            throw new ApiException(400, $"'{name}' is not an adapter name: letters, digits and . _ - + only, and not \"none\"", param: "name");
        }
    }

    private static ModelHost Loaded(ModelRegistry registry, string id)
    {
        var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
        lock (model.Sync)
        {
            return model.State == ModelState.Loaded && model.Host is { } host ? host
                : throw new ApiException(409, $"{id} is not loaded", code: "model_not_loaded");
        }
    }

    internal static JsonObject Listed(ModelHost host) => new()
    {
        ["model"] = host.Id,
        ["available"] = host.VirtualTokensRefusal is null,
        ["reason"] = host.VirtualTokensRefusal,
        ["prompt_reason"] = host.VirtualTokensRefusalFor(VirtualTuning.Prompt),
        ["prefix_reason"] = host.VirtualTokensRefusalFor(VirtualTuning.Prefix),
        ["default"] = host.VirtualTokensDefault?.Name,
        ["note"] = host.VirtualTokensNote,
        ["adapters"] = new JsonArray(host.VirtualTokenAdapters.Select(x => (JsonNode?)new JsonObject
        {
            ["name"] = x.Adapter.Name,
            ["kind"] = x.Adapter.Tuning == VirtualTuning.Prompt ? "prompt" : "prefix",
            ["format"] = x.Adapter.Format,
            ["virtual_tokens"] = x.Adapter.Tokens,
            ["origin"] = x.Origin,
            ["path"] = x.Adapter.Dir,
            ["sha256"] = x.Adapter.Fingerprint,
        }).ToArray()),
    };
}
