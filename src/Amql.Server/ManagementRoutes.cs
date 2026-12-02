using System.Net;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

/// <summary>
/// The routes that change what the server holds: models added, removed, loaded and unloaded at run time,
/// their distributions, this host's memberships and cluster keys (docs/server.md, "Models at run time"
/// and "Clusters").
/// <para>They need the API key when one is set (as every <c>/v1</c> route does); with none set they answer
/// only callers on this machine. The key routes answer only callers on this machine in any case. Bodies
/// here are never written to <c>AMQL_SERVER_DUMP</c>, since they can carry a cluster key.</para>
/// </summary>
internal static class ManagementRoutes
{
    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings, Func<ServedModel, JsonObject> modelJson)
    {
        var backend = registry.Backend;

        // ── models ──────────────────────────────────────────────────────
        app.MapPut("/v1/models/{id}", async (HttpContext ctx, string id) =>
        {
            Manager(ctx, settings);
            using var doc = await Body(ctx, required: true);
            ConfiguredModel spec;
            try
            {
                spec = ServerConfig.ParseModel(doc!.RootElement, "the body", Directory.GetCurrentDirectory(), id);
            }
            catch (InvalidDataException e)
            {
                throw new ApiException(400, e.Message);
            }
            if (spec.Distribution is not null)
            {
                Available(backend);
            }
            var (model, created) = await registry.PutAsync(spec, ctx.RequestAborted);
            if (Flag(doc!.RootElement, "load"))
            {
                await registry.LoadAsync(model, ctx.RequestAborted);
            }
            return Results.Json(modelJson(model), Json, statusCode: created ? 201 : 200);
        });

        app.MapDelete("/v1/models/{id}", async (HttpContext ctx, string id) =>
        {
            Manager(ctx, settings);
            return await registry.RemoveAsync(id, ctx.RequestAborted)
                ? Results.Json(new JsonObject { ["id"] = id, ["object"] = "model", ["deleted"] = true }, Json)
                : throw ModelRegistry.NotFound(id);
        });

        app.MapPost("/v1/models/{id}/load", async (HttpContext ctx, string id) =>
        {
            Manager(ctx, settings);
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            await registry.LoadAsync(model, ctx.RequestAborted);
            return Results.Json(modelJson(model), Json);
        });

        app.MapPost("/v1/models/{id}/unload", async (HttpContext ctx, string id) =>
        {
            Manager(ctx, settings);
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            using var doc = await Body(ctx, required: false);
            await registry.UnloadAsync(model, doc is not null && Flag(doc.RootElement, "if_idle"), ctx.RequestAborted);
            return Results.Json(modelJson(model), Json);
        });

        // ── a model's distribution ──────────────────────────────────────
        app.MapGet("/v1/models/{id}/cluster", (string id) =>
        {
            Available(backend);
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            return Results.Json(DistributionJson(model), Json);
        });

        app.MapPut("/v1/models/{id}/cluster", async (HttpContext ctx, string id) =>
        {
            Manager(ctx, settings);
            Available(backend);
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            using var doc = await Body(ctx, required: true);
            ClusterSpec spec;
            try
            {
                spec = ClusterSpec.Parse(doc!.RootElement, "the body", id);
            }
            catch (InvalidDataException e)
            {
                throw new ApiException(400, e.Message);
            }
            await registry.SetDistributionAsync(model, spec, ctx.RequestAborted);
            if (Flag(doc!.RootElement, "load"))
            {
                await registry.LoadAsync(model, ctx.RequestAborted);
            }
            return Results.Json(DistributionJson(model), Json);
        });

        app.MapDelete("/v1/models/{id}/cluster", async (HttpContext ctx, string id) =>
        {
            Manager(ctx, settings);
            Available(backend);
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            if (model.Spec.Distribution is null)
            {
                throw NoDistribution(id);
            }
            await registry.SetDistributionAsync(model, null, ctx.RequestAborted);
            return Results.Json(modelJson(model), Json);
        });

        // ── this host's clusters ────────────────────────────────────────
        app.MapGet("/v1/cluster", () =>
        {
            Available(backend);
            var coordinating = new JsonArray();
            foreach (var m in registry.Models)
            {
                if (m.Spec.Distribution is not null)
                {
                    coordinating.Add(DistributionJson(m));
                }
            }
            return Results.Json(new JsonObject
            {
                ["listening"] = backend.Listening,
                ["keys"] = new JsonArray(registry.Keys.Names.Select(n => (JsonNode?)n).ToArray()),
                ["coordinating"] = coordinating,
                ["memberships"] = new JsonArray(backend.Memberships.Select(x => (JsonNode?)MembershipJson(x)).ToArray()),
            }, Json);
        });

        app.MapDelete("/v1/cluster/memberships/{id}", async (HttpContext ctx, string id) =>
        {
            Manager(ctx, settings);
            Available(backend);
            return await backend.LeaveAsync(id, ctx.RequestAborted)
                ? Results.Json(new JsonObject { ["id"] = id, ["object"] = "cluster.membership", ["deleted"] = true }, Json)
                : throw new ApiException(404, $"this host has no cluster membership '{id}'", code: "membership_not_found");
        });

        app.MapPut("/v1/cluster/key", (Delegate)(async (HttpContext ctx) =>
        {
            Manager(ctx, settings);
            Loopback(ctx);
            Available(backend);
            using var doc = await Body(ctx, required: true);
            var body = doc!.RootElement;
            string secret = body.TryGetProperty("key", out var k) && k.ValueKind == JsonValueKind.String && k.GetString() is { Length: > 0 } s ? s
                : throw new ApiException(400, "'key' is the shared secret, as text", param: "key");
            string name = body.TryGetProperty("name", out var n) ? n.ValueKind == JsonValueKind.String && n.GetString() is { Length: > 0 } t ? t
                : throw new ApiException(400, "'name' is the key's name, as text", param: "name") : ClusterKeyRing.DefaultName;
            registry.Keys.Set(new ClusterKey(name, secret));
            return Results.Json(new JsonObject { ["name"] = name, ["set"] = true }, Json);
        }));

        app.MapDelete("/v1/cluster/key", (Delegate)((HttpContext ctx) =>
        {
            Manager(ctx, settings);
            Loopback(ctx);
            Available(backend);
            string? name = ctx.Request.Query["name"].FirstOrDefault();
            return registry.Keys.Clear(name)
                ? Results.Json(new JsonObject { ["name"] = name, ["cleared"] = true }, Json)
                : throw new ApiException(404, name is null ? "this host has no cluster key" : $"this host has no cluster key named '{name}'",
                    code: "key_not_found");
        }));
    }

    private static JsonObject DistributionJson(ServedModel m)
    {
        ClusterSpec? spec;
        IDistributedModel? cluster;
        ModelState state;
        string? error;
        lock (m.Sync)
        {
            (spec, cluster, state, error) = (m.Spec.Distribution, m.Cluster, m.State, m.Error);
        }
        if (spec is null)
        {
            throw NoDistribution(m.Id);
        }
        var o = new JsonObject
        {
            ["model"] = m.Id,
            ["state"] = ServerApp.StateName(state),
        };
        if (error is not null)
        {
            o["error"] = error;
        }
        o["distribution"] = ServerApp.ClusterSummary(spec, cluster);
        if (cluster is not null)
        {
            o["plan"] = cluster.PlanJson.DeepClone();
            o["plan_text"] = cluster.PlanText;
        }
        return o;
    }

    private static JsonObject MembershipJson(ClusterMembership x) => new()
    {
        ["id"] = x.Id,
        ["model"] = x.Model,
        ["container"] = x.ContainerIdentity,
        ["coordinator"] = x.Coordinator,
        ["bytes_held"] = x.BytesHeld,
        ["capacity"] = x.Capacity,
        ["key"] = x.KeyName,
        ["since"] = x.Since.ToString("O"),
    };

    private static ApiException NoDistribution(string id) =>
        new(404, $"the model '{id}' has no distribution: it loads on this host alone", code: "no_distribution");

    private static void Available(IClusterBackend backend)
    {
        if (!backend.Available)
        {
            throw new ApiException(501, NoClusterBackend.ReasonOf(backend), "not_implemented", "cluster_not_available");
        }
    }

    /// <summary>A route that changes the server: with no API key set, only a caller on this machine.</summary>
    private static void Manager(HttpContext ctx, ServerSettings settings)
    {
        if (settings.ApiKey is null && !IsLoopback(ctx))
        {
            throw new ApiException(403, "with no API key set, models and clusters are managed only from this machine", "permission_error",
                "management_needs_api_key");
        }
    }

    private static void Loopback(HttpContext ctx)
    {
        if (!IsLoopback(ctx))
        {
            throw new ApiException(403, "cluster keys are set only from this machine", "permission_error", "loopback_only");
        }
    }

    internal static bool IsLoopback(HttpContext ctx) => ctx.Connection.RemoteIpAddress is { } ip &&
        IPAddress.IsLoopback(ip.IsIPv4MappedToIPv6 ? ip.MapToIPv4() : ip);

    private static bool Flag(JsonElement body, string name) =>
        body.TryGetProperty(name, out var v) && (v.ValueKind == JsonValueKind.True ||
            (v.ValueKind != JsonValueKind.False ? throw new ApiException(400, $"'{name}' is true or false", param: name) : false));

    /// <summary>The JSON body (an object), or null when there is none and none is required.</summary>
    private static async Task<JsonDocument?> Body(HttpContext ctx, bool required)
    {
        using var copy = new MemoryStream();
        await ctx.Request.Body.CopyToAsync(copy, ctx.RequestAborted);
        if (copy.Length == 0)
        {
            return required ? throw new ApiException(400, "the request needs a JSON body") : null;
        }
        copy.Position = 0;
        JsonDocument doc;
        try
        {
            doc = JsonDocument.Parse(copy);
        }
        catch (JsonException)
        {
            // Not the parser's message: it can quote the body, and the body can hold a key.
            throw new ApiException(400, "the request body is not valid JSON");
        }
        if (doc.RootElement.ValueKind != JsonValueKind.Object)
        {
            doc.Dispose();
            throw new ApiException(400, "the request body must be a JSON object");
        }
        return doc;
    }
}
