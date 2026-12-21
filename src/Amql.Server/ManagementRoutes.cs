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
            await registry.UnloadAsync(model, doc is not null && Flag(doc.RootElement, "if_idle"), ctx.RequestAborted, endWanting: true);
            return Results.Json(modelJson(model), Json);
        });

        // ── a waiting model's cluster: try now ──────────────────────────
        app.MapPost("/v1/models/{id}/cluster/retry", async (HttpContext ctx, string id) =>
        {
            Manager(ctx, settings);
            Available(backend);
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            if (model.Spec.Distribution is null)
            {
                throw NoDistribution(id);
            }
            // The attempt runs in the background; the answer is where the cluster is now (forming).
            var attempt = registry.RetryNowAsync(model, CancellationToken.None);
            _ = attempt.ContinueWith(t => t.Exception, TaskContinuationOptions.OnlyOnFaulted);
            return Results.Json(ClusterJson(model), Json, statusCode: 202);
        });

        // ── what a distribution would get, changing nothing ─────────────
        app.MapPost("/v1/models/{id}/cluster/plan", async (HttpContext ctx, string id) =>
        {
            Manager(ctx, settings);
            Available(backend);
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            using var doc = await Body(ctx, required: false);
            ClusterSpec spec;
            if (doc is null)
            {
                spec = model.Spec.Distribution ?? throw new ApiException(400, "give a distribution (as PUT /v1/models/{id}/cluster takes), or set one first");
            }
            else
            {
                spec = ParseDistribution(doc.RootElement, id, except: null);
            }
            var config = model.Spec;
            return Results.Json(await PlanJson(registry, id, config.Path, config.Context, spec, ctx.RequestAborted), Json);
        });

        // A plan for a container the server does not list (a preview adds nothing to the server).
        app.MapPost("/v1/cluster/plan", async (HttpContext ctx) =>
        {
            Manager(ctx, settings);
            Available(backend);
            using var doc = await Body(ctx, required: true);
            var body = doc!.RootElement;
            string container = body.TryGetProperty("container", out var c) && c.ValueKind == JsonValueKind.String && c.GetString() is { Length: > 0 } p
                ? Path.GetFullPath(p)
                : throw new ApiException(400, "'container' is a container's folder on this host", param: "container");
            if (!File.Exists(Path.Combine(container, "index.json")))
            {
                throw new ApiException(400, $"'{container}' is not a container on this host", param: "container");
            }
            string id = Path.GetFileName(Path.TrimEndingDirectorySeparator(container));
            var spec = ParseDistribution(body, id, except: "container");
            return Results.Json(await PlanJson(registry, id, container, null, spec, ctx.RequestAborted), Json);
        });

        // ── what other nodes are, without joining them ──────────────────
        app.MapPost("/v1/cluster/probe", async (HttpContext ctx) =>
        {
            Manager(ctx, settings);
            Available(backend);
            using var doc = await Body(ctx, required: true);
            var body = doc!.RootElement;
            if (!body.TryGetProperty("nodes", out var list) || list.ValueKind != JsonValueKind.Array || list.GetArrayLength() == 0 ||
                list.EnumerateArray().Any(n => n.ValueKind != JsonValueKind.String))
            {
                throw new ApiException(400, "'nodes' lists the nodes to probe, as \"host:port\"", param: "nodes");
            }
            var addresses = list.EnumerateArray().Select(n => n.GetString()!.Trim()).ToList();
            ClusterKey key;
            try
            {
                key = ProbeKey(body, registry.Keys);
            }
            catch (ClusterException e)
            {
                throw new ApiException(400, e.Message, param: "key_name");
            }
            // "container": a model id this server lists (preferred) or a container folder; "model" as the id too.
            string? container = null;
            if (body.TryGetProperty("container", out var c))
            {
                string given = c.ValueKind == JsonValueKind.String && c.GetString() is { Length: > 0 } p ? p
                    : throw new ApiException(400, "'container' is a model id of this server or a container's folder on this host", param: "container");
                container = registry.Find(given)?.Spec.Path ?? Path.GetFullPath(given);
                if (!File.Exists(Path.Combine(container, "index.json")))
                {
                    throw new ApiException(400, $"'{given}' is neither a model of this server nor a container on this host", param: "container");
                }
            }
            else if (body.TryGetProperty("model", out var mv) && mv.ValueKind == JsonValueKind.String)
            {
                container = (registry.Find(mv.GetString()!) ?? throw ModelRegistry.NotFound(mv.GetString()!)).Spec.Path;
            }
            var probes = await backend.ProbeAsync(addresses, key, container, ctx.RequestAborted)
                         ?? throw new ApiException(501, "this cluster backend cannot probe", "not_implemented", "cluster_not_available");
            return Results.Json(ProbeAnswer(probes), Json);
        });

        // ── frequent prefixes on disk (BatchScheduler.Prefixes.cs) ──────
        app.MapGet("/amql/prefixes", (HttpContext ctx) =>
        {
            Manager(ctx, settings);   // the list names what is held from prompts
            var data = new JsonArray();
            foreach (var m in registry.Models)
            {
                if (m.Host?.Generator?.Batch?.Prefixes is { } store)
                {
                    var o = store.Describe();
                    o["model"] = m.Id;
                    data.Add(o);
                }
            }
            return Results.Json(new JsonObject { ["data"] = data }, Json);
        });

        app.MapDelete("/amql/prefixes", (HttpContext ctx) =>
        {
            Manager(ctx, settings);
            int cleared = 0;
            foreach (var m in registry.Models)
            {
                cleared += m.Host?.Generator?.Batch?.Prefixes?.Clear() ?? 0;
            }
            return Results.Json(new JsonObject { ["deleted"] = cleared }, Json);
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
        o["distribution"] = ServerApp.ClusterSummary(m, spec, cluster);
        if (cluster is not null)
        {
            o["plan"] = cluster.PlanJson.DeepClone();
            o["plan_text"] = cluster.PlanText;
        }
        return o;
    }

    /// <summary>The key a probe proves: <c>"key"</c> (its own), <c>"key_name"</c> (one of this host's), or the default.</summary>
    private static ClusterKey ProbeKey(JsonElement body, ClusterKeyRing ring)
    {
        if (body.TryGetProperty("key", out var k))
        {
            return k.ValueKind == JsonValueKind.String && k.GetString() is { Length: > 0 } secret ? new ClusterKey("probe", secret)
                : throw new ApiException(400, "'key' is a shared secret, as text", param: "key");
        }
        string? name = body.TryGetProperty("key_name", out var n) ? n.ValueKind == JsonValueKind.String ? n.GetString() : null : null;
        return new ClusterSpec([], null, null, name, null).ResolveKey(ring);
    }

    private static JsonObject ProbeJson(ClusterProbe p) => new()
    {
        ["address"] = p.Address,
        ["reachable"] = p.Reachable,
        ["key_ok"] = p.KeyOk,
        ["version"] = p.Version,
        ["same_build"] = p.SameBuild,
        ["device"] = p.Device,
        ["free_bytes"] = p.FreeBytes,
        ["capacity"] = p.CapacityBytes,
        ["has_container"] = p.HasContainer,
        ["state"] = p.State,
        ["error"] = p.Error,
    };

    /// <summary>The probe's answer: each node in request order, carrying the address asked for.</summary>
    private static JsonObject ProbeAnswer(IReadOnlyList<ClusterProbe> probes) => new()
    {
        ["build"] = Amql.Inference.Distributed.TpComputation.Build,
        ["nodes"] = new JsonArray(probes.Select(p => (JsonNode?)ProbeJson(p)).ToArray()),
    };

    /// <summary>A distribution in a body (<paramref name="except"/>, a field the route reads itself, left out);
    /// 400 when it is not one.</summary>
    private static ClusterSpec ParseDistribution(JsonElement body, string id, string? except)
    {
        try
        {
            if (except is null || !body.TryGetProperty(except, out _))
            {
                return ClusterSpec.Parse(body, "the body", id);
            }
            var copy = JsonNode.Parse(body.GetRawText())!.AsObject();
            copy.Remove(except);
            using var doc = JsonDocument.Parse(copy.ToJsonString());
            return ClusterSpec.Parse(doc.RootElement, "the body", id);
        }
        catch (InvalidDataException e)
        {
            throw new ApiException(400, e.Message);
        }
    }

    /// <summary>
    /// The plan a distribution would get (the nodes asked what they offer; nothing joined or loaded), each
    /// node's bytes and capacity in it (the coordinator first, as <c>"coordinator"</c>), and the probe of the
    /// container on each node. Always 200: a plan that cannot be made is <c>"plan": null</c> with the reason
    /// in <c>error</c>, and in a node's <c>error</c> where that node is the cause.
    /// </summary>
    private static async Task<JsonObject> PlanJson(ModelRegistry registry, string id, string container, Amql.Vindex3.ContextExtension? context,
        ClusterSpec spec, CancellationToken cancel)
    {
        container.NotMicromodel(id);
        var backend = registry.Backend;
        ClusterKey? key = null;
        string? error = null;
        try
        {
            key = spec.ResolveKey(registry.Keys);
        }
        catch (ClusterException e)
        {
            error = e.Message;
        }
        var addresses = spec.Nodes.Select(n => n.Address).ToList();
        IReadOnlyList<ClusterProbe> probes = key is null ? [] : await backend.ProbeAsync(addresses, key, container, cancel) ?? [];
        ClusterPlanPreview? plan = null;
        string? failedNode = null;
        if (key is not null)
        {
            try
            {
                plan = await backend.PlanAsync(new ClusterFormRequest(id, container, context, spec.Context, spec.Nodes, spec.Capacity, key,
                    ModelHost.DeviceGate), cancel);
            }
            catch (Exception e) when (e is ClusterException or NotSupportedException or IOException)
            {
                error = e.Message;
                failedNode = (e as ClusterException)?.Node;
            }
        }
        var nodes = new JsonArray();
        var all = new List<(string Address, long? Given)> { ("coordinator", spec.Capacity) };
        all.AddRange(spec.Nodes.Select(n => (n.Address, n.Capacity)));
        for (int i = 0; i < all.Count; i++)
        {
            var probe = i == 0 ? null : probes.ElementAtOrDefault(i - 1);
            string? nodeError = i == 0 ? null : probe?.Error ?? (all[i].Address == failedNode ? error : null);
            nodes.Add(new JsonObject
            {
                ["address"] = all[i].Address,
                ["node"] = i,
                ["bytes"] = plan is not null && i < plan.Bytes.Count ? plan.Bytes[i] : null,
                ["capacity"] = plan is not null && i < plan.Capacities.Count ? plan.Capacities[i] : all[i].Given ?? probe?.CapacityBytes,
                ["error"] = nodeError,
            });
        }
        return new JsonObject
        {
            ["model"] = id,
            ["distribution"] = spec.ToJson(),
            ["plan"] = plan?.Plan.DeepClone(),
            ["plan_text"] = plan?.Text,
            ["nodes"] = nodes,
            ["probe"] = ProbeAnswer(probes),
            ["error"] = error,
        };
    }

    /// <summary>A model's <c>cluster</c> object, as <c>GET /v1/models/{id}</c> gives it.</summary>
    private static JsonObject ClusterJson(ServedModel m)
    {
        ClusterSpec? spec;
        IDistributedModel? cluster;
        lock (m.Sync)
        {
            (spec, cluster) = (m.Spec.Distribution, m.Cluster);
        }
        return ServerApp.ClusterSummary(m, spec ?? throw NoDistribution(m.Id), cluster);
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
    internal static void Manager(HttpContext ctx, ServerSettings settings)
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

    internal static bool Flag(JsonElement body, string name) =>
        body.TryGetProperty(name, out var v) && (v.ValueKind == JsonValueKind.True ||
            (v.ValueKind != JsonValueKind.False ? throw new ApiException(400, $"'{name}' is true or false", param: name) : false));

    /// <summary>The JSON body (an object), or null when there is none and none is required.</summary>
    internal static async Task<JsonDocument?> Body(HttpContext ctx, bool required)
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
