using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Inference.DynamicAdapters;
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
/// (<c>?candidates=true</c> also deletes its candidates); <c>?purge=true</c> removes everything of it: every version,
/// its folders, candidates, text and counts, its LoRAs from the device (a bake of it is cancelled first); answers as
/// GET.</item>
/// <item><c>POST /v1/models/{id}/dynamic-adapters/bake</c>: bakes one prefix (named by <c>prefix</c>, or by the
/// <c>system</c> or <c>messages</c> and <c>tools</c> a request sends; <c>"prefix": "all"</c> for every prefix with
/// something to promote) on the serving engine, between requests; a version that passes is kept ready, not served,
/// unless <c>"activate": true</c>; 202 with the job (<c>"wait": true</c>: 200 with
/// it once it has ended). One bake at a time (409).</item>
/// <item><c>GET /v1/models/{id}/dynamic-adapters/bake</c>: the running or last bake (<c>?since=N</c>: its log
/// lines from the Nth on).</item>
/// <item><c>DELETE /v1/models/{id}/dynamic-adapters/bake</c>: cancels the running bake; the active version stays.</item>
/// <item><c>POST /v1/models/{id}/dynamic-adapters/{prefix}/activate</c>: serves a ready version (<c>{"version"}</c>, else
/// the newest ready one) from the prefix's next request; answers as GET with <c>changed</c>.</item>
/// </list>
/// Those that change anything are managed as the adapter routes are. A model that is not loaded, or whose mode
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
            return Results.Json(Described(registry, settings, id), Json);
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

        app.MapPost("/v1/models/{id}/dynamic-adapters/bake", async (HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var dynamic = Dynamic(registry, settings, id);
            using var doc = await ManagementRoutes.Body(ctx, required: false);
            var body = doc?.RootElement ?? EmptyBody;
            var options = DynamicBakeOptions.From(body);
            bool wait = ManagementRoutes.Flag(body, "wait");
            bool peers = AdapterRoutes.Propagate(ctx, settings);
            // A saved sample set (development only, --dynamic-keep-samples): its prefix is the bake's, nothing else.
            if (body.ValueKind == JsonValueKind.Object && body.TryGetProperty("samples_file", out _) &&
                new[] { "prefix", "system", "messages", "tools" }.FirstOrDefault(k => body.TryGetProperty(k, out _)) is { } clash)
            {
                throw new ApiException(400, $"'samples_file' names its prefix itself: '{clash}' cannot come with it", param: clash);
            }
            var replay = body.ValueKind == JsonValueKind.Object && body.TryGetProperty("samples_file", out var file)
                ? dynamic.ReplaySamples(file.ValueKind == JsonValueKind.String ? file.GetString()! : throw new ApiException(400, "'samples_file' is a file name", param: "samples_file"))
                : null;
            var prefixes = replay is null ? Scope(dynamic, body, options) : [replay.Prefix.Hash];
            var job = dynamic.StartBake(options, prefixes, replay is null ? "request" : "replay", peers && replay is null, replay: replay);
            if (!wait)
            {
                return Results.Json(job.ToJson(), Json, statusCode: 202);
            }
            try
            {
                await job.Done.WaitAsync(ctx.RequestAborted);
            }
            catch (OperationCanceledException)
            {
                // The caller went away: the bake goes on, and GET follows it.
            }
            return Results.Json(job.ToJson(since: 0), Json);
        });

        app.MapGet("/v1/models/{id}/dynamic-adapters/bake", (HttpContext ctx, string id) =>
        {
            var job = Dynamic(registry, settings, id).Bake
                ?? throw new ApiException(404, $"{id} has not baked since it was loaded", code: "dynamic_bake_not_found");
            int? since = ctx.Request.Query["since"].FirstOrDefault() is { } text
                ? int.TryParse(text, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int n) ? n
                    : throw new ApiException(400, "'since' is a line number (0 or more)", param: "since")
                : null;
            return Results.Json(job.ToJson(since), Json);
        });

        app.MapDelete("/v1/models/{id}/dynamic-adapters/bake", async (HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var dynamic = Dynamic(registry, settings, id);
            var job = dynamic.Bake;
            if (job is null || !dynamic.CancelBake("cancelled by a caller"))
            {
                throw new ApiException(404, $"{id} has no bake running", code: "dynamic_bake_not_running");
            }
            // It stops at its next check (between two training turns at the latest) and frees what it holds.
            try
            {
                await job.Done.WaitAsync(TimeSpan.FromSeconds(60), ctx.RequestAborted);
            }
            catch (Exception e) when (e is TimeoutException or OperationCanceledException)
            {
            }
            return Results.Json(job.ToJson(), Json);
        });

        app.MapPost("/v1/models/{id}/dynamic-adapters/{prefix}/activate", async (HttpContext ctx, string id, string prefix) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var (_, host, _) = Find(registry, settings, id);
            var dynamic = Dynamic(registry, settings, id);
            bool propagate = AdapterRoutes.Propagate(ctx, settings);
            using var doc = await ManagementRoutes.Body(ctx, required: false);
            string? version = doc?.RootElement.TryGetProperty("version", out var v) == true && v.ValueKind != JsonValueKind.Null
                ? v.ValueKind == JsonValueKind.String ? v.GetString() : throw new ApiException(400, "'version' is a version's name (vNNNN)", param: "version")
                : null;
            string activated;
            try
            {
                activated = await Task.Run(() => dynamic.ActivateVersion(prefix, version));
            }
            catch (ArgumentException e)
            {
                throw new ApiException(400, e.Message, param: "prefix");
            }
            var answer = dynamic.Status();
            var p = answer["prefixes"]!.AsArray().FirstOrDefault(x => (string?)x?["hash"] == prefix)?["active"];
            answer["changed"] = new JsonObject
            {
                ["prefix"] = prefix,
                ["version"] = activated,
                ["loaded"] = p?["loaded"]?.DeepClone(),
                ["error"] = p?["error"]?.DeepClone(),
            };
            if (propagate && host is not null)
            {
                answer["peers"] = await DynamicAdapterPeers.PushAsync(settings, host, dynamic, prefix, activated, "active");
            }
            return Results.Json(answer, Json);
        });

        // A finished version sent by a peer (DynamicAdapterPeers): never propagated again.
        app.MapPut("/v1/models/{id}/dynamic-adapters/{prefix}/versions/{version}", async (HttpContext ctx, string id, string prefix, string version) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var (_, host, dynamic) = Find(registry, settings, id);
            if (host is null || dynamic is null)
            {
                throw new ApiException(409, $"{id} has no dynamic adapters now (it is not loaded, or their mode is off)", code: "dynamic_adapters_off");
            }
            string state = ctx.Request.Query["state"].FirstOrDefault() ?? "ready";
            if (state is not ("ready" or "active"))
            {
                throw new ApiException(400, $"state is ready or active, not '{state}'", param: "state");
            }
            if (ctx.Request.Query["container"].FirstOrDefault() is { } container && container != host.ContainerIdentity)
            {
                throw new ApiException(409, $"{id} serves another container ({host.ContainerIdentity}, not {container}): a version is for the weights it was baked on",
                    code: "different_container");
            }
            string dir = Path.Combine(Path.GetTempPath(), $"amql-dynamic-received-{Guid.NewGuid():N}");
            try
            {
                Directory.CreateDirectory(dir);
                string zip = Path.Combine(dir, "version.zip");
                await using (var file = File.Create(zip))
                {
                    await ctx.Request.Body.CopyToAsync(file, ctx.RequestAborted);
                }
                string files = Path.Combine(dir, "files");
                try
                {
                    System.IO.Compression.ZipFile.ExtractToDirectory(zip, files);
                }
                catch (Exception e) when (e is InvalidDataException or IOException)
                {
                    throw new ApiException(400, $"the body is not a zip of the version's files: {e.Message}");
                }
                // The files may sit in one folder inside the zip.
                if (!Directory.EnumerateFiles(files).Any() && Directory.GetDirectories(files) is [var only])
                {
                    files = only;
                }
                JsonObject changed;
                try
                {
                    changed = await Task.Run(() => DynamicAdapterPeers.Receive(host, dynamic, prefix, version, state, files));
                }
                catch (ArgumentException e)
                {
                    throw new ApiException(400, e.Message, param: "prefix");
                }
                var answer = dynamic.Status();
                answer["changed"] = changed;
                return Results.Json(answer, Json);
            }
            finally
            {
                try
                {
                    Directory.Delete(dir, recursive: true);
                }
                catch (IOException)
                {
                }
            }
        });

        // Only on request, never at load: every peer model of the same container made to carry this model's finished versions.
        app.MapPost("/v1/models/{id}/dynamic-adapters/sync", async (HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var (_, host, dynamic) = Find(registry, settings, id);
            if (host is null || dynamic is null)
            {
                throw new ApiException(409, $"{id} has no dynamic adapters now (it is not loaded, or their mode is off)", code: "dynamic_adapters_off");
            }
            var peers = settings.Peers.Count == 0 ? new JsonArray() : await DynamicAdapterPeers.SyncAsync(settings, host, dynamic);
            return Results.Json(new JsonObject { ["model"] = id, ["peers"] = peers }, Json);
        });

        app.MapDelete("/v1/models/{id}/dynamic-adapters/{prefix}", async (HttpContext ctx, string id, string prefix) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var (spec, host, dynamic) = Find(registry, settings, id);
            if (dynamic is null)
            {
                throw new ApiException(409, $"{id} has no dynamic adapters now (it is not loaded, or their mode is off)", code: "dynamic_adapters_off");
            }
            bool propagate = AdapterRoutes.Propagate(ctx, settings);
            bool candidates = QueryFlag(ctx, "candidates");
            if (QueryFlag(ctx, "purge"))
            {
                // Everything of the prefix, here and on every peer; 404 only when none of them held anything of it.
                JsonObject purged;
                try
                {
                    purged = await dynamic.PurgeAsync(prefix);
                }
                catch (ArgumentException e)
                {
                    throw new ApiException(400, e.Message, param: "prefix");
                }
                JsonArray? peers = propagate && host is not null ? await DynamicAdapterPeers.PurgeAsync(settings, host, prefix) : null;
                bool anywhere = (bool?)purged["existed"] == true ||
                                (peers ?? []).OfType<JsonObject>().Any(r => (string?)r["state"] == "changed");
                if (!anywhere)
                {
                    throw new ApiException(404, $"{id} has nothing of prefix '{prefix}'{(peers is null ? "" : ", nor have its peers")} (it is marked purged all the same)",
                        code: "dynamic_adapter_not_found", param: "prefix");
                }
                var purgedAnswer = dynamic.Status();
                purgedAnswer["changed"] = purged;
                if (peers is not null)
                {
                    purgedAnswer["peers"] = peers;
                }
                return Results.Json(purgedAnswer, Json);
            }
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
            // The peers leave the prefix unserved too; candidates are each server's own and stay where they are.
            if (propagate && deactivated && host is not null)
            {
                answer["peers"] = await DynamicAdapterPeers.DeactivateAsync(settings, host, prefix);
            }
            return Results.Json(answer, Json);
        });
    }

    /// <summary>A model's dynamic adapters as GET answers them.</summary>
    internal static JsonObject Described(ModelRegistry registry, ServerSettings settings, string id)
    {
        var (spec, host, dynamic) = Find(registry, settings, id);
        return dynamic?.Status() ?? Short(id, spec, host, settings);
    }

    private static readonly JsonElement EmptyBody = JsonDocument.Parse("{}").RootElement.Clone();

    // A query flag: true or 1.
    private static bool QueryFlag(HttpContext ctx, string name) =>
        ctx.Request.Query[name].FirstOrDefault() is { } v && (v.Equals("true", StringComparison.OrdinalIgnoreCase) || v == "1");

    // The model's dynamic adapters, or a 409 when it has none now.
    private static DynamicAdapterHost Dynamic(ModelRegistry registry, ServerSettings settings, string id) =>
        Find(registry, settings, id).Dynamic
            ?? throw new ApiException(409, $"{id} has no dynamic adapters now (it is not loaded, or their mode is off)", code: "dynamic_adapters_off");

    /// <summary>
    /// The prefixes a bake is for: the one <c>prefix</c> names (a hash), or the hash of the <c>system</c> prompt (or
    /// the <c>messages</c>, whose first may be the system prompt) and the <c>tools</c> sent, hashed as a request's
    /// are; both given, they must agree. <c>"prefix": "all"</c> is every prefix whose traffic promotes tools its
    /// active version does not bake. Neither given is a 400 that lists those prefixes; a prefix with no candidates
    /// is a 404.
    /// </summary>
    internal static IReadOnlyList<string> Scope(DynamicAdapterHost dynamic, JsonElement body, DynamicBakeOptions options)
    {
        string? named = body.TryGetProperty("prefix", out var pv) && pv.ValueKind != JsonValueKind.Null
            ? pv.ValueKind == JsonValueKind.String && pv.GetString() is { Length: > 0 } p ? p : throw new ApiException(400, "'prefix' is a prefix's hash, or \"all\"", param: "prefix")
            : null;
        DynamicPrefix? sent = SentPrefix(body);
        if (named == "all")
        {
            if (sent is not null)
            {
                throw new ApiException(400, "\"prefix\": \"all\" bakes every prefix: leave out 'system', 'messages' and 'tools'", param: "prefix");
            }
            return DynamicBake.Promotable(dynamic.Store, options.MinSeen).Select(x => x.Prefix).ToList();
        }
        if (named is not null && sent is not null && named != sent.Hash)
        {
            throw new ApiException(400, $"'prefix' {named} is not the prefix of the system prompt and tools sent ({sent.Hash})", param: "prefix");
        }
        string hash = named ?? sent?.Hash ?? throw new ApiException(400,
            "a bake is for one prefix: name it ('prefix': its hash) or send the 'system' prompt (or the 'messages') and the 'tools' a request sends " +
            "(\"prefix\": \"all\" bakes every prefix); prefixes with tools to promote: " + Promotable(dynamic, options.MinSeen),
            code: "dynamic_bake_scope", param: "prefix");
        try
        {
            if (!dynamic.Store.Prefixes().Contains(hash))
            {
                throw new ApiException(404, sent is not null
                    ? $"no candidates have been recorded for the system prompt and tools sent (prefix {hash})"
                    : $"no candidates have been recorded for prefix {hash}", code: "dynamic_prefix_not_found", param: "prefix");
            }
        }
        catch (ArgumentException e)
        {
            throw new ApiException(400, e.Message, param: "prefix");
        }
        return [hash];
    }

    // The prefix of the system prompt (or messages) and tools a body sends, hashed as DynamicAdapterHost.Plan hashes a request's; null when it sends none.
    private static DynamicPrefix? SentPrefix(JsonElement body)
    {
        bool hasSystem = body.TryGetProperty("system", out var system) && system.ValueKind != JsonValueKind.Null;
        bool hasMessages = body.TryGetProperty("messages", out var messages) && messages.ValueKind != JsonValueKind.Null;
        bool hasTools = body.TryGetProperty("tools", out var tools) && tools.ValueKind != JsonValueKind.Null;
        if (!hasSystem && !hasMessages && !hasTools)
        {
            return null;
        }
        if (hasSystem && hasMessages)
        {
            throw new ApiException(400, "send the system prompt as 'system' or as the first of 'messages', not both", param: "system");
        }
        if (!hasTools || tools.ValueKind != JsonValueKind.Array || tools.GetArrayLength() == 0)
        {
            throw new ApiException(400, "'tools' (the tools a request sends, as it sends them) is needed with 'system' or 'messages': a prefix is the system prompt and the tools",
                param: "tools");
        }
        string text = "";
        if (hasSystem)
        {
            text = system.ValueKind == JsonValueKind.String ? system.GetString()! : throw new ApiException(400, "'system' is the system prompt's text", param: "system");
        }
        else if (hasMessages)
        {
            if (messages.ValueKind != JsonValueKind.Array)
            {
                throw new ApiException(400, "'messages' is a list of messages", param: "messages");
            }
            var list = messages.EnumerateArray().Select((m, i) => ServerApp.ChatMessageFrom(m, $"messages[{i}]")).ToList();
            text = list.Count > 0 && list[0].Role == "system" ? list[0].Content : "";
        }
        var array = new JsonArray(tools.EnumerateArray().Select(t => JsonNode.Parse(t.GetRawText())).ToArray());
        return ScenarioHash.Prefix(text, array);
    }

    private static string Promotable(DynamicAdapterHost dynamic, long minSeen)
    {
        var list = DynamicBake.Promotable(dynamic.Store, minSeen);
        return list.Count == 0 ? "none" : string.Join("; ", list.Select(x => $"{x.Prefix} ({string.Join(", ", x.Baked)})"));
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
