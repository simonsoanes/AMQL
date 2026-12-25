using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

/// <summary>
/// AMQL Studio in a browser, served by the server itself at <c>/studio/</c> (docs/studio-web-ui.md): files embedded in
/// the assembly, which use the same API as every other client. The files say nothing about the server, so they need no
/// key; everything the page shows it asks the API for, with the key its user gives it.
/// <para>Beside them: <c>GET /amql/nodes</c> (this server and its peers, one entry each) and
/// <c>GET /amql/status/stream</c> (the status once a second), which do not depend on the page being served.</para>
/// </summary>
internal static class StudioRoutes
{
    public const string Path = "/studio";

    private const string Resources = "Studio/";

    /// <summary>How often the machine is sampled for <see cref="MinuteHistory"/>.</summary>
    private static readonly TimeSpan SampleEvery = TimeSpan.FromSeconds(15);

    /// <summary>How long a peer is waited for.</summary>
    internal static TimeSpan PeerTimeout { get; set; } = TimeSpan.FromSeconds(4);

    /// <summary>How long an answer about the peers is given again, whatever the number of pages asking.</summary>
    internal static TimeSpan PeersKept { get; set; } = TimeSpan.FromSeconds(2);

    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    private sealed record File(byte[] Bytes, string Type, string Tag);

    private static readonly Lazy<Dictionary<string, File>> Files = new(() =>
    {
        var assembly = typeof(StudioRoutes).Assembly;
        var files = new Dictionary<string, File>(StringComparer.Ordinal);
        foreach (string name in assembly.GetManifestResourceNames().Where(n => n.StartsWith(Resources, StringComparison.Ordinal)))
        {
            using var stream = assembly.GetManifestResourceStream(name)!;
            var bytes = new byte[stream.Length];
            stream.ReadExactly(bytes);
            string path = name[Resources.Length..].Replace('\\', '/');
            files[path] = new File(bytes, TypeOf(path), $"\"{Convert.ToHexStringLower(SHA256.HashData(bytes))[..32]}\"");
        }
        return files;
    });

    internal static IReadOnlyCollection<string> FileNames => Files.Value.Keys;

    private static string TypeOf(string path) => System.IO.Path.GetExtension(path) switch
    {
        ".html" => "text/html; charset=utf-8",
        ".js" => "text/javascript; charset=utf-8",
        ".css" => "text/css; charset=utf-8",
        ".svg" => "image/svg+xml",
        _ => "application/octet-stream",
    };

    /// <summary>Checks <c>--studio-origins</c>: comma-separated <c>http(s)://host[:port]</c>. Throws
    /// <see cref="ArgumentException"/> naming the entry.</summary>
    public static IReadOnlyList<string> ParseOrigins(string text)
    {
        var list = new List<string>();
        foreach (string entry in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (!Uri.TryCreate(entry, UriKind.Absolute, out var uri) || uri.Scheme is not ("http" or "https") || uri.Host.Length == 0 ||
                uri.UserInfo.Length > 0 || uri.PathAndQuery != "/" || uri.Fragment.Length > 0 || uri.Host.Contains('*'))
            {
                throw new ArgumentException($"'{entry}' is not an origin (http://host:port, with nothing after it)");
            }
            // As a browser writes it: lower case, no default port, no slash.
            string origin = uri.GetLeftPart(UriPartial.Authority);
            if (!list.Contains(origin))
            {
                list.Add(origin);
            }
        }
        return list;
    }

    /// <summary>The page's files, and what lets pages of <see cref="ServerSettings.StudioOrigins"/> call this server.
    /// Before the request log, so opening the page is not a dozen lines in it.</summary>
    public static void Use(WebApplication app, ServerSettings settings)
    {
        if (settings.StudioOrigins.Count > 0)
        {
            app.Use((ctx, next) => Allow(ctx, settings.StudioOrigins) ? Task.CompletedTask : next(ctx));
        }
        if (settings.Studio)
        {
            app.Use((ctx, next) => ServeAsync(ctx, settings) ?? next(ctx));
        }
    }

    // Cross-origin calls from the origins named, and no others. No cookies are used, so none are allowed.
    // True when the request was a preflight and is answered.
    private static bool Allow(HttpContext ctx, IReadOnlyList<string> origins)
    {
        string origin = ctx.Request.Headers.Origin.ToString();
        if (origin.Length == 0)
        {
            return false;
        }
        ctx.Response.Headers.Append("Vary", "Origin");
        if (!origins.Contains(origin))
        {
            return false;
        }
        ctx.Response.Headers.AccessControlAllowOrigin = origin;
        // A log's length and a range's extent, which the training pages read to follow a log and fetch part of a file.
        ctx.Response.Headers.AccessControlExposeHeaders = "X-Log-Length, Content-Range";
        if (!HttpMethods.IsOptions(ctx.Request.Method) || !ctx.Request.Headers.ContainsKey("Access-Control-Request-Method"))
        {
            return false;
        }
        ctx.Response.Headers.AccessControlAllowMethods = "GET, POST, PUT, DELETE";
        ctx.Response.Headers.AccessControlAllowHeaders = "Authorization, Content-Type, Range";
        ctx.Response.Headers.AccessControlMaxAge = "600";
        ctx.Response.StatusCode = 204;
        return true;
    }

    // Null when the request is not for the page.
    private static Task? ServeAsync(HttpContext ctx, ServerSettings settings)
    {
        string path = ctx.Request.Path.Value ?? "";
        bool reads = HttpMethods.IsGet(ctx.Request.Method) || HttpMethods.IsHead(ctx.Request.Method);
        if (path == "/")
        {
            // A browser gets the page; an API client that asks for / gets what it always did.
            if (!reads || !ctx.Request.Headers.Accept.ToString().Contains("text/html", StringComparison.OrdinalIgnoreCase))
            {
                return null;
            }
            ctx.Response.Redirect("studio/");
            return Task.CompletedTask;
        }
        if (path == Path)
        {
            ctx.Response.Redirect("studio/");
            return Task.CompletedTask;
        }
        if (!path.StartsWith(Path + "/", StringComparison.Ordinal))
        {
            return null;
        }
        var headers = ctx.Response.Headers;
        headers.XContentTypeOptions = "nosniff";
        headers["Referrer-Policy"] = "no-referrer";
        string name = path[(Path.Length + 1)..];
        if (!reads)
        {
            ctx.Response.StatusCode = 405;
            return Task.CompletedTask;
        }
        if (name == "config.json")
        {
            headers.CacheControl = "no-store";
            return ctx.Response.WriteAsJsonAsync(Config(ctx, settings), Json);
        }
        if (!Files.Value.TryGetValue(name.Length == 0 ? "index.html" : name, out var file))
        {
            ctx.Response.StatusCode = 404;
            return Task.CompletedTask;
        }
        // Asked again each time and answered 304: after an update no page mixes old files with new.
        headers.CacheControl = "no-cache";
        headers.ETag = file.Tag;
        // The page holds the server's key: nothing but its own files may run in it, and it may talk only to the
        // servers named at the start.
        headers.ContentSecurityPolicy =
            $"default-src 'self'; connect-src 'self'{string.Concat(settings.StudioOrigins.Select(o => " " + o))}; img-src 'self' data:; " +
            "style-src 'self'; script-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";
        if (ctx.Request.Headers.IfNoneMatch.ToString().Contains(file.Tag, StringComparison.Ordinal))
        {
            ctx.Response.StatusCode = 304;
            return Task.CompletedTask;
        }
        ctx.Response.ContentType = file.Type;
        ctx.Response.ContentLength = file.Bytes.Length;
        return HttpMethods.IsHead(ctx.Request.Method) ? Task.CompletedTask : ctx.Response.Body.WriteAsync(file.Bytes, ctx.RequestAborted).AsTask();
    }

    // What the page must know before it has a key.
    private static JsonObject Config(HttpContext ctx, ServerSettings settings) => new()
    {
        ["host"] = Environment.MachineName,
        ["build"] = SelfUpdate.Build,
        ["needs_key"] = settings.ApiKey is not null,
        ["can_manage"] = settings.ApiKey is not null || ManagementRoutes.IsLoopback(ctx),
        ["loopback"] = ManagementRoutes.IsLoopback(ctx),
        ["origins"] = new JsonArray(settings.StudioOrigins.Select(o => (JsonNode?)o).ToArray()),
    };

    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings, Func<JsonObject> status)
    {
        app.MapGet("/amql/status/stream", async (HttpContext ctx) =>
        {
            // Ends with the server, not only with the reader: an open page must not hold a shutdown or an update up.
            using var ends = CancellationTokenSource.CreateLinkedTokenSource(ctx.RequestAborted, app.Lifetime.ApplicationStopping);
            ctx.Response.ContentType = "text/event-stream";
            ctx.Response.Headers.CacheControl = "no-cache";
            try
            {
                while (true)
                {
                    await ctx.Response.WriteAsync("data: " + status().ToJsonString(Json) + "\n\n", ends.Token);
                    await ctx.Response.Body.FlushAsync(ends.Token);
                    await Task.Delay(1000, ends.Token);
                }
            }
            catch (OperationCanceledException)
            {
            }
        });

        var gate = new SemaphoreSlim(1, 1);
        JsonArray? kept = null;
        IReadOnlyList<string>? keptFor = null;
        DateTime keptAt = default;
        app.MapGet("/amql/nodes", (Delegate)(async (HttpContext ctx) =>
        {
            var nodes = new JsonArray(Summary(null, status(), await HostSampler.SampleAsync(settings, ctx.RequestAborted), SelfUpdate.Build));
            var peers = settings.Peers;
            // The peer list is a manager's to read (GET /amql/peers), and so is what the peers say to this server's key.
            bool manager = settings.ApiKey is not null || ManagementRoutes.IsLoopback(ctx);
            if (peers.Count > 0 && manager && ctx.Request.Query["peers"].ToString() is not ("false" or "0" or "none"))
            {
                await gate.WaitAsync(ctx.RequestAborted);
                try
                {
                    if (kept is null || !ReferenceEquals(keptFor, peers) || DateTime.UtcNow - keptAt > PeersKept)
                    {
                        // Not the caller's token: another page may be waiting for the same answer.
                        var asked = await Task.WhenAll(peers.Select(p => AskAsync(settings, p)));
                        (kept, keptFor, keptAt) = (new JsonArray(asked), peers, DateTime.UtcNow);
                    }
                    foreach (var peer in kept)
                    {
                        nodes.Add(peer!.DeepClone());
                    }
                }
                finally
                {
                    gate.Release();
                }
            }
            return Results.Json(new JsonObject { ["nodes"] = nodes, ["peers_hidden"] = manager ? 0 : peers.Count }, Json);
        }));

        // The history's samples: the machine's use between requests too.
        _ = Task.Run(async () =>
        {
            using var timer = new PeriodicTimer(SampleEvery);
            try
            {
                while (await timer.WaitForNextTickAsync(app.Lifetime.ApplicationStopping))
                {
                    var system = await HostSampler.SampleAsync(settings, app.Lifetime.ApplicationStopping);
                    ServerStats.Sample(GpuPercent(system), Number(system["cpu_percent"]));
                }
            }
            catch (Exception e) when (e is OperationCanceledException or ObjectDisposedException)
            {
            }
            catch (Exception e)
            {
                ServerApp.Log($"history: sampling stopped: {e.Message}");
            }
        });
    }

    private static async Task<JsonNode?> AskAsync(ServerSettings settings, string peer)
    {
        using var http = AdapterPeers.Client(settings, TimeSpan.Zero);
        http.Timeout = PeerTimeout;
        string url = peer.TrimEnd('/');
        try
        {
            async Task<JsonObject> Get(string route)
            {
                using var answer = await http.GetAsync(url + route);
                if (!answer.IsSuccessStatusCode)
                {
                    throw new HttpRequestException(answer.StatusCode == System.Net.HttpStatusCode.Unauthorized
                        ? "it does not take this server's API key" : $"{route} answered {(int)answer.StatusCode}");
                }
                return JsonNode.Parse(await answer.Content.ReadAsStringAsync()) as JsonObject ?? throw new JsonException($"{route} did not answer an object");
            }
            var (status, system, health) = (Get("/amql/status"), Get("/amql/system"), Get("/health"));
            await Task.WhenAll(status, system, health);
            return Summary(url, await status, await system, Text((await health)["build"]));
        }
        catch (Exception e) when (e is HttpRequestException or TaskCanceledException or JsonException or InvalidOperationException)
        {
            return new JsonObject
            {
                ["url"] = url,
                ["self"] = false,
                ["reachable"] = false,
                ["error"] = e is TaskCanceledException ? $"no answer within {PeerTimeout.TotalSeconds:0.#} s" : e.Message,
            };
        }
    }

    // A server on one line of the dashboard. Whatever an older build does not say is null.
    private static JsonObject Summary(string? url, JsonObject status, JsonObject system, string? build)
    {
        var active = (status["active"] as JsonArray)?.OfType<JsonObject>().ToList() ?? [];
        return new JsonObject
        {
            ["url"] = url,
            ["self"] = url is null,
            ["reachable"] = true,
            ["host"] = system["host"]?.DeepClone(),
            ["build"] = build,
            ["uptime_seconds"] = status["uptime_seconds"]?.DeepClone(),
            ["generating"] = active.Count,
            ["tokens_per_second"] = Math.Round(active.Sum(r => Number(r["decode_tps"]) ?? 0), 1),
            ["totals"] = status["totals"]?.DeepClone(),
            ["models"] = new JsonArray(((status["models"] as JsonArray)?.OfType<JsonObject>() ?? []).Select(m => (JsonNode?)new JsonObject
            {
                ["id"] = m["id"]?.DeepClone(),
                ["state"] = m["state"]?.DeepClone(),
                ["active"] = m["active"]?.DeepClone(),
            }).ToArray()),
            ["cpu_percent"] = system["cpu_percent"]?.DeepClone(),
            ["memory"] = system["memory"]?.DeepClone(),
            ["gpu_percent"] = GpuPercent(system),
            ["gpus"] = system["gpus"]?.DeepClone(),
            ["history"] = status["history"]?.DeepClone(),
        };
    }

    // The mean over the machine's GPUs; null without one.
    private static double? GpuPercent(JsonObject system)
    {
        var used = ((system["gpus"] as JsonArray)?.OfType<JsonObject>() ?? []).Select(g => Number(g["utilization_percent"])).OfType<double>().ToList();
        return used.Count == 0 ? null : Math.Round(used.Average(), 1);
    }

    private static double? Number(JsonNode? node) => node is not null && node.GetValueKind() == JsonValueKind.Number &&
        double.TryParse(node.ToJsonString(), System.Globalization.CultureInfo.InvariantCulture, out double v) ? v : null;

    private static string? Text(JsonNode? node) => node is not null && node.GetValueKind() == JsonValueKind.String ? node.GetValue<string>() : null;
}
