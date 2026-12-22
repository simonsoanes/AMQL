using System.Net;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Server;

/// <summary>
/// The server's peers (docs/server.md, "Peers"): the other servers' base URLs that adapter changes, micromodel changes, dynamic
/// adapters and <c>POST /amql/update</c> reach. One list, read by every one of those: <see cref="Current"/> is an
/// immutable snapshot, replaced whole, so a repeat in flight keeps the list it started with and the next one sees
/// a change without a restart.
/// <para>Two layers: the start list (<c>--peers</c>, else <c>AMQL_PEERS</c>, else <c>"peers"</c> of <c>--config</c>)
/// and the list saved at run time (<c>PUT /amql/peers</c>, kept in the <c>--state</c> file). The saved list wins
/// whenever there is one, an empty one included; <c>DELETE /amql/peers</c> forgets it and the start list
/// applies again.</para>
/// </summary>
public sealed class PeerList
{
    /// <summary>The most peers a list may hold.</summary>
    public const int Max = 64;

    private readonly object _gate = new();
    private volatile IReadOnlyList<string> _current;
    private IReadOnlyList<string>? _saved;

    /// <param name="start">The start list, already checked (<see cref="AdapterPeers.ParseList"/>).</param>
    /// <param name="startSource">Where it came from: flag, env or config (none when empty).</param>
    public PeerList(IReadOnlyList<string> start, string startSource = "flag")
    {
        Start = start.ToArray();
        StartSource = Start.Count == 0 ? "none" : startSource;
        _current = Start;
    }

    /// <summary>The list a server starts with: its start settings', then the one its state file saved at run time over
    /// it (an empty saved list included). What amql-server does at start.</summary>
    public static PeerList AtStart(IReadOnlyList<string> start, string startSource, ServerState? state)
    {
        var list = new PeerList(start, startSource);
        if (state?.Peers is { } saved)
        {
            list.Set(saved);
        }
        return list;
    }

    /// <summary>The peers now: a snapshot that never changes once read.</summary>
    public IReadOnlyList<string> Current => _current;

    /// <summary>The start list and where it came from.</summary>
    public IReadOnlyList<string> Start { get; }

    public string StartSource { get; }

    /// <summary>The list saved at run time (what the state file records); null: the start list applies.</summary>
    public IReadOnlyList<string>? Saved
    {
        get
        {
            lock (_gate)
            {
                return _saved;
            }
        }
    }

    /// <summary>Where <see cref="Current"/> comes from: state, or the start list's source.</summary>
    public string Source
    {
        get
        {
            lock (_gate)
            {
                return _saved is null ? StartSource : "state";
            }
        }
    }

    /// <summary>Saves <paramref name="peers"/> as the run-time list (null: back to the start list).</summary>
    public void Set(IReadOnlyList<string>? peers)
    {
        lock (_gate)
        {
            _saved = peers?.ToArray();
            _current = _saved ?? Start;
        }
    }

    /// <summary>Checks a run-time list: absolute http(s) base URLs with no user or password in them, no query or
    /// fragment, no duplicates, at most <see cref="Max"/>, none of them this server (<paramref name="self"/>: the
    /// host:port forms it is known by). Throws a 400 naming the entry.</summary>
    public static IReadOnlyList<string> Check(IReadOnlyList<string?> given, IReadOnlyCollection<string> self)
    {
        if (given.Count > Max)
        {
            throw new ApiException(400, $"at most {Max} peers", param: "peers", code: "too_many_peers");
        }
        var list = new List<string>();
        for (int i = 0; i < given.Count; i++)
        {
            string where = $"peers[{i}]";
            string text = given[i]?.Trim() ?? "";
            string url;
            try
            {
                url = AdapterPeers.CheckAddress(text, where);
            }
            catch (ArgumentException e)
            {
                throw new ApiException(400, e.Message, param: where, code: "invalid_peer");
            }
            var uri = new Uri(url);
            if (uri.UserInfo.Length > 0)
            {
                // A key belongs in the server's own settings, never in a list that is shown and logged.
                throw new ApiException(400, $"{where}: a peer's URL carries no user or password", param: where, code: "invalid_peer");
            }
            if (uri.Query.Length > 0 || uri.Fragment.Length > 0)
            {
                throw new ApiException(400, $"{where}: '{url}' is a base URL, with no query or fragment", param: where, code: "invalid_peer");
            }
            if (list.Any(p => string.Equals(p, url, StringComparison.OrdinalIgnoreCase)))
            {
                throw new ApiException(400, $"{where}: '{url}' is on the list twice", param: where, code: "duplicate_peer");
            }
            if (self.Contains(Authority(uri), StringComparer.OrdinalIgnoreCase))
            {
                throw new ApiException(400, $"{where}: '{url}' is this server itself", param: where, code: "peer_is_self");
            }
            list.Add(url);
        }
        return list;
    }

    internal static string Authority(Uri uri) => $"{uri.Host}:{uri.Port}";
}

/// <summary>
/// <c>GET</c>, <c>PUT</c> and <c>DELETE /amql/peers</c>: the peers as the node holds them, changed and saved by the
/// node itself (docs/server.md, "Peers"). Management routes: the API key, or with none set a caller on this machine.
/// </summary>
internal static class PeerRoutes
{
    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    /// <summary>How long a peer's <c>/health</c> is waited for.</summary>
    internal static TimeSpan ProbeTimeout { get; set; } = TimeSpan.FromSeconds(4);

    private static readonly SemaphoreSlim Change = new(1, 1);

    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings)
    {
        app.MapGet("/amql/peers", (Delegate)(async (HttpContext ctx) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            return Results.Json(await Describe(app, registry, settings, Probe(ctx), ctx.RequestAborted), Json);
        }));

        app.MapPut("/amql/peers", (Delegate)(async (HttpContext ctx) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            if (registry.StateFile is null)
            {
                throw new ApiException(409, "this server keeps no state file (--state <file>), so a peer list set now would be lost at the " +
                    "next restart; give the server --state, or set the peers with --peers / AMQL_PEERS / \"peers\" in --config",
                    code: "peers_not_persisted");
            }
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            var body = doc!.RootElement;
            if (!body.TryGetProperty("peers", out var given) || given.ValueKind != JsonValueKind.Array)
            {
                throw new ApiException(400, "the body is {\"peers\": [\"http://host:port\", …]}", param: "peers");
            }
            var texts = given.EnumerateArray().Select((e, i) => e.ValueKind == JsonValueKind.String ? e.GetString()
                : throw new ApiException(400, $"peers[{i}] is a URL string", param: $"peers[{i}]", code: "invalid_peer")).ToList();
            var peers = PeerList.Check(texts, SelfAuthorities(app, ctx));
            await Change.WaitAsync(ctx.RequestAborted);
            try
            {
                Save(registry, settings.PeerList, peers);
            }
            finally
            {
                Change.Release();
            }
            ServerApp.Log($"peers: set to {(peers.Count == 0 ? "none" : string.Join(", ", peers))} (saved in {registry.StateFile.Path})");
            return Results.Json(await Describe(app, registry, settings, Probe(ctx), ctx.RequestAborted), Json);
        }));

        app.MapDelete("/amql/peers", (Delegate)(async (HttpContext ctx) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            await Change.WaitAsync(ctx.RequestAborted);
            try
            {
                Save(registry, settings.PeerList, null);
            }
            finally
            {
                Change.Release();
            }
            var list = settings.PeerList;
            ServerApp.Log($"peers: the saved list forgotten; the start list applies ({(list.Start.Count == 0 ? "none" : string.Join(", ", list.Start))}, {list.StartSource})");
            return Results.Json(await Describe(app, registry, settings, Probe(ctx), ctx.RequestAborted), Json);
        }));
    }

    // The list changes, then the state file is written; a file that cannot be written puts the list back.
    private static void Save(ModelRegistry registry, PeerList list, IReadOnlyList<string>? peers)
    {
        var before = list.Saved;
        list.Set(peers);
        if (registry.StateFile is not null && !registry.SaveState())
        {
            list.Set(before);
            throw new ApiException(500, $"the state file {registry.StateFile.Path} could not be written; the peers are unchanged",
                "server_error", "state_not_written");
        }
    }

    private static bool Probe(HttpContext ctx) =>
        ctx.Request.Query["probe"].ToString() switch
        {
            "" or "true" or "1" => true,
            "false" or "0" => false,
            _ => throw new ApiException(400, "probe is true or false", param: "probe"),
        };

    /// <summary>The answer of every peers route: the list as the node holds it now, each peer probed unless asked not to.</summary>
    internal static async Task<JsonObject> Describe(WebApplication app, ModelRegistry registry, ServerSettings settings, bool probe,
        CancellationToken cancel)
    {
        var list = settings.PeerList;
        var peers = list.Current;
        string source = list.Source;
        var probes = probe
            ? await Task.WhenAll(peers.Select(p => ProbeOne(settings, p, cancel)))
            : peers.Select(_ => (JsonObject?)null).ToArray();
        var entries = new JsonArray();
        for (int i = 0; i < peers.Count; i++)
        {
            var o = new JsonObject { ["url"] = peers[i], ["source"] = source };
            if (probes[i] is { } p)
            {
                foreach (var (k, v) in p.ToList())
                {
                    p.Remove(k);
                    o[k] = v;
                }
            }
            entries.Add(o);
        }
        bool persisted = registry.StateFile is not null;
        return new JsonObject
        {
            ["peers"] = entries,
            ["source"] = source,
            ["start"] = new JsonObject
            {
                ["peers"] = new JsonArray(list.Start.Select(p => (JsonNode?)p).ToArray()),
                ["source"] = list.StartSource,
            },
            ["can_change"] = persisted,
            ["reason"] = persisted ? null : "this server keeps no state file (--state <file>): its peers are changed only by its start settings",
            ["max"] = PeerList.Max,
            ["self"] = new JsonObject
            {
                ["build"] = SelfUpdate.Build,
                ["urls"] = new JsonArray(Addresses(app).Select(a => (JsonNode?)a).ToArray()),
            },
        };
    }

    // GET {peer}/health: unauthenticated on every build, so no key is sent with it.
    private static async Task<JsonObject> ProbeOne(ServerSettings settings, string peer, CancellationToken cancel)
    {
        using var http = settings.PeerHandler is { } handler ? new HttpClient(handler(), disposeHandler: true) : new HttpClient();
        http.Timeout = ProbeTimeout;
        try
        {
            using var resp = await http.GetAsync(peer.TrimEnd('/') + "/health", cancel);
            string text = await resp.Content.ReadAsStringAsync(cancel);
            if (!resp.IsSuccessStatusCode)
            {
                return Probed(false, null, null, $"/health answered {(int)resp.StatusCode}");
            }
            var health = JsonNode.Parse(text) as JsonObject;
            var models = (health?["models"] as JsonArray)?.Select(m => m is JsonValue v && v.TryGetValue<string>(out var s) ? s : null)
                .OfType<string>().ToList();
            return Probed(true, health?["build"] is JsonValue b && b.TryGetValue<string>(out var build) ? build : null, models, null);
        }
        catch (Exception e) when (e is HttpRequestException or TaskCanceledException or JsonException or InvalidOperationException)
        {
            return Probed(false, null, null, e is TaskCanceledException && !cancel.IsCancellationRequested
                ? $"no answer within {ProbeTimeout.TotalSeconds:0.#} s" : e.Message);
        }
    }

    private static JsonObject Probed(bool reachable, string? build, List<string>? models, string? error) => new()
    {
        ["reachable"] = reachable,
        ["build"] = build,
        ["models"] = models is null ? null : new JsonArray(models.Select(m => (JsonNode?)m).ToArray()),
        ["error"] = error,
    };

    private static IReadOnlyList<string> Addresses(WebApplication app)
    {
        try
        {
            return app.Services.GetService<IServer>()?.Features.Get<IServerAddressesFeature>()?.Addresses.ToList() ?? [];
        }
        catch (ObjectDisposedException)
        {
            return [];
        }
    }

    /// <summary>The host:port forms this server is known by: the Host the caller used, and each address it listens on
    /// (a wildcard one as localhost, 127.0.0.1 and [::1] on its port).</summary>
    private static HashSet<string> SelfAuthorities(WebApplication app, HttpContext ctx)
    {
        var self = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (ctx.Request.Host.HasValue && Uri.TryCreate($"{ctx.Request.Scheme}://{ctx.Request.Host.Value}", UriKind.Absolute, out var called))
        {
            self.Add(PeerList.Authority(called));
        }
        foreach (string address in Addresses(app))
        {
            string normal = address.Replace("://+", "://0.0.0.0").Replace("://*", "://0.0.0.0");
            if (!Uri.TryCreate(normal, UriKind.Absolute, out var uri))
            {
                continue;
            }
            bool wildcard = IPAddress.TryParse(uri.Host.Trim('[', ']'), out var ip) && (ip.Equals(IPAddress.Any) || ip.Equals(IPAddress.IPv6Any));
            if (wildcard || uri.IsLoopback)
            {
                foreach (string host in new[] { "localhost", "127.0.0.1", "[::1]" })
                {
                    self.Add($"{host}:{uri.Port}");
                }
            }
            if (!wildcard)
            {
                self.Add(PeerList.Authority(uri));
            }
        }
        return self;
    }
}
