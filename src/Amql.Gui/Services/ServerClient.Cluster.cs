using System.Globalization;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

// The cluster routes (docs/server.md, "Clusters"; docs/tensor-parallel.md, "What the API reports"): each
// call answers with a typed result that carries the server's own error message, and says when the route
// does not exist on this server's version (an older build without the probe, plan or retry routes).
public sealed partial class ServerClient
{
    private static readonly TimeSpan ReadTimeout = TimeSpan.FromSeconds(5);
    private static readonly TimeSpan ProbeTimeout = TimeSpan.FromSeconds(60);
    private static readonly TimeSpan ChangeTimeout = TimeSpan.FromMinutes(10);

    /// <summary><c>GET /v1/models</c>: every model with its state and, when it has a distribution, its cluster.</summary>
    public async Task<ApiResult<IReadOnlyList<ServerModelInfo>>> GetModelInfosAsync(CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, "/v1/models", null, ReadTimeout, cancel);
        return r.Map(n => (IReadOnlyList<ServerModelInfo>)(Arr(n, "data")?.OfType<JsonObject>().Select(ClusterJson.Model).ToList() ?? []));
    }

    /// <summary><c>GET /v1/cluster</c>: the node endpoint, the key names and this host's memberships.</summary>
    public async Task<ApiResult<ClusterInfo>> GetClusterAsync(CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, "/v1/cluster", null, ReadTimeout, cancel);
        return r.Map(ClusterJson.Cluster);
    }

    /// <summary><c>POST /v1/cluster/probe</c>: each node's reachability, key, build, device and free memory, without joining.</summary>
    public async Task<ApiResult<IReadOnlyList<NodeProbe>>> ProbeAsync(IEnumerable<string> nodes, string? keyName = null, string? container = null,
        CancellationToken cancel = default)
    {
        var body = new JsonObject { ["nodes"] = new JsonArray(nodes.Select(a => (JsonNode?)a).ToArray()) };
        if (keyName is not null) body["key_name"] = keyName;
        if (container is not null) body["container"] = container;
        var r = await SendJsonAsync(HttpMethod.Post, "/v1/cluster/probe", body, ProbeTimeout, cancel);
        return r.Map(ClusterJson.Probes);
    }

    /// <summary><c>POST /v1/models/{id}/cluster/plan</c>: the shard plan a distribution would get and the probe's result, changing nothing.</summary>
    public async Task<ApiResult<ClusterPlanPreview>> PlanAsync(string model, JsonObject distribution, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, ModelPath(model) + "/cluster/plan", distribution, ProbeTimeout, cancel);
        return r.Map(ClusterJson.Plan);
    }

    /// <summary><c>PUT /v1/models/{id}</c>: adds (or replaces) a model from its <c>--config</c> entry.</summary>
    public async Task<ApiResult<ServerModelInfo>> PutModelAsync(string model, JsonObject entry, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Put, ModelPath(model), entry, ChangeTimeout, cancel);
        return r.Map(n => ClusterJson.Model(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>PUT /v1/models/{id}/cluster</c>: sets the distribution (with <c>"load": true</c> in it, also loads, which can take minutes).</summary>
    public async Task<ApiResult<ServerModelInfo>> SetDistributionAsync(string model, JsonObject distribution, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Put, ModelPath(model) + "/cluster", distribution, null, cancel);
        return r.Map(ClusterJson.DistributionAnswer);
    }

    /// <summary><c>DELETE /v1/models/{id}/cluster</c>: the model runs on this host alone again.</summary>
    public async Task<ApiResult<ServerModelInfo>> RemoveDistributionAsync(string model, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Delete, ModelPath(model) + "/cluster", null, ChangeTimeout, cancel);
        return r.Map(n => ClusterJson.Model(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>POST /v1/models/{id}/cluster/retry</c>: forms a waiting model's cluster now.</summary>
    public async Task<ApiResult<bool>> RetryClusterAsync(string model, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, ModelPath(model) + "/cluster/retry", new JsonObject(), null, cancel);
        return r.Map(_ => true);
    }

    /// <summary><c>POST /v1/models/{id}/load</c>.</summary>
    public async Task<ApiResult<ServerModelInfo>> LoadModelAsync(string model, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, ModelPath(model) + "/load", null, null, cancel);
        return r.Map(n => ClusterJson.Model(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>POST /v1/models/{id}/unload</c>.</summary>
    public async Task<ApiResult<ServerModelInfo>> UnloadModelAsync(string model, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, ModelPath(model) + "/unload", null, ChangeTimeout, cancel);
        return r.Map(n => ClusterJson.Model(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>PUT /v1/cluster/key</c> (this machine only): the key named <paramref name="name"/>, or the default.</summary>
    public async Task<ApiResult<bool>> SetClusterKeyAsync(string key, string? name = null, CancellationToken cancel = default)
    {
        var body = new JsonObject { ["key"] = key };
        if (name is not null) body["name"] = name;
        var r = await SendJsonAsync(HttpMethod.Put, "/v1/cluster/key", body, ReadTimeout, cancel);
        return r.Map(_ => true);
    }

    /// <summary><c>DELETE /v1/cluster/key[?name=]</c> (this machine only).</summary>
    public async Task<ApiResult<bool>> ClearClusterKeyAsync(string? name = null, CancellationToken cancel = default)
    {
        string path = "/v1/cluster/key" + (name is null ? "" : "?name=" + Uri.EscapeDataString(name));
        var r = await SendJsonAsync(HttpMethod.Delete, path, null, ReadTimeout, cancel);
        return r.Map(_ => true);
    }

    private static string ModelPath(string model) => "/v1/models/" + Uri.EscapeDataString(model);

    /// <summary>One request with a JSON body and answer. Never throws for what the server or the network says:
    /// a refusal carries the server's message and code, a route the server does not have is marked as such.</summary>
    private async Task<ApiResult<JsonNode?>> SendJsonAsync(HttpMethod method, string path, JsonNode? body, TimeSpan? timeout, CancellationToken cancel)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        if (timeout is { } t)
        {
            cts.CancelAfter(t);
        }
        try
        {
            using var request = Request(method, path);
            if (body is not null)
            {
                request.Content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json");
            }
            using var response = await _http.SendAsync(request, cts.Token);
            string text = await response.Content.ReadAsStringAsync(cts.Token);
            JsonNode? node = null;
            try
            {
                node = text.Length > 0 ? JsonNode.Parse(text) : null;
            }
            catch (JsonException)
            {
                // not JSON: kept as text for an error below
            }
            int status = (int)response.StatusCode;
            if (response.IsSuccessStatusCode)
            {
                return new ApiResult<JsonNode?>(node, status, null, null, false);
            }
            var error = (node as JsonObject)?["error"];
            string? message = error is JsonObject e ? Str(e, "message") : error is JsonValue v && v.TryGetValue<string>(out var s) ? s : null;
            string? code = error is JsonObject ec ? Str(ec, "code") : null;
            // A route this build does not have: ASP.NET answers 404 (or 405 when another method has the path) with no error of the server's own.
            bool missing = status is 404 or 405 && message is null && code is null;
            message ??= missing
                ? "not found"
                : text.Trim() is { Length: > 0 } raw && node is null ? $"HTTP {status}: {(raw.Length > 300 ? raw[..300] + "…" : raw)}" : $"HTTP {status} {response.ReasonPhrase}";
            return new ApiResult<JsonNode?>(node, status, message, code, missing);
        }
        catch (OperationCanceledException) when (!cancel.IsCancellationRequested)
        {
            return new ApiResult<JsonNode?>(null, 0, $"the server did not answer within {timeout?.TotalSeconds:0} s", null, false);
        }
        catch (HttpRequestException e)
        {
            return new ApiResult<JsonNode?>(null, 0, $"the server did not answer: {e.Message}", null, false);
        }
    }

    internal static string? Str(JsonNode? n, string name) =>
        n is JsonObject o && ClusterJson.Get(o, name) is JsonValue v && v.TryGetValue<string>(out var s) ? s : null;

    private static JsonArray? Arr(JsonNode? n, string name) => n is JsonObject o ? ClusterJson.Get(o, name) as JsonArray : null;
}

/// <summary>What a cluster call came back with: the value, or the server's error as it worded it.</summary>
/// <param name="Status">The HTTP status; 0 when the server did not answer.</param>
/// <param name="Error">The server's message (<c>error.message</c>), or what went wrong reaching it; null on success.</param>
/// <param name="Code">The server's <c>error.code</c>, such as <c>cluster_not_available</c>.</param>
/// <param name="RouteMissing">The server has no such route: its version predates it.</param>
public sealed record ApiResult<T>(T? Value, int Status, string? Error, string? Code, bool RouteMissing)
{
    public bool Ok => Error is null;

    public ApiResult<TOut> Map<TOut>(Func<T, TOut> map)
    {
        if (!Ok)
        {
            return new ApiResult<TOut>(default, Status, Error, Code, RouteMissing);
        }
        try
        {
            return new ApiResult<TOut>(map(Value!), Status, null, null, false);
        }
        catch (Exception e) when (e is InvalidOperationException or FormatException or JsonException or NullReferenceException)
        {
            return new ApiResult<TOut>(default, Status, $"the server's answer could not be read: {e.Message}", null, false);
        }
    }
}

/// <summary>A model as <c>GET /v1/models</c> lists it.</summary>
/// <param name="State">unloaded, loading, loaded, unloading, failed or waiting.</param>
public sealed record ServerModelInfo(string Id, string State, string? Error, int InFlight, ModelClusterStatus? Cluster);

/// <summary>A model's distribution and how it stands.</summary>
/// <param name="State">forming, ready or waiting as the server reports it; on a server that does not report one, derived
/// (<c>ready</c> when formed, <c>forming</c> while loading, <c>failed</c>, or <c>unloaded</c>).</param>
/// <param name="StateReported">The server reported <paramref name="State"/> itself.</param>
/// <param name="Capacity">Bytes this host gives the model; null: its default.</param>
/// <param name="Key">Which key: a key's name, or "own"; never the secret.</param>
public sealed record ModelClusterStatus(
    string State,
    bool StateReported,
    bool Formed,
    int? Attempts,
    double? NextAttemptInSeconds,
    string? LastError,
    DateTimeOffset? Since,
    long? Capacity,
    int? Context,
    string? Key,
    IReadOnlyList<ClusterNodeStatus> Nodes);

/// <summary>One node of a distribution.</summary>
/// <param name="State">ready, lost, unreachable, refused or failed; null while the cluster is not formed (on a server
/// that reports node states only then).</param>
/// <param name="Capacity">What the node gives the model (bytes); null: its default.</param>
/// <param name="Bytes">What it holds of the model.</param>
public sealed record ClusterNodeStatus(string Address, string? State, string? Error, long? Capacity, long? Bytes);

/// <summary><c>GET /v1/cluster</c>.</summary>
/// <param name="Listening">The node endpoint, or null when this host accepts no joins.</param>
/// <param name="Keys">The names of the keys it holds.</param>
public sealed record ClusterInfo(string? Listening, IReadOnlyList<string> Keys, IReadOnlyList<ClusterMembershipInfo> Memberships);

/// <summary>A cluster this host holds a shard of.</summary>
public sealed record ClusterMembershipInfo(string Id, string Model, string? Coordinator, long? BytesHeld, long? Capacity, string? Key, DateTimeOffset? Since);

/// <summary>One node as <c>POST /v1/cluster/probe</c> reports it.</summary>
public sealed record NodeProbe(
    string Address,
    bool Reachable,
    bool? KeyOk,
    string? Version,
    bool? SameBuild,
    string? Device,
    long? FreeBytes,
    bool? HasContainer,
    string? Error);

/// <summary>What <c>POST /v1/models/{id}/cluster/plan</c> says a distribution would get.</summary>
/// <param name="Bytes">Bytes each node would hold, the coordinator (this server) first.</param>
/// <param name="Capacities">Bytes each node offered, the coordinator first.</param>
/// <param name="FixedBytes">The coordinator's fixed pieces (embedding, head, norms).</param>
/// <param name="Divided">Operators split between nodes, by kind.</param>
/// <param name="Whole">Operators one node holds whole, by kind.</param>
/// <param name="Nodes">The other nodes, in the distribution's order, with what the plan and the probe say of each.</param>
/// <param name="Error">Why there is no plan (the model does not fit, say), as the server words it.</param>
public sealed record ClusterPlanPreview(
    IReadOnlyList<long> Bytes,
    IReadOnlyList<long> Capacities,
    long? FixedBytes,
    IReadOnlyList<PlanOperatorGroup> Divided,
    IReadOnlyList<PlanOperatorGroup> Whole,
    string? PlanText,
    IReadOnlyList<PlanNode> Nodes,
    string? Error);

/// <summary>Operators of one kind (mixer or FFN) and what they are.</summary>
public sealed record PlanOperatorGroup(string Kind, int Count, IReadOnlyList<string> What);

/// <summary>A node of a plan preview: its share and its probe.</summary>
public sealed record PlanNode(string Address, long? Bytes, long? Capacity, NodeProbe? Probe, string? Error);

/// <summary>Reads the cluster routes' JSON, tolerating both the shapes servers give today and the documented ones
/// (field names snake_case or as the shard plan writes them).</summary>
public static class ClusterJson
{
    /// <summary>A property by name, or failing that the same name in any case or with its underscores dropped.</summary>
    public static JsonNode? Get(JsonObject o, string name)
    {
        if (o.TryGetPropertyValue(name, out var v))
        {
            return v;
        }
        string flat = name.Replace("_", "", StringComparison.Ordinal);
        foreach (var (key, value) in o)
        {
            if (string.Equals(key.Replace("_", "", StringComparison.Ordinal), flat, StringComparison.OrdinalIgnoreCase))
            {
                return value;
            }
        }
        return null;
    }

    private static string? Str(JsonObject o, string name) => ServerClient.Str(o, name);

    private static long? Long(JsonObject o, string name) => Get(o, name) is JsonValue v ? LongOf(v) : null;

    private static long? LongOf(JsonValue v)
    {
        if (v.TryGetValue<long>(out long l)) return l;
        if (v.TryGetValue<double>(out double d)) return (long)d;
        if (v.TryGetValue<string>(out var s) && long.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out long p)) return p;
        return null;
    }

    private static double? Double(JsonObject o, string name) =>
        Get(o, name) is JsonValue v ? v.TryGetValue<double>(out double d) ? d : v.TryGetValue<long>(out long l) ? l : null : null;

    private static bool? Bool(JsonObject o, string name) =>
        Get(o, name) is JsonValue v && v.TryGetValue<bool>(out bool b) ? b : null;

    private static DateTimeOffset? Time(JsonObject o, string name) =>
        Str(o, name) is { } s && DateTimeOffset.TryParse(s, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var t) ? t : null;

    private static IEnumerable<JsonObject> Objects(JsonObject o, string name) =>
        Get(o, name) is JsonArray a ? a.OfType<JsonObject>() : [];

    /// <summary>An error that is text or <c>{"message": …}</c>.</summary>
    private static string? Error(JsonObject o, string name) => Get(o, name) switch
    {
        JsonValue v when v.TryGetValue<string>(out var s) => s,
        JsonObject e => Str(e, "message"),
        _ => null,
    };

    public static ServerModelInfo Model(JsonObject m)
    {
        string state = Str(m, "state") ?? "loaded";
        string? error = Str(m, "error");
        return new ServerModelInfo(Str(m, "id") ?? Str(m, "model") ?? "", state, error, (int)(Long(m, "in_flight") ?? 0),
            Get(m, "cluster") is JsonObject c ? ModelCluster(c, state, error) : null);
    }

    /// <summary>The answer of <c>PUT</c>/<c>GET …/cluster</c>: <c>{model, state, error, distribution, plan…}</c>; a server
    /// following the documented report may give the cluster's own fields beside them.</summary>
    public static ServerModelInfo DistributionAnswer(JsonNode? n)
    {
        var o = n as JsonObject ?? new JsonObject();
        string state = Str(o, "state") ?? "unloaded";
        string? error = Str(o, "error");
        var cluster = Get(o, "cluster") as JsonObject ?? Get(o, "distribution") as JsonObject ?? new JsonObject();
        return new ServerModelInfo(Str(o, "model") ?? Str(o, "id") ?? "", state, error, (int)(Long(o, "in_flight") ?? 0),
            ModelCluster(cluster, state, error));
    }

    /// <summary>A model's <c>cluster</c>. The documented report has <c>state</c>, <c>attempts</c>, <c>next_attempt_in_s</c>,
    /// <c>last_error</c>, <c>since</c> and <c>nodes</c> with <c>state</c>, <c>error</c>, <c>capacity</c>, <c>bytes</c>; servers
    /// before it give <c>nodes</c> (address, capacity), <c>formed</c> and, while formed, <c>node_states</c> (<c>bytes_held</c>).</summary>
    public static ModelClusterStatus ModelCluster(JsonObject c, string modelState, string? modelError)
    {
        var nodes = new List<ClusterNodeStatus>();
        void Merge(JsonNode? item)
        {
            ClusterNodeStatus? next = item switch
            {
                JsonValue v when v.TryGetValue<string>(out var address) => new ClusterNodeStatus(address, null, null, null, null),
                JsonObject o when Str(o, "address") is { } address => new ClusterNodeStatus(address, Str(o, "state"), Error(o, "error"),
                    Long(o, "capacity"), Long(o, "bytes") ?? Long(o, "bytes_held")),
                _ => null,
            };
            if (next is null)
            {
                return;
            }
            int i = nodes.FindIndex(x => string.Equals(x.Address, next.Address, StringComparison.OrdinalIgnoreCase));
            if (i < 0)
            {
                nodes.Add(next);
            }
            else
            {
                var was = nodes[i];
                nodes[i] = new ClusterNodeStatus(was.Address, next.State ?? was.State, next.Error ?? was.Error,
                    next.Capacity ?? was.Capacity, next.Bytes ?? was.Bytes);
            }
        }
        foreach (var name in new[] { "nodes", "node_states" })
        {
            if (Get(c, name) is JsonArray a)
            {
                foreach (var item in a)
                {
                    Merge(item);
                }
            }
        }
        bool formed = Bool(c, "formed") ?? false;
        string? reported = Str(c, "state");
        string state = reported ?? (formed ? "ready" : modelState switch
        {
            "loading" => "forming",
            "loaded" => "ready",
            "failed" => "failed",
            "waiting" => "waiting",
            _ => "unloaded",
        });
        string? lastError = Error(c, "last_error") ?? (state is "failed" or "waiting" ? modelError : null);
        return new ModelClusterStatus(state, reported is not null, formed || state == "ready", (int?)Long(c, "attempts"),
            Double(c, "next_attempt_in_s"), lastError, Time(c, "since"), Long(c, "capacity"), (int?)Long(c, "context"),
            Str(c, "key"), nodes);
    }

    public static ClusterInfo Cluster(JsonNode? n)
    {
        var o = n as JsonObject ?? new JsonObject();
        var keys = Get(o, "keys") is JsonArray k
            ? k.Select(x => x is JsonValue v && v.TryGetValue<string>(out var s) ? s : null).OfType<string>().ToList()
            : new List<string>();
        var memberships = Objects(o, "memberships").Select(m => new ClusterMembershipInfo(
            Str(m, "id") ?? "", Str(m, "model") ?? "", Str(m, "coordinator"), Long(m, "bytes_held") ?? Long(m, "bytes"),
            Long(m, "capacity"), Str(m, "key"), Time(m, "since"))).ToList();
        return new ClusterInfo(Str(o, "listening"), keys, memberships);
    }

    public static NodeProbe Probe(JsonObject p) => new(
        Str(p, "address") ?? Str(p, "node") ?? "",
        Bool(p, "reachable") ?? false,
        Bool(p, "key_ok"),
        Str(p, "version"),
        Bool(p, "same_build"),
        Str(p, "device"),
        Long(p, "free_bytes"),
        Bool(p, "has_container"),
        Error(p, "error"));

    /// <summary>A probe's answer: <c>{"nodes": [...]}</c> (or <c>data</c>, or the array itself).</summary>
    public static IReadOnlyList<NodeProbe> Probes(JsonNode? n) => (n switch
    {
        JsonArray a => a.OfType<JsonObject>(),
        JsonObject o => Get(o, "nodes") is JsonArray a ? a.OfType<JsonObject>() : Objects(o, "data"),
        _ => [],
    }).Select(Probe).ToList();

    /// <summary>A plan preview: <c>plan</c> (the shard plan as JSON), <c>plan_text</c>, the probe (<c>probe</c>, or each
    /// of <c>nodes</c> with the probe's fields), bytes per node, and <c>error</c> when there is no plan.</summary>
    public static ClusterPlanPreview Plan(JsonNode? n)
    {
        var o = n as JsonObject ?? new JsonObject();
        var plan = Get(o, "plan") as JsonObject;
        if (plan is null && Get(o, "plan") is JsonValue pv && pv.TryGetValue<string>(out var planText))
        {
            try
            {
                plan = JsonNode.Parse(planText) as JsonObject;
            }
            catch (JsonException)
            {
            }
        }
        List<long> Longs(JsonObject? p, string name) => p is not null && Get(p, name) is JsonArray a
            ? a.Select(x => x is JsonValue v ? LongOf(v) ?? 0 : 0).ToList()
            : new List<long>();
        var bytes = Longs(plan, "bytes");
        var capacities = Longs(plan, "capacities");
        var divided = new List<PlanOperatorGroup>();
        var whole = new List<PlanOperatorGroup>();
        if (plan is not null)
        {
            foreach (var group in Objects(plan, "operators")
                         .GroupBy(op => (Divisible: Bool(op, "divisible") ?? false, Kind: Bool(op, "ffn") == true ? "FFN" : "mixer"))
                         .OrderBy(g => g.Key.Kind, StringComparer.Ordinal))
            {
                var what = group.Select(op => Str(op, "what")).OfType<string>().Distinct(StringComparer.Ordinal).Take(3).ToList();
                (group.Key.Divisible ? divided : whole).Add(new PlanOperatorGroup(group.Key.Kind, group.Count(), what));
            }
        }

        var probes = Get(o, "probe") is { } probe ? Probes(probe) : [];
        var nodes = new List<PlanNode>();
        int index = 1;
        foreach (var node in Objects(o, "nodes"))
        {
            string address = Str(node, "address") ?? "";
            var p = probes.FirstOrDefault(x => string.Equals(x.Address, address, StringComparison.OrdinalIgnoreCase))
                    ?? (Get(node, "reachable") is not null ? Probe(node) : Get(node, "probe") is JsonObject inner ? Probe(inner) with { Address = address } : null);
            nodes.Add(new PlanNode(address, Long(node, "bytes") ?? (index < bytes.Count ? bytes[index] : null),
                Long(node, "capacity") ?? (index < capacities.Count ? capacities[index] : null), p,
                Error(node, "problem") ?? Error(node, "error")));
            index++;
        }
        // A preview that lists only the probe: the nodes in its order, the plan's bytes beside them.
        if (nodes.Count == 0)
        {
            for (int i = 0; i < probes.Count; i++)
            {
                nodes.Add(new PlanNode(probes[i].Address, i + 1 < bytes.Count ? bytes[i + 1] : null,
                    i + 1 < capacities.Count ? capacities[i + 1] : null, probes[i], null));
            }
        }
        return new ClusterPlanPreview(bytes, capacities, plan is null ? null : Long(plan, "fixed_bytes"), divided, whole,
            Str(o, "plan_text") ?? Str(o, "text"), nodes, Error(o, "error"));
    }
}
