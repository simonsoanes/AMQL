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

    /// <summary><c>POST /v1/cluster/probe</c>: this host's build and each node's reachability, key, build, device, free
    /// memory and capacity, without joining. <paramref name="container"/> is a model id the server lists or a container folder.</summary>
    public async Task<ApiResult<ProbeReport>> ProbeAsync(IEnumerable<string> nodes, string? keyName = null, string? container = null,
        CancellationToken cancel = default, string? key = null)
    {
        var body = new JsonObject { ["nodes"] = new JsonArray(nodes.Select(a => (JsonNode?)a).ToArray()) };
        if (key is not null) body["key"] = key;
        else if (keyName is not null) body["key_name"] = keyName;
        if (container is not null) body["container"] = container;
        var r = await SendJsonAsync(HttpMethod.Post, "/v1/cluster/probe", body, ProbeTimeout, cancel);
        return r.Map(ClusterJson.ProbeReport);
    }

    /// <summary><c>POST /v1/models/{id}/cluster/plan</c>: the shard plan a distribution of a model the server lists would
    /// get and the probe's result, changing nothing.</summary>
    public async Task<ApiResult<ClusterPlanPreview>> PlanAsync(string model, JsonObject distribution, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, ModelPath(model) + "/cluster/plan", distribution, ProbeTimeout, cancel);
        return r.Map(ClusterJson.Plan);
    }

    /// <summary><c>POST /v1/cluster/plan</c>: the same for a container (a folder on the server's host) the server does not
    /// list; adds nothing to the server.</summary>
    public async Task<ApiResult<ClusterPlanPreview>> PlanContainerAsync(string container, JsonObject distribution, CancellationToken cancel = default)
    {
        var body = (JsonObject)distribution.DeepClone();
        body["container"] = container;
        var r = await SendJsonAsync(HttpMethod.Post, "/v1/cluster/plan", body, ProbeTimeout, cancel);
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

    /// <summary><c>POST /v1/models/{id}/cluster/retry</c>: forms a waiting model's cluster now. The server answers 202 at
    /// once with the model's <c>cluster</c> as it is then (the attempt runs in the background).</summary>
    public async Task<ApiResult<ModelClusterStatus>> RetryClusterAsync(string model, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, ModelPath(model) + "/cluster/retry", null, ProbeTimeout, cancel);
        return r.Map(n => ClusterJson.ModelCluster(n as JsonObject ?? new JsonObject(), "waiting", null));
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

    /// <summary><c>DELETE /v1/cluster/key[?name=]</c> (this machine only): the key named <paramref name="name"/>, or every key.</summary>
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

/// <summary>A model's distribution and how it stands (docs/server.md, "A model's cluster state").</summary>
/// <param name="State">forming, ready, waiting, unloaded or unloading as the server reports it; on an older server that
/// does not report one, derived (<c>ready</c> when formed, <c>forming</c> while loading, <c>failed</c>, or <c>unloaded</c>).</param>
/// <param name="StateReported">The server reported <paramref name="State"/> itself.</param>
/// <param name="Refused">The last failure cannot heal by waiting (another build or container, a key the node does not
/// hold): the server retries it at the 30 s rate, since a node may be fixed.</param>
/// <param name="Capacity">Bytes this host gives the model; null: its default.</param>
/// <param name="Key">Which key: a key's name, or "own"; never the secret.</param>
/// <param name="Nodes">The other nodes, in the distribution's order (the coordinator is not one of them).</param>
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
    IReadOnlyList<ClusterNodeStatus> Nodes,
    bool Refused = false);

/// <summary>One node of a distribution.</summary>
/// <param name="State">ready, lost, unreachable, refused or failed; null before anything is known of it.</param>
/// <param name="Capacity">What the node gives the model (bytes): the distribution's, else what it offered or was planned; null: not known.</param>
/// <param name="Bytes">What it holds of the model while formed.</param>
public sealed record ClusterNodeStatus(string Address, string? State, string? Error, long? Capacity, long? Bytes);

/// <summary><c>GET /v1/cluster</c>.</summary>
/// <param name="Listening">The node endpoint, or null when this host accepts no joins.</param>
/// <param name="Keys">The names of the keys it holds.</param>
public sealed record ClusterInfo(string? Listening, IReadOnlyList<string> Keys, IReadOnlyList<ClusterMembershipInfo> Memberships);

/// <summary>A cluster this host holds a shard of.</summary>
public sealed record ClusterMembershipInfo(string Id, string Model, string? Coordinator, long? BytesHeld, long? Capacity, string? Key, DateTimeOffset? Since);

/// <summary>One node as <c>POST /v1/cluster/probe</c> reports it.</summary>
/// <param name="Capacity">What the node offers a cluster that names no capacity (bytes).</param>
/// <param name="State">ready, unreachable or refused, as a waiting model would report the node.</param>
public sealed record NodeProbe(
    string Address,
    bool Reachable,
    bool? KeyOk,
    string? Version,
    bool? SameBuild,
    string? Device,
    long? FreeBytes,
    bool? HasContainer,
    string? Error,
    long? Capacity = null,
    string? State = null);

/// <summary>A probe's answer: this host's build and each node, in the order asked.</summary>
public sealed record ProbeReport(string? Build, IReadOnlyList<NodeProbe> Nodes);

/// <summary>What <c>POST /v1/models/{id}/cluster/plan</c> (or <c>POST /v1/cluster/plan</c>) says a distribution would get.</summary>
/// <param name="Bytes">Bytes each node would hold, the coordinator (this server) first.</param>
/// <param name="Capacities">Bytes each node offered, the coordinator first.</param>
/// <param name="FixedBytes">The coordinator's fixed pieces (embedding, head unless divided, norms, routers, drafter, staging).</param>
/// <param name="Divided">Operators split between nodes, by kind (mixer, FFN, experts, head).</param>
/// <param name="Whole">Operators one node holds whole, by kind.</param>
/// <param name="Fixed">What the fixed bytes are, as the plan's text names them.</param>
/// <param name="Coordinator">This server's line of the plan: its bytes and capacity, and its error.</param>
/// <param name="Nodes">The other nodes, in the distribution's order, with what the plan and the probe say of each.</param>
/// <param name="Error">Why there is no plan (the model does not fit, a node refuses), as the server words it.</param>
public sealed record ClusterPlanPreview(
    IReadOnlyList<long> Bytes,
    IReadOnlyList<long> Capacities,
    long? FixedBytes,
    IReadOnlyList<PlanOperatorGroup> Divided,
    IReadOnlyList<PlanOperatorGroup> Whole,
    string? PlanText,
    IReadOnlyList<PlanNode> Nodes,
    string? Error,
    IReadOnlyList<string>? Fixed = null,
    PlanNode? Coordinator = null);

/// <summary>Operators of one kind (mixer, FFN, experts or head) and what they are.</summary>
public sealed record PlanOperatorGroup(string Kind, int Count, IReadOnlyList<string> What);

/// <summary>A node of a plan preview: its share and its probe.</summary>
public sealed record PlanNode(string Address, long? Bytes, long? Capacity, NodeProbe? Probe, string? Error);

/// <summary>Reads the cluster routes' JSON as docs/server.md ("Clusters") gives it: the routes' own fields in
/// snake_case, the shard plan (<c>plan</c>) as the planner writes it (PascalCase). A server from before the
/// documented cluster report (no <c>state</c> on its nodes, <c>node_states</c> while formed) is still read.</summary>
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

    internal static long? Long(JsonObject o, string name) => Get(o, name) is JsonValue v ? LongOf(v) : null;

    private static long? LongOf(JsonValue v)
    {
        if (v.TryGetValue<long>(out long l)) return l;
        if (v.TryGetValue<double>(out double d)) return (long)d;
        if (v.TryGetValue<string>(out var s) && long.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out long p)) return p;
        return null;
    }

    internal static double? Double(JsonObject o, string name) =>
        Get(o, name) is JsonValue v ? v.TryGetValue<double>(out double d) ? d : v.TryGetValue<long>(out long l) ? l : null : null;

    internal static bool? Bool(JsonObject o, string name) =>
        Get(o, name) is JsonValue v && v.TryGetValue<bool>(out bool b) ? b : null;

    private static DateTimeOffset? Time(JsonObject o, string name) =>
        Str(o, name) is { } s && DateTimeOffset.TryParse(s, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var t) ? t : null;

    internal static IEnumerable<JsonObject> Objects(JsonObject o, string name) =>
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

    /// <summary>A model's <c>cluster</c> (docs/server.md, "A model's cluster state"): <c>state</c>, <c>attempts</c>,
    /// <c>next_attempt_in_s</c>, <c>last_error</c>, <c>since</c>, <c>refused</c>, <c>formed</c> and in <c>nodes</c> each
    /// other node's <c>address</c>, <c>node</c>, <c>capacity</c>, <c>state</c>, <c>error</c>, <c>bytes</c>. A server from
    /// before that report gives <c>nodes</c> without <c>state</c> and, while formed, <c>node_states</c> with
    /// <c>bytes_held</c> (the coordinator first, as "coordinator"); those are read only then, the coordinator left out.</summary>
    public static ModelClusterStatus ModelCluster(JsonObject c, string modelState, string? modelError)
    {
        var nodes = new List<ClusterNodeStatus>();
        bool reportsNodes = false;
        if (Get(c, "nodes") is JsonArray listed)
        {
            foreach (var item in listed)
            {
                switch (item)
                {
                    case JsonValue v when v.TryGetValue<string>(out var address):
                        nodes.Add(new ClusterNodeStatus(address, null, null, null, null));
                        break;
                    case JsonObject o when Str(o, "address") is { } address:
                        reportsNodes |= o.ContainsKey("state");
                        nodes.Add(new ClusterNodeStatus(address, Str(o, "state"), Error(o, "error"), Long(o, "capacity"), Long(o, "bytes")));
                        break;
                }
            }
        }
        if (!reportsNodes && Get(c, "node_states") is JsonArray states)
        {
            // The deprecated list: the coordinator ("coordinator", node 0) is not one of the distribution's nodes.
            foreach (var o in states.OfType<JsonObject>())
            {
                if (Str(o, "address") is not { } address || address == "coordinator")
                {
                    continue;
                }
                int i = nodes.FindIndex(x => string.Equals(x.Address, address, StringComparison.OrdinalIgnoreCase));
                var was = i >= 0 ? nodes[i] : new ClusterNodeStatus(address, null, null, null, null);
                var next = new ClusterNodeStatus(address, Str(o, "state") ?? was.State, was.Error, Long(o, "capacity") ?? was.Capacity,
                    Long(o, "bytes_held") ?? was.Bytes);
                if (i >= 0)
                {
                    nodes[i] = next;
                }
                else
                {
                    nodes.Add(next);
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
            Str(c, "key"), nodes, Bool(c, "refused") ?? false);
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
        Error(p, "error"),
        Long(p, "capacity"),
        Str(p, "state"));

    /// <summary>A probe's answer: <c>{"build": …, "nodes": [...]}</c>.</summary>
    public static ProbeReport ProbeReport(JsonNode? n)
    {
        var o = n as JsonObject ?? new JsonObject();
        return new ProbeReport(Str(o, "build"), Objects(o, "nodes").Select(Probe).ToList());
    }

    /// <summary>A plan preview (docs/server.md, "Plan"): <c>{model, distribution, plan, plan_text, nodes, probe, error}</c>.
    /// <c>plan</c> is the shard plan as the planner writes it (<c>Capacities</c>, <c>Bytes</c>, <c>FixedBytes</c>,
    /// <c>Operators</c> with <c>Ffn</c>, <c>Experts</c>, <c>Divisible</c>, <c>What</c>; a divided head's <c>HeadOperator</c>
    /// and <c>EmbeddingOnDevice</c>, a whole head's reason <c>HeadWhole</c>, <c>DrafterBytes</c>, <c>StagingBytes</c>), null when
    /// it cannot be made; <c>nodes</c> lists the coordinator first (<c>"node": 0</c>, address "coordinator") and then each
    /// node with its <c>bytes</c>, <c>capacity</c> and <c>error</c>; <c>probe</c> is the probe's answer.</summary>
    public static ClusterPlanPreview Plan(JsonNode? n)
    {
        var o = n as JsonObject ?? new JsonObject();
        var plan = Get(o, "plan") as JsonObject;
        List<long> Longs(JsonObject? p, string name) => p is not null && Get(p, name) is JsonArray a
            ? a.Select(x => x is JsonValue v ? LongOf(v) ?? 0 : 0).ToList()
            : new List<long>();
        var bytes = Longs(plan, "Bytes");
        var capacities = Longs(plan, "Capacities");
        var divided = new List<PlanOperatorGroup>();
        var whole = new List<PlanOperatorGroup>();
        var fixedPieces = new List<string>();
        if (plan is not null)
        {
            static string Kind(JsonObject op) => Bool(op, "Experts") == true ? "experts" : Bool(op, "Ffn") == true ? "FFN" : "mixer";
            foreach (var group in Objects(plan, "Operators")
                         .GroupBy(op => (Divisible: Bool(op, "Divisible") ?? false, Kind: Kind(op)))
                         .OrderBy(g => g.Key.Kind, StringComparer.Ordinal))
            {
                var what = group.Select(op => Str(op, "What")).OfType<string>().Distinct(StringComparer.Ordinal).Take(3).ToList();
                (group.Key.Divisible ? divided : whole).Add(new PlanOperatorGroup(group.Key.Kind, group.Count(), what));
            }
            bool experts = Objects(plan, "Operators").Any(op => Bool(op, "Experts") == true);
            if (Get(plan, "HeadOperator") is JsonObject head)
            {
                divided.Add(new PlanOperatorGroup("head", 1, Str(head, "What") is { } w ? [w] : []));
                fixedPieces.AddRange(Bool(plan, "EmbeddingOnDevice") == true ? ["the embedding", "norms"] : ["norms"]);
            }
            else
            {
                fixedPieces.AddRange(["the embedding", "head", "norms"]);
            }
            if (experts)
            {
                fixedPieces.Add("routers");
            }
            if (Long(plan, "DrafterBytes") is > 0 and var drafter)
            {
                fixedPieces.Add($"the drafter ({ClusterModel.Size(drafter)})");
            }
            if (Long(plan, "StagingBytes") is > 0 and var staging)
            {
                fixedPieces.Add($"staging buffers ({ClusterModel.Size(staging)})");
            }
            if (Str(plan, "HeadWhole") is { Length: > 0 } why)
            {
                whole.Add(new PlanOperatorGroup("head", 1, [why]));   // on this server, among its fixed pieces
            }
        }

        var probes = Get(o, "probe") is JsonObject probe ? ProbeReport(probe).Nodes : [];
        var nodes = new List<PlanNode>();
        PlanNode? coordinator = null;
        foreach (var node in Objects(o, "nodes"))
        {
            string address = Str(node, "address") ?? "";
            if (Long(node, "node") == 0 || (node["node"] is null && address == "coordinator"))
            {
                coordinator = new PlanNode(address, Long(node, "bytes") ?? (bytes.Count > 0 ? bytes[0] : null),
                    Long(node, "capacity") ?? (capacities.Count > 0 ? capacities[0] : null), null, Error(node, "error"));
                continue;
            }
            int index = (int)(Long(node, "node") ?? nodes.Count + 1);
            var p = probes.FirstOrDefault(x => string.Equals(x.Address, address, StringComparison.OrdinalIgnoreCase));
            nodes.Add(new PlanNode(address, Long(node, "bytes") ?? (index < bytes.Count ? bytes[index] : null),
                Long(node, "capacity") ?? (index < capacities.Count ? capacities[index] : null), p, Error(node, "error")));
        }
        return new ClusterPlanPreview(bytes, capacities, plan is null ? null : Long(plan, "FixedBytes"), divided, whole,
            Str(o, "plan_text"), nodes, Error(o, "error"), fixedPieces, coordinator);
    }
}
