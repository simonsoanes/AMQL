using System.Net.Http;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

// A server's peers (docs/server.md, "Peers"): GET, PUT and DELETE /amql/peers. The list is always the node's own:
// nothing here keeps a copy.
public sealed partial class ServerClient
{
    // Each peer's /health is waited for 4 s on the server, all at once.
    private static readonly TimeSpan PeersTimeout = TimeSpan.FromSeconds(20);

    /// <summary><c>GET /amql/peers</c>; with <paramref name="probe"/> each peer's reachability and build.</summary>
    public async Task<ApiResult<ServerPeers>> GetPeersAsync(bool probe = true, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, "/amql/peers" + (probe ? "" : "?probe=false"), null, PeersTimeout, cancel);
        return r.Map(n => PeersJson.Read(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>PUT /amql/peers</c>: the node replaces its list and saves it in its state file; the answer is the list it now holds.</summary>
    public async Task<ApiResult<ServerPeers>> PutPeersAsync(IReadOnlyList<string> peers, CancellationToken cancel = default)
    {
        var body = new JsonObject { ["peers"] = new JsonArray(peers.Select(p => (JsonNode?)p).ToArray()) };
        var r = await SendJsonAsync(HttpMethod.Put, "/amql/peers", body, PeersTimeout, cancel);
        return r.Map(n => PeersJson.Read(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>DELETE /amql/peers</c>: the node forgets the saved list and goes back to its start settings'.</summary>
    public async Task<ApiResult<ServerPeers>> ResetPeersAsync(CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Delete, "/amql/peers", null, PeersTimeout, cancel);
        return r.Map(n => PeersJson.Read(n as JsonObject ?? new JsonObject()));
    }
}

/// <summary>One peer as the node reports it.</summary>
/// <param name="Reachable">Its <c>/health</c> answered; null when not probed.</param>
public sealed record PeerStatus(string Url, string Source, bool? Reachable, string? Build, IReadOnlyList<string> Models, string? Error);

/// <summary>What <c>/amql/peers</c> answers: the list the node holds and where it came from (state: saved at run time;
/// flag, env or config: its start settings), the start list <c>DELETE</c> returns to, and whether it can be changed.</summary>
public sealed record ServerPeers(IReadOnlyList<PeerStatus> Peers, string Source, IReadOnlyList<string> Start, string StartSource,
    bool CanChange, string? Reason, int Max, string? SelfBuild);

public static class PeersJson
{
    public static ServerPeers Read(JsonObject o)
    {
        var start = ClusterJson.Get(o, "start") as JsonObject ?? new JsonObject();
        var self = ClusterJson.Get(o, "self") as JsonObject;
        return new ServerPeers(
            ClusterJson.Objects(o, "peers").Select(p => new PeerStatus(
                ServerClient.Str(p, "url") ?? "",
                ServerClient.Str(p, "source") ?? "",
                ClusterJson.Bool(p, "reachable"),
                ServerClient.Str(p, "build"),
                Strings(p, "models"),
                ServerClient.Str(p, "error"))).ToList(),
            ServerClient.Str(o, "source") ?? "none",
            Strings(start, "peers"),
            ServerClient.Str(start, "source") ?? "none",
            ClusterJson.Bool(o, "can_change") ?? false,
            ServerClient.Str(o, "reason"),
            ClusterJson.Long(o, "max") is { } max ? (int)max : 64,
            self is null ? null : ServerClient.Str(self, "build"));
    }

    private static List<string> Strings(JsonObject o, string name) =>
        (ClusterJson.Get(o, name) as JsonArray ?? []).Select(n => n is JsonValue v && v.TryGetValue<string>(out var s) ? s : null)
            .OfType<string>().ToList();

    /// <summary>Where a list comes from, for a page.</summary>
    public static string SourceText(string source) => source switch
    {
        "state" => "set here, saved by the server (its --state file)",
        "flag" => "from the server's --peers",
        "env" => "from the server's AMQL_PEERS",
        "config" => "from \"peers\" in the server's --config",
        _ => "none set",
    };
}
