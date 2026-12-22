using System.Globalization;
using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.MicroModel.Hosting;
using Amql.MicroModel.Server;

namespace Amql.Server;

/// <summary>
/// Micromodels on every peer (docs/micromodels.md, "On every peer"). A server with peers repeats a micromodel's
/// create, snapshot, promote, rollback and delete on each of them, and <c>POST /amql/micromodels/{key}/sync</c>
/// brings each to this server's versions and promotion. A micromodel on a peer is the one with the same key; its
/// schema hash must be this one's, else the peer is reported failed and left alone.
/// <para>What travels is what is frozen: the spec, the versions' artifacts (immutable, checked by sha256 on both
/// sides) and which one is promoted. The live weights do not: each server's live model learns from what that server
/// is shown. A rollback is repeated, so the peers' live models take the same version's weights.</para>
/// <para>Every call goes with <c>?peers=none</c> so a peer does not repeat it again, under this server's API key.
/// Peers are told in parallel. A peer that fails is reported in the answer's <c>peers</c> list; the local change is
/// not undone, and a later sync brings the peer up to date. A peer that lacks the micromodel, or a version a change
/// names, is given it first, so one that was down for a create or a snapshot catches up at the next change.</para>
/// </summary>
internal sealed class MicroModelPeers(ServerSettings settings) : IMicroModelPeers
{
    public bool Any => settings.Peers.Count > 0;

    public async Task<JsonArray> PushAsync(IMicroModelCatalog catalog, string key, MicroModelChange change, int version, CancellationToken cancel)
    {
        var peers = settings.Peers;
        if (peers.Count == 0)
        {
            return [];
        }
        Local? local = null;
        if (change != MicroModelChange.Delete)
        {
            try
            {
                local = Local.Read(catalog, key);
            }
            catch (Exception e) when (e is MicroModelException or IOException or InvalidDataException or JsonException or UnauthorizedAccessException)
            {
                return new JsonArray(peers.Select(p => (JsonNode?)Logged(key, AdapterPeers.Result(p, key, "failed", detail: $"this server could not read '{key}': {e.Message}"))).ToArray());
            }
        }
        var results = await Task.WhenAll(peers.Select(address => OnePeer(address, catalog, key, change, version, local, cancel)));
        return new JsonArray(results.Select(r => (JsonNode?)r).ToArray());
    }

    /// <summary>This server's micromodel as the peers are to hold it.</summary>
    private sealed record Local(JsonObject Spec, string SchemaHash, IReadOnlyList<MicroVersion> Versions, int Promoted)
    {
        public static Local Read(IMicroModelCatalog catalog, string key)
        {
            if (catalog.IsOpen(key))
            {
                var host = catalog.Host;
                var spec = host.Spec(key);
                return new Local(spec.ToJson(), spec.Schema.Hash, host.Versions(key).ToArray(), host.PromotedVersion(key));
            }
            string dir = catalog.DirOf(key);
            var closed = MicroModelContainer.ReadSpec(dir);
            var (versions, promoted) = MicroModelHost.VersionsClosed(dir);
            return new Local(closed.ToJson(), closed.Schema.Hash, versions.ToArray(), promoted);
        }
    }

    private async Task<JsonObject> OnePeer(string address, IMicroModelCatalog catalog, string key, MicroModelChange change, int version,
        Local? local, CancellationToken cancel)
    {
        string baseUrl = address.TrimEnd('/');
        string url = $"{baseUrl}/amql/micromodels/{Uri.EscapeDataString(key)}";
        using var http = AdapterPeers.Client(settings, TimeSpan.Zero);
        try
        {
            if (change == MicroModelChange.Delete)
            {
                using var gone = await http.DeleteAsync(url + "?peers=none", cancel);
                if (gone.StatusCode == HttpStatusCode.NotFound)
                {
                    return Logged(key, AdapterPeers.Result(address, key, "unchanged"));
                }
                await Check(gone, "DELETE", cancel);
                return Logged(key, AdapterPeers.Result(address, key, "changed"));
            }

            bool touched = false;
            var notes = new List<string>();
            var there = await Describe(http, url, cancel);
            if (there is null)
            {
                using var made = await http.PostAsync($"{baseUrl}/amql/micromodels?peers=none", JsonBody(local!.Spec), cancel);
                await Check(made, "POST (create)", cancel);
                touched = true;
                there = await Describe(http, url, cancel) ?? throw new InvalidOperationException("the peer created it and then did not have it");
            }
            if ((string?)there["schema_hash"] != local!.SchemaHash)
            {
                return Logged(key, AdapterPeers.Result(address, key, "failed",
                    detail: $"the peer's '{key}' is another micromodel (schema {(string?)there["schema_hash"] ?? "(none)"}, not {local.SchemaHash})"));
            }
            var theirs = (there["versions"] as JsonArray ?? []).OfType<JsonObject>()
                .ToDictionary(v => v["version"]!.GetValue<int>(), v => (string?)v["sha256"]);
            int theirPromoted = there["promoted"] is JsonValue p && p.TryGetValue(out int n) ? n : 0;

            // The versions this change is about: all of them for a sync, else the one named and the promoted one.
            var wanted = change == MicroModelChange.Sync
                ? local.Versions
                : local.Versions.Where(v => v.Version == version || v.Version == local.Promoted).ToArray();
            foreach (var v in wanted)
            {
                if (theirs.TryGetValue(v.Version, out string? sha))
                {
                    if (sha != v.Sha256)
                    {
                        return Logged(key, AdapterPeers.Result(address, key, "failed",
                            detail: $"the peer has another version {v.Version} (sha256 {sha}, not {v.Sha256}): both servers froze one under that number"));
                    }
                    continue;
                }
                var bytes = catalog.IsOpen(key)
                    ? catalog.Host.ReadArtifact(key, v.Version, out _)
                    : MicroModelHost.ReadArtifactClosed(key, catalog.DirOf(key), v.Version, out _);
                using var body = new ByteArrayContent(bytes);
                body.Headers.ContentType = new MediaTypeHeaderValue("application/octet-stream");
                string query = $"peers=none&steps={v.Steps.ToString(CultureInfo.InvariantCulture)}&created={Uri.EscapeDataString(v.CreatedUtc.ToString("O", CultureInfo.InvariantCulture))}";
                using var put = await http.PutAsync($"{url}/versions/{v.Version}?{query}", body, cancel);
                await Check(put, $"PUT version {v.Version}", cancel);
                theirs[v.Version] = v.Sha256;
                touched = true;
            }
            if (local.Promoted != 0 && theirPromoted != local.Promoted && theirs.ContainsKey(local.Promoted))
            {
                using var promoted = await http.PostAsync(url + "/promote?peers=none", JsonBody(new JsonObject { ["version"] = local.Promoted }), cancel);
                await Check(promoted, "POST promote", cancel);
                touched = true;
            }
            if (change == MicroModelChange.Rollback)
            {
                using var back = await http.PostAsync(url + "/rollback?peers=none", JsonBody(new JsonObject { ["version"] = version }), cancel);
                await Check(back, "POST rollback", cancel);
                touched = true;
            }
            if (change == MicroModelChange.Sync)
            {
                var extra = theirs.Keys.Where(k => local.Versions.All(v => v.Version != k)).Order().ToList();
                if (extra.Count > 0)
                {
                    notes.Add($"the peer also has version(s) {string.Join(", ", extra)}, which this server lacks (sync from there to bring them here)");
                }
            }
            return Logged(key, AdapterPeers.Result(address, key, touched ? "changed" : "unchanged", detail: notes.Count > 0 ? string.Join("; ", notes) : null));
        }
        catch (Exception e) when (e is HttpRequestException or TaskCanceledException)
        {
            return Logged(key, AdapterPeers.Result(address, key, "unreachable", detail: e.Message));
        }
        catch (Exception e)
        {
            return Logged(key, AdapterPeers.Result(address, key, "failed", detail: e.Message));
        }
    }

    /// <summary>The peer's micromodel (reading it loads nothing there), or null when it has none under this key.</summary>
    private static async Task<JsonObject?> Describe(HttpClient http, string url, CancellationToken cancel)
    {
        using var resp = await http.GetAsync(url, cancel);
        if (resp.StatusCode == HttpStatusCode.NotFound)
        {
            return null;
        }
        string text = await Check(resp, "GET", cancel);
        return JsonNode.Parse(text) as JsonObject ?? throw new InvalidOperationException("the peer's answer is not a JSON object");
    }

    private static async Task<string> Check(HttpResponseMessage resp, string what, CancellationToken cancel)
    {
        string text = await resp.Content.ReadAsStringAsync(cancel);
        if (!resp.IsSuccessStatusCode)
        {
            throw new InvalidOperationException($"{what} answered {(int)resp.StatusCode}: {(text.Length > 400 ? text[..400] : text)}");
        }
        return text;
    }

    private static StringContent JsonBody(JsonNode node) => new(node.ToJsonString(), Encoding.UTF8, "application/json");

    private static JsonObject Logged(string key, JsonObject result)
    {
        result.Remove("fingerprint");   // an adapter's; a micromodel's versions carry their own sha256
        ServerApp.Log($"micromodels: {key}: peer {(string?)result["address"]}: {(string?)result["state"]}" +
                      ((string?)result["detail"] is { } detail ? $" ({detail})" : ""));
        return result;
    }
}
