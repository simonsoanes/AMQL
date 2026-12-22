using System.Globalization;
using System.IO.Compression;
using System.Net;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Entail;

namespace Amql.Server;

/// <summary>
/// Adapters on every peer (docs/server.md, "Adapters on every peer"). A server with peers
/// (<c>--peers</c>, <c>AMQL_PEERS</c>, <c>"peers"</c> at the top of <c>--config</c>) repeats a successful
/// adapter change on every model of every peer that serves the same container (the identity the state
/// fingerprint rests on), and <c>POST /v1/models/{id}/adapters/sync</c> makes those models carry exactly
/// this model's adapters: Entail in this order, LoRAs at these weights. Every call goes with
/// <c>?peers=none</c> so a peer does not propagate again, under this server's API key (the cluster shares
/// one, as <c>/amql/update</c> assumes). Peers are contacted in parallel, each with a timeout of 120 s
/// plus the caller's <c>within_s</c>. A peer that fails is reported in the answer's <c>peers</c> list;
/// the local change is not undone. Adapters given at load (<c>adapters</c>, <c>loras</c>) are not
/// propagated: only changes through the routes and sync.
/// </summary>
internal static class AdapterPeers
{
    /// <summary>The peers of <c>--peers</c> / <c>AMQL_PEERS</c>: comma-separated base URLs, each an
    /// absolute http(s) URL; empty (off) when none is given.</summary>
    public static IReadOnlyList<string> ParseList(string? text) =>
        (text ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select((a, i) => CheckAddress(a, $"peers[{i}]"))
            .Distinct(StringComparer.OrdinalIgnoreCase).ToList();

    /// <summary>One peer's base URL, trimmed of its trailing slash; throws when it is not http(s).</summary>
    public static string CheckAddress(string text, string where)
    {
        string trimmed = text.Trim();
        return Uri.TryCreate(trimmed, UriKind.Absolute, out var uri) && (uri.Scheme == Uri.UriSchemeHttp || uri.Scheme == Uri.UriSchemeHttps)
            ? trimmed.TrimEnd('/')
            : throw new ArgumentException($"{where}: '{text}' is not an http(s) base URL");
    }

    /// <summary>The container identity of a folder (<see cref="Amql.Inference.Distributed.TpIdentity"/>),
    /// or null when it cannot be read (an unloaded model whose path is gone).</summary>
    internal static string? ContainerOf(string path)
    {
        try
        {
            return Amql.Inference.Distributed.TpIdentity.Of(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>Repeats a PUT of the adapter in <paramref name="dir"/> on every peer model of this
    /// model's container: the folder as a zip (the upload form the route takes), the same name, kind,
    /// weight and <c>when</c>/<c>within_s</c>. A peer already running this exact adapter is left alone.</summary>
    public static async Task<JsonArray> PutAsync(ServerSettings settings, ModelHost host, string name, string dir,
        string kind, double weight, string? when, TimeSpan within)
    {
        string? sha = kind == "lora"
            ? host.Loras.FirstOrDefault(l => l.Name == name).Sha256
            : host.Entails.FirstOrDefault(a => a.Name == name).Sha256;
        string zip = ZipOf(dir);
        try
        {
            return await OnEveryPeer(settings, host, within, async (http, baseUrl, address, model) =>
            {
                var listed = await AdaptersOf(http, baseUrl, model);
                if (Same(listed, kind, name, sha, weight))
                {
                    return Result(address, model, "unchanged", (string?)listed["fingerprint"]);
                }
                var after = await PutZip(http, baseUrl, model, name, zip, kind, weight, when, within);
                return Compared(address, model, after["fingerprint"], host.Fingerprint);
            });
        }
        finally
        {
            File.Delete(zip);
        }
    }

    /// <summary>Repeats a DELETE of the adapter on every peer model of this model's container. A peer
    /// that runs no such adapter (404 <c>adapter_not_found</c>) is already in the wanted state.</summary>
    public static Task<JsonArray> DeleteAsync(ServerSettings settings, ModelHost host, string name, string? kind,
        string? when, TimeSpan within) =>
        OnEveryPeer(settings, host, within, async (http, baseUrl, address, model) =>
        {
            var listed = await AdaptersOf(http, baseUrl, model);
            bool has = (kind != "lora" && Entries(listed, "entail").Any(e => (string?)e["name"] == name))
                    || (kind != "entail" && Entries(listed, "lora").Any(e => (string?)e["name"] == name));
            if (!has)
            {
                return Result(address, model, "unchanged", (string?)listed["fingerprint"]);
            }
            var after = await DeleteAdapter(http, baseUrl, model, name, kind, when, within);
            return after is null
                ? Result(address, model, "unchanged")
                : Compared(address, model, after["fingerprint"], host.Fingerprint);
        });

    /// <summary>Makes every peer model of this model's container carry exactly this model's adapters:
    /// Entail in this order (the matching prefix kept, the rest replaced in order), LoRAs at these
    /// weights (added or replaced where the name, hash or weight differs, removed where extra).</summary>
    public static async Task<JsonArray> SyncAsync(ServerSettings settings, ModelHost host)
    {
        var entail = host.Entails.Select(a => (a.Name, Dir: ShippedAdapters.Resolve(a.Dir, host.Path), a.Sha256)).ToList();
        var loras = host.Loras;
        var zips = new Dictionary<string, string>(StringComparer.Ordinal);
        string Zip(string dir) => zips.TryGetValue(dir, out string? z) ? z! : zips[dir] = ZipOf(dir);
        try
        {
            return await OnEveryPeer(settings, host, TimeSpan.Zero, async (http, baseUrl, address, model) =>
            {
                var listed = await AdaptersOf(http, baseUrl, model);
                bool touched = false;

                var current = Entries(listed, "entail");
                int keep = 0;
                while (keep < entail.Count && keep < current.Count &&
                       (string?)current[keep]["name"] == entail[keep].Name && (string?)current[keep]["sha256"] == entail[keep].Sha256)
                {
                    keep++;
                }
                for (int i = current.Count - 1; i >= keep; i--)
                {
                    await DeleteAdapter(http, baseUrl, model, (string?)current[i]["name"] ?? "", "entail", null, TimeSpan.Zero);
                    touched = true;
                }
                for (int i = keep; i < entail.Count; i++)
                {
                    await PutZip(http, baseUrl, model, entail[i].Name, Zip(entail[i].Dir), "entail", 1.0, null, TimeSpan.Zero);
                    touched = true;
                }

                var currentLoras = Entries(listed, "lora");
                foreach (var l in currentLoras.Where(l => !loras.Any(w => w.Name == (string?)l["name"])))
                {
                    await DeleteAdapter(http, baseUrl, model, (string?)l["name"] ?? "", "lora", null, TimeSpan.Zero);
                    touched = true;
                }
                foreach (var l in loras)
                {
                    if (currentLoras.Any(c => (string?)c["name"] == l.Name && (string?)c["sha256"] == l.Sha256 && (double?)c["weight"] == l.Weight))
                    {
                        continue;
                    }
                    await PutZip(http, baseUrl, model, l.Name, Zip(l.Dir), "lora", l.Weight, null, TimeSpan.Zero);
                    touched = true;
                }

                if (!touched)
                {
                    string? fingerprint = (string?)listed["fingerprint"];
                    return fingerprint == host.Fingerprint
                        ? Result(address, model, "unchanged", fingerprint)
                        : Result(address, model, "failed", fingerprint, $"the fingerprints differ: peer {fingerprint ?? "(none)"}, this {host.Fingerprint}");
                }
                var after = await AdaptersOf(http, baseUrl, model);
                return Compared(address, model, after["fingerprint"], host.Fingerprint);
            });
        }
        finally
        {
            foreach (string zip in zips.Values)
            {
                File.Delete(zip);
            }
        }
    }

    // One task per peer; within a peer its models are changed one at a time (the peer's own gate serialises
    // them anyway). Every failure is caught and reported: a peer never fails the local change.
    internal static async Task<JsonArray> OnEveryPeer(ServerSettings settings, ModelHost host, TimeSpan within,
        Func<HttpClient, string, string, string, Task<JsonObject>> onModel)
    {
        string container = host.ContainerIdentity;
        var peers = await Task.WhenAll(settings.Peers.Select(address => OnePeer(settings, host, address, container, within, onModel)));
        return new JsonArray(peers.SelectMany(p => p).Select(r => (JsonNode?)r).ToArray());
    }

    private static async Task<List<JsonObject>> OnePeer(ServerSettings settings, ModelHost host, string address,
        string container, TimeSpan within, Func<HttpClient, string, string, string, Task<JsonObject>> onModel)
    {
        // Two models serve the same container exactly when their identities are equal and not "none/none".
        if (container == "none/none")
        {
            return [Logged(host, Result(address, null, "no_model"))];
        }
        string baseUrl = address.TrimEnd('/');
        List<string> models;
        using var http = Client(settings, within);
        try
        {
            using var resp = await http.GetAsync(baseUrl + "/v1/models");
            if (!resp.IsSuccessStatusCode)
            {
                return [Logged(host, Result(address, null, "failed", detail: $"GET /v1/models answered {(int)resp.StatusCode}"))];
            }
            using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
            models = doc.RootElement.GetProperty("data").EnumerateArray()
                .Where(m => m.TryGetProperty("container", out var c) && c.ValueKind == JsonValueKind.String && c.GetString() == container)
                .Select(m => m.GetProperty("id").GetString()!)
                .ToList();
        }
        catch (Exception e) when (e is HttpRequestException or TaskCanceledException)
        {
            return [Logged(host, Result(address, null, "unreachable", detail: e.Message))];
        }
        catch (Exception e)
        {
            return [Logged(host, Result(address, null, "failed", detail: e.Message))];
        }
        if (models.Count == 0)
        {
            return [Logged(host, Result(address, null, "no_model"))];
        }
        var results = new List<JsonObject>();
        foreach (string model in models)
        {
            JsonObject result;
            try
            {
                result = await onModel(http, baseUrl, address, model);
            }
            catch (Exception e) when (e is HttpRequestException or TaskCanceledException)
            {
                result = Result(address, model, "unreachable", detail: e.Message);
            }
            catch (Exception e)
            {
                result = Result(address, model, "failed", detail: e.Message);
            }
            results.Add(Logged(host, result));
        }
        return results;
    }

    internal static HttpClient Client(ServerSettings settings, TimeSpan within)
    {
        var http = settings.PeerHandler is { } handler ? new HttpClient(handler(), disposeHandler: true) : new HttpClient();
        http.Timeout = TimeSpan.FromSeconds(120 + within.TotalSeconds);
        if (settings.ApiKey is { } key)
        {
            http.DefaultRequestHeaders.TryAddWithoutValidation("Authorization", $"Bearer {key}");
        }
        return http;
    }

    private static async Task<JsonObject> AdaptersOf(HttpClient http, string baseUrl, string model)
    {
        using var resp = await http.GetAsync($"{baseUrl}/v1/models/{Uri.EscapeDataString(model)}/adapters");
        string text = await resp.Content.ReadAsStringAsync();
        if (!resp.IsSuccessStatusCode)
        {
            throw new InvalidOperationException($"GET adapters answered {(int)resp.StatusCode}: {text}");
        }
        return JsonNode.Parse(text)!.AsObject();
    }

    private static async Task<JsonObject> PutZip(HttpClient http, string baseUrl, string model, string name, string zip,
        string kind, double weight, string? when, TimeSpan within)
    {
        using var body = new StreamContent(File.OpenRead(zip));
        body.Headers.ContentType = new("application/zip");
        string query = $"peers=none&kind={kind}&weight={weight.ToString("R", CultureInfo.InvariantCulture)}" + WhenQuery(when, within);
        using var resp = await http.PutAsync(AdapterUrl(baseUrl, model, name) + "?" + query, body);
        string text = await resp.Content.ReadAsStringAsync();
        if (!resp.IsSuccessStatusCode)
        {
            throw new InvalidOperationException($"PUT '{name}' answered {(int)resp.StatusCode}: {text}");
        }
        return JsonNode.Parse(text)!.AsObject();
    }

    /// <summary>The DELETE's answer, or null when the peer runs no such adapter (already in the wanted state).</summary>
    private static async Task<JsonObject?> DeleteAdapter(HttpClient http, string baseUrl, string model, string name,
        string? kind, string? when, TimeSpan within)
    {
        string query = "peers=none" + (kind is null ? "" : $"&kind={kind}") + WhenQuery(when, within);
        using var resp = await http.DeleteAsync(AdapterUrl(baseUrl, model, name) + "?" + query);
        string text = await resp.Content.ReadAsStringAsync();
        if (resp.StatusCode == HttpStatusCode.NotFound && AdapterNotFound(text))
        {
            return null;
        }
        if (!resp.IsSuccessStatusCode)
        {
            throw new InvalidOperationException($"DELETE '{name}' answered {(int)resp.StatusCode}: {text}");
        }
        return JsonNode.Parse(text)!.AsObject();
    }

    private static bool AdapterNotFound(string text)
    {
        try
        {
            return (string?)JsonNode.Parse(text)?["error"]?["code"] == "adapter_not_found";
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private static string AdapterUrl(string baseUrl, string model, string name) =>
        $"{baseUrl}/v1/models/{Uri.EscapeDataString(model)}/adapters/{Uri.EscapeDataString(name)}";

    private static string WhenQuery(string? when, TimeSpan within) =>
        when == "idle" ? $"&when=idle&within_s={within.TotalSeconds.ToString("R", CultureInfo.InvariantCulture)}" : "";

    private static List<JsonObject> Entries(JsonObject listed, string kind) =>
        (listed[kind == "lora" ? "lora" : "entail"] as JsonArray)?.OfType<JsonObject>().ToList() ?? [];

    private static bool Same(JsonObject listed, string kind, string name, string? sha, double weight) =>
        Entries(listed, kind).Any(e => (string?)e["name"] == name && (string?)e["sha256"] == sha &&
            (kind != "lora" || (double?)e["weight"] == weight));

    // changed requires the peer's fingerprint after the change to equal this model's new one: the same
    // container and the same adapters give the same fingerprint.
    private static JsonObject Compared(string address, string model, JsonNode? after, string target)
    {
        string? peer = (string?)after;
        return peer == target
            ? Result(address, model, "changed", peer)
            : Result(address, model, "failed", peer, $"the fingerprints differ: peer {peer ?? "(none)"}, this {target}");
    }

    internal static JsonObject Result(string address, string? model, string state, string? fingerprint = null, string? detail = null) => new()
    {
        ["address"] = address,
        ["model"] = model,
        ["state"] = state,
        ["fingerprint"] = fingerprint,
        ["detail"] = detail,
    };

    private static JsonObject Logged(ModelHost host, JsonObject result)
    {
        string address = (string?)result["address"] ?? "";
        string model = (string?)result["model"] ?? "(no model)";
        string state = (string?)result["state"] ?? "";
        ServerApp.Log($"adapters: {host.Id}: peer {address} {model}: {state}" +
            ((string?)result["detail"] is { } detail ? $" ({detail})" : ""));
        return result;
    }

    // The adapter's folder as a zip, every file in it (revision.json and unknown files kept); the route's
    // extractor takes entries at the root as well as a single folder.
    internal static string ZipOf(string dir)
    {
        string zip = Path.Combine(Path.GetTempPath(), $"amql-peer-{Guid.NewGuid():N}.zip");
        ZipFile.CreateFromDirectory(dir, zip, CompressionLevel.Fastest, includeBaseDirectory: false);
        return zip;
    }
}
