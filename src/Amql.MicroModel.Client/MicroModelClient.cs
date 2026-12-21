using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.MicroModel.Hosting;

namespace Amql.MicroModel.Client;

/// <summary>A non-success reply from the control plane.</summary>
public sealed class MicroModelApiException(int status, string? code, string message) : Exception(message)
{
    public int Status { get; } = status;
    public string? Code { get; } = code;
}

/// <summary>The control plane of a server's micromodels (<c>/amql/micromodels</c>, JSON over HTTP).</summary>
public sealed class MicroModelClient : IDisposable
{
    private readonly HttpClient _http;
    private readonly bool _owns;

    /// <param name="server">The server's base address, e.g. http://127.0.0.1:8080.</param>
    public MicroModelClient(Uri server, string? apiKey = null, HttpClient? http = null)
    {
        _owns = http is null;
        _http = http ?? new HttpClient();
        // a base with a path (http://host/prefix) keeps it: the routes are relative to the base, which ends in '/'
        _http.BaseAddress ??= WithSlash(server);
        if (apiKey is not null)
        {
            _http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
        }
        Server = server;
        ApiKey = apiKey;
    }

    public Uri Server { get; }

    /// <summary>The address with a trailing '/', so relative routes resolve under its path rather than replacing it.</summary>
    public static Uri WithSlash(Uri server) => server.AbsoluteUri.EndsWith('/') ? server : new Uri(server.AbsoluteUri + "/");
    public string? ApiKey { get; }

    /// <summary>Creates an empty live micromodel; returns its description.</summary>
    public Task<JsonObject> CreateAsync(MicroModelSpec spec, CancellationToken ct = default) =>
        Send(HttpMethod.Post, "amql/micromodels", spec.ToJson(), ct);

    /// <summary>Creates from raw JSON (the API's own field names).</summary>
    public Task<JsonObject> CreateAsync(JsonObject spec, CancellationToken ct = default) =>
        Send(HttpMethod.Post, "amql/micromodels", spec, ct);

    public async Task<IReadOnlyList<JsonObject>> ListAsync(CancellationToken ct = default) =>
        ((await Send(HttpMethod.Get, "amql/micromodels", null, ct))["data"] as JsonArray ?? []).OfType<JsonObject>().ToArray();

    public Task<JsonObject> DescribeAsync(string key, CancellationToken ct = default) =>
        Send(HttpMethod.Get, $"amql/micromodels/{Uri.EscapeDataString(key)}", null, ct);

    public Task<JsonObject> DeleteAsync(string key, CancellationToken ct = default) =>
        Send(HttpMethod.Delete, $"amql/micromodels/{Uri.EscapeDataString(key)}", null, ct);

    public async Task<int> SnapshotAsync(string key, bool promote = false, CancellationToken ct = default) =>
        (await Send(HttpMethod.Post, $"amql/micromodels/{Uri.EscapeDataString(key)}/snapshot", new JsonObject { ["promote"] = promote }, ct))["version"]!.GetValue<int>();

    public Task<JsonObject> PromoteAsync(string key, int version, CancellationToken ct = default) =>
        Send(HttpMethod.Post, $"amql/micromodels/{Uri.EscapeDataString(key)}/promote", new JsonObject { ["version"] = version }, ct);

    public Task<JsonObject> RollbackAsync(string key, int version, CancellationToken ct = default) =>
        Send(HttpMethod.Post, $"amql/micromodels/{Uri.EscapeDataString(key)}/rollback", new JsonObject { ["version"] = version }, ct);

    public Task<JsonObject> ManifestAsync(CancellationToken ct = default) => Send(HttpMethod.Get, "amql/micromodels/manifest", null, ct);

    /// <summary>Downloads a version's artifact and checks it against the sha256 the server states.</summary>
    public async Task<(byte[] Bytes, string Sha256)> DownloadArtifactAsync(string key, int version, string? expectSha256 = null, CancellationToken ct = default)
    {
        using var resp = await _http.GetAsync($"amql/micromodels/{Uri.EscapeDataString(key)}/versions/{version}/artifact", ct);
        await Check(resp, ct);
        var bytes = await resp.Content.ReadAsByteArrayAsync(ct);
        string sha = ContentAddressedArtifactCache.ComputeSha256Hex(bytes);
        string? stated = resp.Headers.TryGetValues("X-Artifact-Sha256", out var v) ? v.FirstOrDefault() : null;
        if ((stated is not null && stated != sha) || (expectSha256 is not null && expectSha256 != sha))
        {
            throw new InvalidDataException($"the artifact of '{key}' version {version} does not match its sha256");
        }
        return (bytes, sha);
    }

    /// <summary>
    /// Ariadne's manifest sync (§6): registers every promoted version with <paramref name="provider"/>,
    /// downloads the artifacts the cache lacks, and records the contact (the staleness clock). Returns how
    /// many artifacts were downloaded.
    /// </summary>
    public async Task<int> SyncAsync(MicroModelProvider provider, ContentAddressedArtifactCache cache, CancellationToken ct = default)
    {
        var manifest = await ManifestAsync(ct);
        int downloaded = 0;
        foreach (var m in (manifest["models"] as JsonArray ?? []).OfType<JsonObject>())
        {
            var d = new MicroModelDescriptor(
                m["model_key"]!.GetValue<string>(), m["version"]!.GetValue<int>(),
                MicroModelArtifact.ParseRuntime(m["runtime"]!.GetValue<string>()),
                m["feature_schema_id"]!.GetValue<string>(), m["feature_schema_hash"]!.GetValue<string>(),
                m["input_dimension"]!.GetValue<int>(), m["output_dimension"]!.GetValue<int>(),
                MicroModelArtifact.ParseKind(m["output_kind"]!.GetValue<string>()),
                m["artifact_uri"]?.GetValue<string>(), m["artifact_sha256"]?.GetValue<string>(), m["artifact_bytes"]?.GetValue<long>() ?? 0,
                m["max_staleness_hours"]?.GetValue<int>() ?? 0, m["decision_threshold"]?.GetValue<double>());
            if (d.ArtifactSha256 is { } sha && !cache.Contains(d.ModelKey, sha))
            {
                var (bytes, _) = await DownloadArtifactAsync(d.ModelKey, d.Version, sha, ct);
                cache.Admit(d.ModelKey, sha, bytes);
                downloaded++;
            }
            provider.Register(d);
        }
        provider.TouchManifest();
        return downloaded;
    }

    /// <summary>Opens the binary stream to this server.</summary>
    public Task<MicroStreamClient> OpenStreamAsync(CancellationToken ct = default) => MicroStreamClient.ConnectAsync(Server, ApiKey, ct);

    private async Task<JsonObject> Send(HttpMethod method, string path, JsonNode? body, CancellationToken ct)
    {
        using var req = new HttpRequestMessage(method, path);
        if (body is not null)
        {
            req.Content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json");
        }
        using var resp = await _http.SendAsync(req, ct);
        await Check(resp, ct);
        return JsonNode.Parse(await resp.Content.ReadAsStringAsync(ct)) as JsonObject ?? [];
    }

    private static async Task Check(HttpResponseMessage resp, CancellationToken ct)
    {
        if (resp.IsSuccessStatusCode)
        {
            return;
        }
        string text = await resp.Content.ReadAsStringAsync(ct);
        string? code = null;
        string message = text;
        try
        {
            if (JsonNode.Parse(text)?["error"] is JsonObject e)
            {
                code = e["code"]?.GetValue<string>();
                message = e["message"]?.GetValue<string>() ?? text;
            }
        }
        catch (JsonException)
        {
        }
        throw new MicroModelApiException((int)resp.StatusCode, code, message);
    }

    public void Dispose()
    {
        if (_owns)
        {
            _http.Dispose();
        }
    }
}
