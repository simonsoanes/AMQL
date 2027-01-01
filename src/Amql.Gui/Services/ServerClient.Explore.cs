using System.IO;
using System.IO.Compression;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

// Looking into a model on a server, and changing its adapters (docs/server.md, "Exploring a model" and
// "Adapters at run time"). The server reads its own files and answers JSON; nothing of the container is downloaded.
public sealed partial class ServerClient
{
    private static readonly TimeSpan ExploreTimeout = TimeSpan.FromMinutes(2);

    /// <summary><c>GET /amql/models/{id}/explore</c> (or <c>/amql/containers/{name}/explore</c> with <paramref name="container"/>).</summary>
    public async Task<ApiResult<JsonObject>> ExploreAsync(string name, bool container = false, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, ExplorePath(name, container), null, ExploreTimeout, cancel);
        return r.Map(n => n as JsonObject ?? new JsonObject());
    }

    /// <summary><c>GET …/explore/tensors?object=</c>: an object's tensors.</summary>
    public async Task<ApiResult<JsonArray>> ExploreTensorsAsync(string name, string objectId, bool container = false, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, $"{ExplorePath(name, container)}/tensors?object={Uri.EscapeDataString(objectId)}", null, ExploreTimeout, cancel);
        return r.Map(n => (n as JsonObject)?["tensors"] as JsonArray ?? new JsonArray());
    }

    /// <summary><c>GET …/explore/experts</c>: the expert map's values for a concept, for one expert, or what each expert is most
    /// for (<see cref="Amql.Inference.ExpertMapDescription.Values"/>).</summary>
    public async Task<ApiResult<JsonObject>> ExploreExpertsAsync(string name, string? concept = null, int? layer = null, int? expert = null,
        bool container = false, CancellationToken cancel = default)
    {
        string query = concept is not null ? $"?concept={Uri.EscapeDataString(concept)}" : layer is not null || expert is not null ? $"?layer={layer}&expert={expert}" : "";
        var r = await SendJsonAsync(HttpMethod.Get, $"{ExplorePath(name, container)}/experts{query}", null, ExploreTimeout, cancel);
        return r.Map(n => n as JsonObject ?? new JsonObject());
    }

    /// <summary><c>GET …/explore/tensor?object=&amp;name=</c>: a window of a tensor's values, with statistics over all of it.</summary>
    public async Task<ApiResult<JsonObject>> ExploreTensorAsync(string name, string objectId, string tensor, bool container = false,
        int rows = 256, int cols = 256, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get,
            $"{ExplorePath(name, container)}/tensor?object={Uri.EscapeDataString(objectId)}&name={Uri.EscapeDataString(tensor)}&rows={rows}&cols={cols}",
            null, ExploreTimeout, cancel);
        return r.Map(n => n as JsonObject ?? new JsonObject());
    }

    /// <summary><c>PUT /v1/models/{id}/adapters/{name}</c> with the folder sent as a zip: adds the adapter to the running
    /// model (or replaces the one of that name). <paramref name="kind"/> null lets the server tell from the files.</summary>
    public async Task<ApiResult<JsonObject>> PutAdapterAsync(string model, string name, string folder, string? kind, double weight,
        CancellationToken cancel = default)
    {
        string zip = Path.Combine(Path.GetTempPath(), $"amql-adapter-{Guid.NewGuid():N}.zip");
        try
        {
            await Task.Run(() => ZipFile.CreateFromDirectory(folder, zip, CompressionLevel.Fastest, includeBaseDirectory: false), cancel);
            return await PutAdapterZipAsync(model, name, zip, kind, weight, cancel);
        }
        finally
        {
            try
            {
                File.Delete(zip);
            }
            catch (IOException)
            {
            }
        }
    }

    /// <summary><c>GET /amql/adapter-runs</c>: the adapter build runs the server keeps.</summary>
    public async Task<ApiResult<JsonArray>> AdapterRunsAsync(CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, "/amql/adapter-runs", null, ReadTimeout, cancel);
        return r.Map(n => (n as JsonObject)?["data"] as JsonArray ?? new JsonArray());
    }

    /// <summary>Adds the adapter a build run made to a model: its <c>adapter.zip</c>, fetched and sent back as an added one.</summary>
    public async Task<ApiResult<JsonObject>> AddBuiltAdapterAsync(string model, string run, string? kind, CancellationToken cancel = default)
    {
        string zip = Path.Combine(Path.GetTempPath(), $"amql-adapter-{Guid.NewGuid():N}.zip");
        try
        {
            using (var request = Request(HttpMethod.Get, $"/amql/adapter-runs/{Uri.EscapeDataString(run)}/files/adapter.zip"))
            using (var response = await _http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancel))
            {
                if (!response.IsSuccessStatusCode)
                {
                    return new ApiResult<JsonObject>(null, (int)response.StatusCode, $"the run '{run}' has no adapter to give (HTTP {(int)response.StatusCode})", null, false);
                }
                await using var file = File.Create(zip);
                await response.Content.CopyToAsync(file, cancel);
            }
            return await PutAdapterZipAsync(model, run, zip, kind, 1.0, cancel);
        }
        catch (HttpRequestException e)
        {
            return new ApiResult<JsonObject>(null, 0, $"the server did not answer: {e.Message}", null, false);
        }
        finally
        {
            File.Delete(zip);
        }
    }

    /// <summary><c>PUT /v1/models/{id}/adapters/{name}/enabled</c>: switches an adapter off (it is kept) or on again.</summary>
    public async Task<ApiResult<JsonObject>> SwitchAdapterAsync(string model, string name, string? kind, bool on, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Put, $"{ModelPath(model)}/adapters/{Uri.EscapeDataString(name)}/enabled" + (kind is null ? "" : $"?kind={kind}"),
            new JsonObject { ["enabled"] = on }, ChangeTimeout, cancel);
        return r.Map(n => n as JsonObject ?? new JsonObject());
    }

    /// <summary>Serves a kept version of a dynamic adapter (<c>POST …/dynamic-adapters/{prefix}/activate</c>), or stops serving
    /// the prefix's, its versions kept (<c>DELETE …/dynamic-adapters/{prefix}</c>).</summary>
    public async Task<ApiResult<JsonObject>> SwitchDynamicAdapterAsync(string model, string prefix, string version, bool on, CancellationToken cancel = default)
    {
        string path = $"{ModelPath(model)}/dynamic-adapters/{Uri.EscapeDataString(prefix)}";
        var r = on ? await SendJsonAsync(HttpMethod.Post, path + "/activate", new JsonObject { ["version"] = version }, ChangeTimeout, cancel)
            : await SendJsonAsync(HttpMethod.Delete, path, null, ChangeTimeout, cancel);
        return r.Map(n => n as JsonObject ?? new JsonObject());
    }

    /// <summary>Runs a prompt on the server with every operator watched (<c>POST …/trace</c>) and writes the trace into
    /// <paramref name="file"/> as it arrives, in the form <c>--trace-stream</c> writes. Cancelling ends the run there.</summary>
    /// <param name="onLine">Each line amql-cli prints on the server.</param>
    /// <returns>The run's exit code and what it said when it failed; a code of -1 when the answer broke off.</returns>
    public async Task<(int Exit, string? Error)> TraceAsync(string name, bool container, JsonObject body, string file, Action<string> onLine,
        CancellationToken cancel)
    {
        using var request = Request(HttpMethod.Post, (container ? "/amql/containers/" : "/amql/models/") + Uri.EscapeDataString(name) + "/trace");
        request.Content = new StringContent(body.ToJsonString(), System.Text.Encoding.UTF8, "application/json");
        using var response = await _http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancel);
        if (!response.IsSuccessStatusCode)
        {
            string text = await response.Content.ReadAsStringAsync(cancel);
            string? message = null;
            try
            {
                message = Str((JsonNode.Parse(text) as JsonObject)?["error"], "message");
            }
            catch (System.Text.Json.JsonException)
            {
            }
            return (-1, message ?? ((int)response.StatusCode is 404 or 405 ? "the server's build cannot run a trace; update it" : $"HTTP {(int)response.StatusCode}"));
        }
        Directory.CreateDirectory(Path.GetDirectoryName(file)!);
        // The window reads it while it is written.
        await using var output = new StreamWriter(new FileStream(file, FileMode.Create, FileAccess.Write, FileShare.ReadWrite)) { AutoFlush = true };
        using var reader = new StreamReader(await response.Content.ReadAsStreamAsync(cancel), System.Text.Encoding.UTF8);
        while (await reader.ReadLineAsync(cancel) is { } line)
        {
            if (line.StartsWith("{\"kind\":\"output\"", StringComparison.Ordinal))
            {
                onLine(Str(JsonNode.Parse(line), "text") ?? "");
            }
            else if (line.StartsWith("{\"kind\":\"exit\"", StringComparison.Ordinal))
            {
                var exit = JsonNode.Parse(line);
                return ((int?)exit?["code"] ?? -1, Str(exit, "error"));
            }
            else if (line.Length > 0)
            {
                await output.WriteLineAsync(line);
            }
        }
        return (-1, "the server's answer broke off");
    }

    private async Task<ApiResult<JsonObject>> PutAdapterZipAsync(string model, string name, string zip, string? kind, double weight, CancellationToken cancel)
    {
        string query = $"?weight={weight.ToString(System.Globalization.CultureInfo.InvariantCulture)}" + (kind is null ? "" : $"&kind={kind}");
        await using var file = File.OpenRead(zip);
        using var request = Request(HttpMethod.Put, $"{ModelPath(model)}/adapters/{Uri.EscapeDataString(name)}{query}");
        var content = new StreamContent(file, 1 << 20);
        content.Headers.ContentType = new MediaTypeHeaderValue("application/zip");
        request.Content = content;
        return await SendRawAsync(request, ChangeTimeout, cancel);
    }

    /// <summary><c>DELETE /v1/models/{id}/adapters/{name}?kind=</c>.</summary>
    public async Task<ApiResult<JsonObject>> DeleteAdapterAsync(string model, string name, string? kind, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Delete, $"{ModelPath(model)}/adapters/{Uri.EscapeDataString(name)}" + (kind is null ? "" : $"?kind={kind}"),
            null, ChangeTimeout, cancel);
        return r.Map(n => n as JsonObject ?? new JsonObject());
    }

    /// <summary><c>GET /v1/models/{id}/settings</c> (or <c>/amql/containers/{name}/settings</c>): the settings a model carries.</summary>
    public async Task<ApiResult<JsonObject>> ModelSettingsAsync(string name, bool container = false, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, SettingsPath(name, container), null, ExploreTimeout, cancel);
        return r.Map(n => n as JsonObject ?? new JsonObject());
    }

    /// <summary><c>PUT …/settings</c>: changes the ones named; null clears one.</summary>
    public async Task<ApiResult<JsonObject>> ChangeModelSettingsAsync(string name, JsonObject changes, bool reload, bool container = false,
        CancellationToken cancel = default)
    {
        var body = new JsonObject { ["settings"] = changes.DeepClone() };
        if (!container)
        {
            body["reload"] = reload;
        }
        var r = await SendJsonAsync(HttpMethod.Put, SettingsPath(name, container), body, ChangeTimeout, cancel);
        return r.Map(n => n as JsonObject ?? new JsonObject());
    }

    private static string SettingsPath(string name, bool container) =>
        (container ? "/amql/containers/" : "/v1/models/") + Uri.EscapeDataString(name) + "/settings";

    private static string ExplorePath(string name, bool container) =>
        (container ? "/amql/containers/" : "/amql/models/") + Uri.EscapeDataString(name) + "/explore";

    // A request already built (a body that is not JSON), answered as SendJsonAsync answers.
    private async Task<ApiResult<JsonObject>> SendRawAsync(HttpRequestMessage request, TimeSpan timeout, CancellationToken cancel)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        cts.CancelAfter(timeout);
        try
        {
            using var response = await _http.SendAsync(request, cts.Token);
            string text = await response.Content.ReadAsStringAsync(cts.Token);
            JsonNode? node = null;
            try
            {
                node = text.Length > 0 ? JsonNode.Parse(text) : null;
            }
            catch (System.Text.Json.JsonException)
            {
            }
            int status = (int)response.StatusCode;
            if (response.IsSuccessStatusCode)
            {
                return new ApiResult<JsonObject>(node as JsonObject ?? new JsonObject(), status, null, null, false);
            }
            var error = (node as JsonObject)?["error"];
            string? message = Str(error, "message");
            bool missing = status is 404 or 405 && message is null;
            return new ApiResult<JsonObject>(null, status, message ?? $"HTTP {status} {response.ReasonPhrase}", Str(error, "code"), missing);
        }
        catch (OperationCanceledException) when (!cancel.IsCancellationRequested)
        {
            return new ApiResult<JsonObject>(null, 0, $"the server did not answer within {timeout.TotalMinutes:0} minutes", null, false);
        }
        catch (HttpRequestException e)
        {
            return new ApiResult<JsonObject>(null, 0, $"the server did not answer: {e.Message}", null, false);
        }
    }
}
