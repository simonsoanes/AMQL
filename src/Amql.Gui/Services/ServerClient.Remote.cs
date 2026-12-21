using System.IO;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

// What managing a server on another machine needs beyond the cluster routes (docs/server.md, "The model store" and
// "The host"): the machine itself (GET /amql/system), the containers in its store and their upload, and the models
// with what they serve. Each call answers with an ApiResult carrying the server's own words, as the cluster calls do.
public sealed partial class ServerClient
{
    private static readonly TimeSpan PieceTimeout = TimeSpan.FromMinutes(10);

    public string BaseUrl => _baseUrl;

    /// <summary><c>GET /amql/system</c>: the host's CPU, memory, GPUs and the store's disk.</summary>
    public async Task<ApiResult<HostSystem>> GetSystemAsync(CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, "/amql/system", null, ReadTimeout, cancel);
        return r.Map(RemoteJson.System);
    }

    /// <summary><c>GET /v1/models</c> with each model's capabilities beside its state.</summary>
    public async Task<ApiResult<IReadOnlyList<RemoteModel>>> GetRemoteModelsAsync(CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, "/v1/models", null, ReadTimeout, cancel);
        return r.Map(n => (IReadOnlyList<RemoteModel>)((n as JsonObject)?["data"] as JsonArray ?? []).OfType<JsonObject>()
            .Select(m => new RemoteModel(ClusterJson.Model(m),
                (ClusterJson.Get(m, "capabilities") as JsonArray ?? []).Select(c => c?.GetValue<string>() ?? "").Where(c => c.Length > 0).ToList()))
            .ToList());
    }

    /// <summary><c>DELETE /v1/models/{id}</c>: the model leaves the server (its container stays on disk).</summary>
    public async Task<ApiResult<bool>> RemoveModelAsync(string model, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Delete, ModelPath(model), null, ChangeTimeout, cancel);
        return r.Map(_ => true);
    }

    /// <summary><c>GET /amql/containers</c>: the store's containers (with the models that serve each) and uploads in progress.</summary>
    public async Task<ApiResult<StoreListing>> GetStoreAsync(CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, "/amql/containers", null, ReadTimeout, cancel);
        return r.Map(RemoteJson.Store);
    }

    /// <summary><c>DELETE /amql/containers/{name}</c>.</summary>
    public async Task<ApiResult<bool>> DeleteContainerAsync(string name, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Delete, ContainerPath(name), null, ChangeTimeout, cancel);
        return r.Map(_ => true);
    }

    /// <summary><c>POST /amql/containers/{name}/upload</c>: begins an upload (or resumes the same one) and answers what
    /// each file already holds.</summary>
    /// <param name="update">An update of the container the store holds under that name: each file it also has is
    /// marked <see cref="UploadFile.Base"/>, to be sent as the blocks that differ (<see cref="SeedFileAsync"/>).</param>
    public async Task<ApiResult<UploadState>> BeginUploadAsync(string name, IEnumerable<(string Path, long Bytes)> files, bool replace,
        CancellationToken cancel = default, bool update = false)
    {
        var body = new JsonObject
        {
            ["files"] = new JsonArray(files.Select(f => (JsonNode?)new JsonObject { ["path"] = f.Path, ["bytes"] = f.Bytes }).ToArray()),
            ["replace"] = replace,
        };
        if (update)
        {
            body["update"] = true;
        }
        var r = await SendJsonAsync(HttpMethod.Post, ContainerPath(name) + "/upload", body, ProbeTimeout, cancel);
        return r.Map(RemoteJson.Upload);
    }

    /// <summary><c>PUT /amql/containers/{name}/files?path=&amp;offset=</c>: <paramref name="length"/> bytes of a file from
    /// <paramref name="offset"/> on; answers how many bytes the file then holds.</summary>
    /// <param name="patch">Writes over a seeded file's bytes at <paramref name="offset"/> instead of cutting the file there.</param>
    public async Task<ApiResult<long>> PutPieceAsync(string name, string path, long offset, Stream content, long length,
        CancellationToken cancel = default, bool patch = false)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        cts.CancelAfter(PieceTimeout);
        try
        {
            using var request = Request(HttpMethod.Put,
                $"{ContainerPath(name)}/files?path={Uri.EscapeDataString(path)}&offset={offset}" + (patch ? "&patch=1" : ""));
            var body = new StreamContent(content, 8 << 20);   // large sends: a fast link is not fed 1 MiB at a time
            body.Headers.ContentType = new MediaTypeHeaderValue("application/octet-stream");
            body.Headers.ContentLength = length;
            request.Content = body;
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
            if (response.IsSuccessStatusCode && node is JsonObject o && ClusterJson.Long(o, "received") is { } received)
            {
                return new ApiResult<long>(received, (int)response.StatusCode, null, null, false);
            }
            var error = (node as JsonObject)?["error"];
            string message = (error as JsonObject)?["message"]?.GetValue<string>() ?? $"HTTP {(int)response.StatusCode} {response.ReasonPhrase}";
            return new ApiResult<long>(0, (int)response.StatusCode, message, (error as JsonObject)?["code"]?.GetValue<string>(),
                (int)response.StatusCode is 404 or 405 && error is null);
        }
        catch (OperationCanceledException) when (!cancel.IsCancellationRequested)
        {
            return new ApiResult<long>(0, 0, $"the server did not take the piece within {PieceTimeout.TotalMinutes:0} minutes", null, false);
        }
        catch (HttpRequestException e)
        {
            return new ApiResult<long>(0, 0, $"the server did not answer: {e.Message}", null, false);
        }
    }

    /// <summary><c>POST /amql/containers/{name}/commit</c>: the server checks every file's size and SHA-256 and moves the
    /// container into its store (no time limit: it reads every byte back).</summary>
    /// <param name="update">Replaces the container even while models are served from it: the server holds their requests,
    /// unloads them, swaps the files and loads them again (putting the old files back if the new ones do not load).</param>
    public async Task<ApiResult<StoredContainer>> CommitUploadAsync(string name, IEnumerable<(string Path, string Sha256)> files, bool replace,
        CancellationToken cancel = default, bool update = false)
    {
        var body = new JsonObject
        {
            ["files"] = new JsonArray(files.Select(f => (JsonNode?)new JsonObject { ["path"] = f.Path, ["sha256"] = f.Sha256 }).ToArray()),
            ["replace"] = replace,
        };
        if (update)
        {
            body["update"] = true;
        }
        var r = await SendJsonAsync(HttpMethod.Post, ContainerPath(name) + "/commit", body, null, cancel);
        return r.Map(n => RemoteJson.Container(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>POST /amql/containers/{name}/files/base?path=</c>: the server seeds an update's file from the same file
    /// of the container it holds and answers each block's SHA-256 (no time limit: it copies and reads the file).</summary>
    public async Task<ApiResult<BaseBlocks>> SeedFileAsync(string name, string path, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, $"{ContainerPath(name)}/files/base?path={Uri.EscapeDataString(path)}", new JsonObject(), null, cancel);
        return r.Map(n =>
        {
            var o = n as JsonObject ?? new JsonObject();
            return new BaseBlocks(ClusterJson.Bool(o, "seeded") == true, ClusterJson.Long(o, "block_bytes") ?? 0,
                (ClusterJson.Get(o, "blocks") as JsonArray ?? []).Select(b => b?.GetValue<string>() ?? "").ToList());
        });
    }

    /// <summary><c>DELETE /amql/containers/{name}/upload</c>: drops an upload in progress.</summary>
    public async Task<ApiResult<bool>> AbortUploadAsync(string name, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Delete, ContainerPath(name) + "/upload", null, ReadTimeout, cancel);
        return r.Map(_ => true);
    }

    private static string ContainerPath(string name) => "/amql/containers/" + Uri.EscapeDataString(name);
}

/// <summary>A model as a remote server lists it: its state (and cluster) and what it serves.</summary>
public sealed record RemoteModel(ServerModelInfo Info, IReadOnlyList<string> Capabilities)
{
    public string Id => Info.Id;
    public bool IsChat => Capabilities.Contains("chat");
    public bool IsMicromodel => Capabilities.Contains("micromodel");
}

/// <summary>One GPU on a remote host (nvidia-smi's view there).</summary>
public sealed record HostGpu(int Index, string Name, long? TotalBytes, long? UsedBytes, int? UtilisationPercent, int? TemperatureC,
    double? PowerWatts, bool Unified);

/// <summary>A server's machine as <c>GET /amql/system</c> reports it.</summary>
public sealed record HostSystem(string Host, string Os, int Processors, double? CpuPercent, long? MemoryTotalBytes, long? MemoryAvailableBytes,
    IReadOnlyList<HostGpu> Gpus, int? ProcessId, long? ProcessWorkingSetBytes, double? ProcessCpuSeconds, long? ProcessGpuBytes,
    string? StorePath, long? StoreFreeBytes, long? UptimeSeconds);

public sealed record StoredContainer(string Name, string Path, long Bytes, int Files, IReadOnlyList<string> Models)
{
    /// <summary>"micromodel" for a micromodel's container, null for a model of weights.</summary>
    public string? Kind { get; init; }

    public bool IsMicromodel => Kind == "micromodel";

    /// <summary>After an update: the models the server loaded again on the new files.</summary>
    public IReadOnlyList<string> Reloaded { get; init; } = [];

    /// <summary>After an update that reloaded or swapped models: the longest their requests were held.</summary>
    public double? OutageMs { get; init; }

    /// <summary>After an update: the models whose weights were replaced in place while they served.</summary>
    public IReadOnlyList<SwappedModel> Swapped { get; init; } = [];
}

/// <summary>A model whose weights an update replaced in place: <c>staged</c> (built beside, then copied over) or
/// <c>overwritten</c>; how long the device was held.</summary>
public sealed record SwappedModel(string Model, string Mode, double HeldMs, double BuiltMs);

/// <summary>An update's file as the server seeded it from its current container: each block's SHA-256.</summary>
public sealed record BaseBlocks(bool Seeded, long BlockBytes, IReadOnlyList<string> Blocks);

public sealed record IncomingUpload(string Name, long Bytes, long Received);

public sealed record StoreListing(string Store, long? FreeBytes, IReadOnlyList<StoredContainer> Containers, IReadOnlyList<IncomingUpload> Incoming);

public sealed record UploadFile(string Path, long Bytes, long Received)
{
    /// <summary>An update: the store's current container has this file, so it can be sent as differing blocks.</summary>
    public bool Base { get; init; }
}

public sealed record UploadState(string Name, long Bytes, long Received, IReadOnlyList<UploadFile> Files);

/// <summary>The remote-management answers as records.</summary>
public static class RemoteJson
{
    private static string S(JsonObject o, string name) => ServerClient.Str(o, name) ?? "";

    public static HostSystem System(JsonNode? n)
    {
        var o = n as JsonObject ?? new JsonObject();
        var memory = ClusterJson.Get(o, "memory") as JsonObject ?? new JsonObject();
        var process = ClusterJson.Get(o, "process") as JsonObject ?? new JsonObject();
        var store = ClusterJson.Get(o, "store") as JsonObject;
        var gpus = ClusterJson.Objects(o, "gpus").Select(g => new HostGpu(
            (int)(ClusterJson.Long(g, "index") ?? 0), S(g, "name"),
            ClusterJson.Long(g, "memory_total_bytes"), ClusterJson.Long(g, "memory_used_bytes"),
            ClusterJson.Long(g, "utilization_percent") is { } u ? (int)u : null,
            ClusterJson.Long(g, "temperature_c") is { } t ? (int)t : null,
            ClusterJson.Double(g, "power_watts"), ClusterJson.Bool(g, "unified") == true)).ToList();
        return new HostSystem(S(o, "host"), S(o, "os"), (int)(ClusterJson.Long(o, "processors") ?? 0), ClusterJson.Double(o, "cpu_percent"),
            ClusterJson.Long(memory, "total_bytes"), ClusterJson.Long(memory, "available_bytes"), gpus,
            ClusterJson.Long(process, "pid") is { } pid ? (int)pid : null, ClusterJson.Long(process, "working_set_bytes"),
            ClusterJson.Double(process, "cpu_seconds"), ClusterJson.Long(process, "gpu_bytes"),
            store is null ? null : ServerClient.Str(store, "path"), store is null ? null : ClusterJson.Long(store, "free_bytes"),
            ClusterJson.Long(o, "uptime_seconds"));
    }

    public static StoredContainer Container(JsonObject c) => new(S(c, "name"), S(c, "path"), ClusterJson.Long(c, "bytes") ?? 0,
        (int)(ClusterJson.Long(c, "files") ?? 0),
        (ClusterJson.Get(c, "models") as JsonArray ?? []).Select(m => m?.GetValue<string>() ?? "").Where(m => m.Length > 0).ToList())
    {
        Kind = ClusterJson.Get(c, "kind") is JsonValue k && k.TryGetValue(out string? kind) ? kind : null,
        Reloaded = (ClusterJson.Get(c, "reloaded") as JsonArray ?? []).Select(m => m?.GetValue<string>() ?? "").Where(m => m.Length > 0).ToList(),
        OutageMs = ClusterJson.Double(c, "outage_ms"),
        Swapped = ClusterJson.Objects(c, "swapped").Select(w => new SwappedModel(S(w, "model"), S(w, "mode"),
            ClusterJson.Double(w, "held_ms") ?? 0, ClusterJson.Double(w, "built_ms") ?? 0)).ToList(),
    };

    public static StoreListing Store(JsonNode? n)
    {
        var o = n as JsonObject ?? new JsonObject();
        return new StoreListing(S(o, "store"), ClusterJson.Long(o, "free_bytes"),
            ClusterJson.Objects(o, "data").Select(Container).ToList(),
            ClusterJson.Objects(o, "incoming").Select(i => new IncomingUpload(S(i, "name"), ClusterJson.Long(i, "bytes") ?? 0,
                ClusterJson.Long(i, "received") ?? 0)).ToList());
    }

    public static UploadState Upload(JsonNode? n)
    {
        var o = n as JsonObject ?? new JsonObject();
        return new UploadState(S(o, "name"), ClusterJson.Long(o, "bytes") ?? 0, ClusterJson.Long(o, "received") ?? 0,
            ClusterJson.Objects(o, "files").Select(f => new UploadFile(S(f, "path"), ClusterJson.Long(f, "bytes") ?? 0,
                ClusterJson.Long(f, "received") ?? 0) { Base = ClusterJson.Bool(f, "base") == true }).ToList());
    }
}
