using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

// A training run on a remote server (docs/remote-training.md, "Server: /amql/training"): the server launches and
// supervises amql-cli train; Studio uploads the data, starts, pauses, resumes and stops the run, follows its log and
// output, and fetches its result files. Each call answers with an ApiResult carrying the server's own words.
public sealed partial class ServerClient
{
    private static readonly TimeSpan FileTimeout = TimeSpan.FromHours(6);

    // The server asks the Hub before it answers a dataset route.
    private static readonly TimeSpan DatasetTimeout = TimeSpan.FromMinutes(2);

    /// <summary><c>GET /amql/training</c>: whether the server trains (<c>--train-runs</c>), its amql-cli and its runs.</summary>
    public async Task<ApiResult<TrainingServer>> GetTrainingAsync(CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, "/amql/training", null, ReadTimeout, cancel);
        return r.Map(n =>
        {
            var o = n as JsonObject ?? new JsonObject();
            return new TrainingServer(ClusterJson.Bool(o, "enabled") ?? true, Str(o, "cli"),
                ClusterJson.Objects(o, "runs").Select(TrainingJson.Run).ToList());
        });
    }

    /// <summary><c>PUT /amql/training/runs/{name}/data/{data|eval}?index=N&amp;ext=</c>: the file's bytes; answers what the
    /// server stored. The server passes the data files to the trainer in index order.</summary>
    public async Task<ApiResult<StoredData>> PutTrainingDataAsync(string run, string kind, string file, CancellationToken cancel = default, int index = 0)
    {
        string ext = Path.GetExtension(file).TrimStart('.').ToLowerInvariant() switch { "txt" or "md" => "txt", "parquet" => "parquet", _ => "jsonl" };
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        cts.CancelAfter(FileTimeout);
        try
        {
            await using var stream = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1 << 20, useAsync: true);
            using var request = Request(HttpMethod.Put, $"{RunPath(run)}/data/{kind}?index={index}&ext={ext}");
            var body = new StreamContent(stream, 4 << 20);
            body.Headers.ContentType = new MediaTypeHeaderValue("application/octet-stream");
            body.Headers.ContentLength = stream.Length;
            request.Content = body;
            using var response = await _http.SendAsync(request, cts.Token);
            string text = await response.Content.ReadAsStringAsync(cts.Token);
            var result = TrainingJson.Answer(response, text);
            return result.Map(n =>
            {
                var o = n as JsonObject ?? new JsonObject();
                return new StoredData(ClusterJson.Long(o, "bytes") ?? 0, Str(o, "sha256") ?? "");
            });
        }
        catch (OperationCanceledException) when (!cancel.IsCancellationRequested)
        {
            return new ApiResult<StoredData>(null, 0, $"the server did not take the file within {FileTimeout.TotalHours:0} hours", null, false);
        }
        catch (HttpRequestException e)
        {
            return new ApiResult<StoredData>(null, 0, $"the server did not answer: {e.Message}", null, false);
        }
        catch (IOException e)
        {
            return new ApiResult<StoredData>(null, 0, $"{file} could not be read: {e.Message}", null, false);
        }
    }

    /// <summary><c>PUT /amql/training/runs/{name}/dataset/{data|eval}?index=N</c>: a Hugging Face dataset in place of a data
    /// file. Nothing is uploaded: the server looks the dataset up with its own token, keeps its files pinned to the commit
    /// it found, and the trainer streams them from the Hub, so the data takes no disk on the server.</summary>
    public async Task<ApiResult<StoredDataset>> PutTrainingDatasetAsync(string run, string kind, string dataset, CancellationToken cancel = default, int index = 0,
        string? hfToken = null)
    {
        var r = await SendJsonAsync(HttpMethod.Put, $"{RunPath(run)}/dataset/{kind}?index={index}", DatasetBody(dataset, hfToken), DatasetTimeout, cancel);
        return r.Map(n => StoredDataset.From(n, dataset));
    }

    /// <summary>A dataset route's body: the dataset, and the Hugging Face token to read it with when one is sent.</summary>
    internal static JsonObject DatasetBody(string dataset, string? hfToken)
    {
        var body = new JsonObject { ["dataset"] = dataset };
        if (hfToken is { Length: > 0 })
        {
            body["hfToken"] = hfToken;
        }
        return body;
    }

    /// <summary><c>PUT /amql/training/runs/{name}/persona/{path}</c>: one file of the persona spec's folder (the spec, its
    /// vectors, artefacts and prompts), at its path relative to the spec; the server passes <c>--persona</c> for the spec.</summary>
    public Task<ApiResult<StoredData>> PutTrainingPersonaFileAsync(string run, string relative, string file, CancellationToken cancel = default) =>
        PutFileAsync($"{RunPath(run)}/persona/{string.Join('/', relative.Split('/').Select(Uri.EscapeDataString))}", file, cancel);

    /// <summary>PUTs a file's bytes to <paramref name="path"/>; answers what the server stored.</summary>
    internal async Task<ApiResult<StoredData>> PutFileAsync(string path, string file, CancellationToken cancel)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        cts.CancelAfter(FileTimeout);
        try
        {
            await using var stream = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1 << 20, useAsync: true);
            using var request = Request(HttpMethod.Put, path);
            var body = new StreamContent(stream, 4 << 20);
            body.Headers.ContentType = new MediaTypeHeaderValue("application/octet-stream");
            body.Headers.ContentLength = stream.Length;
            request.Content = body;
            using var response = await _http.SendAsync(request, cts.Token);
            string text = await response.Content.ReadAsStringAsync(cts.Token);
            return TrainingJson.Answer(response, text).Map(n =>
            {
                var o = n as JsonObject ?? new JsonObject();
                return new StoredData(ClusterJson.Long(o, "bytes") ?? 0, Str(o, "sha256") ?? "");
            });
        }
        catch (OperationCanceledException) when (!cancel.IsCancellationRequested)
        {
            return new ApiResult<StoredData>(null, 0, $"the server did not take the file within {FileTimeout.TotalHours:0} hours", null, false);
        }
        catch (HttpRequestException e)
        {
            return new ApiResult<StoredData>(null, 0, $"the server did not answer: {e.Message}", null, false);
        }
        catch (IOException e)
        {
            return new ApiResult<StoredData>(null, 0, $"{file} could not be read: {e.Message}", null, false);
        }
    }

    /// <summary><c>POST /amql/training/runs/{name}</c>: starts a run of the store's <paramref name="container"/>.</summary>
    /// <param name="over">A model the server has loaded, trained in the server from the weights it serves in place of
    /// <paramref name="container"/> (docs/remote-training.md, "Training the loaded model"); <paramref name="apply"/> is
    /// then <c>memory</c> (the result goes into it when the run finishes) or <c>none</c>.</param>
    public async Task<ApiResult<RemoteTrainingRun>> StartTrainingAsync(string run, string container, IEnumerable<string> arguments,
        JsonObject? tp, CancellationToken cancel = default, bool persona = false, JsonObject? dp = null, string? hfToken = null,
        string? over = null, string apply = "memory", JsonObject? validate = null)
    {
        var body = StartTrainingBody(container, arguments, tp, persona, dp, hfToken, over, apply, validate);
        var r = await SendJsonAsync(HttpMethod.Post, RunPath(run), body, ProbeTimeout, cancel);
        return r.Map(n => TrainingJson.Run(n as JsonObject ?? new JsonObject()));
    }

    /// <summary>The body of <c>POST /amql/training/runs/{name}</c>, as <see cref="StartTrainingAsync"/> sends it (a pipeline
    /// orchestrated from a server hands it over to send later).</summary>
    public static JsonObject StartTrainingBody(string container, IEnumerable<string> arguments, JsonObject? tp, bool persona = false,
        JsonObject? dp = null, string? hfToken = null, string? over = null, string apply = "memory", JsonObject? validate = null)
    {
        var body = new JsonObject
        {
            ["arguments"] = new JsonArray(arguments.Select(a => (JsonNode?)a).ToArray()),
        };
        if (validate is not null)
        {
            body["validate"] = validate.DeepClone();    // the validation classifier's server and key (the key: the child's environment only)
        }
        if (over is not null)
        {
            body["over"] = over;
            body["apply"] = apply;
        }
        else
        {
            body["container"] = container;
        }
        if (hfToken is { Length: > 0 })
        {
            body["hfToken"] = hfToken;   // the run's child reads its datasets with it (its environment only)
        }
        if (persona)
        {
            body["persona"] = true;     // run with the persona spec sent under persona/ (none is taken otherwise)
        }
        if (tp is not null)
        {
            body["tp"] = tp.DeepClone();
        }
        if (dp is not null)
        {
            body["dp"] = dp.DeepClone();    // copies of the model (data-parallel) in place of one model spread
        }
        return body;
    }

    /// <summary><c>POST …/resume</c>: continues the run from its latest checkpoint on the server.</summary>
    public async Task<ApiResult<RemoteTrainingRun>> ResumeTrainingAsync(string run, JsonObject? tp, CancellationToken cancel = default, JsonObject? dp = null,
        string? hfToken = null)
    {
        var body = new JsonObject();
        if (hfToken is { Length: > 0 })
        {
            body["hfToken"] = hfToken;
        }
        if (tp is not null)
        {
            body["tp"] = tp.DeepClone();
        }
        if (dp is not null)
        {
            body["dp"] = dp.DeepClone();
        }
        var r = await SendJsonAsync(HttpMethod.Post, RunPath(run) + "/resume", body, ProbeTimeout, cancel);
        return r.Map(n => TrainingJson.Run(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>POST /amql/containers/{name}/fold</c> with <c>"trained": true</c>: the weights <paramref name="model"/>
    /// was trained to in the server and serves unsaved, written as a staged update of its container <paramref name="container"/>
    /// (commit it with <see cref="CommitUploadAsync"/> and <c>update</c>). No time limit: the server writes the container.</summary>
    public async Task<ApiResult<TrainingBake>> FoldTrainedAsync(string container, string model, CancellationToken cancel = default)
    {
        var body = new JsonObject { ["model"] = model, ["trained"] = true };
        var r = await SendJsonAsync(HttpMethod.Post, "/amql/containers/" + Uri.EscapeDataString(container) + "/fold", body, null, cancel);
        return r.Map(n => TrainingJson.Bake(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>POST …/bake</c>: the run's weights into the store: with <paramref name="as"/> null an update of the
    /// container trained, staged (commit it with <see cref="CommitUploadAsync"/> and <c>update</c>), else a new container
    /// of that name. No time limit: the server copies the container.</summary>
    public async Task<ApiResult<TrainingBake>> BakeTrainingAsync(string run, string? container, string? @as, bool best, CancellationToken cancel = default)
    {
        var body = new JsonObject { ["best"] = best };
        if (container is not null) body["container"] = container;
        if (@as is not null) body["as"] = @as;
        var r = await SendJsonAsync(HttpMethod.Post, RunPath(run) + "/bake", body, null, cancel);
        return r.Map(n => TrainingJson.Bake(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>POST …/pause</c>: the trainer stops at the end of its step and saves.</summary>
    public async Task<ApiResult<bool>> PauseTrainingAsync(string run, CancellationToken cancel = default) =>
        (await SendJsonAsync(HttpMethod.Post, RunPath(run) + "/pause", new JsonObject(), ProbeTimeout, cancel)).Map(_ => true);

    /// <summary><c>POST …/stop</c>: ends the process at once, without saving.</summary>
    public async Task<ApiResult<bool>> StopTrainingAsync(string run, CancellationToken cancel = default) =>
        (await SendJsonAsync(HttpMethod.Post, RunPath(run) + "/stop", new JsonObject(), ProbeTimeout, cancel)).Map(_ => true);

    /// <summary><c>GET /amql/training/runs/{name}</c>.</summary>
    public async Task<ApiResult<RemoteTrainingRun>> GetTrainingRunAsync(string run, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, RunPath(run), null, ProbeTimeout, cancel);
        return r.Map(n => TrainingJson.Run(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>DELETE /amql/training/runs/{name}</c>: removes a run that is not going from the server.</summary>
    public async Task<ApiResult<bool>> DeleteTrainingRunAsync(string run, CancellationToken cancel = default) =>
        (await SendJsonAsync(HttpMethod.Delete, RunPath(run), null, ChangeTimeout, cancel)).Map(_ => true);

    /// <summary><c>GET …/output?from=N</c>: the process's output lines from line N, and the number to ask from next.</summary>
    public Task<ApiResult<TrainingOutput>> GetTrainingOutputAsync(string run, long from, CancellationToken cancel = default) =>
        GetRunOutputAsync(RunPath(run), from, cancel);

    /// <summary><c>GET {runPath}/output?from=N</c>, as <see cref="GetTrainingOutputAsync"/>.</summary>
    internal async Task<ApiResult<TrainingOutput>> GetRunOutputAsync(string runPath, long from, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, $"{runPath}/output?from={from}", null, ProbeTimeout, cancel);
        return r.Map(n =>
        {
            var o = n as JsonObject ?? new JsonObject();
            var lines = (ClusterJson.Get(o, "lines") as JsonArray ?? []).Select(l => l?.GetValue<string>() ?? "").ToList();
            return new TrainingOutput(ClusterJson.Long(o, "next") ?? from + lines.Count, lines);
        });
    }

    /// <summary><c>GET …/log?from=N</c>: the bytes of <c>train.log.jsonl</c> from byte N, and the file's whole length.</summary>
    public Task<ApiResult<TrainingLogPiece>> GetTrainingLogAsync(string run, long from, CancellationToken cancel = default) =>
        GetRunLogAsync(RunPath(run), from, cancel);

    /// <summary><c>GET {runPath}/log?from=N</c>, as <see cref="GetTrainingLogAsync"/>.</summary>
    internal async Task<ApiResult<TrainingLogPiece>> GetRunLogAsync(string runPath, long from, CancellationToken cancel = default)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        cts.CancelAfter(ProbeTimeout);
        try
        {
            using var request = Request(HttpMethod.Get, $"{runPath}/log?from={from}");
            using var response = await _http.SendAsync(request, cts.Token);
            byte[] bytes = await response.Content.ReadAsByteArrayAsync(cts.Token);
            if (!response.IsSuccessStatusCode)
            {
                return TrainingJson.Answer(response, System.Text.Encoding.UTF8.GetString(bytes)).Map(_ => new TrainingLogPiece([], 0));
            }
            long length = response.Headers.TryGetValues("X-Log-Length", out var values) &&
                          long.TryParse(values.FirstOrDefault(), out long l) ? l : from + bytes.Length;
            return new ApiResult<TrainingLogPiece>(new TrainingLogPiece(bytes, length), (int)response.StatusCode, null, null, false);
        }
        catch (OperationCanceledException) when (!cancel.IsCancellationRequested)
        {
            return new ApiResult<TrainingLogPiece>(null, 0, $"the server did not answer within {ProbeTimeout.TotalSeconds:0} s", null, false);
        }
        catch (HttpRequestException e)
        {
            return new ApiResult<TrainingLogPiece>(null, 0, $"the server did not answer: {e.Message}", null, false);
        }
    }

    /// <summary><c>GET …/files</c>: the run's result files (never the optimiser's moments).</summary>
    public Task<ApiResult<IReadOnlyList<RemoteRunFile>>> GetTrainingFilesAsync(string run, CancellationToken cancel = default) =>
        GetRunFilesAsync(RunPath(run), cancel);

    /// <summary><c>GET {runPath}/files</c>, as <see cref="GetTrainingFilesAsync"/>.</summary>
    internal async Task<ApiResult<IReadOnlyList<RemoteRunFile>>> GetRunFilesAsync(string runPath, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, runPath + "/files", null, ProbeTimeout, cancel);
        return r.Map(n =>
        {
            var items = n as JsonArray ?? (n is JsonObject o ? ClusterJson.Get(o, "files") as JsonArray ?? ClusterJson.Get(o, "data") as JsonArray : null) ?? [];
            return (IReadOnlyList<RemoteRunFile>)items.OfType<JsonObject>()
                .Select(f => new RemoteRunFile(Str(f, "path") ?? "", ClusterJson.Long(f, "bytes") ?? 0))
                .Where(f => f.Path.Length > 0).ToList();
        });
    }

    /// <summary>
    /// <c>GET …/files/{path}</c> into <paramref name="localFile"/>, continuing from the bytes it already holds
    /// (<c>Range</c>); a server that answers the whole file instead has it written from the start. Answers the
    /// file's length when done.
    /// </summary>
    public Task<ApiResult<long>> DownloadTrainingFileAsync(string run, string path, string localFile, CancellationToken cancel = default) =>
        DownloadRunFileAsync(RunPath(run), path, localFile, cancel);

    /// <summary><c>GET {runPath}/files/{path}</c> into <paramref name="localFile"/>, as <see cref="DownloadTrainingFileAsync"/>.</summary>
    internal async Task<ApiResult<long>> DownloadRunFileAsync(string runPath, string path, string localFile, CancellationToken cancel = default)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        cts.CancelAfter(FileTimeout);
        try
        {
            long have = File.Exists(localFile) ? new FileInfo(localFile).Length : 0;
            string encoded = string.Join('/', path.Replace('\\', '/').Split('/').Select(Uri.EscapeDataString));
            using var request = Request(HttpMethod.Get, $"{runPath}/files/{encoded}");
            if (have > 0)
            {
                request.Headers.Range = new RangeHeaderValue(have, null);
            }
            using var response = await _http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cts.Token);
            if (response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable && have > 0)
            {
                return new ApiResult<long>(have, 416, null, null, false);      // it holds the whole file already
            }
            if (!response.IsSuccessStatusCode)
            {
                string text = await response.Content.ReadAsStringAsync(cts.Token);
                return TrainingJson.Answer(response, text).Map(_ => 0L);
            }
            bool partial = response.StatusCode == HttpStatusCode.PartialContent;
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(localFile))!);
            await using (var source = await response.Content.ReadAsStreamAsync(cts.Token))
            await using (var target = new FileStream(localFile, partial ? FileMode.Append : FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20, useAsync: true))
            {
                await source.CopyToAsync(target, 4 << 20, cts.Token);
            }
            return new ApiResult<long>(new FileInfo(localFile).Length, (int)response.StatusCode, null, null, false);
        }
        catch (OperationCanceledException) when (!cancel.IsCancellationRequested)
        {
            return new ApiResult<long>(0, 0, $"the file did not arrive within {FileTimeout.TotalHours:0} hours", null, false);
        }
        catch (HttpRequestException e)
        {
            return new ApiResult<long>(0, 0, $"the server did not answer: {e.Message}", null, false);
        }
        catch (IOException e)
        {
            return new ApiResult<long>(0, 0, $"{localFile} could not be written: {e.Message}", null, false);
        }
    }

    private static string RunPath(string run) => "/amql/training/runs/" + Uri.EscapeDataString(run);
}

/// <summary>What <c>GET /amql/training</c> says.</summary>
public sealed record TrainingServer(bool Enabled, string? Cli, IReadOnlyList<RemoteTrainingRun> Runs);

/// <summary>A data file as the server stored it.</summary>
public sealed record StoredData(long Bytes, string Sha256);

/// <summary>A dataset a server will stream for a run: its name, the commit its files are pinned to, how many and how large.</summary>
public sealed record StoredDataset(string Dataset, string Commit, int Files, long Bytes)
{
    internal static StoredDataset From(JsonNode? n, string dataset)
    {
        var o = n as JsonObject ?? new JsonObject();
        return new StoredDataset((string?)o["dataset"] ?? dataset, (string?)o["commit"] ?? "", (int)(ClusterJson.Long(o, "files") ?? 0), ClusterJson.Long(o, "bytes") ?? 0);
    }
}

/// <summary>A run as the server reports it (RunInfo).</summary>
/// <param name="State">starting, running, pausing, paused, finished, failed, stopped or interrupted.</param>
public sealed record RemoteTrainingRun(string Name, string State, string? Container, int Step, int TotalSteps, int? CheckpointStep,
    int? ExitCode, string? Message, DateTimeOffset? Started)
{
    /// <summary>The loaded model a run trains in the server (<c>over</c>); null for a run over a container.</summary>
    public string? Over { get; init; }

    /// <summary>For a run over a loaded model that finished: whether its result went into the model, how
    /// (<c>patched</c>, <c>staged</c>, <c>overwritten</c> or <c>reloaded</c>) and for how long requests or the device
    /// were held, or why not; null before it is known.</summary>
    public TrainingApplied? Applied { get; init; }

    /// <summary>The process is going (or about to): the run is followed until this turns false.</summary>
    public bool Going => State is "starting" or "running" or "pausing";
}

/// <summary>Output lines from a line number on, and the number to ask from next.</summary>
public sealed record TrainingOutput(long Next, IReadOnlyList<string> Lines);

/// <summary>Bytes of a run's log from an offset, and the log's whole length on the server.</summary>
public sealed record TrainingLogPiece(byte[] Bytes, long Length);

/// <summary>One of a run's result files on the server.</summary>
public sealed record RemoteRunFile(string Path, long Bytes);

/// <summary>The training routes' answers as records.</summary>
public static class TrainingJson
{
    public static RemoteTrainingRun Run(JsonObject o) => RunCore(o) with
    {
        Over = ServerClient.Str(o, "over"),
        Applied = o["applied"] is JsonObject a
            ? new TrainingApplied(ClusterJson.Bool(a, "applied") == true, ServerClient.Str(a, "mode"),
                a["held_ms"] is JsonValue h && h.TryGetValue(out double ms) ? ms : null, ServerClient.Str(a, "reason"), ServerClient.Str(a, "code"))
            : null,
    };

    /// <summary>A bake's or fold's answer: the container, whether it is a staged update, and its files with their hashes.</summary>
    public static TrainingBake Bake(JsonObject o)
    {
        var files = (o["files"] as JsonArray ?? []).OfType<JsonObject>()
            .Select(f => (Path: f["path"]?.GetValue<string>() ?? "", Sha256: f["sha256"]?.GetValue<string>() ?? "")).ToList();
        return new TrainingBake(o["name"]?.GetValue<string>() ?? "", o["staged"]?.GetValue<bool>() == true, files);
    }

    private static RemoteTrainingRun RunCore(JsonObject o) => new(
        ServerClient.Str(o, "name") ?? "", ServerClient.Str(o, "state") ?? "", ServerClient.Str(o, "container"),
        (int)(ClusterJson.Long(o, "step") ?? 0), (int)(ClusterJson.Long(o, "totalSteps") ?? 0),
        ClusterJson.Long(o, "checkpointStep") is { } c ? (int)c : null,
        ClusterJson.Long(o, "exitCode") is { } e ? (int)e : null,
        ServerClient.Str(o, "message"),
        ServerClient.Str(o, "started") is { } s && DateTimeOffset.TryParse(s, System.Globalization.CultureInfo.InvariantCulture,
            System.Globalization.DateTimeStyles.RoundtripKind, out var t) ? t : null);

    /// <summary>A response read as the other routes read theirs: the value, or <c>error.message</c> and <c>error.code</c>.</summary>
    internal static ApiResult<JsonNode?> Answer(HttpResponseMessage response, string text)
    {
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
            return new ApiResult<JsonNode?>(node, status, null, null, false);
        }
        var error = (node as JsonObject)?["error"];
        string? message = error is JsonObject eo ? ServerClient.Str(eo, "message") : error is JsonValue v && v.TryGetValue<string>(out var s) ? s : null;
        string? code = error is JsonObject ec ? ServerClient.Str(ec, "code") : null;
        bool missing = status is 404 or 405 && message is null && code is null;
        message ??= missing ? "not found" : $"HTTP {status} {response.ReasonPhrase}";
        return new ApiResult<JsonNode?>(node, status, message, code, missing);
    }
}

/// <summary>What <c>POST /amql/training/runs/{name}/bake</c> wrote: the container's name, whether it is a staged update
/// of it (to commit) or a new container, and its files with their SHA-256.</summary>
public sealed record TrainingBake(string Name, bool Staged, IReadOnlyList<(string Path, string Sha256)> Files);

/// <summary>What became of a run over a loaded model's result (<c>applied.json</c>).</summary>
public sealed record TrainingApplied(bool Applied, string? Mode, double? HeldMs, string? Reason, string? Code);
