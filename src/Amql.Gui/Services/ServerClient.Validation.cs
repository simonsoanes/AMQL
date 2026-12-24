using System.Net.Http;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

// Corpus validation on a remote server (docs/corpus-validation.md, "On a remote server"): the server runs amql-cli
// validate on a container of its store or one of its training runs; Studio sends the files (or names the datasets the
// server streams) and the rules, starts it, follows its log and output, stops it and fetches its report. The classifier's
// key and the Hugging Face token go in the start body and reach the child's environment only. And the Validation card of
// a remote training run: its files and rules sent beside the run's data.
public sealed partial class ServerClient
{
    internal static string ValidationRunPath(string run) => "/amql/validation-runs/" + Uri.EscapeDataString(run);

    /// <summary><c>GET /amql/validation-runs</c>: the server's validation runs.</summary>
    public async Task<ApiResult<IReadOnlyList<RemoteValidationRun>>> GetValidationRunsAsync(CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, "/amql/validation-runs", null, ProbeTimeout, cancel);
        return r.Map(n => (IReadOnlyList<RemoteValidationRun>)ClusterJson.Objects(n as JsonObject ?? new JsonObject(), "data")
            .Select(RemoteValidationRun.From).ToList());
    }

    /// <summary><c>PUT /amql/validation-runs/{name}/data?index=N&amp;ext=E</c>: a file to validate, at place N of the report.</summary>
    public Task<ApiResult<StoredData>> PutValidationDataAsync(string run, int index, string file, string ext, CancellationToken cancel = default) =>
        PutFileAsync($"{ValidationRunPath(run)}/data?index={index}&ext={Uri.EscapeDataString(ext)}", file, cancel);

    /// <summary><c>PUT /amql/validation-runs/{name}/dataset?index=N</c>: a Hugging Face dataset at place N, named, never sent.</summary>
    public async Task<ApiResult<StoredDataset>> PutValidationDatasetAsync(string run, int index, string dataset, string? hfToken, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Put, $"{ValidationRunPath(run)}/dataset?index={index}", DatasetBody(dataset, hfToken), DatasetTimeout, cancel);
        return r.Map(n => StoredDataset.From(n, dataset));
    }

    /// <summary><c>PUT /amql/validation-runs/{name}/rules</c>: the rules that classify the rows.</summary>
    public Task<ApiResult<StoredData>> PutValidationRulesAsync(string run, string rulesFile, CancellationToken cancel = default) =>
        PutFileAsync(ValidationRunPath(run) + "/rules", rulesFile, cancel);

    /// <summary><c>POST /amql/validation-runs/{name}</c> with a start body (<see cref="Amql.Gui.Training.RemoteValidation.StartBody"/>).</summary>
    public async Task<ApiResult<RemoteValidationRun>> StartValidationAsync(string run, JsonObject body, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, ValidationRunPath(run), body, ProbeTimeout, cancel);
        return r.Map(n => RemoteValidationRun.From(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>GET /amql/validation-runs/{name}</c>.</summary>
    public async Task<ApiResult<RemoteValidationRun>> GetValidationRunAsync(string run, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, ValidationRunPath(run), null, ProbeTimeout, cancel);
        return r.Map(n => RemoteValidationRun.From(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>GET …/log?from=N</c>: the bytes of <c>validate.log.jsonl</c> from byte N.</summary>
    public Task<ApiResult<TrainingLogPiece>> GetValidationLogAsync(string run, long from, CancellationToken cancel = default) =>
        GetRunLogAsync(ValidationRunPath(run), from, cancel);

    /// <summary><c>GET …/output?from=N</c>: the process's output lines.</summary>
    public Task<ApiResult<TrainingOutput>> GetValidationOutputAsync(string run, long from, CancellationToken cancel = default) =>
        GetRunOutputAsync(ValidationRunPath(run), from, cancel);

    /// <summary><c>GET …/files</c>: report.json, rows.jsonl, validate.log.jsonl and set.json, as far as they are written.</summary>
    public Task<ApiResult<IReadOnlyList<RemoteRunFile>>> GetValidationFilesAsync(string run, CancellationToken cancel = default) =>
        GetRunFilesAsync(ValidationRunPath(run), cancel);

    /// <summary><c>GET …/files/{path}</c> into <paramref name="localFile"/>, continuing what it holds (<c>Range</c>).</summary>
    public Task<ApiResult<long>> DownloadValidationFileAsync(string run, string path, string localFile, CancellationToken cancel = default) =>
        DownloadRunFileAsync(ValidationRunPath(run), path, localFile, cancel);

    /// <summary><c>POST …/stop</c>: it stops after the batch in hand and reports the rows it scored.</summary>
    public async Task<ApiResult<bool>> StopValidationAsync(string run, CancellationToken cancel = default) =>
        (await SendJsonAsync(HttpMethod.Post, ValidationRunPath(run) + "/stop", new JsonObject(), ProbeTimeout, cancel)).Map(_ => true);

    /// <summary><c>DELETE /amql/validation-runs/{name}</c>: removes a run that is not going.</summary>
    public async Task<ApiResult<bool>> DeleteValidationRunAsync(string run, CancellationToken cancel = default) =>
        (await SendJsonAsync(HttpMethod.Delete, ValidationRunPath(run), null, ChangeTimeout, cancel)).Map(_ => true);

    // ── the Validation card of a remote training run ────────────────────────

    /// <summary><c>PUT /amql/training/runs/{name}/data/validate?index=N&amp;ext=E</c>: a file the run validates on.</summary>
    public Task<ApiResult<StoredData>> PutTrainingValidateDataAsync(string run, int index, string file, string ext, CancellationToken cancel = default) =>
        PutFileAsync($"{RunPath(run)}/data/validate?index={index}&ext={Uri.EscapeDataString(ext)}", file, cancel);

    /// <summary><c>PUT /amql/training/runs/{name}/dataset/validate?index=N</c>: a dataset the run validates on, streamed by the server.</summary>
    public Task<ApiResult<StoredDataset>> PutTrainingValidateDatasetAsync(string run, int index, string dataset, string? hfToken, CancellationToken cancel = default) =>
        PutTrainingDatasetAsync(run, "validate", dataset, cancel, index, hfToken);

    /// <summary><c>PUT /amql/training/runs/{name}/validate-rules</c>: the rules that classify the validation rows.</summary>
    public Task<ApiResult<StoredData>> PutTrainingValidateRulesAsync(string run, string rulesFile, CancellationToken cancel = default) =>
        PutFileAsync(RunPath(run) + "/validate-rules", rulesFile, cancel);
}

/// <summary>A validation run as the server reports it (Info).</summary>
/// <param name="State">new, running, stopping, finished, stopped, failed or interrupted.</param>
public sealed record RemoteValidationRun(string Name, string State, string? Container, string? Run, string? Weights, string? Baseline,
    int? ExitCode, string? Message, DateTimeOffset? Started, long? RowsDone, long? RowsOf)
{
    /// <summary>The process is going: the run is followed until this turns false.</summary>
    public bool Going => State is "running" or "stopping" or "starting";

    internal static RemoteValidationRun From(JsonObject o) => new(
        ServerClient.Str(o, "name") ?? "", ServerClient.Str(o, "state") ?? "", ServerClient.Str(o, "container"), ServerClient.Str(o, "run"),
        ServerClient.Str(o, "weights"), ServerClient.Str(o, "baseline"),
        ClusterJson.Long(o, "exitCode") is { } e ? (int)e : null,
        ServerClient.Str(o, "message"),
        ServerClient.Str(o, "started") is { } s && DateTimeOffset.TryParse(s, System.Globalization.CultureInfo.InvariantCulture,
            System.Globalization.DateTimeStyles.RoundtripKind, out var t) ? t : null,
        ClusterJson.Long(o, "rowsDone"), ClusterJson.Long(o, "rowsOf"));
}
