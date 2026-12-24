using System.Net.Http;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

// A persona action on a remote server (docs/persona-vectors.md, section 5; the server's /amql/persona-runs): Studio
// uploads the spec's folder (and flag's data), starts persona profile | measure | bake | flag on a container of the
// server's store with the judge chosen, follows its output and fetches its result. The judge's key goes in the request
// body and reaches the server's child process in its environment only.
public sealed partial class ServerClient
{
    private static string PersonaRunPath(string run) => "/amql/persona-runs/" + Uri.EscapeDataString(run);

    /// <summary><c>PUT /amql/persona-runs/{name}/input/{path}</c>: one input file at its path relative to the spec's folder.</summary>
    public Task<ApiResult<StoredData>> PutPersonaInputAsync(string run, string relative, string file, CancellationToken cancel = default) =>
        PutFileAsync($"{PersonaRunPath(run)}/input/{string.Join('/', relative.Split('/').Select(Uri.EscapeDataString))}", file, cancel);

    /// <summary><c>PUT /amql/persona-runs/{name}/dataset</c>: flag's data as a Hugging Face dataset, which the server
    /// streams from the Hub (with <paramref name="hfToken"/> when one is sent); nothing is uploaded.</summary>
    public async Task<ApiResult<StoredDataset>> PutPersonaDatasetAsync(string run, string dataset, string? hfToken, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Put, PersonaRunPath(run) + "/dataset", DatasetBody(dataset, hfToken), DatasetTimeout, cancel);
        return r.Map(n => StoredDataset.From(n, dataset));
    }

    /// <summary><c>POST /amql/persona-runs/{name}</c>: starts the action on the store's <paramref name="container"/>.</summary>
    public async Task<ApiResult<PersonaRemoteRun>> StartPersonaRunAsync(string run, string command, string container, IEnumerable<string> arguments,
        string? judge, string? judgeKey, CancellationToken cancel = default, string? hfToken = null)
    {
        var body = new JsonObject
        {
            ["command"] = command,
            ["container"] = container,
            ["arguments"] = new JsonArray(arguments.Select(a => (JsonNode?)a).ToArray()),
        };
        if (judge is { Length: > 0 }) body["judge"] = judge;
        if (judgeKey is { Length: > 0 }) body["judgeKey"] = judgeKey;
        if (hfToken is { Length: > 0 }) body["hfToken"] = hfToken;
        var r = await SendJsonAsync(HttpMethod.Post, PersonaRunPath(run), body, ProbeTimeout, cancel);
        return r.Map(n => PersonaRemoteRun.From(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>GET /amql/persona-runs/{name}</c>.</summary>
    public async Task<ApiResult<PersonaRemoteRun>> GetPersonaRunAsync(string run, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, PersonaRunPath(run), null, ProbeTimeout, cancel);
        return r.Map(n => PersonaRemoteRun.From(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>GET …/output?from=N</c>.</summary>
    public async Task<ApiResult<TrainingOutput>> GetPersonaOutputAsync(string run, long from, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, $"{PersonaRunPath(run)}/output?from={from}", null, ProbeTimeout, cancel);
        return r.Map(n =>
        {
            var o = n as JsonObject ?? new JsonObject();
            var lines = (ClusterJson.Get(o, "lines") as JsonArray ?? []).Select(l => l?.GetValue<string>() ?? "").ToList();
            return new TrainingOutput(ClusterJson.Long(o, "next") ?? from + lines.Count, lines);
        });
    }

    /// <summary><c>POST …/stop</c>.</summary>
    public async Task<ApiResult<bool>> StopPersonaRunAsync(string run, CancellationToken cancel = default) =>
        (await SendJsonAsync(HttpMethod.Post, PersonaRunPath(run) + "/stop", new JsonObject(), ProbeTimeout, cancel)).Map(_ => true);

    /// <summary><c>DELETE …</c>: the run's folder on the server (its inputs and results).</summary>
    public async Task<ApiResult<bool>> DeletePersonaRunAsync(string run, CancellationToken cancel = default) =>
        (await SendJsonAsync(HttpMethod.Delete, PersonaRunPath(run), null, ProbeTimeout, cancel)).Map(_ => true);

    /// <summary><c>GET …/files</c>: what the action wrote (under <c>result/</c>).</summary>
    public async Task<ApiResult<IReadOnlyList<RemoteRunFile>>> GetPersonaFilesAsync(string run, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, PersonaRunPath(run) + "/files", null, ProbeTimeout, cancel);
        return r.Map(n => (IReadOnlyList<RemoteRunFile>)(n as JsonArray ?? []).OfType<JsonObject>()
            .Select(f => new RemoteRunFile(Str(f, "path") ?? "", ClusterJson.Long(f, "bytes") ?? 0))
            .Where(f => f.Path.Length > 0).ToList());
    }

    /// <summary><c>GET …/files/{path}</c> into <paramref name="localFile"/>.</summary>
    public Task<ApiResult<long>> DownloadPersonaFileAsync(string run, string path, string localFile, CancellationToken cancel = default) =>
        DownloadRunFileAsync(PersonaRunPath(run), path, localFile, cancel);
}

/// <summary>A persona action on a server, as <c>/amql/persona-runs/{name}</c> describes it.</summary>
public sealed record PersonaRemoteRun(string Name, string State, string? Command, string? Container, string? Judge, int? ExitCode, string? Message)
{
    /// <summary>True while the server's child process runs.</summary>
    public bool Going => State == "running";

    public static PersonaRemoteRun From(JsonObject o) => new(
        o["name"]?.GetValue<string>() ?? "",
        o["state"]?.GetValue<string>() ?? "",
        o["command"] is JsonValue c ? c.GetValue<string>() : null,
        o["container"] is JsonValue k ? k.GetValue<string>() : null,
        o["judge"] is JsonValue j ? j.GetValue<string>() : null,
        o["exitCode"] is JsonValue e ? e.GetValue<int>() : null,
        o["message"] is JsonValue m ? m.GetValue<string>() : null);
}
