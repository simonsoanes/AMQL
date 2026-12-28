using System.Net.Http;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

// /amql/pipelines: a series of training stages a server runs one after another (src/Amql.Server/PipelineRoutes.cs).

/// <summary>One step of a server's pipeline as it answers it.</summary>
/// <param name="Kind">training, or drafter: a drafter run, whose last status is <paramref name="Drafter"/>.</param>
public sealed record ServerPipelineStep(string Id, string Run, string State, string? Message, DateTimeOffset? Started, DateTimeOffset? Ended,
    string? Model, int Step, int TotalSteps, string Kind = "training", JsonObject? Drafter = null);

/// <summary>A server's pipeline: its state (running, pausing, paused, finished, failed, stopped, interrupted) and steps.</summary>
public sealed record ServerPipeline(string Name, string State, string? Message, IReadOnlyList<ServerPipelineStep> Steps)
{
    public bool Going => State is "running" or "pausing";
}

public sealed partial class ServerClient
{
    private static string PipelinePath(string name) => "/amql/pipelines/" + Uri.EscapeDataString(name);

    /// <summary><c>PUT /amql/pipelines/{name}</c>: the server runs the steps in turn (the keys in them stay in its memory).</summary>
    public async Task<ApiResult<ServerPipeline>> PutPipelineAsync(string name, JsonArray steps, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Put, PipelinePath(name), new JsonObject { ["steps"] = steps }, ProbeTimeout, cancel);
        return r.Map(n => PipelineJson.Pipeline(n as JsonObject ?? new JsonObject()));
    }

    public async Task<ApiResult<ServerPipeline>> GetPipelineAsync(string name, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, PipelinePath(name), null, ProbeTimeout, cancel);
        return r.Map(n => PipelineJson.Pipeline(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>POST …/pause</c>: the step going is followed to its end; no more are started.</summary>
    public async Task<ApiResult<ServerPipeline>> PausePipelineAsync(string name, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, PipelinePath(name) + "/pause", new JsonObject(), ProbeTimeout, cancel);
        return r.Map(n => PipelineJson.Pipeline(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>POST …/stop</c>: the run going is stopped on its server, and the pipeline ends.</summary>
    public async Task<ApiResult<ServerPipeline>> StopPipelineAsync(string name, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, PipelinePath(name) + "/stop", new JsonObject(), ProbeTimeout, cancel);
        return r.Map(n => PipelineJson.Pipeline(n as JsonObject ?? new JsonObject()));
    }
}

public static class PipelineJson
{
    public static ServerPipeline Pipeline(JsonObject o) => new(
        ServerClient.Str(o, "name") ?? "", ServerClient.Str(o, "state") ?? "", ServerClient.Str(o, "message"),
        (o["steps"] as JsonArray ?? []).OfType<JsonObject>().Select(Step).ToList());

    private static ServerPipelineStep Step(JsonObject o) => new(
        ServerClient.Str(o, "id") ?? "", ServerClient.Str(o, "run") ?? "", ServerClient.Str(o, "state") ?? "", ServerClient.Str(o, "message"),
        Time(o, "started"), Time(o, "ended"), ServerClient.Str(o, "model"),
        (int)(ClusterJson.Long(o, "step") ?? 0), (int)(ClusterJson.Long(o, "totalSteps") ?? 0),
        ServerClient.Str(o, "kind") ?? "training", o["drafter"]?.DeepClone() as JsonObject);

    private static DateTimeOffset? Time(JsonObject o, string name) =>
        ServerClient.Str(o, name) is { } s && DateTimeOffset.TryParse(s, System.Globalization.CultureInfo.InvariantCulture,
            System.Globalization.DateTimeStyles.RoundtripKind, out var t) ? t : null;
}
