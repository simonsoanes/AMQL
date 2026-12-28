using System.Net.Http;
using System.Text.Json.Nodes;
using Amql.Gui.Training;

namespace Amql.Gui.Services;

// Drafter runs on a server (/amql/drafter-runs, src/Amql.Server/DrafterRunRoutes.cs): a block drafter trained against
// a model the server has loaded, followed, measured against the gate, and promoted (a new store version of the served
// container, this node only) or rolled back. The Hugging Face token, when one is given, goes in the body and stays in
// the server's memory.
public sealed partial class ServerClient : IDrafterServer
{
    private static string DrafterRunPath(string run) => "/amql/drafter-runs/" + Uri.EscapeDataString(run);

    private static readonly TimeSpan PromoteTimeout = TimeSpan.FromMinutes(15);

    private static ApiResult<JsonObject> Obj(ApiResult<JsonNode?> r) => r.Map(n => n as JsonObject ?? new JsonObject());

    /// <summary><c>GET /amql/drafter-runs</c>: every run's brief status.</summary>
    public async Task<ApiResult<IReadOnlyList<DrafterRunInfo>>> GetDrafterRunsAsync(CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, "/amql/drafter-runs", null, ProbeTimeout, cancel);
        return r.Map(n => (IReadOnlyList<DrafterRunInfo>)ClusterJson.Objects(n as JsonObject ?? new JsonObject(), "data").Select(DrafterRunInfo.From).ToList());
    }

    /// <summary><c>POST /amql/drafter-runs/{name}</c> with the request (<see cref="DrafterSettings.RequestBody"/>).</summary>
    public async Task<ApiResult<JsonObject>> StartDrafterRunAsync(string run, JsonObject request, CancellationToken cancel = default) =>
        Obj(await SendJsonAsync(HttpMethod.Post, DrafterRunPath(run), request, ProbeTimeout, cancel));

    public async Task<ApiResult<JsonObject>> GetDrafterRunAsync(string run, CancellationToken cancel = default) =>
        Obj(await SendJsonAsync(HttpMethod.Get, DrafterRunPath(run), null, ProbeTimeout, cancel));

    public async Task<ApiResult<JsonObject>> PauseDrafterRunAsync(string run, CancellationToken cancel = default) =>
        Obj(await SendJsonAsync(HttpMethod.Post, DrafterRunPath(run) + "/pause", new JsonObject(), ProbeTimeout, cancel));

    /// <summary><c>POST …/resume</c>; the token, when given, goes in the body again (the server never kept it).</summary>
    public async Task<ApiResult<JsonObject>> ResumeDrafterRunAsync(string run, string? hfToken, CancellationToken cancel = default) =>
        Obj(await SendJsonAsync(HttpMethod.Post, DrafterRunPath(run) + "/resume",
            hfToken is { Length: > 0 } t ? new JsonObject { ["hfToken"] = t } : new JsonObject(), ProbeTimeout, cancel));

    public async Task<ApiResult<JsonObject>> StopDrafterRunAsync(string run, CancellationToken cancel = default) =>
        Obj(await SendJsonAsync(HttpMethod.Post, DrafterRunPath(run) + "/stop", new JsonObject(), ProbeTimeout, cancel));

    /// <summary><c>POST …/measure</c> (202): agreement with the trainer, a lossless bench and speed, against the gate.</summary>
    public async Task<ApiResult<JsonObject>> MeasureDrafterRunAsync(string run, CancellationToken cancel = default) =>
        Obj(await SendJsonAsync(HttpMethod.Post, DrafterRunPath(run) + "/measure", new JsonObject(), ProbeTimeout, cancel));

    /// <summary><c>POST …/promote</c>: the promotion record, or a refusal (gate_not_passed and the like). It reloads the model.</summary>
    public async Task<ApiResult<JsonObject>> PromoteDrafterRunAsync(string run, CancellationToken cancel = default) =>
        Obj(await SendJsonAsync(HttpMethod.Post, DrafterRunPath(run) + "/promote", new JsonObject(), PromoteTimeout, cancel));

    public async Task<ApiResult<bool>> DeleteDrafterRunAsync(string run, CancellationToken cancel = default) =>
        (await SendJsonAsync(HttpMethod.Delete, DrafterRunPath(run), null, ChangeTimeout, cancel)).Map(_ => true);

    /// <summary><c>POST /amql/models/{id}/drafter/rollback</c>: back to the store version a promotion replaced.</summary>
    public async Task<ApiResult<JsonObject>> RollbackDrafterAsync(string model, CancellationToken cancel = default) =>
        Obj(await SendJsonAsync(HttpMethod.Post, "/amql/models/" + Uri.EscapeDataString(model) + "/drafter/rollback", new JsonObject(), PromoteTimeout, cancel));
}
