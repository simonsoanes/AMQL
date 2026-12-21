using System.Net.Http;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

// The micromodel routes (docs/micromodels.md, "Server API"): create one in the server's model store, read its state
// for the live view, and its versions' operations. Each answers with an ApiResult carrying the server's own words.
public sealed partial class ServerClient
{
    private static string MicroPath(string id) => "/amql/micromodels/" + Uri.EscapeDataString(id);

    /// <summary><c>POST /amql/micromodels</c>: an empty live micromodel, made in the server's model store and listed as a model.</summary>
    public async Task<ApiResult<JsonObject>> CreateMicroModelAsync(JsonObject spec, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, "/amql/micromodels", spec, ProbeTimeout, cancel);
        return r.Map(n => n as JsonObject ?? new JsonObject());
    }

    /// <summary><c>GET /amql/micromodels/{id}</c>: its spec, versions, promoted version and live counters (loading it when it is not).</summary>
    public async Task<ApiResult<JsonObject>> GetMicroModelAsync(string id, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, MicroPath(id), null, ReadTimeout, cancel);
        return r.Map(n => n as JsonObject ?? new JsonObject());
    }

    /// <summary><c>POST …/snapshot</c>: freezes the live weights as the next version; answers its number.</summary>
    public async Task<ApiResult<int>> SnapshotMicroModelAsync(string id, bool promote, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, MicroPath(id) + "/snapshot", new JsonObject { ["promote"] = promote }, ProbeTimeout, cancel);
        return r.Map(n => (int)(ClusterJson.Long(n as JsonObject ?? new JsonObject(), "version") ?? 0));
    }

    /// <summary><c>POST …/promote</c>: clients' caches move to this version.</summary>
    public async Task<ApiResult<bool>> PromoteMicroModelAsync(string id, int version, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, MicroPath(id) + "/promote", new JsonObject { ["version"] = version }, ProbeTimeout, cancel);
        return r.Map(_ => true);
    }

    /// <summary><c>POST …/rollback</c>: the live model takes the version's weights and keeps learning from there.</summary>
    public async Task<ApiResult<bool>> RollbackMicroModelAsync(string id, int version, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, MicroPath(id) + "/rollback", new JsonObject { ["version"] = version }, ProbeTimeout, cancel);
        return r.Map(_ => true);
    }

    /// <summary><c>POST …/checkpoint</c>: writes the live weights into the container now (before sending or copying it).</summary>
    public async Task<ApiResult<bool>> CheckpointMicroModelAsync(string id, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, MicroPath(id) + "/checkpoint", null, ProbeTimeout, cancel);
        return r.Map(_ => true);
    }

    /// <summary><c>DELETE /amql/micromodels/{id}</c>: unlisted, and its container deleted.</summary>
    public async Task<ApiResult<bool>> DeleteMicroModelAsync(string id, CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Delete, MicroPath(id), null, ChangeTimeout, cancel);
        return r.Map(_ => true);
    }

    /// <summary><c>POST …/predict</c> for one row: the outputs of <paramref name="version"/> ("live", "promoted" or a number).</summary>
    public async Task<ApiResult<float[]>> PredictMicroModelAsync(string id, IReadOnlyList<float> features, string version, string schemaHash,
        CancellationToken cancel = default)
    {
        var body = new JsonObject
        {
            ["features"] = new JsonArray(new JsonArray(features.Select(f => (JsonNode?)f).ToArray())),
            ["version"] = int.TryParse(version, out int v) ? v : version,
            ["schema_hash"] = schemaHash,
        };
        var r = await SendJsonAsync(HttpMethod.Post, MicroPath(id) + "/predict", body, ReadTimeout, cancel);
        return r.Map(n => ((n as JsonObject)?["outputs"] as JsonArray)?.FirstOrDefault() is JsonArray row
            ? row.Select(x => x?.GetValue<float>() ?? float.NaN).ToArray()
            : []);
    }
}
