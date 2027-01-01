using System.Globalization;
using System.Text.Json;
using Amql.Inference;

namespace Amql.Server;

/// <summary>
/// How many experts a request's tokens run (docs/expert-limits.md): <c>"amql": {"expert_count": 4, "expert_coverage": 0.9}</c>.
/// The count is the most a token picks in each routed layer, -1 for every expert and 0 for the model's own; the coverage keeps
/// the strongest of those that hold this share of their weight. Each is the request's, else the model's setting of the same
/// name, else the server's flag. A request that asks for what its model cannot do is a 400; a setting or flag is passed over.
/// </summary>
internal static class ExpertLimitRequest
{
    public const string CountField = "expert_count", CoverageField = "expert_coverage";

    /// <summary><c>--expert-count</c> and <c>--expert-coverage</c>: for requests and models that do not say.</summary>
    internal static ExpertLimit? Default;

    public static ExpertLimit? Read(JsonElement body, ModelHost model)
    {
        int? count = null;
        double? coverage = null;
        if (body.ValueKind == JsonValueKind.Object && body.TryGetProperty("amql", out var own) && own.ValueKind == JsonValueKind.Object)
        {
            if (own.TryGetProperty(CountField, out var c) && c.ValueKind != JsonValueKind.Null)
            {
                count = c.ValueKind == JsonValueKind.Number && c.TryGetInt32(out int n) ? n
                    : throw new ApiException(400, "'amql.expert_count' is a whole number", param: "amql." + CountField);
            }
            if (own.TryGetProperty(CoverageField, out var s) && s.ValueKind != JsonValueKind.Null)
            {
                coverage = s.ValueKind == JsonValueKind.Number && s.TryGetDouble(out double v) ? v
                    : throw new ApiException(400, "'amql.expert_coverage' is a number", param: "amql." + CoverageField);
            }
        }
        bool asked = count is not null || coverage is not null;
        var limit = new ExpertLimit(count ?? model.Settings.Whole(CountField) ?? Default?.Count ?? 0,
            (float)(coverage ?? model.Settings.Number(CoverageField) ?? Default?.Coverage ?? 0));
        string param = "amql." + (count is null ? CoverageField : CountField);
        if (ExpertLimit.Refusal(limit.Count, limit.Coverage) is { } why)
        {
            throw new ApiException(400, why, param: param);
        }
        if (limit.Count == 0 && limit.Coverage is 0 or 1)
        {
            return null;
        }
        if (model.ExpertLimitRefusal is { } refusal)
        {
            return asked ? throw new ApiException(400, $"model '{model.Id}' takes no expert limit: {refusal}", code: "expert_limit_unavailable", param: param) : null;
        }
        return model.LimitOf(limit);
    }

    /// <summary>A limit as the <c>X-Amql-Expert-Limit</c> header says it.</summary>
    public static string Say(ExpertLimit limit) => string.Create(CultureInfo.InvariantCulture,
        $"count={(limit.Count == 0 ? "own" : limit.Count == ExpertLimit.All ? "all" : limit.Count)}{(limit.Coverage > 0 ? $"; coverage={limit.Coverage:0.###}" : "")}");

    public const string Header = "X-Amql-Expert-Limit";
}

public sealed partial class ModelHost
{
    /// <summary>Why this model's replies take no expert limit, or null when they do.</summary>
    internal string? ExpertLimitRefusal => Generator?.Batch is { } batch ? batch.Engine.ExpertLimitRefusal
        : $"it is not served in batches on the device engine ({Generator?.BatchRefusal})";

    /// <summary>The limit as the engine runs it; null when it is what the model does anyway.</summary>
    internal ExpertLimit? LimitOf(ExpertLimit limit) => Generator?.Batch?.Engine.LimitOf(limit);
}
