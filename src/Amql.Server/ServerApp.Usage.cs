using System.Globalization;
using System.Text.Json.Nodes;

namespace Amql.Server;

public static partial class ServerApp
{
    // The final usage object works for SSE too, where the headers left before generation.
    private static JsonObject InferenceMetrics(GenerationResult result, DynamicTurn? turn)
    {
        var trace = ServerStats.Current;
        var metrics = new JsonObject
        {
            ["prefilled_tokens"] = result.PromptTokens - result.CachedTokens,
            ["queue_ms"] = trace?.QueueMs,
            ["prefill_ms"] = trace?.PrefillMs,
            ["ttft_ms"] = trace?.FirstTokenMs,
            ["decode_tps"] = trace?.DecodeTps(),
            ["cache_generation"] = trace?.CacheGeneration,
            ["adapter_version"] = turn?.Version,
            ["control"] = turn?.Control,
        };
        trace?.AddWorkMetrics(metrics);
        return metrics;
    }

    private static void UsageHeaders(IHeaderDictionary headers, GenerationResult result, DynamicTurn? turn)
    {
        var trace = ServerStats.Current;
        headers["X-AMQL-Cached-Tokens"] = result.CachedTokens.ToString(CultureInfo.InvariantCulture);
        headers["X-AMQL-Prefilled-Tokens"] = (result.PromptTokens - result.CachedTokens).ToString(CultureInfo.InvariantCulture);
        if (trace?.CacheGeneration is { } generation) headers["X-AMQL-Cache-Generation"] = generation;
        if (trace?.QueueMs is { } queue) headers["X-AMQL-Queue-Ms"] = queue.ToString(CultureInfo.InvariantCulture);
        if (trace?.PrefillMs is { } read) headers["X-AMQL-Prefill-Ms"] = read.ToString(CultureInfo.InvariantCulture);
        if (turn?.Version is { } version) headers["X-AMQL-Adapter-Version"] = Uri.EscapeDataString(version);
    }
}
