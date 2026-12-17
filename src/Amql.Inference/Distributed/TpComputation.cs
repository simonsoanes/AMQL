using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using Amql.Vindex3;

namespace Amql.Inference.Distributed;

/// <summary>
/// What must be the same on every node of a cluster beyond the shard plan's geometry: the
/// build, the model as it runs (the system graph after any context extension: positions,
/// rotary settings, the context length), the settings that change how a node's kernels sum
/// (and so its partials), and the weights (the container's identity, a patch's hash). The
/// coordinator sends its own with the join and a node refuses a join whose computation
/// differs from its own, saying which part does.
/// </summary>
public static class TpComputation
{
    /// <summary>This build of AMQL: its informational version, which carries the commit.</summary>
    public static string Build { get; } =
        typeof(TpComputation).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion
        ?? typeof(TpComputation).Assembly.GetName().Version?.ToString() ?? "unknown";

    // The variables that change what a node's kernels compute (summation order, precision,
    // the upload of the weights), read by the engine or the native library at start.
    private static readonly string[] NumericVariables =
    [
        "AMQE_ATTN_ROWS", "AMQE_SIDE", "AMQE_GEMM_FROM", "AMQL_ATTENTION_SCRATCH_MB", "AMQL_RESIDENT_BF16",
        "AMQL_GPU_FORMAT", "AMQL_GPU_FORMAT_HEAD", "AMQL_GPU_FORMAT_HYPER",
    ];

    /// <summary>The settings of this process that change a node's arithmetic, as
    /// <c>NAME=value</c> pairs (unset ones left out), e.g. <c>--batch-bf16</c>'s
    /// <c>AMQE_GEMM_FROM=4</c>.</summary>
    public static string Settings { get; } = string.Join(";", NumericVariables
        .Select(n => (n, v: Environment.GetEnvironmentVariable(n)?.Trim()))
        .Where(x => !string.IsNullOrEmpty(x.v))
        .Select(x => $"{x.n}={x.v}"));

    /// <summary>A hash of the system graph as the container opened (after its context extension).</summary>
    public static string GraphOf(Vindex3Container container) =>
        container.Graph is null ? "none" : Hash(JsonSerializer.SerializeToUtf8Bytes(container.Graph));

    public static string Hash(ReadOnlySpan<byte> bytes) => Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();

    /// <summary>Why <paramref name="theirs"/> settings differ from this process's, or null.</summary>
    public static string? SettingsDiffer(string theirs)
    {
        if (theirs == Settings)
        {
            return null;
        }
        static Dictionary<string, string> Parse(string s) => s.Split(';', StringSplitOptions.RemoveEmptyEntries)
            .Select(p => p.Split('=', 2)).ToDictionary(p => p[0], p => p.Length > 1 ? p[1] : "");
        var here = Parse(Settings);
        var there = Parse(theirs);
        var names = here.Keys.Union(there.Keys).Where(n => here.GetValueOrDefault(n) != there.GetValueOrDefault(n)).Order(StringComparer.Ordinal);
        return "the nodes compute differently: " + string.Join(", ", names.Select(n =>
            $"{n} is {(here.TryGetValue(n, out var h) ? h : "unset")} here and {(there.TryGetValue(n, out var t) ? t : "unset")} on the coordinator")) +
            " (start every node with the same settings; --batch-bf16 sets AMQE_GEMM_FROM)";
    }
}

/// <summary>A context extension as the join carries it (null: the model as trained).</summary>
public sealed class TpContext
{
    public long Length { get; set; }
    public string Method { get; set; } = ContextExtension.Auto;
    public double? AttentionFactor { get; set; }

    public static TpContext? Of(ContextExtension? extension) => extension is null
        ? null
        : new TpContext { Length = extension.Length, Method = extension.Method, AttentionFactor = extension.AttentionFactor };

    public ContextExtension ToExtension() => new(Length, Method) { AttentionFactor = AttentionFactor };

    public override string ToString() => $"{Length:N0} tokens ({Method})";
}
