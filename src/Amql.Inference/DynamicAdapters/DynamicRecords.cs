using System.Globalization;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Inference.DynamicAdapters;

/// <summary>
/// A canonical static prefix: its hash, the normalised system prompt, the canonical tools sorted by name, and
/// those names. Stored once per prefix as <c>prefix.json</c>.
/// </summary>
public sealed record DynamicPrefix(string Hash, string System, JsonArray Tools, IReadOnlyList<string> ToolNames)
{
    /// <summary>The prefix as the object stored in <c>prefix.json</c>.</summary>
    public JsonObject ToJson() => new()
    {
        ["hash"] = Hash,
        ["system"] = System,
        ["tool_names"] = new JsonArray(ToolNames.Select(n => (JsonNode?)JsonValue.Create(n)).ToArray()),
        ["tools"] = Tools.DeepClone(),
    };

    /// <summary>The prefix stored in a <c>prefix.json</c> object; throws when a field is missing.</summary>
    public static DynamicPrefix FromJson(JsonNode node)
    {
        string hash = node["hash"]?.GetValue<string>() ?? throw new FormatException("prefix.json has no hash.");
        string system = node["system"]?.GetValue<string>() ?? "";
        var tools = node["tools"] is JsonArray t ? (JsonArray)t.DeepClone() : new JsonArray();
        var names = node["tool_names"] is JsonArray n
            ? n.Select(x => x?.GetValue<string>() ?? "").ToList()
            : tools.Select(x => ScenarioHash.ToolName(x) ?? "").ToList();
        return new DynamicPrefix(hash, system, tools, names);
    }
}

/// <summary>
/// One recorded request and reply: one line of a candidate segment, with snake_case keys. <see cref="At"/> is
/// UTC; <see cref="Calls"/> is <c>[{"name","arguments"}]</c>.
/// </summary>
public sealed record DynamicCandidate(
    DateTime At,
    string Scenario,
    string Label,
    JsonArray Messages,
    string Reply,
    int[]? ReplyTokens = null,
    JsonArray? Calls = null,
    int PromptTokens = 0,
    int CompletionTokens = 0,
    JsonObject? Extra = null)
{
    private static readonly JsonSerializerOptions LineOptions = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        WriteIndented = false,
    };

    /// <summary>The candidate as one line of JSON (no newline), with non-ASCII text left readable.</summary>
    public string ToJsonLine()
    {
        var obj = new JsonObject
        {
            ["at"] = At.ToUniversalTime().ToString("o", CultureInfo.InvariantCulture),
            ["scenario"] = Scenario,
            ["label"] = Label,
            ["messages"] = Messages.DeepClone(),
            ["reply"] = Reply,
        };
        if (ReplyTokens is not null)
        {
            obj["reply_tokens"] = new JsonArray(ReplyTokens.Select(t => (JsonNode?)JsonValue.Create(t)).ToArray());
        }
        if (Calls is not null)
        {
            obj["calls"] = Calls.DeepClone();
        }
        obj["prompt_tokens"] = PromptTokens;
        obj["completion_tokens"] = CompletionTokens;
        if (Extra is not null)
        {
            obj["extra"] = Extra.DeepClone();
        }
        return obj.ToJsonString(LineOptions);
    }

    /// <summary>The candidate on a line, or null for a blank, unparsable or half-written one.</summary>
    public static DynamicCandidate? Parse(string? line)
    {
        if (string.IsNullOrWhiteSpace(line))
        {
            return null;
        }
        try
        {
            if (JsonNode.Parse(line) is not JsonObject obj ||
                obj["at"] is not JsonValue at || obj["scenario"] is not JsonValue scenario)
            {
                return null;
            }
            return new DynamicCandidate(
                DateTime.Parse(at.GetValue<string>(), CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind).ToUniversalTime(),
                scenario.GetValue<string>(),
                obj["label"]?.GetValue<string>() ?? "",
                obj["messages"] is JsonArray m ? (JsonArray)m.DeepClone() : new JsonArray(),
                obj["reply"]?.GetValue<string>() ?? "",
                obj["reply_tokens"] is JsonArray rt ? rt.Select(x => x!.GetValue<int>()).ToArray() : null,
                obj["calls"] is JsonArray c ? (JsonArray)c.DeepClone() : null,
                obj["prompt_tokens"]?.GetValue<int>() ?? 0,
                obj["completion_tokens"]?.GetValue<int>() ?? 0,
                obj["extra"] is JsonObject e ? (JsonObject)e.DeepClone() : null);
        }
        catch (Exception ex) when (ex is JsonException or FormatException or InvalidOperationException or NullReferenceException)
        {
            return null;
        }
    }
}

/// <summary>
/// The limits that keep the candidate store bounded. A segment closes at <see cref="SegmentBytes"/> or
/// <c>max(1, MaxPerScenario / 4)</c> lines; a full trim runs every <see cref="TrimEveryBytes"/> written and
/// whenever a cap is exceeded.
/// </summary>
public sealed record DynamicAdapterLimits
{
    /// <summary>The most bytes of candidate segments kept across all prefixes.</summary>
    public long MaxCandidateBytes { get; init; } = 256L << 20;

    /// <summary>The most candidates kept per scenario (give or take one segment).</summary>
    public int MaxPerScenario { get; init; } = 512;

    /// <summary>The most scenarios kept per prefix; the least recently seen go first.</summary>
    public int MaxScenariosPerPrefix { get; init; } = 256;

    /// <summary>The most prefixes kept under <c>candidates/</c>; the least recently seen go first.</summary>
    public int MaxPrefixes { get; init; } = 32;

    /// <summary>The size at which a segment closes and a new one starts.</summary>
    public long SegmentBytes { get; init; } = 1L << 20;

    /// <summary>The bytes written between periodic full trims.</summary>
    public long TrimEveryBytes { get; init; } = 4L << 20;

    /// <summary>The adapter versions kept per prefix: the active one and the most recent previous ones.</summary>
    public int KeepVersions { get; init; } = 2;

    /// <summary>The lines at which a segment closes.</summary>
    public int SegmentLines => Math.Max(1, MaxPerScenario / 4);

    /// <summary>Where candidates and the prefix's text are kept: on disk (the store's default, which the offline
    /// tools read), or in memory only (the server's default, <c>--dynamic-candidates</c>).</summary>
    public DynamicCandidateStorage Storage { get; init; } = DynamicCandidateStorage.Disk;

    /// <summary>The sightings of a prefix (requests made against it) before anything of it is collected: below this,
    /// only its hash, its count and when it was last seen are kept. 1 collects from the first request.</summary>
    public int CollectAfter { get; init; } = 20;

    /// <summary>In memory, how long a candidate is kept after it was recorded.</summary>
    public TimeSpan CandidateLifetime { get; init; } = TimeSpan.FromMinutes(30);

    /// <summary>In memory, how long a prefix's text and candidates are kept after its last request.</summary>
    public TimeSpan PrefixIdle { get; init; } = TimeSpan.FromMinutes(10);

    /// <summary>The most prefixes whose counts are kept; the least recently seen that are not collecting go first.</summary>
    public int MaxCountedPrefixes { get; init; } = 4096;
}

/// <summary>Where a store keeps candidates and the text of the prefixes they were recorded under.</summary>
public enum DynamicCandidateStorage
{
    /// <summary>In memory only, for limited times (<see cref="DynamicAdapterLimits.CandidateLifetime"/>,
    /// <see cref="DynamicAdapterLimits.PrefixIdle"/>); on disk, hashes and counts only.</summary>
    Memory,

    /// <summary>On disk: <c>prefix.json</c> with the system prompt and tools, and the requests and replies in segments.</summary>
    Disk,
}

/// <summary>
/// A prefix's counts as the store holds them: how often it was seen and when last, whether it is collecting (its text
/// and candidates are kept), the candidates held and their bytes, its scenarios, and how many of their labels (text)
/// are held. For the status and for tests that look into what is kept.
/// </summary>
public sealed record DynamicPrefixCounts(string Hash, long Seen, DateTime LastSeen, bool Collecting, bool TextHeld, int Held,
    long HeldBytes, int Scenarios, int LabelsHeld);

/// <summary>What a trim deleted.</summary>
public sealed record TrimReport(int SegmentsDeleted, int ScenariosDeleted, int PrefixesDeleted, long BytesFreed);

/// <summary>A scenario's accounting: <see cref="Seen"/> counts every candidate ever recorded (it survives
/// trimming); <see cref="Stored"/> is the candidates kept (lines on disk, or held in memory). <see cref="Label"/> is
/// empty when its text is not held; <see cref="Tool"/> is the tool of a scenario that is exactly one call, when the
/// store knows it without a label (resolved from its hash against the prefix's held tools).</summary>
public sealed record DynamicScenarioInfo(string Hash, string Label, long Seen, int Stored, DateTime LastSeen, string? Tool = null);

/// <summary>An active dynamic adapter: its prefix, version, folder, the tools baked into it (names, or
/// <see cref="BakedTools"/> hash tokens) and its info.</summary>
public sealed record DynamicAdapterEntry(string PrefixHash, string Version, string Dir, IReadOnlyList<string> BakedTools, JsonObject? Info);
