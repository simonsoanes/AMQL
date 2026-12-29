using System.Collections.Concurrent;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Inference.DynamicAdapters;

namespace Amql.Server;

// Bakes from samples (docs/dynamic-prefix-learning-adapters.md, "Bakes from samples"). Auto mode's first trigger: a
// prefix whose sightings, counted on disk across days and restarts, reach BakeAfter is baked the next time a request
// brings it. That request's exact system prompt and tools are kept by the bake for as long as it runs. The server
// writes user messages for the tools its traffic calls (promoted from the scenario counts on disk), answers each with
// the full prompt through its own chat route, and the bake trains on those replies. Nothing a client sent beyond the
// prefix is used, and none of the samples is written anywhere.

/// <summary>What a bake from samples is for: the prefix as it came, the tools its traffic promotes, and the thinking
/// and template variables of the request that brought it, which every sample is sent with.</summary>
internal sealed record DynamicSamplePlan(DynamicPrefix Prefix, DynamicPromotion Promotion, bool Thinking, IReadOnlyDictionary<string, JsonElement> Variables);

/// <summary>Where the replies to a bake's own sample requests go: kept in memory for that bake only.</summary>
internal sealed class DynamicSampleSink(string prefixHash)
{
    private readonly List<DynamicCandidate> _candidates = [];
    private readonly ConcurrentDictionary<string, int> _skipped = new(StringComparer.Ordinal);
    private int _answered;

    /// <summary>The prefix its requests must bring.</summary>
    public string PrefixHash => prefixHash;

    /// <summary>Replies that ended (recorded or skipped).</summary>
    public int Answered => Volatile.Read(ref _answered);

    public void Answer() => Interlocked.Increment(ref _answered);

    public void Add(DynamicCandidate candidate)
    {
        lock (_candidates)
        {
            _candidates.Add(candidate);
        }
    }

    public void Skipped(string reason) => _skipped.AddOrUpdate(reason, 1, (_, n) => n + 1);

    public IReadOnlyList<DynamicCandidate> Candidates()
    {
        lock (_candidates)
        {
            return _candidates.ToList();
        }
    }

    public string SkippedText() => _skipped.IsEmpty ? "" : string.Join(", ", _skipped.OrderBy(p => p.Key, StringComparer.Ordinal).Select(p => $"{p.Value} {p.Key}"));
}

public sealed partial class DynamicAdapterHost
{
    /// <summary>The request field that marks one of the server's own sample requests: <c>"&lt;secret&gt;:&lt;sink&gt;"</c>.
    /// Without this process's secret the field is ignored and the request is a client's like any other.</summary>
    internal const string SampleField = "amql_dynamic_sample";

    private static readonly string SampleSecret = Convert.ToHexStringLower(RandomNumberGenerator.GetBytes(16));

    /// <summary>The <see cref="SampleField"/> value of a sample request for the sink <paramref name="id"/> (tests send one
    /// for a sink that has gone).</summary>
    internal static string SampleTag(string id) => $"{SampleSecret}:{id}";

    private readonly ConcurrentDictionary<string, DynamicSampleSink> _sinks = new(StringComparer.Ordinal);
    private volatile string? _self;

    /// <summary>User messages written for each promoted tool.</summary>
    public int SamplePerTool { get; internal set; } = 48;

    /// <summary>User messages written for the rest (other tools, or no tool), so the gate measures the tail too.</summary>
    public int SampleOthers { get; internal set; } = 24;

    /// <summary>The most tokens a sample reply may take; one cut off is not used.</summary>
    public int SampleMaxTokens { get; internal set; } = 1536;

    /// <summary>Sample requests sent at once.</summary>
    public int SampleParallel { get; init; } = 4;

    /// <summary>How long after a version (made here or sent by a peer), or after a bake that was rejected, a prefix is
    /// not sampled again; it doubles with each rejection in a row, up to 32 times.</summary>
    public TimeSpan SampleRetry { get; internal set; } = TimeSpan.FromHours(24);

    /// <summary>How long after a bake from samples that ended with nothing to train on, failed or was cancelled the
    /// prefix is tried again; it doubles with each such end in a row, up to 32 times.</summary>
    public TimeSpan SampleRetrySoon { get; internal set; } = TimeSpan.FromHours(1);

    /// <summary>The guard set when a bake from samples starts, should the process end before it does.</summary>
    public static readonly TimeSpan SampleGuard = TimeSpan.FromHours(6);

    /// <summary>Tests: writes the user messages in place of the model (prefix, tool or null for the rest, count).</summary>
    internal Func<DynamicPrefix, string?, int, IReadOnlyList<string>>? SampleWriter { get; set; }

    /// <summary>Whether <paramref name="tag"/> carries this process's secret, and if so the sink of a running bake of
    /// <paramref name="prefixHash"/> it names, or null (that bake has ended, or names another prefix).</summary>
    private bool OwnSample(string tag, string prefixHash, out DynamicSampleSink? sink)
    {
        sink = null;
        int colon = tag.IndexOf(':');
        if (colon <= 0 || !CryptographicOperations.FixedTimeEquals(Encoding.ASCII.GetBytes(tag[..colon]), Encoding.ASCII.GetBytes(SampleSecret)))
        {
            return false;
        }
        if (_sinks.TryGetValue(tag[(colon + 1)..], out var found) && found.PrefixHash == prefixHash)
        {
            sink = found;
        }
        return true;
    }

    /// <summary>
    /// Auto mode, for a request whose prefix is collecting: starts a bake from samples of it when its sightings on disk
    /// reach <see cref="BakeAfter"/>, its schedule on disk allows (<see cref="SampleEnded"/>), no version came within
    /// <see cref="SampleRetry"/>, its traffic promotes a tool, and no version already bakes those tools. Never throws.
    /// </summary>
    private void MaybeSample(DynamicPrefix prefix, bool thinking, IReadOnlyDictionary<string, JsonElement> variables)
    {
        if (Mode != DynamicAdapterMode.Auto || _self is null)
        {
            return;
        }
        try
        {
            lock (_bakeLock)
            {
                if (_disposed || _bake is { Running: true } || BakeRefusal is not null || (Store.Counts(prefix.Hash)?.Seen ?? 0) < BakeAfter)
                {
                    return;
                }
                DateTime now = DateTime.UtcNow;
                var schedule = Store.SampleSchedule(prefix.Hash);
                if (schedule is { } due && now < due.Next)
                {
                    return;
                }
                int failures = schedule?.Failures ?? 0;
                if (Store.Versions(prefix.Hash).Any(v => v.State != "rejected" && now - v.At.ToUniversalTime() < SampleRetry))
                {
                    return;
                }
                var promotion = DynamicBake.Promote(prefix, Store.Scenarios(prefix.Hash), null, AutoBake.MinSeen);
                if (promotion.Baked.Count == 0)
                {
                    Store.ScheduleSample(prefix.Hash, now + SampleRetry, failures);
                    Log($"dynamic adapters: prefix {prefix.Hash} seen {Store.Counts(prefix.Hash)?.Seen} times, but no tool's single calls were seen {AutoBake.MinSeen} times: not sampled");
                    return;
                }
                if (DynamicBake.UpToDate(Store.Active(prefix.Hash), promotion.Baked))
                {
                    return;
                }
                Store.ScheduleSample(prefix.Hash, now + SampleGuard, failures);
                Log($"dynamic adapters: prefix {prefix.Hash} seen {Store.Counts(prefix.Hash)?.Seen} times: baking {ShowTools(prefix.Hash, promotion.Baked)} from samples");
                StartBake(AutoBake with { Force = false, DryRun = false, Activate = true }, [prefix.Hash], "sampled",
                    sample: new DynamicSamplePlan(prefix, promotion, thinking, new Dictionary<string, JsonElement>(variables, StringComparer.Ordinal)));
            }
        }
        catch (Exception e)
        {
            Log($"dynamic adapters: prefix {prefix.Hash} could not be sampled: {e.Message}");
        }
    }

    /// <summary>
    /// After a bake from samples: a version (ready or activated) waits <see cref="SampleRetry"/>; a rejection waits that,
    /// doubled for each rejection before it in a row; an end with nothing to train on, a failure or a cancel waits
    /// <see cref="SampleRetrySoon"/>, doubled likewise. Kept with the prefix's counts, so it outlives a restart.
    /// </summary>
    internal void SampleEnded(string prefixHash, string state)
    {
        DateTime now = DateTime.UtcNow;
        int failures = Store.SampleSchedule(prefixHash)?.Failures ?? 0;
        static TimeSpan Doubled(TimeSpan wait, int times) => wait * (1 << Math.Clamp(times, 0, 5));
        var (next, after) = state switch
        {
            "activated" or "ready" => (now + SampleRetry, 0),
            "rejected" => (now + Doubled(SampleRetry, failures), failures + 1),
            _ => (now + Doubled(SampleRetrySoon, failures), failures + 1),
        };
        Store.ScheduleSample(prefixHash, next, after);
        Store.FlushCounts();
    }

    private string ShowTools(string prefixHash, IEnumerable<string> tools) =>
        string.Join(", ", Store.InMemory ? BakedTools.Tokens(prefixHash, tools.ToList()) : tools);

    /// <summary>
    /// The bake's examples: user messages written for each promoted tool and for the rest, each answered by this server
    /// with the prefix's exact system prompt and tools, the replies that would be recorded kept (on the bake's thread).
    /// </summary>
    internal DynamicSampled Sample(DynamicSamplePlan plan, TextWriter o, DynamicBakeProgress? progress, CancellationToken cancel)
    {
        progress?.Phase?.Invoke("sample");
        var prefix = plan.Prefix;
        string id = Guid.NewGuid().ToString("N");
        var sink = new DynamicSampleSink(prefix.Hash);
        _sinks[id] = sink;
        try
        {
            using var http = new HttpClient { BaseAddress = new Uri(_self ?? throw new InvalidOperationException("no request has said where this server answers")), Timeout = TimeSpan.FromMinutes(15) };
            if (_server?.ApiKey is { } key)
            {
                http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", key);
            }
            var asks = new List<string>();
            foreach (string tool in plan.Promotion.Baked)
            {
                var written = Write(http, prefix, tool, SamplePerTool, cancel);
                o.WriteLine($"  sample: {written.Count} messages written for {ShowTools(prefix.Hash, [tool])}");
                asks.AddRange(written);
            }
            if (SampleOthers > 0)
            {
                var written = Write(http, prefix, null, SampleOthers, cancel);
                o.WriteLine($"  sample: {written.Count} messages written for the rest");
                asks.AddRange(written);
            }
            int failed = 0;
            try
            {
                Parallel.ForEach(asks, new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, SampleParallel), CancellationToken = cancel }, ask =>
                {
                    if (!Answer(http, plan, SampleTag(id), ask, cancel))
                    {
                        Interlocked.Increment(ref failed);
                    }
                });
            }
            catch (OperationCanceledException) when (cancel.IsCancellationRequested)
            {
            }
            cancel.ThrowIfCancellationRequested();
            var candidates = sink.Candidates();
            string skipped = sink.SkippedText();
            o.WriteLine($"  sample: {asks.Count} answered with the full prompt, {candidates.Count} kept" +
                        (skipped.Length > 0 ? $"; not kept: {skipped}" : "") + (failed > 0 ? $"; {failed} requests failed" : ""));
            // The head is the promoted tools' scenarios: those the traffic counted, and any other single call of them.
            var head = plan.Promotion.HeadScenarios.ToHashSet(StringComparer.Ordinal);
            foreach (var c in candidates)
            {
                if (DynamicBake.SingleCallTool(c.Label, c.Calls) is { } tool && plan.Promotion.Baked.Contains(tool))
                {
                    head.Add(c.Scenario);
                }
            }
            return new DynamicSampled(prefix, candidates, plan.Promotion with { HeadScenarios = head });
        }
        finally
        {
            _sinks.TryRemove(id, out _);
        }
    }

    // One sample: the prefix's system prompt and tools exactly, one user message, the thinking and template variables of
    // the request that started the bake. Its reply reaches the sink through the normal reply path, so it is kept or
    // skipped as a client's would be. False when it could not be sent; a cancel is the caller's to see.
    private bool Answer(HttpClient http, DynamicSamplePlan plan, string tag, string ask, CancellationToken cancel)
    {
        var prefix = plan.Prefix;
        var messages = new JsonArray();
        if (prefix.System.Length > 0)
        {
            messages.Add(new JsonObject { ["role"] = "system", ["content"] = prefix.System });
        }
        messages.Add(new JsonObject { ["role"] = "user", ["content"] = ask });
        var body = new JsonObject
        {
            ["model"] = _model.Id,
            ["messages"] = messages,
            ["tools"] = prefix.Tools.DeepClone(),
            ["max_tokens"] = SampleMaxTokens,
            ["chat_template_kwargs"] = SampleKwargs(plan.Thinking, plan.Variables),
            [SampleField] = tag,
        };
        try
        {
            using var answer = http.PostAsync("/v1/chat/completions", new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json"), cancel).GetAwaiter().GetResult();
            return answer.IsSuccessStatusCode;
        }
        catch (Exception e) when (e is HttpRequestException or OperationCanceledException)
        {
            return false;
        }
    }

    /// <summary>The <c>chat_template_kwargs</c> that make a request render as one with this thinking and these
    /// variables did (a <c>reasoning_effort</c> variable included: the template reads it the same way).</summary>
    internal static JsonObject SampleKwargs(bool thinking, IReadOnlyDictionary<string, JsonElement> variables)
    {
        var kwargs = new JsonObject();
        foreach (var (name, value) in variables.OrderBy(v => v.Key, StringComparer.Ordinal))
        {
            kwargs[name] = JsonNode.Parse(value.GetRawText());
        }
        kwargs["enable_thinking"] = thinking;
        return kwargs;
    }

    // User messages for one tool (or, with none, for the rest), written by the model from the prefix: no tools offered,
    // no thinking, answered as a JSON array of strings.
    private List<string> Write(HttpClient http, DynamicPrefix prefix, string? tool, int count, CancellationToken cancel)
    {
        if (count <= 0)
        {
            return [];
        }
        if (SampleWriter is { } writer)
        {
            return writer(prefix, tool, count).Where(s => !string.IsNullOrWhiteSpace(s)).Distinct(StringComparer.Ordinal).Take(count).ToList();
        }
        var body = new JsonObject
        {
            ["model"] = _model.Id,
            ["messages"] = new JsonArray(
                new JsonObject { ["role"] = "system", ["content"] = "You write realistic test messages for an AI assistant." },
                new JsonObject { ["role"] = "user", ["content"] = WriterPrompt(prefix, tool, count) }),
            ["reasoning_effort"] = "none",
            ["temperature"] = 1.0,
            ["max_tokens"] = Math.Min(8192, 160 * count + 256),
        };
        try
        {
            using var answer = http.PostAsync("/v1/chat/completions", new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json"), cancel).GetAwaiter().GetResult();
            if (!answer.IsSuccessStatusCode)
            {
                return [];
            }
            using var doc = JsonDocument.Parse(answer.Content.ReadAsStringAsync(cancel).GetAwaiter().GetResult());
            string text = doc.RootElement.GetProperty("choices")[0].GetProperty("message").TryGetProperty("content", out var c) && c.ValueKind == JsonValueKind.String ? c.GetString()! : "";
            return WrittenMessages(text, count);
        }
        catch (Exception e) when (e is HttpRequestException or OperationCanceledException or JsonException or KeyNotFoundException or InvalidOperationException or IndexOutOfRangeException)
        {
            cancel.ThrowIfCancellationRequested();
            return [];
        }
    }

    /// <summary>The most characters of the system prompt a writer request shows.</summary>
    internal const int WriterSystemChars = 8000;

    internal static string WriterPrompt(DynamicPrefix prefix, string? tool, int count)
    {
        var b = new StringBuilder();
        b.Append("Here are the instructions an AI assistant works under, then the tools it can call.\n\n<instructions>\n");
        b.Append(prefix.System.Length > WriterSystemChars ? prefix.System[..WriterSystemChars] + "\n[...]" : prefix.System);
        b.Append("\n</instructions>\n\n<tools>\n");
        JsonNode? chosen = null;
        foreach (var t in prefix.Tools)
        {
            var f = t?["function"] ?? t;
            string? name = f?["name"]?.GetValue<string>();
            string description = f?["description"] is JsonValue d && d.TryGetValue(out string? text) ? text.ReplaceLineEndings(" ") : "";
            if (description.Length > 200)
            {
                description = description[..200] + "...";
            }
            b.Append("- ").Append(name).Append(description.Length > 0 ? ": " + description : "").Append('\n');
            if (name == tool)
            {
                chosen = t;
            }
        }
        b.Append("</tools>\n\n");
        b.Append(tool is not null
            ? $"Write {count} different messages that a user of this assistant might send, each of which needs the tool `{tool}`. Its definition:\n{chosen?.ToJsonString()}\n\n"
            : $"Write {count} different messages that a user of this assistant might send: a mix of requests for its other tools and messages that need no tool at all.\n\n");
        b.Append($"Vary the topic, the length and the wording, and use concrete values (names, numbers, dates, paths) rather than placeholders. Answer with a JSON array of {count} strings and nothing else.");
        return b.ToString();
    }

    /// <summary>The messages in a writer's answer: the strings of the first JSON array in it, distinct, at most
    /// <paramref name="count"/>; none when there is no array.</summary>
    internal static List<string> WrittenMessages(string text, int count)
    {
        int start = text.IndexOf('['), end = text.LastIndexOf(']');
        if (start < 0 || end <= start)
        {
            return [];
        }
        try
        {
            return JsonNode.Parse(text[start..(end + 1)]) is JsonArray array
                ? array.OfType<JsonValue>().Select(v => v.TryGetValue(out string? s) ? s.Trim() : null).OfType<string>()
                    .Where(s => s.Length > 0).Distinct(StringComparer.Ordinal).Take(count).ToList()
                : [];
        }
        catch (JsonException)
        {
            return [];
        }
    }
}
