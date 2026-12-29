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
// brings it. That request's exact system prompt and tools are kept by the bake for as long as it runs: the static part
// the adapter is to carry, so that a request on the prefix is served without either in its prompt. The user turns come
// from elsewhere: opening turns of a public post-training set (the model's example source, Tulu 3 by default), and
// requests the model writes for each of the prefix's tools. The model answers every one with the full prompt through
// the server's own chat route, so the adapter learns the model's own replies and nothing else. Nothing a client sent
// beyond the prefix is used, and none of the samples is written anywhere.

/// <summary>What a bake from samples is for: the prefix as it came, the tools to write requests for (the most called
/// first), and the thinking and template variables of the request that brought it, which every sample is sent with.</summary>
internal sealed record DynamicSamplePlan(DynamicPrefix Prefix, IReadOnlyList<string> Tools, bool Thinking, IReadOnlyDictionary<string, JsonElement> Variables);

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

    /// <summary>Opening turns drawn from the example source (<see cref="ExamplesSource"/>) for each bake.</summary>
    public int SampleGeneral { get; internal set; } = 128;

    /// <summary>Requests the model writes for each of the prefix's tools.</summary>
    public int SamplePerTool { get; internal set; } = 24;

    /// <summary>The most tools a prefix may have for its whole prompt to be baked: requests are written for every one of
    /// them, and each must be called in the samples (<see cref="DynamicBakeSettings.MinPerTool"/>).</summary>
    public int SampleMaxTools { get; internal set; } = 48;

    /// <summary>Messages the model writes for this assistant that need no tool.</summary>
    public int SampleOthers { get; internal set; } = 32;

    /// <summary>Rounds of answers a sample conversation may run to: 1 is first turns only; each further round takes up to
    /// <see cref="SampleContinue"/> of the last round's conversations one turn on (the model writes the tool results of
    /// their calls, or the user's next message after a plain reply) and answers again. A version of the whole prompt
    /// serves requests up to the depth it was trained on.</summary>
    public int SampleRounds { get; internal set; } = 4;

    /// <summary>Conversations taken one turn further in each round after the first.</summary>
    public int SampleContinue { get; internal set; } = 96;

    /// <summary>Tests: writes a tool's result (prefix, tool, arguments) or the user's next message (prefix, null, the
    /// conversation) in place of the model.</summary>
    internal Func<DynamicPrefix, string?, JsonNode, string?>? SampleContinuer { get; set; }

    /// <summary>The most tokens a sample reply may take; one cut off is not used.</summary>
    public int SampleMaxTokens { get; internal set; } = 2048;

    /// <summary>Where the opening turns come from (<c>"dynamic_examples"</c> per model, <c>--dynamic-examples</c>): a Hugging
    /// Face dataset or a local file or folder, streamed; <see cref="DynamicExampleTurns.None"/> uses none.</summary>
    public string ExamplesSource { get; internal set; } = DynamicExampleTurns.DefaultSource;

    /// <summary>See <see cref="DynamicAdapterSettings.KeepSamples"/>; null keeps nothing.</summary>
    public string? KeepSamplesDir { get; internal set; }

    // A bake's samples saved for replay, when the server keeps them (development only). A failure to save is logged and
    // does not stop the bake.
    internal DynamicSampled Kept(DynamicSampled sampled, string bake, TextWriter o)
    {
        if (KeepSamplesDir is not { } dir || sampled.Candidates.Count == 0)
        {
            return sampled;
        }
        try
        {
            Directory.CreateDirectory(dir);
            string name = $"{sampled.Prefix.Hash}-{bake}-{DateTime.UtcNow:yyyyMMddTHHmmss}.jsonl";
            DynamicSampleFile.Write(Path.Combine(dir, name), sampled);
            o.WriteLine($"  sample: kept as {name} in {dir} (--dynamic-keep-samples)");
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            o.WriteLine($"  sample: not kept: {e.Message}");
        }
        return sampled;
    }

    /// <summary>A saved sample set to replay, by its file name in <see cref="KeepSamplesDir"/> (no folder: nothing else
    /// on the machine can be read this way). Refused when the server keeps no samples.</summary>
    internal DynamicSampled ReplaySamples(string name)
    {
        if (KeepSamplesDir is not { } dir)
        {
            throw new ApiException(409, "replaying a saved sample set needs a server started with --dynamic-keep-samples <dir> (development only)",
                code: "dynamic_samples_not_kept", param: "samples_file");
        }
        if (name.Length == 0 || name != Path.GetFileName(name) || name.Contains("..", StringComparison.Ordinal) ||
            name.Contains(':') || !name.EndsWith(".jsonl", StringComparison.OrdinalIgnoreCase))
        {
            throw new ApiException(400, "'samples_file' is the name of a .jsonl file in the server's --dynamic-keep-samples folder, with no folder", param: "samples_file");
        }
        string path = Path.Combine(dir, name);
        if (!File.Exists(path))
        {
            throw new ApiException(404, $"no saved sample set {name}", code: "dynamic_samples_not_found", param: "samples_file");
        }
        try
        {
            return DynamicSampleFile.Read(path);
        }
        catch (Exception e) when (e is FormatException or System.Text.Json.JsonException or InvalidOperationException or IOException or
                                     ArgumentException or NullReferenceException or UnauthorizedAccessException)
        {
            throw new ApiException(400, $"{name}: {e.Message}", param: "samples_file");
        }
    }

    /// <summary>Records read from the example source to fill its pool (once per source and process).</summary>
    public int ExamplesScan { get; internal set; } = 20000;

    /// <summary>Opening turns the pool keeps, drawn from for each bake.</summary>
    public int ExamplesKeep { get; internal set; } = 4000;

    // The pools of opening turns, by source: public data, kept in memory for the process. A source that could not be
    // read is tried again at the next bake.
    private static readonly Dictionary<string, List<string>> s_pools = new(StringComparer.Ordinal);
    private static readonly object s_poolLock = new();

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

    /// <summary>Whether auto mode bakes from samples of the prompt (the default); false (tests) keeps it to the old bakes
    /// from held candidates, which train on clients' turns.</summary>
    internal bool SampleBakes { get; set; } = true;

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
    /// <see cref="SampleRetry"/>, and its active version does not already carry the whole prefix. Never throws.
    /// </summary>
    private void MaybeSample(DynamicPrefix prefix, bool thinking, IReadOnlyDictionary<string, JsonElement> variables)
    {
        if (Mode != DynamicAdapterMode.Auto || _self is null || !SampleBakes)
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
                if (Store.Active(prefix.Hash) is { } active && BakedTools.IsWhole(prefix.Hash, active.BakedTools))
                {
                    return;
                }
                if (WholeRefusal(prefix, SampleMaxTools) is { } why)
                {
                    Store.ScheduleSample(prefix.Hash, now + SampleRetry, failures);
                    Log($"dynamic adapters: prefix {prefix.Hash} seen {Store.Counts(prefix.Hash)?.Seen} times, not baked: {why}");
                    return;
                }
                // The tools the traffic calls most come first (single calls counted on disk), then the rest by name.
                var seen = DynamicBake.Promote(prefix, Store.Scenarios(prefix.Hash), null, 0).SeenByTool;
                var tools = prefix.ToolNames.Distinct(StringComparer.Ordinal)
                    .OrderByDescending(t => seen.GetValueOrDefault(t)).ThenBy(t => t, StringComparer.Ordinal).ToList();
                Store.ScheduleSample(prefix.Hash, now + SampleGuard, failures);
                Log($"dynamic adapters: prefix {prefix.Hash} seen {Store.Counts(prefix.Hash)?.Seen} times: baking its whole prompt ({prefix.ToolNames.Count} tools) from samples");
                StartBake(AutoBake with { Force = false, DryRun = false, Activate = true }, [prefix.Hash], "sampled",
                    sample: new DynamicSamplePlan(prefix, tools, thinking, new Dictionary<string, JsonElement>(variables, StringComparer.Ordinal)));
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

    /// <summary>Why the whole prompt of <paramref name="prefix"/> cannot be baked, or null: more tools than requests are
    /// written for, or a tool whose name is a reserved mark.</summary>
    internal static string? WholeRefusal(DynamicPrefix prefix, int maxTools)
    {
        int tools = prefix.ToolNames.Distinct(StringComparer.Ordinal).Count();
        if (tools > maxTools)
        {
            return $"it has {tools} tools, more than the {maxTools} a bake of the whole prompt covers";
        }
        return prefix.ToolNames.Any(n => n == BakedTools.WholePrefix || BakedTools.IsHash(n)) ? "a tool's name is a reserved mark" : null;
    }

    private string ShowTools(string prefixHash, IEnumerable<string> tools) =>
        string.Join(", ", Store.InMemory ? BakedTools.Tokens(prefixHash, tools.ToList()) : tools);

    /// <summary>
    /// The bake's examples: opening turns drawn from the example source, requests the model writes for each of the
    /// prefix's tools and messages that need none, each answered by this server with the prefix's exact system prompt and
    /// tools, the replies that would be recorded kept (on the bake's thread). The adapter is to carry the whole prefix;
    /// the head the gate verifies is every single call of one of its tools.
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
            if (General(SampleGeneral, o, cancel) is not { } general)
            {
                // A source was named and gave nothing: a bake without the general turns could lose what the system
                // prompt does for them, unmeasured. Tried again on the shorter schedule.
                return new DynamicSampled(prefix, [], WholePromotion(prefix, []));
            }
            o.WriteLine($"  sample: {general.Count} opening turns from {(IsNone(ExamplesSource) ? "no example source" : ExamplesSource)}");
            asks.AddRange(general);
            foreach (string tool in plan.Tools)
            {
                var written = Write(http, prefix, tool, SamplePerTool, cancel);
                o.WriteLine($"  sample: {written.Count} requests written for {ShowTools(prefix.Hash, [tool])}");
                asks.AddRange(written);
            }
            if (SampleOthers > 0)
            {
                var written = Write(http, prefix, null, SampleOthers, cancel);
                o.WriteLine($"  sample: {written.Count} messages written that need no tool");
                asks.AddRange(written);
            }
            asks = asks.Distinct(StringComparer.Ordinal).ToList();
            int failed = 0;
            // Round one answers each turn alone; each later round takes some of the last round's conversations one turn
            // further, as a client's agent loop would: the calls' results (written by the model) or the user's next
            // message, then the model's answer again, always with the full prompt.
            var conversations = asks.Select(a => new JsonArray(new JsonObject { ["role"] = "user", ["content"] = a })).ToList();
            var random = new Random();
            for (int round = 1; round <= Math.Max(1, SampleRounds) && conversations.Count > 0; round++)
            {
                var answered = new System.Collections.Concurrent.ConcurrentBag<(JsonArray Conversation, JsonObject Reply)>();
                try
                {
                    Parallel.ForEach(conversations, new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, SampleParallel), CancellationToken = cancel }, conversation =>
                    {
                        if (Answer(http, plan, SampleTag(id), conversation, cancel) is { } reply)
                        {
                            answered.Add((conversation, reply));
                        }
                        else
                        {
                            Interlocked.Increment(ref failed);
                        }
                    });
                }
                catch (OperationCanceledException) when (cancel.IsCancellationRequested)
                {
                }
                cancel.ThrowIfCancellationRequested();
                if (round > 1)
                {
                    o.WriteLine($"  sample: round {round}: {conversations.Count} conversations taken a turn further, {answered.Count} answered");
                }
                if (round == Math.Max(1, SampleRounds))
                {
                    break;
                }
                // Half calls (the agent loop's turns) and half plain replies (a user's follow-up), to SampleContinue; one
                // kind short of its half leaves the rest to the other. Only replies the sink would keep go on.
                var usable = answered.Where(x => Continuable(prefix, x.Reply)).OrderBy(_ => random.Next()).ToList();
                var withCalls = usable.Where(x => x.Reply["message"]?["tool_calls"] is JsonArray { Count: > 0 }).ToList();
                var plainOnes = usable.Except(withCalls).ToList();
                int room = Math.Max(0, SampleContinue), half = room / 2;
                int takeCalls = Math.Min(withCalls.Count, Math.Max(half, room - plainOnes.Count));
                var next = withCalls.Take(takeCalls).Concat(plainOnes.Take(room - takeCalls)).ToList();
                var further = new System.Collections.Concurrent.ConcurrentBag<JsonArray>();
                try
                {
                    Parallel.ForEach(next, new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, SampleParallel), CancellationToken = cancel }, x =>
                    {
                        if (Continue(prefix, x.Conversation, x.Reply, (tool, about, prompt) =>
                                SampleContinuer is { } w ? w(prefix, tool, about) : WriteText(http, prompt, cancel)) is { } longer)
                        {
                            further.Add(longer);
                        }
                    });
                }
                catch (OperationCanceledException) when (cancel.IsCancellationRequested)
                {
                }
                cancel.ThrowIfCancellationRequested();
                conversations = further.ToList();
            }
            var candidates = sink.Candidates();
            string skipped = sink.SkippedText();
            o.WriteLine($"  sample: {sink.Answered} answered with the full prompt, {candidates.Count} kept" +
                        (skipped.Length > 0 ? $"; not kept: {skipped}" : "") + (failed > 0 ? $"; {failed} requests failed" : ""));
            return new DynamicSampled(prefix, candidates, WholePromotion(prefix, candidates));
        }
        finally
        {
            _sinks.TryRemove(id, out _);
        }
    }

    /// <summary>What a bake of the whole prefix bakes (<see cref="BakedTools.WholePrefix"/>), and its head: the scenarios
    /// of the samples whose reply is one call of a tool the prefix offers.</summary>
    internal static DynamicPromotion WholePromotion(DynamicPrefix prefix, IReadOnlyList<DynamicCandidate> candidates)
    {
        var offered = prefix.ToolNames.ToHashSet(StringComparer.Ordinal);
        var seen = new Dictionary<string, long>(StringComparer.Ordinal);
        var head = new HashSet<string>(StringComparer.Ordinal);
        foreach (var c in candidates)
        {
            if (DynamicBake.SingleCallTool(c.Label, c.Calls) is { } tool && offered.Contains(tool))
            {
                seen[tool] = seen.GetValueOrDefault(tool) + 1;
                head.Add(c.Scenario);
            }
        }
        return new DynamicPromotion([BakedTools.WholePrefix], seen, head);
    }

    private static bool IsNone(string source) => source.Trim().Length == 0 || source.Trim().Equals(DynamicExampleTurns.None, StringComparison.OrdinalIgnoreCase);

    // Opening turns for one bake, drawn from the example source's pool (read once per source and process, and kept only
    // when it gave turns). None when the source is "none"; null when it was named but cannot be read or gave no turn
    // (logged; it is tried again at the next bake).
    private List<string>? General(int count, TextWriter o, CancellationToken cancel)
    {
        string source = ExamplesSource.Trim();
        if (count <= 0 || IsNone(source))
        {
            return [];
        }
        List<string>? pool;
        lock (s_poolLock)
        {
            s_pools.TryGetValue(source, out pool);
        }
        if (pool is null)
        {
            try
            {
                pool = DynamicExampleTurns.Load(source, ExamplesScan, ExamplesKeep, Environment.TickCount, note => o.WriteLine($"  sample: {note}"), cancel);
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                o.WriteLine($"  sample: the example source {source} could not be read ({e.Message}): nothing baked this time");
                return null;
            }
            if (pool.Count == 0)
            {
                o.WriteLine($"  sample: the example source {source} gave no opening turn (no chat or text column it knows): nothing baked this time");
                return null;
            }
            lock (s_poolLock)
            {
                s_pools[source] = pool;
            }
        }
        return DynamicExampleTurns.Draw(pool, count, Random.Shared);
    }

    // One sample: the prefix's system prompt and tools exactly, then the conversation (no system message), with the
    // thinking and template variables of the request that started the bake. Its reply reaches the sink through the
    // normal reply path, so it is kept or skipped as a client's would be. Returns the response's choice (its message and
    // finish reason), or null when it could not be had; a cancel is the caller's to see.
    private JsonObject? Answer(HttpClient http, DynamicSamplePlan plan, string tag, JsonArray conversation, CancellationToken cancel)
    {
        var prefix = plan.Prefix;
        var messages = new JsonArray();
        if (prefix.System.Length > 0)
        {
            messages.Add(new JsonObject { ["role"] = "system", ["content"] = prefix.System });
        }
        foreach (var m in conversation)
        {
            messages.Add(m?.DeepClone());
        }
        var body = new JsonObject
        {
            ["model"] = _model.Id,
            ["messages"] = messages,
            ["tools"] = prefix.Tools.DeepClone(),
            ["max_tokens"] = SampleMaxTokens,
            // Greedy: the adapter is to give what the model gives with the full prompt, and the gate measures how far
            // its own greedy reply follows that one.
            ["temperature"] = 0,
            ["chat_template_kwargs"] = SampleKwargs(plan.Thinking, plan.Variables),
            [SampleField] = tag,
        };
        try
        {
            using var answer = http.PostAsync("/v1/chat/completions", new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json"), cancel).GetAwaiter().GetResult();
            if (!answer.IsSuccessStatusCode)
            {
                return null;
            }
            return JsonNode.Parse(answer.Content.ReadAsStringAsync(cancel).GetAwaiter().GetResult())?["choices"]?[0]?.DeepClone() as JsonObject;
        }
        catch (Exception e) when (e is HttpRequestException or OperationCanceledException or JsonException or InvalidOperationException)
        {
            return null;
        }
    }

    /// <summary>The most characters of a written tool result.</summary>
    internal const int ResultChars = 3000;

    // The conversation one turn on: the reply as a client sends it back (its text and calls, no reasoning), then each
    // call's result, written by the model, or after a plain reply the user's next message. Null when nothing was written.
    // Whether a sample's reply goes on to a further turn: finished, and each call fitting its tool's schema (a reply the
    // sink skipped is not made history for the samples it keeps).
    internal static bool Continuable(DynamicPrefix prefix, JsonObject choice)
    {
        if (choice["finish_reason"] is not JsonValue f || !f.TryGetValue(out string? finish) || finish is not ("stop" or "tool_calls"))
        {
            return false;
        }
        if (choice["message"]?["tool_calls"] is not JsonArray calls)
        {
            return true;
        }
        foreach (var call in calls)
        {
            if (call?["function"]?["name"] is not JsonValue n || !n.TryGetValue(out string? name))
            {
                return false;
            }
            string arguments = call["function"]!["arguments"] is JsonValue v && v.TryGetValue(out string? text) ? text
                : call["function"]!["arguments"]?.ToJsonString() ?? "{}";
            if (ToolCallCheck.Problem(prefix.Tools, name, arguments) is not null)
            {
                return false;
            }
        }
        return true;
    }

    // write(tool, about, prompt): a tool's result (tool, its arguments) or the user's next message (null, the conversation).
    internal static JsonArray? Continue(DynamicPrefix prefix, JsonArray conversation, JsonObject choice, Func<string?, JsonNode, string, string?> write)
    {
        if (choice["message"] is not JsonObject message)
        {
            return null;
        }
        var longer = (JsonArray)conversation.DeepClone();
        var back = new JsonObject { ["role"] = "assistant", ["content"] = message["content"]?.DeepClone() ?? "" };
        var calls = message["tool_calls"] as JsonArray;
        if (calls is { Count: > 0 })
        {
            back["tool_calls"] = calls.DeepClone();
        }
        longer.Add(back);
        if (calls is { Count: > 0 })
        {
            foreach (var call in calls)
            {
                string? callId = call?["id"] is JsonValue idValue && idValue.TryGetValue(out string? idText) ? idText : null;
                string? name = call?["function"]?["name"] is JsonValue nameValue && nameValue.TryGetValue(out string? nameText) ? nameText : null;
                if (name is null)
                {
                    return null;
                }
                JsonNode args = call!["function"]!["arguments"] is JsonValue v && v.TryGetValue(out string? text)
                    ? (TryParse(text) ?? JsonValue.Create(text)) : call["function"]!["arguments"]?.DeepClone() ?? new JsonObject();
                string? result = write(name, args, ResultPrompt(prefix, name, args, conversation));
                if (string.IsNullOrWhiteSpace(result))
                {
                    return null;
                }
                longer.Add(new JsonObject
                {
                    ["role"] = "tool", ["tool_call_id"] = callId, ["name"] = name,
                    ["content"] = result.Length > ResultChars ? result[..ResultChars] : result,
                });
            }
            return longer;
        }
        string? user = write(null, longer, FollowUpPrompt(prefix, longer));
        if (string.IsNullOrWhiteSpace(user))
        {
            return null;
        }
        longer.Add(new JsonObject { ["role"] = "user", ["content"] = user.Trim() });
        return longer;

        static JsonNode? TryParse(string text)
        {
            try
            {
                return JsonNode.Parse(text);
            }
            catch (JsonException)
            {
                return null;
            }
        }
    }

    // A writer request's text answer (no tools, no thinking), or null.
    private string? WriteText(HttpClient http, string prompt, CancellationToken cancel)
    {
        var body = new JsonObject
        {
            ["model"] = _model.Id,
            ["messages"] = new JsonArray(
                new JsonObject { ["role"] = "system", ["content"] = "You play the other side of a conversation with an AI assistant, realistically and briefly." },
                new JsonObject { ["role"] = "user", ["content"] = prompt }),
            ["reasoning_effort"] = "none",
            ["temperature"] = 1.0,
            ["max_tokens"] = 1024,
        };
        try
        {
            using var answer = http.PostAsync("/v1/chat/completions", new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json"), cancel).GetAwaiter().GetResult();
            if (!answer.IsSuccessStatusCode)
            {
                return null;
            }
            var choice = JsonNode.Parse(answer.Content.ReadAsStringAsync(cancel).GetAwaiter().GetResult())?["choices"]?[0];
            return choice?["finish_reason"]?.GetValue<string>() == "stop" ? choice["message"]?["content"]?.GetValue<string>()?.Trim() : null;
        }
        catch (Exception e) when (e is HttpRequestException or OperationCanceledException or JsonException or InvalidOperationException)
        {
            cancel.ThrowIfCancellationRequested();
            return null;
        }
    }

    internal static string ResultPrompt(DynamicPrefix prefix, string tool, JsonNode arguments, JsonArray conversation)
    {
        JsonNode? definition = prefix.Tools.FirstOrDefault(t => ScenarioHash.ToolName(t) == tool);
        string asked = conversation.LastOrDefault(m => m?["role"]?.GetValue<string>() == "user")?["content"]?.ToString() ?? "";
        return $"An AI assistant called the tool `{tool}` to help with this request:\n<request>\n{Cut(asked, 2000)}\n</request>\n\n" +
               $"The tool's definition:\n{definition?.ToJsonString()}\n\nThe call's arguments:\n{arguments.ToJsonString()}\n\n" +
               "Write what the tool returns for this call, as the tool itself would: realistic and specific, usually JSON, " +
               $"at most {ResultChars / 2} characters. Sometimes a real tool reports an error or finds nothing; do that about one time in eight. " +
               "Answer with the result alone.";
    }

    internal static string FollowUpPrompt(DynamicPrefix prefix, JsonArray conversation)
    {
        var b = new StringBuilder("Here is a conversation between a user and an AI assistant so far:\n<conversation>\n");
        foreach (var m in conversation.TakeLast(6))
        {
            b.Append(m?["role"]?.GetValue<string>()).Append(": ").Append(Cut(m?["content"]?.ToString() ?? "", 1500)).Append("\n\n");
        }
        b.Append("</conversation>\n\nWrite the user's next message: a natural follow-up (a further question, a correction, a related request, or thanks with a new ask). Answer with the message alone.");
        return b.ToString();
    }

    private static string Cut(string text, int chars) => text.Length > chars ? text[..chars] + " [...]" : text;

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
    // A writer often gives fewer than asked (a short array, a cut-off answer): it is asked again for the rest, up to
    // three times.
    private List<string> Write(HttpClient http, DynamicPrefix prefix, string? tool, int count, CancellationToken cancel)
    {
        var written = new List<string>();
        for (int attempt = 0; attempt < 3 && written.Count < count; attempt++)
        {
            foreach (string m in WriteOnce(http, prefix, tool, count - written.Count, cancel))
            {
                if (!written.Contains(m, StringComparer.Ordinal))
                {
                    written.Add(m);
                }
            }
        }
        return written.Take(count).ToList();
    }

    private List<string> WriteOnce(HttpClient http, DynamicPrefix prefix, string? tool, int count, CancellationToken cancel)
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
            : $"Write {count} different messages that a user of this assistant might send that need no tool: questions about what it does or knows, and requests it answers directly.\n\n");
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
