using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text.Json.Nodes;

namespace Amql.Server;

/// <summary>
/// What the server is doing, kept in memory for <c>GET /amql/status</c>: the
/// requests in flight, the most recent finished ones (model, tokens, time to
/// first token, decode speed) and running totals per model. A monitor polls
/// it instead of reading the request log.
/// </summary>
public static class ServerStats
{
    private const int RecentCapacity = 200;

    private static readonly DateTime StartedUtc = DateTime.UtcNow;
    private static readonly AsyncLocal<RequestTrace?> CurrentTrace = new();
    private static readonly ConcurrentDictionary<long, RequestTrace> Active = new();
    private static readonly ConcurrentDictionary<string, ModelCounters> Models = new(StringComparer.Ordinal);
    private static readonly LinkedList<RequestTrace> Recent = new();
    private static long _nextId;
    private static long _requests, _failures, _promptTokensRead;

    /// <summary>Prompt tokens were computed (not found in a cache), for <c>totals.prompt_tokens_read</c>.</summary>
    internal static void PromptRead(int tokens) => Interlocked.Add(ref _promptTokensRead, tokens);

    private static readonly MinuteHistory History = new();

    /// <summary>What the machine and the requests in flight are at now, for the hour's history.</summary>
    internal static void Sample(double? gpuPercent, double? cpuPercent) =>
        History.Sampled(DateTime.UtcNow, Active.Values.Count(t => !IsPoll(t.Path) && t.HandedTo is null), gpuPercent, cpuPercent);

    /// <summary>The request this async flow serves, if it came through the server's pipeline.</summary>
    public static RequestTrace? Current => CurrentTrace.Value;

    /// <summary>The headers a client may name its request in, the first one sent winning.</summary>
    public static readonly string[] ClientIdHeaders = ["X-Request-Id", "X-Correlation-Id", "X-Client-Request-Id"];

    private const int ClientIdLimit = 128;

    /// <summary>The id a client gave its request, as the lists show it: trimmed, control characters dropped, at
    /// most 128 characters; null when it sent none.</summary>
    public static string? ClientIdOf(Microsoft.AspNetCore.Http.IHeaderDictionary headers)
    {
        foreach (string name in ClientIdHeaders)
        {
            if (headers.TryGetValue(name, out var values) && values.Count > 0 && values[0] is { } sent)
            {
                string id = new(sent.Trim().Where(c => !char.IsControl(c)).Take(ClientIdLimit).ToArray());
                if (id.Length > 0) return id;
            }
        }
        return null;
    }

    public static RequestTrace Begin(string method, string path, string? clientId = null, CancellationToken aborted = default)
    {
        var trace = new RequestTrace(Interlocked.Increment(ref _nextId), method, path) { ClientId = clientId, Aborted = aborted };
        Active[trace.Id] = trace;
        CurrentTrace.Value = trace;
        return trace;
    }

    public static void End(RequestTrace trace, int status)
    {
        trace.Finish(status);
        Active.TryRemove(trace.Id, out _);
        // Health, status and cluster polls are not activity worth counting or listing.
        if (IsPoll(trace.Path))
        {
            return;
        }
        Interlocked.Increment(ref _requests);
        if (status >= 500)
        {
            Interlocked.Increment(ref _failures);
        }
        History.Finished(trace.FinishedUtc ?? DateTime.UtcNow, trace.CompletionTokens, status >= 500);
        if (trace.Model is { } id)
        {
            var c = Models.GetOrAdd(id, _ => new ModelCounters());
            lock (c)
            {
                c.Requests++;
                c.PromptTokens += trace.PromptTokens;
                c.CachedTokens += trace.CachedTokens ?? 0;
                c.PromptsRead += trace.CachedTokens is null ? 0 : 1;
                c.PromptsHit += trace.CachedTokens > 0 ? 1 : 0;
                c.PromptTokensRead += trace.CachedTokens is null ? 0 : trace.PromptTokens;
                c.CompletionTokens += trace.CompletionTokens;
                c.GenerateSeconds += trace.GenerateSeconds;
                if (status >= 400) c.Errors++;
                c.LastUsedUtc = DateTime.UtcNow;
            }
        }
        lock (Recent)
        {
            Recent.AddFirst(trace);
            while (Recent.Count > RecentCapacity)
            {
                Recent.RemoveLast();
            }
        }
    }

    /// <summary>The status document: process, per-model totals, in-flight and recent requests. With
    /// <paramref name="clientId"/>, the two lists hold only the requests a client sent under that id, the recent
    /// ones out of all that are kept; the totals stay the server's.</summary>
    public static JsonObject Snapshot(IReadOnlyList<ServedModel> models, string? clientId = null)
    {
        var process = Process.GetCurrentProcess();
        var gc = GC.GetGCMemoryInfo();
        var now = DateTime.UtcNow;
        RequestTrace[] recent;
        lock (Recent)
        {
            recent = Recent.ToArray();
        }
        // Those a peer writes are its work, and listed apart.
        var going = Active.Values.Where(t => !IsPoll(t.Path)).OrderBy(t => t.StartedUtc).ToLookup(t => t.HandedTo is null);
        var active = going[true].ToArray();

        // Throughput over the last minute: completion tokens of requests that finished in it.
        var lastMinute = recent.Where(t => (now - t.FinishedUtc!.Value).TotalSeconds <= 60).ToArray();

        bool Asked(RequestTrace t) => clientId is null || t.ClientId == clientId;

        var modelArray = new JsonArray();
        foreach (var served in models)
        {
            ModelHost? m;
            ModelState state;
            Capability capabilities;
            IReadOnlyList<string> notes;
            string? error;
            string path;
            lock (served.Sync)
            {
                (m, state, capabilities, notes, error, path) =
                    (served.Host, served.State, served.Capabilities ?? Capability.None, served.Notes, served.Error, served.Host?.Path ?? served.Spec.Path);
            }
            var c = Models.GetOrAdd(served.Id, _ => new ModelCounters());
            JsonObject o;
            lock (c)
            {
                o = new JsonObject
                {
                    ["id"] = served.Id,
                    ["path"] = path,
                    ["state"] = ServerApp.StateName(state),
                    ["capabilities"] = new JsonArray(ServerApp.CapabilityNames(capabilities).Select(x => (JsonNode?)x).ToArray()),
                    ["requests"] = c.Requests,
                    ["errors"] = c.Errors,
                    ["prompt_tokens"] = c.PromptTokens,
                    ["completion_tokens"] = c.CompletionTokens,
                    // Prefix reuse: prompt tokens found in the KV cache, of the requests that went through it.
                    ["cached_tokens"] = c.CachedTokens,
                    ["cache_requests"] = c.PromptsRead,
                    ["cache_hits"] = c.PromptsHit,
                    ["cache_prompt_tokens"] = c.PromptTokensRead,
                    // Over the last few replies: a lifetime figure would mix prefill time and old runs in.
                    ["mean_decode_tps"] = MeanOfLast(recent, served.Id, t => t.DecodeTps()),
                    ["mean_prefill_tps"] = MeanOfLast(recent, served.Id, t => t.PrefillTps()),
                    ["last_used"] = c.LastUsedUtc?.ToString("O"),
                };
            }
            o["active"] = active.Count(t => t.Model == served.Id);
            if (error is not null)
            {
                o["error"] = error;
            }
            o["context_length"] = m?.Generator is { } g && g.ContextLength != int.MaxValue ? g.ContextLength : null;
            o["adapters"] = new JsonArray((m?.AdapterNames ?? []).Select(a => (JsonNode?)a).ToArray());
            o["notes"] = new JsonArray(notes.Select(n => (JsonNode?)n).ToArray());
            modelArray.Add(o);
        }

        return new JsonObject
        {
            ["started"] = StartedUtc.ToString("O"),
            ["uptime_seconds"] = Math.Round((now - StartedUtc).TotalSeconds),
            ["process"] = new JsonObject
            {
                ["pid"] = Environment.ProcessId,
                ["working_set_bytes"] = process.WorkingSet64,
                ["private_bytes"] = process.PrivateMemorySize64,
                ["managed_heap_bytes"] = gc.HeapSizeBytes,
                ["cpu_seconds"] = Math.Round(process.TotalProcessorTime.TotalSeconds, 1),
                ["threads"] = process.Threads.Count,
                ["gpu"] = Amql.Inference.CudaShim.Enabled,
            },
            ["totals"] = new JsonObject
            {
                ["requests"] = Interlocked.Read(ref _requests),
                ["failures"] = Interlocked.Read(ref _failures),
                ["requests_last_minute"] = lastMinute.Length,
                ["completion_tokens_last_minute"] = lastMinute.Sum(t => (long)t.CompletionTokens),
                // Counted as they are read, so a monitor sees a long prompt or a millisecond's embedding between two polls.
                ["prompt_tokens_read"] = Interlocked.Read(ref _promptTokensRead),
                ["prefill_tps_last_minute"] = SpeedOf(lastMinute),
            },
            ["history"] = History.ToJson(now),
            ["models"] = modelArray,
            ["active"] = new JsonArray(active.Where(Asked).Select(t => (JsonNode?)t.ToJson(now)).ToArray()),
            ["handed"] = new JsonArray(going[false].Where(Asked).Select(t => (JsonNode?)t.ToJson(now)).ToArray()),
            ["recent"] = new JsonArray(recent.Where(Asked).Take(50).Select(t => (JsonNode?)t.ToJson(now)).ToArray()),
        };
    }

    /// <summary>Prompt tokens a second while prompts were being read: the tokens of these requests over their reading time.</summary>
    private static double? SpeedOf(IEnumerable<RequestTrace> requests)
    {
        var (tokens, seconds) = (0L, 0.0);
        foreach (var t in requests)
        {
            if (t.PromptReading is { } r)
            {
                tokens += r.Tokens;
                seconds += r.Seconds;
            }
        }
        return seconds > 0 ? Math.Round(tokens / seconds, 0) : null;
    }

    private const int MeanOver = 5;

    private static double? MeanOfLast(RequestTrace[] recent, string model, Func<RequestTrace, double?> pick)
    {
        var values = recent.Where(t => t.Model == model && t.Status < 400)
            .Select(pick).OfType<double>().Take(MeanOver).ToArray();
        return values.Length == 0 ? null : Math.Round(values.Average(), 1);
    }

    private static bool IsPoll(string path) =>
        path.StartsWith("/amql", StringComparison.Ordinal) || path == McpRoutes.Path || path == "/health" || path == "/v1/models" ||
        path == "/v1/cluster" || path == "/v1/cluster/probe";

    private sealed class ModelCounters
    {
        public long Requests, Errors, PromptTokens, CompletionTokens;
        public long CachedTokens, PromptsRead, PromptsHit, PromptTokensRead;
        public double GenerateSeconds;
        public DateTime? LastUsedUtc;
    }
}

/// <summary>One request as the monitor sees it.</summary>
public sealed class RequestTrace
{
    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private double? _firstTokenSeconds, _generateStartSeconds, _generateEndSeconds;
    private int _streamed;

    public RequestTrace(long id, string method, string path)
    {
        Id = id;
        Method = method;
        Path = path;
    }

    public long Id { get; }

    /// <summary>The id the client gave the request in a header (<see cref="ServerStats.ClientIdHeaders"/>), if it sent one.</summary>
    public string? ClientId { get; init; }

    /// <summary>Cancelled when the client leaves (a reply's own token is cancelled as well when a call ends its turn).</summary>
    internal CancellationToken Aborted { get; init; }
    public string Method { get; }
    public string Path { get; }
    public DateTime StartedUtc { get; } = DateTime.UtcNow;
    public DateTime? FinishedUtc { get; private set; }
    public int Status { get; private set; }
    public double Seconds { get; private set; }

    /// <summary>The model the request was routed to.</summary>
    public string? Model { get; set; }

    /// <summary>The peer that writes the reply (<see cref="ReplyPeers"/>), which counts its tokens; null when this server does.</summary>
    public string? HandedTo { get; set; }
    public int PromptTokens { get; set; }
    public int CompletionTokens { get; set; }

    /// <summary>Prompt tokens found in the KV cache (prefix reuse) instead of read; null where the path
    /// that served it has no cache.</summary>
    public int? CachedTokens { get; private set; }

    /// <summary>The batch admitted the prompt with <paramref name="tokens"/> of it already cached.</summary>
    public void Cached(int tokens) => CachedTokens = (CachedTokens ?? 0) + tokens;
    public string? FinishReason { get; set; }

    /// <summary>Seconds spent generating (first prompt token in to last token out).</summary>
    public double GenerateSeconds =>
        _generateStartSeconds is { } s && _generateEndSeconds is { } e ? e - s : 0;

    public void GenerateStarted() => _generateStartSeconds ??= _clock.Elapsed.TotalSeconds;

    private long _indexTicks, _verifyTicks, _trainingTicks, _loadTicks;
    private int _indexed, _indexReused, _drafted, _accepted;
    internal double? PreparationMs { get; set; }

    internal void Indexed(int reused, int added, long ticks)
    {
        _indexTicks += ticks;
        _indexReused += reused;
        _indexed += added;
    }

    internal void Verified(int drafted, int accepted, long ticks)
    {
        _drafted += drafted;
        _accepted += accepted;
        _verifyTicks += ticks;
    }

    internal void Training(long ticks) => _trainingTicks += ticks;
    internal void AdapterLoaded(long ticks) => _loadTicks += ticks;
    private static double Ms(long ticks) => Math.Round(ticks * 1000.0 / Stopwatch.Frequency, 3);

    internal void AddWorkMetrics(JsonObject metrics)
    {
        metrics["prompt_prepare_ms"] = PreparationMs;
        metrics["adapter_load_ms"] = Ms(_loadTicks);
        metrics["copy_index_ms"] = Ms(_indexTicks);
        metrics["copy_index_reused_tokens"] = _indexReused;
        metrics["copy_index_added_tokens"] = _indexed;
        metrics["drafted_tokens"] = _drafted;
        metrics["accepted_drafts"] = _accepted;
        metrics["verify_ms"] = Ms(_verifyTicks);
        metrics["training_overlap_ms"] = Ms(_trainingTicks);
    }

    private double? _queued, _queueSeconds;
    private JsonObject? _decision;

    internal void DecisionTiming(double prepare, double queue, double cache, double forward, double answer,
        string device, bool independent)
    {
        _queueSeconds = queue / 1000;
        _decision = new JsonObject
        {
            ["device"] = device,
            ["independent"] = independent,
            ["prepare_ms"] = Math.Round(prepare, 3),
            ["cache_ms"] = Math.Round(cache, 3),
            ["forward_ms"] = Math.Round(forward, 3),
            ["answer_ms"] = Math.Round(answer, 3),
        };
    }
    internal string? CacheGeneration { get; private set; }
    internal void Queued() => _queued = _clock.Elapsed.TotalSeconds;
    internal void Admitted(string generation)
    {
        CacheGeneration = generation;
        if (_queued is { } queued)
        {
            _queueSeconds = (_queueSeconds ?? 0) + _clock.Elapsed.TotalSeconds - queued;
            _queued = null;
        }
    }

    private static double? Milliseconds(double? seconds) =>
        seconds is { } s ? Math.Round(s * 1000, 3) : null;

    internal double? QueueMs => Milliseconds(_queueSeconds);
    internal double? PrefillMs => Milliseconds(_readEndSeconds - _readStartSeconds);
    internal double? FirstTokenMs => Milliseconds(_firstTokenSeconds - _generateStartSeconds);
    private double? _readStartSeconds, _readEndSeconds;
    private int _promptLength, _promptRead;

    /// <summary>The batch began reading the prompt (after any wait for its turn).</summary>
    public void ReadStarted(int promptLength)
    {
        _promptLength = promptLength;
        _readStartSeconds ??= _clock.Elapsed.TotalSeconds;
    }

    /// <summary>A slice of the prompt was read.</summary>
    public void Read(int tokens)
    {
        Interlocked.Add(ref _promptRead, tokens);
        ServerStats.PromptRead(tokens);
        _readEndSeconds = _clock.Elapsed.TotalSeconds;
    }

    /// <summary>The prompt tokens read and the time that took; null where the reading was not timed.</summary>
    internal (int Tokens, double Seconds)? PromptReading =>
        _promptRead > 0 && _readEndSeconds - _readStartSeconds is { } s and > 0 ? (_promptRead, s) : null;

    /// <summary>Prompt tokens read per second: measured from the slices when the batch read it,
    /// else the whole prompt over the time to first token.</summary>
    public double? PrefillTps()
    {
        if (_readStartSeconds is { } rs && _promptRead > 0)
        {
            double end = _readEndSeconds is { } re && (_firstTokenSeconds is not null || FinishedUtc is not null)
                ? re
                : _clock.Elapsed.TotalSeconds;
            // A short embedding takes under a millisecond; the stopwatch resolves it.
            return end > rs ? Math.Round(_promptRead / (end - rs), 0) : null;
        }
        return _firstTokenSeconds is { } f && _generateStartSeconds is { } g && f - g > 0.001 && PromptTokens > 0
            ? Math.Round(PromptTokens / (f - g), 0)
            : null;
    }

    /// <summary>Output tokens per second after the first, so prefill is not in it.</summary>
    public double? DecodeTps()
    {
        int tokens = FinishedUtc is null ? Math.Max(CompletionTokens, _streamed) : CompletionTokens;
        double? end = _generateEndSeconds ?? (FinishedUtc is null ? _clock.Elapsed.TotalSeconds : null);
        return _firstTokenSeconds is { } first && end is { } last && last - first > 0.05 && tokens > 1
            ? Math.Round((tokens - 1) / (last - first), 1)
            : null;
    }

    /// <summary>A piece of the reply came out: the first marks time to first token.</summary>
    public void Delta()
    {
        _firstTokenSeconds ??= _clock.Elapsed.TotalSeconds;
        Interlocked.Increment(ref _streamed);
    }

    public void GenerateFinished(int promptTokens, int completionTokens, string finish)
    {
        _generateEndSeconds = _clock.Elapsed.TotalSeconds;
        if (_readStartSeconds is null && CachedTokens is null && HandedTo is null)
        {
            ServerStats.PromptRead(promptTokens);   // a path that reads the prompt whole, without saying when
        }
        PromptTokens += promptTokens;
        CompletionTokens += completionTokens;
        FinishReason = finish;
    }

    internal void Finish(int status)
    {
        Status = status;
        Seconds = _clock.Elapsed.TotalSeconds;
        FinishedUtc = DateTime.UtcNow;
        _generateEndSeconds ??= _generateStartSeconds is null ? null : Seconds;
    }

    internal JsonObject ToJson(DateTime now)
    {
        double elapsed = FinishedUtc is null ? _clock.Elapsed.TotalSeconds : Seconds;
        int tokens = FinishedUtc is null ? Math.Max(CompletionTokens, _streamed) : CompletionTokens;
        double? decodeTps = DecodeTps();
        double? prefillTps = PrefillTps();
        var metrics = new JsonObject
        {
            ["id"] = Id,
            ["method"] = Method,
            ["path"] = Path,
            ["model"] = Model,
            ["started"] = StartedUtc.ToString("O"),
            ["seconds"] = Math.Round(elapsed, 3),
            ["status"] = FinishedUtc is null ? null : Status,
            ["prompt_tokens"] = PromptTokens,
            ["completion_tokens"] = tokens,
            ["ttft_seconds"] = _firstTokenSeconds is { } t && _generateStartSeconds is { } s ? Math.Round(t - s, 3) : null,
            ["decode_tps"] = decodeTps,
            ["prefill_tps"] = prefillTps,
            ["queue_ms"] = QueueMs,
            ["prefill_ms"] = PrefillMs,
            ["cache_generation"] = CacheGeneration,
            ["prompt_length"] = _promptLength > 0 ? _promptLength : null,
            ["prompt_read"] = _promptRead > 0 ? _promptRead : null,
            ["cached_tokens"] = CachedTokens,
            ["finish_reason"] = FinishReason,
        };
        if (_decision is not null) metrics["decision"] = _decision.DeepClone();
        if (HandedTo is not null)
        {
            metrics["handed_to"] = HandedTo;
        }
        if (ClientId is not null)
        {
            metrics["client_request_id"] = ClientId;
        }
        AddWorkMetrics(metrics);
        return metrics;
    }
}
