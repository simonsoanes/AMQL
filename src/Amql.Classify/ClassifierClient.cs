using System.Globalization;
using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Classify;

/// <summary>A model an AMQL server lists at <c>GET /v1/models</c>: its id, its <c>state</c> (loaded, unloaded,
/// loading, …) and its <c>capabilities</c>; <see cref="CanClassify"/> when they hold <c>classification</c>
/// (<c>POST /v1/classify</c>), <see cref="CanDecide"/> when they hold <c>decisions</c> (<c>POST /v1/decisions</c>).</summary>
public sealed record ServerModel(string Id, string? State, IReadOnlyList<string> Capabilities)
{
    public bool CanClassify => Capabilities.Contains("classification");
    public bool CanDecide => Capabilities.Contains("decisions");
}

/// <summary>
/// Asks an AMQL server for decisions on rows: <c>POST /v1/classify</c> with the rows of a request as an array of
/// <c>{ "text" }</c> or <c>{ "premise", "hypothesis" }</c>, or <c>POST /v1/decisions</c> one row a request, with
/// <c>Authorization: Bearer</c> when there is a key. A request that fails is tried again <see cref="ClassifierSpec.Retries"/>
/// times with exponential back-off (from <see cref="BaseDelay"/>, doubling, at most <see cref="MaxDelay"/>, or the
/// server's Retry-After when longer) when it timed out, could not connect, or got 408, 429 or a 5xx; any other 4xx
/// is not tried again. A batch the server refuses outright (a 4xx, a 500, or a reply that does not fit) is split and
/// its rows asked one at a time, so one bad row does not fail its neighbours. Never throws for a failed request: each
/// row's <see cref="Decision"/> carries the error.
/// </summary>
public sealed class ClassifierClient
{
    private readonly HttpClient _http;
    private readonly ClassifierSpec _spec;
    private readonly string? _apiKey;
    private readonly Template? _text;
    private readonly Template? _premise;
    private readonly Template? _hypothesis;
    private readonly Template? _state;
    private readonly string _url;
    private int _consecutiveFailures;
    private long _requests;
    private long _failedRequests;
    private long _successfulRequests;

    public ClassifierClient(HttpClient http, ClassifierSpec spec, string? apiKey)
    {
        _http = http;
        _spec = spec;
        _apiKey = string.IsNullOrWhiteSpace(apiKey) ? null : apiKey.Trim();
        _text = spec.Text is { Length: > 0 } t ? Template.Parse(t) : null;
        _premise = spec.Premise is { Length: > 0 } p ? Template.Parse(p) : null;
        _hypothesis = spec.Hypothesis is { Length: > 0 } h ? Template.Parse(h) : null;
        _state = spec.State is { Length: > 0 } s ? Template.Parse(s) : null;
        _url = BaseUrl(spec.Server) + (spec.IsDecisions ? "/v1/decisions" : "/v1/classify");
    }

    public ClassifierSpec Spec => _spec;

    /// <summary>The first wait before a retry; it doubles each time.</summary>
    public TimeSpan BaseDelay { get; set; } = TimeSpan.FromSeconds(0.5);

    public TimeSpan MaxDelay { get; set; } = TimeSpan.FromSeconds(30);

    /// <summary>How the client waits between retries (tests replace it).</summary>
    public Func<TimeSpan, CancellationToken, Task> Delay { get; set; } = Task.Delay;

    /// <summary>Requests that failed one after another, after their retries; 0 after any success.</summary>
    public int ConsecutiveFailedRequests => Volatile.Read(ref _consecutiveFailures);

    /// <summary>Requests made (a request and its retries count once).</summary>
    public long Requests => Interlocked.Read(ref _requests);

    public long FailedRequests => Interlocked.Read(ref _failedRequests);
    public long SuccessfulRequests => Interlocked.Read(ref _successfulRequests);

    /// <summary>The last error a request ended with.</summary>
    public string? LastError { get; private set; }

    /// <summary>A server address without a trailing slash or <c>/v1</c>.</summary>
    public static string BaseUrl(string server)
    {
        string s = (server ?? "").Trim().TrimEnd('/');
        if (s.EndsWith("/v1", StringComparison.OrdinalIgnoreCase))
        {
            s = s[..^3];
        }
        return s;
    }

    /// <summary>Decisions for the rows, one each in the same order. Classify sends the rows in requests of
    /// <see cref="ClassifierSpec.Batch"/>; decisions sends one request a row. Requests here go one after another;
    /// a caller wanting several in flight calls this from several tasks.</summary>
    public async Task<IReadOnlyList<Decision>> DecideAsync(IReadOnlyList<Row> rows, CancellationToken ct = default)
    {
        var decisions = new Decision[rows.Count];
        if (_spec.IsDecisions)
        {
            for (int i = 0; i < rows.Count; i++)
            {
                decisions[i] = await DecideOneAsync(rows[i], ct).ConfigureAwait(false);
            }
            return decisions;
        }
        int batch = Math.Max(1, _spec.Batch);
        for (int start = 0; start < rows.Count; start += batch)
        {
            var part = rows.Skip(start).Take(batch).ToList();
            var got = await ClassifyAsync(part, ct).ConfigureAwait(false);
            for (int i = 0; i < got.Count; i++)
            {
                decisions[start + i] = got[i];
            }
        }
        return decisions;
    }

    /// <summary>The <c>input</c> object /v1/classify gets for a row: <c>{ "text" }</c> or <c>{ "premise", "hypothesis" }</c>.</summary>
    public JsonObject ClassifyInput(Row row)
    {
        string? Lookup(string f) => row[RuleEngine.ColumnName(f)];
        return _text is not null
            ? new JsonObject { ["text"] = _text.Render(Lookup) }
            : new JsonObject { ["premise"] = _premise?.Render(Lookup) ?? "", ["hypothesis"] = _hypothesis?.Render(Lookup) ?? "" };
    }

    /// <summary>The body /v1/decisions gets for a row: the model, the state (the template's text, or an object of
    /// the state's columns) and the questions verbatim.</summary>
    public JsonObject DecisionsRequest(Row row)
    {
        JsonNode? state;
        if (_spec.StateColumns is { } columns)
        {
            var o = new JsonObject();
            foreach (var c in columns)
            {
                o[c] = row[c];
            }
            state = o;
        }
        else
        {
            state = _state?.Render(f => row[RuleEngine.ColumnName(f)]) ?? "";
        }
        var body = new JsonObject();
        if (!string.IsNullOrWhiteSpace(_spec.Model))
        {
            body["model"] = _spec.Model;
        }
        body["state"] = state;
        body["questions"] = _spec.Questions?.DeepClone() ?? new JsonObject();
        return body;
    }

    private async Task<IReadOnlyList<Decision>> ClassifyAsync(List<Row> rows, CancellationToken ct)
    {
        var inputs = new JsonArray(rows.Select(r => (JsonNode?)ClassifyInput(r)).ToArray());
        var body = new JsonObject();
        if (!string.IsNullOrWhiteSpace(_spec.Model))
        {
            body["model"] = _spec.Model;
        }
        body["input"] = inputs;
        var reply = await SendAsync(body, splittable: rows.Count > 1, ct).ConfigureAwait(false);
        if (reply.Body is { } json)
        {
            // One input gives one object; several give an array in the same order (ServerApp.Classify).
            var results = json is JsonArray a ? a.ToList() : [json];
            if (results.Count == rows.Count)
            {
                var decisions = results.Select(Decision.FromClassifyResult).ToList();
                if (decisions.All(d => !d.Failed))
                {
                    Succeeded();
                    return decisions;
                }
                if (rows.Count == 1)
                {
                    Failed(decisions[0].Error!);
                    return decisions;
                }
            }
            else if (rows.Count == 1)
            {
                Failed("the classifier's reply does not fit the request");
                return [Decision.Fail("the classifier's reply does not fit the request")];
            }
            reply = Reply.Refused("the classifier's reply does not fit the request", null);
        }
        if (!reply.Transient && rows.Count > 1)
        {
            // Refused as a whole: ask row by row, so only the rows at fault fail.
            Failed(reply.Error!);
            var one = new List<Decision>(rows.Count);
            foreach (var row in rows)
            {
                one.AddRange(await ClassifyAsync([row], ct).ConfigureAwait(false));
            }
            return one;
        }
        Failed(reply.Error!);
        return rows.Select(_ => Decision.Fail(reply.Error!, reply.Transient, reply.Status)).ToList();
    }

    private async Task<Decision> DecideOneAsync(Row row, CancellationToken ct)
    {
        var reply = await SendAsync(DecisionsRequest(row), splittable: false, ct).ConfigureAwait(false);
        if (reply.Body is { } json)
        {
            var d = Decision.FromDecisionsResponse(json, _spec.AnswerQuestion);
            if (d.Failed)
            {
                Failed(d.Error!);
            }
            else
            {
                Succeeded();
            }
            return d;
        }
        Failed(reply.Error!);
        return Decision.Fail(reply.Error!, reply.Transient, reply.Status);
    }

    private void Succeeded()
    {
        Interlocked.Increment(ref _requests);
        Interlocked.Increment(ref _successfulRequests);
        Volatile.Write(ref _consecutiveFailures, 0);
    }

    private void Failed(string error)
    {
        Interlocked.Increment(ref _requests);
        Interlocked.Increment(ref _failedRequests);
        Interlocked.Increment(ref _consecutiveFailures);
        LastError = error;
    }

    private readonly record struct Reply(JsonNode? Body, string? Error, bool Transient, int? Status)
    {
        public static Reply Refused(string error, int? status) => new(null, error, false, status);
    }

    /// <summary>Posts the body, retrying what may pass on another try. A batch (<paramref name="splittable"/>) that
    /// gets a 500 is not retried: the caller splits it.</summary>
    private async Task<Reply> SendAsync(JsonObject body, bool splittable, CancellationToken ct)
    {
        string json = body.ToJsonString();
        Reply last = default;
        int attempts = Math.Max(0, _spec.Retries) + 1;
        for (int attempt = 0; attempt < attempts; attempt++)
        {
            TimeSpan? retryAfter = null;
            using (var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct))
            {
                timeout.CancelAfter(TimeSpan.FromSeconds(_spec.TimeoutSeconds > 0 ? _spec.TimeoutSeconds : 120));
                try
                {
                    using var request = new HttpRequestMessage(HttpMethod.Post, _url)
                    {
                        Content = new StringContent(json, Encoding.UTF8, "application/json"),
                    };
                    if (_apiKey is not null)
                    {
                        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", _apiKey);
                    }
                    using var response = await _http.SendAsync(request, HttpCompletionOption.ResponseContentRead, timeout.Token).ConfigureAwait(false);
                    string text = await response.Content.ReadAsStringAsync(timeout.Token).ConfigureAwait(false);
                    int status = (int)response.StatusCode;
                    if (response.IsSuccessStatusCode)
                    {
                        try
                        {
                            return new Reply(JsonNode.Parse(text), null, false, status);
                        }
                        catch (JsonException e)
                        {
                            return Reply.Refused($"the server's reply is not JSON: {e.Message}", status);
                        }
                    }
                    string error = $"{status} {ErrorMessage(text, response.ReasonPhrase)}";
                    bool transient = status is 408 or 429 or 502 or 503 or 504;
                    bool retry = transient || (status >= 500 && !(splittable && status == 500));
                    last = new Reply(null, error, transient, status);
                    if (!retry)
                    {
                        return last;
                    }
                    retryAfter = response.Headers.RetryAfter?.Delta;
                }
                catch (OperationCanceledException) when (!ct.IsCancellationRequested)
                {
                    last = new Reply(null, $"no reply within {_spec.TimeoutSeconds.ToString(CultureInfo.InvariantCulture)} s", true, null);
                }
                catch (HttpRequestException e)
                {
                    last = new Reply(null, $"cannot reach {BaseUrl(_spec.Server)}: {e.Message}", true, null);
                }
            }
            if (attempt + 1 < attempts)
            {
                double seconds = Math.Min(MaxDelay.TotalSeconds, BaseDelay.TotalSeconds * Math.Pow(2, attempt));
                var wait = TimeSpan.FromSeconds(seconds);
                if (retryAfter is { } ra && ra > wait)
                {
                    wait = ra < MaxDelay ? ra : MaxDelay;
                }
                await Delay(wait, ct).ConfigureAwait(false);
            }
        }
        return last;
    }

    /// <summary>The message of an AMQL error body (<c>{ "error": { "message" } }</c>, or jevai's
    /// <c>{ "code", "message" }</c>), else the start of the text, else the reason phrase.</summary>
    internal static string ErrorMessage(string text, string? reason)
    {
        try
        {
            var node = JsonNode.Parse(text);
            if (node?["error"]?["message"] is JsonValue m && m.TryGetValue(out string? message))
            {
                return message;
            }
            if (node?["message"] is JsonValue m2 && m2.TryGetValue(out string? message2))
            {
                return message2;
            }
        }
        catch (JsonException)
        {
        }
        text = text.Trim();
        return text.Length > 0 ? (text.Length > 300 ? text[..300] + "…" : text) : reason ?? "";
    }

    /// <summary>
    /// The models a server lists at <c>GET /v1/models</c> (ServerApp.ModelJson: <c>{ "object": "list", "data":
    /// [ { "id", "capabilities": [...], "state", … } ] }</c>), with which of them classify or decide.
    /// Throws <see cref="HttpRequestException"/> when the server cannot be reached or refuses.
    /// </summary>
    public static async Task<IReadOnlyList<ServerModel>> ListModelsAsync(HttpClient http, string server, string? apiKey, CancellationToken ct = default)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, BaseUrl(server) + "/v1/models");
        if (!string.IsNullOrWhiteSpace(apiKey))
        {
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", apiKey.Trim());
        }
        using var response = await http.SendAsync(request, ct).ConfigureAwait(false);
        string text = await response.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
        if (!response.IsSuccessStatusCode)
        {
            throw new HttpRequestException($"{(int)response.StatusCode} {ErrorMessage(text, response.ReasonPhrase)}", null, response.StatusCode);
        }
        return ParseModels(text);
    }

    /// <summary>The models of a <c>/v1/models</c> reply.</summary>
    public static IReadOnlyList<ServerModel> ParseModels(string json)
    {
        JsonNode? root;
        try
        {
            root = JsonNode.Parse(json);
        }
        catch (JsonException e)
        {
            throw new HttpRequestException($"the server's model list is not JSON: {e.Message}", e);
        }
        var list = new List<ServerModel>();
        if (root?["data"] is not JsonArray data)
        {
            return list;
        }
        foreach (var node in data)
        {
            if (node is not JsonObject m || m["id"] is not JsonValue idv || !idv.TryGetValue(out string? id))
            {
                continue;
            }
            var caps = m["capabilities"] is JsonArray a
                ? a.Select(c => c is JsonValue v && v.TryGetValue(out string? s) ? s : null).Where(s => s is not null).Select(s => s!).ToList()
                : new List<string>();
            string? state = m["state"] is JsonValue sv && sv.TryGetValue(out string? st) ? st : null;
            list.Add(new ServerModel(id, state, caps));
        }
        return list;
    }

    internal static bool IsTransientStatus(HttpStatusCode code) => (int)code is 408 or 429 or 502 or 503 or 504;
}
