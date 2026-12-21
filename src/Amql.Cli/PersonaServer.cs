using System.Globalization;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Classify;
using Amql.Persona;

namespace Amql.Cli;

// ── persona: the generator and the judge, through a server ───────────────────
//
// docs/persona-vectors.md, sections 3 and 9: the generator (writes a described trait's artefacts) and the judge
// (scores replies, classifies descriptions) are models an OpenAI-compatible server serves, AMQL's own included:
// GET /v1/models to list them, POST /v1/chat/completions to ask. The user names the server and, optionally, the
// model (--judge <server>[:model], --generator <server>[:model]); without a model the largest one the server lists
// is taken (ServerModels.Largest says how "largest" is read). A key comes from --judge-api-key /
// --generator-api-key or AMQL_JUDGE_API_KEY / AMQL_GENERATOR_API_KEY and is only ever put in the Authorization
// header: never printed, never written, never part of an identity.

/// <summary>One chat message.</summary>
public sealed record ChatTurn(string Role, string Content);

/// <summary>A model that answers chat messages: the generator or the judge. <see cref="Identity"/> names it for
/// reports (never a key), so profiles and baselines compare only under the same judge.</summary>
public interface IPersonaChat
{
    /// <summary>Which model this is: its id, the server, and the server's fingerprint of what it serves when it gives
    /// one. Never a key.</summary>
    ChatIdentity Identity { get; }

    /// <summary>The model's reply to <paramref name="messages"/> (reasoning, when the server returns it inline, removed).</summary>
    string Complete(IReadOnlyList<ChatTurn> messages, int maxTokens, double temperature, int? seed);
}

/// <summary>Which model a judge or generator is. Two judges are the same when their fingerprints agree (both
/// given), else when their model ids agree.</summary>
public sealed record ChatIdentity(string Model, string? Server, string? Fingerprint)
{
    public bool SameModel(ChatIdentity? other) =>
        other is not null && (Fingerprint is { } a && other.Fingerprint is { } b ? a == b : Model == other.Model);

    public JsonObject ToJson()
    {
        var o = new JsonObject { ["model"] = Model };
        if (Server is not null)
        {
            o["server"] = Server;
        }
        if (Fingerprint is not null)
        {
            o["fingerprint"] = Fingerprint;
        }
        return o;
    }

    public static ChatIdentity? FromJson(JsonNode? n) => n is JsonObject o && (string?)o["model"] is { } m
        ? new ChatIdentity(m, (string?)o["server"], (string?)o["fingerprint"])
        : null;

    public override string ToString() => Model + (Server is null ? "" : " at " + Server);
}

/// <summary>What <c>--judge</c> or <c>--generator</c> names: a server and, optionally, a model.</summary>
public sealed record ServerChoice(string Server, string? Model)
{
    /// <summary>
    /// <c>&lt;server&gt;[:model]</c>. The server is a URL (<c>http://10.0.0.2:8000</c>, with or without a scheme or a
    /// path); a port is digits after the host, so <c>http://h:8000</c> names no model and <c>http://h:8000:big</c> names
    /// "big". Everything after the separating colon is the model, colons included (<c>…:8000:qwen:7b</c> is
    /// "qwen:7b").
    /// </summary>
    public static ServerChoice Parse(string text)
    {
        string s = text.Trim();
        if (s.Length == 0)
        {
            throw new FormatException("a server is needed (http://host:port[:model])");
        }
        int scheme = s.IndexOf("://", StringComparison.Ordinal);
        int at = scheme >= 0 ? scheme + 3 : 0;
        // The host: up to a ':' or '/'; a bracketed IPv6 literal whole.
        if (at < s.Length && s[at] == '[')
        {
            int close = s.IndexOf(']', at);
            at = close < 0 ? s.Length : close + 1;
        }
        else
        {
            while (at < s.Length && s[at] != ':' && s[at] != '/')
            {
                at++;
            }
        }
        if (at == (scheme >= 0 ? scheme + 3 : 0))
        {
            throw new FormatException($"{text}: no host");
        }
        // A port: ':' and digits, then the end, '/' or ':'.
        if (at < s.Length && s[at] == ':')
        {
            int d = at + 1;
            while (d < s.Length && char.IsAsciiDigit(s[d]))
            {
                d++;
            }
            if (d > at + 1 && (d == s.Length || s[d] == '/' || s[d] == ':'))
            {
                at = d;
            }
        }
        // A path (no colon in it).
        if (at < s.Length && s[at] == '/')
        {
            while (at < s.Length && s[at] != ':')
            {
                at++;
            }
        }
        string server = s[..at].TrimEnd('/');
        string? model = at < s.Length && s[at] == ':' && at + 1 < s.Length ? s[(at + 1)..] : null;
        if (!server.Contains("://", StringComparison.Ordinal))
        {
            server = "http://" + server;
        }
        return new ServerChoice(ClassifierClient.BaseUrl(server), model);
    }
}

/// <summary>
/// A chat model through an OpenAI-compatible server: <c>POST /v1/chat/completions</c> with <c>Authorization:
/// Bearer</c> when there is a key. Retried as <see cref="ClassifierClient"/> retries (timeouts, connection failures,
/// 408, 429, 5xx; back-off doubling from <see cref="BaseDelay"/>, or the server's Retry-After). The key is held only
/// here and never appears in <see cref="Identity"/>, an exception message or anything written.
/// </summary>
public sealed class ServerChat : IPersonaChat
{
    private readonly HttpClient _http;
    private readonly string _url;
    private readonly string? _key;

    private ServerChat(HttpClient http, string server, string model, string? key, string? fingerprint)
    {
        _http = http;
        _url = ClassifierClient.BaseUrl(server) + "/v1/chat/completions";
        _key = string.IsNullOrWhiteSpace(key) ? null : key.Trim();
        Identity = new ChatIdentity(model, ClassifierClient.BaseUrl(server), fingerprint);
    }

    public ChatIdentity Identity { get; }

    /// <summary>How the model was chosen (the user named it, or the largest).</summary>
    public string Chosen { get; private init; } = "";

    public int Retries { get; init; } = 4;

    public TimeSpan Timeout { get; init; } = TimeSpan.FromMinutes(5);

    /// <summary>False when the command runs for someone else (a server's persona run, --confine): a server's error
    /// bodies are then never repeated in the output, only its status and reason phrase.</summary>
    public static bool QuoteBodies { get; set; } = true;

    /// <summary>The client persona commands talk to servers with: no redirects followed (a judge or generator answers
    /// itself or not at all).</summary>
    public static HttpClient NewHttp() =>
        new(Hosts?.Handler() ?? new SocketsHttpHandler { AllowAutoRedirect = false }) { Timeout = System.Threading.Timeout.InfiniteTimeSpan };

    /// <summary>The hosts a confined run may reach (amql-server's --judge-hosts, passed as --judge-hosts); null: any.
    /// Checked on every connection, on the address it connects to.</summary>
    public static JudgeHosts? Hosts { get; set; }

        public TimeSpan BaseDelay { get; init; } = TimeSpan.FromSeconds(0.5);

    public TimeSpan MaxDelay { get; init; } = TimeSpan.FromSeconds(30);

    /// <summary>Requests sent (a request and its retries count once).</summary>
    public int Requests => _requests;

    private int _requests;

    /// <summary>
    /// Connects to <paramref name="choice"/>: lists the server's models, takes the named one (refused when the server
    /// does not list it) or the largest (<see cref="ServerModels.Largest"/>).
    /// </summary>
    public static ServerChat Connect(HttpClient http, ServerChoice choice, string? key)
    {
        List<ListedModel> models;
        using (var request = new HttpRequestMessage(HttpMethod.Get, choice.Server + "/v1/models"))
        {
            if (!string.IsNullOrWhiteSpace(key))
            {
                request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", key.Trim());
            }
            using var response = http.Send(request);
            string text = new StreamReader(response.Content.ReadAsStream()).ReadToEnd();
            if (!response.IsSuccessStatusCode)
            {
                throw new HttpRequestException($"{choice.Server}/v1/models: {(int)response.StatusCode} {ErrorText(text, response.ReasonPhrase)}");
            }
            models = ServerModels.Parse(text);
        }
        if (choice.Model is { } named)
        {
            var m = models.FirstOrDefault(x => x.Id == named)
                ?? throw new InvalidOperationException($"{choice.Server} does not list a model \"{named}\"" + (QuoteBodies ? $" (it lists {string.Join(", ", models.Select(x => x.Id))})" : ""));
            return new ServerChat(http, choice.Server, m.Id, key, m.Fingerprint) { Chosen = "named" };
        }
        var (pick, reason) = ServerModels.Largest(models);
        return new ServerChat(http, choice.Server, pick.Id, key, pick.Fingerprint) { Chosen = reason };
    }

    public string Complete(IReadOnlyList<ChatTurn> messages, int maxTokens, double temperature, int? seed)
    {
        var body = new JsonObject
        {
            ["model"] = Identity.Model,
            ["messages"] = new JsonArray(messages.Select(m => (JsonNode?)new JsonObject { ["role"] = m.Role, ["content"] = m.Content }).ToArray()),
            ["max_tokens"] = maxTokens,
            ["temperature"] = temperature,
            ["stream"] = false,
        };
        if (seed is { } s)
        {
            body["seed"] = s;
        }
        string json = body.ToJsonString();
        Interlocked.Increment(ref _requests);
        string? last = null;
        for (int attempt = 0; attempt <= Retries; attempt++)
        {
            TimeSpan? retryAfter = null;
            try
            {
                using var cts = new CancellationTokenSource(Timeout);
                using var request = new HttpRequestMessage(HttpMethod.Post, _url) { Content = new StringContent(json, Encoding.UTF8, "application/json") };
                if (_key is not null)
                {
                    request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", _key);
                }
                using var response = _http.Send(request, cts.Token);
                string text = new StreamReader(response.Content.ReadAsStream(cts.Token)).ReadToEnd();
                int status = (int)response.StatusCode;
                if (response.IsSuccessStatusCode)
                {
                    return ReplyText(text);
                }
                last = $"{status} {ErrorText(text, response.ReasonPhrase)}";
                if (!(status is 408 or 429 || status >= 500))
                {
                    break;
                }
                retryAfter = response.Headers.RetryAfter?.Delta;
            }
            catch (OperationCanceledException)
            {
                last = $"no reply within {Timeout.TotalSeconds:0} s";
            }
            catch (HttpRequestException e)
            {
                last = QuoteBodies ? $"cannot reach {Identity.Server}: {e.Message}" : "judge unreachable";
            }
            if (attempt < Retries)
            {
                var wait = TimeSpan.FromSeconds(Math.Min(MaxDelay.TotalSeconds, BaseDelay.TotalSeconds * Math.Pow(2, attempt)));
                if (retryAfter is { } ra && ra > wait)
                {
                    wait = ra < MaxDelay ? ra : MaxDelay;
                }
                Thread.Sleep(wait);
            }
        }
        throw new HttpRequestException($"{Identity}: {last}");
    }

    /// <summary>The text of a chat completion: <c>choices[0].message.content</c>, with any inline reasoning
    /// (<c>&lt;think&gt;…&lt;/think&gt;</c>) removed.</summary>
    public static string ReplyText(string json)
    {
        JsonNode? root;
        try
        {
            root = JsonNode.Parse(json);
        }
        catch (System.Text.Json.JsonException e)
        {
            throw new HttpRequestException(QuoteBodies ? $"the server's reply is not JSON: {e.Message}" : "the server's reply is not JSON", e);
        }
        var content = root?["choices"]?[0]?["message"]?["content"];
        string text = content is JsonValue v && v.TryGetValue(out string? s) ? s : content?.ToJsonString() ?? "";
        return StripReasoning(text);
    }

    /// <summary>The message of an error body (<c>{ "error": { "message" } }</c> or <c>{ "message" }</c>), else the start
    /// of the text, else the reason phrase.</summary>
    internal static string ErrorText(string text, string? reason)
    {
        if (!QuoteBodies)
        {
            return "refused";        // neither the body nor the reason phrase: the server's words are not repeated
        }
        try
        {
            var node = JsonNode.Parse(text);
            if ((string?)node?["error"]?["message"] is { } m)
            {
                return m;
            }
            if ((string?)node?["message"] is { } m2)
            {
                return m2;
            }
        }
        catch (Exception e) when (e is System.Text.Json.JsonException or InvalidOperationException)
        {
        }
        text = text.Trim();
        return text.Length > 0 ? (text.Length > 300 ? text[..300] + "…" : text) : reason ?? "";
    }

    /// <summary>The text after the last <c>&lt;/think&gt;</c>, or all of it when there is none.</summary>
    public static string StripReasoning(string text)
    {
        int close = text.LastIndexOf("</think>", StringComparison.Ordinal);
        return (close >= 0 ? text[(close + "</think>".Length)..] : text).Trim();
    }
}
