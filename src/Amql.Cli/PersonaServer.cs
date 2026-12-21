using System.Globalization;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Classify;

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

/// <summary>A model a server lists, with what it says about its size.</summary>
/// <param name="Parameters">A parameter count the server reports (<c>parameters</c>, <c>parameter_count</c>,
/// <c>num_parameters</c>, <c>params</c>), when it reports one.</param>
/// <param name="Bytes">A weight size in bytes it reports (<c>weight_bytes</c>, <c>size</c>, <c>size_bytes</c>).</param>
public sealed record ListedModel(string Id, string? State, IReadOnlyList<string> Capabilities, double? Parameters, double? Bytes, string? Fingerprint)
{
    /// <summary>A model that lists no capabilities (a server other than AMQL) is taken to chat.</summary>
    public bool Chats => Capabilities.Count == 0 || Capabilities.Contains("chat.completions");
}

/// <summary>Reading <c>GET /v1/models</c> and choosing the largest model.</summary>
public static partial class ServerModels
{
    [GeneratedRegex(@"(?<![A-Za-z0-9.])(?:(?<experts>\d+)x)?(?<n>\d+(?:\.\d+)?)\s*(?<unit>[bBmMtT])(?![A-Za-z])")]
    private static partial Regex SizeInName();

    /// <summary>The models of a <c>/v1/models</c> reply, with any size each reports.</summary>
    public static List<ListedModel> Parse(string json)
    {
        var list = new List<ListedModel>();
        JsonNode? root;
        try
        {
            root = JsonNode.Parse(json);
        }
        catch (System.Text.Json.JsonException e)
        {
            throw new HttpRequestException($"the server's model list is not JSON: {e.Message}", e);
        }
        if (root?["data"] is not JsonArray data)
        {
            return list;
        }
        static double? Num(JsonObject m, params string[] names)
        {
            foreach (string n in names)
            {
                if (m[n] is JsonValue v)
                {
                    if (v.TryGetValue(out double d) && d > 0)
                    {
                        return d;
                    }
                    if (v.TryGetValue(out string? s) && double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out d) && d > 0)
                    {
                        return d;
                    }
                }
            }
            return null;
        }
        foreach (var node in data)
        {
            if (node is not JsonObject m || (string?)m["id"] is not { } id)
            {
                continue;
            }
            var caps = m["capabilities"] is JsonArray a ? a.Select(c => (string?)c).OfType<string>().ToList() : new List<string>();
            list.Add(new ListedModel(id, (string?)m["state"], caps,
                Num(m, "parameters", "parameter_count", "num_parameters", "params"),
                Num(m, "weight_bytes", "size_bytes", "size"),
                (string?)m["fingerprint"]));
        }
        return list;
    }

    /// <summary>A size read from a model's id, in parameters: <c>35b</c>, <c>0.8B</c>, <c>8x7b</c> (56 billion),
    /// <c>350m</c>; for an id with two sizes (<c>35b-a3b</c>, total and active) the larger. Null when none.</summary>
    public static double? SizeFromName(string id)
    {
        double? best = null;
        foreach (Match m in SizeInName().Matches(id))
        {
            double n = double.Parse(m.Groups["n"].Value, CultureInfo.InvariantCulture);
            double unit = char.ToLowerInvariant(m.Groups["unit"].Value[0]) switch { 'm' => 1e6, 'b' => 1e9, _ => 1e12 };
            double experts = m.Groups["experts"].Success ? double.Parse(m.Groups["experts"].Value, CultureInfo.InvariantCulture) : 1;
            double size = n * unit * experts;
            if (best is null || size > best)
            {
                best = size;
            }
        }
        return best;
    }

    /// <summary>
    /// The largest chat model a server lists, and how it was chosen. "Largest" is read, in this order: a parameter
    /// count the server reports; else a weight size in bytes it reports; else a size in the model's id (<c>35b</c>,
    /// <c>0.8b</c>, <c>8x7b</c>). A model with a reported count outranks one sized from its name. Ties go to a loaded
    /// model, then the order listed. When no model has any size, the first loaded chat model is taken (else the
    /// first listed), and the reason says so: name the model to choose another.
    /// </summary>
    public static (ListedModel Model, string Reason) Largest(IReadOnlyList<ListedModel> models)
    {
        var chat = models.Where(m => m.Chats).ToList();
        if (chat.Count == 0)
        {
            throw new InvalidOperationException(models.Count == 0 ? "the server lists no models" : "the server lists no chat model (none has chat.completions)");
        }
        // Rank: 2 a reported count, 1 a reported byte size, 0 a size in the name.
        var sized = chat.Select((m, i) => (m, i, rank: m.Parameters is not null ? 2 : m.Bytes is not null ? 1 : SizeFromName(m.Id) is not null ? 0 : -1,
                size: m.Parameters ?? m.Bytes ?? SizeFromName(m.Id) ?? 0))
            .Where(x => x.rank >= 0).ToList();
        if (sized.Count > 0)
        {
            int top = sized.Max(x => x.rank);
            var pick = sized.Where(x => x.rank == top)
                .OrderByDescending(x => x.size).ThenByDescending(x => x.m.State == "loaded").ThenBy(x => x.i).First();
            string how = top switch
            {
                2 => $"the largest by the parameter count the server reports ({Human(pick.size)})",
                1 => $"the largest by the weight size the server reports ({pick.size / 1e9:0.#} GB)",
                _ => $"the largest by the size in its name ({Human(pick.size)}); the server reports no sizes",
            };
            return (pick.m, how);
        }
        var loaded = chat.FirstOrDefault(m => m.State == "loaded");
        return (loaded ?? chat[0], "no model's size is known (the server reports none and no id names one): " +
            (loaded is not null ? "the first loaded chat model" : "the first chat model listed") + " was taken; name one with <server>:<model> to choose");
    }

    private static string Human(double n) => n >= 1e12 ? $"{n / 1e12:0.##}T" : n >= 1e9 ? $"{n / 1e9:0.##}B" : $"{n / 1e6:0.##}M";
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
                ?? throw new InvalidOperationException($"{choice.Server} does not list a model \"{named}\" (it lists {string.Join(", ", models.Select(x => x.Id))})");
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
                last = $"cannot reach {Identity.Server}: {e.Message}";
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
            throw new HttpRequestException($"the server's reply is not JSON: {e.Message}", e);
        }
        var content = root?["choices"]?[0]?["message"]?["content"];
        string text = content is JsonValue v && v.TryGetValue(out string? s) ? s : content?.ToJsonString() ?? "";
        return StripReasoning(text);
    }

    /// <summary>The message of an error body (<c>{ "error": { "message" } }</c> or <c>{ "message" }</c>), else the start
    /// of the text, else the reason phrase.</summary>
    internal static string ErrorText(string text, string? reason)
    {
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
