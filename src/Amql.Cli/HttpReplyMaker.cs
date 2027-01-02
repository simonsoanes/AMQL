using System.Collections.Concurrent;
using System.Globalization;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json.Nodes;

namespace Amql.Cli;

/// <summary>How <see cref="HttpReplyMaker"/> asks and when it holds back.</summary>
/// <param name="RequestTag">Sent as <c>X-Request-Id</c> on every request, so the server's <c>/amql/status</c> tells these
/// replies from other traffic.</param>
/// <param name="Session">Sent as <c>X-Session-Id</c>: one session for the job, so the server counts the replies it keeps
/// as one conversation's branches and lets the older ones go first when it needs the room.</param>
/// <param name="Yield">Start no reply while the server serves a request that is not one of these.</param>
/// <param name="CancelRunning">With <paramref name="Yield"/>: also break off the replies running when such a request
/// comes, and ask them again once the server is free (else they run on beside it).</param>
/// <param name="Poll">How often the server's status is read.</param>
public sealed record HttpReplyOptions(string RequestTag, string Session, bool Yield = true, bool CancelRunning = false, TimeSpan? Poll = null);

/// <summary>
/// <c>drafter replies --server</c>'s replies: asked of running amql-servers over <c>/v1/chat/completions</c>, with
/// nothing loaded here. A request is the chat route's plain one with every extra off: no Entail adapter
/// (<c>"amql": {"entail": [], "keep_defaults": false}</c>, which also keeps the server from handing the reply to a
/// peer), no thinking budget, top-p 1 and top-k 0 (the served maker's sampling), the prompt's seed
/// (<see cref="ReplyMaking.SeedFor"/>), and the reply's tokens as ids (<c>logprobs</c>, top 1, with
/// <c>return_tokens_as_token_ids</c>). The server renders the single user message with the model's template; a reply
/// is taken only when it read exactly as many prompt tokens as the prompt here holds, and its ids are as many as the
/// tokens it reports.
/// </summary>
public sealed class HttpReplyMaker : IReplyMaker
{
    private const string TokenIdPrefix = "token_id:";
    private readonly IReadOnlyList<Target> _servers;
    private readonly string _model;
    private readonly bool _thinking;
    private readonly IReadOnlySet<int> _stop;
    private readonly HttpReplyOptions _options;
    private readonly Action<string> _log;
    private long _dropped, _interrupted, _waits;

    private sealed class Target(string url, HttpClient http)
    {
        public string Url { get; } = url;
        public HttpClient Http { get; } = http;
        public volatile bool Busy;
        public CancellationTokenSource Interrupt = new();
    }

    /// <param name="servers">Each server's URL (for the log) and a client whose base address is that server.</param>
    /// <param name="stop">The model's stop tokens, to tell a reply that ended on one.</param>
    public HttpReplyMaker(IReadOnlyList<(string Url, HttpClient Http)> servers, string model, bool thinking, IReadOnlySet<int> stop,
        HttpReplyOptions options, Action<string>? log = null)
    {
        if (servers.Count == 0)
        {
            throw new ArgumentException("a reply maker over HTTP needs at least one server");
        }
        _servers = servers.Select(s => new Target(s.Url, s.Http)).ToList();
        _model = model;
        _thinking = thinking;
        _stop = stop;
        _options = options;
        _log = log ?? (_ => { });
    }

    /// <summary>A client for one server, with its API key (none where the server asks for none).</summary>
    public static HttpClient Client(string url, string? apiKey)
    {
        var http = new HttpClient { BaseAddress = new Uri(url.TrimEnd('/') + "/"), Timeout = Timeout.InfiniteTimeSpan };
        if (!string.IsNullOrEmpty(apiKey))
        {
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
        }
        return http;
    }

    /// <summary>Replies given up because they could not be taken exactly (see <see cref="Read"/>).</summary>
    public long Dropped => Interlocked.Read(ref _dropped);

    /// <summary>Replies broken off for another request (<see cref="HttpReplyOptions.CancelRunning"/>) and asked again.</summary>
    public long Interrupted => Interlocked.Read(ref _interrupted);

    public string Describe =>
        $"over HTTP: model {_model} at {string.Join(", ", _servers.Select(s => s.Url))}; no adapters, no thinking budget; " +
        (_options.Yield ? _options.CancelRunning ? "gives way to other requests (running replies broken off and asked again)"
            : "gives way to other requests (running replies go on)" : "does not give way");

    public IEnumerable<MadeReply> Make(IEnumerable<ReplyPrompt> prompts, int batch, int seed, CancellationToken cancel)
    {
        if (batch < 1)
        {
            throw new ArgumentException("a batch holds at least one reply");
        }
        using var source = prompts.GetEnumerator();
        var gate = new object();
        var again = new ConcurrentQueue<ReplyPrompt>();
        using var made = new BlockingCollection<MadeReply>();
        var failures = new ConcurrentQueue<Exception>();
        using var ending = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        bool Next(out ReplyPrompt p)
        {
            if (again.TryDequeue(out p))
            {
                return true;
            }
            lock (gate)
            {
                if (!ending.IsCancellationRequested && failures.IsEmpty && source.MoveNext())
                {
                    p = source.Current;
                    return true;
                }
                p = default;
                return false;
            }
        }
        // The first status read of each server is in before any reply is asked: a server already busy is waited for, and
        // one that refuses the status (a wrong key) fails the job before it asks for anything.
        if (_options.Yield)
        {
            Task.WaitAll([.. _servers.Select(s => ReadStatus(s, cancel))]);
        }
        var watchers = _options.Yield ? _servers.Select(s => Task.Run(() => Watch(s, ending.Token))).ToList() : [];
        int running = batch * _servers.Count;
        var workers = _servers.SelectMany(s => Enumerable.Range(0, batch).Select(_ => Task.Run(async () =>
        {
            try
            {
                while (!ending.IsCancellationRequested && failures.IsEmpty)
                {
                    await Idle(s, ending.Token).ConfigureAwait(false);
                    if (!Next(out var p))
                    {
                        break;
                    }
                    var interrupt = s.Interrupt.Token;
                    using var asked = CancellationTokenSource.CreateLinkedTokenSource(ending.Token, interrupt);
                    try
                    {
                        if (await Ask(s, p, seed, asked.Token).ConfigureAwait(false) is { } reply)
                        {
                            made.Add(reply);
                        }
                    }
                    catch (OperationCanceledException) when (interrupt.IsCancellationRequested && !ending.IsCancellationRequested)
                    {
                        Interlocked.Increment(ref _interrupted);
                        again.Enqueue(p);   // asked again once the server is free
                    }
                }
            }
            catch (OperationCanceledException) when (ending.IsCancellationRequested)
            {
            }
            catch (Exception e)
            {
                failures.Enqueue(e);
                ending.Cancel();   // the others stop too: nothing more is asked after a failure
            }
            finally
            {
                if (Interlocked.Decrement(ref running) == 0)
                {
                    made.CompleteAdding();
                }
            }
        }))).ToList();
        foreach (var r in made.GetConsumingEnumerable())
        {
            yield return r;
        }
        Task.WaitAll([.. workers]);
        ending.Cancel();
        try
        {
            Task.WaitAll([.. watchers]);
        }
        catch (AggregateException)
        {
        }
        if (Interlocked.Read(ref _waits) > 0)
        {
            _log($"gave way:   {Interlocked.Read(ref _waits):N0} times to other requests; {Interrupted:N0} replies broken off and asked again");
        }
        if (failures.TryDequeue(out var first))
        {
            throw new InvalidOperationException($"a reply failed: {first.Message}", first);
        }
    }

    /// <summary>Waits while the server serves another request.</summary>
    private async Task Idle(Target s, CancellationToken cancel)
    {
        bool waited = false;
        while (s.Busy)
        {
            if (!waited)
            {
                waited = true;
                Interlocked.Increment(ref _waits);
            }
            await Task.Delay(250, cancel).ConfigureAwait(false);
        }
    }

    /// <summary>Reads the server's status every poll: busy while a POST that is not one of these is in flight.</summary>
    private async Task Watch(Target s, CancellationToken cancel)
    {
        var poll = _options.Poll ?? TimeSpan.FromSeconds(2);
        try
        {
            while (!cancel.IsCancellationRequested)
            {
                await Task.Delay(poll, cancel).ConfigureAwait(false);
                await ReadStatus(s, cancel).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException) when (cancel.IsCancellationRequested)
        {
        }
        finally
        {
            s.Busy = false;
        }
    }

    /// <summary>One status read: busy while another client's request is in flight; where replies are broken off for it,
    /// those running are broken off as it arrives.</summary>
    private async Task ReadStatus(Target s, CancellationToken cancel)
    {
        using var answer = await s.Http.GetAsync("amql/status", cancel).ConfigureAwait(false);
        string text = await answer.Content.ReadAsStringAsync(cancel).ConfigureAwait(false);
        if (!answer.IsSuccessStatusCode)
        {
            throw new HttpRequestException($"{s.Url}/amql/status: {(int)answer.StatusCode} {Short(text)}");
        }
        bool busy = Others(JsonNode.Parse(text), _options.RequestTag) > 0;
        if (busy && !s.Busy && _options.CancelRunning)
        {
            var old = s.Interrupt;
            s.Interrupt = new CancellationTokenSource();
            old.Cancel();   // not disposed: a worker may still be taking its token
        }
        s.Busy = busy;
    }

    /// <summary>Requests in flight in a status snapshot that are not these replies: the POSTs (a GET, such as the status
    /// read itself, is not one) whose <c>client_request_id</c> is not <paramref name="tag"/>.</summary>
    public static int Others(JsonNode? status, string tag) =>
        (status?["active"] as JsonArray ?? []).OfType<JsonObject>().Count(a =>
            (string?)a["method"] == "POST" && (string?)a["client_request_id"] != tag);

    /// <summary>The chat request for a prompt: its user message, its seed and room, every extra off.</summary>
    public JsonObject Request(ReplyPrompt p, int seed) => new()
    {
        ["model"] = _model,
        ["messages"] = new JsonArray(new JsonObject
        {
            ["role"] = "user",
            ["content"] = p.User ?? throw new ArgumentException("a prompt asked over HTTP carries its user message"),
        }),
        ["max_tokens"] = p.MaxTokens,
        ["temperature"] = p.Temperature,
        ["top_p"] = 1,
        ["top_k"] = 0,
        ["seed"] = ReplyMaking.SeedFor(seed, p.Index, p.Temperature),
        ["logprobs"] = true,
        ["top_logprobs"] = 1,
        ["return_tokens_as_token_ids"] = true,
        ["chat_template_kwargs"] = new JsonObject { ["enable_thinking"] = _thinking, ["thinking_budget"] = 0 },
        ["amql"] = new JsonObject { ["entail"] = new JsonArray(), ["keep_defaults"] = false },
    };

    private async Task<MadeReply?> Ask(Target s, ReplyPrompt p, int seed, CancellationToken cancel)
    {
        using var message = new HttpRequestMessage(HttpMethod.Post, "v1/chat/completions")
        {
            Content = new StringContent(Request(p, seed).ToJsonString(), Encoding.UTF8, "application/json"),
        };
        message.Headers.Add("X-Request-Id", _options.RequestTag);
        message.Headers.Add("X-Session-Id", _options.Session);
        using var answer = await s.Http.SendAsync(message, cancel).ConfigureAwait(false);
        string text = await answer.Content.ReadAsStringAsync(cancel).ConfigureAwait(false);
        if (!answer.IsSuccessStatusCode)
        {
            throw new HttpRequestException($"{s.Url}: reply {p.Index} answered {(int)answer.StatusCode} {Short(text)}");
        }
        var reply = Read(JsonNode.Parse(text), p, _stop, out string? why);
        if (reply is null)
        {
            Interlocked.Increment(ref _dropped);
            _log($"dropped:    reply {p.Index}: {why}");
        }
        return reply;
    }

    /// <summary>
    /// A chat completion's reply as tokens. Refused (an exception: the job stops) when the server read another number of
    /// prompt tokens than the prompt here holds, or gave no token ids: nothing it makes could be trusted. Null, with
    /// <paramref name="why"/>, for a reply that cannot be taken exactly: its ids are not as many as the tokens it
    /// reports, it ended on a stop it did not give back (where the model has more than one), or it ended for another
    /// reason than a stop or its length.
    /// </summary>
    public static MadeReply? Read(JsonNode? completion, ReplyPrompt p, IReadOnlySet<int> stop, out string? why)
    {
        why = null;
        int? read = (int?)completion?["usage"]?["prompt_tokens"];
        if (read != p.Prompt.Length)
        {
            throw new InvalidDataException(
                $"reply {p.Index}: the server read {read?.ToString(CultureInfo.InvariantCulture) ?? "no"} prompt tokens where the prompt here holds " +
                $"{p.Prompt.Length}: it renders the prompt otherwise (another template or tokenizer)");
        }
        var choice = completion!["choices"]?[0];
        var content = choice?["logprobs"]?["content"] as JsonArray
            ?? throw new InvalidDataException($"reply {p.Index}: the server gave no token ids (logprobs with return_tokens_as_token_ids)");
        var ids = new List<int>(content.Count);
        foreach (var entry in content)
        {
            string? token = (string?)entry?["token"];
            if (token is null || !token.StartsWith(TokenIdPrefix, StringComparison.Ordinal) ||
                !int.TryParse(token.AsSpan(TokenIdPrefix.Length), NumberStyles.None, CultureInfo.InvariantCulture, out int id))
            {
                throw new InvalidDataException($"reply {p.Index}: a token is '{token}', not {TokenIdPrefix}N");
            }
            ids.Add(id);
        }
        int reported = (int?)completion["usage"]?["completion_tokens"] ?? -1;
        string? finish = (string?)choice?["finish_reason"];
        bool endsOnStop = ids.Count > 0 && stop.Contains(ids[^1]);
        // The ids are the tokens reported, where a stop token is counted exactly when it is given back; or the stop token
        // is given back or counted on its own (one more id, or one more reported).
        bool counted = ids.Count == reported || (endsOnStop && ids.Count == reported + 1) || (!endsOnStop && finish == "stop" && ids.Count == reported - 1);
        if (!counted)
        {
            why = $"{ids.Count} token ids for {reported} tokens reported";
            return null;
        }
        if (endsOnStop)
        {
            return finish == "stop" ? new MadeReply(p.Index, p.Prompt, [.. ids], Stopped: true) : Drop(out why, $"ends on a stop token but finished '{finish}'");
        }
        if (finish == "length")
        {
            return ids.Count <= p.MaxTokens ? new MadeReply(p.Index, p.Prompt, [.. ids], Stopped: false) : Drop(out why, $"{ids.Count} tokens past the room of {p.MaxTokens}");
        }
        if (finish == "stop" && stop.Count == 1)
        {
            return new MadeReply(p.Index, p.Prompt, [.. ids, stop.First()], Stopped: true);   // the model's one stop token
        }
        return Drop(out why, finish == "stop" ? "ended on a stop token it did not give back, and the model has more than one" : $"finished '{finish}'");
    }

    private static MadeReply? Drop(out string? why, string reason)
    {
        why = reason;
        return null;
    }

    private static string Short(string text) => text.Length <= 300 ? text : text[..300] + "…";

    public void Dispose()
    {
        foreach (var s in _servers)
        {
            s.Interrupt.Dispose();
            s.Http.Dispose();
        }
    }
}
