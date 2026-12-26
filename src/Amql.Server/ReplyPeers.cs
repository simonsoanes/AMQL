using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;

namespace Amql.Server;

/// <summary>
/// Replies handed to a server with less to do (docs/server.md, "Replies on a free server"). A server that is writing
/// replies when another request comes asks its peers whether one has fewer. That peer keeps a place for it, brings the
/// conversation's state over (<see cref="KvPeers"/>) and only then says yes; the request goes there as it came, and its
/// answer passes through here to the client. Nothing depends on the peer: until the first byte of the answer has come,
/// the request can still be served here. A request that was handed over is not handed on. One instance for a server,
/// over all its models. Thread-safe.
/// </summary>
public sealed class ReplyPeers : IDisposable
{
    /// <summary>Names the place a peer kept for the request that carries it.</summary>
    internal const string TicketHeader = "X-Amql-Reply-Ticket";

    /// <summary>How long a kept place waits for its request.</summary>
    internal static TimeSpan TicketStands = TimeSpan.FromSeconds(10);

    // A conversation is allowed a second and what it takes at this speed to be with the peer, and at most this long:
    // the client is waiting, and reading on here is the alternative.
    private const double LeastBytesPerSecond = 500e6;
    private static readonly TimeSpan LongestAsk = TimeSpan.FromSeconds(4);

    internal sealed record Ticket(string Id, Action Drop);

    /// <summary>How long a peer that was too slow to be ready for a reply is not asked for one, and at most after being so
    /// again and again.</summary>
    private static readonly TimeSpan FirstRest = TimeSpan.FromSeconds(30), LongestRest = TimeSpan.FromMinutes(10);

    private readonly KvPeers _peers;
    private readonly HttpClient _http;
    private readonly TimeProvider _time;
    private readonly Dictionary<string, (int Times, DateTimeOffset Until, string Why)> _slow = new(StringComparer.OrdinalIgnoreCase);
    private readonly object _gate = new();
    private readonly Dictionary<string, Ticket> _tickets = new(StringComparer.Ordinal);
    private int _load;
    private long _handed, _taken, _cameBack, _lost;

    public ReplyPeers(KvPeers peers, string? apiKey, Func<HttpMessageHandler>? handler = null, TimeProvider? time = null)
    {
        _peers = peers;
        _time = time ?? TimeProvider.System;
        _http = new HttpClient(handler?.Invoke() ?? new SocketsHttpHandler
        {
            PooledConnectionLifetime = TimeSpan.FromMinutes(5),
            ConnectCallback = ConnectAsync,
        }) { Timeout = Timeout.InfiniteTimeSpan };   // a reply takes as long as it takes
        if (apiKey is not null)
        {
            _http.DefaultRequestHeaders.TryAddWithoutValidation("Authorization", $"Bearer {apiKey}");
        }
    }

    // A reply that is returned whole is silent until it is done, so a peer whose machine has gone is noticed by the
    // connection itself, within about 15 seconds.
    private static async ValueTask<Stream> ConnectAsync(SocketsHttpConnectionContext context, CancellationToken cancel)
    {
        var socket = new Socket(SocketType.Stream, ProtocolType.Tcp) { NoDelay = true };
        try
        {
            socket.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.KeepAlive, true);
            socket.SetSocketOption(SocketOptionLevel.Tcp, SocketOptionName.TcpKeepAliveTime, 5);
            socket.SetSocketOption(SocketOptionLevel.Tcp, SocketOptionName.TcpKeepAliveInterval, 3);
            socket.SetSocketOption(SocketOptionLevel.Tcp, SocketOptionName.TcpKeepAliveRetryCount, 3);
            using var limit = CancellationTokenSource.CreateLinkedTokenSource(cancel);
            limit.CancelAfter(TimeSpan.FromSeconds(1));
            await socket.ConnectAsync(context.DnsEndPoint, limit.Token).ConfigureAwait(false);
            return new NetworkStream(socket, ownsSocket: true);
        }
        catch
        {
            socket.Dispose();
            throw;
        }
    }

    /// <summary>A reply's place among those this server prepares and writes. Disposed when the request ends.</summary>
    internal sealed class Seat(ReplyPeers owner, Ticket? ticket) : IDisposable
    {
        private bool _here = true;

        /// <summary>Whether a peer handed the request over: it stays here.</summary>
        public bool Handed => ticket is not null;

        /// <summary>The other replies here now.</summary>
        public int Others
        {
            get
            {
                lock (owner._gate)
                {
                    return owner._load - (_here ? 1 : 0);
                }
            }
        }

        internal void Move(bool here)
        {
            lock (owner._gate)
            {
                if (_here != here)
                {
                    _here = here;
                    owner._load += here ? 1 : -1;
                }
            }
        }

        public void Dispose()
        {
            Move(here: false);
            ticket?.Drop();   // the state it was sent, when nothing took it up
        }
    }

    /// <summary>The replies this server prepares and writes, places kept for peers' included.</summary>
    internal int Load
    {
        get
        {
            lock (_gate)
            {
                return _load;
            }
        }
    }

    /// <summary>A place for a request that has come: the one kept for it, when a peer handed it over.</summary>
    internal Seat Sit(IHeaderDictionary headers)
    {
        string id = headers[TicketHeader].ToString();
        lock (_gate)
        {
            if (id.Length == 0)
            {
                _load++;
                return new Seat(this, null);
            }
            if (!_tickets.Remove(id, out var ticket))
            {
                throw new ApiException(503, "the place kept for this reply has gone", "server_error", "reply_ticket_gone");
            }
            _taken++;
            return new Seat(this, ticket);   // counted since the place was kept
        }
    }

    /// <summary>Keeps a place for a peer's request while fewer than <paramref name="below"/> replies are here, so that of
    /// several peers asking at once one gets it. <paramref name="ready"/> then brings what the reply needs, and says how
    /// to let go of it, or null when it cannot. The ticket to send the request with, or null.</summary>
    internal async Task<string?> KeepPlaceAsync(int below, Func<Task<Action?>> ready)
    {
        lock (_gate)
        {
            if (_load >= below)
            {
                return null;
            }
            _load++;
        }
        Action? drop = null;
        try
        {
            drop = await ready().ConfigureAwait(false);
        }
        finally
        {
            if (drop is null)
            {
                lock (_gate)
                {
                    _load--;
                }
            }
        }
        if (drop is null)
        {
            return null;
        }
        var ticket = new Ticket(Guid.NewGuid().ToString("N"), drop);
        lock (_gate)
        {
            _tickets[ticket.Id] = ticket;
        }
        _ = ExpireAsync(ticket);
        return ticket.Id;
    }

    private async Task ExpireAsync(Ticket ticket)
    {
        await Task.Delay(TicketStands).ConfigureAwait(false);
        lock (_gate)
        {
            if (!_tickets.Remove(ticket.Id))
            {
                return;
            }
            _load--;
        }
        ticket.Drop();
    }

    /// <summary>The peers to ask for a reply now.</summary>
    internal List<string> Ready()
    {
        var peers = _peers.Ready();
        var now = _time.GetUtcNow();
        lock (_slow)
        {
            peers.RemoveAll(p => _slow.TryGetValue(p, out var s) && now < s.Until);
        }
        return peers;
    }

    /// <summary>A peer was not ready for a reply in time. That says it is busy or the conversation large, not that it is
    /// unwell: it is still asked for conversations and to read prompts together, which have their own limits.</summary>
    internal void Slow(string peer, string why, Action<string> log)
    {
        TimeSpan rest;
        lock (_slow)
        {
            var now = _time.GetUtcNow();
            var s = _slow.GetValueOrDefault(peer);
            if (now < s.Until)
            {
                return;   // several requests asked it at once: one failure
            }
            rest = TimeSpan.FromSeconds(Math.Min(LongestRest.TotalSeconds, FirstRest.TotalSeconds * Math.Pow(2, Math.Min(s.Times, 20))));
            _slow[peer] = (s.Times + 1, now + rest, why);
        }
        log($"reply: {peer} is not asked to write replies for {rest.TotalSeconds:F0} s: {why}");
    }

    internal void InTime(string peer)
    {
        lock (_slow)
        {
            _slow.Remove(peer);
        }
    }

    /// <summary>Hands a request to a peer with fewer replies than this server has beside it; the peer and its answer, still
    /// coming, or null when it stays here. An idle peer is asked for first, then the least that is an improvement.</summary>
    internal async Task<(string Peer, HttpResponseMessage Answer)?> HandAsync(Seat seat, BatchScheduler batch, string model, int[] prompt,
        int budget, string path, string body, IHeaderDictionary headers, Action<string> log, CancellationToken cancel)
    {
        int others = seat.Others;
        if (seat.Handed || others < 1 || SelfUpdate.IsDraining || Ready() is not { Count: > 0 } peers || batch.PeerKey is not { } key)
        {
            return null;
        }
        var (extended, here) = batch.ForPeer(prompt, budget);
        seat.Move(here: false);   // so that another request here does not count this one while it asks
        bool gone = false;
        try
        {
            foreach (int below in others > 1 ? new[] { 1, others } : [1])
            {
                foreach (string peer in peers)
                {
                    long start = System.Diagnostics.Stopwatch.GetTimestamp();
                    if (await AskAsync(peer, key, model, prompt, extended, here, below, log, cancel).ConfigureAwait(false) is not { } ticket)
                    {
                        continue;
                    }
                    double asked = System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    if (await SendAsync(peer, ticket, path, body, headers, log, cancel).ConfigureAwait(false) is not { } answer)
                    {
                        return null;
                    }
                    Interlocked.Increment(ref _handed);
                    log($"{model}: {others} other repl{(others == 1 ? "y" : "ies")} here, so {peer} writes this one ({prompt.Length} tokens, {here.Mark} kept here; ready there in {asked:F0} ms)");
                    gone = true;
                    return (peer, answer);
                }
            }
            return null;
        }
        finally
        {
            if (!gone)
            {
                seat.Move(here: true);
            }
        }
    }

    /// <summary>A handed reply that has to be written here after all, or that broke off half way.</summary>
    internal void Lost(Seat seat, string peer, string why, bool restart, Action<string> log)
    {
        Interlocked.Increment(ref restart ? ref _cameBack : ref _lost);
        _peers.Failed(peer, why, log);
        if (restart)
        {
            seat.Move(here: true);
        }
    }

    private async Task<string?> AskAsync(string peer, string key, string model, int[] prompt, bool extended, KvOffer here, int below,
        Action<string> log, CancellationToken cancel)
    {
        var within = TimeSpan.FromSeconds(Math.Min(LongestAsk.TotalSeconds, 1 + here.Bytes / LeastBytesPerSecond));
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        limit.CancelAfter(within);
        try
        {
            string query = string.Create(CultureInfo.InvariantCulture,
                $"?key={key}&model={Uri.EscapeDataString(model)}&extended={(extended ? 1 : 0)}&mark={here.Mark}&below={below}");
            using var content = new ByteArrayContent(MemoryMarshal.AsBytes(prompt.AsSpan()).ToArray());
            using var resp = await _http.PostAsync($"{peer.TrimEnd('/')}/amql/kv/reply{query}", content, limit.Token).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
            {
                // Busy, being replaced, another model or an older build: no failure. Its other calls say so if the key is wrong.
                return null;
            }
            using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync(limit.Token).ConfigureAwait(false));
            string? ticket = doc.RootElement.GetProperty("ticket").GetString();
            InTime(peer);
            return ticket;
        }
        catch (Exception e) when (KvPeers.Expected(e))
        {
            cancel.ThrowIfCancellationRequested();
            if (e is OperationCanceledException)
            {
                Slow(peer, $"not ready for one within {within.TotalSeconds:F1} s", log);
            }
            else
            {
                _peers.Failed(peer, e.Message, log);
            }
            return null;
        }
    }

    // What belongs to one connection, or is this server's to say.
    private static readonly HashSet<string> Own = new(StringComparer.OrdinalIgnoreCase)
    {
        "Host", "Connection", "Keep-Alive", "Transfer-Encoding", "Upgrade", "TE", "Trailer", "Proxy-Authorization", "Authorization", "Expect",
        "Content-Length", "Content-Type", "Content-Encoding", "Accept-Encoding", TicketHeader,
    };

    private async Task<HttpResponseMessage?> SendAsync(string peer, string ticket, string path, string body, IHeaderDictionary headers,
        Action<string> log, CancellationToken cancel)
    {
        HttpResponseMessage? resp = null;
        try
        {
            using var ask = new HttpRequestMessage(HttpMethod.Post, peer.TrimEnd('/') + path) { Content = new StringContent(body, Encoding.UTF8, "application/json") };
            foreach (var h in headers.Where(h => !Own.Contains(h.Key) && !h.Key.StartsWith(':')))
            {
                ask.Headers.TryAddWithoutValidation(h.Key, (IEnumerable<string?>)h.Value);
            }
            ask.Headers.TryAddWithoutValidation(TicketHeader, ticket);
            resp = await _http.SendAsync(ask, HttpCompletionOption.ResponseHeadersRead, cancel).ConfigureAwait(false);
            if (resp.IsSuccessStatusCode)
            {
                return resp;
            }
            Interlocked.Increment(ref _cameBack);
            log($"reply: {peer} answered {(int)resp.StatusCode} to a request it had room for; it is served here");
        }
        catch (Exception e) when (KvPeers.Expected(e))
        {
            cancel.ThrowIfCancellationRequested();
            Interlocked.Increment(ref _cameBack);
            _peers.Failed(peer, e.Message, log);
        }
        resp?.Dispose();
        return null;
    }

    /// <summary>For <c>GET /amql/status</c>.</summary>
    public JsonObject Describe() => new()
    {
        ["enabled"] = KvPeers.Enabled,
        ["load"] = Load,
        ["handed"] = Interlocked.Read(ref _handed),
        ["taken"] = Interlocked.Read(ref _taken),
        ["came_back"] = Interlocked.Read(ref _cameBack),
        ["broken_off"] = Interlocked.Read(ref _lost),
        ["resting"] = Resting(),
    };

    private JsonArray Resting()
    {
        var now = _time.GetUtcNow();
        lock (_slow)
        {
            return new JsonArray([.. _slow.Where(s => now < s.Value.Until).Select(s => (JsonNode)new JsonObject
            {
                ["url"] = s.Key,
                ["rests_s"] = Math.Ceiling((s.Value.Until - now).TotalSeconds),
                ["error"] = s.Value.Why,
            })]);
        }
    }

    public void Dispose() => _http.Dispose();
}
