using System.Buffers.Binary;
using System.Globalization;
using System.Net;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;

namespace Amql.Server;

/// <summary>A state a server keeps: where its mark is, its bytes, those that do not grow with its rows, and how its
/// first rows are laid out.</summary>
internal readonly record struct KvOffer(int Mark, long Bytes, long Fixed, int Layout)
{
    /// <summary>About what is sent when the first <paramref name="from"/> tokens' rows are left out.</summary>
    public long BytesFrom(int from) => from <= 0 || from >= Mark ? Bytes : Fixed + (long)((Bytes - Fixed) * ((double)(Mark - from) / Mark));
}

/// <summary>
/// Conversations between the memories of a cluster's servers (docs/server.md, "Conversations on every peer"): a
/// prompt whose state another peer (<c>--peers</c>) keeps is given it over the network instead of being read again,
/// and a server about to be replaced leaves what it keeps with a peer. Nothing is set up: each peer is asked, and
/// what comes of it is remembered. One that fails or does not answer in time is left alone for a while, longer each
/// time in a row; one that answers is timed, and not asked for a state that would take longer to come than
/// <see cref="WorthShare"/> of the time to read it. One instance for a server, over all its models. Thread-safe.
/// </summary>
public sealed class KvPeers : IDisposable
{
    /// <summary>Set false by <c>--no-kv-peers</c>: no peer is asked and none is answered.</summary>
    public static bool Enabled { get; set; } = true;

    /// <summary>A state that saves reading fewer tokens than this is not asked for.</summary>
    public const int LeastGain = 1024;

    /// <summary>The share of the time to read the tokens again that a transfer may take.</summary>
    internal const double WorthShare = 0.5;

    // Until a model has read a prompt its speed is not known: a guess, so that a first conversation is asked for too.
    private const double AssumedRowsPerSecond = 2000;

    /// <summary>How long a peer that failed is left alone, and at most after failing again and again.</summary>
    internal TimeSpan FirstRest { get; init; } = TimeSpan.FromSeconds(30);
    internal TimeSpan LongestRest { get; init; } = TimeSpan.FromMinutes(10);

    /// <summary>How long a peer's measured speed stands before a transfer it rules out is tried again.</summary>
    internal TimeSpan SpeedStands { get; init; } = TimeSpan.FromMinutes(10);

    private sealed class Peer
    {
        public int Failures;
        public DateTimeOffset RestsUntil;
        public double BytesPerSecond;      // 0: not known
        public DateTimeOffset MeasuredAt;
        public string? Error;
    }

    private readonly Func<IReadOnlyList<string>> _list;
    private readonly HttpClient _http;
    private readonly TimeProvider _time;
    private readonly Dictionary<string, Peer> _peers = new(StringComparer.OrdinalIgnoreCase);
    private readonly SemaphoreSlim _transfers = new(4, 4);
    private long _asked, _fetched, _fetchedTokens, _fetchedBytes, _gaveUp, _tooSlow, _sent, _sentBytes, _handed, _taken;

    public KvPeers(Func<IReadOnlyList<string>> peers, string? apiKey, Func<HttpMessageHandler>? handler = null, TimeProvider? time = null)
    {
        _list = peers;
        _time = time ?? TimeProvider.System;
        _http = new HttpClient(handler?.Invoke() ?? new SocketsHttpHandler
        {
            ConnectTimeout = TimeSpan.FromSeconds(1),
            PooledConnectionLifetime = TimeSpan.FromMinutes(5),
        }) { Timeout = Timeout.InfiniteTimeSpan };   // every call has its own limit
        if (apiKey is not null)
        {
            _http.DefaultRequestHeaders.TryAddWithoutValidation("Authorization", $"Bearer {apiKey}");
        }
    }

    /// <summary>Whether there is a peer to ask now.</summary>
    public bool Any => Enabled && Ready().Count > 0;

    internal List<string> Ready()
    {
        var list = _list();
        if (list.Count == 0)
        {
            return [];
        }
        var now = _time.GetUtcNow();
        lock (_peers)
        {
            return list.Where(p => !_peers.TryGetValue(p, out var s) || now >= s.RestsUntil).ToList();
        }
    }

    /// <summary>The state of the longest start of <paramref name="prompt"/> a peer keeps, when that goes far enough
    /// past the <paramref name="have"/> tokens this server has and comes quickly enough; else null, and the prompt is
    /// read. <paramref name="rowsPerSecond"/> is how fast this server reads (0: not known yet).
    /// <paramref name="part"/> is this server's own copy of the prompt's start, when a peer may leave its rows out.</summary>
    internal async Task<(int Mark, ChunkedBuffer State, string Peer)?> FetchAsync(string key, int[] prompt, int have, bool extended,
        double rowsPerSecond, Action<string>? log, CancellationToken cancel, KvOffer? part = null)
    {
        if (!Enabled || prompt.Length - have <= LeastGain || Ready() is not { Count: > 0 } peers)
        {
            return null;
        }
        double speed = rowsPerSecond > 0 ? rowsPerSecond : AssumedRowsPerSecond;
        double patience = Math.Clamp((prompt.Length - have) / speed * 0.1, 0.3, 1.0);
        var offers = await AskAsync(peers, key, prompt, extended, TimeSpan.FromSeconds(patience), log, cancel).ConfigureAwait(false);
        foreach (var (peer, offer) in offers.Where(o => o.Offer.Mark - have >= LeastGain).OrderByDescending(o => o.Offer.Mark))
        {
            int mark = offer.Mark;
            // Rows laid out otherwise than this server's own, or by an older build, come whole.
            var rest = part is { } p && p.Layout == offer.Layout ? part : null;
            long bytes = rest is { } r ? offer.BytesFrom(r.Mark) : offer.Bytes;
            double limit = Math.Clamp((mark - have) / speed * WorthShare, 0.2, 60);
            if (Speed(peer) is > 0 and var rate && bytes / rate > limit)
            {
                Interlocked.Increment(ref _tooSlow);
                log?.Invoke($"kv: {mark} tokens kept by {peer} are read again: {Mb(bytes)} at {rate / 1e6:F0} MB/s takes longer than {limit:F1} s");
                continue;
            }
            if (!HasRoom(bytes))
            {
                log?.Invoke($"kv: {mark} tokens kept by {peer} are read again: no memory to receive {Mb(bytes)}");
                continue;
            }
            if (await StateAsync(peer, key, prompt, mark, offer.Bytes, extended, TimeSpan.FromSeconds(limit), log, cancel, rest).ConfigureAwait(false) is { } state)
            {
                return (mark, state, peer);
            }
        }
        return null;
    }

    /// <summary>What each peer keeps of the prompt, those with nothing or no answer left out.</summary>
    private async Task<List<(string Peer, KvOffer Offer)>> AskAsync(IReadOnlyList<string> peers, string key, int[] tokens, bool extended,
        TimeSpan patience, Action<string>? log, CancellationToken cancel)
    {
        Interlocked.Increment(ref _asked);
        var body = Bytes(tokens);
        var answers = await Task.WhenAll(peers.Select(async peer =>
        {
            try
            {
                using var limit = CancellationTokenSource.CreateLinkedTokenSource(cancel);
                limit.CancelAfter(patience);
                using var content = new ByteArrayContent(body);
                using var resp = await _http.PostAsync(Url(peer, "find", key, extended), content, limit.Token).ConfigureAwait(false);
                if (!resp.IsSuccessStatusCode)
                {
                    Failed(peer, Refusal(resp.StatusCode), log);
                    return (peer, default(KvOffer));
                }
                using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync(limit.Token).ConfigureAwait(false));
                Answered(peer);
                var o = doc.RootElement;
                int mark = o.GetProperty("mark").GetInt32();
                // An older build says neither of the last two, and sends whole states whatever it is asked.
                return mark > 0 && mark < tokens.Length
                    ? (peer, new KvOffer(mark, o.GetProperty("bytes").GetInt64(), o.TryGetProperty("fixed", out var f) ? f.GetInt64() : 0,
                        o.TryGetProperty("layout", out var l) ? l.GetInt32() : -1))
                    : (peer, default(KvOffer));
            }
            catch (Exception e) when (Expected(e))
            {
                if (!cancel.IsCancellationRequested)
                {
                    Failed(peer, e is OperationCanceledException ? $"no answer within {patience.TotalMilliseconds:F0} ms" : e.Message, log);
                }
                return (peer, default(KvOffer));
            }
        })).ConfigureAwait(false);
        return answers.Where(a => a.Item2.Mark > 0).Select(a => (a.peer, a.Item2)).ToList();
    }

    private async Task<ChunkedBuffer?> StateAsync(string peer, string key, int[] prompt, int mark, long expected, bool extended, TimeSpan within,
        Action<string>? log, CancellationToken cancel, KvOffer? part = null)
    {
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        limit.CancelAfter(within);
        long start = _time.GetTimestamp(), body = 0;
        var state = new ChunkedBuffer();
        bool entered = false;
        try
        {
            await _transfers.WaitAsync(limit.Token).ConfigureAwait(false);
            entered = true;
            using var ask = new HttpRequestMessage(HttpMethod.Post, Url(peer, "state", key, extended) + $"&mark={mark}" +
                (part is { } p ? $"&from={p.Mark}&layout={p.Layout}" : ""))
            {
                Content = new ByteArrayContent(Bytes(prompt.AsSpan(0, mark))),
            };
            using var resp = await _http.SendAsync(ask, HttpCompletionOption.ResponseHeadersRead, limit.Token).ConfigureAwait(false);
            if (resp.StatusCode is HttpStatusCode.NoContent or HttpStatusCode.ServiceUnavailable)
            {
                return null;   // it has gone since, or the peer has no room to send it
            }
            if (!resp.IsSuccessStatusCode)
            {
                Failed(peer, Refusal(resp.StatusCode), log);
                return null;
            }
            body = _time.GetTimestamp();
            long length = resp.Content.Headers.ContentLength ?? throw new InvalidDataException("the state came without its length");
            if (length > expected * 2 + (64 << 20))
            {
                throw new InvalidDataException($"{Mb(length)} came for a state of {Mb(expected)}");
            }
            await using var from = await resp.Content.ReadAsStreamAsync(limit.Token).ConfigureAwait(false);
            await state.ReceiveAsync(from, length, limit.Token).ConfigureAwait(false);
            Timed(peer, length, _time.GetElapsedTime(body));
            Answered(peer);
            Interlocked.Increment(ref _fetched);
            Interlocked.Add(ref _fetchedTokens, mark);
            Interlocked.Add(ref _fetchedBytes, length);
            log?.Invoke($"kv: {mark} tokens ({Mb(length)}) from {peer} in {_time.GetElapsedTime(start).TotalMilliseconds:F0} ms");
            return state;
        }
        catch (Exception e) when (Expected(e))
        {
            if (cancel.IsCancellationRequested || !entered)
            {
                return null;   // the client went, or this server's own transfers took the time: not the peer's doing
            }
            Interlocked.Increment(ref _gaveUp);
            if (body != 0)
            {
                Timed(peer, state.Length, _time.GetElapsedTime(body));
            }
            Failed(peer, e is OperationCanceledException ? $"{Mb(state.Length)} of {Mb(expected)} within {within.TotalSeconds:F1} s" : e.Message, log);
            return null;
        }
        finally
        {
            if (entered)
            {
                _transfers.Release();
            }
        }
    }

    /// <summary>What each peer keeps of these tokens already.</summary>
    internal async Task<List<(string Peer, KvOffer Offer)>> KeptThereAsync(string key, int[] tokens, bool extended, Action<string>? log, CancellationToken cancel)
    {
        var peers = Ready();
        return peers.Count == 0 ? [] : await AskAsync(peers, key, tokens, extended, TimeSpan.FromSeconds(1), log, cancel).ConfigureAwait(false);
    }

    /// <summary>Tells every peer how far a conversation has come here: its tokens, which conversation it is (a hash, or
    /// null) and its newest branches here. A peer that does not hear it, or is too old to know the call, keeps its copies
    /// until they are idle: no failure.</summary>
    internal async Task PassedAsync(string key, int[] tokens, string? session, IReadOnlyList<(int Mark, TimeSpan Age)> newest, bool extended)
    {
        string query = (session is null ? "" : $"&session={session}") +
            (newest.Count == 0 ? "" : "&newest=" + string.Join(',', newest.Select(n => string.Create(CultureInfo.InvariantCulture, $"{n.Mark}:{n.Age.TotalSeconds:F0}"))));
        var body = Bytes(tokens);
        await Task.WhenAll(Ready().Select(async peer =>
        {
            try
            {
                using var limit = new CancellationTokenSource(TimeSpan.FromSeconds(5));
                using var content = new ByteArrayContent(body);
                using var resp = await _http.PostAsync(Url(peer, "passed", key, extended) + query, content, limit.Token).ConfigureAwait(false);
            }
            catch (Exception e) when (Expected(e))
            {
            }
        })).ConfigureAwait(false);
    }

    /// <summary>Leaves a state with the first peer that takes it, or with <paramref name="only"/>; that peer, or null when none does.</summary>
    internal async Task<string?> HandAsync(string key, int[] tokens, ChunkedBuffer state, TimeSpan age, bool extended, Action<string>? log,
        CancellationToken cancel, string? session = null, string? only = null)
    {
        foreach (string peer in Ready().Where(p => only is null || p == only))
        {
            try
            {
                using var content = new HandedState(tokens, state);
                using var resp = await _http.PostAsync(Url(peer, "hold", key, extended) +
                    $"&age={age.TotalSeconds.ToString("F0", CultureInfo.InvariantCulture)}" + (session is null ? "" : $"&session={session}"), content, cancel).ConfigureAwait(false);
                if (resp.IsSuccessStatusCode)
                {
                    Answered(peer);
                    Interlocked.Increment(ref _handed);
                    return peer;
                }
                if (resp.StatusCode != HttpStatusCode.ServiceUnavailable)   // 503: no room there, or it is being replaced itself
                {
                    Failed(peer, Refusal(resp.StatusCode), log);
                }
            }
            catch (Exception e) when (Expected(e))
            {
                if (cancel.IsCancellationRequested)
                {
                    return null;
                }
                Failed(peer, e.Message, log);
            }
        }
        return null;
    }

    /// <summary>A peer that begins to read a prompt's lower layers for this server (BatchScheduler.Split.cs), with its
    /// answer still coming; null when none does. <paramref name="state"/> is asked for once a peer is there to take it:
    /// a peer says no from the request's head alone.</summary>
    internal async Task<(string Peer, HttpResponseMessage Response, Stream Body)?> SplitAsync(string key, SplitAsk ask, int[] tokens,
        Func<ChunkedBuffer?> state, Action<string>? log, CancellationToken cancel)
    {
        ChunkedBuffer? before = null;
        foreach (string peer in Ready())
        {
            HttpResponseMessage? resp = null;
            try
            {
                string query = string.Create(CultureInfo.InvariantCulture,
                    $"?key={key}&layer={ask.Layer}&from={ask.From}&end={ask.End}&chunk={ask.Chunk}&exact={ask.Exact}&f16={(ask.ExactF16 ? 1 : 0)}&planned={ask.Planned}&four={(ask.FourBit is { } f ? (int)f : -1)}");
                using (var may = CancellationTokenSource.CreateLinkedTokenSource(cancel))
                {
                    may.CancelAfter(TimeSpan.FromSeconds(1));
                    using var free = await _http.GetAsync($"{peer.TrimEnd('/')}/amql/kv/split{query}", may.Token).ConfigureAwait(false);
                    if (free.StatusCode is HttpStatusCode.NotFound or HttpStatusCode.MethodNotAllowed or HttpStatusCode.ServiceUnavailable or HttpStatusCode.Conflict)
                    {
                        continue;   // an older build, busy, or not set to help: no failure
                    }
                    if (!free.IsSuccessStatusCode)
                    {
                        Failed(peer, Refusal(free.StatusCode), log);
                        continue;
                    }
                }
                before ??= state();
                using var limit = CancellationTokenSource.CreateLinkedTokenSource(cancel);
                limit.CancelAfter(TimeSpan.FromSeconds(10));
                var post = new HttpRequestMessage(HttpMethod.Post, $"{peer.TrimEnd('/')}/amql/kv/split{query}") { Content = new HandedState(tokens, before) };
                resp = await _http.SendAsync(post, HttpCompletionOption.ResponseHeadersRead, limit.Token).ConfigureAwait(false);
                if (resp.IsSuccessStatusCode)
                {
                    return (peer, resp, await resp.Content.ReadAsStreamAsync(cancel).ConfigureAwait(false));
                }
                if (resp.StatusCode is not (HttpStatusCode.ServiceUnavailable or HttpStatusCode.Conflict))
                {
                    Failed(peer, Refusal(resp.StatusCode), log);
                }
                resp.Dispose();
            }
            catch (Exception e) when (Expected(e))
            {
                resp?.Dispose();
                if (cancel.IsCancellationRequested)
                {
                    return null;
                }
                Failed(peer, e is OperationCanceledException ? "no answer in time to read a prompt together" : e.Message, log);
            }
        }
        return null;
    }

    private sealed class HandedState(int[] tokens, ChunkedBuffer? state) : HttpContent
    {
        private readonly byte[] _head = Head(tokens);

        private static byte[] Head(int[] tokens)
        {
            var head = new byte[4 + 4 * tokens.Length];
            BinaryPrimitives.WriteInt32LittleEndian(head, tokens.Length);
            Bytes(tokens).CopyTo(head, 4);
            return head;
        }

        protected override bool TryComputeLength(out long length)
        {
            length = _head.Length + (state?.Length ?? 0);
            return true;
        }

        protected override Task SerializeToStreamAsync(Stream stream, TransportContext? context) => SerializeToStreamAsync(stream, context, default);

        protected override async Task SerializeToStreamAsync(Stream stream, TransportContext? context, CancellationToken cancel)
        {
            await stream.WriteAsync(_head, cancel).ConfigureAwait(false);
            if (state is not null)
            {
                await state.SendAsync(stream, cancel).ConfigureAwait(false);
            }
        }
    }

    internal void Sent(long bytes)
    {
        Interlocked.Increment(ref _sent);
        Interlocked.Add(ref _sentBytes, bytes);
    }

    internal void Took() => Interlocked.Increment(ref _taken);

    /// <summary>Whether this host can hold a state in transit and its copy on the device (one memory on some machines).</summary>
    internal static bool HasRoom(long bytes) => Amql.Inference.GpuEngine.HostMemoryAvailable() is var free && (free <= 0 || free > 2 * bytes + Margin);

    private static readonly Lazy<long> s_total = new(() => CudaShim.Enabled && GpuEngine.DeviceMemoryIsHost ? GpuEngine.DeviceMemoryTotal() : 0);

    // Left free beside them: 2 GiB, or the memory limit's where the device's memory is this one.
    private static long Margin => s_total.Value is > 0 and var total ? KvPaging.Defaults.BoundsFor(total, true, 0).Floor : 2L << 30;

    private double Speed(string peer)
    {
        lock (_peers)
        {
            return _peers.TryGetValue(peer, out var s) && _time.GetUtcNow() - s.MeasuredAt < SpeedStands ? s.BytesPerSecond : 0;
        }
    }

    // A short transfer says little of the link; one given up counts for what came.
    private void Timed(string peer, long bytes, TimeSpan took)
    {
        if (bytes < 4 << 20 && took.TotalSeconds < 0.2)
        {
            return;
        }
        lock (_peers)
        {
            var s = StateOf(peer);
            s.BytesPerSecond = Math.Max(1, bytes / Math.Max(1e-4, took.TotalSeconds));
            s.MeasuredAt = _time.GetUtcNow();
        }
    }

    private void Answered(string peer)
    {
        lock (_peers)
        {
            var s = StateOf(peer);
            (s.Failures, s.RestsUntil, s.Error) = (0, default, null);
        }
    }

    internal void Failed(string peer, string why, Action<string>? log)
    {
        TimeSpan rest;
        lock (_peers)
        {
            var s = StateOf(peer);
            var now = _time.GetUtcNow();
            if (now < s.RestsUntil)
            {
                return;   // several requests asked it at once: one failure
            }
            s.Failures++;
            rest = TimeSpan.FromSeconds(Math.Min(LongestRest.TotalSeconds, FirstRest.TotalSeconds * Math.Pow(2, Math.Min(s.Failures - 1, 20))));
            (s.RestsUntil, s.Error) = (now + rest, why);
        }
        log?.Invoke($"kv: {peer} is not asked for conversations for {rest.TotalSeconds:F0} s: {why}");
    }

    private Peer StateOf(string peer) => _peers.TryGetValue(peer, out var s) ? s : _peers[peer] = new Peer();

    /// <summary>For <c>GET /amql/status</c>.</summary>
    public JsonObject Describe()
    {
        var now = _time.GetUtcNow();
        var peers = new JsonArray();
        foreach (string url in _list())
        {
            lock (_peers)
            {
                var s = _peers.GetValueOrDefault(url);
                peers.Add(new JsonObject
                {
                    ["url"] = url,
                    ["rests_s"] = s is not null && s.RestsUntil > now ? Math.Ceiling((s.RestsUntil - now).TotalSeconds) : 0,
                    ["bytes_per_second"] = s is { BytesPerSecond: > 0 } ? Math.Round(s.BytesPerSecond) : null,
                    ["error"] = s?.Error,
                });
            }
        }
        return new JsonObject
        {
            ["enabled"] = Enabled,
            ["asked"] = Interlocked.Read(ref _asked),
            ["fetched"] = Interlocked.Read(ref _fetched),
            ["fetched_tokens"] = Interlocked.Read(ref _fetchedTokens),
            ["fetched_bytes"] = Interlocked.Read(ref _fetchedBytes),
            ["given_up"] = Interlocked.Read(ref _gaveUp),
            ["too_slow"] = Interlocked.Read(ref _tooSlow),
            ["sent"] = Interlocked.Read(ref _sent),
            ["sent_bytes"] = Interlocked.Read(ref _sentBytes),
            ["handed_over"] = Interlocked.Read(ref _handed),
            ["taken_over"] = Interlocked.Read(ref _taken),
            ["peers"] = peers,
        };
    }

    private static string Url(string peer, string what, string key, bool extended) =>
        $"{peer.TrimEnd('/')}/amql/kv/{what}?key={key}&extended={(extended ? 1 : 0)}";

    private static string Refusal(HttpStatusCode status) => status switch
    {
        HttpStatusCode.NotFound or HttpStatusCode.MethodNotAllowed => "it does not share conversations (an older build, or --no-kv-peers)",
        HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden => $"it refused this server's API key ({(int)status})",
        _ => $"it answered {(int)status}",
    };

    internal static bool Expected(Exception e) => e is HttpRequestException or OperationCanceledException or IOException or JsonException
        or InvalidDataException or InvalidOperationException or KeyNotFoundException or FormatException;

    private static byte[] Bytes(ReadOnlySpan<int> tokens) => MemoryMarshal.AsBytes(tokens).ToArray();   // little-endian on every host it runs on

    internal static string Mb(long bytes) => $"{bytes / (1024.0 * 1024):F0} MiB";

    public void Dispose() => _http.Dispose();
}
