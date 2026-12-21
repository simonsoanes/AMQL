using System.Collections.Concurrent;
using System.Net.WebSockets;
using Amql.MicroModel.Hosting;

namespace Amql.MicroModel.Client;

/// <summary>A refusal from the server's data plane (an ERROR section).</summary>
public sealed class MicroStreamException(uint code, string message) : Exception(message)
{
    /// <summary>A <see cref="UnavailableReason"/> value, or a <see cref="MicroWireError"/>.</summary>
    public uint Code { get; } = code;
}

/// <summary>
/// The binary data plane over one WebSocket (<c>GET /amql/micromodels/stream</c>, <see cref="MicroWire"/>).
/// Any number of callers may use it at once: frames are sent one at a time, replies matched to
/// requests by sequence number. For many agents a tick, put them in one frame with
/// <see cref="SendAsync"/> (one round trip, one server tick) rather than one call each.
/// </summary>
public sealed class MicroStreamClient : IMicroRunner
{
    private readonly ClientWebSocket _ws;
    private readonly SemaphoreSlim _send = new(1, 1);
    private readonly ConcurrentDictionary<ulong, TaskCompletionSource<Reply>> _pending = new();
    private readonly CancellationTokenSource _stop = new();
    private readonly Task _receive;
    private readonly MicroFrameWriter _writer = new(64 << 10);
    private long _seq;
    internal int _nextChannel;
    private readonly object _channelLock = new();

    /// <summary>A channel id not in use (ids wrap after 65535: one still bound is skipped, never reused).</summary>
    internal ushort NextChannel()
    {
        lock (_channelLock)
        {
            for (int tries = 0; tries < ushort.MaxValue; tries++)
            {
                _nextChannel = _nextChannel % ushort.MaxValue + 1;   // 1 ... 65535
                ushort id = (ushort)_nextChannel;
                if (!_channels.ContainsKey(id))
                {
                    return id;
                }
            }
        }
        throw new InvalidOperationException("all 65535 channels of this connection are bound: unbind some first");
    }
    private readonly ConcurrentDictionary<ushort, MicroChannel> _channels = new();

    /// <summary>A reply frame (its own buffer: safe to keep).</summary>
    public sealed class Reply(FloatBuffer frame, int length, List<MicroSection> sections)
    {
        public FloatBuffer Frame { get; } = frame;
        public int Length { get; } = length;
        public IReadOnlyList<MicroSection> Sections { get; } = sections;

        /// <summary>The first ERROR as an exception, or null.</summary>
        public MicroStreamException? FirstError()
        {
            foreach (var s in Sections)
            {
                if (s.Kind == MicroWire.Error)
                {
                    var (code, msg) = MicroFrameReader.ReadError(Frame.Bytes[..Length], s);
                    return new MicroStreamException(code, msg);
                }
            }
            return null;
        }

        public ReadOnlySpan<float> Floats(MicroSection s) => Frame.Floats.AsSpan(s.PayloadFloat, s.PayloadBytes / 4);
    }

    private MicroStreamClient(ClientWebSocket ws)
    {
        _ws = ws;
        _receive = Task.Run(ReceiveLoop);
    }

    /// <summary>Connects to <paramref name="server"/> (http(s)://host:port, the server's base address).</summary>
    public static async Task<MicroStreamClient> ConnectAsync(Uri server, string? apiKey = null, CancellationToken ct = default)
    {
        var ws = new ClientWebSocket();
        if (apiKey is not null)
        {
            ws.Options.SetRequestHeader("Authorization", $"Bearer {apiKey}");
        }
        ws.Options.KeepAliveInterval = TimeSpan.FromSeconds(30);
        var b = new UriBuilder(new Uri(MicroModelClient.WithSlash(server), "amql/micromodels/stream"));
        b.Scheme = b.Scheme == "https" ? "wss" : "ws";
        await ws.ConnectAsync(b.Uri, ct);
        return new MicroStreamClient(ws);
    }

    /// <summary>
    /// Sends a frame built by <paramref name="build"/> (sections only: the header is written for you);
    /// returns the reply, or null when the frame asked for none (observations only, no ACK).
    /// </summary>
    public async Task<Reply?> SendAsync(Action<MicroFrameWriter> build, bool ack = false, CancellationToken ct = default)
    {
        TaskCompletionSource<Reply>? wait = null;
        await _send.WaitAsync(ct);
        try
        {
            ulong seq = (ulong)Interlocked.Increment(ref _seq);
            _writer.Begin(seq, ack ? MicroWire.FrameAck : (byte)0);
            build(_writer);
            bool expect = ack || NeedsReply(_writer);
            if (expect)
            {
                wait = new TaskCompletionSource<Reply>(TaskCreationOptions.RunContinuationsAsynchronously);
                _pending[seq] = wait;
            }
            await _ws.SendAsync(_writer.AsMemory(), WebSocketMessageType.Binary, true, ct);
        }
        finally
        {
            _send.Release();
        }
        return wait is null ? null : await wait.Task.WaitAsync(ct);
    }

    private static bool NeedsReply(MicroFrameWriter w)
    {
        var bytes = w.Buffer.Bytes[..w.Length];
        int at = MicroWire.HeaderBytes;
        for (int i = 0; i < w.Sections; i++)
        {
            byte kind = bytes[at];
            if (kind is MicroWire.Bind or MicroWire.Predict)
            {
                return true;
            }
            at += MicroWire.SectionHeaderBytes + (int)System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(bytes[(at + 8)..]);
        }
        return false;
    }

    /// <param name="schemaHash">The caller's feature schema hash (<see cref="FeatureSchemaHash"/>): the server refuses a binding
    /// without one, and one that differs from the model's.</param>
    public async ValueTask<MicroChannel> BindAsync(string key, string schemaHash, int version = MicroWire.Live, CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(schemaHash);
        ushort id = NextChannel();
        var reply = await SendAsync(w => w.Bind(id, key, schemaHash, version), ct: ct);
        if (reply!.FirstError() is { } e)
        {
            throw e;
        }
        var s = reply.Sections.First(s => s.Kind == MicroWire.Bound);
        var (v, i, o, flags) = MicroFrameReader.ReadBound(reply.Frame.Bytes[..reply.Length], s);
        var c = new MicroChannel(id, key, v, i, o, (flags & MicroWire.BoundLive) != 0, (flags & MicroWire.BoundGpu) != 0);
        _channels[id] = c;
        return c;
    }

    public async ValueTask PredictAsync(MicroChannel channel, ReadOnlyMemory<float> features, int rows, Memory<float> outputs, CancellationToken ct = default)
    {
        var reply = await SendAsync(w => w.Predict(channel.Id, features.Span[..(rows * channel.Inputs)], rows), ct: ct);
        if (reply!.FirstError() is { } e)
        {
            throw e;
        }
        var s = reply.Sections.First(s => s.Kind == MicroWire.Prediction);
        reply.Floats(s).CopyTo(outputs.Span);
    }

    public async ValueTask ObserveAsync(MicroChannel channel, ReadOnlyMemory<float> features, ReadOnlyMemory<float> targets, int rows,
        ReadOnlyMemory<float> weightsOrRewards = default, bool rewards = false, CancellationToken ct = default)
    {
        await SendAsync(w => w.Observe(channel.Id, features.Span[..(rows * channel.Inputs)], targets.Span[..(rows * channel.Outputs)], rows,
            weightsOrRewards.Span, rewards), ct: ct);
    }

    /// <summary>Observations, then predictions, in one frame (one round trip, one server tick).</summary>
    public async ValueTask ObserveAndPredictAsync(MicroChannel channel, ReadOnlyMemory<float> observeFeatures, ReadOnlyMemory<float> targets, int observeRows,
        ReadOnlyMemory<float> features, int rows, Memory<float> outputs, CancellationToken ct = default)
    {
        var reply = await SendAsync(w =>
        {
            if (observeRows > 0)
            {
                w.Observe(channel.Id, observeFeatures.Span[..(observeRows * channel.Inputs)], targets.Span[..(observeRows * channel.Outputs)], observeRows);
            }
            w.Predict(channel.Id, features.Span[..(rows * channel.Inputs)], rows);
        }, ct: ct);
        if (reply!.FirstError() is { } e)
        {
            throw e;
        }
        reply.Floats(reply.Sections.First(s => s.Kind == MicroWire.Prediction)).CopyTo(outputs.Span);
    }

    private async Task ReceiveLoop()
    {
        var sections = new List<MicroSection>();
        try
        {
            while (!_stop.IsCancellationRequested && _ws.State == WebSocketState.Open)
            {
                var frame = new FloatBuffer(16 << 10);
                int length = 0;
                ValueWebSocketReceiveResult r;
                do
                {
                    if (length == frame.Capacity)
                    {
                        frame.Grow(length * 2, length);
                    }
                    r = await _ws.ReceiveAsync(frame.AsMemory(frame.Capacity)[length..], _stop.Token);
                    length += r.Count;
                }
                while (!r.EndOfMessage);
                if (r.MessageType == WebSocketMessageType.Close)
                {
                    break;
                }
                var parsed = new List<MicroSection>();
                if (!MicroFrameReader.TryParse(frame.Bytes[..length], out ulong seq, out _, parsed, out _))
                {
                    continue;
                }
                if (_pending.TryRemove(seq, out var tcs))
                {
                    tcs.TrySetResult(new Reply(frame, length, parsed));
                }
                // an unsolicited reply (errors for a fire-and-forget frame) is dropped: errors on
                // observations surface on the next frame that asks for a reply with ACK
            }
        }
        catch (Exception e) when (e is OperationCanceledException or WebSocketException)
        {
        }
        foreach (var (_, tcs) in _pending)
        {
            tcs.TrySetException(new WebSocketException("the micromodel stream closed"));
        }
        _pending.Clear();
    }

    public async ValueTask DisposeAsync()
    {
        try
        {
            if (_ws.State == WebSocketState.Open)
            {
                using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(2));
                await _ws.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, null, cts.Token);
            }
        }
        catch (Exception e) when (e is WebSocketException or OperationCanceledException)
        {
        }
        _stop.Cancel();
        try
        {
            await _receive;
        }
        catch (Exception)
        {
        }
        _ws.Dispose();
        _stop.Dispose();
    }
}
