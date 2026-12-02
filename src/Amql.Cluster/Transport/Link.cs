using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Threading.Channels;
using Amql.Cluster.Memory;

namespace Amql.Cluster.Transport;

/// <summary>
/// A connection to one peer node, over whatever the two nodes share: RDMA
/// (RoCE / InfiniBand verbs, with GPUDirect when the GPU allows) or striped
/// TCP. The operations are the RDMA ones, so code written against a link runs
/// unchanged on either:
/// <list type="bullet">
/// <item><see cref="WriteAsync"/>: one-sided put into a peer's registered
/// buffer; completes when the bytes are in the peer's memory (host or GPU).</item>
/// <item><see cref="ReadAsync"/>: one-sided get.</item>
/// <item><see cref="SendAsync"/> / <see cref="ReceiveAsync"/>: two-sided
/// messages (rendezvous: the receiver's posted buffer is the target of a put,
/// so even messages are never copied).</item>
/// <item>A 32-bit notification can ride on a write and arrives after its bytes.</item>
/// </list>
/// Buffers are <see cref="NativeBuffer"/>s registered with the link; no byte
/// passes through a managed array.
/// </summary>
public abstract class Link : IAsyncDisposable
{
    private const byte CtlRegion = 1;
    private const byte CtlClearToSend = 2;
    private const byte CtlDelivered = 3;
    private const byte CtlReadRequest = 4;
    private const byte CtlReadDone = 5;
    private const byte CtlReadFailed = 6;

    private readonly ConcurrentDictionary<uint, LocalRegion> _regions = new();
    private readonly Channel<RemoteRegion> _adverts = Channel.CreateUnbounded<RemoteRegion>();
    private readonly Channel<(uint Seq, RemoteRegion Target, long Offset, long Max)> _clearToSend = Channel.CreateUnbounded<(uint, RemoteRegion, long, long)>();
    private readonly ConcurrentDictionary<uint, TaskCompletionSource<long>> _receives = new();
    private readonly ConcurrentDictionary<uint, TaskCompletionSource> _reads = new();
    private readonly Channel<uint> _notifications = Channel.CreateUnbounded<uint>();
    private readonly SemaphoreSlim _sendOrder = new(1, 1);
    private uint _nextRegion;
    private uint _nextSeq;
    private volatile Exception? _fault;

    protected Link(PeerInfo peer)
    {
        Peer = peer;
    }

    /// <summary>Who is on the other end, and what it can do.</summary>
    public PeerInfo Peer { get; }

    /// <summary>The other end's address as this side's control connection sees it (not what the peer
    /// says about itself); null when unknown.</summary>
    public System.Net.EndPoint? Remote { get; protected init; }

    /// <summary>The path in use, e.g. "rdma mlx5_0 RoCEv2 gpudirect" or "tcp x8".</summary>
    public abstract string Description { get; }

    /// <summary>Set when the link has failed; every later call throws it.</summary>
    public Exception? Fault => _fault;

    /// <summary>
    /// Registers a buffer for transfers in either direction. Registration pins
    /// the memory for the NIC; do it once for long-lived buffers (weights, KV,
    /// activation scratch), not per transfer.
    /// </summary>
    public LocalRegion Register(NativeBuffer buffer)
    {
        ThrowIfFaulted();
        var region = new LocalRegion(Interlocked.Increment(ref _nextRegion), buffer);
        RegisterCore(region);
        _regions[region.Id] = region;
        return region;
    }

    public void Unregister(LocalRegion region)
    {
        if (_regions.TryRemove(region.Id, out _))
        {
            UnregisterCore(region);
        }
    }

    internal bool TryGetRegion(uint id, out LocalRegion region) => _regions.TryGetValue(id, out region!);

    /// <summary>
    /// Sends our descriptor and returns the peer's next one. Both sides call
    /// it, in the same order, to learn each other's buffers.
    /// </summary>
    public async Task<RemoteRegion> ExchangeAsync(LocalRegion mine, CancellationToken ct = default)
    {
        var msg = new byte[1 + RemoteRegion.WireSize];
        msg[0] = CtlRegion;
        mine.Descriptor.WriteTo(msg.AsSpan(1));
        await SendControlAsync(msg, ct).ConfigureAwait(false);
        return await _adverts.Reader.ReadAsync(ct).ConfigureAwait(false);
    }

    /// <summary>
    /// Puts <paramref name="length"/> bytes from our region into the peer's.
    /// Completes when the bytes are in the peer's memory. With
    /// <paramref name="notify"/>, the peer's <see cref="WaitNotificationAsync"/>
    /// yields the value once the bytes have landed.
    /// </summary>
    public Task WriteAsync(LocalRegion source, long sourceOffset, RemoteRegion target, long targetOffset, long length,
        uint? notify = null, CancellationToken ct = default)
    {
        ThrowIfFaulted();
        source.Buffer.CheckRange(sourceOffset, length);
        if (targetOffset < 0 || (ulong)(targetOffset + length) > target.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(targetOffset), "write outside the peer's region");
        }
        return WriteCoreAsync(source, sourceOffset, target, targetOffset, length, notify, ct);
    }

    /// <summary>Gets bytes from the peer's region into ours.</summary>
    public virtual async Task ReadAsync(LocalRegion destination, long destinationOffset, RemoteRegion source, long sourceOffset, long length,
        CancellationToken ct = default)
    {
        ThrowIfFaulted();
        destination.Buffer.CheckRange(destinationOffset, length);
        // Generic: ask the peer to write into us. Transports with a native
        // one-sided read (RDMA READ) override this.
        uint seq = Interlocked.Increment(ref _nextSeq);
        var done = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _reads[seq] = done;
        var msg = new byte[1 + 4 + RemoteRegion.WireSize + 8 + 4 + 8 + 8];
        msg[0] = CtlReadRequest;
        BinaryPrimitives.WriteUInt32LittleEndian(msg.AsSpan(1), seq);
        destination.Descriptor.WriteTo(msg.AsSpan(5));
        BinaryPrimitives.WriteInt64LittleEndian(msg.AsSpan(37), destinationOffset);
        BinaryPrimitives.WriteUInt32LittleEndian(msg.AsSpan(45), source.Id);
        BinaryPrimitives.WriteInt64LittleEndian(msg.AsSpan(49), sourceOffset);
        BinaryPrimitives.WriteInt64LittleEndian(msg.AsSpan(57), length);
        await SendControlAsync(msg, ct).ConfigureAwait(false);
        using (ct.Register(() => done.TrySetCanceled(ct)))
        {
            await done.Task.ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Sends a message: waits for the peer's next posted receive, puts the
    /// bytes straight into it, then tells the peer the length. Sends are
    /// matched to receives in order.
    /// </summary>
    public async Task SendAsync(LocalRegion source, long offset, long length, CancellationToken ct = default)
    {
        ThrowIfFaulted();
        source.Buffer.CheckRange(offset, length);
        await _sendOrder.WaitAsync(ct).ConfigureAwait(false);
        (uint seq, RemoteRegion target, long targetOffset, long max) cts;
        try
        {
            cts = await _clearToSend.Reader.ReadAsync(ct).ConfigureAwait(false);
        }
        finally
        {
            _sendOrder.Release();
        }
        if (length > cts.max)
        {
            throw new ClusterException($"message of {length:N0} B exceeds the peer's posted receive of {cts.max:N0} B");
        }
        if (length > 0)
        {
            await WriteCoreAsync(source, offset, cts.target, cts.targetOffset, length, null, ct).ConfigureAwait(false);
        }
        var msg = new byte[1 + 4 + 8];
        msg[0] = CtlDelivered;
        BinaryPrimitives.WriteUInt32LittleEndian(msg.AsSpan(1), cts.seq);
        BinaryPrimitives.WriteInt64LittleEndian(msg.AsSpan(5), length);
        await SendControlAsync(msg, ct).ConfigureAwait(false);
    }

    /// <summary>Posts a buffer for the peer's next <see cref="SendAsync"/>; returns the message length.</summary>
    public async Task<long> ReceiveAsync(LocalRegion destination, long offset, long maxLength, CancellationToken ct = default)
    {
        ThrowIfFaulted();
        destination.Buffer.CheckRange(offset, maxLength);
        uint seq = Interlocked.Increment(ref _nextSeq);
        var done = new TaskCompletionSource<long>(TaskCreationOptions.RunContinuationsAsynchronously);
        _receives[seq] = done;
        var msg = new byte[1 + 4 + RemoteRegion.WireSize + 8 + 8];
        msg[0] = CtlClearToSend;
        BinaryPrimitives.WriteUInt32LittleEndian(msg.AsSpan(1), seq);
        destination.Descriptor.WriteTo(msg.AsSpan(5));
        BinaryPrimitives.WriteInt64LittleEndian(msg.AsSpan(37), offset);
        BinaryPrimitives.WriteInt64LittleEndian(msg.AsSpan(45), maxLength);
        await SendControlAsync(msg, ct).ConfigureAwait(false);
        using (ct.Register(() => done.TrySetCanceled(ct)))
        {
            return await done.Task.ConfigureAwait(false);
        }
    }

    /// <summary>The next notification value carried by a peer's write.</summary>
    public ValueTask<uint> WaitNotificationAsync(CancellationToken ct = default) => _notifications.Reader.ReadAsync(ct);

    // ---- for transports ----

    /// <summary>Pins the buffer for the NIC and sets <see cref="LocalRegion.Descriptor"/>.</summary>
    protected abstract void RegisterCore(LocalRegion region);

    protected abstract void UnregisterCore(LocalRegion region);

    /// <summary>The put. Completes once the bytes are in the target's memory.</summary>
    protected abstract Task WriteCoreAsync(LocalRegion source, long sourceOffset, RemoteRegion target, long targetOffset, long length,
        uint? notify, CancellationToken ct);

    /// <summary>A small ordered message on the link's control path.</summary>
    protected abstract ValueTask SendControlAsync(ReadOnlyMemory<byte> message, CancellationToken ct);

    /// <summary>Transports call this when a peer's write with a notification has landed.</summary>
    protected void DeliverNotification(uint value) => _notifications.Writer.TryWrite(value);

    /// <summary>Transports call this for each control message, in order.</summary>
    protected void DeliverControl(ReadOnlySpan<byte> m)
    {
        switch (m[0])
        {
            case CtlRegion:
                _adverts.Writer.TryWrite(RemoteRegion.ReadFrom(m[1..]));
                break;
            case CtlClearToSend:
                _clearToSend.Writer.TryWrite((
                    BinaryPrimitives.ReadUInt32LittleEndian(m[1..]),
                    RemoteRegion.ReadFrom(m[5..]),
                    BinaryPrimitives.ReadInt64LittleEndian(m[37..]),
                    BinaryPrimitives.ReadInt64LittleEndian(m[45..])));
                break;
            case CtlDelivered:
                if (_receives.TryRemove(BinaryPrimitives.ReadUInt32LittleEndian(m[1..]), out var r))
                {
                    r.TrySetResult(BinaryPrimitives.ReadInt64LittleEndian(m[5..]));
                }
                break;
            case CtlReadRequest:
            {
                uint seq = BinaryPrimitives.ReadUInt32LittleEndian(m[1..]);
                var target = RemoteRegion.ReadFrom(m[5..]);
                long targetOffset = BinaryPrimitives.ReadInt64LittleEndian(m[37..]);
                uint sourceId = BinaryPrimitives.ReadUInt32LittleEndian(m[45..]);
                long sourceOffset = BinaryPrimitives.ReadInt64LittleEndian(m[49..]);
                long length = BinaryPrimitives.ReadInt64LittleEndian(m[57..]);
                _ = ServeReadAsync(seq, target, targetOffset, sourceId, sourceOffset, length);
                break;
            }
            case CtlReadDone:
            case CtlReadFailed:
                if (_reads.TryRemove(BinaryPrimitives.ReadUInt32LittleEndian(m[1..]), out var d))
                {
                    if (m[0] == CtlReadDone)
                    {
                        d.TrySetResult();
                    }
                    else
                    {
                        d.TrySetException(new ClusterException("the peer refused the read (unknown region or range)"));
                    }
                }
                break;
            default:
                Fail(new ClusterException($"unknown control message {m[0]}"));
                break;
        }
    }

    private async Task ServeReadAsync(uint seq, RemoteRegion target, long targetOffset, uint sourceId, long sourceOffset, long length)
    {
        var reply = new byte[5];
        BinaryPrimitives.WriteUInt32LittleEndian(reply.AsSpan(1), seq);
        try
        {
            if (!_regions.TryGetValue(sourceId, out var source) || sourceOffset < 0 || sourceOffset + length > source.Buffer.Length)
            {
                reply[0] = CtlReadFailed;
            }
            else
            {
                await WriteCoreAsync(source, sourceOffset, target, targetOffset, length, null, default).ConfigureAwait(false);
                reply[0] = CtlReadDone;
            }
            await SendControlAsync(reply, default).ConfigureAwait(false);
        }
        catch (Exception e)
        {
            Fail(e);
        }
    }

    /// <summary>Marks the link failed and fails everything waiting on it.</summary>
    protected void Fail(Exception e)
    {
        if (_fault != null)
        {
            return;
        }
        _fault = e;
        _adverts.Writer.TryComplete(e);
        _clearToSend.Writer.TryComplete(e);
        _notifications.Writer.TryComplete(e);
        foreach (var r in _receives.Values)
        {
            r.TrySetException(e);
        }
        foreach (var r in _reads.Values)
        {
            r.TrySetException(e);
        }
        OnFault(e);
    }

    protected virtual void OnFault(Exception e) { }

    protected void ThrowIfFaulted()
    {
        if (_fault is { } f)
        {
            throw new ClusterException("link failed: " + f.Message, f);
        }
    }

    public virtual ValueTask DisposeAsync()
    {
        foreach (var r in _regions.Values)
        {
            UnregisterCore(r);
        }
        _regions.Clear();
        Fail(new ObjectDisposedException(GetType().Name));
        GC.SuppressFinalize(this);
        return ValueTask.CompletedTask;
    }

    public override string ToString() => $"{Description} to {Peer}";
}
