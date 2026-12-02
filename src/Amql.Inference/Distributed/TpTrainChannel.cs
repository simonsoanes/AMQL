using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Amql.Cluster.Memory;
using Amql.Cluster.Transport;

namespace Amql.Inference.Distributed;

/// <summary>One message of a training membership: its kind, the kind of the request it
/// answers (<see cref="Echo"/>, 0 on a request), its sequence number (a reply carries its
/// request's), a small header (the caller's encoding, JSON in practice) and an f32 payload.</summary>
public sealed record TpTrainMessage(byte Kind, byte Echo, long Sequence, byte[] Header, float[] Payload);

/// <summary>
/// The wire of a training membership (docs/tensor-parallel-training-review.md): two-sided
/// messages over the cluster link, in strict request and reply between the coordinator and
/// one worker. Each side registers one send and one receive buffer of
/// <see cref="Capacity"/> bytes, agreed in the join; a message larger than that is refused
/// by name, never cut. Layout of a message:
/// <code>
/// [0]        kind
/// [1]        echo: the kind of the request a reply answers (0 on a request)
/// [4, 8)     header bytes (int32)
/// [8, 16)    payload floats (int64)
/// [16, 24)   sequence number (int64): a reply carries its request's
/// [24, …)    header, then the payload (f32) from the next multiple of 4
/// </code>
/// The channel only frames and carries the echo and the sequence; the caller checks them
/// (TrainCluster.Answer refuses a reply that answers another request).
/// The receive is posted before the peer may send (<see cref="PostReceive"/>), so a reply
/// can land while the receiver is still computing.
/// </summary>
public sealed class TpTrainChannel : IDisposable
{
    private const int HeaderAt = 24;

    private readonly Link _link;
    private readonly NativeBuffer _send, _receive;
    private readonly LocalRegion _sendRegion, _receiveRegion;
    private Task<long>? _posted;
    private bool _disposed;

    public TpTrainChannel(Link link, long capacity, TimeSpan timeout)
    {
        if (capacity < 4096)
        {
            throw new ArgumentOutOfRangeException(nameof(capacity), "a training channel holds at least 4 KiB");
        }
        _link = link;
        Capacity = capacity;
        Timeout = timeout;
        _send = NativeBuffer.AllocateHost(capacity);
        _receive = NativeBuffer.AllocateHost(capacity);
        _sendRegion = link.Register(_send);
        _receiveRegion = link.Register(_receive);
    }

    /// <summary>Bytes the largest message may take (header and payload included).</summary>
    public long Capacity { get; }

    /// <summary>How long a receive waits for the peer.</summary>
    public TimeSpan Timeout { get; }

    public string Peer => _link.Peer.Node;

    /// <summary>The bytes a message of <paramref name="headerBytes"/> and <paramref name="floats"/> takes.</summary>
    public static long MessageBytes(int headerBytes, long floats) => HeaderAt + ((headerBytes + 3L) & ~3L) + floats * 4;

    /// <summary>Sends one message; blocks until the peer's posted receive has it.</summary>
    public void Send(byte kind, byte echo, long sequence, ReadOnlySpan<byte> header, ReadOnlySpan<float> payload)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        long total = MessageBytes(header.Length, payload.Length);
        if (total > Capacity)
        {
            throw new TpException($"a training message of {total:N0} bytes exceeds the channel's {Capacity:N0}");
        }
        var head = _send.AsSpan(0, HeaderAt);
        head.Clear();
        head[0] = kind;
        head[1] = echo;
        BinaryPrimitives.WriteInt32LittleEndian(head[4..], header.Length);
        BinaryPrimitives.WriteInt64LittleEndian(head[8..], payload.Length);
        BinaryPrimitives.WriteInt64LittleEndian(head[16..], sequence);
        _send.Write(HeaderAt, header);
        long at = HeaderAt + ((header.Length + 3L) & ~3L);
        if (payload.Length > 0)
        {
            _send.Write(at, MemoryMarshal.AsBytes(payload));
        }
        _link.SendAsync(_sendRegion, 0, total).GetAwaiter().GetResult();
    }

    /// <summary>Posts the receive for the peer's next message (once; <see cref="Receive"/> reuses it).</summary>
    public void PostReceive()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _posted ??= _link.ReceiveAsync(_receiveRegion, 0, Capacity);
    }

    /// <summary>The peer's next message, waiting at most <see cref="Timeout"/> (or until
    /// <paramref name="stop"/>); a timeout throws <see cref="TimeoutException"/>.</summary>
    public TpTrainMessage Receive(CancellationToken stop = default)
    {
        PostReceive();
        var task = _posted!;
        try
        {
            if (!task.Wait(Timeout, stop))
            {
                throw new TimeoutException($"{_link.Peer.Node} did not answer in {Timeout.TotalSeconds:F0} s");
            }
        }
        catch (AggregateException e) when (e.InnerException is { } inner)
        {
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(inner);
        }
        _posted = null;
        long n = task.Result;
        if (n < HeaderAt)
        {
            throw new InvalidDataException($"a training message of {n} bytes");
        }
        var head = _receive.AsSpan(0, HeaderAt);
        byte kind = head[0], echo = head[1];
        long sequence = BinaryPrimitives.ReadInt64LittleEndian(head[16..]);
        int headerBytes = BinaryPrimitives.ReadInt32LittleEndian(head[4..]);
        long floats = BinaryPrimitives.ReadInt64LittleEndian(head[8..]);
        if (headerBytes < 0 || floats < 0 || MessageBytes(headerBytes, floats) != n)
        {
            throw new InvalidDataException($"a training message of {n} bytes says {headerBytes} header bytes and {floats} floats");
        }
        var header = _receive.AsSpan(HeaderAt, headerBytes).ToArray();
        var payload = new float[floats];
        if (floats > 0)
        {
            _receive.Read(HeaderAt + ((headerBytes + 3L) & ~3L), MemoryMarshal.AsBytes(payload.AsSpan()));
        }
        return new TpTrainMessage(kind, echo, sequence, header, payload);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        _link.Unregister(_sendRegion);
        _link.Unregister(_receiveRegion);
        _send.Dispose();
        _receive.Dispose();
    }
}
