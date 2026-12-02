using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Net.Sockets;
using Amql.Cluster.Gpu;
using Amql.Cluster.Memory;

namespace Amql.Cluster.Transport;

/// <summary>
/// The portable transport: one control connection plus N data stripes, each
/// with its own sender and receiver thread so a large write keeps several
/// cores' worth of kernel TCP busy at once. Bytes go from the registered
/// buffer to the socket and from the socket into the registered buffer: the
/// only copies are the kernel's. GPU memory on either side moves through
/// pinned slots with the copy engine overlapped against the network.
/// </summary>
internal sealed class TcpLink : Link
{
    private const int HeaderSize = 40;

    private readonly ControlChannel _control;
    private readonly Stripe[] _stripes;
    private readonly int _chunk;
    private readonly ConcurrentDictionary<ulong, TaskCompletionSource> _pending = new();
    private readonly ConcurrentDictionary<ulong, InboundOp> _inbound = new();
    private long _nextOp;
    private int _nextStripe;

    public TcpLink(PeerInfo peer, Socket control, Socket[] data, LinkOptions options) : base(peer)
    {
        Remote = control.RemoteEndPoint;
        _chunk = options.ChunkBytes;
        _control = new ControlChannel(control, "amql-link-control", OnControlMessage, Fail);
        _stripes = new Stripe[data.Length];
        for (int i = 0; i < data.Length; i++)
        {
            _stripes[i] = new Stripe(this, i, data[i]);
        }
        _control.Start();
        foreach (var s in _stripes)
        {
            s.Start();
        }
    }

    public override string Description => $"tcp x{_stripes.Length}";

    protected override void RegisterCore(LocalRegion region)
    {
        var b = region.Buffer;
        region.Descriptor = new RemoteRegion(region.Id, b.Kind == BufferKind.Device ? RegionFlags.Device : RegionFlags.None, 0, (ulong)b.Length, 0);
    }

    protected override void UnregisterCore(LocalRegion region) { }

    protected override ValueTask SendControlAsync(ReadOnlyMemory<byte> message, CancellationToken ct)
    {
        _control.Send(ControlChannel.TypeControl, message.Span);
        return ValueTask.CompletedTask;
    }

    private void OnControlMessage(byte type, ReadOnlySpan<byte> body)
    {
        if (type == ControlChannel.TypeAck)
        {
            if (_pending.TryRemove(BinaryPrimitives.ReadUInt64LittleEndian(body), out var tcs))
            {
                tcs.TrySetResult();
            }
            return;
        }
        DeliverControl(body);
    }

    protected override Task WriteCoreAsync(LocalRegion source, long sourceOffset, RemoteRegion target, long targetOffset, long length,
        uint? notify, CancellationToken ct)
    {
        ulong op = (ulong)Interlocked.Increment(ref _nextOp);
        var done = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _pending[op] = done;
        if (length == 0)
        {
            // Still a round trip, so a zero-length write with a notification arrives.
            _stripes[0].Enqueue(new Job(op, source, target, length, notify, [(sourceOffset, targetOffset, 0)]));
            return done.Task;
        }

        // Deal chunks round-robin, starting where the last write left off so
        // small writes spread over the stripes too.
        int n = (int)((length + _chunk - 1) / _chunk);
        int stripes = Math.Min(_stripes.Length, n);
        var lists = new List<(long, long, int)>[stripes];
        for (int i = 0; i < stripes; i++)
        {
            lists[i] = new List<(long, long, int)>(n / stripes + 1);
        }
        for (int c = 0; c < n; c++)
        {
            long off = (long)c * _chunk;
            int len = (int)Math.Min(_chunk, length - off);
            lists[c % stripes].Add((sourceOffset + off, targetOffset + off, len));
        }
        int first = Interlocked.Increment(ref _nextStripe);
        for (int i = 0; i < stripes; i++)
        {
            _stripes[(first + i) % _stripes.Length].Enqueue(new Job(op, source, target, length, notify, lists[i]));
        }
        if (ct.CanBeCanceled)
        {
            ct.Register(() => done.TrySetCanceled(ct));
        }
        return done.Task;
    }

    /// <summary>Counts landed bytes of a peer's write; the last chunk acks and notifies.</summary>
    private void Credit(ulong op, long total, bool hasNotify, uint notify, long bytes)
    {
        bool complete;
        if (bytes == total)
        {
            complete = true;
        }
        else
        {
            var st = _inbound.GetOrAdd(op, _ => new InboundOp());
            complete = Interlocked.Add(ref st.Received, bytes) == total;
            if (complete)
            {
                _inbound.TryRemove(op, out _);
            }
        }
        if (!complete)
        {
            return;
        }
        if (hasNotify)
        {
            DeliverNotification(notify);
        }
        Span<byte> ack = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(ack, op);
        _control.Send(ControlChannel.TypeAck, ack);
    }

    protected override void OnFault(Exception e)
    {
        foreach (var p in _pending.Values)
        {
            p.TrySetException(e);
        }
        _pending.Clear();
    }

    public override async ValueTask DisposeAsync()
    {
        await base.DisposeAsync().ConfigureAwait(false);
        _control.Dispose();
        foreach (var s in _stripes)
        {
            s.Dispose();
        }
    }

    private sealed class InboundOp
    {
        public long Received;
    }

    private sealed record Job(ulong Op, LocalRegion Source, RemoteRegion Target, long Total, uint? Notify, List<(long Src, long Dst, int Len)> Chunks);

    /// <summary>One data connection: a sender thread, a receiver thread, and GPU staging slots made on first use.</summary>
    private sealed unsafe class Stripe : IDisposable
    {
        private const int Slots = 3;

        private readonly TcpLink _link;
        private readonly Socket _socket;
        private readonly BlockingCollection<Job> _jobs = new();
        private readonly Thread _sender;
        private readonly Thread _receiver;
        private volatile bool _closing;

        // Send side staging (device sources).
        private NativeBuffer?[] _sendSlots = new NativeBuffer?[2];
        private GpuStream? _sendStream;

        // Receive side staging (device targets): slots, a stream, and a thread
        // that waits for each copy before crediting it.
        private readonly NativeBuffer?[] _recvSlots = new NativeBuffer?[Slots];
        private GpuStream? _recvStream;
        private readonly SemaphoreSlim _freeSlots = new(Slots, Slots);
        private readonly BlockingCollection<(GpuEvent Done, ulong Op, long Total, bool HasNotify, uint Notify, int Len)> _copies = new();
        private Thread? _completer;

        public Stripe(TcpLink link, int index, Socket socket)
        {
            _link = link;
            _socket = socket;
            _sender = new Thread(SendLoop) { IsBackground = true, Name = $"amql-tcp-send-{index}" };
            _receiver = new Thread(ReceiveLoop) { IsBackground = true, Name = $"amql-tcp-recv-{index}" };
        }

        public void Start()
        {
            _sender.Start();
            _receiver.Start();
        }

        public void Enqueue(Job job) => _jobs.Add(job);

        private void SendLoop()
        {
            var header = new byte[HeaderSize];
            try
            {
                foreach (var job in _jobs.GetConsumingEnumerable())
                {
                    var buf = job.Source.Buffer;
                    if (buf.IsHostAccessible)
                    {
                        foreach (var (src, dst, len) in job.Chunks)
                        {
                            WriteHeader(header, job, dst, len);
                            Wire.SendAll(_socket, header);
                            Wire.SendAll(_socket, new ReadOnlySpan<byte>((byte*)buf.Pointer + src, len));
                        }
                    }
                    else
                    {
                        SendFromDevice(job, header);
                    }
                }
            }
            catch (Exception e)
            {
                if (!_closing)
                {
                    _link.Fail(e);
                }
            }
        }

        /// <summary>Device source: copy chunk i+2 down while chunk i goes out on the wire.</summary>
        private void SendFromDevice(Job job, byte[] header)
        {
            var buf = job.Source.Buffer;
            _sendStream ??= buf.Device!.CreateStream();
            for (int i = 0; i < 2; i++)
            {
                _sendSlots[i] ??= NativeBuffer.AllocatePinned(_link._chunk, buf.Device);
            }
            var chunks = job.Chunks;
            var ready = new GpuEvent[2];
            for (int i = 0; i < Math.Min(2, chunks.Count); i++)
            {
                _sendStream.CopyDeviceToHost(_sendSlots[i]!.Pointer, buf.DeviceAt(chunks[i].Src), chunks[i].Len);
                ready[i] = _sendStream.Record();
            }
            for (int i = 0; i < chunks.Count; i++)
            {
                int s = i % 2;
                ready[s].WaitAndRelease();
                WriteHeader(header, job, chunks[i].Dst, chunks[i].Len);
                Wire.SendAll(_socket, header);
                Wire.SendAll(_socket, new ReadOnlySpan<byte>((byte*)_sendSlots[s]!.Pointer, chunks[i].Len));
                if (i + 2 < chunks.Count)
                {
                    var next = chunks[i + 2];
                    _sendStream.CopyDeviceToHost(_sendSlots[s]!.Pointer, buf.DeviceAt(next.Src), next.Len);
                    ready[s] = _sendStream.Record();
                }
            }
        }

        private static void WriteHeader(byte[] h, Job job, long dst, int len)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(h, job.Target.Id);
            BinaryPrimitives.WriteInt32LittleEndian(h.AsSpan(4), len);
            BinaryPrimitives.WriteUInt64LittleEndian(h.AsSpan(8), job.Op);
            BinaryPrimitives.WriteInt64LittleEndian(h.AsSpan(16), dst);
            BinaryPrimitives.WriteInt64LittleEndian(h.AsSpan(24), job.Total);
            BinaryPrimitives.WriteUInt32LittleEndian(h.AsSpan(32), job.Notify ?? 0);
            h[36] = job.Notify.HasValue ? (byte)1 : (byte)0;
        }

        private void ReceiveLoop()
        {
            var h = new byte[HeaderSize];
            int slot = 0;
            try
            {
                while (true)
                {
                    Wire.ReceiveAll(_socket, h);
                    uint regionId = BinaryPrimitives.ReadUInt32LittleEndian(h);
                    int len = BinaryPrimitives.ReadInt32LittleEndian(h.AsSpan(4));
                    ulong op = BinaryPrimitives.ReadUInt64LittleEndian(h.AsSpan(8));
                    long dst = BinaryPrimitives.ReadInt64LittleEndian(h.AsSpan(16));
                    long total = BinaryPrimitives.ReadInt64LittleEndian(h.AsSpan(24));
                    uint notify = BinaryPrimitives.ReadUInt32LittleEndian(h.AsSpan(32));
                    bool hasNotify = h[36] != 0;

                    if (!_link.TryGetRegion(regionId, out var region) || dst < 0 || dst + len > region.Buffer.Length)
                    {
                        throw new ClusterException($"peer wrote to unknown region {regionId} or outside it");
                    }
                    var buf = region.Buffer;
                    if (buf.IsHostAccessible)
                    {
                        Wire.ReceiveAll(_socket, new Span<byte>((byte*)buf.Pointer + dst, len));
                        _link.Credit(op, total, hasNotify, notify, len);
                        continue;
                    }

                    // Device target: land in a pinned slot, copy up asynchronously.
                    if (_recvStream == null)
                    {
                        _recvStream = buf.Device!.CreateStream();
                        _completer = new Thread(CompleteLoop) { IsBackground = true, Name = _receiver.Name + "-gpu" };
                        _completer.Start();
                    }
                    _freeSlots.Wait();
                    var s = _recvSlots[slot] ??= NativeBuffer.AllocatePinned(_link._chunk, buf.Device);
                    slot = (slot + 1) % Slots;
                    Wire.ReceiveAll(_socket, new Span<byte>((byte*)s.Pointer, len));
                    _recvStream.CopyHostToDevice(buf.DeviceAt(dst), s.Pointer, len);
                    _copies.Add((_recvStream.Record(), op, total, hasNotify, notify, len));
                }
            }
            catch (Exception e)
            {
                if (!_closing)
                {
                    _link.Fail(e);
                }
            }
        }

        private void CompleteLoop()
        {
            try
            {
                foreach (var c in _copies.GetConsumingEnumerable())
                {
                    c.Done.WaitAndRelease();
                    _freeSlots.Release();
                    _link.Credit(c.Op, c.Total, c.HasNotify, c.Notify, c.Len);
                }
            }
            catch (Exception e)
            {
                if (!_closing)
                {
                    _link.Fail(e);
                }
            }
        }

        public void Dispose()
        {
            _closing = true;
            _jobs.CompleteAdding();
            _copies.CompleteAdding();
            try
            {
                _socket.Shutdown(SocketShutdown.Both);
            }
            catch (Exception)
            {
            }
            _socket.Dispose();
            _sender.Join(2000);
            _completer?.Join(2000);
            _sendStream?.Dispose();
            _recvStream?.Dispose();
            foreach (var b in _sendSlots)
            {
                b?.Dispose();
            }
            foreach (var b in _recvSlots)
            {
                b?.Dispose();
            }
        }
    }
}
