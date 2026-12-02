using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Net.Sockets;
using System.Threading.Channels;
using Amql.Cluster.Gpu;
using Amql.Cluster.Memory;

namespace Amql.Cluster.Transport;

/// <summary>
/// The RDMA transport: one-sided RDMA WRITE / READ straight between
/// registered buffers, host or GPU, with a notification after the bytes.
/// The CPU posts a work request and the NICs move the bytes; with GPUDirect
/// the bytes go NIC to GPU over PCIe without touching system memory.
///
/// The queue pair underneath is verbs on Linux and NetworkDirect on Windows
/// (<see cref="IRdmaEndpoint"/>); everything here is shared.
///
/// Where GPUDirect is unavailable a GPU region is <em>staged</em>: the
/// writer's NIC lands chunks in the owner's pinned slots and the owner's copy
/// engine moves them on, so the API stays the same and only the speed drops.
/// Control messages ride the TCP connection the handshake opened.
/// </summary>
internal sealed class RdmaLink : Link, IRdmaEvents
{
    private const byte TypeLandingAdvert = 3;
    private const byte TypeLanded = 4;
    private const byte TypeSlotFree = 5;
    private const byte TypeStagedDone = 6;

    private readonly IRdmaEndpoint _qp;
    private readonly ControlChannel _control;
    private readonly int _chunk;
    private readonly long _maxMessage;
    private readonly SemaphoreSlim _sendSlots;
    private readonly ConcurrentDictionary<ulong, PendingOp> _wrs = new();
    private volatile bool _closing;
    private long _nextWr;
    private long _nextOp;
    private string _gpuPath = "";

    // Our landing zone (made when one of our GPU regions is staged) and its worker.
    private NativeBuffer? _landing;
    private INicMemory? _landingMr;
    private GpuStream? _landingStream;
    private BlockingCollection<byte[]>? _landed;
    private readonly int _landingSlots = 4;

    // The peer's landing zone, for writes into its staged regions.
    private readonly TaskCompletionSource<(RemoteRegion Region, int SlotSize, int Slots)> _peerLanding = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private Channel<int>? _peerFreeSlots;
    private readonly ConcurrentDictionary<ulong, TaskCompletionSource> _stagedOps = new();

    // Our bounce slots, for writes from our staged regions.
    private NativeBuffer? _bounce;
    private INicMemory? _bounceMr;
    private GpuStream? _bounceStream;
    private readonly SemaphoreSlim _bounceLock = new(1, 1);

    public RdmaLink(PeerInfo peer, Socket control, IRdmaEndpoint qp, LinkOptions options) : base(peer)
    {
        Remote = control.RemoteEndPoint;
        _qp = qp;
        _chunk = Math.Max(options.ChunkBytes, 1 << 20);
        _maxMessage = Math.Max(qp.MaxMessage, 1 << 20);
        _sendSlots = new SemaphoreSlim(qp.SendDepth - 8, qp.SendDepth - 8);
        _control = new ControlChannel(control, "amql-rdma-control", OnControlMessage, Fail);
        qp.Start(this);
        _control.Start();
    }

    public override string Description => _qp.Description + (_gpuPath.Length > 0 ? " " + _gpuPath : "");

    protected override void RegisterCore(LocalRegion region)
    {
        var b = region.Buffer;
        var mr = _qp.Register(b, out string how);
        if (b.Kind == BufferKind.Device)
        {
            _gpuPath = how.Split(' ')[0] == "staged" ? "gpu-staged" : how;
        }
        if (mr != null)
        {
            region.State = mr;
            region.Direct = true;
            ulong addr = b.Kind == BufferKind.Device ? b.DevicePointer : (ulong)b.Pointer;
            region.Descriptor = new RemoteRegion(region.Id, b.Kind == BufferKind.Device ? RegionFlags.Device : RegionFlags.None, addr,
                (ulong)b.Length, mr.RemoteKey);
            return;
        }
        region.Direct = false;
        region.Descriptor = new RemoteRegion(region.Id, RegionFlags.Device | RegionFlags.Staged, 0, (ulong)b.Length, 0);
        EnsureLanding(b.Device!);
    }

    protected override void UnregisterCore(LocalRegion region)
    {
        (region.State as INicMemory)?.Release();
        region.State = null;
    }

    protected override ValueTask SendControlAsync(ReadOnlyMemory<byte> message, CancellationToken ct)
    {
        _control.Send(ControlChannel.TypeControl, message.Span);
        return ValueTask.CompletedTask;
    }

    // ---------------- writes ----------------

    protected override Task WriteCoreAsync(LocalRegion source, long sourceOffset, RemoteRegion target, long targetOffset, long length,
        uint? notify, CancellationToken ct)
    {
        if ((target.Flags & RegionFlags.Staged) != 0)
        {
            return StagedWriteAsync(source, sourceOffset, target, targetOffset, length, notify, ct);
        }
        return PutAsync(source, sourceOffset, target.Address + (ulong)targetOffset, target.Key, length, notify, ct);
    }

    /// <summary>RDMA WRITE of a range to a remote address, from the region itself or through our bounce slots.</summary>
    private async Task PutAsync(LocalRegion source, long offset, ulong remote, uint rkey, long length, uint? notify, CancellationToken ct)
    {
        if (source.Direct)
        {
            var mr = (INicMemory)source.State!;
            ulong local = source.Buffer.Kind == BufferKind.Device ? source.Buffer.DeviceAt(offset) : (ulong)source.Buffer.HostAt(offset);
            var tasks = new List<Task>();
            long done = 0;
            do
            {
                long len = Math.Min(_maxMessage, length - done);
                bool last = done + len == length;
                tasks.Add(await PostAsync(false, local + (ulong)done, (uint)len, mr.LocalKey, remote + (ulong)done, rkey,
                    last ? notify : null, ct).ConfigureAwait(false));
                done += len;
            }
            while (done < length);
            await Task.WhenAll(tasks).ConfigureAwait(false);
            return;
        }

        // Our region is GPU memory the NIC cannot reach: copy down chunk by
        // chunk into two registered slots, sending one while filling the other.
        var gpu = source.Buffer.Device!;
        await _bounceLock.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            if (_bounce == null)
            {
                _bounce = NativeBuffer.AllocatePinned(2L * _chunk, gpu);
                _bounceMr = _qp.Register(_bounce, out _)!;
                _bounceStream = gpu.CreateStream();
            }
            int n = (int)((length + _chunk - 1) / _chunk);
            var copied = new GpuEvent[2];
            var sent = new Task?[2];
            for (int i = 0; i < n; i++)
            {
                int s = i % 2;
                if (sent[s] != null)
                {
                    await sent[s]!.ConfigureAwait(false);
                }
                long off = (long)i * _chunk;
                int len = (int)Math.Min(_chunk, length - off);
                _bounceStream!.CopyDeviceToHost(_bounce.HostAt((long)s * _chunk), source.Buffer.DeviceAt(offset + off), len);
                copied[s] = _bounceStream.Record();
                await Task.Run(copied[s].WaitAndRelease, ct).ConfigureAwait(false);
                bool last = i == n - 1;
                sent[s] = await PostAsync(false, (ulong)_bounce.HostAt((long)s * _chunk), (uint)len, _bounceMr!.LocalKey,
                    remote + (ulong)off, rkey, last ? notify : null, ct).ConfigureAwait(false);
            }
            foreach (var t in sent)
            {
                if (t != null)
                {
                    await t.ConfigureAwait(false);
                }
            }
        }
        finally
        {
            _bounceLock.Release();
        }
    }

    /// <summary>Into a peer region its NIC cannot reach: land chunks in its slots, it copies them on.</summary>
    private async Task StagedWriteAsync(LocalRegion source, long sourceOffset, RemoteRegion target, long targetOffset, long length,
        uint? notify, CancellationToken ct)
    {
        var (landing, slotSize, slots) = await _peerLanding.Task.WaitAsync(ct).ConfigureAwait(false);
        ulong op = (ulong)Interlocked.Increment(ref _nextOp);
        var done = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _stagedOps[op] = done;
        long sent = 0;
        do
        {
            int slot = await _peerFreeSlots!.Reader.ReadAsync(ct).ConfigureAwait(false);
            int len = (int)Math.Min(slotSize, length - sent);
            await PutAsync(source, sourceOffset + sent, landing.Address + (ulong)slot * (ulong)slotSize, landing.Key, len, null, ct)
                .ConfigureAwait(false);
            bool last = sent + len == length;
            var m = new byte[4 + 4 + 8 + 4 + 8 + 1 + 1 + 4];
            BinaryPrimitives.WriteInt32LittleEndian(m, slot);
            BinaryPrimitives.WriteUInt32LittleEndian(m.AsSpan(4), target.Id);
            BinaryPrimitives.WriteInt64LittleEndian(m.AsSpan(8), targetOffset + sent);
            BinaryPrimitives.WriteInt32LittleEndian(m.AsSpan(16), len);
            BinaryPrimitives.WriteUInt64LittleEndian(m.AsSpan(20), op);
            m[28] = last ? (byte)1 : (byte)0;
            m[29] = notify.HasValue ? (byte)1 : (byte)0;
            BinaryPrimitives.WriteUInt32LittleEndian(m.AsSpan(30), notify ?? 0);
            _control.Send(TypeLanded, m);
            sent += len;
        }
        while (sent < length);
        await done.Task.WaitAsync(ct).ConfigureAwait(false);
    }

    /// <summary>One-sided read: RDMA READ when both ends are directly addressable.</summary>
    public override async Task ReadAsync(LocalRegion destination, long destinationOffset, RemoteRegion source, long sourceOffset, long length,
        CancellationToken ct = default)
    {
        if (!destination.Direct || (source.Flags & RegionFlags.Staged) != 0)
        {
            await base.ReadAsync(destination, destinationOffset, source, sourceOffset, length, ct).ConfigureAwait(false);
            return;
        }
        ThrowIfFaulted();
        destination.Buffer.CheckRange(destinationOffset, length);
        var mr = (INicMemory)destination.State!;
        ulong local = destination.Buffer.Kind == BufferKind.Device
            ? destination.Buffer.DeviceAt(destinationOffset)
            : (ulong)destination.Buffer.HostAt(destinationOffset);
        var tasks = new List<Task>();
        for (long done = 0; done < length; done += _maxMessage)
        {
            long len = Math.Min(_maxMessage, length - done);
            tasks.Add(await PostAsync(true, local + (ulong)done, (uint)len, mr.LocalKey,
                source.Address + (ulong)(sourceOffset + done), source.Key, null, ct).ConfigureAwait(false));
        }
        await Task.WhenAll(tasks).ConfigureAwait(false);
    }

    /// <summary>Posts one signalled operation; the returned task completes with its completion entry.</summary>
    private async Task<Task> PostAsync(bool read, ulong local, uint length, uint lkey, ulong remote, uint rkey, uint? notify, CancellationToken ct)
    {
        ThrowIfFaulted();
        await _sendSlots.WaitAsync(ct).ConfigureAwait(false);
        ulong id = (ulong)Interlocked.Increment(ref _nextWr);
        var op = new PendingOp(read);
        _wrs[id] = op;
        try
        {
            if (read)
            {
                _qp.PostRead(id, local, length, lkey, remote, rkey);
            }
            else
            {
                _qp.PostWrite(id, local, length, lkey, remote, rkey, notify);
            }
        }
        catch
        {
            _wrs.TryRemove(id, out _);
            _sendSlots.Release();
            throw;
        }
        return op.Done.Task;
    }

    // ---------------- completions (from the endpoint's thread) ----------------

    void IRdmaEvents.Completed(ulong id, string? error)
    {
        if (!_wrs.TryRemove(id, out var op))
        {
            return;
        }
        _sendSlots.Release();
        if (error == null)
        {
            op.Done.TrySetResult();
            return;
        }
        var e = new ClusterException($"RDMA {(op.Read ? "read" : "write")} failed: {error}");
        op.Done.TrySetException(e);
        if (!_closing)
        {
            Fail(e);
        }
    }

    void IRdmaEvents.Notified(uint value) => DeliverNotification(value);

    void IRdmaEvents.Faulted(Exception e)
    {
        if (!_closing)
        {
            Fail(e);
        }
    }

    private sealed class PendingOp(bool read)
    {
        public bool Read { get; } = read;
        public TaskCompletionSource Done { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
    }

    // ---------------- staging (GPU memory without GPUDirect) ----------------

    private void EnsureLanding(GpuDevice gpu)
    {
        lock (_stagedOps)
        {
            if (_landing != null)
            {
                return;
            }
            _landing = NativeBuffer.AllocatePinned((long)_landingSlots * _chunk, gpu);
            _landingMr = _qp.Register(_landing, out _)!;
            _landingStream = gpu.CreateStream();
            _landed = new BlockingCollection<byte[]>();
            new Thread(LandingLoop) { IsBackground = true, Name = "amql-rdma-landing" }.Start();
            var m = new byte[RemoteRegion.WireSize + 8];
            new RemoteRegion(0, RegionFlags.None, (ulong)_landing.Pointer, (ulong)_landing.Length, _landingMr.RemoteKey).WriteTo(m);
            BinaryPrimitives.WriteInt32LittleEndian(m.AsSpan(32), _chunk);
            BinaryPrimitives.WriteInt32LittleEndian(m.AsSpan(36), _landingSlots);
            _control.Send(TypeLandingAdvert, m);
        }
    }

    /// <summary>Copies each landed chunk to its GPU region in arrival order, then frees the slot.</summary>
    private void LandingLoop()
    {
        try
        {
            foreach (var m in _landed!.GetConsumingEnumerable())
            {
                int slot = BinaryPrimitives.ReadInt32LittleEndian(m);
                uint regionId = BinaryPrimitives.ReadUInt32LittleEndian(m.AsSpan(4));
                long offset = BinaryPrimitives.ReadInt64LittleEndian(m.AsSpan(8));
                int len = BinaryPrimitives.ReadInt32LittleEndian(m.AsSpan(16));
                if (!TryGetRegion(regionId, out var region) || offset < 0 || offset + len > region.Buffer.Length)
                {
                    throw new ClusterException($"peer landed data for unknown region {regionId} or outside it");
                }
                _landingStream!.CopyHostToDevice(region.Buffer.DeviceAt(offset), _landing!.HostAt((long)slot * _chunk), len);
                _landingStream.Record().WaitAndRelease();
                _control.Send(TypeSlotFree, m.AsSpan(0, 4));
                if (m[28] == 1)
                {
                    if (m[29] == 1)
                    {
                        DeliverNotification(BinaryPrimitives.ReadUInt32LittleEndian(m.AsSpan(30)));
                    }
                    _control.Send(TypeStagedDone, m.AsSpan(20, 8));
                }
            }
        }
        catch (Exception e)
        {
            if (!_closing)
            {
                Fail(e);
            }
        }
    }

    private void OnControlMessage(byte type, ReadOnlySpan<byte> body)
    {
        switch (type)
        {
            case ControlChannel.TypeControl:
                DeliverControl(body);
                break;
            case TypeLandingAdvert:
            {
                int slots = BinaryPrimitives.ReadInt32LittleEndian(body[36..]);
                _peerFreeSlots = System.Threading.Channels.Channel.CreateUnbounded<int>();
                for (int i = 0; i < slots; i++)
                {
                    _peerFreeSlots.Writer.TryWrite(i);
                }
                _peerLanding.TrySetResult((RemoteRegion.ReadFrom(body), BinaryPrimitives.ReadInt32LittleEndian(body[32..]), slots));
                break;
            }
            case TypeLanded:
                _landed?.Add(body.ToArray());
                break;
            case TypeSlotFree:
                _peerFreeSlots?.Writer.TryWrite(BinaryPrimitives.ReadInt32LittleEndian(body));
                break;
            case TypeStagedDone:
                if (_stagedOps.TryRemove(BinaryPrimitives.ReadUInt64LittleEndian(body), out var t))
                {
                    t.TrySetResult();
                }
                break;
        }
    }

    protected override void OnFault(Exception e)
    {
        foreach (var op in _wrs.Values)
        {
            op.Done.TrySetException(e);
        }
        foreach (var t in _stagedOps.Values)
        {
            t.TrySetException(e);
        }
        _peerLanding.TrySetException(e);
    }

    public override async ValueTask DisposeAsync()
    {
        _closing = true;
        await base.DisposeAsync().ConfigureAwait(false);
        _control.Dispose();
        _landed?.CompleteAdding();
        _qp.Dispose();
        _landingMr?.Release();
        _bounceMr?.Release();
        _landingStream?.Dispose();
        _bounceStream?.Dispose();
        _landing?.Dispose();
        _bounce?.Dispose();
    }
}
