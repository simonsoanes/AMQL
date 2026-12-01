using System.Collections.Concurrent;
using System.Net;
using Amql.Cluster.Interop;
using Amql.Cluster.Memory;

namespace Amql.Cluster.Transport;

/// <summary>
/// An opened NetworkDirect adapter (one RDMA NIC port as Windows exposes it
/// to user mode), shared by every link that uses it.
/// </summary>
internal sealed unsafe class NdAdapter
{
    private static readonly ConcurrentDictionary<(Guid, ulong), NdAdapter> Opened = new();

    public NdProvider Provider { get; }
    public nint Adapter { get; }
    public nint File { get; }
    public ushort VendorId { get; }
    public ushort DeviceId { get; }
    public long MaxRegistration { get; }
    public uint MaxTransfer { get; }
    public uint MaxInboundReadLimit { get; }
    public uint MaxOutboundReadLimit { get; }
    public uint MaxReceiveDepth { get; }
    public uint MaxInitiatorDepth { get; }
    public uint MaxCompletionDepth { get; }
    public uint Flags { get; }

    private NdAdapter(NdProvider provider, nint adapter, nint file, byte* info)
    {
        Provider = provider;
        Adapter = adapter;
        File = file;
        VendorId = *(ushort*)(info + Nd.InfoVendorId);
        DeviceId = *(ushort*)(info + Nd.InfoDeviceId);
        MaxRegistration = (long)*(nuint*)(info + Nd.InfoMaxRegistrationSize);
        MaxTransfer = *(uint*)(info + Nd.InfoMaxTransferLength);
        MaxInboundReadLimit = *(uint*)(info + Nd.InfoMaxInboundReadLimit);
        MaxOutboundReadLimit = *(uint*)(info + Nd.InfoMaxOutboundReadLimit);
        MaxReceiveDepth = *(uint*)(info + Nd.InfoMaxReceiveQueueDepth);
        MaxInitiatorDepth = *(uint*)(info + Nd.InfoMaxInitiatorQueueDepth);
        MaxCompletionDepth = *(uint*)(info + Nd.InfoMaxCompletionQueueDepth);
        Flags = *(uint*)(info + Nd.InfoAdapterFlags);
    }

    public string Vendor => VendorId switch
    {
        0x15b3 or 0x02c9 => "Mellanox",
        0x1425 => "Chelsio",
        0x8086 => "Intel",
        0x14e4 => "Broadcom",
        _ => $"vendor 0x{VendorId:x4}",
    };

    /// <summary>The adapter that owns <paramref name="address"/>, or null with the reason.</summary>
    public static NdAdapter? ForAddress(IPAddress address, out string? why)
    {
        if (address.IsIPv4MappedToIPv6)
        {
            address = address.MapToIPv4();
        }
        if (Nd.Providers.Count == 0)
        {
            why = Nd.Failure;
            return null;
        }
        foreach (var p in Nd.Providers)
        {
            if (p.Resolve(address) is not { } id)
            {
                continue;
            }
            try
            {
                why = null;
                return Opened.GetOrAdd((p.Id, id), _ => Open(p, id));
            }
            catch (ClusterException e)
            {
                why = e.Message;
                return null;
            }
        }
        var all = Nd.Providers.SelectMany(p => p.Addresses()).Select(a => a.ToString()).ToList();
        why = $"{address} is not on an RDMA adapter (NetworkDirect addresses: {(all.Count > 0 ? string.Join(", ", all) : "none")})";
        return null;
    }

    private static NdAdapter Open(NdProvider provider, ulong id)
    {
        Guid iid = Nd.IID_IND2Adapter;
        nint adapter;
        Nd.Check(Nd.ProviderOpenAdapter(provider.Object, &iid, id, &adapter), "OpenAdapter");
        nint file;
        int hr = Nd.AdapterCreateOverlappedFile(adapter, &file);
        if (Nd.Failed(hr))
        {
            Nd.Release(adapter);
            Nd.Check(hr, "CreateOverlappedFile");
        }
        byte* info = stackalloc byte[Nd.SizeofAdapterInfo];
        new Span<byte>(info, Nd.SizeofAdapterInfo).Clear();
        *(uint*)info = Nd.ND_VERSION_2;
        uint bytes = Nd.SizeofAdapterInfo;
        hr = Nd.AdapterQuery(adapter, info, &bytes);
        if (Nd.Failed(hr))
        {
            Kernel32.CloseHandle(file);
            Nd.Release(adapter);
            Nd.Check(hr, "Adapter.Query");
        }
        return new NdAdapter(provider, adapter, file, info);
    }

    /// <summary>Registers host memory for local and remote access.</summary>
    public NdMemory Register(void* p, long length)
    {
        Guid iid = Nd.IID_IND2MemoryRegion;
        nint mr;
        Nd.Check(Nd.AdapterCreateMemoryRegion(Adapter, &iid, File, &mr), "CreateMemoryRegion");
        using var ov = new NdOverlapped();
        try
        {
            Nd.Complete(mr, Nd.MrRegister(mr, p, (nuint)length,
                Nd.ND_MR_FLAG_ALLOW_LOCAL_WRITE | Nd.ND_MR_FLAG_ALLOW_REMOTE_READ | Nd.ND_MR_FLAG_ALLOW_REMOTE_WRITE, ov.Reset()),
                ov, $"MemoryRegion.Register ({length:N0} B)");
        }
        catch
        {
            Nd.Release(mr);
            throw;
        }
        return new NdMemory(mr);
    }

    public override string ToString() => $"{Vendor} 0x{DeviceId:x4} via {Provider}";
}

internal sealed unsafe class NdMemory : INicMemory
{
    private nint _mr;

    public NdMemory(nint mr)
    {
        _mr = mr;
        LocalKey = Nd.MrLocalToken(mr);
        RemoteKey = Nd.MrRemoteToken(mr);
    }

    public uint LocalKey { get; }
    public uint RemoteKey { get; }

    public void Release()
    {
        nint mr = Interlocked.Exchange(ref _mr, 0);
        if (mr == 0)
        {
            return;
        }
        using var ov = new NdOverlapped();
        try
        {
            Nd.Complete(mr, Nd.MrDeregister(mr, ov.Reset()), ov, "MemoryRegion.Deregister", 5000);
        }
        catch (ClusterException)
        {
            // Releasing the object frees the registration regardless.
        }
        Nd.Release(mr);
    }
}

/// <summary>
/// A NetworkDirect queue pair (Windows). ND has no write-with-immediate, so
/// a notification is a 4-byte send posted right behind the write: on a
/// reliable connection the receiver sees the send only after the write's
/// bytes are in place. ND connects queue pairs through its own connection
/// manager (connector and listener on the RDMA adapter's IP address), so the
/// listening node advertises an ND port in its Hello and the other dials it.
/// </summary>
internal sealed unsafe class NdQueuePair : IRdmaEndpoint
{
    private const int Depth = 512;
    private const int RecvDepth = 256;
    private const int Slot = 8;
    private const long RecvTag = 1L << 62;

    private readonly NdAdapter _adapter;
    private readonly IPAddress _local;
    private readonly object _post = new();
    private readonly NativeBuffer _slots; // [Depth send slots][RecvDepth receive slots], 8 bytes each
    private readonly NdMemory _slotsMr;
    private readonly uint _recvDepth;
    private nint _cq;
    private nint _qp;
    private nint _listener;
    private nint _connector;
    private IRdmaEvents? _events;
    private Thread? _poller;
    private volatile bool _closing;

    public NdQueuePair(NdAdapter adapter, IPAddress local, bool listen)
    {
        _adapter = adapter;
        _local = local.IsIPv4MappedToIPv6 ? local.MapToIPv4() : local;
        _recvDepth = Math.Min(RecvDepth, adapter.MaxReceiveDepth);
        uint initDepth = Math.Min(2 * Depth, adapter.MaxInitiatorDepth);
        SendDepth = (int)Math.Min(Depth, initDepth / 2);
        _slots = NativeBuffer.AllocateHost((long)(Depth + RecvDepth) * Slot);
        try
        {
            _slotsMr = adapter.Register((void*)_slots.Pointer, _slots.Length);
            Guid iid = Nd.IID_IND2CompletionQueue;
            nint cq;
            Nd.Check(Nd.AdapterCreateCompletionQueue(adapter.Adapter, &iid, adapter.File,
                Math.Min(initDepth + _recvDepth, adapter.MaxCompletionDepth), 0, 0, &cq), "CreateCompletionQueue");
            _cq = cq;
            iid = Nd.IID_IND2QueuePair;
            nint qp;
            Nd.Check(Nd.AdapterCreateQueuePair(adapter.Adapter, &iid, _cq, _cq, 0, _recvDepth, initDepth, 1, 1, 0, &qp),
                "CreateQueuePair");
            _qp = qp;
            // Receives first: the peer may write-and-notify as soon as the connection is up.
            for (int i = 0; i < _recvDepth; i++)
            {
                PostReceive(i);
            }
            if (listen)
            {
                iid = Nd.IID_IND2Listener;
                nint l;
                Nd.Check(Nd.AdapterCreateListener(adapter.Adapter, &iid, adapter.File, &l), "CreateListener");
                _listener = l;
                byte[] sa = Nd.SockAddr(new IPEndPoint(_local, 0));
                fixed (byte* p = sa)
                {
                    Nd.Check(Nd.ListenerBind(_listener, p, (uint)sa.Length), "Listener.Bind");
                }
                Nd.Check(Nd.ListenerListen(_listener, 1), "Listener.Listen");
                byte* bound = stackalloc byte[32];
                uint len = 32;
                Nd.Check(Nd.ListenerGetLocalAddress(_listener, bound, &len), "Listener.GetLocalAddress");
                ListenAddress = Nd.FromSockAddr(bound, len);
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Where the peer should dial, when this side listens.</summary>
    public IPEndPoint? ListenAddress { get; }

    public NdAddress Address => new(_local.GetAddressBytes(), (ushort)(ListenAddress?.Port ?? 0));

    public string Description => $"rdma networkdirect {_adapter.Vendor} {_local}";

    public int SendDepth { get; }

    public long MaxMessage => _adapter.MaxTransfer is > 0 and var m ? Math.Min(m, 1L << 30) : 1L << 30;

    /// <summary>Waits for the peer's connection request on our ND listener and accepts it.</summary>
    public void Accept(TimeSpan timeout)
    {
        uint ms = (uint)timeout.TotalMilliseconds;
        _connector = CreateConnector();
        using var ov = new NdOverlapped();
        Nd.Complete(_listener, Nd.ListenerGetConnectionRequest(_listener, _connector, ov.Reset()), ov, "Listener.GetConnectionRequest", ms);
        uint inbound, outbound;
        Nd.Check(Nd.ConnectorGetReadLimits(_connector, &inbound, &outbound), "Connector.GetReadLimits");
        Nd.Complete(_connector, Nd.ConnectorAccept(_connector, _qp, Math.Min(inbound, _adapter.MaxInboundReadLimit),
            Math.Min(outbound, _adapter.MaxOutboundReadLimit), null, 0, ov.Reset()), ov, "Connector.Accept", ms);
        Nd.Release(_listener);
        _listener = 0;
    }

    /// <summary>Dials the peer's ND listener.</summary>
    public void Connect(IPEndPoint peer, TimeSpan timeout)
    {
        uint ms = (uint)timeout.TotalMilliseconds;
        _connector = CreateConnector();
        byte[] local = Nd.SockAddr(new IPEndPoint(_local, 0));
        byte[] dest = Nd.SockAddr(peer);
        using var ov = new NdOverlapped();
        fixed (byte* l = local)
        fixed (byte* d = dest)
        {
            Nd.Check(Nd.ConnectorBind(_connector, l, (uint)local.Length), "Connector.Bind");
            Nd.Complete(_connector, Nd.ConnectorConnect(_connector, _qp, d, (uint)dest.Length, _adapter.MaxInboundReadLimit,
                _adapter.MaxOutboundReadLimit, null, 0, ov.Reset()), ov, $"Connector.Connect to {peer}", ms);
        }
        Nd.Complete(_connector, Nd.ConnectorCompleteConnect(_connector, ov.Reset()), ov, "Connector.CompleteConnect", ms);
    }

    private nint CreateConnector()
    {
        Guid iid = Nd.IID_IND2Connector;
        nint c;
        Nd.Check(Nd.AdapterCreateConnector(_adapter.Adapter, &iid, _adapter.File, &c), "CreateConnector");
        return c;
    }

    public INicMemory? Register(NativeBuffer buffer, out string how)
    {
        if (!buffer.IsHostAccessible)
        {
            // GPUDirect RDMA is a Linux driver feature; on Windows GPU memory goes through pinned slots.
            how = "staged (no GPUDirect RDMA on Windows)";
            return null;
        }
        if (buffer.Length > _adapter.MaxRegistration && _adapter.MaxRegistration > 0)
        {
            throw new ClusterException($"{buffer} is larger than the adapter's registration limit ({_adapter.MaxRegistration:N0} B)");
        }
        how = "host";
        return _adapter.Register((void*)buffer.Pointer, buffer.Length);
    }

    public void PostWrite(ulong id, ulong local, uint length, uint localKey, ulong remote, uint remoteKey, uint? notify)
    {
        byte* sge = stackalloc byte[Nd.SizeofSge];
        Sge(sge, local, length, localKey);
        lock (_post)
        {
            if (!notify.HasValue)
            {
                Nd.Check(Nd.QpWrite(_qp, (nint)id, sge, length > 0 ? 1u : 0u, remote, remoteKey, 0), "QueuePair.Write");
                return;
            }
            // The write completes silently (an error still reports, with this id); the send behind it is the signal.
            Nd.Check(Nd.QpWrite(_qp, (nint)id, sge, length > 0 ? 1u : 0u, remote, remoteKey, Nd.ND_OP_FLAG_SILENT_SUCCESS),
                "QueuePair.Write");
            // Send completions come back in order, so a slot indexed by id is free again by the time it is reused.
            byte* slot = (byte*)_slots.Pointer + (long)(id % Depth) * Slot;
            *(uint*)slot = notify.Value;
            Sge(sge, (ulong)slot, 4, _slotsMr.LocalKey);
            Nd.Check(Nd.QpSend(_qp, (nint)id, sge, 1, 0), "QueuePair.Send");
        }
    }

    public void PostRead(ulong id, ulong local, uint length, uint localKey, ulong remote, uint remoteKey)
    {
        byte* sge = stackalloc byte[Nd.SizeofSge];
        Sge(sge, local, length, localKey);
        lock (_post)
        {
            Nd.Check(Nd.QpRead(_qp, (nint)id, sge, 1, remote, remoteKey, 0), "QueuePair.Read");
        }
    }

    private void PostReceive(int slot)
    {
        byte* sge = stackalloc byte[Nd.SizeofSge];
        Sge(sge, (ulong)_slots.Pointer + (ulong)(Depth + slot) * Slot, Slot, _slotsMr.LocalKey);
        lock (_post)
        {
            Nd.Check(Nd.QpReceive(_qp, (nint)(RecvTag | (long)slot), sge, 1), "QueuePair.Receive");
        }
    }

    private static void Sge(byte* sge, ulong address, uint length, uint token)
    {
        *(ulong*)sge = address;
        *(uint*)(sge + 8) = length;
        *(uint*)(sge + 12) = token;
    }

    public void Start(IRdmaEvents events)
    {
        _events = events;
        _poller = new Thread(PollLoop) { IsBackground = true, Name = "amql-nd-cq" };
        _poller.Start();
    }

    /// <summary>
    /// Spins on the completion queue while traffic flows, then arms the
    /// queue's notification and sleeps on its event, so an idle link costs no CPU.
    /// </summary>
    private void PollLoop()
    {
        const int Batch = 32;
        byte* results = stackalloc byte[Nd.SizeofResult * Batch];
        using var ov = new NdOverlapped();
        bool armed = false;
        var idle = System.Diagnostics.Stopwatch.StartNew();
        try
        {
            while (!_closing)
            {
                uint n = Nd.CqGetResults(_cq, results, Batch);
                if (n > 0)
                {
                    for (int i = 0; i < n; i++)
                    {
                        Complete(results + i * Nd.SizeofResult);
                    }
                    idle.Restart();
                    continue;
                }
                if (idle.ElapsedTicks < System.Diagnostics.Stopwatch.Frequency / 5000)
                {
                    Thread.SpinWait(20);
                    continue;
                }
                if (!armed)
                {
                    int hr = Nd.CqNotify(_cq, Nd.ND_CQ_NOTIFY_ANY, ov.Reset());
                    if (Nd.Failed(hr))
                    {
                        Nd.Check(hr, "CompletionQueue.Notify");
                    }
                    armed = true;
                    // A completion that arrived before the arm would not fire it.
                    continue;
                }
                if (Kernel32.WaitForSingleObject(ov.Event, 100) == Kernel32.WAIT_OBJECT_0)
                {
                    Nd.GetOverlappedResult(_cq, ov.Pointer, false);
                    armed = false;
                }
                idle.Restart();
            }
        }
        catch (Exception e)
        {
            if (!_closing)
            {
                _events!.Faulted(e);
            }
        }
        finally
        {
            if (armed)
            {
                Nd.CancelOverlappedRequests(_cq);
                Nd.GetOverlappedResult(_cq, ov.Pointer, true);
            }
        }
    }

    private void Complete(byte* r)
    {
        int status = *(int*)(r + Nd.ResultStatus);
        long ctx = *(long*)(r + Nd.ResultRequestContext);
        if (*(int*)(r + Nd.ResultRequestType) == Nd.RequestReceive)
        {
            if (Nd.Failed(status))
            {
                if (!_closing)
                {
                    _events!.Faulted(new ClusterException($"RDMA receive failed: {Nd.Describe(status)}"));
                }
                return;
            }
            int slot = (int)(ctx & ~RecvTag);
            _events!.Notified(*(uint*)((byte*)_slots.Pointer + (long)(Depth + slot) * Slot));
            PostReceive(slot);
            return;
        }
        _events!.Completed((ulong)ctx, Nd.Failed(status) ? Nd.Describe(status) : null);
    }

    public void Dispose()
    {
        _closing = true;
        if (_connector != 0)
        {
            using var ov = new NdOverlapped();
            try
            {
                Nd.Complete(_connector, Nd.ConnectorDisconnect(_connector, ov.Reset()), ov, "Connector.Disconnect", 2000);
            }
            catch (ClusterException)
            {
            }
        }
        if (_poller != null && _poller != Thread.CurrentThread)
        {
            _poller.Join(2000);
        }
        if (_qp != 0)
        {
            Nd.QpFlush(_qp);
        }
        Nd.Release(Interlocked.Exchange(ref _connector, 0));
        Nd.Release(Interlocked.Exchange(ref _listener, 0));
        Nd.Release(Interlocked.Exchange(ref _qp, 0));
        Nd.Release(Interlocked.Exchange(ref _cq, 0));
        _slotsMr?.Release();
        _slots.Dispose();
    }
}

/// <summary>A node's NetworkDirect address: the RDMA adapter's IP and, on the listening side, its ND port.</summary>
public sealed record NdAddress(byte[] Ip, ushort Port)
{
    public IPEndPoint EndPoint => new(new IPAddress(Ip), Port);
}
