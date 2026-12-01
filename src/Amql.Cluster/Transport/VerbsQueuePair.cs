using System.Buffers.Binary;
using Amql.Cluster.Interop;
using Amql.Cluster.Memory;
using static Amql.Cluster.Interop.Verbs;

namespace Amql.Cluster.Transport;

/// <summary>
/// A reliable-connected verbs queue pair to one peer (Linux, rdma-core).
/// Before the handshake it sits in INIT so its number can go in our Hello;
/// once the peer's address is known it moves to RTR and RTS. Notifications
/// ride RDMA_WRITE_WITH_IMM.
/// </summary>
internal sealed unsafe class VerbsQueuePair : IRdmaEndpoint
{
    public const int Depth = 512;
    public const int RecvDepth = 256;

    public RdmaDevice Device { get; }
    public nint Channel { get; private set; }
    public nint Cq { get; private set; }
    public nint Qp { get; private set; }
    public uint Psn { get; } = RdmaDevice.NewPsn();
    public uint Number => *(uint*)(Qp + QpNum);

    private IRdmaEvents? _events;
    private Thread? _poller;
    private volatile bool _closing;

    public VerbsQueuePair(RdmaDevice device)
    {
        Device = device;
        Channel = ibv_create_comp_channel(device.Context);
        if (Channel == 0)
        {
            throw new ClusterException("ibv_create_comp_channel failed");
        }
        Cq = ibv_create_cq(device.Context, Depth + RecvDepth, 0, Channel, 0);
        if (Cq == 0)
        {
            Dispose();
            throw new ClusterException($"ibv_create_cq failed (errno {Libc.Errno})");
        }
        byte* init = stackalloc byte[SizeofQpInitAttr];
        QpInitAttr(init, Cq, Depth, RecvDepth);
        Qp = ibv_create_qp(device.Pd, init);
        if (Qp == 0)
        {
            Dispose();
            throw new ClusterException($"ibv_create_qp failed (errno {Libc.Errno})");
        }
        byte* a = stackalloc byte[SizeofQpAttr + 64];
        new Span<byte>(a, SizeofQpAttr + 64).Clear();
        *(int*)(a + QpaState) = QPS_INIT;
        *(ushort*)(a + QpaPkeyIndex) = 0;
        a[QpaPort] = device.Port;
        *(int*)(a + QpaAccess) = ACCESS_LOCAL_WRITE | ACCESS_REMOTE_WRITE | ACCESS_REMOTE_READ;
        Modify(a, QP_STATE | QP_PKEY_INDEX | QP_PORT | QP_ACCESS_FLAGS, "INIT");
    }

    public RdmaAddress Address => new(Device.Name, Device.Port, Device.LinkLayer, Device.Lid, Device.Gid, Device.GidIndex,
        Device.ActiveMtu, Number, Psn);

    public string Description => $"rdma {Device.Name}:{Device.Port} {Device.Fabric}";

    public int SendDepth => Depth;

    public long MaxMessage => 1L << 30;

    /// <summary>INIT → RTR → RTS against the peer's address.</summary>
    public void Connect(RdmaAddress peer)
    {
        byte* a = stackalloc byte[SizeofQpAttr + 64];
        new Span<byte>(a, SizeofQpAttr + 64).Clear();
        *(int*)(a + QpaState) = QPS_RTR;
        *(int*)(a + QpaPathMtu) = Math.Min(Device.ActiveMtu, peer.Mtu);
        *(uint*)(a + QpaDestQpn) = peer.QueuePair;
        *(uint*)(a + QpaRqPsn) = peer.Psn;
        a[QpaMaxDestRdAtomic] = 16;
        a[QpaMinRnrTimer] = 12;
        byte* ah = a + QpaAh;
        bool global = Device.LinkLayer == LINK_LAYER_ETHERNET || peer.Gid.AsSpan().IndexOfAnyExcept((byte)0) >= 0 && peer.Lid == 0;
        if (global)
        {
            peer.Gid.CopyTo(new Span<byte>(ah, 16));
            ah[20] = Device.GidIndex;
            ah[21] = 64;
            ah[29] = 1;
        }
        *(ushort*)(ah + 24) = peer.Lid;
        ah[30] = Device.Port;
        Modify(a, QP_STATE | QP_AV | QP_PATH_MTU | QP_DEST_QPN | QP_RQ_PSN | QP_MAX_DEST_RD_ATOMIC | QP_MIN_RNR_TIMER, "RTR");

        new Span<byte>(a, SizeofQpAttr + 64).Clear();
        *(int*)(a + QpaState) = QPS_RTS;
        a[QpaTimeout] = 14;
        a[QpaRetryCnt] = 7;
        a[QpaRnrRetry] = 7;
        *(uint*)(a + QpaSqPsn) = Psn;
        a[QpaMaxRdAtomic] = 16;
        Modify(a, QP_STATE | QP_TIMEOUT | QP_RETRY_CNT | QP_RNR_RETRY | QP_SQ_PSN | QP_MAX_QP_RD_ATOMIC, "RTS");
    }

    private void Modify(byte* attr, int mask, string state)
    {
        int rc = ibv_modify_qp(Qp, attr, mask);
        if (rc != 0)
        {
            throw new ClusterException($"queue pair to {state} failed: {Libc.Describe(rc)}");
        }
    }

    public INicMemory? Register(NativeBuffer buffer, out string how) => Device.Register(buffer, out how);

    public void PostWrite(ulong id, ulong local, uint length, uint localKey, ulong remote, uint remoteKey, uint? notify) =>
        Post(id, notify.HasValue ? WR_RDMA_WRITE_WITH_IMM : WR_RDMA_WRITE, local, length, localKey, remote, remoteKey, notify);

    public void PostRead(ulong id, ulong local, uint length, uint localKey, ulong remote, uint remoteKey) =>
        Post(id, WR_RDMA_READ, local, length, localKey, remote, remoteKey, null);

    private void Post(ulong id, int opcode, ulong local, uint length, uint lkey, ulong remote, uint rkey, uint? imm)
    {
        byte* sge = stackalloc byte[SizeofSge];
        byte* wr = stackalloc byte[SizeofSendWr];
        Sge(sge, local, length, lkey);
        SendWr(wr, id, length > 0 ? sge : null, opcode, SEND_SIGNALED,
            imm.HasValue ? BinaryPrimitives.ReverseEndianness(imm.Value) : 0, remote, rkey);
        void* bad;
        int rc = PostSend(Qp, wr, &bad);
        if (rc != 0)
        {
            throw new ClusterException($"ibv_post_send failed: {Libc.Describe(rc)}");
        }
    }

    private void PostReceives(int count)
    {
        byte* wr = stackalloc byte[SizeofRecvWr];
        for (int i = 0; i < count; i++)
        {
            RecvWr(wr, 0);
            void* bad;
            int rc = PostRecv(Qp, wr, &bad);
            if (rc != 0)
            {
                throw new ClusterException($"ibv_post_recv failed: {Libc.Describe(rc)}");
            }
        }
    }

    /// <summary>Posts the receives that WRITE_WITH_IMM consumes. Called before the peer can write.</summary>
    public void PrepareReceives() => PostReceives(RecvDepth);

    public void Start(IRdmaEvents events)
    {
        _events = events;
        _poller = new Thread(PollLoop) { IsBackground = true, Name = "amql-rdma-cq" };
        _poller.Start();
    }

    /// <summary>
    /// Spins on the completion queue while traffic flows (microsecond
    /// latency), then arms the completion channel and sleeps in poll(2) so an
    /// idle link costs no CPU.
    /// </summary>
    private void PollLoop()
    {
        const int Batch = 32;
        byte* wcs = stackalloc byte[SizeofWc * Batch];
        long* pfd = stackalloc long[1];
        int fd = *(int*)(Channel + CompChannelFd);
        var idle = System.Diagnostics.Stopwatch.StartNew();
        try
        {
            while (!_closing)
            {
                int n = PollCq(Cq, Batch, wcs);
                if (n < 0)
                {
                    throw new ClusterException("ibv_poll_cq failed");
                }
                if (n > 0)
                {
                    for (int i = 0; i < n; i++)
                    {
                        Complete(wcs + i * SizeofWc);
                    }
                    idle.Restart();
                    continue;
                }
                if (idle.ElapsedTicks < System.Diagnostics.Stopwatch.Frequency / 5000)
                {
                    Thread.SpinWait(20);
                    continue;
                }
                ReqNotifyCq(Cq, 0);
                n = PollCq(Cq, Batch, wcs);
                if (n > 0)
                {
                    for (int i = 0; i < n; i++)
                    {
                        Complete(wcs + i * SizeofWc);
                    }
                    idle.Restart();
                    continue;
                }
                *pfd = (uint)fd | ((long)Libc.POLLIN << 32);
                if (Libc.poll(pfd, 1, 100) > 0)
                {
                    nint cq, ctx;
                    if (ibv_get_cq_event(Channel, &cq, &ctx) == 0)
                    {
                        ibv_ack_cq_events(cq, 1);
                    }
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
    }

    private void Complete(byte* wc)
    {
        int status = WcStatus(wc);
        int opcode = WcOpcode(wc);
        // Receives are posted with wr_id 0 and sends count from 1; the opcode
        // is undefined in an error completion, the id is not.
        if (WcId(wc) == 0)
        {
            if (status != WC_SUCCESS)
            {
                if (!_closing)
                {
                    _events!.Faulted(new ClusterException($"RDMA receive failed: status {status}, vendor 0x{WcVendorErr(wc):x}"));
                }
                return;
            }
            if (opcode == WC_RECV_RDMA_WITH_IMM)
            {
                _events!.Notified(BinaryPrimitives.ReverseEndianness(WcImm(wc)));
            }
            PostReceives(1);
            return;
        }
        _events!.Completed(WcId(wc), status == WC_SUCCESS ? null
            : $"status {status} ({StatusName(status)}), vendor 0x{WcVendorErr(wc):x}");
    }

    private static string StatusName(int s) => s switch
    {
        1 => "local length",
        2 => "local QP operation",
        4 => "local protection",
        5 => "flushed",
        9 => "remote invalid request",
        10 => "remote access (bad rkey or range)",
        11 => "remote operation",
        12 => "retry exceeded (peer unreachable)",
        13 => "RNR retry exceeded",
        _ => "see ibv_wc_status",
    };

    public void Dispose()
    {
        _closing = true;
        if (_poller != null && _poller != Thread.CurrentThread)
        {
            _poller.Join(1000);
        }
        if (Qp != 0)
        {
            ibv_destroy_qp(Qp);
            Qp = 0;
        }
        if (Cq != 0)
        {
            ibv_destroy_cq(Cq);
            Cq = 0;
        }
        if (Channel != 0)
        {
            ibv_destroy_comp_channel(Channel);
            Channel = 0;
        }
    }
}
