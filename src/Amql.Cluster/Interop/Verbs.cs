using System.Runtime.InteropServices;

namespace Amql.Cluster.Interop;

/// <summary>
/// libibverbs (rdma-core), bound at run time. The data-path calls
/// (post_send, post_recv, poll_cq, req_notify_cq) are inline functions in
/// verbs.h that jump through the provider's table in struct ibv_context; they
/// are called the same way here, through that table, so the hot path is one
/// indirect call into the provider (mlx5) with no libibverbs frame between.
///
/// The structures are written at fixed offsets: rdma-core keeps them ABI-
/// stable (they are part of the libibverbs.so.1 contract), and every offset
/// below is for LP64 (x86-64 and arm64 Linux).
/// </summary>
internal static unsafe class Verbs
{
    // enum ibv_qp_state
    public const int QPS_RESET = 0, QPS_INIT = 1, QPS_RTR = 2, QPS_RTS = 3;
    public const int QPT_RC = 2;

    // enum ibv_access_flags
    public const int ACCESS_LOCAL_WRITE = 1;
    public const int ACCESS_REMOTE_WRITE = 2;
    public const int ACCESS_REMOTE_READ = 4;
    public const int ACCESS_RELAXED_ORDERING = 1 << 20;

    // enum ibv_qp_attr_mask
    public const int QP_STATE = 1 << 0;
    public const int QP_ACCESS_FLAGS = 1 << 3;
    public const int QP_PKEY_INDEX = 1 << 4;
    public const int QP_PORT = 1 << 5;
    public const int QP_AV = 1 << 7;
    public const int QP_PATH_MTU = 1 << 8;
    public const int QP_TIMEOUT = 1 << 9;
    public const int QP_RETRY_CNT = 1 << 10;
    public const int QP_RNR_RETRY = 1 << 11;
    public const int QP_RQ_PSN = 1 << 12;
    public const int QP_MAX_QP_RD_ATOMIC = 1 << 13;
    public const int QP_MIN_RNR_TIMER = 1 << 15;
    public const int QP_SQ_PSN = 1 << 16;
    public const int QP_MAX_DEST_RD_ATOMIC = 1 << 17;
    public const int QP_DEST_QPN = 1 << 20;

    // enum ibv_wr_opcode
    public const int WR_RDMA_WRITE = 0;
    public const int WR_RDMA_WRITE_WITH_IMM = 1;
    public const int WR_SEND = 2;
    public const int WR_RDMA_READ = 4;

    public const int SEND_SIGNALED = 2;

    // enum ibv_wc_opcode
    public const int WC_RECV_RDMA_WITH_IMM = 129;
    public const int WC_SUCCESS = 0;

    public const int PORT_ACTIVE = 4;
    public const int LINK_LAYER_INFINIBAND = 1;
    public const int LINK_LAYER_ETHERNET = 2;

    // struct sizes and field offsets (LP64)
    public const int SizeofSendWr = 128;
    public const int SizeofRecvWr = 32;
    public const int SizeofSge = 16;
    public const int SizeofWc = 48;
    public const int SizeofQpAttr = 144;
    public const int SizeofQpInitAttr = 64;
    public const int SizeofPortAttr = 64;

    public const int MrLkey = 36, MrRkey = 40;
    public const int QpNum = 52;
    public const int CompChannelFd = 8;

    // ibv_context: device* then the ops table; slot numbers in struct ibv_context_ops.
    private const int OpsBase = 8;
    private const int OpPollCq = 11, OpReqNotifyCq = 12, OpPostSend = 25, OpPostRecv = 26;

    private static readonly object Gate = new();
    private static bool _loaded;
    private static string? _failure;

    public static delegate* unmanaged<int*, nint*> ibv_get_device_list;
    public static delegate* unmanaged<nint*, void> ibv_free_device_list;
    public static delegate* unmanaged<nint, byte*> ibv_get_device_name;
    public static delegate* unmanaged<nint, nint> ibv_open_device;
    public static delegate* unmanaged<nint, int> ibv_close_device;
    public static delegate* unmanaged<nint, byte, void*, int> ibv_query_port;
    public static delegate* unmanaged<nint, byte, int, byte*, int> ibv_query_gid;
    public static delegate* unmanaged<nint, nint> ibv_alloc_pd;
    public static delegate* unmanaged<nint, int> ibv_dealloc_pd;
    public static delegate* unmanaged<nint, void*, nuint, int, nint> ibv_reg_mr;
    public static delegate* unmanaged<nint, void*, nuint, ulong, uint, nint> ibv_reg_mr_iova2;
    public static delegate* unmanaged<nint, ulong, nuint, ulong, int, int, nint> ibv_reg_dmabuf_mr;
    public static delegate* unmanaged<nint, int> ibv_dereg_mr;
    public static delegate* unmanaged<nint, nint> ibv_create_comp_channel;
    public static delegate* unmanaged<nint, int> ibv_destroy_comp_channel;
    public static delegate* unmanaged<nint, int, nint, nint, int, nint> ibv_create_cq;
    public static delegate* unmanaged<nint, int> ibv_destroy_cq;
    public static delegate* unmanaged<nint, nint*, nint*, int> ibv_get_cq_event;
    public static delegate* unmanaged<nint, uint, void> ibv_ack_cq_events;
    public static delegate* unmanaged<nint, void*, nint> ibv_create_qp;
    public static delegate* unmanaged<nint, void*, int, int> ibv_modify_qp;
    public static delegate* unmanaged<nint, int> ibv_destroy_qp;

    /// <summary>True when libibverbs loads (it says nothing yet about devices).</summary>
    public static bool Available
    {
        get
        {
            Load();
            return _failure == null;
        }
    }

    public static string? Failure
    {
        get
        {
            Load();
            return _failure;
        }
    }

    private static void Load()
    {
        lock (Gate)
        {
            if (_loaded)
            {
                return;
            }
            _loaded = true;
            if (!OperatingSystem.IsLinux())
            {
                _failure = "RDMA verbs are a Linux interface (Windows NetworkDirect is not implemented)";
                return;
            }
            if (!NativeLibrary.TryLoad("libibverbs.so.1", out nint lib) && !NativeLibrary.TryLoad("libibverbs.so", out lib))
            {
                _failure = "libibverbs not installed (apt install ibverbs-providers)";
                return;
            }
            try
            {
                ibv_get_device_list = (delegate* unmanaged<int*, nint*>)NativeLibrary.GetExport(lib, "ibv_get_device_list");
                ibv_free_device_list = (delegate* unmanaged<nint*, void>)NativeLibrary.GetExport(lib, "ibv_free_device_list");
                ibv_get_device_name = (delegate* unmanaged<nint, byte*>)NativeLibrary.GetExport(lib, "ibv_get_device_name");
                ibv_open_device = (delegate* unmanaged<nint, nint>)NativeLibrary.GetExport(lib, "ibv_open_device");
                ibv_close_device = (delegate* unmanaged<nint, int>)NativeLibrary.GetExport(lib, "ibv_close_device");
                ibv_query_port = (delegate* unmanaged<nint, byte, void*, int>)NativeLibrary.GetExport(lib, "ibv_query_port");
                ibv_query_gid = (delegate* unmanaged<nint, byte, int, byte*, int>)NativeLibrary.GetExport(lib, "ibv_query_gid");
                ibv_alloc_pd = (delegate* unmanaged<nint, nint>)NativeLibrary.GetExport(lib, "ibv_alloc_pd");
                ibv_dealloc_pd = (delegate* unmanaged<nint, int>)NativeLibrary.GetExport(lib, "ibv_dealloc_pd");
                ibv_reg_mr = (delegate* unmanaged<nint, void*, nuint, int, nint>)NativeLibrary.GetExport(lib, "ibv_reg_mr");
                ibv_dereg_mr = (delegate* unmanaged<nint, int>)NativeLibrary.GetExport(lib, "ibv_dereg_mr");
                ibv_create_comp_channel = (delegate* unmanaged<nint, nint>)NativeLibrary.GetExport(lib, "ibv_create_comp_channel");
                ibv_destroy_comp_channel = (delegate* unmanaged<nint, int>)NativeLibrary.GetExport(lib, "ibv_destroy_comp_channel");
                ibv_create_cq = (delegate* unmanaged<nint, int, nint, nint, int, nint>)NativeLibrary.GetExport(lib, "ibv_create_cq");
                ibv_destroy_cq = (delegate* unmanaged<nint, int>)NativeLibrary.GetExport(lib, "ibv_destroy_cq");
                ibv_get_cq_event = (delegate* unmanaged<nint, nint*, nint*, int>)NativeLibrary.GetExport(lib, "ibv_get_cq_event");
                ibv_ack_cq_events = (delegate* unmanaged<nint, uint, void>)NativeLibrary.GetExport(lib, "ibv_ack_cq_events");
                ibv_create_qp = (delegate* unmanaged<nint, void*, nint>)NativeLibrary.GetExport(lib, "ibv_create_qp");
                ibv_modify_qp = (delegate* unmanaged<nint, void*, int, int>)NativeLibrary.GetExport(lib, "ibv_modify_qp");
                ibv_destroy_qp = (delegate* unmanaged<nint, int>)NativeLibrary.GetExport(lib, "ibv_destroy_qp");
                if (NativeLibrary.TryGetExport(lib, "ibv_reg_mr_iova2", out nint f))
                {
                    ibv_reg_mr_iova2 = (delegate* unmanaged<nint, void*, nuint, ulong, uint, nint>)f;
                }
                if (NativeLibrary.TryGetExport(lib, "ibv_reg_dmabuf_mr", out f))
                {
                    ibv_reg_dmabuf_mr = (delegate* unmanaged<nint, ulong, nuint, ulong, int, int, nint>)f;
                }
            }
            catch (EntryPointNotFoundException e)
            {
                _failure = "libibverbs too old: " + e.Message;
            }
        }
    }

    private static nint Op(nint context, int slot) => *(nint*)(context + OpsBase + slot * 8);

    /// <summary>The struct's first field is its ibv_context (true of ibv_qp and ibv_cq).</summary>
    private static nint ContextOf(nint obj) => *(nint*)obj;

    public static int PostSend(nint qp, void* wr, void** bad) =>
        ((delegate* unmanaged<nint, void*, void**, int>)Op(ContextOf(qp), OpPostSend))(qp, wr, bad);

    public static int PostRecv(nint qp, void* wr, void** bad) =>
        ((delegate* unmanaged<nint, void*, void**, int>)Op(ContextOf(qp), OpPostRecv))(qp, wr, bad);

    public static int PollCq(nint cq, int n, void* wc) =>
        ((delegate* unmanaged<nint, int, void*, int>)Op(ContextOf(cq), OpPollCq))(cq, n, wc);

    public static int ReqNotifyCq(nint cq, int solicitedOnly) =>
        ((delegate* unmanaged<nint, int, int>)Op(ContextOf(cq), OpReqNotifyCq))(cq, solicitedOnly);

    public static string DeviceName(nint device) => Marshal.PtrToStringAnsi((nint)ibv_get_device_name(device)) ?? "?";

    // ---- struct writers (offsets per verbs.h, LP64) ----

    /// <summary>struct ibv_sge { u64 addr; u32 length; u32 lkey; }</summary>
    public static void Sge(byte* s, ulong addr, uint length, uint lkey)
    {
        *(ulong*)s = addr;
        *(uint*)(s + 8) = length;
        *(uint*)(s + 12) = lkey;
    }

    /// <summary>
    /// struct ibv_send_wr: wr_id@0 next@8 sg_list@16 num_sge@24 opcode@28
    /// send_flags@32 imm_data@36 wr.rdma.remote_addr@40 wr.rdma.rkey@48.
    /// </summary>
    public static void SendWr(byte* w, ulong wrId, byte* sge, int opcode, int flags, uint immBigEndian, ulong remoteAddr, uint rkey)
    {
        new Span<byte>(w, SizeofSendWr).Clear();
        *(ulong*)w = wrId;
        *(byte**)(w + 16) = sge;
        *(int*)(w + 24) = sge == null ? 0 : 1;
        *(int*)(w + 28) = opcode;
        *(int*)(w + 32) = flags;
        *(uint*)(w + 36) = immBigEndian;
        *(ulong*)(w + 40) = remoteAddr;
        *(uint*)(w + 48) = rkey;
    }

    /// <summary>struct ibv_recv_wr { u64 wr_id; next*; sg_list*; int num_sge; }</summary>
    public static void RecvWr(byte* w, ulong wrId)
    {
        new Span<byte>(w, SizeofRecvWr).Clear();
        *(ulong*)w = wrId;
    }

    // ibv_wc: wr_id@0 status@8 opcode@12 vendor_err@16 byte_len@20 imm_data@24 qp_num@28 src_qp@32 wc_flags@36
    public static ulong WcId(byte* wc) => *(ulong*)wc;
    public static int WcStatus(byte* wc) => *(int*)(wc + 8);
    public static int WcOpcode(byte* wc) => *(int*)(wc + 12);
    public static int WcVendorErr(byte* wc) => *(int*)(wc + 16);
    public static uint WcImm(byte* wc) => *(uint*)(wc + 24);

    // ibv_port_attr: state@0 max_mtu@4 active_mtu@8 ... lid@34 ... link_layer@46
    public static int PortState(byte* a) => *(int*)a;
    public static int PortActiveMtu(byte* a) => *(int*)(a + 8);
    public static ushort PortLid(byte* a) => *(ushort*)(a + 34);
    public static byte PortLinkLayer(byte* a) => a[46];

    /// <summary>
    /// struct ibv_qp_init_attr: qp_context@0 send_cq@8 recv_cq@16 srq@24
    /// cap{max_send_wr, max_recv_wr, max_send_sge, max_recv_sge, max_inline_data}@32 qp_type@52 sq_sig_all@56.
    /// </summary>
    public static void QpInitAttr(byte* a, nint cq, uint sendWr, uint recvWr)
    {
        new Span<byte>(a, SizeofQpInitAttr).Clear();
        *(nint*)(a + 8) = cq;
        *(nint*)(a + 16) = cq;
        *(uint*)(a + 32) = sendWr;
        *(uint*)(a + 36) = recvWr;
        *(uint*)(a + 40) = 1;
        *(uint*)(a + 44) = 1;
        *(uint*)(a + 48) = 0;
        *(int*)(a + 52) = QPT_RC;
    }

    // struct ibv_qp_attr offsets.
    public const int QpaState = 0, QpaPathMtu = 8, QpaRqPsn = 20, QpaSqPsn = 24, QpaDestQpn = 28, QpaAccess = 32;
    public const int QpaAh = 56; // struct ibv_ah_attr { grh{dgid[16], flow_label@16, sgid_index@20, hop_limit@21, traffic_class@22}, dlid@24, sl@26, src_path_bits@27, static_rate@28, is_global@29, port_num@30 }
    public const int QpaPkeyIndex = 120, QpaMaxRdAtomic = 126, QpaMaxDestRdAtomic = 127, QpaMinRnrTimer = 128, QpaPort = 129;
    public const int QpaTimeout = 130, QpaRetryCnt = 131, QpaRnrRetry = 132;
}
