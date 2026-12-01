using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;

namespace Amql.Cluster.Interop;

/// <summary>
/// NetworkDirect v2: the user-mode RDMA interface on Windows. NIC vendors
/// (Mellanox/NVIDIA WinOF-2, Chelsio, Intel) install a provider DLL and list
/// it in the Winsock catalog; nothing ships an import library for it (ndutil
/// in the ND SDK is a static library), so providers are found the way ndutil
/// finds them: <c>WSCEnumProtocols</c>, the provider path, then
/// <c>DllGetClassObject(providerId, IID_IND2Provider)</c>.
///
/// Every ND object is a COM-style interface. Methods are called through the
/// vtable with the slot numbers from ndspi.h (IUnknown takes 0-2; interfaces
/// deriving from IND2Overlapped add CancelOverlappedRequests at 3 and
/// GetOverlappedResult at 4). Unlike kernel RDMA (NDK, SMB Direct), user-mode
/// ND is available on every Windows edition.
/// </summary>
internal static unsafe partial class Nd
{
    public const int ND_SUCCESS = 0;
    public const int ND_TIMEOUT = 0x102;
    public const int ND_PENDING = 0x103;
    public const int ND_BUFFER_OVERFLOW = unchecked((int)0x80000005);

    public const uint ND_VERSION_2 = 0x20000;

    public const uint ND_CQ_NOTIFY_ANY = 1;

    public const uint ND_MR_FLAG_ALLOW_LOCAL_WRITE = 0x1;
    public const uint ND_MR_FLAG_ALLOW_REMOTE_READ = 0x2;
    public const uint ND_MR_FLAG_ALLOW_REMOTE_WRITE = 0x5;

    public const uint ND_OP_FLAG_SILENT_SUCCESS = 0x1;
    public const uint ND_OP_FLAG_READ_FENCE = 0x2;

    public const uint ND_ADAPTER_FLAG_LOOPBACK_CONNECTIONS_SUPPORTED = 0x10000;

    // ND2_REQUEST_TYPE
    public const int RequestReceive = 0, RequestSend = 1, RequestRead = 4, RequestWrite = 5;

    // ND2_RESULT { HRESULT Status; ULONG BytesTransferred; void* QueuePairContext; void* RequestContext; ND2_REQUEST_TYPE RequestType; }
    public const int SizeofResult = 32;
    public const int ResultStatus = 0, ResultBytes = 4, ResultQpContext = 8, ResultRequestContext = 16, ResultRequestType = 24;

    // ND2_SGE { void* Buffer; ULONG BufferLength; UINT32 MemoryRegionToken; }
    public const int SizeofSge = 16;

    // ND2_ADAPTER_INFO (x64)
    public const int SizeofAdapterInfo = 96;
    public const int InfoVendorId = 4, InfoDeviceId = 6, InfoAdapterId = 8, InfoMaxRegistrationSize = 16,
        InfoMaxInitiatorSge = 32, InfoMaxReceiveSge = 36, InfoMaxTransferLength = 44, InfoMaxInlineDataSize = 48,
        InfoMaxInboundReadLimit = 52, InfoMaxOutboundReadLimit = 56, InfoMaxReceiveQueueDepth = 60,
        InfoMaxInitiatorQueueDepth = 64, InfoMaxCompletionQueueDepth = 72, InfoAdapterFlags = 92;

    public static readonly Guid IID_IND2Provider = new("49EAE6C1-76C4-46D0-8003-5C2EAA2C9A8E");
    public static readonly Guid IID_IND2Adapter = new("D89C798C-4823-4D69-846C-DFDCCFF9E5F3");
    public static readonly Guid IID_IND2CompletionQueue = new("20CC445E-64A0-4cbb-AA75-F6A7251FDA9E");
    public static readonly Guid IID_IND2MemoryRegion = new("55DFEA2F-BC56-4982-8A45-0301BE46C413");
    public static readonly Guid IID_IND2QueuePair = new("EEF2F332-B75D-4063-BCE3-3A0BAD2D02CE");
    public static readonly Guid IID_IND2Connector = new("7DD615C4-6B4C-4866-950C-F3B1D25A5302");
    public static readonly Guid IID_IND2Listener = new("65D23D83-3A57-4E02-86A4-350165C2D130");

    // ---------------- vtable calls ----------------

    private static nint M(nint o, int slot) => (*(nint**)o)[slot];

    public static uint Release(nint o) => o == 0 ? 0 : ((delegate* unmanaged[Stdcall]<nint, uint>)M(o, 2))(o);

    // IND2Overlapped (CQ, MR, connector, listener)
    public static int CancelOverlappedRequests(nint o) => ((delegate* unmanaged[Stdcall]<nint, int>)M(o, 3))(o);
    public static int GetOverlappedResult(nint o, NativeOverlapped* ov, bool wait) =>
        ((delegate* unmanaged[Stdcall]<nint, NativeOverlapped*, int, int>)M(o, 4))(o, ov, wait ? 1 : 0);

    // IND2Provider
    public static int ProviderQueryAddressList(nint p, byte* list, uint* bytes) =>
        ((delegate* unmanaged[Stdcall]<nint, byte*, uint*, int>)M(p, 3))(p, list, bytes);
    public static int ProviderResolveAddress(nint p, byte* addr, uint len, ulong* adapterId) =>
        ((delegate* unmanaged[Stdcall]<nint, byte*, uint, ulong*, int>)M(p, 4))(p, addr, len, adapterId);
    public static int ProviderOpenAdapter(nint p, Guid* iid, ulong adapterId, nint* adapter) =>
        ((delegate* unmanaged[Stdcall]<nint, Guid*, ulong, nint*, int>)M(p, 5))(p, iid, adapterId, adapter);

    // IND2Adapter
    public static int AdapterCreateOverlappedFile(nint a, nint* file) =>
        ((delegate* unmanaged[Stdcall]<nint, nint*, int>)M(a, 3))(a, file);
    public static int AdapterQuery(nint a, byte* info, uint* bytes) =>
        ((delegate* unmanaged[Stdcall]<nint, byte*, uint*, int>)M(a, 4))(a, info, bytes);
    public static int AdapterCreateCompletionQueue(nint a, Guid* iid, nint file, uint depth, ushort group, nuint affinity, nint* cq) =>
        ((delegate* unmanaged[Stdcall]<nint, Guid*, nint, uint, ushort, nuint, nint*, int>)M(a, 6))(a, iid, file, depth, group, affinity, cq);
    public static int AdapterCreateMemoryRegion(nint a, Guid* iid, nint file, nint* mr) =>
        ((delegate* unmanaged[Stdcall]<nint, Guid*, nint, nint*, int>)M(a, 7))(a, iid, file, mr);
    public static int AdapterCreateQueuePair(nint a, Guid* iid, nint recvCq, nint initCq, nint context, uint recvDepth, uint initDepth,
        uint maxRecvSge, uint maxInitSge, uint inlineSize, nint* qp) =>
        ((delegate* unmanaged[Stdcall]<nint, Guid*, nint, nint, nint, uint, uint, uint, uint, uint, nint*, int>)M(a, 10))(
            a, iid, recvCq, initCq, context, recvDepth, initDepth, maxRecvSge, maxInitSge, inlineSize, qp);
    public static int AdapterCreateConnector(nint a, Guid* iid, nint file, nint* connector) =>
        ((delegate* unmanaged[Stdcall]<nint, Guid*, nint, nint*, int>)M(a, 12))(a, iid, file, connector);
    public static int AdapterCreateListener(nint a, Guid* iid, nint file, nint* listener) =>
        ((delegate* unmanaged[Stdcall]<nint, Guid*, nint, nint*, int>)M(a, 13))(a, iid, file, listener);

    // IND2CompletionQueue
    public static int CqNotify(nint cq, uint type, NativeOverlapped* ov) =>
        ((delegate* unmanaged[Stdcall]<nint, uint, NativeOverlapped*, int>)M(cq, 7))(cq, type, ov);
    public static uint CqGetResults(nint cq, byte* results, uint n) =>
        ((delegate* unmanaged[Stdcall]<nint, byte*, uint, uint>)M(cq, 8))(cq, results, n);

    // IND2MemoryRegion
    public static int MrRegister(nint mr, void* buffer, nuint bytes, uint flags, NativeOverlapped* ov) =>
        ((delegate* unmanaged[Stdcall]<nint, void*, nuint, uint, NativeOverlapped*, int>)M(mr, 5))(mr, buffer, bytes, flags, ov);
    public static int MrDeregister(nint mr, NativeOverlapped* ov) =>
        ((delegate* unmanaged[Stdcall]<nint, NativeOverlapped*, int>)M(mr, 6))(mr, ov);
    public static uint MrLocalToken(nint mr) => ((delegate* unmanaged[Stdcall]<nint, uint>)M(mr, 7))(mr);
    public static uint MrRemoteToken(nint mr) => ((delegate* unmanaged[Stdcall]<nint, uint>)M(mr, 8))(mr);

    // IND2QueuePair (IUnknown only, so its methods start at 3)
    public static int QpFlush(nint qp) => ((delegate* unmanaged[Stdcall]<nint, int>)M(qp, 3))(qp);
    public static int QpSend(nint qp, nint context, byte* sge, uint nSge, uint flags) =>
        ((delegate* unmanaged[Stdcall]<nint, nint, byte*, uint, uint, int>)M(qp, 4))(qp, context, sge, nSge, flags);
    public static int QpReceive(nint qp, nint context, byte* sge, uint nSge) =>
        ((delegate* unmanaged[Stdcall]<nint, nint, byte*, uint, int>)M(qp, 5))(qp, context, sge, nSge);
    public static int QpRead(nint qp, nint context, byte* sge, uint nSge, ulong remote, uint token, uint flags) =>
        ((delegate* unmanaged[Stdcall]<nint, nint, byte*, uint, ulong, uint, uint, int>)M(qp, 8))(qp, context, sge, nSge, remote, token, flags);
    public static int QpWrite(nint qp, nint context, byte* sge, uint nSge, ulong remote, uint token, uint flags) =>
        ((delegate* unmanaged[Stdcall]<nint, nint, byte*, uint, ulong, uint, uint, int>)M(qp, 9))(qp, context, sge, nSge, remote, token, flags);

    // IND2Connector
    public static int ConnectorBind(nint c, byte* addr, uint len) =>
        ((delegate* unmanaged[Stdcall]<nint, byte*, uint, int>)M(c, 5))(c, addr, len);
    public static int ConnectorConnect(nint c, nint qp, byte* dest, uint len, uint inboundReadLimit, uint outboundReadLimit,
        void* privateData, uint privateBytes, NativeOverlapped* ov) =>
        ((delegate* unmanaged[Stdcall]<nint, nint, byte*, uint, uint, uint, void*, uint, NativeOverlapped*, int>)M(c, 6))(
            c, qp, dest, len, inboundReadLimit, outboundReadLimit, privateData, privateBytes, ov);
    public static int ConnectorCompleteConnect(nint c, NativeOverlapped* ov) =>
        ((delegate* unmanaged[Stdcall]<nint, NativeOverlapped*, int>)M(c, 7))(c, ov);
    public static int ConnectorAccept(nint c, nint qp, uint inboundReadLimit, uint outboundReadLimit, void* privateData, uint privateBytes,
        NativeOverlapped* ov) =>
        ((delegate* unmanaged[Stdcall]<nint, nint, uint, uint, void*, uint, NativeOverlapped*, int>)M(c, 8))(
            c, qp, inboundReadLimit, outboundReadLimit, privateData, privateBytes, ov);
    public static int ConnectorReject(nint c) => ((delegate* unmanaged[Stdcall]<nint, void*, uint, int>)M(c, 9))(c, null, 0);
    public static int ConnectorGetReadLimits(nint c, uint* inbound, uint* outbound) =>
        ((delegate* unmanaged[Stdcall]<nint, uint*, uint*, int>)M(c, 10))(c, inbound, outbound);
    public static int ConnectorDisconnect(nint c, NativeOverlapped* ov) =>
        ((delegate* unmanaged[Stdcall]<nint, NativeOverlapped*, int>)M(c, 15))(c, ov);

    // IND2Listener
    public static int ListenerBind(nint l, byte* addr, uint len) =>
        ((delegate* unmanaged[Stdcall]<nint, byte*, uint, int>)M(l, 5))(l, addr, len);
    public static int ListenerListen(nint l, uint backlog) => ((delegate* unmanaged[Stdcall]<nint, uint, int>)M(l, 6))(l, backlog);
    public static int ListenerGetLocalAddress(nint l, byte* addr, uint* len) =>
        ((delegate* unmanaged[Stdcall]<nint, byte*, uint*, int>)M(l, 7))(l, addr, len);
    public static int ListenerGetConnectionRequest(nint l, nint connector, NativeOverlapped* ov) =>
        ((delegate* unmanaged[Stdcall]<nint, nint, NativeOverlapped*, int>)M(l, 8))(l, connector, ov);

    // ---------------- results ----------------

    public static bool Failed(int hr) => hr < 0;

    public static string Describe(int hr) => (uint)hr switch
    {
        0 => "success",
        0x102 => "timeout",
        0x103 => "pending",
        0x80000005 => "buffer overflow",
        0xC0000001 => "unsuccessful",
        0xC0000005 => "access violation (bad token or range)",
        0xC000000D => "invalid parameter",
        0xC0000010 => "invalid device request",
        0xC000003C => "data overrun (local length)",
        0xC000009A => "insufficient resources",
        0xC00000A3 => "device not ready",
        0xC00000B5 => "I/O timeout (peer unreachable)",
        0xC00000BB => "not supported",
        0xC0000120 => "canceled (flushed)",
        0xC000013D => "remote error",
        0xC0000141 => "invalid address",
        0xC0000184 => "invalid device state",
        0xC0000236 => "connection refused",
        0xC000023A => "connection invalid",
        0xC000023B => "connection active",
        0xC000023C => "network unreachable",
        0xC000023D => "host unreachable",
        0xC0000241 => "connection aborted",
        0xC00002B6 => "device removed",
        _ => "",
    } is { Length: > 0 } s ? $"{s} (0x{hr:x8})" : $"0x{hr:x8}";

    public static void Check(int hr, string what)
    {
        if (Failed(hr))
        {
            throw new ClusterException($"NetworkDirect {what} failed: {Describe(hr)}");
        }
    }

    /// <summary>
    /// Finishes an overlapped call: waits for it when it went pending (up to
    /// <paramref name="timeoutMs"/>, cancelling it on timeout) and throws on failure.
    /// </summary>
    public static void Complete(nint obj, int hr, NdOverlapped ov, string what, uint timeoutMs = 30_000)
    {
        if (hr == ND_PENDING)
        {
            if (Kernel32.WaitForSingleObject(ov.Event, timeoutMs) == Kernel32.WAIT_TIMEOUT)
            {
                CancelOverlappedRequests(obj);
                GetOverlappedResult(obj, ov.Pointer, true);
                throw new ClusterException($"NetworkDirect {what} timed out after {timeoutMs / 1000.0:0.#} s");
            }
            hr = GetOverlappedResult(obj, ov.Pointer, false);
        }
        Check(hr, what);
    }

    // ---------------- socket addresses ----------------

    /// <summary>A Winsock sockaddr_in / sockaddr_in6 for an endpoint.</summary>
    public static byte[] SockAddr(IPEndPoint ep)
    {
        var ip = ep.Address.IsIPv4MappedToIPv6 ? ep.Address.MapToIPv4() : ep.Address;
        if (ip.AddressFamily == AddressFamily.InterNetwork)
        {
            var b = new byte[16];
            b[0] = 2; // AF_INET
            b[2] = (byte)(ep.Port >> 8);
            b[3] = (byte)ep.Port;
            ip.GetAddressBytes().CopyTo(b, 4);
            return b;
        }
        var s = new byte[28];
        s[0] = 23; // AF_INET6 on Windows
        s[2] = (byte)(ep.Port >> 8);
        s[3] = (byte)ep.Port;
        ip.GetAddressBytes().CopyTo(s, 8);
        BitConverter.TryWriteBytes(s.AsSpan(24), (uint)ip.ScopeId);
        return s;
    }

    public static IPEndPoint? FromSockAddr(byte* a, uint len)
    {
        int port = a[2] << 8 | a[3];
        if (a[0] == 2 && len >= 16)
        {
            return new IPEndPoint(new IPAddress(new ReadOnlySpan<byte>(a + 4, 4)), port);
        }
        if (a[0] == 23 && len >= 28)
        {
            return new IPEndPoint(new IPAddress(new ReadOnlySpan<byte>(a + 8, 16), *(uint*)(a + 24)), port);
        }
        return null;
    }

    /// <summary>Reads a SOCKET_ADDRESS_LIST (x64: int count, pad, then 16-byte {sockaddr*, int length} entries).</summary>
    public static List<IPAddress> ReadAddressList(byte* list)
    {
        var r = new List<IPAddress>();
        int n = *(int*)list;
        for (int i = 0; i < n; i++)
        {
            byte* e = list + 8 + i * 16;
            if (FromSockAddr(*(byte**)e, *(uint*)(e + 8)) is { } ep)
            {
                r.Add(ep.Address);
            }
        }
        return r;
    }

    // ---------------- provider discovery ----------------

    private const uint XP1_GUARANTEED_DELIVERY = 0x2, XP1_GUARANTEED_ORDER = 0x4, XP1_MESSAGE_ORIENTED = 0x8, XP1_CONNECT_DATA = 0x80;
    private const uint ND_SERVICE_FLAGS1 = XP1_GUARANTEED_DELIVERY | XP1_GUARANTEED_ORDER | XP1_MESSAGE_ORIENTED | XP1_CONNECT_DATA;
    private const uint PFL_HIDDEN = 0x4, PFL_NETWORKDIRECT_PROVIDER = 0x10;

    // WSAPROTOCOL_INFOW
    private const int SizeofProtocolInfo = 628;
    private const int PiServiceFlags1 = 0, PiProviderFlags = 16, PiProviderId = 20, PiVersion = 72, PiAddressFamily = 76,
        PiSocketType = 88, PiProtocol = 92, PiProtocolMaxOffset = 96, PiName = 116;

    [LibraryImport("ws2_32.dll")]
    private static partial int WSCEnumProtocols(int* protocols, byte* buffer, uint* bytes, int* error);

    [LibraryImport("ws2_32.dll")]
    private static partial int WSCGetProviderPath(Guid* providerId, char* path, int* chars, int* error);

    [LibraryImport("ws2_32.dll")]
    private static partial int WSAStartup(ushort version, byte* data);

    private static readonly Lazy<(List<NdProvider> List, string? Failure)> Found = new(Discover);

    /// <summary>The ND v2 providers this machine has, loaded once.</summary>
    public static IReadOnlyList<NdProvider> Providers => Found.Value.List;

    /// <summary>Why there are no providers, when there are none.</summary>
    public static string? Failure => Found.Value.Failure;

    private static (List<NdProvider>, string?) Discover()
    {
        if (!OperatingSystem.IsWindows())
        {
            return ([], "NetworkDirect is Windows-only");
        }
        if (Environment.GetEnvironmentVariable("AMQL_ND") == "0")
        {
            return ([], "disabled by AMQL_ND=0");
        }
        byte* wsa = stackalloc byte[512];
        WSAStartup(0x0202, wsa);

        uint bytes = 0;
        int err;
        WSCEnumProtocols(null, null, &bytes, &err);
        if (bytes == 0)
        {
            return ([], $"WSCEnumProtocols failed (error {err})");
        }
        var buf = new byte[bytes];
        var providers = new List<NdProvider>();
        var skipped = new List<string>();
        fixed (byte* p = buf)
        {
            int n = WSCEnumProtocols(null, p, &bytes, &err);
            if (n < 0)
            {
                return ([], $"WSCEnumProtocols failed (error {err})");
            }
            var seen = new HashSet<Guid>();
            for (int i = 0; i < n; i++)
            {
                byte* e = p + i * SizeofProtocolInfo;
                if ((*(uint*)(e + PiServiceFlags1) & ND_SERVICE_FLAGS1) != ND_SERVICE_FLAGS1
                    || *(uint*)(e + PiVersion) != ND_VERSION_2
                    || (*(uint*)(e + PiProviderFlags) & (PFL_HIDDEN | PFL_NETWORKDIRECT_PROVIDER)) != (PFL_HIDDEN | PFL_NETWORKDIRECT_PROVIDER)
                    || *(int*)(e + PiAddressFamily) is not (2 or 23)
                    || *(int*)(e + PiSocketType) != -1
                    || *(int*)(e + PiProtocol) != 0
                    || *(int*)(e + PiProtocolMaxOffset) != 0)
                {
                    continue;
                }
                var id = *(Guid*)(e + PiProviderId);
                if (!seen.Add(id))
                {
                    continue;
                }
                string name = new((char*)(e + PiName));
                try
                {
                    providers.Add(NdProvider.Load(id, name));
                }
                catch (Exception x)
                {
                    skipped.Add($"{name}: {x.Message}");
                }
            }
        }
        return providers.Count > 0 ? (providers, null)
            : (providers, skipped.Count > 0 ? string.Join("; ", skipped) : "no NetworkDirect v2 provider installed");
    }

    public static string ProviderPath(Guid id)
    {
        char* path = stackalloc char[520];
        int chars = 520, err;
        if (WSCGetProviderPath(&id, path, &chars, &err) != 0)
        {
            throw new ClusterException($"WSCGetProviderPath failed (error {err})");
        }
        return Environment.ExpandEnvironmentVariables(new string(path));
    }
}

/// <summary>One loaded ND v2 provider DLL and its IND2Provider object.</summary>
internal sealed unsafe class NdProvider
{
    public Guid Id { get; }
    public string Name { get; }
    public string Path { get; }
    public nint Object { get; }

    private NdProvider(Guid id, string name, string path, nint obj)
    {
        Id = id;
        Name = name;
        Path = path;
        Object = obj;
    }

    public static NdProvider Load(Guid id, string name)
    {
        string path = Nd.ProviderPath(id);
        nint lib = NativeLibrary.Load(path);
        var get = (delegate* unmanaged[Stdcall]<Guid*, Guid*, nint*, int>)NativeLibrary.GetExport(lib, "DllGetClassObject");
        Guid iid = Nd.IID_IND2Provider;
        nint obj;
        Nd.Check(get(&id, &iid, &obj), "DllGetClassObject(IND2Provider)");
        return new NdProvider(id, name, path, obj);
    }

    /// <summary>The IP addresses this provider's adapters answer on.</summary>
    public List<IPAddress> Addresses()
    {
        uint bytes = 0;
        int hr = Nd.ProviderQueryAddressList(Object, null, &bytes);
        if (hr != Nd.ND_BUFFER_OVERFLOW && Nd.Failed(hr) || bytes == 0)
        {
            return [];
        }
        byte* list = stackalloc byte[(int)bytes];
        if (Nd.Failed(Nd.ProviderQueryAddressList(Object, list, &bytes)))
        {
            return [];
        }
        return Nd.ReadAddressList(list);
    }

    /// <summary>The adapter that owns <paramref name="address"/>, or null.</summary>
    public ulong? Resolve(IPAddress address)
    {
        byte[] sa = Nd.SockAddr(new IPEndPoint(address, 0));
        ulong id;
        fixed (byte* p = sa)
        {
            return Nd.Failed(Nd.ProviderResolveAddress(Object, p, (uint)sa.Length, &id)) ? null : id;
        }
    }

    public override string ToString() => $"{Name} ({System.IO.Path.GetFileName(Path)})";
}

/// <summary>An OVERLAPPED in native memory with its own manual-reset event, reusable for one call at a time.</summary>
internal sealed unsafe class NdOverlapped : IDisposable
{
    public NativeOverlapped* Pointer { get; private set; }
    public nint Event { get; private set; }

    public NdOverlapped()
    {
        Pointer = (NativeOverlapped*)NativeMemory.AllocZeroed((nuint)sizeof(NativeOverlapped));
        Event = Kernel32.CreateEvent(0, 1, 0, 0);
        if (Event == 0)
        {
            NativeMemory.Free(Pointer);
            throw new ClusterException($"CreateEvent failed ({Marshal.GetLastPInvokeError()})");
        }
        ((nint*)Pointer)[3] = Event; // OVERLAPPED.hEvent
    }

    /// <summary>Clears the status and the event before the next call.</summary>
    public NativeOverlapped* Reset()
    {
        new Span<byte>(Pointer, 24).Clear(); // Internal, InternalHigh, Offset; hEvent stays
        Kernel32.ResetEvent(Event);
        return Pointer;
    }

    public void Dispose()
    {
        if (Pointer != null)
        {
            Kernel32.CloseHandle(Event);
            NativeMemory.Free(Pointer);
            Pointer = null;
            Event = 0;
        }
    }
}
