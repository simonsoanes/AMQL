using System.Collections.Concurrent;
using System.Security.Cryptography;
using Amql.Cluster.Interop;
using Amql.Cluster.Memory;
using static Amql.Cluster.Interop.Verbs;

namespace Amql.Cluster.Transport;

/// <summary>
/// An opened RDMA port (ConnectX on the DGX: RoCE v2 over Ethernet, or
/// InfiniBand) with one protection domain shared by every link that uses it.
/// </summary>
internal sealed unsafe class RdmaDevice
{
    private static readonly ConcurrentDictionary<string, RdmaDevice?> Opened = new();
    private static readonly ConcurrentDictionary<string, string> Failures = new();

    public nint Context { get; }
    public nint Pd { get; }
    public string Name { get; }
    public byte Port { get; }
    public byte LinkLayer { get; }
    public ushort Lid { get; }
    public byte[] Gid { get; }
    public byte GidIndex { get; }
    public byte ActiveMtu { get; }

    private RdmaDevice(nint context, nint pd, string name, byte port, byte linkLayer, ushort lid, byte[] gid, byte gidIndex, byte mtu)
    {
        Context = context;
        Pd = pd;
        Name = name;
        Port = port;
        LinkLayer = linkLayer;
        Lid = lid;
        Gid = gid;
        GidIndex = gidIndex;
        ActiveMtu = mtu;
    }

    public string Fabric => LinkLayer == LINK_LAYER_ETHERNET ? "RoCEv2" : "InfiniBand";

    /// <summary>The first active port (or the one the options name), or null with the reason in <paramref name="why"/>.</summary>
    public static RdmaDevice? Open(LinkOptions options, out string? why)
    {
        string key = $"{options.RdmaDevice}|{options.RdmaPort}|{options.GidIndex}";
        var dev = Opened.GetOrAdd(key, _ =>
        {
            var d = TryOpen(options, out string? reason);
            if (d == null)
            {
                Failures[key] = reason ?? "unknown";
            }
            return d;
        });
        why = dev == null ? Failures.GetValueOrDefault(key) : null;
        return dev;
    }

    private static RdmaDevice? TryOpen(LinkOptions options, out string? why)
    {
        if (!Verbs.Available)
        {
            why = Verbs.Failure;
            return null;
        }
        int n;
        nint* list = ibv_get_device_list(&n);
        if (list == null || n == 0)
        {
            why = "no RDMA devices";
            if (list != null)
            {
                ibv_free_device_list(list);
            }
            return null;
        }
        try
        {
            var seen = new List<string>();
            byte* attr = stackalloc byte[SizeofPortAttr + 192];
            byte* gid = stackalloc byte[16];
            for (int i = 0; i < n; i++)
            {
                string name = DeviceName(list[i]);
                seen.Add(name);
                if (options.RdmaDevice != null && name != options.RdmaDevice)
                {
                    continue;
                }
                nint ctx = ibv_open_device(list[i]);
                if (ctx == 0)
                {
                    continue;
                }
                for (byte port = 1; port <= 4; port++)
                {
                    if (options.RdmaPort > 0 && port != options.RdmaPort)
                    {
                        continue;
                    }
                    new Span<byte>(attr, SizeofPortAttr + 192).Clear();
                    if (ibv_query_port(ctx, port, attr) != 0)
                    {
                        break;
                    }
                    if (PortState(attr) != PORT_ACTIVE)
                    {
                        continue;
                    }
                    byte layer = PortLinkLayer(attr);
                    int gidIndex = options.GidIndex >= 0 ? options.GidIndex : PickGid(name, port, layer);
                    if (gidIndex < 0 || ibv_query_gid(ctx, port, gidIndex, gid) != 0)
                    {
                        continue;
                    }
                    nint pd = ibv_alloc_pd(ctx);
                    if (pd == 0)
                    {
                        continue;
                    }
                    why = null;
                    return new RdmaDevice(ctx, pd, name, port, layer, PortLid(attr), new Span<byte>(gid, 16).ToArray(),
                        (byte)gidIndex, (byte)PortActiveMtu(attr));
                }
                ibv_close_device(ctx);
            }
            why = $"no active RDMA port on {string.Join(", ", seen)}" + (options.RdmaDevice != null ? $" (asked for {options.RdmaDevice})" : "");
            return null;
        }
        finally
        {
            ibv_free_device_list(list);
        }
    }

    /// <summary>
    /// For RoCE, the GID table holds v1 and v2 entries for each address; the
    /// routable one is RoCE v2 over IPv4 (::ffff:a.b.c.d). The kernel says
    /// which is which in sysfs. InfiniBand uses index 0.
    /// </summary>
    private static int PickGid(string device, byte port, byte layer)
    {
        if (layer != LINK_LAYER_ETHERNET)
        {
            return 0;
        }
        string root = $"/sys/class/infiniband/{device}/ports/{port}";
        int fallback = -1;
        for (int i = 0; i < 256; i++)
        {
            string type, gid;
            try
            {
                type = File.ReadAllText($"{root}/gid_attrs/types/{i}").Trim();
                gid = File.ReadAllText($"{root}/gids/{i}").Trim();
            }
            catch (IOException)
            {
                continue;
            }
            catch (UnauthorizedAccessException)
            {
                continue;
            }
            if (!type.Contains("v2", StringComparison.OrdinalIgnoreCase) || gid.Replace(":", "").Trim('0').Length == 0)
            {
                continue;
            }
            if (gid.StartsWith("0000:0000:0000:0000:0000:ffff:", StringComparison.OrdinalIgnoreCase))
            {
                return i;
            }
            if (fallback < 0)
            {
                fallback = i;
            }
        }
        return fallback >= 0 ? fallback : 0;
    }

    /// <summary>
    /// Registers a buffer for remote access. Host-visible memory always
    /// registers. GPU memory tries dma-buf (upstream kernels, open GPU
    /// driver), then a plain registration of the device pointer (works when
    /// nvidia-peermem is loaded); if neither, the region is staged.
    /// </summary>
    public MemoryRegistration? Register(NativeBuffer buffer, out string how)
    {
        const int access = ACCESS_LOCAL_WRITE | ACCESS_REMOTE_WRITE | ACCESS_REMOTE_READ;
        if (buffer.IsHostAccessible)
        {
            nint mr = RegisterPointer((void*)buffer.Pointer, buffer.Length, access);
            if (mr == 0)
            {
                throw new ClusterException($"ibv_reg_mr failed for {buffer} (errno {Libc.Errno}; check ulimit -l)");
            }
            how = "host";
            return new MemoryRegistration(mr);
        }

        var gpu = buffer.Device!;
        if (ibv_reg_dmabuf_mr != null && gpu.DmaBuf)
        {
            long page = Environment.SystemPageSize;
            ulong start = buffer.DevicePointer & ~(ulong)(page - 1);
            ulong end = (buffer.DevicePointer + (ulong)buffer.Length + (ulong)page - 1) & ~(ulong)(page - 1);
            int fd = gpu.ExportDmaBuf(start, (long)(end - start));
            if (fd >= 0)
            {
                nint mr = ibv_reg_dmabuf_mr(Pd, buffer.DevicePointer - start, (nuint)buffer.Length, buffer.DevicePointer, fd,
                    access | ACCESS_RELAXED_ORDERING);
                if (mr == 0)
                {
                    mr = ibv_reg_dmabuf_mr(Pd, buffer.DevicePointer - start, (nuint)buffer.Length, buffer.DevicePointer, fd, access);
                }
                Libc.close(fd);
                if (mr != 0)
                {
                    how = "gpudirect dma-buf";
                    return new MemoryRegistration(mr);
                }
            }
        }
        nint peer = RegisterPointer((void*)buffer.DevicePointer, buffer.Length, access);
        if (peer != 0)
        {
            how = "gpudirect peermem";
            return new MemoryRegistration(peer);
        }
        how = "staged (no GPUDirect: load nvidia-peermem or use a dma-buf capable driver)";
        return null;
    }

    private nint RegisterPointer(void* p, long length, int access)
    {
        nint mr = 0;
        if (ibv_reg_mr_iova2 != null)
        {
            mr = ibv_reg_mr_iova2(Pd, p, (nuint)length, (ulong)p, (uint)(access | ACCESS_RELAXED_ORDERING));
        }
        return mr != 0 ? mr : ibv_reg_mr(Pd, p, (nuint)length, access);
    }

    public static uint NewPsn() => (uint)RandomNumberGenerator.GetInt32(1 << 24);
}

internal sealed unsafe class MemoryRegistration(nint mr) : INicMemory
{
    public nint Mr { get; private set; } = mr;
    public uint LocalKey => *(uint*)(Mr + MrLkey);
    public uint RemoteKey => *(uint*)(Mr + MrRkey);

    public void Release()
    {
        if (Mr != 0)
        {
            ibv_dereg_mr(Mr);
            Mr = 0;
        }
    }
}
