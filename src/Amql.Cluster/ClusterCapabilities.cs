using System.Text;
using Amql.Cluster.Gpu;
using Amql.Cluster.Storage;
using Amql.Cluster.Transport;

namespace Amql.Cluster;

/// <summary>
/// What this node can do and which path each kind of transfer will take, for
/// logs and for `amql` diagnostics. Probing opens the devices once; it does
/// not move data.
/// </summary>
public static class ClusterCapabilities
{
    public static string Describe(LinkOptions? link = null, StorageOptions? storage = null)
    {
        var sb = new StringBuilder();
        sb.AppendLine($"node      {Environment.MachineName} ({Wire.OsName}/{Wire.ArchName}, {Environment.ProcessorCount} logical CPUs)");

        int gpus = GpuDevice.Count;
        if (gpus == 0)
        {
            sb.AppendLine($"gpu       none ({GpuDevice.Unavailable})");
        }
        for (int i = 0; i < gpus; i++)
        {
            var g = GpuDevice.Get(i);
            sb.AppendLine($"gpu{i}      {g} pci {g.PciAddress}");
        }

        bool rdma;
        if (OperatingSystem.IsWindows())
        {
            rdma = DescribeNetworkDirect(sb);
        }
        else
        {
            var dev = RdmaDevice.Open(link ?? new LinkOptions(), out string? why);
            rdma = dev != null;
            sb.AppendLine(dev != null
                ? $"rdma      {dev.Name} port {dev.Port} {dev.Fabric} gid[{dev.GidIndex}] mtu {256 << (dev.ActiveMtu - 1)}"
                : $"rdma      unavailable: {why}; links use striped TCP");
        }
        if (OperatingSystem.IsWindows() && rdma && gpus > 0)
        {
            sb.AppendLine("gpudirect unavailable on Windows, GPU regions staged through pinned memory");
        }
        else if (rdma && gpus > 0)
        {
            var g = GpuDevice.Get(0);
            string gdr = g.Integrated ? "not needed (unified memory)"
                : g.DmaBuf ? "dma-buf" : g.GpuDirectRdma ? "peermem (if nvidia-peermem is loaded)" : "unavailable, GPU regions staged";
            sb.AppendLine($"gpudirect {gdr}");
        }

        using var engine = new StorageEngine(storage);
        sb.AppendLine($"disk      {engine.HostPath}" + (engine.QueueFallbackReason is { } r ? $" (kernel queue unavailable: {r})" : "") +
            ", unbuffered");
        if (gpus > 0)
        {
            sb.AppendLine($"disk->gpu {engine.GpuPath(GpuDevice.Get(0))}" +
                (OperatingSystem.IsLinux() && !CuFile.Available && !GpuDevice.Get(0).Integrated ? $" ({CuFile.Failure})" : ""));
        }
        return sb.ToString();
    }

    /// <summary>
    /// This machine's IP addresses on NetworkDirect (Windows RDMA) adapters,
    /// IPv4 first. A link runs over ND when its TCP connection uses one of
    /// them at both ends. Only addresses on interfaces that are up are listed
    /// (an unplugged port keeps its address in ND's list). Empty off Windows
    /// or without an ND provider.
    /// </summary>
    public static IReadOnlyList<System.Net.IPAddress> NetworkDirectAddresses()
    {
        var up = UpAddresses();
        return Interop.Nd.Providers.SelectMany(p => p.Addresses())
            .Where(up.Contains)
            .OrderBy(a => a.AddressFamily == System.Net.Sockets.AddressFamily.InterNetwork ? 0 : 1)
            .ToList();
    }

    private static HashSet<System.Net.IPAddress> UpAddresses() =>
        System.Net.NetworkInformation.NetworkInterface.GetAllNetworkInterfaces()
            .Where(n => n.OperationalStatus == System.Net.NetworkInformation.OperationalStatus.Up)
            .SelectMany(n => n.GetIPProperties().UnicastAddresses.Select(u => u.Address))
            .ToHashSet();

    /// <summary>NetworkDirect providers and the addresses their adapters own (a link uses ND when its TCP connection runs over one).</summary>
    private static bool DescribeNetworkDirect(StringBuilder sb)
    {
        if (Interop.Nd.Providers.Count == 0)
        {
            sb.AppendLine($"rdma      unavailable: {Interop.Nd.Failure}; links use striped TCP");
            return false;
        }
        bool any = false;
        var up = UpAddresses();
        foreach (var p in Interop.Nd.Providers)
        {
            var byAdapter = new Dictionary<NdAdapter, List<System.Net.IPAddress>>();
            foreach (var ip in p.Addresses())
            {
                var a = NdAdapter.ForAddress(ip, out string? why);
                if (a == null)
                {
                    sb.AppendLine($"rdma      networkdirect {ip}: {why}");
                    continue;
                }
                if (!byAdapter.TryGetValue(a, out var list))
                {
                    byAdapter[a] = list = [];
                }
                list.Add(ip);
            }
            foreach (var (a, ips) in byAdapter)
            {
                var v4 = ips.Where(i => i.AddressFamily == System.Net.Sockets.AddressFamily.InterNetwork).ToList();
                int v6 = ips.Count - v4.Count;
                bool live = ips.Any(up.Contains);
                sb.AppendLine($"rdma      networkdirect {a}, max transfer {a.MaxTransfer:N0} B, read limits {a.MaxInboundReadLimit}/{a.MaxOutboundReadLimit}");
                sb.AppendLine($"          addresses {string.Join(", ", v4)}{(v6 > 0 ? $" and {v6} IPv6" : "")}" +
                    (live ? "; links whose TCP connection uses one of these go over RDMA" : "; interface down (cable unplugged?)"));
                any |= live;
            }
        }
        if (!any)
        {
            sb.AppendLine("rdma      no NetworkDirect adapter has an address; links use striped TCP");
        }
        return any;
    }
}
