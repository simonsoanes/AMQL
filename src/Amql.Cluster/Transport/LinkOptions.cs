namespace Amql.Cluster.Transport;

public enum TransportPreference
{
    /// <summary>RDMA when both nodes have a usable RDMA NIC on the same fabric, else TCP.</summary>
    Auto,

    /// <summary>RDMA or fail: for when a silent fall back to TCP would hide a misconfiguration.</summary>
    RdmaOnly,

    /// <summary>TCP even when RDMA is present (testing, or a NIC reserved for something else).</summary>
    TcpOnly,
}

public sealed class LinkOptions
{
    public TransportPreference Transport { get; init; } = Env("AMQL_LINK_TRANSPORT") switch
    {
        "rdma" => TransportPreference.RdmaOnly,
        "tcp" => TransportPreference.TcpOnly,
        _ => TransportPreference.Auto,
    };

    /// <summary>TCP data connections per link (the two ends settle on the smaller count).</summary>
    public int Stripes { get; init; } = int.TryParse(Env("AMQL_LINK_STRIPES"), out int s) && s > 0 ? Math.Min(s, 64) : 8;

    /// <summary>TCP chunk and GPU staging slot size.</summary>
    public int ChunkBytes { get; init; } = 4 << 20;

    /// <summary>
    /// Kernel socket buffer request per TCP connection; 0 leaves the OS
    /// autotuning on, which measured faster than a fixed 8 MiB on Windows.
    /// </summary>
    public int SocketBufferBytes { get; init; }

    /// <summary>RDMA device to use (e.g. "mlx5_0"), or null for the first active port. Env AMQL_RDMA_DEVICE.</summary>
    public string? RdmaDevice { get; init; } = Environment.GetEnvironmentVariable("AMQL_RDMA_DEVICE") is { Length: > 0 } d ? d.Trim() : null;

    /// <summary>RDMA port number (1-based). Env AMQL_RDMA_PORT.</summary>
    public int RdmaPort { get; init; } = int.TryParse(Env("AMQL_RDMA_PORT"), out int p) ? p : 0;

    /// <summary>GID index for RoCE, or -1 to pick the RoCE v2 IPv4 entry. Env AMQL_RDMA_GID_INDEX.</summary>
    public int GidIndex { get; init; } = int.TryParse(Env("AMQL_RDMA_GID_INDEX"), out int g) ? g : -1;

    /// <summary>Name this node gives peers (default: the machine name).</summary>
    public string NodeName { get; init; } = Environment.MachineName;

    public TimeSpan ConnectTimeout { get; init; } = TimeSpan.FromSeconds(30);

    private static string? Env(string name) => Environment.GetEnvironmentVariable(name)?.Trim().ToLowerInvariant() is { Length: > 0 } v ? v : null;
}
