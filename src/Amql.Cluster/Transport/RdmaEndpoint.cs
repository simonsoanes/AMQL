using Amql.Cluster.Memory;

namespace Amql.Cluster.Transport;

/// <summary>A buffer registered with a NIC: the keys a work request names it by.</summary>
internal interface INicMemory
{
    uint LocalKey { get; }
    uint RemoteKey { get; }
    void Release();
}

/// <summary>What a connected endpoint reports back to its link.</summary>
internal interface IRdmaEvents
{
    /// <summary>A posted operation finished; <paramref name="error"/> is null on success.</summary>
    void Completed(ulong id, string? error);

    /// <summary>A peer's write with a notification has landed.</summary>
    void Notified(uint value);

    void Faulted(Exception e);
}

/// <summary>
/// A connected reliable queue pair, from whichever RDMA API the OS has:
/// verbs on Linux (<see cref="VerbsQueuePair"/>), NetworkDirect on Windows
/// (<see cref="NdQueuePair"/>). <see cref="RdmaLink"/> holds everything above
/// it (staging, control messages, the read and send paths), so both APIs
/// behave the same.
/// </summary>
internal interface IRdmaEndpoint : IDisposable
{
    /// <summary>e.g. "rdma mlx5_0:1 RoCEv2" or "rdma nd mlx5 198.18.1.8".</summary>
    string Description { get; }

    /// <summary>Signalled operations the link may have in flight at once.</summary>
    int SendDepth { get; }

    /// <summary>Largest single transfer the NIC takes.</summary>
    long MaxMessage { get; }

    /// <summary>Registers a buffer, or returns null when the NIC cannot reach it (GPU memory without GPUDirect).</summary>
    INicMemory? Register(NativeBuffer buffer, out string how);

    /// <summary>RDMA WRITE; with <paramref name="notify"/> the peer is told the value after the bytes land.</summary>
    void PostWrite(ulong id, ulong local, uint length, uint localKey, ulong remote, uint remoteKey, uint? notify);

    void PostRead(ulong id, ulong local, uint length, uint localKey, ulong remote, uint remoteKey);

    /// <summary>Starts delivering completions and notifications.</summary>
    void Start(IRdmaEvents events);
}
