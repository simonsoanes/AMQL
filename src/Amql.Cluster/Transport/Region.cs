using System.Buffers.Binary;
using Amql.Cluster.Memory;

namespace Amql.Cluster.Transport;

[Flags]
public enum RegionFlags : uint
{
    None = 0,

    /// <summary>The bytes are in discrete-GPU memory.</summary>
    Device = 1,

    /// <summary>
    /// The NIC cannot reach the bytes (device memory without GPUDirect): a
    /// writer must land them in the owner's staging slots, which the owner
    /// copies on. Slower, but the same API.
    /// </summary>
    Staged = 2,
}

/// <summary>
/// What a peer needs to address one of our registered buffers: an id, and for
/// RDMA the virtual address and remote key. 32 bytes on the wire, the same on
/// every platform, so a Windows node and a Linux node read each other's.
/// </summary>
public readonly record struct RemoteRegion(uint Id, RegionFlags Flags, ulong Address, ulong Length, uint Key)
{
    public const int WireSize = 32;

    public void WriteTo(Span<byte> s)
    {
        BinaryPrimitives.WriteUInt32LittleEndian(s, Id);
        BinaryPrimitives.WriteUInt32LittleEndian(s[4..], (uint)Flags);
        BinaryPrimitives.WriteUInt64LittleEndian(s[8..], Address);
        BinaryPrimitives.WriteUInt64LittleEndian(s[16..], Length);
        BinaryPrimitives.WriteUInt32LittleEndian(s[24..], Key);
        BinaryPrimitives.WriteUInt32LittleEndian(s[28..], 0);
    }

    public static RemoteRegion ReadFrom(ReadOnlySpan<byte> s) => new(
        BinaryPrimitives.ReadUInt32LittleEndian(s),
        (RegionFlags)BinaryPrimitives.ReadUInt32LittleEndian(s[4..]),
        BinaryPrimitives.ReadUInt64LittleEndian(s[8..]),
        BinaryPrimitives.ReadUInt64LittleEndian(s[16..]),
        BinaryPrimitives.ReadUInt32LittleEndian(s[24..]));

    /// <summary>The descriptor as bytes, for sharing over any side channel.</summary>
    public byte[] ToBytes()
    {
        var b = new byte[WireSize];
        WriteTo(b);
        return b;
    }
}

/// <summary>
/// A buffer registered with one link: pinned for the NIC (RDMA) or entered in
/// the receive table (TCP). Keep it for as long as peers may write into it.
/// </summary>
public sealed class LocalRegion
{
    internal LocalRegion(uint id, NativeBuffer buffer)
    {
        Id = id;
        Buffer = buffer;
    }

    public uint Id { get; }
    public NativeBuffer Buffer { get; }

    /// <summary>The descriptor to give peers (see <see cref="Link.ExchangeAsync"/>).</summary>
    public RemoteRegion Descriptor { get; internal set; }

    /// <summary>Transport state: the memory registration and its keys.</summary>
    internal object? State { get; set; }

    /// <summary>The NIC can address this region directly (no staging on our side).</summary>
    public bool Direct { get; internal set; } = true;

    public override string ToString() => $"region {Id} ({Buffer.Kind}, {Buffer.Length:N0} B{(Direct ? "" : ", staged")})";
}
