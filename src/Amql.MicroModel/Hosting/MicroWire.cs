using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;

namespace Amql.MicroModel.Hosting;

/// <summary>
/// The binary data plane of micromodels: one frame per WebSocket binary message, every number little
/// endian, every float IEEE-754 binary32, every section 4-byte aligned so payloads are read in place.
/// <code>
/// frame    := header section*
/// header   := u32 magic 'AMMF' | u8 version (1) | u8 flags | u16 sections | u64 seq          (16 bytes)
/// section  := u8 kind | u8 flags | u16 channel | u32 rows | u32 bytes | payload[bytes]       (12 + bytes)
///
/// client → server
///   BIND     (1)  payload: i32 version (-1 live, 0 promoted, n) | u16 key bytes | u16 hash bytes | key | hash | pad
///   PREDICT  (2)  payload: rows × inputs floats
///   OBSERVE  (3)  payload: rows × inputs floats, rows × outputs floats, then rows floats when a flag says:
///                 flags bit 0 = per-row weights, bit 1 = per-row rewards (the targets are the actions taken)
///   UNBIND   (4)  no payload
/// server → client (one frame, same seq, sections in request order)
///   BOUND      (0x81) payload: i32 version | i32 inputs | i32 outputs | i32 flags (bit 0 live, bit 1 on the GPU)
///   PREDICTION (0x82) payload: rows × outputs floats
///   ERROR      (0x83) payload: u32 code | u32 message bytes | message | pad
/// </code>
/// A request frame gets a reply when it has a BIND or PREDICT section, when one of its sections fails,
/// or when its header asks (flags bit 0, ACK). Observations alone are otherwise fire-and-forget.
/// Channels are per connection: a client binds channel numbers it picks to models, then sends floats.
/// </summary>
public static class MicroWire
{
    public const uint Magic = 0x464D4D41;   // "AMMF"
    public const byte Version = 1;
    public const int HeaderBytes = 16;
    public const int SectionHeaderBytes = 12;

    /// <summary>The largest frame either side sends or accepts.</summary>
    public const int MaxFrameBytes = 16 << 20;

    public const byte FrameAck = 1;

    public const byte Bind = 1;
    public const byte Predict = 2;
    public const byte Observe = 3;
    public const byte Unbind = 4;
    public const byte Bound = 0x81;
    public const byte Prediction = 0x82;
    public const byte Error = 0x83;

    public const byte ObserveWeights = 1;
    public const byte ObserveRewards = 2;

    public const int BoundLive = 1;
    public const int BoundGpu = 2;

    /// <summary>Selects the live (learning) model when binding.</summary>
    public const int Live = -1;

    /// <summary>Selects the promoted version when binding.</summary>
    public const int Promoted = 0;

    internal static int Pad4(int n) => (n + 3) & ~3;
}

/// <summary>Error codes of an ERROR section: the <see cref="UnavailableReason"/> values, then these.</summary>
public enum MicroWireError : uint
{
    BadFrame = 100,
    UnknownChannel = 101,
    Shape = 102,
    NotLive = 103,
    UnknownModel = 104,
    Internal = 105,
}

/// <summary>A float array seen as bytes (zero copy), for socket buffers whose payloads are floats.</summary>
public sealed class FloatBuffer : MemoryManager<byte>
{
    private float[] _floats;

    public FloatBuffer(int bytes) => _floats = new float[(bytes + 3) / 4];

    public float[] Floats => _floats;

    public int Capacity => _floats.Length * 4;

    /// <summary>Grows (discarding the contents) to at least <paramref name="bytes"/>.</summary>
    public void Ensure(int bytes)
    {
        if (bytes > Capacity)
        {
            _floats = new float[Math.Max((bytes + 3) / 4, _floats.Length * 2)];
        }
    }

    /// <summary>Grows keeping the first <paramref name="keep"/> bytes.</summary>
    public void Grow(int bytes, int keep)
    {
        if (bytes > Capacity)
        {
            var n = new float[Math.Max((bytes + 3) / 4, _floats.Length * 2)];
            Array.Copy(_floats, n, (keep + 3) / 4);
            _floats = n;
        }
    }

    public override Span<byte> GetSpan() => MemoryMarshal.AsBytes(_floats.AsSpan());

    public Span<byte> Bytes => GetSpan();

    /// <summary>Pins the current array for one use: the handle frees its own pin when disposed (a socket's send or
    /// receive), so nothing stays pinned, and a later <see cref="Grow"/> or <see cref="Ensure"/> pins the new array.</summary>
    public override MemoryHandle Pin(int elementIndex = 0)
    {
        if ((uint)elementIndex > (uint)(_floats.Length * 4))
        {
            throw new ArgumentOutOfRangeException(nameof(elementIndex));
        }
        var handle = GCHandle.Alloc(_floats, GCHandleType.Pinned);
        unsafe
        {
            return new MemoryHandle((byte*)handle.AddrOfPinnedObject() + elementIndex, handle, this);
        }
    }

    /// <summary>Nothing to do: each pin is its handle's own (freed by <see cref="MemoryHandle.Dispose"/>).</summary>
    public override void Unpin()
    {
    }

    protected override void Dispose(bool disposing)
    {
    }

    /// <summary>The bytes as Memory (rebuilt after a resize).</summary>
    public Memory<byte> AsMemory(int length) => CreateMemory(length);
}

/// <summary>Writes frames into a <see cref="FloatBuffer"/>.</summary>
public sealed class MicroFrameWriter
{
    private readonly FloatBuffer _buf;
    private int _at;
    private int _sections;

    public MicroFrameWriter(int initialBytes = 4096) => _buf = new FloatBuffer(initialBytes);

    public int Length => _at;
    public int Sections => _sections;
    public FloatBuffer Buffer => _buf;

    public void Begin(ulong seq, byte flags = 0)
    {
        _buf.Ensure(MicroWire.HeaderBytes);
        var b = _buf.Bytes;
        BinaryPrimitives.WriteUInt32LittleEndian(b, MicroWire.Magic);
        b[4] = MicroWire.Version;
        b[5] = flags;
        BinaryPrimitives.WriteUInt16LittleEndian(b[6..], 0);
        BinaryPrimitives.WriteUInt64LittleEndian(b[8..], seq);
        _at = MicroWire.HeaderBytes;
        _sections = 0;
    }

    public void SetFlags(byte flags) => _buf.Bytes[5] = flags;

    /// <summary>Starts a section of <paramref name="payloadBytes"/> (a multiple of 4); returns the payload's float index.</summary>
    public int Section(byte kind, byte flags, ushort channel, int rows, int payloadBytes)
    {
        if ((payloadBytes & 3) != 0)
        {
            throw new ArgumentException("A payload is a whole number of 4-byte words.", nameof(payloadBytes));
        }
        int need = _at + MicroWire.SectionHeaderBytes + payloadBytes;
        if (need > MicroWire.MaxFrameBytes)
        {
            throw new InvalidOperationException($"A frame is at most {MicroWire.MaxFrameBytes >> 20} MB: send fewer rows at once.");
        }
        _buf.Grow(need, _at);
        var b = _buf.Bytes[_at..];
        b[0] = kind;
        b[1] = flags;
        BinaryPrimitives.WriteUInt16LittleEndian(b[2..], channel);
        BinaryPrimitives.WriteUInt32LittleEndian(b[4..], (uint)rows);
        BinaryPrimitives.WriteUInt32LittleEndian(b[8..], (uint)payloadBytes);
        int payload = (_at + MicroWire.SectionHeaderBytes) / 4;
        _at = need;
        _sections++;
        BinaryPrimitives.WriteUInt16LittleEndian(_buf.Bytes[6..], (ushort)_sections);
        return payload;
    }

    public Span<float> Floats(int at, int count) => _buf.Floats.AsSpan(at, count);

    public void Bind(ushort channel, string key, string? schemaHash, int version)
    {
        int kb = Encoding.UTF8.GetByteCount(key), hb = schemaHash is null ? 0 : Encoding.UTF8.GetByteCount(schemaHash);
        if (kb > ushort.MaxValue || hb > ushort.MaxValue)
        {
            throw new ArgumentException("The key or hash is too long.");
        }
        int at = Section(MicroWire.Bind, 0, channel, 0, MicroWire.Pad4(8 + kb + hb)) * 4;
        var b = _buf.Bytes[at..];
        BinaryPrimitives.WriteInt32LittleEndian(b, version);
        BinaryPrimitives.WriteUInt16LittleEndian(b[4..], (ushort)kb);
        BinaryPrimitives.WriteUInt16LittleEndian(b[6..], (ushort)hb);
        Encoding.UTF8.GetBytes(key, b[8..]);
        if (schemaHash is not null)
        {
            Encoding.UTF8.GetBytes(schemaHash, b[(8 + kb)..]);
        }
        b[(8 + kb + hb)..MicroWire.Pad4(8 + kb + hb)].Clear();
    }

    public void Unbind(ushort channel) => Section(MicroWire.Unbind, 0, channel, 0, 0);

    public void Predict(ushort channel, ReadOnlySpan<float> features, int rows)
    {
        int at = Section(MicroWire.Predict, 0, channel, rows, 4 * features.Length);
        features.CopyTo(_buf.Floats.AsSpan(at));
    }

    public void Observe(ushort channel, ReadOnlySpan<float> features, ReadOnlySpan<float> targets, int rows,
        ReadOnlySpan<float> weightsOrRewards = default, bool rewards = false)
    {
        byte flags = weightsOrRewards.IsEmpty ? (byte)0 : rewards ? MicroWire.ObserveRewards : MicroWire.ObserveWeights;
        if (rewards && weightsOrRewards.IsEmpty)
        {
            throw new ArgumentException("Rewards need one value per row.");
        }
        int at = Section(MicroWire.Observe, flags, channel, rows, 4 * (features.Length + targets.Length + weightsOrRewards.Length));
        var f = _buf.Floats.AsSpan(at);
        features.CopyTo(f);
        targets.CopyTo(f[features.Length..]);
        weightsOrRewards.CopyTo(f[(features.Length + targets.Length)..]);
    }

    public void Bound(ushort channel, int version, int inputs, int outputs, int flags)
    {
        int at = Section(MicroWire.Bound, 0, channel, 0, 16) * 4;
        var b = _buf.Bytes[at..];
        BinaryPrimitives.WriteInt32LittleEndian(b, version);
        BinaryPrimitives.WriteInt32LittleEndian(b[4..], inputs);
        BinaryPrimitives.WriteInt32LittleEndian(b[8..], outputs);
        BinaryPrimitives.WriteInt32LittleEndian(b[12..], flags);
    }

    public void Error(ushort channel, uint code, string message)
    {
        int mb = Math.Min(Encoding.UTF8.GetByteCount(message), 1024);
        var msg = Encoding.UTF8.GetBytes(message);
        int at = Section(MicroWire.Error, 0, channel, 0, MicroWire.Pad4(8 + mb)) * 4;
        var b = _buf.Bytes[at..];
        BinaryPrimitives.WriteUInt32LittleEndian(b, code);
        BinaryPrimitives.WriteUInt32LittleEndian(b[4..], (uint)mb);
        msg.AsSpan(0, mb).CopyTo(b[8..]);
        b[(8 + mb)..MicroWire.Pad4(8 + mb)].Clear();
    }

    public Memory<byte> AsMemory() => _buf.AsMemory(_at);
}

/// <summary>One section of a received frame.</summary>
/// <param name="PayloadFloat">The payload's index in the frame's float buffer.</param>
/// <param name="PayloadOffset">The payload's byte offset in the frame.</param>
public readonly record struct MicroSection(byte Kind, byte Flags, ushort Channel, int Rows, int PayloadOffset, int PayloadBytes)
{
    public int PayloadFloat => PayloadOffset / 4;
}

/// <summary>Reads frames.</summary>
public static class MicroFrameReader
{
    /// <summary>Parses a frame's header and sections; false (with a reason) when malformed.</summary>
    public static bool TryParse(ReadOnlySpan<byte> frame, out ulong seq, out byte flags, List<MicroSection> sections, out string? error)
    {
        sections.Clear();
        seq = 0;
        flags = 0;
        if (frame.Length < MicroWire.HeaderBytes || BinaryPrimitives.ReadUInt32LittleEndian(frame) != MicroWire.Magic)
        {
            error = "not a micromodel frame (bad magic)";
            return false;
        }
        if (frame[4] != MicroWire.Version)
        {
            error = $"frame version {frame[4]} is not supported (this server speaks {MicroWire.Version})";
            return false;
        }
        flags = frame[5];
        int n = BinaryPrimitives.ReadUInt16LittleEndian(frame[6..]);
        seq = BinaryPrimitives.ReadUInt64LittleEndian(frame[8..]);
        int at = MicroWire.HeaderBytes;
        for (int i = 0; i < n; i++)
        {
            if (at + MicroWire.SectionHeaderBytes > frame.Length)
            {
                error = $"section {i} runs past the frame";
                return false;
            }
            var h = frame[at..];
            uint rows = BinaryPrimitives.ReadUInt32LittleEndian(h[4..]);
            uint bytes = BinaryPrimitives.ReadUInt32LittleEndian(h[8..]);
            long end = (long)at + MicroWire.SectionHeaderBytes + bytes;
            if ((bytes & 3) != 0 || end > frame.Length || rows > int.MaxValue)
            {
                error = $"section {i} is malformed";
                return false;
            }
            sections.Add(new MicroSection(h[0], h[1], BinaryPrimitives.ReadUInt16LittleEndian(h[2..]), (int)rows, at + MicroWire.SectionHeaderBytes, (int)bytes));
            at = (int)end;
        }
        error = null;
        return true;
    }

    public static (int Version, string Key, string? Hash) ReadBind(ReadOnlySpan<byte> frame, MicroSection s)
    {
        var p = frame.Slice(s.PayloadOffset, s.PayloadBytes);
        if (p.Length < 8)
        {
            throw new InvalidDataException("BIND payload too short");
        }
        int version = BinaryPrimitives.ReadInt32LittleEndian(p);
        int kb = BinaryPrimitives.ReadUInt16LittleEndian(p[4..]), hb = BinaryPrimitives.ReadUInt16LittleEndian(p[6..]);
        if (8 + kb + hb > p.Length)
        {
            throw new InvalidDataException("BIND payload too short");
        }
        string key = Encoding.UTF8.GetString(p.Slice(8, kb));
        string? hash = hb == 0 ? null : Encoding.UTF8.GetString(p.Slice(8 + kb, hb));
        return (version, key, hash);
    }

    public static (int Version, int Inputs, int Outputs, int Flags) ReadBound(ReadOnlySpan<byte> frame, MicroSection s)
    {
        var p = frame.Slice(s.PayloadOffset, 16);
        return (BinaryPrimitives.ReadInt32LittleEndian(p), BinaryPrimitives.ReadInt32LittleEndian(p[4..]),
            BinaryPrimitives.ReadInt32LittleEndian(p[8..]), BinaryPrimitives.ReadInt32LittleEndian(p[12..]));
    }

    public static (uint Code, string Message) ReadError(ReadOnlySpan<byte> frame, MicroSection s)
    {
        var p = frame.Slice(s.PayloadOffset, s.PayloadBytes);
        uint code = BinaryPrimitives.ReadUInt32LittleEndian(p);
        int mb = (int)Math.Min(BinaryPrimitives.ReadUInt32LittleEndian(p[4..]), (uint)(p.Length - 8));
        return (code, Encoding.UTF8.GetString(p.Slice(8, mb)));
    }
}
