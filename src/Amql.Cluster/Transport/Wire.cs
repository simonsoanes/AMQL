using System.Buffers.Binary;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Text;

namespace Amql.Cluster.Transport;

/// <summary>
/// What a node says about itself when a link opens: verbs on Linux fill
/// <see cref="Rdma"/>, NetworkDirect on Windows fills <see cref="Nd"/>.
/// </summary>
public sealed record PeerInfo(
    string Node,
    string Os,
    string Architecture,
    int Stripes,
    RdmaAddress? Rdma,
    NdAddress? Nd = null)
{
    public override string ToString() => $"{Node} ({Os}/{Architecture})";
}

/// <summary>A node's RDMA queue pair address: enough to connect an RC QP to it.</summary>
public sealed record RdmaAddress(
    string Device,
    byte Port,
    byte LinkLayer,
    ushort Lid,
    byte[] Gid,
    byte GidIndex,
    byte Mtu,
    uint QueuePair,
    uint Psn)
{
    public bool IsEthernet => LinkLayer == 2;
}

/// <summary>
/// The opening handshake, little-endian on every platform. The first
/// connection of a link carries a Hello; extra TCP stripes carry a Stripe
/// message naming the session they join.
/// </summary>
internal static class Wire
{
    public const ulong Magic = 0x314B4E4C4C514D41; // "AMQLLNK1"
    public const ushort Version = 1;
    public const byte KindHello = 1;
    public const byte KindStripe = 2;

    public static byte[] EncodeHello(Guid session, PeerInfo me)
    {
        var w = new Writer();
        w.U64(Magic);
        w.U16(Version);
        w.U8(KindHello);
        w.Bytes(session.ToByteArray());
        w.Str(me.Node);
        w.Str(me.Os);
        w.Str(me.Architecture);
        w.U8((byte)me.Stripes);
        if (me.Rdma is { } r)
        {
            w.U8(1);
            w.Str(r.Device);
            w.U8(r.Port);
            w.U8(r.LinkLayer);
            w.U16(r.Lid);
            w.Bytes(r.Gid);
            w.U8(r.GidIndex);
            w.U8(r.Mtu);
            w.U32(r.QueuePair);
            w.U32(r.Psn);
        }
        else
        {
            w.U8(0);
        }
        if (me.Nd is { } nd)
        {
            w.U8(1);
            w.U8((byte)nd.Ip.Length);
            w.Bytes(nd.Ip);
            w.U16(nd.Port);
        }
        else
        {
            w.U8(0);
        }
        return w.ToFramed();
    }

    public static byte[] EncodeStripe(Guid session, int index)
    {
        var w = new Writer();
        w.U64(Magic);
        w.U16(Version);
        w.U8(KindStripe);
        w.Bytes(session.ToByteArray());
        w.U8((byte)index);
        return w.ToFramed();
    }

    /// <summary>Reads one opening message: (kind, session, hello or null, stripe index).</summary>
    public static (byte Kind, Guid Session, PeerInfo? Hello, int Stripe) Decode(byte[] m)
    {
        var r = new Reader(m);
        if (r.U64() != Magic)
        {
            throw new ClusterException("not an AMQL link (bad magic)");
        }
        ushort v = r.U16();
        if (v != Version)
        {
            throw new ClusterException($"link protocol version {v}, expected {Version}");
        }
        byte kind = r.U8();
        var session = new Guid(r.Bytes(16));
        if (kind == KindStripe)
        {
            return (kind, session, null, r.U8());
        }
        string node = r.Str(), os = r.Str(), arch = r.Str();
        int stripes = r.U8();
        RdmaAddress? rdma = null;
        if (r.U8() == 1)
        {
            rdma = new RdmaAddress(r.Str(), r.U8(), r.U8(), r.U16(), r.Bytes(16), r.U8(), r.U8(), r.U32(), r.U32());
        }
        NdAddress? nd = null;
        if (r.U8() == 1)
        {
            nd = new NdAddress(r.Bytes(r.U8()), r.U16());
        }
        return (kind, session, new PeerInfo(node, os, arch, stripes, rdma, nd), 0);
    }

    public static string OsName =>
        OperatingSystem.IsWindows() ? "windows" : OperatingSystem.IsLinux() ? "linux" : RuntimeInformation.OSDescription;

    public static string ArchName => RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant();

    // ---- framing over a stream socket ----

    public static void SendAll(Socket s, ReadOnlySpan<byte> data)
    {
        while (!data.IsEmpty)
        {
            int n = s.Send(data, SocketFlags.None);
            data = data[n..];
        }
    }

    public static void ReceiveAll(Socket s, Span<byte> data)
    {
        while (!data.IsEmpty)
        {
            int n = s.Receive(data, SocketFlags.None);
            if (n == 0)
            {
                throw new ClusterException("peer closed the connection");
            }
            data = data[n..];
        }
    }

    public static async Task SendFramedAsync(Socket s, byte[] framed, CancellationToken ct)
    {
        int sent = 0;
        while (sent < framed.Length)
        {
            sent += await s.SendAsync(framed.AsMemory(sent), SocketFlags.None, ct).ConfigureAwait(false);
        }
    }

    public static async Task<byte[]> ReceiveFramedAsync(Socket s, CancellationToken ct)
    {
        var len = new byte[4];
        await ReceiveExactAsync(s, len, ct).ConfigureAwait(false);
        int n = BinaryPrimitives.ReadInt32LittleEndian(len);
        if (n is < 0 or > 1 << 20)
        {
            throw new ClusterException($"bad handshake length {n}");
        }
        var body = new byte[n];
        await ReceiveExactAsync(s, body, ct).ConfigureAwait(false);
        return body;
    }

    public static async Task ReceiveExactAsync(Socket s, Memory<byte> buffer, CancellationToken ct)
    {
        while (!buffer.IsEmpty)
        {
            int n = await s.ReceiveAsync(buffer, SocketFlags.None, ct).ConfigureAwait(false);
            if (n == 0)
            {
                throw new ClusterException("peer closed the connection during the handshake");
            }
            buffer = buffer[n..];
        }
    }

    public static void Tune(Socket s, int bufferBytes)
    {
        s.NoDelay = true;
        if (bufferBytes <= 0)
        {
            return;
        }
        try
        {
            s.SendBufferSize = bufferBytes;
            s.ReceiveBufferSize = bufferBytes;
        }
        catch (SocketException)
        {
            // Capped by the OS (net.core.wmem_max); the default still works.
        }
    }

    private sealed class Writer
    {
        private readonly MemoryStream _m = new();
        public void U8(byte v) => _m.WriteByte(v);
        public void U16(ushort v) { Span<byte> b = stackalloc byte[2]; BinaryPrimitives.WriteUInt16LittleEndian(b, v); _m.Write(b); }
        public void U32(uint v) { Span<byte> b = stackalloc byte[4]; BinaryPrimitives.WriteUInt32LittleEndian(b, v); _m.Write(b); }
        public void U64(ulong v) { Span<byte> b = stackalloc byte[8]; BinaryPrimitives.WriteUInt64LittleEndian(b, v); _m.Write(b); }
        public void Bytes(byte[] v) => _m.Write(v);
        public void Str(string s)
        {
            byte[] b = Encoding.UTF8.GetBytes(s);
            if (b.Length > 255)
            {
                Array.Resize(ref b, 255);
            }
            U8((byte)b.Length);
            _m.Write(b);
        }

        public byte[] ToFramed()
        {
            byte[] body = _m.ToArray();
            var f = new byte[4 + body.Length];
            BinaryPrimitives.WriteInt32LittleEndian(f, body.Length);
            body.CopyTo(f, 4);
            return f;
        }
    }

    private sealed class Reader(byte[] m)
    {
        private int _p;
        public byte U8() => m[_p++];
        public ushort U16() { var v = BinaryPrimitives.ReadUInt16LittleEndian(m.AsSpan(_p)); _p += 2; return v; }
        public uint U32() { var v = BinaryPrimitives.ReadUInt32LittleEndian(m.AsSpan(_p)); _p += 4; return v; }
        public ulong U64() { var v = BinaryPrimitives.ReadUInt64LittleEndian(m.AsSpan(_p)); _p += 8; return v; }
        public byte[] Bytes(int n) { var v = m.AsSpan(_p, n).ToArray(); _p += n; return v; }
        public string Str() { int n = U8(); var s = Encoding.UTF8.GetString(m, _p, n); _p += n; return s; }
    }
}

/// <summary>
/// Length-prefixed control messages over the link's first TCP connection,
/// with a reader thread. Both transports use it: RDMA moves the bulk bytes,
/// this carries the small ordered messages (region adverts, clear-to-send,
/// TCP write acknowledgements).
/// </summary>
internal sealed class ControlChannel : IDisposable
{
    public const byte TypeControl = 1;
    public const byte TypeAck = 2;

    private readonly Socket _socket;
    private readonly object _sendLock = new();
    private readonly Action<byte, ReadOnlySpan<byte>> _onMessage;
    private readonly Action<Exception> _onFault;
    private readonly Thread _reader;
    private volatile bool _closing;

    public ControlChannel(Socket socket, string name, Action<byte, ReadOnlySpan<byte>> onMessage, Action<Exception> onFault)
    {
        _socket = socket;
        _onMessage = onMessage;
        _onFault = onFault;
        _reader = new Thread(ReadLoop) { IsBackground = true, Name = name };
    }

    public void Start() => _reader.Start();

    public void Send(byte type, ReadOnlySpan<byte> payload)
    {
        Span<byte> head = stackalloc byte[5];
        head[0] = type;
        BinaryPrimitives.WriteInt32LittleEndian(head[1..], payload.Length);
        lock (_sendLock)
        {
            Wire.SendAll(_socket, head);
            Wire.SendAll(_socket, payload);
        }
    }

    private void ReadLoop()
    {
        var head = new byte[5];
        var body = new byte[256];
        try
        {
            while (true)
            {
                Wire.ReceiveAll(_socket, head);
                int n = BinaryPrimitives.ReadInt32LittleEndian(head.AsSpan(1));
                if (n > body.Length)
                {
                    body = new byte[Math.Max(n, body.Length * 2)];
                }
                Wire.ReceiveAll(_socket, body.AsSpan(0, n));
                _onMessage(head[0], body.AsSpan(0, n));
            }
        }
        catch (Exception e)
        {
            if (!_closing)
            {
                _onFault(e);
            }
        }
    }

    public void Dispose()
    {
        _closing = true;
        try
        {
            _socket.Shutdown(SocketShutdown.Both);
        }
        catch (SocketException)
        {
        }
        catch (ObjectDisposedException)
        {
        }
        _socket.Dispose();
    }
}
