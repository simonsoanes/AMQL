using System.Buffers.Binary;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using Amql.Cluster.Memory;
using Amql.Cluster.Transport;

namespace Amql.Train;

/// <summary>What a remote store holds for a part: its values, all zeros (state never stepped), or nothing yet (Rowan's
/// row norms before the weight's first step).</summary>
public enum RemotePartStatus : byte
{
    Values = 0,
    Zero = 1,
    Unmade = 2,
}

/// <summary>
/// The network tier of a stream: the head node's store, which a worker reads every part from (it reads no weight from
/// its own copy of the container, and needs none) and writes every changed part back to. Checksummed both ways.
/// </summary>
public interface IStreamRemote : IDisposable
{
    /// <summary>Reads a part into <paramref name="into"/> (its whole length).</summary>
    RemotePartStatus Read(string key, StreamPart part, Span<float> into);

    /// <summary>Writes a part's new contents to the head's canonical store.</summary>
    void Write(string key, StreamPart part, ReadOnlySpan<float> values);

    /// <summary>The head's store, as written so far, kept as checkpoint <paramref name="name"/> of <paramref name="step"/>.</summary>
    void Checkpoint(string name, int step);

    /// <summary>The head's store back to checkpoint <paramref name="name"/>; returns its step.</summary>
    int Restore(string name);

    /// <summary>Only the named checkpoints are kept; the head deletes the rest of its files.</summary>
    void Collect(IReadOnlyList<string> kept);

    /// <summary>Bytes received from and sent to the head.</summary>
    (long Received, long Sent) Bytes { get; }
}

/// <summary>
/// The wire protocol of the network tier, over an <see cref="Amql.Cluster.Transport.Link"/> (RDMA where both ends have
/// it, TCP otherwise). Every message goes through one registered staging buffer per end: a request is a header (an op,
/// the part, the payload's length and checksum, the key) and then the payload in staging-sized pieces; the answer the
/// same. The link is authenticated with the cluster key (an HMAC of a nonce the head sends).
/// </summary>
internal static class StreamWire
{
    public const int Staging = 16 << 20;
    public const int HeaderBytes = 32;

    public enum Op : byte
    {
        Read = 1,
        Write = 2,
        Checkpoint = 3,
        Restore = 4,
        Collect = 5,
        Ok = 100,
        Fail = 101,
    }

    public static async Task<long> SendAsync(Link link, LocalRegion region, NativeBuffer buffer, Op op, byte part, byte status, string text,
        ReadOnlyMemory<byte> payload, long number = 0)
    {
        var key = Encoding.UTF8.GetBytes(text);
        if (HeaderBytes + key.Length > Staging)
        {
            throw new InvalidOperationException("a stream message's name is too long");
        }
        ulong sum = Checksum.Of(payload.Span);
        unsafe
        {
            var head = new Span<byte>((void*)buffer.Pointer, HeaderBytes + key.Length);
            head.Clear();
            head[0] = (byte)op;
            head[1] = part;
            head[2] = status;
            BinaryPrimitives.WriteUInt16LittleEndian(head[4..], (ushort)key.Length);
            BinaryPrimitives.WriteInt64LittleEndian(head[8..], payload.Length);
            BinaryPrimitives.WriteUInt64LittleEndian(head[16..], sum);
            BinaryPrimitives.WriteInt64LittleEndian(head[24..], number);
            key.CopyTo(head[HeaderBytes..]);
        }
        await link.SendAsync(region, 0, HeaderBytes + key.Length).ConfigureAwait(false);
        for (long at = 0; at < payload.Length; at += Staging)
        {
            int n = (int)Math.Min(Staging, payload.Length - at);
            unsafe
            {
                payload.Span.Slice((int)at, n).CopyTo(new Span<byte>((void*)buffer.Pointer, n));
            }
            await link.SendAsync(region, 0, n).ConfigureAwait(false);
        }
        return HeaderBytes + key.Length + payload.Length;
    }

    public sealed record Message(Op Op, byte Part, byte Status, string Text, byte[] Payload, long Number);

    public static async Task<Message> ReceiveAsync(Link link, LocalRegion region, NativeBuffer buffer)
    {
        long got = await link.ReceiveAsync(region, 0, Staging).ConfigureAwait(false);
        if (got < HeaderBytes)
        {
            throw new InvalidDataException("a stream message shorter than its header");
        }
        Op op;
        byte part, status;
        int keyLength;
        long length, number;
        ulong sum;
        string text;
        unsafe
        {
            var head = new ReadOnlySpan<byte>((void*)buffer.Pointer, (int)got);
            (op, part, status) = ((Op)head[0], head[1], head[2]);
            keyLength = BinaryPrimitives.ReadUInt16LittleEndian(head[4..]);
            length = BinaryPrimitives.ReadInt64LittleEndian(head[8..]);
            sum = BinaryPrimitives.ReadUInt64LittleEndian(head[16..]);
            number = BinaryPrimitives.ReadInt64LittleEndian(head[24..]);
            text = Encoding.UTF8.GetString(head.Slice(HeaderBytes, keyLength));
        }
        var payload = new byte[length];
        for (long at = 0; at < length;)
        {
            long n = await link.ReceiveAsync(region, 0, Staging).ConfigureAwait(false);
            unsafe
            {
                new ReadOnlySpan<byte>((void*)buffer.Pointer, (int)n).CopyTo(payload.AsSpan((int)at));
            }
            at += n;
        }
        if (Checksum.Of(payload) != sum)
        {
            throw new InvalidDataException($"a stream message ({op} {text}) failed its checksum");
        }
        return new Message(op, part, status, text, payload, number);
    }

    public static byte[] Proof(byte[] key, ReadOnlySpan<byte> nonce) => HMACSHA256.HashData(key, nonce);
}

/// <summary>A worker's end of the network tier: one link to the head, one request at a time.</summary>
public sealed class StreamRemoteClient : IStreamRemote
{
    private readonly Link _link;
    private readonly NativeBuffer _buffer;
    private readonly LocalRegion _region;
    private readonly object _gate = new();
    private long _received, _sent;

    private StreamRemoteClient(Link link)
    {
        _link = link;
        _buffer = NativeBuffer.AllocateHost(StreamWire.Staging);
        _region = link.Register(_buffer);
    }

    /// <summary>Connects to a head's store and proves the cluster key.</summary>
    public static StreamRemoteClient Connect(EndPoint head, byte[] clusterKey, LinkOptions? options = null)
    {
        var link = LinkFactory.ConnectAsync(head, options).GetAwaiter().GetResult();
        var client = new StreamRemoteClient(link);
        var nonce = StreamWire.ReceiveAsync(link, client._region, client._buffer).GetAwaiter().GetResult();
        StreamWire.SendAsync(link, client._region, client._buffer, StreamWire.Op.Ok, 0, 0, "", StreamWire.Proof(clusterKey, nonce.Payload))
            .GetAwaiter().GetResult();
        var answer = StreamWire.ReceiveAsync(link, client._region, client._buffer).GetAwaiter().GetResult();
        if (answer.Op != StreamWire.Op.Ok)
        {
            client.Dispose();
            throw new UnauthorizedAccessException($"the head refused the cluster key: {answer.Text}");
        }
        return client;
    }

    public (long Received, long Sent) Bytes => (Interlocked.Read(ref _received), Interlocked.Read(ref _sent));

    private StreamWire.Message Call(StreamWire.Op op, byte part, string text, ReadOnlyMemory<byte> payload, long number = 0)
    {
        lock (_gate)
        {
            _sent += StreamWire.SendAsync(_link, _region, _buffer, op, part, 0, text, payload, number).GetAwaiter().GetResult();
            var answer = StreamWire.ReceiveAsync(_link, _region, _buffer).GetAwaiter().GetResult();
            _received += StreamWire.HeaderBytes + answer.Payload.Length;
            if (answer.Op == StreamWire.Op.Fail)
            {
                throw new InvalidOperationException($"the head: {answer.Text}");
            }
            return answer;
        }
    }

    public RemotePartStatus Read(string key, StreamPart part, Span<float> into)
    {
        var answer = Call(StreamWire.Op.Read, (byte)part, key, ReadOnlyMemory<byte>.Empty);
        var status = (RemotePartStatus)answer.Status;
        if (status == RemotePartStatus.Values)
        {
            if (answer.Payload.Length != into.Length * 4L)
            {
                throw new InvalidDataException($"the head sent {answer.Payload.Length} B for '{key}' {part}, {into.Length * 4L} expected");
            }
            System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(answer.Payload).CopyTo(into);
        }
        else
        {
            into.Clear();
        }
        return status;
    }

    public void Write(string key, StreamPart part, ReadOnlySpan<float> values) =>
        Call(StreamWire.Op.Write, (byte)part, key, System.Runtime.InteropServices.MemoryMarshal.AsBytes(values).ToArray());

    public void Checkpoint(string name, int step) => Call(StreamWire.Op.Checkpoint, 0, name, ReadOnlyMemory<byte>.Empty, step);

    public int Restore(string name) => (int)Call(StreamWire.Op.Restore, 0, name, ReadOnlyMemory<byte>.Empty).Number;

    public void Collect(IReadOnlyList<string> kept) => Call(StreamWire.Op.Collect, 0, string.Join('\n', kept), ReadOnlyMemory<byte>.Empty);

    public void Dispose()
    {
        _link.Unregister(_region);
        _link.DisposeAsync().AsTask().GetAwaiter().GetResult();
        _buffer.Dispose();
    }
}

/// <summary>
/// The head's end of the network tier: its stream (built from the container, as a local streamed run builds one, but
/// computing nothing) is the canonical store; workers read parts from it and write changed parts to it, and its
/// checkpoints are the run's. Several workers (data-parallel replicas) may connect; their requests are served one at
/// a time.
/// </summary>
public sealed class StreamStoreServer : IAsyncDisposable
{
    private readonly ParameterStream _store;
    private readonly string _checkpoints;
    private readonly byte[] _key;
    private readonly LinkListener _listener;
    private readonly CancellationTokenSource _stop = new();
    private readonly List<Task> _sessions = new();
    private readonly Task _accept;
    private readonly object _gate = new();

    public StreamStoreServer(ParameterStream store, string checkpointRoot, byte[] clusterKey, IPEndPoint listen, LinkOptions? options = null)
    {
        _store = store;
        _checkpoints = checkpointRoot;
        _key = clusterKey;
        Directory.CreateDirectory(checkpointRoot);
        _listener = LinkListener.Start(listen, options);
        _accept = Task.Run(AcceptLoop);
    }

    public EndPoint LocalEndPoint => _listener.LocalEndPoint;

    /// <summary>The first failure of a session (a refused key, a broken link), for the head to report.</summary>
    public Exception? Fault { get; private set; }

    private async Task AcceptLoop()
    {
        while (!_stop.IsCancellationRequested)
        {
            Link link;
            try
            {
                link = await _listener.AcceptAsync(_stop.Token).ConfigureAwait(false);
            }
            catch (Exception) when (_stop.IsCancellationRequested)
            {
                return;
            }
            lock (_sessions)
            {
                _sessions.Add(Task.Run(() => Serve(link)));
            }
        }
    }

    private async Task Serve(Link link)
    {
        using var buffer = NativeBuffer.AllocateHost(StreamWire.Staging);
        var region = link.Register(buffer);
        try
        {
            var nonce = RandomNumberGenerator.GetBytes(32);
            await StreamWire.SendAsync(link, region, buffer, StreamWire.Op.Ok, 0, 0, "", nonce).ConfigureAwait(false);
            var proof = await StreamWire.ReceiveAsync(link, region, buffer).ConfigureAwait(false);
            if (!CryptographicOperations.FixedTimeEquals(proof.Payload, StreamWire.Proof(_key, nonce)))
            {
                await StreamWire.SendAsync(link, region, buffer, StreamWire.Op.Fail, 0, 0, "wrong cluster key", ReadOnlyMemory<byte>.Empty).ConfigureAwait(false);
                return;
            }
            await StreamWire.SendAsync(link, region, buffer, StreamWire.Op.Ok, 0, 0, "", ReadOnlyMemory<byte>.Empty).ConfigureAwait(false);
            while (!_stop.IsCancellationRequested)
            {
                var m = await StreamWire.ReceiveAsync(link, region, buffer).ConfigureAwait(false);
                StreamWire.Op op = StreamWire.Op.Ok;
                byte status = 0;
                byte[] payload = [];
                long number = 0;
                string text = "";
                try
                {
                    lock (_gate)
                    {
                        switch (m.Op)
                        {
                            case StreamWire.Op.Read:
                                (status, payload) = _store.ServeRead(m.Text, (StreamPart)m.Part);
                                break;
                            case StreamWire.Op.Write:
                                _store.ServeWrite(m.Text, (StreamPart)m.Part, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(m.Payload));
                                break;
                            case StreamWire.Op.Checkpoint:
                            {
                                string dir = Path.Combine(_checkpoints, m.Text);
                                Directory.CreateDirectory(dir);
                                _store.ServeStep((int)m.Number);
                                _store.Checkpoint(dir, m.Text);
                                // The head's run directory reads as a run's: train export / status find this checkpoint.
                                string run = Path.GetDirectoryName(_checkpoints)!;
                                File.WriteAllText(Path.Combine(run, Trainer.LatestFile),
                                    System.Text.Json.JsonSerializer.Serialize(new { checkpoint = Path.Combine(Trainer.CheckpointDir, m.Text), step = m.Number }));
                                break;
                            }
                            case StreamWire.Op.Restore:
                            {
                                string dir = Path.Combine(_checkpoints, m.Text);
                                int step = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(Path.Combine(dir, ParameterStream.ManifestFile)))!["step"]!
                                    .GetValue<int>();
                                _store.Restore(dir, step, KeptHere());
                                number = step;
                                break;
                            }
                            case StreamWire.Op.Collect:
                            {
                                var kept = m.Text.Split('\n', StringSplitOptions.RemoveEmptyEntries).ToHashSet(StringComparer.Ordinal);
                                foreach (var d in Directory.GetDirectories(_checkpoints).Where(d => !kept.Contains(Path.GetFileName(d))))
                                {
                                    Directory.Delete(d, recursive: true);
                                }
                                _store.Collect(kept);
                                break;
                            }
                            default:
                                throw new InvalidDataException($"unknown request {m.Op}");
                        }
                    }
                }
                catch (Exception e) when (e is not OperationCanceledException)
                {
                    (op, text, payload) = (StreamWire.Op.Fail, e.Message, []);
                }
                await StreamWire.SendAsync(link, region, buffer, op, 0, status, text, payload, number).ConfigureAwait(false);
            }
        }
        catch (Exception e) when (!_stop.IsCancellationRequested)
        {
            // A worker that goes away ends its session; anything else is kept for the head to see.
            if (link.Fault is null)
            {
                Fault ??= e;
            }
        }
        catch (Exception)
        {
        }
        finally
        {
            link.Unregister(region);
            await link.DisposeAsync().ConfigureAwait(false);
        }
    }

    private IReadOnlyList<string> KeptHere() =>
        Directory.Exists(_checkpoints) ? Directory.GetDirectories(_checkpoints).Select(Path.GetFileName).ToList()! : [];

    public async ValueTask DisposeAsync()
    {
        _stop.Cancel();
        await _listener.DisposeAsync().ConfigureAwait(false);
        try
        {
            await _accept.ConfigureAwait(false);
        }
        catch (Exception)
        {
        }
        Task[] sessions;
        lock (_sessions)
        {
            sessions = _sessions.ToArray();
        }
        await Task.WhenAny(Task.WhenAll(sessions), Task.Delay(5000)).ConfigureAwait(false);
    }
}
