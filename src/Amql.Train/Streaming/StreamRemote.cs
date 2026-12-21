using System.Buffers.Binary;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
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
/// its own copy of the container, and needs none) and writes every changed part back to.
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

    /// <summary>Of this run's checkpoints, only the named are kept; the head deletes the rest (never another run's).</summary>
    void Collect(IReadOnlyList<string> kept);

    /// <summary>Bytes received from and sent to the head.</summary>
    (long Received, long Sent) Bytes { get; }
}

/// <summary>
/// The wire protocol of the network tier, over an <see cref="Amql.Cluster.Transport.Link"/> (RDMA where both ends have
/// it, TCP otherwise). Every message goes through one registered staging buffer per end: a header (an op, the part,
/// the payload's length, a number, the name, a MAC) and then the payload in staging-sized pieces.
///
/// <para>The handshake proves the cluster key both ways: the head sends a nonce, the worker its own nonce and an HMAC
/// of both, the head its HMAC of both the other way round. Every later message carries an HMAC-SHA256 (keyed by a
/// session key derived from both nonces, over a per-direction sequence number, the header and the payload), so a
/// message altered, replayed or reordered on the wire is refused. Before the handshake ends a message may be at most
/// <see cref="PreAuthBytes"/>.</para>
/// </summary>
internal static class StreamWire
{
    public const int Staging = 16 << 20;
    public const int HeaderBytes = 48;
    public const int PreAuthBytes = 4096;
    private const int MacBytes = 16;

    public enum Op : byte
    {
        Hello = 1,
        Read = 2,
        Write = 3,
        Checkpoint = 4,
        Restore = 5,
        Collect = 6,
        Bye = 7,
        Ok = 100,
        Fail = 101,
    }

    /// <summary>One end's state: its staging buffer, and the session key and sequence numbers once authenticated.</summary>
    public sealed class End(Link link, NativeBuffer buffer, LocalRegion region)
    {
        public Link Link { get; } = link;
        public NativeBuffer Buffer { get; } = buffer;
        public LocalRegion Region { get; } = region;
        public byte[] Key { get; set; } = new byte[32];   // before the handshake: a known key (a checksum, not a proof)
        public bool Authenticated { get; set; }
        public ulong SendSeq;
        public ulong ReceiveSeq;
    }

    private static byte[] Mac(byte[] key, ulong seq, ReadOnlySpan<byte> header, ReadOnlySpan<byte> name, ReadOnlySpan<byte> payload)
    {
        using var h = IncrementalHash.CreateHMAC(HashAlgorithmName.SHA256, key);
        Span<byte> s = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(s, seq);
        h.AppendData(s);
        h.AppendData(header);
        h.AppendData(name);
        for (int at = 0; at < payload.Length; at += 1 << 30)
        {
            h.AppendData(payload.Slice(at, Math.Min(1 << 30, payload.Length - at)));
        }
        return h.GetHashAndReset()[..MacBytes];
    }

    public static async Task<long> SendAsync(End end, Op op, byte part, byte status, string text, ReadOnlyMemory<byte> payload, long number = 0)
    {
        var name = Encoding.UTF8.GetBytes(text);
        if (HeaderBytes + name.Length > Staging)
        {
            throw new InvalidOperationException("a stream message's name is too long");
        }
        var head = new byte[HeaderBytes];
        head[0] = (byte)op;
        head[1] = part;
        head[2] = status;
        BinaryPrimitives.WriteUInt16LittleEndian(head.AsSpan(4), (ushort)name.Length);
        BinaryPrimitives.WriteInt64LittleEndian(head.AsSpan(8), payload.Length);
        BinaryPrimitives.WriteInt64LittleEndian(head.AsSpan(16), number);
        var mac = Mac(end.Key, end.SendSeq++, head.AsSpan(0, HeaderBytes - MacBytes), name, payload.Span);
        mac.CopyTo(head.AsSpan(HeaderBytes - MacBytes));
        unsafe
        {
            var staging = new Span<byte>((void*)end.Buffer.Pointer, HeaderBytes + name.Length);
            head.CopyTo(staging);
            name.CopyTo(staging[HeaderBytes..]);
        }
        await end.Link.SendAsync(end.Region, 0, HeaderBytes + name.Length).ConfigureAwait(false);
        for (long at = 0; at < payload.Length; at += Staging)
        {
            int n = (int)Math.Min(Staging, payload.Length - at);
            unsafe
            {
                payload.Span.Slice((int)at, n).CopyTo(new Span<byte>((void*)end.Buffer.Pointer, n));
            }
            await end.Link.SendAsync(end.Region, 0, n).ConfigureAwait(false);
        }
        return HeaderBytes + name.Length + payload.Length;
    }

    public sealed record Message(Op Op, byte Part, byte Status, string Text, byte[] Payload, long Number);

    public static async Task<Message> ReceiveAsync(End end)
    {
        long got = await end.Link.ReceiveAsync(end.Region, 0, end.Authenticated ? Staging : PreAuthBytes).ConfigureAwait(false);
        if (got < HeaderBytes)
        {
            throw new InvalidDataException("a stream message shorter than its header");
        }
        byte[] head;
        byte[] name;
        unsafe
        {
            var staging = new ReadOnlySpan<byte>((void*)end.Buffer.Pointer, (int)got);
            head = staging[..HeaderBytes].ToArray();
            int nameLength = BinaryPrimitives.ReadUInt16LittleEndian(head.AsSpan(4));
            if (HeaderBytes + nameLength > got)
            {
                throw new InvalidDataException("a stream message's name runs past it");
            }
            name = staging.Slice(HeaderBytes, nameLength).ToArray();
        }
        long length = BinaryPrimitives.ReadInt64LittleEndian(head.AsSpan(8));
        long limit = end.Authenticated ? int.MaxValue : PreAuthBytes;
        if (length < 0 || length > limit)
        {
            throw new InvalidDataException($"a stream message of {length:N0} B (at most {limit:N0} here)");
        }
        var payload = new byte[length];
        for (long at = 0; at < length;)
        {
            long n = await end.Link.ReceiveAsync(end.Region, 0, end.Authenticated ? Staging : PreAuthBytes).ConfigureAwait(false);
            if (n <= 0 || at + n > length)
            {
                throw new InvalidDataException("a stream message's payload does not match its length");
            }
            unsafe
            {
                new ReadOnlySpan<byte>((void*)end.Buffer.Pointer, (int)n).CopyTo(payload.AsSpan((int)at));
            }
            at += n;
        }
        var mac = Mac(end.Key, end.ReceiveSeq++, head.AsSpan(0, HeaderBytes - MacBytes), name, payload);
        if (!CryptographicOperations.FixedTimeEquals(mac, head.AsSpan(HeaderBytes - MacBytes, MacBytes)))
        {
            throw new InvalidDataException("a stream message failed its MAC (altered, replayed, or the wrong key)");
        }
        return new Message((Op)head[0], head[1], head[2], Encoding.UTF8.GetString(name), payload,
            BinaryPrimitives.ReadInt64LittleEndian(head.AsSpan(16)));
    }

    public static byte[] Proof(byte[] key, string role, ReadOnlySpan<byte> first, ReadOnlySpan<byte> second)
    {
        using var h = IncrementalHash.CreateHMAC(HashAlgorithmName.SHA256, key);
        h.AppendData(Encoding.ASCII.GetBytes(role));
        h.AppendData(first);
        h.AppendData(second);
        return h.GetHashAndReset();
    }

    /// <summary>Both ends start counting again from zero under the session key.</summary>
    public static void Authenticate(End end, byte[] clusterKey, ReadOnlySpan<byte> headNonce, ReadOnlySpan<byte> workerNonce)
    {
        end.Key = Proof(clusterKey, "amql-stream-session", headNonce, workerNonce);
        end.SendSeq = 0;
        end.ReceiveSeq = 0;
        end.Authenticated = true;
    }
}

/// <summary>A worker's end of the network tier: one link to the head, one request at a time.</summary>
public sealed class StreamRemoteClient : IStreamRemote
{
    private readonly StreamWire.End _end;
    private readonly object _gate = new();
    private long _received, _sent;

    private StreamRemoteClient(Link link)
    {
        var buffer = NativeBuffer.AllocateHost(StreamWire.Staging);
        _end = new StreamWire.End(link, buffer, link.Register(buffer));
    }

    /// <summary>
    /// Connects to a head's store as run <paramref name="runId"/>: <paramref name="fresh"/> for a run that starts now
    /// (the head takes it only if its store is fresh), otherwise a run the head already holds. Proves the cluster key
    /// and checks the head's proof; the head refuses a second worker while one holds the store.
    /// </summary>
    public static StreamRemoteClient Connect(EndPoint head, byte[] clusterKey, string runId, bool fresh, LinkOptions? options = null)
    {
        var link = LinkFactory.ConnectAsync(head, options).GetAwaiter().GetResult();
        var client = new StreamRemoteClient(link);
        try
        {
            var e = client._end;
            var hello = StreamWire.ReceiveAsync(e).GetAwaiter().GetResult();
            var headNonce = hello.Payload;
            if (hello.Op != StreamWire.Op.Hello || headNonce.Length != 32)
            {
                throw new InvalidDataException("the head did not open with its nonce");
            }
            var workerNonce = RandomNumberGenerator.GetBytes(32);
            var proof = StreamWire.Proof(clusterKey, "amql-stream-worker", headNonce, workerNonce);
            StreamWire.SendAsync(e, StreamWire.Op.Hello, 0, 0, runId, workerNonce.Concat(proof).ToArray(), fresh ? 1 : 0).GetAwaiter().GetResult();
            var answer = StreamWire.ReceiveAsync(e).GetAwaiter().GetResult();
            if (answer.Op != StreamWire.Op.Ok)
            {
                throw new UnauthorizedAccessException($"the head refused this worker: {answer.Text}");
            }
            if (!CryptographicOperations.FixedTimeEquals(answer.Payload, StreamWire.Proof(clusterKey, "amql-stream-head", workerNonce, headNonce)))
            {
                throw new UnauthorizedAccessException("the head did not prove the cluster key");
            }
            StreamWire.Authenticate(e, clusterKey, headNonce, workerNonce);
            return client;
        }
        catch
        {
            client.Dispose();
            throw;
        }
    }

    public (long Received, long Sent) Bytes => (Interlocked.Read(ref _received), Interlocked.Read(ref _sent));

    private StreamWire.Message Call(StreamWire.Op op, byte part, string text, ReadOnlyMemory<byte> payload, long number = 0)
    {
        lock (_gate)
        {
            _sent += StreamWire.SendAsync(_end, op, part, 0, text, payload, number).GetAwaiter().GetResult();
            var answer = StreamWire.ReceiveAsync(_end).GetAwaiter().GetResult();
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
        if (_end.Authenticated)
        {
            try
            {
                // The lease handed back before the link goes, so a worker that follows at once is admitted.
                Call(StreamWire.Op.Bye, 0, "", ReadOnlyMemory<byte>.Empty);
            }
            catch (Exception)
            {
            }
        }
        _end.Link.Unregister(_end.Region);
        _end.Link.DisposeAsync().AsTask().GetAwaiter().GetResult();
        _end.Buffer.Dispose();
    }
}

/// <summary>
/// The head's end of the network tier: its stream (built from the container, as a local streamed run builds one, but
/// computing nothing) is the canonical store; a worker reads parts from it and writes changed parts to it, and its
/// checkpoints are the run's.
///
/// <para>The store belongs to one run (<c>stream-run.json</c> beside the checkpoints): a fresh run is taken only by a
/// fresh store, a resumed run only by the store of the same run. One worker holds the store at a time (its session is
/// the lease; a second is refused until the first has gone). A checkpoint is written to <c>NAME.partial</c> and
/// renamed; one left torn by a crash is reported and removed at start.</para>
/// </summary>
public sealed class StreamStoreServer : IAsyncDisposable
{
    public const string RunFile = "stream-run.json";

    private readonly ParameterStream _store;
    private readonly string _checkpoints;
    private readonly string _runDir;
    private readonly byte[] _key;
    private readonly LinkListener _listener;
    private readonly CancellationTokenSource _stop = new();
    private readonly List<Task> _sessions = new();
    private readonly Task _accept;
    private readonly object _gate = new();
    private readonly Action<string>? _note;
    private string? _runId;
    private object? _lease;

    public StreamStoreServer(ParameterStream store, string checkpointRoot, byte[] clusterKey, IPEndPoint listen, LinkOptions? options = null,
        Action<string>? note = null)
    {
        _store = store;
        _checkpoints = Path.GetFullPath(checkpointRoot);
        _runDir = Path.GetDirectoryName(_checkpoints.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar))!;
        _key = clusterKey;
        _note = note;
        Directory.CreateDirectory(_checkpoints);
        foreach (var torn in Directory.GetDirectories(_checkpoints, "*.partial"))
        {
            _note?.Invoke($"removed a checkpoint left torn by a crash: {torn}");
            Directory.Delete(torn, recursive: true);
        }
        string runFile = Path.Combine(_runDir, RunFile);
        _runId = File.Exists(runFile) ? JsonNode.Parse(File.ReadAllText(runFile))?["run"]?.GetValue<string>() : null;
        _listener = LinkListener.Start(listen, options);
        _accept = Task.Run(AcceptLoop);
    }

    public EndPoint LocalEndPoint => _listener.LocalEndPoint;

    /// <summary>The run this store belongs to (null until a worker starts one).</summary>
    public string? RunId => _runId;

    /// <summary>The first failure of a session (a broken link, a bad message), for the head to report.</summary>
    public Exception? Fault { get; private set; }

    /// <summary>A store nothing has been written to: no run has claimed it and it keeps no checkpoint or changed part.</summary>
    private bool Fresh => _runId is null && !Directory.EnumerateDirectories(_checkpoints).Any() && _store.DiskBytes == 0;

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

    /// <summary>Whether a worker may take the store as <paramref name="runId"/>; null when it may, else why not.</summary>
    private string? Admit(string runId, bool fresh, object session)
    {
        lock (_gate)
        {
            if (_lease is not null)
            {
                return "another worker holds this store; one worker writes a store at a time";
            }
            if (string.IsNullOrWhiteSpace(runId) || runId.Length > 128)
            {
                return "a worker must name its run";
            }
            if (fresh)
            {
                if (!Fresh)
                {
                    return $"this store already holds run {_runId ?? "(unnamed)"}; a new run needs a fresh store (serve-stream --reset)";
                }
                _runId = runId;
                File.WriteAllText(Path.Combine(_runDir, RunFile), new JsonObject { ["run"] = runId }.ToJsonString());
            }
            else if (_runId != runId)
            {
                return $"this store holds run {_runId ?? "(none)"}, not {runId}";
            }
            _lease = session;
            return null;
        }
    }

    private async Task Serve(Link link)
    {
        using var buffer = NativeBuffer.AllocateHost(StreamWire.Staging);
        var end = new StreamWire.End(link, buffer, link.Register(buffer));
        var session = new object();
        try
        {
            var headNonce = RandomNumberGenerator.GetBytes(32);
            await StreamWire.SendAsync(end, StreamWire.Op.Hello, 0, 0, "", headNonce).ConfigureAwait(false);
            var hello = await StreamWire.ReceiveAsync(end).ConfigureAwait(false);
            if (hello.Op != StreamWire.Op.Hello || hello.Payload.Length != 64 ||
                !CryptographicOperations.FixedTimeEquals(hello.Payload.AsSpan(32),
                    StreamWire.Proof(_key, "amql-stream-worker", headNonce, hello.Payload.AsSpan(0, 32))))
            {
                await StreamWire.SendAsync(end, StreamWire.Op.Fail, 0, 0, "wrong cluster key", ReadOnlyMemory<byte>.Empty).ConfigureAwait(false);
                return;
            }
            var workerNonce = hello.Payload[..32];
            if (Admit(hello.Text, hello.Number == 1, session) is { } refusal)
            {
                await StreamWire.SendAsync(end, StreamWire.Op.Fail, 0, 0, refusal, ReadOnlyMemory<byte>.Empty).ConfigureAwait(false);
                return;
            }
            await StreamWire.SendAsync(end, StreamWire.Op.Ok, 0, 0, "", StreamWire.Proof(_key, "amql-stream-head", workerNonce, headNonce))
                .ConfigureAwait(false);
            StreamWire.Authenticate(end, _key, headNonce, workerNonce);
            while (!_stop.IsCancellationRequested)
            {
                var m = await StreamWire.ReceiveAsync(end).ConfigureAwait(false);
                if (m.Op == StreamWire.Op.Bye)
                {
                    lock (_gate)
                    {
                        if (ReferenceEquals(_lease, session))
                        {
                            _lease = null;
                        }
                    }
                    await StreamWire.SendAsync(end, StreamWire.Op.Ok, 0, 0, "", ReadOnlyMemory<byte>.Empty).ConfigureAwait(false);
                    return;
                }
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
                                Checkpoint(CheckName(m.Text), (int)m.Number);
                                break;
                            case StreamWire.Op.Restore:
                                number = Restore(CheckName(m.Text));
                                break;
                            case StreamWire.Op.Collect:
                                Collect(m.Text.Split('\n', StringSplitOptions.RemoveEmptyEntries).ToHashSet(StringComparer.Ordinal));
                                break;
                            default:
                                throw new InvalidDataException($"unknown request {m.Op}");
                        }
                    }
                }
                catch (Exception e) when (e is not OperationCanceledException)
                {
                    (op, text, payload) = (StreamWire.Op.Fail, e.Message, []);
                }
                await StreamWire.SendAsync(end, op, 0, status, text, payload, number).ConfigureAwait(false);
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
            lock (_gate)
            {
                if (ReferenceEquals(_lease, session))
                {
                    _lease = null;
                }
            }
            link.Unregister(end.Region);
            await link.DisposeAsync().ConfigureAwait(false);
        }
    }

    private static string CheckName(string name) =>
        name.Length is > 0 and < 128 && name.All(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '_') ? name
            : throw new InvalidDataException($"'{name}' is not a checkpoint name");

    /// <summary>The store kept as a checkpoint: written to NAME.partial, renamed into place, then latest.json moved in.</summary>
    private void Checkpoint(string name, int step)
    {
        string final = Path.Combine(_checkpoints, name), partial = final + ".partial";
        if (Directory.Exists(partial))
        {
            Directory.Delete(partial, recursive: true);
        }
        Directory.CreateDirectory(partial);
        _store.ServeStep(step);
        _store.Checkpoint(partial, name);
        File.WriteAllText(Path.Combine(partial, RunFile), new JsonObject { ["run"] = _runId }.ToJsonString());
        if (Directory.Exists(final))
        {
            Directory.Delete(final, recursive: true);
        }
        Directory.Move(partial, final);
        // The head's run directory reads as a run's: train export / status find this checkpoint.
        string tmp = Path.Combine(_runDir, Trainer.LatestFile + ".tmp");
        File.WriteAllText(tmp, System.Text.Json.JsonSerializer.Serialize(new { checkpoint = Path.Combine(Trainer.CheckpointDir, name), step }));
        File.Move(tmp, Path.Combine(_runDir, Trainer.LatestFile), overwrite: true);
    }

    private int Restore(string name)
    {
        string dir = Path.Combine(_checkpoints, name);
        if (!File.Exists(Path.Combine(dir, ParameterStream.ManifestFile)))
        {
            throw new InvalidDataException($"the head has no complete checkpoint {name} (torn, or never written); resume from an earlier one");
        }
        int step = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, ParameterStream.ManifestFile)))!["step"]!.GetValue<int>();
        _store.Restore(dir, step, KeptHere());
        return step;
    }

    /// <summary>Of this run's checkpoints, the ones not named are deleted; another run's are never touched.</summary>
    private void Collect(HashSet<string> kept)
    {
        foreach (var d in Directory.GetDirectories(_checkpoints))
        {
            string name = Path.GetFileName(d);
            if (kept.Contains(name) || name.EndsWith(".partial", StringComparison.Ordinal))
            {
                continue;
            }
            string runFile = Path.Combine(d, RunFile);
            string? owner = File.Exists(runFile) ? JsonNode.Parse(File.ReadAllText(runFile))?["run"]?.GetValue<string>() : null;
            if (owner is not null && owner == _runId)
            {
                Directory.Delete(d, recursive: true);
            }
        }
        _store.Collect(KeptHere());
    }

    private IReadOnlyList<string> KeptHere() =>
        Directory.GetDirectories(_checkpoints).Select(Path.GetFileName).Where(n => !n!.EndsWith(".partial", StringComparison.Ordinal)).ToList()!;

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
