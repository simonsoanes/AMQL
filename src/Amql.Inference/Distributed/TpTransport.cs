using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using Amql.Cluster.Memory;
using Amql.Cluster.Transport;

namespace Amql.Inference.Distributed;

/// <summary>
/// The tensor-parallel wire over an <see cref="Amql.Cluster"/> link.
/// <para>Setting up (handshake, join, shard plan) is two-sided messages
/// (<see cref="Link.SendAsync"/> / <see cref="Link.ReceiveAsync"/>) through small control
/// buffers. Running is notified writes between registered buffers of the same layout on
/// both sides:</para>
/// <code>
/// [0, CallArea)                      a mirrored operation, or an acknowledgement
/// [CallArea, CallArea + 64)          the header of an operator's rows
/// [CallArea + 64, + RowBytes) the rows, f32 or packed NVFP4 for native prefill
/// [.., + side)                       side data of an operator's input (its selection), when any
/// </code>
/// The coordinator writes operations (notification 1) and operator inputs (2) to each
/// worker's inbox; a worker writes acknowledgements (3) and partial outputs (4) to the
/// coordinator's inbox for it. One message is in flight per direction at a time.
/// </summary>
internal static class TpWire
{
    public const int CallArea = 64 << 10;
    public const int HeaderBytes = 64;
    public const int DataAt = CallArea + HeaderBytes;
    public const int ControlBytes = 1 << 20;

    /// <summary>A weight patch goes to a node in setting-up messages of this many bytes.</summary>
    public const int PatchChunkBytes = ControlBytes - 64;

    public const uint NoteCall = 1, NoteData = 2, NoteAck = 3, NoteReply = 4;

    // Packed rows have E2M1 pairs, one E4M3 scale per 16 values and a float per row.
    // Vocabulary exchanges (negative layer numbers) always use floats.
    public static long RowBytes(int rows, int hidden, bool packed) =>
        packed ? (long)rows * (hidden / 2 + hidden / 16 + 4) : (long)rows * hidden * 4;

    public static long BufferBytes(int rows, int hidden) => DataAt + (long)rows * hidden * 4;

    /// <summary>A buffer that also takes an exchange's side data after the rows.</summary>
    public static long BufferBytes(int rows, int hidden, long side) => BufferBytes(rows, hidden) + side;

    /// <summary>The "layer" a divided head's exchange is labelled with (it follows every layer).</summary>
    public const int HeadLayer = -1;

    /// <summary>The "layer" of a draft's row through a divided head (<see cref="TpCallKind.DraftHead"/>):
    /// a normed row in, a holder's logits below the draft vocabulary out.</summary>
    public const int DraftHeadLayer = -2;

    /// <summary>The most rows a pass scores: a batch (<see cref="GpuEngine.MaxBatch"/>) or a verify
    /// (<see cref="GpuEngine.MaxDrafts"/> drafts and the chosen token).</summary>
    public const int MaxHeadRows = 8;

    /// <summary>
    /// The one size of a buffer that takes a node's replies (the worker's outbox, and the
    /// coordinator's inbox for that node), from the plan at the join, whichever reply is largest:
    /// a prompt chunk's partial (<paramref name="rows"/> × hidden f32) with, where a layer's dense
    /// FFN and experts are folded into one exchange, the second partial after it
    /// (<see cref="ReplyExtraBytes"/>); or the node's logits of a divided head for the most rows a
    /// pass scores (8 × the vocabulary rows it holds × 4 bytes: 7.9 MB for a whole 248k vocabulary).
    /// </summary>
    public static long ReplyBufferBytes(ShardPlan plan, ComponentOpPlan full, int rows, int node) =>
        DataAt + Math.Max((long)rows * full.HiddenSize * 4 + ReplyExtraBytes(plan, full, rows),
            (long)MaxHeadRows * plan.HeadRows(node).Count * 4);

    /// <summary>What a node's reply buffer holds beyond one partial (<see cref="ReplyBufferBytes"/>
    /// less <see cref="BufferBytes(int, int)"/>): the size the links' constructors add.</summary>
    public static long ReplyBeyondBytes(ShardPlan plan, ComponentOpPlan full, int rows, int node) =>
        ReplyBufferBytes(plan, full, rows, node) - BufferBytes(rows, full.HiddenSize);

    /// <summary>Link settings for activations: a prompt chunk's rows (a few MB) cut into
    /// 256 KiB chunks so they spread over every TCP stripe, and socket buffers large enough
    /// to keep them flowing. With the library's defaults (4 MiB chunks, the OS's buffers) a
    /// 2 MB exchange went over one stripe at about 150 MB/s on Windows loopback.</summary>
    public static LinkOptions LinkDefaults() => new() { ChunkBytes = 256 << 10, SocketBufferBytes = 4 << 20 };

    /// <summary>How long a wait for the peer polls before it sleeps (<c>AMQL_TP_SPIN_US</c>,
    /// 0 sleeps at once). A reply inside a pass usually comes within it, and polling sees it
    /// land without the thread-pool hop and the wake-up a sleeping wait costs.</summary>
    public static readonly long SpinTicks = (long)((long.TryParse(Environment.GetEnvironmentVariable("AMQL_TP_SPIN_US"), out long us) && us >= 0 ? us : 200)
        * System.Diagnostics.Stopwatch.Frequency / 1e6);

    /// <summary>Polls a pending notification for up to <see cref="SpinTicks"/>; true once it has come.</summary>
    public static bool SpinFor(ref ValueTask<uint> note)
    {
        if (note.IsCompleted)
        {
            return true;
        }
        long until = System.Diagnostics.Stopwatch.GetTimestamp() + SpinTicks;
        var spin = new SpinWait();
        while (System.Diagnostics.Stopwatch.GetTimestamp() < until)
        {
            if (note.IsCompleted)
            {
                return true;
            }
            // Never sleep inside the budget: SpinOnce(-1) yields but does not Sleep(1).
            spin.SpinOnce(-1);
        }
        return note.IsCompleted;
    }

    /// <summary>Host memory a link and the device copies can both use well: pinned for the
    /// CUDA runtime when there is a GPU, page-aligned host memory otherwise.</summary>
    public static NativeBuffer Allocate(long bytes) => NativeBuffer.AllocatePinned(bytes);

    // ── operations ───────────────────────────────────────────────────────────

    public static int EncodeCall(Span<byte> to, in TpCall call, bool ack)
    {
        BinaryPrimitives.WriteInt32LittleEndian(to, (int)call.Kind);
        BinaryPrimitives.WriteInt32LittleEndian(to[4..], call.A);
        BinaryPrimitives.WriteInt32LittleEndian(to[8..], call.B);
        BinaryPrimitives.WriteInt32LittleEndian(to[12..], call.Seqs.Length);
        BinaryPrimitives.WriteInt32LittleEndian(to[16..], ack ? 1 : 0);
        for (int i = 0; i < call.Seqs.Length; i++)
        {
            BinaryPrimitives.WriteInt32LittleEndian(to[(20 + 4 * i)..], call.Seqs[i]);
        }
        return 20 + 4 * call.Seqs.Length;
    }

    public static TpCall DecodeCall(ReadOnlySpan<byte> from, out bool ack)
    {
        var kind = (TpCallKind)BinaryPrimitives.ReadInt32LittleEndian(from);
        int a = BinaryPrimitives.ReadInt32LittleEndian(from[4..]);
        int b = BinaryPrimitives.ReadInt32LittleEndian(from[8..]);
        int n = BinaryPrimitives.ReadInt32LittleEndian(from[12..]);
        ack = BinaryPrimitives.ReadInt32LittleEndian(from[16..]) != 0;
        if (n < 0 || 20 + 4L * n > CallArea)
        {
            throw new InvalidDataException($"an operation on {n} sequences");
        }
        var seqs = new int[n];
        for (int i = 0; i < n; i++)
        {
            seqs[i] = BinaryPrimitives.ReadInt32LittleEndian(from[(20 + 4 * i)..]);
        }
        return new TpCall(kind, seqs, a, b);
    }

    // An acknowledgement: status 0, or 1 with the error's text.
    public static int EncodeAck(Span<byte> to, string? error)
    {
        BinaryPrimitives.WriteInt32LittleEndian(to, error is null ? 0 : 1);
        int n = error is null ? 0 : Encoding.UTF8.GetBytes(error.AsSpan(0, Math.Min(error.Length, 16000)), to[8..]);
        BinaryPrimitives.WriteInt32LittleEndian(to[4..], n);
        return 8 + n;
    }

    public static string? DecodeAck(ReadOnlySpan<byte> from)
    {
        int status = BinaryPrimitives.ReadInt32LittleEndian(from);
        int n = BinaryPrimitives.ReadInt32LittleEndian(from[4..]);
        return status == 0 ? null : Encoding.UTF8.GetString(from.Slice(8, Math.Clamp(n, 0, CallArea - 8)));
    }

    // Beyond an acknowledgement's 0 (done) and 1 (failed: the member is broken), an asked
    // operation's answers: 2 with its text, 3 declined with why (the member is still in step).
    public const int AckDone = 0, AckFailed = 1, AckAnswer = 2, AckDeclined = 3;

    public static int EncodeAnswer(Span<byte> to, int status, string? text)
    {
        BinaryPrimitives.WriteInt32LittleEndian(to, status);
        int n = text is null ? 0 : Encoding.UTF8.GetBytes(text.AsSpan(0, Math.Min(text.Length, 16000)), to[8..]);
        BinaryPrimitives.WriteInt32LittleEndian(to[4..], n);
        return 8 + n;
    }

    public static (int Status, string? Text) DecodeAnswer(ReadOnlySpan<byte> from)
    {
        int status = BinaryPrimitives.ReadInt32LittleEndian(from);
        int n = BinaryPrimitives.ReadInt32LittleEndian(from[4..]);
        return (status, status == AckDone && n == 0 ? null : Encoding.UTF8.GetString(from.Slice(8, Math.Clamp(n, 0, CallArea - 8))));
    }

    // An operator's code in a header: its slot (ShardSlot: 0 mixer, 1 FFN, 2 experts).
    public static int OpCode(bool ffn) => ffn ? (int)ShardSlot.Ffn : (int)ShardSlot.Mixer;

    private static string OpName(int op) => op switch { 0 => "mixer", 1 => "FFN", 2 => "experts", _ => $"operator {op}" };

    public static void EncodeHeader(Span<byte> to, int layer, bool ffn, int rows) => EncodeHeader(to, layer, OpCode(ffn), rows, 0);

    /// <summary>A header: the layer, the operator's slot, the rows and the bytes of side data
    /// that follow the rows (the selection an operator's holders compute under).</summary>
    public static void EncodeHeader(Span<byte> to, int layer, int op, int rows, long side)
    {
        BinaryPrimitives.WriteInt32LittleEndian(to, layer);
        BinaryPrimitives.WriteInt32LittleEndian(to[4..], op);
        BinaryPrimitives.WriteInt32LittleEndian(to[8..], rows);
        BinaryPrimitives.WriteInt64LittleEndian(to[16..], side);
    }

    public static void CheckHeader(ReadOnlySpan<byte> from, int layer, bool ffn, int rows, string who) =>
        CheckHeader(from, layer, OpCode(ffn), rows, 0, who);

    public static void CheckHeader(ReadOnlySpan<byte> from, int layer, int op, int rows, long side, string who)
    {
        int l = BinaryPrimitives.ReadInt32LittleEndian(from), f = BinaryPrimitives.ReadInt32LittleEndian(from[4..]);
        int r = BinaryPrimitives.ReadInt32LittleEndian(from[8..]);
        long s = BinaryPrimitives.ReadInt64LittleEndian(from[16..]);
        if (l != layer || f != op || r != rows || s != side)
        {
            throw new InvalidDataException(
                $"{who} expected layer {layer}'s {OpName(op)} over {rows} rows ({side} bytes of side data), " +
                $"got layer {l}'s {OpName(f)} over {r} ({s})");
        }
    }

    /// <summary>The largest side data an exchange of this plan carries over <paramref name="rows"/>
    /// rows: a routed layer's selection (expert indices, int32, then weights, f32, per row and
    /// pick) where the experts are divided, a block-sparse attention's block lists where it is
    /// divided by head. Zero when none is.</summary>
    public static long SideBytes(ShardPlan plan, ComponentOpPlan full, int rows)
    {
        long most = 0;
        for (int l = 0; l < full.Layers.Count; l++)
        {
            if (plan.ExpertsDivided(l) && full.Layers[l].Ffn?.Routed is { } r)
            {
                // Folded with the dense FFN's exchange: the experts' input rows come first.
                long input = plan.ExpertsFolded(l) ? (long)rows * full.HiddenSize * 4 : 0;
                most = Math.Max(most, input + SelectionBytes(rows, r.TopK));
            }
            if (plan.SelectsOnCoordinator(l, full))
            {
                most = Math.Max(most, BlockListBytes(rows, full.Layers[l].Attention!.Indexer!.BlockTopK));
            }
        }
        return most;
    }

    /// <summary>A block-sparse attention's block lists over <paramref name="rows"/> rows: <paramref name="topK"/>
    /// int32 block indices a row (ascending, -1 past its count), the side data of a divided indexed attention's exchange.</summary>
    public static long BlockListBytes(int rows, int topK) => 4L * rows * topK;

    /// <summary>The most a reply carries beyond one partial: a second partial where a layer's dense
    /// FFN and experts are folded into one exchange (<see cref="ShardPlan.ExpertsFolded"/>).</summary>
    public static long ReplyExtraBytes(ShardPlan plan, ComponentOpPlan full, int rows) =>
        Enumerable.Range(0, full.Layers.Count).Any(plan.ExpertsFolded) ? (long)rows * full.HiddenSize * 4 : 0;

    /// <summary>A routed layer's selection over <paramref name="rows"/> rows.</summary>
    public static long SelectionBytes(int rows, int topK) => 8L * rows * topK;

    // ── authentication ───────────────────────────────────────────────────────

    public const int NonceBytes = 32;

    /// <summary>HMAC-SHA256 of the two nonces under the key, labelled by who proves it.</summary>
    public static byte[] Proof(string key, string who, ReadOnlySpan<byte> first, ReadOnlySpan<byte> second)
    {
        var message = new byte[who.Length + first.Length + second.Length];
        Encoding.ASCII.GetBytes(who, message);
        first.CopyTo(message.AsSpan(who.Length));
        second.CopyTo(message.AsSpan(who.Length + first.Length));
        return HMACSHA256.HashData(Encoding.UTF8.GetBytes(key), message);
    }
}

/// <summary>Setting-up messages over a link: each side posts a receive and sends through
/// its own registered control buffer.</summary>
internal sealed class TpControl : IDisposable
{
    private readonly Link _link;
    private readonly NativeBuffer _send, _receive;
    private readonly LocalRegion _sendRegion, _receiveRegion;

    public TpControl(Link link)
    {
        _link = link;
        _send = NativeBuffer.AllocateHost(TpWire.ControlBytes);
        _receive = NativeBuffer.AllocateHost(TpWire.ControlBytes);
        _sendRegion = link.Register(_send);
        _receiveRegion = link.Register(_receive);
    }

    public Link Link => _link;

    public async Task SendAsync(byte kind, ReadOnlyMemory<byte> body, CancellationToken ct)
    {
        if (body.Length + 1 > TpWire.ControlBytes)
        {
            throw new InvalidOperationException($"a setting-up message of {body.Length:N0} bytes");
        }
        _send.AsSpan(0, 1)[0] = kind;
        body.Span.CopyTo(_send.AsSpan(1, body.Length));
        await _link.SendAsync(_sendRegion, 0, body.Length + 1, ct).ConfigureAwait(false);
    }

    public Task SendTextAsync(byte kind, string text, CancellationToken ct) => SendAsync(kind, Encoding.UTF8.GetBytes(text), ct);

    /// <summary>Says the coordinator is done with a node it only asked (a plan, a probe) before the link closes, so
    /// the node ends the conversation as asked rather than finding its link dropped. Best effort: a node already
    /// gone is no error here.</summary>
    public async Task DoneAsync()
    {
        try
        {
            using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(2));
            await SendAsync(TpMessage.Done, ReadOnlyMemory<byte>.Empty, timeout.Token).ConfigureAwait(false);
        }
        catch (Exception)
        {
            // Gone already.
        }
    }

    /// <summary>A refusal with its code (<see cref="TpMessage.Refusal"/>).</summary>
    public Task RefuseAsync(TpRefusal code, string text, CancellationToken ct) =>
        SendAsync(TpMessage.Refusal, TpMessage.EncodeRefusal(code, text), ct);

    public async Task<(byte Kind, byte[] Body)> ReceiveAsync(CancellationToken ct)
    {
        long n = await _link.ReceiveAsync(_receiveRegion, 0, TpWire.ControlBytes, ct).ConfigureAwait(false);
        if (n < 1)
        {
            throw new InvalidDataException("an empty setting-up message");
        }
        var span = _receive.AsSpan(0, (int)n);
        return (span[0], span[1..].ToArray());
    }

    /// <summary><paramref name="bytes"/> sent in <see cref="TpMessage.PatchChunk"/> messages (a weight patch: after a
    /// join, or after an operation that carries one), whole.</summary>
    public byte[] ReceiveChunks(long bytes, CancellationToken ct)
    {
        if (bytes > int.MaxValue)
        {
            throw new TpException($"a weight patch of {bytes:N0} bytes is larger than a node takes (at most {int.MaxValue:N0})");
        }
        var whole = new byte[bytes];
        int at = 0;
        while (at < whole.Length)
        {
            var (kind, piece) = ReceiveAsync(ct).GetAwaiter().GetResult();
            if (kind != TpMessage.PatchChunk || piece.Length == 0 || piece.Length > whole.Length - at)
            {
                throw new TpException($"message {kind} of {piece.Length:N0} bytes where the weight patch's next piece was due");
            }
            piece.CopyTo(whole, at);
            at += piece.Length;
        }
        return whole;
    }

    public void Dispose()
    {
        _link.Unregister(_sendRegion);
        _link.Unregister(_receiveRegion);
        _send.Dispose();
        _receive.Dispose();
    }
}

/// <summary>Setting-up message kinds.</summary>
internal static class TpMessage
{
    /// <summary><see cref="Refuse"/> carries text alone and is sent only to refuse a hello of another
    /// protocol (so a peer of an older build can read it); every other refusal is <see cref="Refusal"/>:
    /// a <see cref="TpRefusal"/> code (int32) and the text.</summary>
    public const byte Hello = 1, Proof = 2, Refuse = 3, Accept = 4, Query = 5, Offer = 6, Join = 7, Joined = 8, Ready = 9, Refusal = 10;

    /// <summary>The coordinator asked and needs nothing more (a plan, a probe): the node ends the conversation.</summary>
    public const byte Done = 11;

    /// <summary>A piece of the weight patch that follows a join (TpJoin.PatchBytes in all).</summary>
    public const byte PatchChunk = 40;

    /// <summary>A refusal's body: its code, then its text.</summary>
    public static byte[] EncodeRefusal(TpRefusal code, string text)
    {
        var bytes = new byte[4 + Encoding.UTF8.GetByteCount(text)];
        BinaryPrimitives.WriteInt32LittleEndian(bytes, (int)code);
        Encoding.UTF8.GetBytes(text, bytes.AsSpan(4));
        return bytes;
    }

    /// <summary>The refusal a setting-up message carries, or null when it is not one. A
    /// <see cref="Refuse"/> (text alone) comes only from a peer of another protocol refusing the hello.</summary>
    public static (TpRefusal Code, string Text)? DecodeRefusal(byte kind, byte[] body)
    {
        if (kind == Refuse)
        {
            return (TpRefusal.OtherBuild, Encoding.UTF8.GetString(body));
        }
        if (kind != Refusal || body.Length < 4)
        {
            return null;
        }
        int code = BinaryPrimitives.ReadInt32LittleEndian(body);
        return (Enum.IsDefined((TpRefusal)code) ? (TpRefusal)code : TpRefusal.Other, Encoding.UTF8.GetString(body, 4, body.Length - 4));
    }

    /// <summary>What an answer that is not the expected message says: a refusal's text, or the message's kind.</summary>
    public static (TpRefusal Code, string Text) Unexpected(byte kind, byte[] body) =>
        DecodeRefusal(kind, body) ?? (TpRefusal.Other, $"message {kind} where another was due");
}

/// <summary>Why a node refused a coordinator (or a coordinator a node), carried on the wire beside the
/// refusal's text (<see cref="TpMessage.Refusal"/>), so a caller can tell a refusal that waiting can heal
/// from one an operator must fix without reading the text.</summary>
public enum TpRefusal
{
    /// <summary>Anything else: a failure loading the shard, a malformed message.</summary>
    Other = 0,

    /// <summary>The two run another AMQL build or protocol.</summary>
    OtherBuild = 1,

    /// <summary>The node has no such container, or one that is not the coordinator's.</summary>
    ContainerDiffers = 2,

    /// <summary>The node's system graph (after the context extension) differs.</summary>
    GraphDiffers = 3,

    /// <summary>Settings that change a node's arithmetic differ.</summary>
    SettingsDiffer = 4,

    /// <summary>The key: none set on the node, or one side did not prove it.</summary>
    Key = 5,

    /// <summary>The node has no room for the shard.</summary>
    NoRoom = 6,

    /// <summary>The node is already a member of this cluster.</summary>
    AlreadyMember = 7,

    /// <summary>The node plans otherwise (fingerprint, buffer shapes, the head's division).</summary>
    PlanDiffers = 8,
}

/// <summary>Raised when the cluster cannot form or a node fails while it runs.</summary>
public sealed class TpException : Exception
{
    public TpException(string message) : base(message)
    {
    }

    public TpException(string message, Exception inner) : base(message, inner)
    {
    }

    public TpException(TpRefusal refusal, string message) : base(message)
    {
        Refusal = refusal;
    }

    /// <summary>Why the join was refused, when it was (by the node, or by the coordinator for a node); null
    /// for every other failure.</summary>
    public TpRefusal? Refusal { get; }

    /// <summary>Whether waiting cannot heal the refusal (an operator must change a node, a container, a setting
    /// or a key): another build, container, graph, settings, plan or key. No room, an old membership still held
    /// and other failures can heal.</summary>
    public static bool Lasting(TpRefusal refusal) => refusal is TpRefusal.OtherBuild or TpRefusal.ContainerDiffers or
        TpRefusal.GraphDiffers or TpRefusal.SettingsDiffer or TpRefusal.Key or TpRefusal.PlanDiffers;
}
