using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Amql.Inference;

// ── cache rows shared by sequences that begin with the same tokens ──────────
//
// A pass reads a sequence's cache rows as one stretch of memory a layer, so sequences that run cannot share rows. One
// that waits for its next turn can: Pack moves its rows, up to its mark, into blocks of BlockRows positions, each with
// every layer's rows of those positions, and frees its caches. A block is known by what decides its rows: all the
// tokens up to its end, and how the rows are laid out. Sequences with the same beginning so hold the same blocks, once.
// The rows two reads of the same tokens leave differ by rounding at most (the chunks they were read in), as those a
// prompt takes over from a kept sequence do. The rows after the last whole block, and all recurrent state, stay the
// sequence's own. The first use of the sequence puts its rows back into caches of its own (Live), from the device's own
// memory.

public sealed partial class GpuEngine
{
    /// <summary>Positions in a shared block.</summary>
    public const int BlockRows = 1024;

    internal sealed class KvBlock(UInt128 key, IntPtr rows, long bytes)
    {
        public readonly UInt128 Key = key;
        public readonly IntPtr Rows = rows;
        public readonly long Bytes = bytes;
        public int Holders;
    }

    internal sealed class PackedRows(List<KvBlock> blocks, IntPtr tail, long tailBytes, int at)
    {
        public readonly List<KvBlock> Blocks = blocks;
        public readonly IntPtr Tail = tail;
        public readonly long TailBytes = tailBytes;
        public readonly int At = at;
    }

    private readonly Dictionary<UInt128, KvBlock> _kvBlocks = new();

    /// <summary>The blocks held now, their bytes, and the bytes they would take if every sequence had its own.</summary>
    public (int Blocks, long Bytes, long Unshared) SharedBlocks =>
        (_kvBlocks.Count, _kvBlocks.Values.Sum(b => b.Bytes), _kvBlocks.Values.Sum(b => b.Bytes * b.Holders));

    /// <summary>Whether this engine's sequences can be packed: not where caches slide or are spread over nodes.</summary>
    public bool CanPack => ExtendsMarks && _layers.All(l => l.Index is not { } ix || BlockRows % ix.Ratio == 0) &&
        (_mtp?.Layer?.Index is not { } mix || BlockRows % mix.Ratio == 0);

    /// <summary>What packing would free of a sequence's caches beyond the rows it has: room for rows not written.</summary>
    public long SlackBytes(GpuSequence seq) => seq.Packed is not null || seq.MarkedAt <= 0 ? 0
        : CapacityBytes(seq.KvCapacity, seq.ExactRows, seq.ExactF16, seq.Slots) - CapacityBytes(seq.MarkedAt, seq.ExactRows, seq.ExactF16, seq.Slots);

    /// <summary>Takes a sequence back to its mark and moves its cache rows into blocks shared with every other packed
    /// sequence that begins with the same tokens (<paramref name="tokens"/>: those it has read, up to the mark at
    /// least). It stands at its mark as before, and its next use brings the rows back. False, and nothing changed but the
    /// rewind, when it cannot be packed or there is no memory for the blocks that are new.</summary>
    public bool Pack(GpuSequence seq, ReadOnlySpan<int> tokens)
    {
        int at = seq.MarkedAt;
        if (seq.Packed is not null)
        {
            return true;
        }
        // An image's or a clip's ids do not tell what it shows; a LoRA's, an expert hint's or an expert limit's rows are its own.
        if (!CanPack || at <= BlockRows || tokens.Length < at || seq.Lora is not null || seq.ExpertHint is not null || seq.ExpertLimit is not null || seq.Passes > 1 || seq.RopeDelta != 0 || ReferenceEquals(seq, _main) ||
            tokens[..at].IndexOfAnyInRange(int.MinValue, -1) >= 0)
        {
            return false;
        }
        Rewind(seq);
        // The drafter's row of the mark's last position is written with the token after it, so that position is not shared.
        int whole = (at - 1) / BlockRows;
        var blocks = new List<KvBlock>(whole);
        IntPtr tail = IntPtr.Zero;
        long tailBytes = 0;
        try
        {
            var key = new byte[32];
            var head = new byte[32 + 8];
            for (int b = 0; b < whole; b++)
            {
                int from = b * BlockRows, to = from + BlockRows;
                key.CopyTo(head, 0);
                // How the rows are laid out, as far as this block goes.
                int exact = _kvFp4 ? Math.Min(to, seq.ExactRows) : 0;
                BinaryPrimitives.WriteInt32LittleEndian(head.AsSpan(32), exact);
                BinaryPrimitives.WriteInt32LittleEndian(head.AsSpan(36),
                    (seq.ExactF16 && exact > 0 ? 1 : 0) | (seq.Extended ? 2 : 0) | (_mtp is not null && seq.MtpValid ? 4 : 0));
                using (var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256))
                {
                    hash.AppendData(head);
                    hash.AppendData(MemoryMarshal.AsBytes(tokens.Slice(from, BlockRows)));
                    hash.GetHashAndReset(key);
                }
                var id = BinaryPrimitives.ReadUInt128LittleEndian(key);
                if (!_kvBlocks.TryGetValue(id, out var block))
                {
                    long bytes = RowRanges(seq, from, to, null);
                    block = new KvBlock(id, Alloc(bytes), bytes);
                    _kvBlocks.Add(id, block);
                    CopyRows(seq, from, to, block.Rows, into: true);
                }
                block.Holders++;
                blocks.Add(block);
            }
            tailBytes = RowRanges(seq, whole * BlockRows, at, null);
            tail = Alloc(tailBytes);
            CopyRows(seq, whole * BlockRows, at, tail, into: true);
            Check(Native.amqe_sync(_engine), "pack");
        }
        catch (InvalidOperationException)
        {
            Native.amqe_sync(_engine);
            Drop(new PackedRows(blocks, tail, tailBytes, at));
            return false;
        }
        FreeCaches(seq);
        seq.Packed = new PackedRows(blocks, tail, tailBytes, at);
        return true;
    }

    /// <summary>Puts a packed sequence's rows back into caches of its own, with room for <paramref name="positions"/>
    /// positions. Nothing for one that is not packed; on a failure it stays packed.</summary>
    public void Unpack(GpuSequence seq, int positions = 0)
    {
        if (seq.Packed is not { } packed)
        {
            return;
        }
        RowsBack(seq, packed, positions);
        seq.Packed = null;
        Drop(packed);
    }

    private void RowsBack(GpuSequence seq, PackedRows packed, int positions)
    {
        try
        {
            EnsureKv(seq, Math.Max(positions, packed.At + 1));
            _graphReady = false;
            for (int b = 0; b < packed.Blocks.Count; b++)
            {
                CopyRows(seq, b * BlockRows, (b + 1) * BlockRows, packed.Blocks[b].Rows, into: false);
            }
            CopyRows(seq, packed.Blocks.Count * BlockRows, packed.At, packed.Tail, into: false);
            Check(Native.amqe_sync(_engine), "unpack");
        }
        catch
        {
            FreeCaches(seq);
            throw;
        }
    }

    // A packed sequence that something copies from (a saved mark, a fork) and that waits on after: its rows are brought
    // back and let go again, and its blocks stay held meanwhile.
    private Repacking RowsFor(GpuSequence seq)
    {
        if (seq.Packed is not { } packed)
        {
            return default;
        }
        RowsBack(seq, packed, 0);
        seq.Packed = null;
        return new Repacking(this, seq, packed);
    }

    private readonly record struct Repacking(GpuEngine? Engine, GpuSequence Seq, PackedRows Rows) : IDisposable
    {
        public void Dispose()
        {
            if (Engine is null)
            {
                return;
            }
            Native.amqe_sync(Engine._engine);
            Engine.FreeCaches(Seq);
            Seq.Packed = Rows;
        }
    }

    private void Drop(PackedRows packed)
    {
        foreach (var block in packed.Blocks)
        {
            if (--block.Holders == 0)
            {
                _kvBlocks.Remove(block.Key);
                Free(block.Rows);
            }
        }
        // Made, but never counted: the copy into it failed.
        foreach (var block in _kvBlocks.Values.Where(b => b.Holders == 0).ToList())
        {
            _kvBlocks.Remove(block.Key);
            Free(block.Rows);
        }
        if (packed.Tail != IntPtr.Zero)
        {
            Free(packed.Tail);
        }
    }

    // What a packed sequence's release gives back on average: its own rows, and its part of those it shares.
    private static long PackedBytes(GpuSequence seq) =>
        seq.Packed is { } p ? p.TailBytes + p.Blocks.Sum(b => b.Bytes / Math.Max(1, b.Holders)) : 0;

    private void FreeCaches(GpuSequence seq)
    {
        if ((_graphFor is not null && _graphFor.Contains(seq)) || PassesHold(seq))
        {
            _graphReady = false;   // a captured graph holds the caches' addresses
        }
        void Gone(ref IntPtr p)
        {
            if (p != IntPtr.Zero)
            {
                Free(p);
                p = IntPtr.Zero;
            }
        }
        foreach (var all in new[] { seq.K, seq.V, seq.IxKeys, seq.IxBlocks })
        {
            for (int i = 0; all is not null && i < all.Length; i++)
            {
                Gone(ref all[i]);
            }
        }
        Gone(ref seq.MtpK);
        Gone(ref seq.MtpV);
        Gone(ref seq.MtpIxKeys);
        Gone(ref seq.MtpIxBlocks);
        seq.KvCapacity = 0;
        seq.IxCapacity = 0;
    }

    private void CopyRows(GpuSequence seq, int from, int to, IntPtr block, bool into)
    {
        long done = 0;
        RowRanges(seq, from, to, (rows, bytes) =>
        {
            var part = block + (nint)done;
            Check(Native.amqe_copy_async(_engine, into ? part : rows, into ? rows : part, (nuint)bytes, 3), "cache blocks");
            done += bytes;
        });
    }

    /// <summary>Every cache's rows of the positions from <paramref name="from"/> to <paramref name="to"/>, in one order;
    /// returns their bytes.</summary>
    private long RowRanges(GpuSequence seq, int from, int to, Action<IntPtr, long>? each)
    {
        long total = 0;
        void Range(IntPtr rows, long a, long b)
        {
            if (b > a)
            {
                each?.Invoke(rows + (nint)a, b - a);
                total += b - a;
            }
        }
        for (int i = 0; i < seq.Slots; i++)
        {
            if (Slot(i).Plan.Attention is not null)
            {
                long a = KvBytes(i, from, seq), b = KvBytes(i, to, seq);
                Range(seq.K[i], a, b);
                Range(seq.V[i], a, b);
            }
            if (Slot(i).Index is { } ix)
            {
                Range(seq.IxKeys![i], IndexKeyBytes(ix, from), IndexKeyBytes(ix, to));
                Range(seq.IxBlocks![i], IndexBlockBytes(ix, from), IndexBlockBytes(ix, to));
            }
        }
        if (_mtp is not null)
        {
            long a = MtpKvBytes(from, seq), b = MtpKvBytes(to, seq);
            Range(seq.MtpK, a, b);
            Range(seq.MtpV, a, b);
            if (_mtp.Layer?.Index is { } mix)
            {
                Range(seq.MtpIxKeys, IndexKeyBytes(mix, from), IndexKeyBytes(mix, to));
                Range(seq.MtpIxBlocks, IndexBlockBytes(mix, from), IndexBlockBytes(mix, to));
            }
        }
        return total;
    }
}
