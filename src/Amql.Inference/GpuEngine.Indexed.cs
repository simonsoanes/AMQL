using System.Runtime.InteropServices;
using Amql.Inference.Distributed;
using Amql.Vindex3;

namespace Amql.Inference;

// Block-sparse (indexed) softmax attention on the device (native/amql_cuda/amql_sparse.cu).
//
// A layer whose attention has a SparseIndexerOp runs, after the usual q/k/v projection and
// prep (which append its KV rows as for any attention):
//   1. the indexer's projection of the same normed input ([rows, (heads + 1)·d]);
//   2. amqe_index_prep: its queries (per-head norm, the attention's rotary) to a scratch, its
//      raw key appended to the sequence's index keys at the row's position, and the key of every
//      block the rows complete (the mean of the block's raw keys, normed, rotated at the block's
//      first position) to the sequence's block keys;
//   3. amqe_index_select: each row's block list ([rows x topK], ascending) from the block scores;
//   4. amqe_block_attention: the attention over each row's listed blocks and its tail.
// Selection and attention are separate launches with the block list between them. A layer
// without an indexer launches none of this; the engine allocates none of it for a model
// without one.
//
// The per-sequence state (raw keys by position, block keys by block) is append-only like the
// KV cache: rows and complete blocks before a mark never change, a block is written again when
// a later pass completes it, and a block is only read once the row completing it has run. So
// mark, rewind, verify/accept and reset need no copies; growth, fork and paging carry it.
//
// A prefix-tuning adapter's rows at positions 0 .. P-1 (GpuEngine.VirtualTokens.cs) are a whole
// number of blocks, F = P / ratio, that every query keeps on top of its budget and none scores
// (the managed runtime's rule, GenericRuntime.SelectSparseKeys). The sequence holds P
// (GpuSequence.SparsePrefix: set when the prefix is written or held, cleared at reset, carried
// by fork); its index keys and block keys there are zeros, never read as scores. One sequence's
// lists are then topK + F wide, which every attention kernel reads as it reads a list of topK;
// a pass's lists sit at the widest of its sequences' strides, and a batch's rows (one list
// width for all) each read their own count from the batch's prefix table (_ixPrefix). The list
// scratch is widened as longer prefixes come (EnsureIndexPrefix), which drops captured graphs.
public sealed partial class GpuEngine
{
    /// <summary>A layer's indexer on the device.</summary>
    private sealed class IndexDevice
    {
        public required SparseIndexerOp Op { get; init; }
        public required DeviceMatrix Qk { get; init; }   // [(heads + 1)·d, hidden]
        public required IntPtr QNormW, KNormW;
        public IntPtr InvFreq, InvFreqLong;
        public int RopePairs;
        public double RopeScale = 1.0;
        public int Width => (Op.Heads + 1) * Op.HeadDim;
        public int TopK => Op.BlockTopK;
        public int Ratio => Op.CompressRatio;
    }

    // Scratch, allocated only when a layer has an indexer: the indexer's projection and queries,
    // the block lists, the block scores (grown with the caches), the attention's partial softmaxes,
    // and a batch's pointers (index keys, block keys, rotary) by layer.
    private IntPtr _ixProj, _ixQ, _ixSel, _ixScores, _ixPart, _ixTable, _ixScoreTmp;
    private IntPtr _ixPrefix;        // a batch's prefix rows by row, int32 [MaxBatch] (UploadIndexTable)
    private int _ixPrefixRows;       // the longest prefix the list scratch holds (rows)
    private long _ixListRows;        // rows the list scratch was made for
    private long _ixLd;              // scores per row the scratch holds
    private int _ixScoreRows;        // rows one selection launch takes
    private int _ixAttnRows;         // rows one attention launch takes
    private int _ixRatioMin;
    private const int IxTableKinds = 3;
    private const long IxScoreBudget = 16L << 20;   // floats of block scores a prompt's selection holds at once
    private const long IxPartBudget = 16L << 20;    // floats of partial softmaxes a prompt's attention holds at once

    private bool HasIndex => _ixProj != IntPtr.Zero;

    /// <summary>Why the engine cannot run this layer's indexed attention, or null.</summary>
    private static string? IndexRefusal(AttentionOp attn, SparseIndexerOp ix)
    {
        // A multimodal rotary rotates text as the plain one does, which is how the engine rotates
        // every row; a prompt with images is refused when it runs (IndexSelect), as on the managed path.
        if (attn.Window is not null)
        {
            return "block-sparse attention with a sliding window";
        }
        if (ix.Heads < 1 || ix.HeadDim < 1 || ix.CompressRatio < 1 || ix.BlockTopK < 1)
        {
            return "block-sparse attention geometry";
        }
        if ((long)ix.Heads * ix.HeadDim * 4 > 96 * 1024)
        {
            return "a block-sparse indexer wider than the scoring kernel's shared memory";
        }
        try
        {
            RopeFor(ix.Position, ix.HeadDim, ix.RopeInterleaved);
        }
        catch (UnsupportedOperatorException ex)
        {
            return $"block-sparse indexer: {ex.Message}";
        }
        return null;
    }

    private IndexDevice UploadIndexer(WeightLoader weights, SparseIndexerOp ix)
    {
        var device = new IndexDevice
        {
            Op = ix,
            Qk = Matrix(weights, ix.QkProj, (ix.Heads + 1) * ix.HeadDim, _hidden, project: true),
            QNormW = Vector(weights, ix.QNorm, ix.HeadDim),
            KNormW = Vector(weights, ix.KNorm, ix.HeadDim),
        };
        if (RopeFor(ix.Position, ix.HeadDim, ix.RopeInterleaved) is { } r)
        {
            device.InvFreq = UploadFloats(r.InvFreq.Select(f => (float)f).ToArray());
            device.RopePairs = r.InvFreq.Length;
            device.RopeScale = r.Scale;
            device.InvFreqLong = device.InvFreq;
            var beyond = ix.Position switch
            {
                PositionRope p => p.Scaling?.EngageBeyond,
                PositionPartialRope p => p.Scaling?.EngageBeyond,
                _ => null,
            };
            if (beyond is not null && RopeFor(ix.Position, ix.HeadDim, ix.RopeInterleaved, extended: true) is { } longer)
            {
                device.InvFreqLong = UploadFloats(longer.InvFreq.Select(f => (float)f).ToArray());
            }
        }
        return device;
    }

    private static IntPtr IndexFreq(IndexDevice ix, GpuSequence seq) => seq.Extended ? ix.InvFreqLong : ix.InvFreq;

    /// <summary>The indexer's scratch for prompts of <paramref name="rows"/> rows (none without an indexer).</summary>
    private void AllocIndexScratch(long rows)
    {
        _ixListRows = rows;
        IndexScratch(rows, Alloc);
        if (HasIndex)
        {
            EnsureIndexScores(1024);
        }
    }

    // Each buffer through `alloc`: the engine's, or a count of what they will take (GpuEngine.Headroom.cs).
    private void IndexScratch(long rows, Func<long, IntPtr> alloc)
    {
        // Layers that attend under a block list (their attention's indexer says how), and
        // layers that select one (they hold the indexer itself).
        var attending = _layers.Where(l => l.Plan.Attention?.Indexer is not null).ToList();
        var selecting = _layers.Where(l => l.Index is not null).ToList();
        if (attending.Count == 0 && selecting.Count == 0)
        {
            return;
        }
        IndexListScratch(rows, alloc);
        _ixPrefix = alloc(MaxBatch * 4L);
        if (selecting.Count == 0)
        {
            return;
        }
        int width = selecting.Max(l => l.Index!.Width);
        int queries = selecting.Max(l => l.Index!.Op.Heads * l.Index!.Op.HeadDim);
        _ixRatioMin = selecting.Min(l => l.Index!.Ratio);
        _ixProj = alloc(rows * width * 4);
        _ixQ = alloc(rows * queries * 4);
        _ixTable = alloc((long)_layers.Length * IxTableKinds * MaxBatch * 8);
        if (IndexGemm)
        {
            _ixScoreTmp = alloc(IxScoreBudget * 4);
        }
    }

    /// <summary>The block lists and the attention's partial softmaxes, for lists of the budget plus the blocks of a
    /// prefix of <see cref="_ixPrefixRows"/> rows.</summary>
    private void IndexListScratch(long rows, Func<long, IntPtr> alloc)
    {
        var attending = _layers.Where(l => l.Plan.Attention?.Indexer is not null).ToList();
        var selecting = _layers.Where(l => l.Index is not null).ToList();
        int width = attending.Select(l => ListWidth(l.Plan.Attention!.Indexer!, _ixPrefixRows))
            .Concat(selecting.Select(l => ListWidth(l.Index!.Op, _ixPrefixRows))).Max();
        _ixSel = alloc(rows * width * 4);
        if (attending.Count > 0)
        {
            long perRow = attending.Max(l => IndexNative.amqe_block_attention_part(1, l.Plan.Attention!.NumQHeads, l.Plan.Attention.HeadDim,
                ListWidth(l.Plan.Attention.Indexer!, _ixPrefixRows), l.Plan.Attention.Indexer!.CompressRatio));
            _ixAttnRows = (int)Math.Clamp(IxPartBudget / Math.Max(1, perRow), MaxBatch, rows);
            _ixPart = alloc(_ixAttnRows * perRow * 4);
        }
    }

    /// <summary>A list's width under a prefix of <paramref name="prefixRows"/> rows: the budget and the prefix's blocks.</summary>
    private static int ListWidth(SparseIndexerOp ix, int prefixRows) => ix.BlockTopK + prefixRows / ix.CompressRatio;

    /// <summary>Widens the list scratch for a prefix of <paramref name="prefixRows"/> rows (nothing without an indexer,
    /// or when it is wide enough already). A captured graph holds the old scratch's address, so it goes stale.</summary>
    private void EnsureIndexPrefix(int prefixRows)
    {
        if (_ixSel == IntPtr.Zero || prefixRows <= _ixPrefixRows)
        {
            return;
        }
        Check(Native.amqe_sync(_engine), "index lists");
        IntPtr sel = _ixSel, part = _ixPart;
        int was = _ixPrefixRows, attnRows = _ixAttnRows;
        _ixPrefixRows = prefixRows;
        _ixPart = IntPtr.Zero;
        try
        {
            IndexListScratch(_ixListRows, Alloc);   // the new ones first: with no room for them the old ones still stand
        }
        catch
        {
            if (_ixSel != sel)
            {
                Free(_ixSel);
            }
            _ixSel = sel;
            _ixPart = part;
            _ixPrefixRows = was;
            _ixAttnRows = attnRows;
            throw;
        }
        Free(sel);
        if (part != IntPtr.Zero)
        {
            Free(part);
        }
        _graphReady = false;
    }

    /// <summary>The longest prefix among a pass's sequences, in rows (0 for a drafter layer's own cache, which holds none).</summary>
    private static int PassPrefix(GpuSequence[] seqs, KvTarget? kv)
    {
        int most = 0;
        foreach (var seq in seqs)
        {
            most = Math.Max(most, kv is null ? seq.SparsePrefix : 0);
        }
        return most;
    }

    /// <summary>Block scores for sequences up to <paramref name="capacity"/> positions. A
    /// captured graph holds the scratch's address, so growing it makes the graph stale.</summary>
    private void EnsureIndexScores(int capacity)
    {
        long ld = capacity / _ixRatioMin + 1;
        if (ld <= _ixLd)
        {
            return;
        }
        int rows = (int)Math.Clamp(IxScoreBudget / ld, MaxBatch, _chunkRows);
        Check(Native.amqe_sync(_engine), "index scores");
        var scores = Alloc(rows * ld * 4);   // the new one first: with no room for it the old one still stands
        if (_ixScores != IntPtr.Zero)
        {
            Free(_ixScores);
        }
        _ixScores = scores;
        _ixLd = ld;
        _ixScoreRows = rows;
        _graphReady = false;
    }

    // Bytes of a layer's index keys (one row per position) and block keys (one row per block).
    private static long IndexKeyBytes(IndexDevice ix, long positions) => positions * ix.Op.HeadDim * 4L;
    private static long IndexBlockBytes(IndexDevice ix, long positions) => (positions / ix.Ratio) * ix.Op.HeadDim * 4L;

    /// <summary>Grows the sequence's index keys and block keys with its KV caches, keeping its rows.</summary>
    private void GrowIndex(GpuSequence seq, int capacity)
    {
        if (!HasIndex || capacity <= seq.IxCapacity)
        {
            return;
        }
        seq.IxKeys ??= new IntPtr[seq.Slots];
        seq.IxBlocks ??= new IntPtr[seq.Slots];
        for (int i = 0; i < seq.Slots; i++)
        {
            if (Slot(i).Index is not { } ix)
            {
                continue;
            }
            var keys = Alloc(IndexKeyBytes(ix, capacity));
            var blocks = Alloc(IndexBlockBytes(ix, capacity) + ix.Op.HeadDim * 4L);
            if (seq.IxKeys[i] != IntPtr.Zero)
            {
                long used = IndexKeyBytes(ix, seq.Position), usedBlocks = IndexBlockBytes(ix, seq.Position);
                if (used > 0)
                {
                    Check(Native.amqe_copy_async(_engine, keys, seq.IxKeys[i], (nuint)used, 3), "index grow");
                }
                if (usedBlocks > 0)
                {
                    Check(Native.amqe_copy_async(_engine, blocks, seq.IxBlocks[i], (nuint)usedBlocks, 3), "index grow");
                }
                Check(Native.amqe_sync(_engine), "index grow");
                Free(seq.IxKeys[i]);
                Free(seq.IxBlocks[i]);
            }
            seq.IxKeys[i] = keys;
            seq.IxBlocks[i] = blocks;
        }
        if (_mtp?.Layer?.Index is { } mix)
        {
            // The drafter's layer keeps its own index rows, one per position like its KV rows.
            var keys = Alloc(IndexKeyBytes(mix, capacity));
            var blocks = Alloc(IndexBlockBytes(mix, capacity) + mix.Op.HeadDim * 4L);
            if (seq.MtpIxKeys != IntPtr.Zero)
            {
                long used = IndexKeyBytes(mix, seq.Position), usedBlocks = IndexBlockBytes(mix, seq.Position);
                if (used > 0)
                {
                    Check(Native.amqe_copy_async(_engine, keys, seq.MtpIxKeys, (nuint)used, 3), "index grow");
                }
                if (usedBlocks > 0)
                {
                    Check(Native.amqe_copy_async(_engine, blocks, seq.MtpIxBlocks, (nuint)usedBlocks, 3), "index grow");
                }
                Check(Native.amqe_sync(_engine), "index grow");
                Free(seq.MtpIxKeys);
                Free(seq.MtpIxBlocks);
            }
            seq.MtpIxKeys = keys;
            seq.MtpIxBlocks = blocks;
        }
        seq.IxCapacity = capacity;
        EnsureIndexScores(capacity);
    }

    /// <summary>The fork's index rows: the source's up to <paramref name="at"/>.</summary>
    private void ForkIndex(GpuSequence source, GpuSequence seq, int at)
    {
        // A prefix goes with the rows it stands on (a fork before its end holds part of one, which is kept by no query).
        int prefix = at >= source.SparsePrefix ? source.SparsePrefix : 0;
        if (seq.SparsePrefix != prefix)
        {
            seq.SparsePrefix = prefix;
            _graphReady = false;   // a captured pass holds its sequences' list widths
        }
        if (!HasIndex)
        {
            return;
        }
        for (int i = 0; i < source.Slots; i++)
        {
            if (Slot(i).Index is not { } ix)
            {
                continue;
            }
            long keys = IndexKeyBytes(ix, at), blocks = IndexBlockBytes(ix, at);
            if (keys > 0)
            {
                Check(Native.amqe_copy_async(_engine, seq.IxKeys![i], source.IxKeys![i], (nuint)keys, 3), "fork");
            }
            if (blocks > 0)
            {
                Check(Native.amqe_copy_async(_engine, seq.IxBlocks![i], source.IxBlocks![i], (nuint)blocks, 3), "fork");
            }
        }
        if (_mtp?.Layer?.Index is { } mix && source.MtpIxKeys != IntPtr.Zero && seq.MtpIxKeys != IntPtr.Zero)
        {
            long keys = IndexKeyBytes(mix, at), blocks = IndexBlockBytes(mix, at);
            if (keys > 0)
            {
                Check(Native.amqe_copy_async(_engine, seq.MtpIxKeys, source.MtpIxKeys, (nuint)keys, 3), "fork");
            }
            if (blocks > 0)
            {
                Check(Native.amqe_copy_async(_engine, seq.MtpIxBlocks, source.MtpIxBlocks, (nuint)blocks, 3), "fork");
            }
        }
    }

    /// <summary>Bytes a saved mark at <paramref name="at"/> holds for layer i's indexer (0 without one).</summary>
    private long IndexMarkBytes(int i, long at) =>
        Slot(i).Index is { } ix ? IndexKeyBytes(ix, at) + IndexBlockBytes(ix, at) : 0;

    /// <summary>Layer i's index rows from <paramref name="from"/> to the mark, through <paramref name="io"/> (a save
    /// writes them, a restore reads them back), after the layer's KV rows. The block <paramref name="from"/> falls in
    /// is among them once it is complete: a sequence that stands there does not have it.</summary>
    private void IndexMarkRows(GpuSequence seq, int i, long from, long at, Action<IntPtr, long> io)
    {
        if (Slot(i).Index is not { } ix)
        {
            return;
        }
        long keys = IndexKeyBytes(ix, from), blocks = IndexBlockBytes(ix, from);
        io(seq.IxKeys![i] + (nint)keys, IndexKeyBytes(ix, at) - keys);
        io(seq.IxBlocks![i] + (nint)blocks, IndexBlockBytes(ix, at) - blocks);
    }

    /// <summary>What a saved mark's index rows depend on, for <see cref="MarkGeometry"/> ("" without an indexer).</summary>
    private string IndexGeometry()
    {
        if (!HasIndex)
        {
            return "";
        }
        var sb = new System.Text.StringBuilder(";ix");
        foreach (var layer in _layers)
        {
            sb.Append(layer.Index is { } ix ? $"{ix.Op.HeadDim}/{ix.Ratio}" : "-").Append(',');
        }
        return sb.ToString();
    }

    /// <summary>Device bytes a sequence's index rows take at its capacity.</summary>
    private long IndexDeviceBytes(GpuSequence seq)
    {
        long bytes = 0;
        for (int i = 0; HasIndex && i < seq.Slots; i++)
        {
            if (Slot(i).Index is { } ix && seq.IxKeys?[i] is { } k && k != IntPtr.Zero)
            {
                bytes += IndexKeyBytes(ix, seq.IxCapacity) + IndexBlockBytes(ix, seq.IxCapacity) + ix.Op.HeadDim * 4L;
            }
        }
        return bytes;
    }

    /// <summary>A batch's index pointers, where amqe_index_prep_batch and amqe_index_select read them.</summary>
    private void UploadIndexTable(GpuSequence[] batch)
    {
        if (!HasIndex)
        {
            return;
        }
        var table = new long[SlotCount * IxTableKinds * MaxBatch];
        for (int i = 0; i < SlotCount; i++)
        {
            if (Slot(i).Index is not { } ix)
            {
                continue;
            }
            for (int r = 0; r < batch.Length && i < batch[r].Slots; r++)
            {
                int at = i * IxTableKinds * MaxBatch + r;
                table[at] = batch[r].IxKeys![i];
                table[at + MaxBatch] = batch[r].IxBlocks![i];
                table[at + 2 * MaxBatch] = IndexFreq(ix, batch[r]);
            }
        }
        var handle = GCHandle.Alloc(table, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_upload(_engine, _ixTable, handle.AddrOfPinnedObject(), (nuint)(table.Length * 8)), "index table");
        }
        finally
        {
            handle.Free();
        }
        if (_ixPrefix != IntPtr.Zero && PassPrefix(batch, null) > 0)
        {
            // Each row's prefix, where a batch's selection and attention read it (only a batch with one reads it).
            var prefixes = new int[MaxBatch];
            for (int r = 0; r < batch.Length; r++)
            {
                prefixes[r] = batch[r].SparsePrefix;
            }
            Upload(_ixPrefix, prefixes);
        }
    }

    private IntPtr IxTable(int layer, int kind) => _ixTable + (layer * IxTableKinds + kind) * MaxBatch * 8;

    /// <summary>
    /// Layer i's attention with its indexer over the rows (one sequence's, or one row each of a
    /// batch): the KV prep as for any attention, the indexer's prep, the selection of each row's
    /// blocks into <c>_ixSel</c>, and the attention over them into <c>_ctx</c>.
    /// <paramref name="hIn"/> is the attention's input, normed by <paramref name="inNorm"/> when given.
    /// </summary>
    private void IndexedAttention(LayerDevice l, int i, GpuSequence[] seqs, int rows, IntPtr hIn,
        (IntPtr, IntPtr, float, float, int)? inNorm, int qkvWidth, KvTarget? kv = null)
    {
        IndexedPrep(l, i, seqs, rows, qkvWidth, kv);
        IndexSelect(l, i, seqs, rows, hIn, inNorm, kv);
        BlockAttention(l, i, seqs, rows, _ixSel, _ctx, kv);
    }

    /// <summary>The attention's q/k/v prep from <c>_proj</c> (norms, rotary, the KV rows appended),
    /// as for any attention, before the attention over the block lists.</summary>
    private void IndexedPrep(LayerDevice l, int i, GpuSequence[] seqs, int rows, int qkvWidth, KvTarget? kv = null)
    {
        var attn = l.Plan.Attention!;
        bool batch = seqs.Length > 1 && !Segmented;
        IntPtr qNormW = l.QNormRow ? IntPtr.Zero : l.QNormW, kNormW = l.KNormRow ? IntPtr.Zero : l.KNormW;
        int rope = l.InvFreq != IntPtr.Zero ? 1 : 0;
        if (batch)
        {
            Check(Native.amqe_attn_prep_batch(_engine, _proj, qkvWidth, rows, attn.NumQHeads, attn.NumKvHeads, attn.HeadDim,
                attn.OutputGate ? 1 : 0, _q, _gate, Table(i, 0), Table(i, 1), Table(i, 2),
                qNormW, l.QNormOff, l.QNormEps, kNormW, l.KNormOff, l.KNormEps,
                Table(i, 5), l.RopePairs, l.RopeScale, attn.RopeInterleaved ? 1 : 0, rope, l.VNormEps), "attn prep");
        }
        else
        {
            long qRow = (long)attn.NumQHeads * attn.HeadDim * 4;
            for (int s = 0; s < seqs.Length; s++)
            {
                var seq = seqs[s];
                long at = SegAt(s);
                Check(Native.amqe_attn_prep(_engine, _proj + (nint)(at * qkvWidth * 4), qkvWidth, SegRows(s, rows), attn.NumQHeads, attn.NumKvHeads,
                    attn.HeadDim, attn.OutputGate ? 1 : 0, _q + (nint)(at * qRow), _gate + (nint)(at * qRow), kv?.K ?? seq.K[i], kv?.V ?? seq.V[i], kv?.Pos ?? seq.Pos,
                    qNormW, l.QNormOff, l.QNormEps, kNormW, l.KNormOff, l.KNormEps,
                    InvFreq(l, seq), l.RopePairs, l.RopeScale, attn.RopeInterleaved ? 1 : 0, rope, l.VNormEps), "attn prep");
            }
        }
    }

    // ── divided by head across nodes (docs/tensor-parallel.md, "Indexed attention, by head") ──
    //
    // The coordinator holds the indexer whole (uploaded by ShardUploadLayer whatever heads it
    // holds), keeps its rows per sequence, selects every row's blocks before the exchange and
    // sends the block lists as the mixer exchange's side data; each holder appends its heads' KV
    // and attends over the lists it is given. No holder runs an indexer or keeps its rows.

    /// <summary>Whether layer <paramref name="i"/>'s attention is divided by head under a
    /// selection made on the coordinator (a distributed engine only).</summary>
    private bool SelectedOnCoordinator(int i) => _shard is { } s && s.Plan.SelectsOnCoordinator(i, s.Full);

    /// <summary>The layer's index in the plan, or -1 (a drafter's layer).</summary>
    private int LayerIndexOf(LayerPlan lp)
    {
        for (int i = 0; i < _plan.Layers.Count; i++)
        {
            if (ReferenceEquals(_plan.Layers[i], lp))
            {
                return i;
            }
        }
        return -1;
    }

    /// <summary>Whether this engine uploads the indexer of a layer as it uploads the layer: not
    /// where the attention is divided under the coordinator's selection (the coordinator uploads
    /// it apart, <see cref="ShardUploadIndexer"/>; holders have none).</summary>
    private bool UploadsIndexerWith(LayerPlan lp) => _shard is null || LayerIndexOf(lp) is var i && (i < 0 || !SelectedOnCoordinator(i));

    /// <summary>A coordinator's indexer of a layer divided under its selection, from the full plan
    /// (it holds the indexer whatever heads of the layer it holds).</summary>
    private void ShardUploadIndexer(WeightLoader weights, ShardRole role, int i, LayerDevice ld)
    {
        if (role.IsCoordinator && SelectedOnCoordinator(i))
        {
            ld.Index = UploadIndexer(weights, role.Full.Layers[i].Attention!.Indexer!);
        }
    }

    /// <summary>The block lists' bytes in a divided layer's exchange over <paramref name="rows"/> rows.</summary>
    private long BlockListBytes(int i, int rows) => TpWire.BlockListBytes(rows, _shard!.Full.Layers[i].Attention!.Indexer!.BlockTopK);

    /// <summary>The indexer over the rows: its prep (queries, keys, the blocks they complete)
    /// and each row's block list into <c>_ixSel</c> ([rows x topK]). With <paramref name="prepOnly"/>
    /// (one sequence's rows, or segments) only the prep: the indexer's caches, no lists.</summary>
    private void IndexSelect(LayerDevice l, int i, GpuSequence[] seqs, int rows, IntPtr hIn,
        (IntPtr, IntPtr, float, float, int)? inNorm, KvTarget? kv = null, bool prepOnly = false)
    {
        var ix = l.Index!;
        var op = ix.Op;
        bool batch = seqs.Length > 1 && !Segmented;
        if (_visionPlan is { WholeImages: true } && seqs.Any(s => s.Images?.Any(i => !i.Virtual) == true))
        {
            // Image rows that see the rest of their image are not what block selection judges.
            // Causal image rows are: their multi-axis positions reach the indexer as they reach attention.
            throw new UnsupportedOperatorException("block-sparse attention over images whose rows see the whole image");
        }
        int hd = op.HeadDim, rope = ix.InvFreq != IntPtr.Zero ? 1 : 0;
        float eps = (float)op.Eps, scale = (float)(1.0 / Math.Sqrt(hd));
        Linear(ix.Qk, hIn, _hidden, rows, _ixProj, ix.Width, IntPtr.Zero, norm: inNorm, what: "indexer");
        // Lists of topK plus a prefix's blocks: a pass's at the widest stride of its sequences, each its own width.
        int most = PassPrefix(seqs, kv), stride = ListWidth(op, most);
        if (batch)
        {
            Check(IndexNative.amqe_index_prep_batch(_engine, _ixProj, ix.Width, rows, op.Heads, hd, _ixQ,
                IxTable(i, 0), IxTable(i, 1), Table(i, 2), ix.Ratio, ix.QNormW, ix.KNormW, op.NormWeightOffset, eps,
                IxTable(i, 2), ix.RopePairs, ix.RopeScale, op.RopeInterleaved ? 1 : 0, rope), "index prep");
            Check(IndexNative.amqe_index_select_prefixed(_engine, _ixQ, op.Heads, hd, IntPtr.Zero, IxTable(i, 1), IntPtr.Zero, Table(i, 2),
                0, rows, ix.Ratio, ix.TopK, scale, _ixScores, _ixLd, _ixSel, 0, most > 0 ? _ixPrefix : IntPtr.Zero, stride), "index select");
            return;
        }
        for (int s = 0; s < seqs.Length; s++)
        {
            // Each sequence's rows over its own index keys; r0 counts from its segment's first row.
            var seq = seqs[s];
            long at = SegAt(s);
            int segRows = SegRows(s, rows);
            int prefix = kv is null ? seq.SparsePrefix : 0, width = ListWidth(op, prefix);
            IntPtr ixQ = _ixQ + (nint)(at * op.Heads * hd * 4), ixSel = _ixSel + (nint)(at * stride * 4);
            Check(IndexNative.amqe_index_prep(_engine, _ixProj + (nint)(at * ix.Width * 4), ix.Width, segRows, op.Heads, hd, ixQ,
                kv?.IxKeys ?? seq.IxKeys![i], kv?.IxBlocks ?? seq.IxBlocks![i], kv?.Pos ?? seq.Pos, ix.Ratio, ix.QNormW, ix.KNormW, op.NormWeightOffset, eps,
                IndexFreq(ix, seq), ix.RopePairs, ix.RopeScale, op.RopeInterleaved ? 1 : 0, rope), "index prep");
            for (int r0 = 0; r0 < segRows && !prepOnly; r0 += _ixScoreRows)
            {
                int n = Math.Min(_ixScoreRows, segRows - r0);
                if (segRows > 8 && _ixScoreTmp != IntPtr.Zero)
                {
                    // A prompt chunk: the scores through one GEMM (GpuEngine.LongContext.cs).
                    int rc = IndexNative.amqe_index_select_rows_prefixed(_engine, ixQ + (nint)((long)r0 * op.Heads * hd * 4), op.Heads, hd,
                        kv?.IxBlocks ?? seq.IxBlocks![i], kv?.Pos ?? seq.Pos, kv?.HostPos ?? seq.Position, r0, n, ix.Ratio, ix.TopK, scale,
                        _ixScores, _ixLd, ixSel + (nint)((long)r0 * width * 4), _ixScoreTmp, IxScoreBudget, prefix, width);
                    if (rc != -200)
                    {
                        Check(rc, "index select");
                        continue;
                    }
                }
                Check(IndexNative.amqe_index_select_prefixed(_engine, ixQ + (nint)((long)r0 * op.Heads * hd * 4), op.Heads, hd,
                    kv?.IxBlocks ?? seq.IxBlocks![i], IntPtr.Zero, kv?.Pos ?? seq.Pos, IntPtr.Zero, r0, n, ix.Ratio, ix.TopK, scale,
                    _ixScores, _ixLd, ixSel + (nint)((long)r0 * width * 4), prefix, IntPtr.Zero, width), "index select");
            }
        }
        if (_probeFrom >= 0 && kv is null && BlockListProbe is { } probe)
        {
            // Prompt chunks only: never inside a captured graph.
            var lists = new int[rows * stride];
            Download(lists, _ixSel);
            probe(i, _probeFrom, lists);
        }
    }

    /// <summary>Research and test hook: when set, every block-sparse layer hands out its block
    /// lists as a prompt chunk runs (layer, position of the chunk's first row, [rows x topK]
    /// block indices, ascending, -1 past a row's count). Not called for decode steps or verifies.
    /// A sequence under a prefix of P rows lists [rows x (topK + P / ratio)]: the prefix's blocks
    /// first, then those chosen after them.</summary>
    public Action<int, int, int[]>? BlockListProbe { get; set; }

    /// <summary>Prompt chunks of block-sparse layers through the cuBLAS attention with a block
    /// mask (<c>AMQE_BLOCK_ROWS=0</c> keeps them on the block kernel).</summary>
    private static readonly bool BlockRowsAttention = Environment.GetEnvironmentVariable("AMQE_BLOCK_ROWS") is not "0";

    /// <summary>Past this many positions a prompt chunk's block-sparse attention takes the block
    /// kernel, whose work stays at the budget while the dense scores grow with the span
    /// (<c>AMQE_BLOCK_ROWS_KEYS</c>).</summary>
    private static readonly int BlockRowsMaxKeys =
        int.TryParse(Environment.GetEnvironmentVariable("AMQE_BLOCK_ROWS_KEYS"), out int k) && k > 0 ? k : 65536;

    /// <summary>The layer's attention (of the heads this engine holds) over each row's block
    /// list in <paramref name="sel"/>, from <c>_q</c> (and <c>_gate</c>) into <paramref name="ctx"/>.</summary>
    private void BlockAttention(LayerDevice l, int i, GpuSequence[] seqs, int rows, IntPtr sel, IntPtr ctx, KvTarget? kv = null)
    {
        var attn = l.Plan.Attention!;
        var ix = attn.Indexer!;   // its geometry: a node attending under another's selection holds no indexer
        int topK = ix.BlockTopK, ratio = ix.CompressRatio;
        float softcap = attn.LogitSoftcapping ?? 0f;
        long qRow = (long)attn.NumQHeads * attn.HeadDim * 4;
        int most = PassPrefix(seqs, kv), stride = ListWidth(ix, most);   // as IndexSelect lays the lists out
        if (seqs.Length > 1 && !Segmented)
        {
            Check(IndexNative.amqe_block_attention_prefixed(_engine, _q, IntPtr.Zero, IntPtr.Zero, Table(i, 0), Table(i, 1),
                attn.OutputGate ? _gate : IntPtr.Zero, ctx, IntPtr.Zero, Table(i, 2), 0, rows,
                attn.NumQHeads, attn.NumKvHeads, attn.HeadDim, (float)attn.ScoreScale, softcap, sel, stride, ratio, _ixPart,
                most > 0 ? _ixPrefix : IntPtr.Zero, topK), "block attention");
            return;
        }
        for (int s = 0; s < seqs.Length; s++)
        {
            var seq = seqs[s];
            long first = SegAt(s);
            int segRows = SegRows(s, rows);
            // This sequence's lists: topK plus its prefix's blocks wide, which every kernel below reads as a list of topK.
            int width = ListWidth(ix, kv is null ? seq.SparsePrefix : 0);
            IntPtr segSel = sel + (nint)(first * stride * 4);
            if (segRows > 8 && RowsAttention && BlockRowsAttention)
            {
                // A prompt chunk: dense scores through cuBLAS, each row masked to its listed blocks
                // and tail in the softmax. The same keys as the block kernel, on tensor cores, and
                // far faster while the span is short enough for every key's score to be cheap.
                int pos0 = kv?.HostPos ?? RowOf(seq, i);
                if (BoundedBlockAttention(l, i, seq, first, segRows, pos0, segSel, width, ctx, kv))
                {
                    continue;   // each row over its own listed keys (GpuEngine.LongContext.cs)
                }
                if (pos0 + segRows <= Math.Min(IndexNative.amqe_block_list_keys(ratio), BlockRowsMaxKeys))
                {
                    nint at = (nint)(first * qRow);
                    Check(IndexNative.amqe_set_block_list(_engine, segSel, width, ratio), "block attention");
                    int rc = Native.amqe_attention_rows(_engine, _q + at, kv?.K ?? seq.K[i], kv?.V ?? seq.V[i],
                        attn.OutputGate ? _gate + at : IntPtr.Zero, ctx + at, pos0, segRows,
                        attn.NumQHeads, attn.NumKvHeads, attn.HeadDim, (float)attn.ScoreScale, softcap, 0, LayerExact(seq, i));
                    Check(IndexNative.amqe_set_block_list(_engine, IntPtr.Zero, 0, 0), "block attention");
                    if (rc != -200)
                    {
                        Check(rc, "block attention");
                        continue;
                    }
                }
            }
            for (int r0 = 0; r0 < segRows; r0 += _ixAttnRows)
            {
                int n = Math.Min(_ixAttnRows, segRows - r0);
                nint at = (nint)((first + r0) * qRow);
                Check(IndexNative.amqe_block_attention(_engine, _q + at, kv?.K ?? seq.K[i], kv?.V ?? seq.V[i], IntPtr.Zero, IntPtr.Zero,
                    attn.OutputGate ? _gate + at : IntPtr.Zero, ctx + at, kv?.Pos ?? seq.Pos, IntPtr.Zero, r0, n,
                    attn.NumQHeads, attn.NumKvHeads, attn.HeadDim, (float)attn.ScoreScale, softcap,
                    segSel + (nint)((long)r0 * width * 4), width, ratio, _ixPart), "block attention");
            }
        }
    }

    private static class IndexNative
    {
        private const string Lib = "amql_cuda";

        [DllImport(Lib)]
        public static extern int amqe_index_prep(IntPtr e, IntPtr proj, int ldp, int rows, int heads, int d,
            IntPtr q, IntPtr keys, IntPtr blocks, IntPtr pos, int ratio,
            IntPtr qNormW, IntPtr kNormW, float normOff, float normEps,
            IntPtr invFreq, int pairs, double ropeScale, int interleaved, int rope);

        [DllImport(Lib)]
        public static extern int amqe_index_prep_batch(IntPtr e, IntPtr proj, int ldp, int batch, int heads, int d,
            IntPtr q, IntPtr keyTab, IntPtr blockTab, IntPtr poss, int ratio,
            IntPtr qNormW, IntPtr kNormW, float normOff, float normEps,
            IntPtr freqTab, int pairs, double ropeScale, int interleaved, int rope);

        [DllImport(Lib)]
        public static extern int amqe_index_select(IntPtr e, IntPtr q, int heads, int d,
            IntPtr blocks, IntPtr blockTab, IntPtr pos, IntPtr poss, int row0, int rows,
            int ratio, int topK, float scale, IntPtr scores, long ldScores, IntPtr sel);

        [DllImport(Lib)]
        public static extern int amqe_index_select_prefixed(IntPtr e, IntPtr q, int heads, int d,
            IntPtr blocks, IntPtr blockTab, IntPtr pos, IntPtr poss, int row0, int rows,
            int ratio, int topK, float scale, IntPtr scores, long ldScores, IntPtr sel, int prefix, IntPtr prefixTab, int width);

        [DllImport(Lib)]
        public static extern int amqe_index_select_rows_prefixed(IntPtr e, IntPtr q, int heads, int d, IntPtr blocks,
            IntPtr pos, int pos0, int row0, int rows, int ratio, int topK, float scale,
            IntPtr scores, long ldScores, IntPtr sel, IntPtr tmp, long tmpFloats, int prefix, int width);

        [DllImport(Lib)]
        public static extern int amqe_index_select_rows(IntPtr e, IntPtr q, int heads, int d, IntPtr blocks,
            IntPtr pos, int pos0, int row0, int rows, int ratio, int topK, float scale,
            IntPtr scores, long ldScores, IntPtr sel, IntPtr tmp, long tmpFloats);

        [DllImport(Lib)]
        public static extern int amqe_block_rows_attention(IntPtr e, IntPtr q, IntPtr kCache, IntPtr vCache,
            IntPtr gate, IntPtr output, int pos0, int rows, int hq, int hkv, int d, float scale, float softcap, int exact,
            IntPtr sel, int topK, int ratio, int tile, IntPtr scratch, long scratchFloats);

        [DllImport(Lib)]
        public static extern int amqe_block_rows_tiled(IntPtr e, IntPtr q, IntPtr kCache, IntPtr vCache,
            IntPtr gate, IntPtr output, int pos0, int rows, int hq, int hkv, int d, float scale, float softcap, int exact,
            IntPtr sel, int topK, int ratio);

        [DllImport(Lib)]
        public static extern int amqe_block_rows_listed(IntPtr e, IntPtr q, IntPtr kCache, IntPtr vCache,
            IntPtr gate, IntPtr output, int pos0, int rows, int hq, int hkv, int d, float scale, float softcap, int exact,
            IntPtr sel, int topK, int ratio);

        [DllImport(Lib)] public static extern int amqe_set_block_list(IntPtr e, IntPtr sel, int topK, int ratio);
        [DllImport(Lib)] public static extern int amqe_block_list_keys(int ratio);

        [DllImport(Lib)]
        public static extern long amqe_block_attention_part(int rows, int hq, int d, int topK, int ratio);

        [DllImport(Lib)]
        public static extern int amqe_block_attention(IntPtr e, IntPtr q, IntPtr kCache, IntPtr vCache,
            IntPtr kCaches, IntPtr vCaches, IntPtr gate, IntPtr output,
            IntPtr pos, IntPtr poss, int row0, int rows, int hq, int hkv, int d,
            float scale, float softcap, IntPtr sel, int topK, int ratio, IntPtr part);

        [DllImport(Lib)]
        public static extern int amqe_block_attention_prefixed(IntPtr e, IntPtr q, IntPtr kCache, IntPtr vCache,
            IntPtr kCaches, IntPtr vCaches, IntPtr gate, IntPtr output,
            IntPtr pos, IntPtr poss, int row0, int rows, int hq, int hkv, int d,
            float scale, float softcap, IntPtr sel, int topK, int ratio, IntPtr part, IntPtr prefixTab, int budget);
    }
}
