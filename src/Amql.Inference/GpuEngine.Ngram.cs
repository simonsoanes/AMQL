using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Inference;

// ── the hashed n-gram embedding (PLE) on the device ────────────────────────
//
// Qwen4's second-layer embedding: hashed n-gram rows gathered from a sharded
// table, projected to a value and one key per residual stream; the normalised
// streams gate the value, and a dilated depthwise conv adds local context. The
// mathematics is GenericRuntime.HyperConnection.cs's RunNgramEmbedding, to
// rounding. The hash (NgramHashing's 64-bit integer arithmetic) runs on the
// device over a per-sequence token history, so decode graphs capture as before;
// the table shards are uploaded as ordinary device matrices. A table that would
// take more than half the device's free memory, or is stored 4-bit or 8-bit,
// stays in the container: each pass the device hashes, the host reads just the
// rows those ids name (WeightLoader.ReadRows, widened to f32) and uploads them.
// That pass waits for the device mid-way, so its steps run uncaptured.

public sealed partial class GpuEngine
{
    private const int NgTableKinds = 2;   // token histories, conv histories
    private IntPtr _ngTable;
    private IntPtr _ngIds, _ngEmbed, _ngKey, _ngValue, _ngGated, _ngConvIn;
    private int _ngHeads, _ngEmbedDim;
    private WeightLoader? _ngWeights;   // set when some layer's table stays on the host

    // The pass's hashes ran at its start (Forward), a mark recorded after them:
    // the host's row read waits on the mark alone while the device runs on.
    private bool _ngramHashed;

    /// <summary>Keep every n-gram table on the host whatever its size (tests).</summary>
    public static bool NgramTablesOnHost { get; set; }

    private WeightLoader? _ngWeightSource;
    private readonly List<IntPtr> _ngPinned = [];   // pinned, device-mapped host tables (freed with the engine)

    /// <summary>True when an n-gram table is read from the host each pass: steps then run uncaptured.</summary>
    private bool NgramOnHost => _ngWeights is not null;

    /// <summary>One layer's n-gram embedding: its projections, norms, conv,
    /// hash constants and table shards on the device.</summary>
    private sealed class NgramDevice
    {
        public required NgramEmbeddingOp Op { get; init; }
        public required DeviceMatrix KeyProj { get; init; }
        public required DeviceMatrix ValueProj { get; init; }
        public required IntPtr NormKey { get; init; }
        public required IntPtr NormQuery { get; init; }
        public required IntPtr NormConv { get; init; }
        public required IntPtr ConvW { get; init; }
        public required IntPtr Mult { get; init; }        // n int64 multipliers
        public required IntPtr Sizes { get; init; }       // heads int64 vocab sizes
        public required IntPtr Offsets { get; init; }     // heads int64 table offsets
        public required IntPtr ShardStarts { get; init; } // shards int64 first rows
        public required IntPtr Tables { get; init; }      // the shards' addresses (device or mapped host)
        public bool OnHost { get; set; }                  // read by the host each pass (steps uncaptured)
        public int WType { get; set; } = -1;              // the rows' form (amqe_ngram_row_bytes): 0 BF16, 1 f32, 5 Q8, 6 NVFP4
        public string Placement { get; set; } = "";       // where the table went, for the load report
        // What a later generation of the same weights reads the table from instead of loading it again
        // (GpuEngine.NgramPlace.cs): the shards' addresses, the device allocations or pinned host blocks under them
        // and the rows each was loaded with.
        public IntPtr[] Addresses { get; set; } = [];
        public (IntPtr Ptr, long Bytes)[] DeviceTables { get; set; } = [];
        public IntPtr[] PinnedTables { get; set; } = [];
        public long[] ShardRows { get; set; } = [];
        public long TokBytes { get; init; }               // (n-1) ints
        public long ConvBytes { get; init; }              // (kernel-1)·n · width floats
        public int N { get; init; }
        public int Heads { get; init; }
        public int PerNgram { get; init; }
        public int Eos { get; init; }
        public int RowWidth { get; init; }
        public int EmbedDim { get; init; }
        public int Kernel { get; init; }
        public int Width { get; init; }
    }

    private NgramDevice UploadNgram(WeightLoader weights, NgramEmbeddingOp op)
    {
        var surface = op.Surface;
        int n = surface.NgramSize, heads = surface.NgramHeads, perNgram = surface.HeadsPerNgram;
        if (n < 2 || n > 16)
        {
            throw new UnsupportedOperatorException($"n-gram size {n} outside the device hash (2 to 16)");
        }
        if (op.TokenClass is not null || surface.Unbounded || op.InputQuant is not null || surface.ConvKernel < 1)
        {
            throw new UnsupportedOperatorException(
                "an n-gram table hashed over token classes or across document ends, with rounded rows or without its convolution, outside mixed residual streams");
        }
        var layout = NgramHashing.For(surface, op.PleIndex);
        // The table itself is placed after every other weight (PlaceNgramTables), when the
        // device's free memory says what is left for it.
        _ngWeightSource = weights;
        _ngHeads = Math.Max(_ngHeads, heads);
        _ngEmbedDim = Math.Max(_ngEmbedDim, surface.EmbedDim);
        int width = op.Width;
        return new NgramDevice
        {
            Op = op,
            KeyProj = Matrix(weights, op.KeyProj, width, surface.EmbedDim, project: true),
            ValueProj = Matrix(weights, op.ValueProj, op.HiddenSize, surface.EmbedDim, project: true),
            NormKey = Vector(weights, op.NormKey, width),
            NormQuery = Vector(weights, op.NormQuery, width),
            NormConv = Vector(weights, op.NormConv, width),
            ConvW = Vector(weights, op.Conv, width * surface.ConvKernel),
            Mult = UploadLongs(layout.Multipliers),
            Sizes = UploadLongs(layout.HeadVocabSizes),
            Offsets = UploadLongs(layout.HeadOffsets),
            ShardStarts = UploadLongs(op.ShardStarts.ToArray()),
            Tables = Alloc(op.Shards.Count * 8L),
            TokBytes = (n - 1) * 4L,
            ConvBytes = (long)(surface.ConvKernel - 1) * n * width * 4,
            N = n,
            Heads = heads,
            PerNgram = perNgram,
            Eos = surface.EosTokenId,
            RowWidth = op.RowWidth,
            EmbedDim = surface.EmbedDim,
            Kernel = surface.ConvKernel,
            Width = width,
        };
    }

    private IntPtr UploadLongs(long[] values)
    {
        var ptr = Alloc(values.Length * 8L);
        var handle = System.Runtime.InteropServices.GCHandle.Alloc(values, System.Runtime.InteropServices.GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_upload(_engine, ptr, handle.AddrOfPinnedObject(), (nuint)(values.Length * 8)), "longs");
        }
        finally
        {
            handle.Free();
        }
        return ptr;
    }

    private IntPtr UploadPointers(IntPtr[] values)
    {
        var ptr = Alloc(values.Length * 8L);
        var handle = System.Runtime.InteropServices.GCHandle.Alloc(values, System.Runtime.InteropServices.GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_upload(_engine, ptr, handle.AddrOfPinnedObject(), (nuint)(values.Length * 8)), "pointers");
        }
        finally
        {
            handle.Free();
        }
        return ptr;
    }

    /// <summary>The batch's n-gram histories where the batched kernels read them.</summary>
    private void UploadNgramTable(GpuSequence[] batch)
    {
        if (_ngTable == IntPtr.Zero)
        {
            return;
        }
        var table = new long[_layers.Length * NgTableKinds * MaxBatch];
        for (int i = 0; i < _layers.Length; i++)
        {
            for (int r = 0; r < batch.Length; r++)
            {
                int at = i * NgTableKinds * MaxBatch + r;
                table[at] = batch[r].NgramTok[i];
                table[at + MaxBatch] = batch[r].NgramConv[i];
            }
        }
        var handle = System.Runtime.InteropServices.GCHandle.Alloc(table, System.Runtime.InteropServices.GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_upload(_engine, _ngTable, handle.AddrOfPinnedObject(), (nuint)(table.Length * 8)), "ngram table");
        }
        finally
        {
            handle.Free();
        }
    }

    private IntPtr NgTable(int layer, int kind) => _ngTable + (layer * NgTableKinds + kind) * MaxBatch * 8;

    /// <summary>One layer's n-gram embedding, added to every residual stream in
    /// <summary>The pass's n-gram ids: each sequence's rows hashed over its own
    /// history. Runs at the pass's start when a table is on the host (the read
    /// of its rows then overlaps the layers before the gather), else in place.</summary>
    private void NgramHash(LayerDevice l, int i, GpuSequence[] seqs, int rows, bool snap)
    {
        var ng = l.Ngram!;
        bool batch = seqs.Length > 1 && !Segmented;
        int seqCount = batch ? rows : 1;
        int rowsPerSeq = batch ? 1 : rows;
        IntPtr tok = batch ? NgTable(i, 0) : seqs[0].NgramTok[i];
        if (Segmented)
        {
            // Each sequence's rows hash over its own history; a verify keeps each row's
            // history beside it, so accepting a prefix restores the state there.
            for (int s = 0; s < seqs.Length; s++)
            {
                long at = SegAt(s);
                Check(Native.amqe_ngram_hash(_engine, _tokens + (nint)(at * 4), seqs[s].NgramTok[i], 0, ng.Mult, ng.Sizes, ng.Offsets,
                    ng.N, ng.PerNgram, ng.Heads, ng.Eos, 1, SegRows(s, rows), _ngIds + (nint)(at * ng.Heads * 8),
                    snap ? seqs[s].SnapNgramTok![i] : IntPtr.Zero), "ngram hash");
            }
        }
        else
        {
            Check(Native.amqe_ngram_hash(_engine, _tokens, tok, batch ? 1 : 0, ng.Mult, ng.Sizes, ng.Offsets,
                ng.N, ng.PerNgram, ng.Heads, ng.Eos, seqCount, rowsPerSeq, _ngIds,
                snap ? seqs[0].SnapNgramTok![i] : IntPtr.Zero), "ngram hash");
        }
    }

    /// <c>_x</c> before the mixer's gated read. A batch step: row r is sequence
    /// r's one token; otherwise the rows are one sequence's pass.</summary>
    private void NgramEmbed(LayerDevice l, int i, GpuSequence[] seqs, int rows, bool snap)
    {
        var ng = l.Ngram!;
        bool batch = seqs.Length > 1 && !Segmented;
        bool segmented = Segmented;
        int seqCount = batch ? rows : 1;
        int rowsPerSeq = batch ? 1 : rows;
        IntPtr conv = batch ? NgTable(i, 1) : seqs[0].NgramConv[i];
        float off = ng.Op.NormWeightOffset;
        float eps = (float)ng.Op.Eps;
        if (!_ngramHashed)
        {
            NgramHash(l, i, seqs, rows, snap);
        }
        if (ng.OnHost)
        {
            GatherFromHost(ng, rows);
        }
        else
        {
            Check(Native.amqe_ngram_gather(_engine, _ngIds, ng.Tables, ng.WType, ng.ShardStarts, ng.Op.Shards.Count,
                rows, ng.Heads, ng.RowWidth, _ngEmbed), "ngram gather");
        }
        Linear(ng.KeyProj, _ngEmbed, ng.EmbedDim, rows, _ngKey, ng.Width, IntPtr.Zero, what: "ple key");
        Check(Native.amqe_norm_grouped(_engine, _ngKey, ng.Width, _ngKey, ng.Width, rows, ng.Width, _hidden, ng.NormKey, off, eps), "ple key norm");
        Linear(ng.ValueProj, _ngEmbed, ng.EmbedDim, rows, _ngValue, _hidden, IntPtr.Zero, what: "ple value");
        Check(Native.amqe_norm_grouped(_engine, _x, _resWidth, _ngConvIn, _resWidth, rows, _resWidth, _hidden, ng.NormQuery, off, eps), "ple query norm");
        Check(Native.amqe_ngram_gate(_engine, _ngKey, _ngConvIn, _ngValue, _ngGated, rows, _streams, _hidden), "ple gate");
        // The conv reads the normalised gated value; its silu joins the pre-norm one.
        Check(Native.amqe_norm_grouped(_engine, _ngGated, ng.Width, _ngConvIn, ng.Width, rows, ng.Width, _hidden, ng.NormConv, off, eps), "ple conv norm");
        if (segmented)
        {
            for (int s = 0; s < seqs.Length; s++)
            {
                nint at = (nint)((long)SegAt(s) * ng.Width * 4);
                Check(Native.amqe_ngram_conv(_engine, _ngConvIn + at, _ngGated + at, ng.ConvW, seqs[s].NgramConv[i], 0, 1, SegRows(s, rows),
                    ng.Width, ng.Kernel, ng.N, _ngGated + at, snap ? seqs[s].SnapNgramConv![i] : IntPtr.Zero), "ple conv");
            }
        }
        else
        {
            Check(Native.amqe_ngram_conv(_engine, _ngConvIn, _ngGated, ng.ConvW, conv, batch ? 1 : 0, seqCount, rowsPerSeq,
                ng.Width, ng.Kernel, ng.N, _ngGated, snap ? seqs[0].SnapNgramConv![i] : IntPtr.Zero), "ple conv");
        }
        Check(Native.amqe_add_scaled(_engine, _x, _ngGated, 1f, (long)rows * ng.Width), "ple add");
    }

    /// <summary>The hashed rows read from the container: waits for the hash,
    /// reads each id's row from the shard that holds it (one read per shard),
    /// and uploads them in the gather kernel's layout.</summary>
    private void GatherFromHost(NgramDevice ng, int rows)
    {
        int count = rows * ng.Heads;
        var ids = new long[count];
        // The hashes ran at the pass's start: wait on their mark alone, and read
        // the ids without dragging in the layers the device is running meanwhile.
        if (_ngramHashed)
        {
            Check(Native.amqe_stream_wait(_engine), "ngram ids");
        }
        else
        {
            Check(Native.amqe_sync(_engine), "ngram ids");
        }
        var idHandle = System.Runtime.InteropServices.GCHandle.Alloc(ids, System.Runtime.InteropServices.GCHandleType.Pinned);
        try
        {
            Check(_ngramHashed
                ? Native.amqe_download_now(_engine, idHandle.AddrOfPinnedObject(), _ngIds, (nuint)(count * 8L))
                : Native.amqe_download(_engine, idHandle.AddrOfPinnedObject(), _ngIds, (nuint)(count * 8L)), "ngram ids");
        }
        finally
        {
            idHandle.Free();
        }
        var starts = ng.Op.ShardStarts;
        int width = ng.RowWidth;
        var embed = new float[(long)count * width];
        var byShard = new List<int>[ng.Op.Shards.Count];
        for (int i = 0; i < count; i++)
        {
            int lo = 0, hi = starts.Count - 1;
            while (lo < hi)
            {
                int mid = (lo + hi + 1) / 2;
                if (starts[mid] <= ids[i]) lo = mid; else hi = mid - 1;
            }
            (byShard[lo] ??= []).Add(i);
        }
        for (int s = 0; s < byShard.Length; s++)
        {
            if (byShard[s] is not { } at)
            {
                continue;
            }
            var local = new long[at.Count];
            for (int k = 0; k < at.Count; k++)
            {
                local[k] = ids[at[k]] - starts[s];
            }
            var read = new float[(long)at.Count * width];
            _ngWeights!.ReadRows(ng.Op.Shards[s], local, read);
            for (int k = 0; k < at.Count; k++)
            {
                read.AsSpan(k * width, width).CopyTo(embed.AsSpan(at[k] * width, width));
            }
        }
        var handle = System.Runtime.InteropServices.GCHandle.Alloc(embed, System.Runtime.InteropServices.GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_upload(_engine, _ngEmbed, handle.AddrOfPinnedObject(), (nuint)(embed.LongLength * 4)), "ngram rows");
        }
        finally
        {
            handle.Free();
        }
    }
}
