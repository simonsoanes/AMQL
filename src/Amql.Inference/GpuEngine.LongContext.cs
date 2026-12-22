namespace Amql.Inference;

// Prompt chunks of block-sparse attention far into a sequence, and measuring how a chunk's
// cost grows with the context before it.
//
// A block-sparse layer's prompt chunk runs (GpuEngine.Indexed.cs) the indexer's scores, a
// top k per row, and the attention under the block lists. Over the whole span before the
// chunk, the scores of a dense attention grow with the context though each row reads a
// bounded budget of keys. Here instead:
//   - the indexer's block scores for a chunk are one FP32 GEMM over its rows and heads
//     (amqe_index_select_rows), not a kernel reading every block key again for each row;
//   - past BlockListedFrom positions each row attends over its own listed blocks and tail
//     only (amqe_block_rows_listed, one CTA per row and KV head, the group's query heads
//     together): a row's work is bounded by the budget, not the span.
//   - opt-in (BlockUnionFrom): tiles of rows each over the union of its rows' blocks and
//     tails, gathered into compact K and V for cuBLAS (amqe_block_rows_attention). The
//     unions of Qwen4's 512-block lists cover 60-90% of the span at 64-row tiles and about
//     3x a row's list at 16, so it measured no faster than the dense mask; kept for study.
// Each computes what the paths it replaces compute (the same block lists, the same keys,
// the same masked softmax), in another order of summation.
public sealed partial class GpuEngine
{
    /// <summary>Prompt chunks' block scores through one GEMM (<c>AMQE_INDEX_GEMM=0</c> keeps the scoring kernel).</summary>
    private static readonly bool IndexGemm = Environment.GetEnvironmentVariable("AMQE_INDEX_GEMM") is not "0";

    /// <summary>A prompt chunk of a block-sparse layer reaching past this many positions attends
    /// tile by tile over its rows' unions of blocks (<c>AMQE_BLOCK_UNION_FROM</c>; negative, the
    /// default, never). Tried after the listed attention.</summary>
    internal static int BlockUnionFrom { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("AMQE_BLOCK_UNION_FROM"), out int from) ? from : -1;

    /// <summary>A prompt chunk of a block-sparse layer reaching past this many positions attends
    /// row by row over each row's own listed keys (<c>AMQE_BLOCK_LISTED_FROM</c>; a negative value
    /// never). Below it the dense masked attention is faster: every row sees most of the span
    /// (Qwen4, 1,024-row chunks: 16.6 ms dense against 24.6 listed at 4K, 51.1 against 25.7 at 16K).</summary>
    public static int BlockListedFrom { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("AMQE_BLOCK_LISTED_FROM"), out int listedFrom) ? listedFrom : 8192;

    /// <summary>A prompt chunk of a block-sparse layer reaching past this many positions attends in tiles of
    /// 16 rows over their blocks on the tensor cores (<c>AMQE_BLOCK_TILED_FROM</c>; negative, never). Tried
    /// before the others, and only for an NVFP4 cache, which it was measured on: it decodes each row once for
    /// the KV head's query heads.</summary>
    internal static int BlockTiledFrom { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("AMQE_BLOCK_TILED_FROM"), out int tiledFrom) ? tiledFrom : 0;

    /// <summary>Chunks that attended in those tiles (for tests).</summary>
    internal long BlockTiledChunks { get; private set; }

    /// <summary>Rows a tile of the union attention takes (<c>AMQE_BLOCK_UNION_TILE</c>).</summary>
    internal static int BlockUnionTile { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("AMQE_BLOCK_UNION_TILE"), out int tile) && tile > 0 ? tile : 64;

    /// <summary>Scratch of the union attention, MB (<c>AMQE_BLOCK_UNION_MB</c>): its tiles run in
    /// as many groups as it takes to fit.</summary>
    private static readonly long BlockUnionBytes =
        (long.TryParse(Environment.GetEnvironmentVariable("AMQE_BLOCK_UNION_MB"), out long mb) && mb > 0 ? mb : 256) << 20;

    private IntPtr _ixUnion;

    /// <summary>The layer's attention over a prompt chunk's block lists with work bounded by the
    /// budget (listed, else union); false when neither applies (then another path runs).</summary>
    private bool BoundedBlockAttention(LayerDevice l, int i, GpuSequence seq, long first, int rows, int pos0, IntPtr sel, IntPtr ctx, KvTarget? kv)
    {
        var attn = l.Plan.Attention!;
        var ix = attn.Indexer!;
        if (BlockTiledFrom >= 0 && pos0 + rows > BlockTiledFrom && KvFormat == "nvfp4")
        {
            nint tiledAt = (nint)(first * attn.NumQHeads * attn.HeadDim * 4);
            int tiled = IndexNative.amqe_block_rows_tiled(_engine, _q + tiledAt, kv?.K ?? seq.K[i], kv?.V ?? seq.V[i],
                attn.OutputGate ? _gate + tiledAt : IntPtr.Zero, ctx + tiledAt, pos0, rows, attn.NumQHeads, attn.NumKvHeads, attn.HeadDim,
                (float)attn.ScoreScale, attn.LogitSoftcapping ?? 0f, LayerExact(seq, i),
                sel + (nint)(first * ix.BlockTopK * 4), ix.BlockTopK, ix.CompressRatio);
            if (tiled != -200)
            {
                Check(tiled, "block attention");
                BlockTiledChunks++;
                if (ListedCheck)
                {
                    CheckListed(attn, i, seq, first, rows, pos0, sel, ctx, kv);
                }
                return true;
            }
        }
        if (BlockListedFrom >= 0 && pos0 + rows > BlockListedFrom)
        {
            long qBytes = (long)attn.NumQHeads * attn.HeadDim * 4;
            nint qAt = (nint)(first * qBytes);
            int listed = IndexNative.amqe_block_rows_listed(_engine, _q + qAt, kv?.K ?? seq.K[i], kv?.V ?? seq.V[i],
                attn.OutputGate ? _gate + qAt : IntPtr.Zero, ctx + qAt, pos0, rows, attn.NumQHeads, attn.NumKvHeads, attn.HeadDim,
                (float)attn.ScoreScale, attn.LogitSoftcapping ?? 0f, LayerExact(seq, i),
                sel + (nint)(first * ix.BlockTopK * 4), ix.BlockTopK, ix.CompressRatio);
            if (listed != -200)
            {
                Check(listed, "block attention");
                if (ListedCheck)
                {
                    CheckListed(attn, i, seq, first, rows, pos0, sel, ctx, kv);
                }
                return true;
            }
        }
        if (BlockUnionFrom < 0 || pos0 + rows <= BlockUnionFrom)
        {
            return false;
        }
        if (_ixUnion == IntPtr.Zero)
        {
            _ixUnion = Alloc(BlockUnionBytes);
        }
        long qRow = (long)attn.NumQHeads * attn.HeadDim * 4;
        nint at = (nint)(first * qRow);
        int rc = IndexNative.amqe_block_rows_attention(_engine, _q + at, kv?.K ?? seq.K[i], kv?.V ?? seq.V[i],
            attn.OutputGate ? _gate + at : IntPtr.Zero, ctx + at, pos0, rows, attn.NumQHeads, attn.NumKvHeads, attn.HeadDim,
            (float)attn.ScoreScale, attn.LogitSoftcapping ?? 0f, LayerExact(seq, i),
            sel + (nint)(first * ix.BlockTopK * 4), ix.BlockTopK, ix.CompressRatio, BlockUnionTile, _ixUnion, BlockUnionBytes / 4);
        if (rc == -200)
        {
            return false;
        }
        Check(rc, "block attention");
        return true;
    }

    /// <summary>Research: each listed chunk also through the dense masked attention, the largest
    /// difference of their outputs printed by layer (<c>AMQE_BLOCK_LISTED_CHECK=1</c>; waits on the device).</summary>
    private static readonly bool ListedCheck = Environment.GetEnvironmentVariable("AMQE_BLOCK_LISTED_CHECK") is "1";

    private IntPtr _ixCheck;
    private long _ixCheckBytes;

    private void CheckListed(AttentionOp attn, int i, GpuSequence seq, long first, int rows, int pos0, IntPtr sel, IntPtr ctx, KvTarget? kv)
    {
        var ix = attn.Indexer!;
        if (pos0 + rows > IndexNative.amqe_block_list_keys(ix.CompressRatio))
        {
            return;
        }
        long qRow = (long)attn.NumQHeads * attn.HeadDim * 4;
        long bytes = rows * qRow;
        if (bytes > _ixCheckBytes)
        {
            if (_ixCheck != IntPtr.Zero)
            {
                Native.amqe_free(_ixCheck);
            }
            _ixCheck = Alloc(bytes);
            _ixCheckBytes = bytes;
        }
        nint at = (nint)(first * qRow);
        Check(IndexNative.amqe_set_block_list(_engine, sel + (nint)(first * ix.BlockTopK * 4), ix.BlockTopK, ix.CompressRatio), "listed check");
        int rc = Native.amqe_attention_rows(_engine, _q + at, kv?.K ?? seq.K[i], kv?.V ?? seq.V[i],
            attn.OutputGate ? _gate + at : IntPtr.Zero, _ixCheck, pos0, rows,
            attn.NumQHeads, attn.NumKvHeads, attn.HeadDim, (float)attn.ScoreScale, attn.LogitSoftcapping ?? 0f, 0, LayerExact(seq, i));
        Check(IndexNative.amqe_set_block_list(_engine, IntPtr.Zero, 0, 0), "listed check");
        Check(rc, "listed check");
        var a = new float[bytes / 4];
        var b = new float[bytes / 4];
        foreach (var (host, device) in new[] { (a, ctx + at), (b, _ixCheck) })
        {
            var handle = System.Runtime.InteropServices.GCHandle.Alloc(host, System.Runtime.InteropServices.GCHandleType.Pinned);
            try
            {
                Check(Native.amqe_download(_engine, handle.AddrOfPinnedObject(), device, (nuint)bytes), "listed check");
                Check(Native.amqe_sync(_engine), "listed check");
            }
            finally
            {
                handle.Free();
            }
        }
        double worst = 0, largest = 0, sum = 0;
        for (long j = 0; j < a.LongLength; j++)
        {
            double d = Math.Abs(a[j] - b[j]);
            worst = Math.Max(worst, d);
            sum += d;
            largest = Math.Max(largest, Math.Abs(b[j]));
        }
        Console.WriteLine($"listed check: layer {i} at {pos0}, {rows} rows: largest difference {worst:G3} " +
                          $"(mean {sum / a.LongLength:G3}) of outputs up to {largest:G3}");
    }

    /// <summary>
    /// Time by device call of one prompt chunk (<paramref name="chunk"/>) read after
    /// <paramref name="context"/>, microseconds a run, over <paramref name="repeat"/> runs:
    /// the context is read once and marked, and each run rewinds to the mark and reads the
    /// chunk again with every call waited for. Also the chunk's time without the waits
    /// (best of the runs), in milliseconds.
    /// </summary>
    public (IReadOnlyList<(string Op, double Microseconds)> Calls, double ChunkMs) ProfileAt(
        ReadOnlySpan<int> context, ReadOnlySpan<int> chunk, int repeat)
    {
        if (_visits is not null)
        {
            throw NotOnVisits("a profile");
        }
        var seq = NewSequence();
        try
        {
            Reserve(seq, context.Length + chunk.Length + 8);
            if (context.Length > 0)
            {
                Prefill(seq, context);
            }
            Mark(seq);
            var ids = chunk.ToArray();
            double best = double.MaxValue;
            for (int i = 0; i < repeat; i++)
            {
                Rewind(seq);
                Check(Native.amqe_sync(_engine), "profile");
                var clock = System.Diagnostics.Stopwatch.StartNew();
                Prefill(seq, ids);
                best = Math.Min(best, clock.Elapsed.TotalMilliseconds);
            }
            OpTimes = new Dictionary<string, long>();
            for (int i = 0; i < repeat; i++)
            {
                _profiled = IntPtr.Zero;
                Rewind(seq);
                _profiled = _engine;
                _profiledAt = System.Diagnostics.Stopwatch.GetTimestamp();
                Prefill(seq, ids);
            }
            var calls = OpTimes.OrderByDescending(kv => kv.Value)
                .Select(kv => (kv.Key, kv.Value * 1e6 / System.Diagnostics.Stopwatch.Frequency / repeat)).ToList();
            return (calls, best);
        }
        finally
        {
            OpTimes = null;
            _profiled = IntPtr.Zero;
            Release(seq);
        }
    }
}
