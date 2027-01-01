using System.Runtime.InteropServices;
using Amql.Vindex3;

namespace Amql.Inference;

public sealed partial class GpuEngine
{
    // A drafter that drafts a block in one pass from the model's tapped rows (null without one).
    private readonly BlockDrafterDevice? _block;

    // Set while a pass's rows are tapped for the block drafter (Layer reads it).
    private bool _tapping;

    /// <summary>Whether drafts come from a block drafter: a whole block costs one pass, however
    /// many of its drafts are asked for.</summary>
    public bool DraftsInBlocks => _block is not null;

    // Pass keys: a verify of n rows with the taps (n + 80), a block draft, a catch-up over n rows (n + 96).
    private const int BlockVerifyKeys = 80, BlockDraftKey = 64, BlockCatchUpKeys = 96;

    /// <summary>
    /// <see cref="BlockDrafterPlan"/> on the device and the scratch of its passes. What it keeps of
    /// a sequence is its caches (<c>GpuSequence.BlockK/V</c>): a ring of <see cref="Capacity"/> rows a
    /// layer, its first row standing for position <c>BlockBase</c>, moved back when full.
    /// </summary>
    private sealed class BlockDrafterDevice
    {
        public required BlockDrafterPlan Plan;
        public required int Width, TapWidth, Groups, Heads, KvHeads, HeadDim, Inter, Block, Window, TopK, Rank, Capacity, Splits, Pairs;
        public required bool Gated, Interleaved;
        public required float ScoreScale;
        public required int[] TapSlot;   // by model layer: its tap's place in the concatenation, or -1
        public required DeviceMatrix Fc;
        public required DeviceMatrix? Selector, Pred, Succ;
        public required (IntPtr W, IntPtr B, float Off, float Eps, int Kind) HiddenNorm, FinalNorm;
        public required IntPtr InvFreq, Tokens;
        public required LayerOf[] Layers;
        public IntPtr TapRows, U, Kv, X, H, Hc, Dyn, Qkv, Q, Gate, Ctx, Tmp, Ffn, Logits, TopV, TopI, TopScratch, Sel, Part;
        public int TapCapacity, CommitRows;

        // Blocks for several sequences in one pass (DraftMany): their tokens, and each one's drafts and shares,
        // on the device and on the host.
        public IntPtr ManyTokens, ManyDrafts, HostManyDrafts;

        public int QDim => Heads * HeadDim;

        /// <summary>The query projection's width: the queries, and a gate beside each head's when gated.</summary>
        public int QProj => Gated ? 2 * QDim : QDim;

        /// <summary>The head its drafts come from: the model's own, or a 4-bit copy (<see cref="DraftHead4"/>).</summary>
        public required DeviceMatrix Head;

        /// <summary>Rows the head is run over: 1, or 9 for an int8 head whose GEMM (from 9 rows) is the faster on
        /// this device than its GEMV on a block's rows (the rows after the block's are scratch). Timed once at load:
        /// the RTX 5090 is quicker padded, the GB10 takes 4.3 ms padded and 2.3 ms not. A draft need not match the
        /// model's own rounding.</summary>
        public int HeadRows;
        public int KvDim => KvHeads * HeadDim;

        public sealed class LayerOf
        {
            public required (IntPtr W, IntPtr B, float Off, float Eps, int Kind) InNorm, PostNorm, QNorm, KNorm;
            public required DeviceMatrix Qkv, Kv, O, GateUp, Down, AttnDyn, MlpDyn;
            public required IntPtr AttnBase, MlpBase;
        }

        public static BlockDrafterDevice? TryUpload(GpuEngine e, WeightLoader weights, BlockDrafterPlan? plan)
        {
            if (plan is null || e._embed is null || e._head is null)
            {
                return null;
            }
            var p = plan.Policy;
            int w = plan.HiddenSize;
            int rotary = p.RotaryDim ?? p.HeadDim;
            if (w != e._hidden || p.Block < 2 || p.Block - 1 > MaxDrafts || p.TopK is < 1 or > 16 || w % p.ConvGroup != 0 || p.HeadDim % 16 != 0
                || rotary < 2 || rotary > p.HeadDim || rotary % 2 != 0 || p.Rank < 0)
            {
                Console.Error.WriteLine($"amql: the block drafter ({w} wide, blocks of {p.Block}, {p.TopK} candidates) does not fit this engine; not loaded");
                return null;
            }
            var slot = Enumerable.Repeat(-1, e._layers.Length).ToArray();
            for (int t = 0; t < p.TapLayers.Count; t++)
            {
                slot[p.TapLayers[t]] = t;
            }
            int qDim = p.Heads * p.HeadDim * (p.OutputGate ? 2 : 1), kvDim = p.KvHeads * p.HeadDim, groups = w / p.ConvGroup, inter = p.Intermediate;
            (IntPtr, IntPtr, float, float, int) Rms(OperandRef r, int width) =>
                e.Norm(weights, new NormOp { Weight = r, Kind = NormType.RmsNorm, Eps = p.NormEps, Width = width });
            var layers = plan.Layers.Select(l => new LayerOf
            {
                InNorm = Rms(l.InputNorm, w), PostNorm = Rms(l.PostNorm, w),
                QNorm = Rms(l.QNorm, p.HeadDim), KNorm = Rms(l.KNorm, p.HeadDim),
                Qkv = e.Concat(weights, w, (l.Q, qDim), (l.K, kvDim), (l.V, kvDim)),
                Kv = e.Concat(weights, w, (l.K, kvDim), (l.V, kvDim)),
                O = e.Matrix(weights, l.O, w, p.Heads * p.HeadDim, project: true),
                GateUp = e.Concat(weights, w, (l.Gate, inter), (l.Up, inter)),
                Down = e.Matrix(weights, l.Down, w, inter, project: true),
                AttnDyn = e.Matrix(weights, l.AttnConvProjection, 4 * groups, w, project: true),
                MlpDyn = e.Matrix(weights, l.MlpConvProjection, 4 * groups, w, project: true),
                AttnBase = e.Vector(weights, l.AttnConvBase, 4 * w),
                MlpBase = e.Vector(weights, l.MlpConvBase, 4 * w),
            }).ToArray();
            int pairs = rotary / 2;
            var invFreq = new float[pairs];
            for (int i = 0; i < pairs; i++)
            {
                invFreq[i] = (float)(1.0 / Math.Pow(p.RopeTheta, 2.0 * i / rotary));
            }
            int capacity = BlockRingCapacity(p);
            var tokens = Enumerable.Repeat(p.MaskToken, p.Block).ToArray();
            var d = new BlockDrafterDevice
            {
                Plan = plan,
                Width = w, TapWidth = p.TapLayers.Count * e._hidden, Groups = groups, Heads = p.Heads, KvHeads = p.KvHeads, HeadDim = p.HeadDim,
                Inter = inter, Block = p.Block, Window = p.Window, TopK = p.TopK, Rank = p.Rank, Capacity = capacity, Splits = SplitsOf(capacity),
                Pairs = pairs, Gated = p.OutputGate, Interleaved = p.RopeInterleaved,
                ScoreScale = (float)(p.ScoreScale ?? 1.0 / Math.Sqrt(p.HeadDim)),
                TapSlot = e.LoopTaps(slot),
                Fc = e.Matrix(weights, plan.Fc, w, p.TapLayers.Count * e._hidden, project: true),
                Selector = plan.SelectorProjection is { } sp ? e.Matrix(weights, sp, p.Rank, w, project: true) : null,
                Pred = plan.Predecessors is { } pr ? e.Matrix(weights, pr, e._vocab, p.Rank) : null,
                Succ = plan.Successors is { } su ? e.Matrix(weights, su, e._vocab, p.Rank) : null,
                HiddenNorm = Rms(plan.HiddenNorm, w), FinalNorm = Rms(plan.FinalNorm, w),
                InvFreq = e.UploadFloats(invFreq),
                Tokens = e.Alloc(p.Block * 4L),
                Layers = layers,
                Head = DraftHead4 && e._head.Type == INT8ROWS && e._plan.Output is { } output
                    ? e.Head4(weights, output.Projection, output.StoredRows, output.HiddenSize) : e._head,
            };
            if (p.Rank > 0 && (d.Pred is not { Type: BF16 } || d.Succ is not { Type: BF16 } || d.Selector is null))
            {
                throw new ContainerException("the block drafter's pair table is not held as BF16");
            }
            var handle = GCHandle.Alloc(tokens, GCHandleType.Pinned);
            try
            {
                Check(Native.amqe_upload(e._engine, d.Tokens, handle.AddrOfPinnedObject(), (nuint)(tokens.Length * 4)), "block drafter");
            }
            finally
            {
                handle.Free();
            }
            return d;
        }

        /// <summary>The scratch of its passes, for passes of up to <paramref name="rows"/> rows.</summary>
        public void Allocate(GpuEngine e, int rows)
        {
            Scratch(e, rows, e.Alloc);
            HostManyDrafts = HostAlloc(2L * MaxBatch * MaxDrafts * 4);
            if (HeadRows > 1 && !Padded(e))
            {
                HeadRows = 1;
            }
        }

        /// <summary>Each device buffer of it through <paramref name="alloc"/>: the engine's, or a count of what they
        /// will take (GpuEngine.Headroom.cs).</summary>
        public void Scratch(GpuEngine e, int rows, Func<long, IntPtr> alloc)
        {
            int b = Math.Max(Block, ManyBlockRows), w = Width;
            HeadRows = Head.Type == INT8ROWS ? 9 : 1;
            TapCapacity = Math.Max(rows, MaxBatch * (MaxDrafts + 1));
            CommitRows = Math.Min(TapCapacity, Window);
            TapRows = alloc((long)TapCapacity * TapWidth * 4);
            U = alloc((long)CommitRows * w * 4);
            Kv = alloc((long)CommitRows * 2 * KvDim * 4);
            X = alloc((long)b * w * 4);
            H = alloc((long)Math.Max(b, HeadRows) * w * 4);
            Hc = alloc((long)b * w * 4);
            Dyn = alloc((long)b * 4 * Groups * 4);
            Qkv = alloc((long)b * (QProj + 2 * KvDim) * 4);
            Q = alloc((long)b * QDim * 4);
            Gate = Gated ? alloc((long)b * QDim * 4) : IntPtr.Zero;
            Ctx = alloc((long)b * QDim * 4);
            Tmp = alloc((long)b * w * 4);
            Ffn = alloc((long)b * Inter * 4);
            Logits = alloc((long)Math.Max(b - 1, HeadRows) * e._vocab * 4);
            TopV = alloc((long)(b - 1) * TopK * 4);
            TopI = alloc((long)(b - 1) * TopK * 4);
            TopScratch = alloc(Native.amqe_row_topk_scratch(b - 1, TopK) * 4);
            Sel = Rank > 0 ? alloc((long)(b - 1) * Rank * 4) : IntPtr.Zero;
            ManyTokens = alloc(b * 4L);
            ManyDrafts = alloc(2L * MaxBatch * MaxDrafts * 4);
            Part = alloc(8L * Heads * Native.amqe_attention_part_slots(Splits) * (HeadDim + 2) * 4);
        }

        /// <summary>Whether the head over 9 rows takes no longer than over a block's: <c>AMQL_BLOCK_HEAD_PAD</c> 1 or 0
        /// says, else the best of eight runs of each.</summary>
        private bool Padded(GpuEngine e)
        {
            if (Environment.GetEnvironmentVariable("AMQL_BLOCK_HEAD_PAD") is { Length: > 0 } set)
            {
                return set is not "0";
            }
            Check(Native.amqe_memset(e._engine, H, 0, (nuint)((long)HeadRows * Width * 4)), "block head");
            // In turn, since a device just out of idle is still raising its clocks: one timed wholly before the
            // other would look slower than it is.
            double padded = double.MaxValue, plain = double.MaxValue;
            for (int i = 0; i < 12; i++)
            {
                double a = Time(HeadRows), b = Time(Block - 1);
                if (i >= 4)
                {
                    (padded, plain) = (Math.Min(padded, a), Math.Min(plain, b));
                }
            }
            return padded <= plain;

            double Time(int rows)
            {
                Check(Native.amqe_sync(e._engine), "block head");
                long t = System.Diagnostics.Stopwatch.GetTimestamp();
                e.Linear(Head, H, e._hidden, rows, Logits, e._vocab, IntPtr.Zero, n: e._vocab, what: "block head");
                Check(Native.amqe_sync(e._engine), "block head");
                return System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds;
            }
        }
    }

    /// <summary>Whether a block drafter reads a 4-bit copy of an int8 head: <c>AMQL_BLOCK_HEAD_FP4</c> 1 or 0, else on a
    /// device of 64 GB or more, where the copy's memory (half the head's) is easily spared. Every draft is checked
    /// against the model's own head, so replies are the same; a draft reads the whole head, in half the time.</summary>
    internal static bool DraftHead4 { get; set; } = Environment.GetEnvironmentVariable("AMQL_BLOCK_HEAD_FP4") is { Length: > 0 } set
        ? set is not "0" : CudaShim.TryMemoryInfo(out _, out long total) && total >= 64L << 30;

    /// <summary>Whether the block drafter reads its own 4-bit copy of the head.</summary>
    internal bool DraftsFrom4Bits => _block is { } b && !ReferenceEquals(b.Head, _head);

    // Bytes of a row of its caches, K or V.
    private long BlockKvRow(BlockDrafterDevice d)
    {
        long kvDim = (long)d.KvHeads * d.HeadDim;
        return BlockKvFormat switch { "nvfp4" => Native.amqe_kv_row_bytes(d.KvHeads, d.HeadDim, 1), "fp16" => 2 * kvDim, _ => 4 * kvDim };
    }

    /// <summary>The block drafter's caches for the sequence, made on first use, and its position block.</summary>
    private void EnsureBlockRing(GpuSequence seq)
    {
        var d = _block!;
        if (seq.BlockK is not null)
        {
            return;
        }
        // The model's KV format (BlockKvFormat): f32 rows (every row exact in an NVFP4 engine), NVFP4 rows,
        // or every row exact at FP16.
        string format = BlockKvFormat;
        long row = BlockKvRow(d);
        int exact = format switch { "fp16" => AllRows | 1 << 30, "f32" when _kvFp4 => AllRows, _ => 0 };
        seq.BlockRow = row;
        seq.BlockK = new IntPtr[d.Layers.Length];
        seq.BlockV = new IntPtr[d.Layers.Length];
        for (int i = 0; i < d.Layers.Length; i++)
        {
            seq.BlockK[i] = Alloc(row * d.Capacity);
            seq.BlockV[i] = Alloc(row * d.Capacity);
            Check(Native.amqe_memset(_engine, seq.BlockK[i], 0, (nuint)(row * d.Capacity)), "block ring");
            Check(Native.amqe_memset(_engine, seq.BlockV[i], 0, (nuint)(row * d.Capacity)), "block ring");
        }
        seq.BlockPos = Alloc(16);
        UploadPos(seq.BlockPos, 0, exact);
        seq.BlockBase = 0;
        if (ReferenceEquals(_passesFor, seq))
        {
            DropPasses();
        }
    }

    /// <summary>Makes room in the sequence's drafter caches for <paramref name="rows"/> rows at
    /// <paramref name="from"/>: what the window still reaches moves to the front when they would
    /// run past the end. The rows before a position the caches no longer reach are dropped.</summary>
    /// <summary>Rows a block drafter's ring holds before it first moves its last window to the front.</summary>
    public static int BlockRingCapacity(BlockDraftPolicy p) => 3 * p.Window + p.Block;

    private void BlockRoom(GpuSequence seq, int from, int rows)
    {
        var d = _block!;
        if (from < seq.BlockBase)
        {
            seq.BlockBase = from;   // gone back past the first row: the caches start again there
            return;
        }
        if (from - seq.BlockBase + rows <= d.Capacity)
        {
            return;
        }
        int newBase = from - d.Window, kept = d.Window, at = newBase - seq.BlockBase;
        // A slide follows a third window or more of rows, so what is kept never overlaps where it goes.
        if (at >= kept && at + kept <= d.Capacity)
        {
            for (int i = 0; i < d.Layers.Length; i++)
            {
                nint src = (nint)(at * seq.BlockRow);
                Check(Native.amqe_copy_async(_engine, seq.BlockK![i], seq.BlockK[i] + src, (nuint)(kept * seq.BlockRow), 3), "block slide");
                Check(Native.amqe_copy_async(_engine, seq.BlockV![i], seq.BlockV[i] + src, (nuint)(kept * seq.BlockRow), 3), "block slide");
            }
            seq.BlockBase = newBase;
        }
        else
        {
            seq.BlockBase = from;   // the rows a window reaches were never written: start again
        }
    }

    /// <summary>Copies the rows of a tapped layer's mixer input into its place among the taps.</summary>
    private void TapBlockRows(int layer, IntPtr x, int ldx, int rows)
    {
        var d = _block!;
        int t = d.TapSlot[layer];
        if (rows > d.TapCapacity)
        {
            throw new InvalidOperationException($"a pass of {rows} rows past the block drafter's {d.TapCapacity}");
        }
        Check(Native.amqe_copy_rows(_engine, d.TapRows + (nint)((long)t * _hidden * 4), (nuint)((long)d.TapWidth * 4),
            x, (nuint)((long)ldx * 4), (nuint)((long)_hidden * 4), rows), "tap");
    }

    /// <summary>When set, a prompt's every chunk is tapped for the block drafter and its taps given
    /// here (the chunk's first position, its rows, and [rows, taps × hidden] as the drafter reads
    /// them, in its tap order). Each call waits for the device; for training a block drafter.</summary>
    public Action<int, int, float[]>? BlockTapProbe { get; set; }

    /// <summary>When set, every plain step's taps are given here, a sequence at a time: the sequence, the row's
    /// position, and [taps × hidden] as the drafter reads them. Each step then waits for the device; for training a
    /// block drafter on the taps decode makes (they differ from a long prompt pass's).</summary>
    public Action<GpuSequence, int, float[]>? BlockStepTapProbe { get; set; }

    /// <summary>The block drafter's tapped layers in the order it reads them, or null without one.</summary>
    public IReadOnlyList<int>? BlockTapLayers => _block?.Plan.Policy.TapLayers;

    private void ProbeBlockTaps(int position, int rows)
    {
        if (BlockTapProbe is not { } probe || _block is not { } d)
        {
            return;
        }
        var host = new float[(long)rows * d.TapWidth];
        Check(Native.amqe_sync(_engine), "block taps");
        Download(host, d.TapRows);
        probe(position, rows, host);
    }

    /// <summary>Whether a prompt chunk's rows are within the drafter's window of where the prompt ends.</summary>
    private bool BlockReaches(int chunkEnd, int promptEnd) => _block is not null && chunkEnd > promptEnd - _block.Window;

    /// <summary>The drafter's caches over the model's rows just run at positions <paramref name="from"/>..,
    /// tapped from the pass's rows <paramref name="tapRow"/>..: their keys and values in each layer.
    /// Only the last window of them is kept.</summary>
    private void BlockCatchUp(GpuSequence seq, int tapRow, int from, int rows, bool capture = false)
    {
        var d = _block!;
        CommitWaitingTaps(seq, from);
        int take = Math.Min(rows, d.CommitRows);
        tapRow += rows - take;
        from += rows - take;
        BlockPlace(seq, from, take);
        if (capture && tapRow == 0 && take <= MaxDrafts + 1)
        {
            Pass(seq, BlockCatchUpKeys + take, () => BlockCommit(seq, d.TapRows, take), onRepeat: true);
        }
        else
        {
            BlockCommit(seq, d.TapRows + (nint)((long)tapRow * d.TapWidth * 4), take);
        }
        seq.MtpValid = true;
    }

    /// <summary>Makes ready for the drafter's rows at <paramref name="from"/>..: room in its caches, and its
    /// position there. Caches that missed the rows before begin again at these.</summary>
    private void BlockPlace(GpuSequence seq, int from, int rows)
    {
        EnsureBlockRing(seq);
        if (!seq.MtpValid)
        {
            seq.BlockBase = from;
        }
        BlockRoom(seq, from, rows + _block!.Block);
        Check(Native.amqe_set_int(_engine, seq.BlockPos, from - seq.BlockBase), "block position");
        Check(Native.amqe_set_int(_engine, seq.BlockPos + 8, seq.BlockBase), "block position");
    }

    // Plain steps' taps a sequence keeps before its drafter reads them: together they cost little more than one row
    // does, and replies that never draft together should hardly pay for being ready to. 2.6 MB a sequence on five
    // taps of 2,048.
    private int WaitingTaps => Math.Min(64, _block!.CommitRows);

    /// <summary>Keeps the taps of a plain step just run (row i is <paramref name="batch"/>[i]'s), so that each
    /// sequence's drafter reads them later, several at a time, and can draft whenever it is next asked.</summary>
    private void KeepStepTaps(GpuSequence[] batch)
    {
        var d = _block!;
        long row = (long)d.TapWidth * 4;
        if (BlockStepTapProbe is { } probe)
        {
            // The step has finished (its caller waited for the device): row i of the taps is batch[i]'s.
            var host = new float[(long)batch.Length * d.TapWidth];
            Download(host, d.TapRows);
            for (int i = 0; i < batch.Length; i++)
            {
                probe(batch[i], batch[i].Position - 1, host.AsSpan(i * d.TapWidth, d.TapWidth).ToArray());
            }
        }
        var to = new IntPtr[batch.Length];
        var from = new IntPtr[batch.Length];
        for (int i = 0; i < batch.Length; i++)
        {
            var seq = batch[i];
            int at = seq.Position - 1;   // the row's position: the step has moved the sequence on
            if (seq.BlockTaps == IntPtr.Zero)
            {
                seq.BlockTaps = Alloc(WaitingTaps * row);
            }
            if (seq.BlockTapRows == WaitingTaps || (seq.BlockTapRows > 0 && seq.BlockTapFrom + seq.BlockTapRows != at))
            {
                CommitWaitingTaps(seq, at);
            }
            if (seq.BlockTapRows == 0)
            {
                seq.BlockTapFrom = at;
            }
            to[i] = seq.BlockTaps + (nint)(seq.BlockTapRows * row);
            from[i] = d.TapRows + (nint)(i * row);
            seq.BlockTapRows++;
        }
        Check(Native.amqe_copy_many(_engine, to, from, Enumerable.Repeat((nuint)row, batch.Length).ToArray(), batch.Length), "step taps");
    }

    /// <summary>The drafter's caches over the taps kept from plain steps, when they end at <paramref name="end"/>;
    /// taps the sequence has since gone back past are dropped.</summary>
    private void CommitWaitingTaps(GpuSequence seq, int end)
    {
        int rows = seq.BlockTapRows;
        seq.BlockTapRows = 0;
        if (rows == 0 || seq.BlockTapFrom + rows != end)
        {
            return;
        }
        BlockPlace(seq, seq.BlockTapFrom, rows);
        BlockCommit(seq, seq.BlockTaps, rows);
        seq.MtpValid = true;
    }

    private void BlockCommit(GpuSequence seq, IntPtr taps, int rows)
    {
        var d = _block!;
        int w = d.Width, kv = 2 * d.KvDim;
        Linear(d.Fc, taps, d.TapWidth, rows, d.U, w, IntPtr.Zero, what: "block fc");
        ApplyNorm(d.HiddenNorm, d.U, d.U, rows);
        for (int i = 0; i < d.Layers.Length; i++)
        {
            var l = d.Layers[i];
            Linear(l.Kv, d.U, w, rows, d.Kv, kv, IntPtr.Zero, what: "block kv");
            Check(Native.amqe_attn_prep(_engine, d.Kv, kv, rows, 0, d.KvHeads, d.HeadDim, 0, IntPtr.Zero, IntPtr.Zero,
                seq.BlockK![i], seq.BlockV![i], seq.BlockPos, IntPtr.Zero, 0f, 0f, l.KNorm.W, l.KNorm.Off, l.KNorm.Eps,
                d.InvFreq, d.Pairs, 1.0, d.Interleaved ? 1 : 0, 1, 0f), "block keys");
        }
    }

    /// <summary>A block's drafts after the token on the host (at <c>DraftTokenAt</c>), into
    /// <c>_drafts</c> and their shares after them.</summary>
    private void BlockDraft(GpuSequence seq)
    {
        var d = _block!;
        int s = seq.Position;
        EnsureBlockRing(seq);
        BlockRoom(seq, s, d.Block);
        Check(Native.amqe_set_int(_engine, seq.BlockPos, s - seq.BlockBase), "block position");
        Check(Native.amqe_set_int(_engine, seq.BlockPos + 8, seq.BlockBase), "block position");
        Pass(seq, BlockDraftKey, () => BlockDraftRun(seq), onRepeat: true);
    }

    private void BlockDraftRun(GpuSequence seq)
    {
        var d = _block!;
        Check(Native.amqe_copy_async(_engine, d.Tokens, _hostDrafts + DraftTokenAt, 4, 1), "block anchor");
        BlockDraftRows([seq], d.Block, d.Tokens, _drafts, _drafts + MaxDrafts * 4);
    }

    /// <summary>A block of <paramref name="b"/> rows for each sequence, one after another in
    /// <paramref name="tokens"/>, in one pass: sequence s's drafts to <paramref name="drafts"/> and their shares
    /// to <paramref name="shares"/>, at s · <see cref="MaxDrafts"/>.</summary>
    private void BlockDraftRows(GpuSequence[] seqs, int b, IntPtr tokens, IntPtr drafts, IntPtr shares)
    {
        var d = _block!;
        int w = d.Width, g = d.Groups, qkv = d.QProj + 2 * d.KvDim, rows = seqs.Length * b;
        NoEmbedNorm("a block drafter's lookup");   // GpuEngine.EmbedNorm.cs
        Check(Native.amqe_embed(_engine, _embed.Ptr, _embed.Type, _embed.Scales, _embed.RowScale, tokens, rows, _hidden,
            _embedScale, _hasEmbedScale ? 1 : 0, d.X), "block embed");
        for (int i = 0; i < d.Layers.Length; i++)
        {
            var l = d.Layers[i];
            // The attention, between the two halves of its convolution.
            ApplyNorm(l.InNorm, d.X, d.H, rows);
            Linear(l.AttnDyn, d.H, w, rows, d.Dyn, 4 * g, IntPtr.Zero, what: "block conv taps");
            Check(Native.amqe_dyn_conv2(_engine, d.H, w, d.Hc, w, rows, w, l.AttnBase, d.Dyn, 4 * g, w / g, b, 0), "block conv");
            Linear(l.Qkv, d.Hc, w, rows, d.Qkv, qkv, IntPtr.Zero, what: "block qkv");
            for (int s = 0; s < seqs.Length; s++)
            {
                var seq = seqs[s];
                nint q = (nint)((long)s * b * d.QDim * 4);
                IntPtr gate = d.Gated ? d.Gate + q : IntPtr.Zero;
                Check(Native.amqe_attn_prep(_engine, d.Qkv + (nint)((long)s * b * qkv * 4), qkv, b, d.Heads, d.KvHeads, d.HeadDim, d.Gated ? 1 : 0, d.Q + q, gate,
                    seq.BlockK![i], seq.BlockV![i], seq.BlockPos, l.QNorm.W, l.QNorm.Off, l.QNorm.Eps, l.KNorm.W, l.KNorm.Off, l.KNorm.Eps,
                    d.InvFreq, d.Pairs, 1.0, d.Interleaved ? 1 : 0, 1, 0f), "block prep");
                Check(Native.amqe_attention(_engine, d.Q + q, seq.BlockK[i], seq.BlockV[i], gate, d.Ctx + q, seq.BlockPos, b,
                    d.Heads, d.KvHeads, d.HeadDim, d.ScoreScale, 0f, d.Window, d.Part, d.Splits), "block attention");
            }
            Linear(l.O, d.Ctx, d.QDim, rows, d.Tmp, w, IntPtr.Zero, what: "block o");
            Check(Native.amqe_dyn_conv2(_engine, d.Tmp, w, d.X, w, rows, w, l.AttnBase + 2 * w * 4, d.Dyn + 2 * g * 4, 4 * g, w / g, b, 1), "block conv");
            // The MLP, likewise.
            ApplyNorm(l.PostNorm, d.X, d.H, rows);
            Linear(l.MlpDyn, d.H, w, rows, d.Dyn, 4 * g, IntPtr.Zero, what: "block conv taps");
            Check(Native.amqe_dyn_conv2(_engine, d.H, w, d.Hc, w, rows, w, l.MlpBase, d.Dyn, 4 * g, w / g, b, 0), "block conv");
            Linear(l.GateUp, d.Hc, w, rows, d.Ffn, d.Inter, IntPtr.Zero, act: ActivationCode(Activation.Silu), glu: true, n: d.Inter, what: "block mlp");
            Linear(l.Down, d.Ffn, d.Inter, rows, d.Tmp, w, IntPtr.Zero, what: "block down");
            Check(Native.amqe_dyn_conv2(_engine, d.Tmp, w, d.X, w, rows, w, l.MlpBase + 2 * w * 4, d.Dyn + 2 * g * 4, 4 * g, w / g, b, 1), "block conv");
        }
        // Each block's rows after its first, together: the head's best candidates, the pair table's projection,
        // and one path a block.
        int each = b - 1, n = seqs.Length * each;
        for (int s = 0; s < seqs.Length; s++)
        {
            ApplyNorm(d.FinalNorm, d.X + (nint)(((long)s * b + 1) * w * 4), d.H + (nint)((long)s * each * w * 4), each);
        }
        Linear(d.Head, d.H, _hidden, Math.Max(n, d.HeadRows), d.Logits, _vocab, IntPtr.Zero, n: _vocab, what: "block head");
        var output = _plan.Output!;
        if (output.Multiplier is not null || output.LogitSoftcapping is not null)
        {
            Check(Native.amqe_logit_post(_engine, d.Logits, (long)n * _vocab, (float)(output.Multiplier ?? 1.0),
                output.Multiplier is null ? 0 : 1, output.LogitSoftcapping ?? 0f), "block logit post");
        }
        Check(Native.amqe_row_topk(_engine, d.Logits, _vocab, n, _vocab, d.TopK, d.TopV, d.TopI, d.TopK, d.TopScratch), "block top-k");
        if (d.Selector is { } selector)
        {
            Linear(selector, d.H, w, n, d.Sel, d.Rank, IntPtr.Zero, what: "block selector");
        }
        for (int s = 0; s < seqs.Length; s++)
        {
            nint top = (nint)((long)s * each * d.TopK * 4);
            Check(Native.amqe_candidate_walk(_engine, d.TopV + top, d.TopI + top, d.TopK, d.TopK,
                d.Rank > 0 ? d.Sel + (nint)((long)s * each * d.Rank * 4) : IntPtr.Zero, d.Rank, d.Pred?.Ptr ?? IntPtr.Zero, d.Succ?.Ptr ?? IntPtr.Zero,
                tokens + (nint)((long)s * b * 4), each, drafts + s * MaxDrafts * 4, shares + s * MaxDrafts * 4), "block path");
        }
    }

    // Rows of the blocks drafted in one pass for several sequences. A batch's drafts are at most MaxBatch rows
    // less a row a sequence, so a block is that many rows and its token: n · (MaxBatch − n + 1) is at most 20.
    private const int ManyBlockRows = 20;

    /// <summary>
    /// Drafts to follow <paramref name="tokens"/>[i] in each of several sequences, from one pass of the block
    /// drafter: its weights and the head are read once for all of them, while each block attends over its own
    /// sequence's rows. At most <paramref name="count"/> drafts each, with the drafter's share of each; none for a
    /// sequence whose drafter has seen nothing. A block is causal, so a shorter one gives the same first drafts.
    /// </summary>
    public (int[] Drafts, float[] Shares)[] DraftMany(IReadOnlyList<GpuSequence> seqs, IReadOnlyList<int> tokens, int count)
    {
        if (_block is not { } d)
        {
            throw new InvalidOperationException("no block drafter to draft for several sequences at once");
        }
        var result = Enumerable.Repeat((Drafts: Array.Empty<int>(), Shares: Array.Empty<float>()), seqs.Count).ToArray();
        var of = new List<int>();
        for (int i = 0; i < seqs.Count; i++)
        {
            Live(seqs[i]);
            CommitWaitingTaps(seqs[i], seqs[i].Position);
            if (seqs[i].MtpValid && seqs[i].BlockK is not null && seqs[i].Position > 0)
            {
                of.Add(i);
            }
        }
        int n = of.Count;
        if (n == 0 || count < 1)
        {
            return result;
        }
        if (n > MaxBatch)
        {
            throw new ArgumentException($"at most {MaxBatch} sequences draft together");
        }
        int b = Math.Min(Math.Min(d.Block, count + 1), ManyBlockRows / n);
        if (b < 2)
        {
            return result;
        }
        var ids = Enumerable.Repeat(d.Plan.Policy.MaskToken, n * b).ToArray();
        for (int s = 0; s < n; s++)
        {
            ids[s * b] = tokens[of[s]];
            BlockPlace(seqs[of[s]], seqs[of[s]].Position, 0);
        }
        var handle = GCHandle.Alloc(ids, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_upload(_engine, d.ManyTokens, handle.AddrOfPinnedObject(), (nuint)(ids.Length * 4)), "block tokens");
        }
        finally
        {
            handle.Free();
        }
        BlockDraftRows(of.Select(i => seqs[i]).ToArray(), b, d.ManyTokens, d.ManyDrafts, d.ManyDrafts + MaxBatch * MaxDrafts * 4);
        Check(Native.amqe_copy_async(_engine, d.HostManyDrafts, d.ManyDrafts, 2 * MaxBatch * MaxDrafts * 4, 2), "draft");
        Check(Native.amqe_sync(_engine), "draft");
        for (int s = 0; s < n; s++)
        {
            var drafts = new int[b - 1];
            var shares = new float[b - 1];
            Marshal.Copy(d.HostManyDrafts + s * MaxDrafts * 4, drafts, 0, b - 1);
            Marshal.Copy(d.HostManyDrafts + (MaxBatch + s) * MaxDrafts * 4, shares, 0, b - 1);
            result[of[s]] = (drafts, shares);
        }
        return result;
    }

    private void FreeBlockRing(GpuSequence seq)
    {
        if (seq.BlockTaps != IntPtr.Zero)
        {
            Free(seq.BlockTaps);
            seq.BlockTaps = IntPtr.Zero;
        }
        seq.BlockTapRows = 0;
        foreach (var ptr in (seq.BlockK ?? []).Concat(seq.BlockV ?? []).Append(seq.BlockPos))
        {
            if (ptr != IntPtr.Zero)
            {
                Free(ptr);
            }
        }
        seq.BlockK = seq.BlockV = null;
        seq.BlockPos = IntPtr.Zero;
    }
}
