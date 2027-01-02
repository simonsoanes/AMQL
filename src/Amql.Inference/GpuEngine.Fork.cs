namespace Amql.Inference;

public sealed partial class GpuEngine
{
    /// <summary>
    /// A new sequence that stands where <paramref name="source"/> stands: a copy of
    /// its KV rows up to its position (a windowed layer's rows in its window), its
    /// recurrent state and conv history, its exact-row layout and rotary choice,
    /// and the drafter's cache when the drafter has kept up. Stepped with the same
    /// tokens, the two give the same logits; from there each goes its own way, so
    /// several continuations of one prefix can run as rows of one batch.
    /// <para>
    /// The copy is device to device (<c>amqe_copy_async</c>), with no native change:
    /// it costs the prefix's KV memory once more per fork, and no time to speak of.
    /// <paramref name="exactRows"/>: the exact rows the fork keeps in an NVFP4 cache, in place of the source's, for
    /// a prompt that shares only the copied rows; they must lie in the same format under both, as for
    /// <see cref="RestoreMark"/> (<see cref="InvalidDataException"/>). Not on a distributed engine.
    /// The source keeps its marks; the fork has none. Sequences run by visits (looped
    /// plans) cannot be forked: their slots do not batch either.
    /// <paramref name="into"/>: a sequence at position 0 to copy into instead of a new one (<see cref="SequencePool"/>);
    /// not on a distributed engine.
    /// </para>
    /// </summary>
    public GpuSequence Fork(GpuSequence source, int? exactRows = null, GpuSequence? into = null)
    {
        if (_visits is not null)
        {
            throw NotOnVisits("a fork");
        }
        NotWhole("a fork");
        if (_shard?.Coordinator is not null && !_tpQuiet)
        {
            if (exactRows is not null || into is not null)
            {
                throw new InvalidOperationException("a distributed engine forks a sequence with its own exact rows, into a new one");
            }
            return ShardFork(source);   // forked here, then on every worker
        }
        Live(source);
        if (source.VerifyRows != 0)
        {
            throw new InvalidOperationException("a sequence is forked between steps, not with a verify's rows still to accept");
        }
        int at = source.Position;
        int exact = source.ExactRows;
        if (exactRows is { } want && _kvFp4 && !_kvAllF16)
        {
            if (Math.Min(at, Math.Clamp(want, 0, AllRows)) != Math.Min(at, exact))
            {
                throw new InvalidDataException($"a sequence with {exact} exact rows cannot be forked with {want} at position {at}");
            }
            exact = want;
        }
        if (into is not null && into.Passes != source.Passes)
        {
            throw new InvalidOperationException($"a sequence of {source.Passes} passes cannot be forked into one of {into.Passes}");
        }
        var seq = into ?? NewSequence(source.Passes);
        try
        {
            SetExactRows(seq, exact, source.ExactF16);
            seq.Extended = source.Extended;
            seq.Lora = source.Lora;   // a copy of its state runs what computed it
            seq.ExpertHint = source.ExpertHint;
            seq.ExpertLimit = source.ExpertLimit;
            seq.RopeChosen = source.RopeChosen;
            EnsureKv(seq, at + 1);
            seq.WinBase = source.WinBase;
            for (int i = 0; i < source.Slots; i++)
            {
                long kv = Windowed(i) ? WinBytes(i, at - source.WinBase)
                    : Slot(i).Plan.Attention is not null ? KvBytes(i, at, source) : 0;
                if (kv > 0)
                {
                    Check(Native.amqe_copy_async(_engine, seq.K[i], source.K[i], (nuint)kv, 3), "fork");
                    Check(Native.amqe_copy_async(_engine, seq.V[i], source.V[i], (nuint)kv, 3), "fork");
                }
                if (source.State[i] != IntPtr.Zero)
                {
                    Check(Native.amqe_copy_async(_engine, seq.State[i], source.State[i], (nuint)Slot(i).StateBytes, 3), "fork");
                    if (source.Conv[i] != IntPtr.Zero)
                    {
                        Check(Native.amqe_copy_async(_engine, seq.Conv[i], source.Conv[i], (nuint)Slot(i).ConvHistoryBytes, 3), "fork");
                    }
                }
                if (source.NgramTok[i] != IntPtr.Zero)
                {
                    var ng = Slot(i).Ngram!;
                    Check(Native.amqe_copy_async(_engine, seq.NgramTok[i], source.NgramTok[i], (nuint)ng.TokBytes, 3), "fork");
                    Check(Native.amqe_copy_async(_engine, seq.NgramConv[i], source.NgramConv[i], (nuint)ng.ConvBytes, 3), "fork");
                }
            }
            ForkIndex(source, seq, at);   // a block-sparse indexer's rows; nothing without one
            seq.MtpValid = false;
            if (HasDrafter && _block is null && source.MtpValid && source.MtpPending != IntPtr.Zero && seq.MtpPending != IntPtr.Zero)
            {
                // An MTP layer has a cache of its own; an attached drafter reads the model's.
                long mtp = _mtp is not null && source.MtpK != IntPtr.Zero ? MtpKvBytes(at, source) : 0;
                if (mtp > 0)
                {
                    Check(Native.amqe_copy_async(_engine, seq.MtpK, source.MtpK, (nuint)mtp, 3), "fork");
                    Check(Native.amqe_copy_async(_engine, seq.MtpV, source.MtpV, (nuint)mtp, 3), "fork");
                }
                Check(Native.amqe_copy_async(_engine, seq.MtpPending, source.MtpPending, (nuint)(MtpWidth * 4), 3), "fork");
                seq.MtpValid = true;
            }
            seq.RopeDelta = source.RopeDelta;
            UploadPos(seq.Pos, at, ExactSpec(seq), ropeDelta: seq.RopeDelta);
            UploadWinPos(seq, at);
            Check(Native.amqe_sync(_engine), "fork");
            seq.Position = at;
            seq.MarkedAt = -1;
            return seq;
        }
        catch
        {
            Release(seq);
            throw;
        }
    }

    /// <summary>Whether <see cref="Follow"/> can bring one sequence up to another here: not on
    /// looped or distributed models, nor with windowed layers (whose caches slide by rows run).</summary>
    public bool CanFollow => _visits is null && _shard is null && _window == 0;

    /// <summary>Whether <see cref="Verify"/> runs here (not on looped models, run by visits).</summary>
    public bool CanVerify => _visits is null;

    /// <summary>Whether <see cref="VerifyMany"/> verifies several sequences in one pass now (rather than
    /// one at a time, leaving only the last one's rows): the same conditions it checks.</summary>
    public bool VerifiesTogether => _visits is null && _shard is null && SelectionProbe is null && RoutingTap is null && QueryProbe is null &&
        BlockListProbe is null && ResidualTap is null && MixerInputTap is null && _massOut == IntPtr.Zero &&
        !_keepHidden && _allHidden is null && _gramLayer < 0;

    /// <summary>
    /// Brings <paramref name="seq"/> (a <see cref="Fork"/> of <paramref name="source"/>, or a
    /// sequence it was forked from) to where the source stands, given that the two agree on every
    /// position before <paramref name="from"/>: the KV and index rows from there on, the recurrent
    /// state, conv history and n-gram history whole, and the drafter's cache and pending row. It
    /// is a fork that copies only what may differ, into buffers the sequence already holds; a
    /// verify's rows still to accept on <paramref name="seq"/> are dropped. Its mark, if it has
    /// one, is kept. Two draft branches of one reply verify side by side this way, and the one
    /// that held is copied into the other after.
    /// </summary>
    public void Follow(GpuSequence seq, GpuSequence source, int from)
    {
        if (!CanFollow)
        {
            throw new InvalidOperationException("following a sequence needs a single engine without windowed layers or visits");
        }
        Live(seq);
        Live(source);
        if (source.VerifyRows != 0)
        {
            throw new InvalidOperationException("a sequence is followed between steps, not with a verify's rows still to accept");
        }
        if (seq.ExactRows != source.ExactRows || seq.ExactF16 != source.ExactF16 || seq.Passes != source.Passes)
        {
            throw new InvalidOperationException("a sequence follows only one with the same exact rows and passes (its fork)");
        }
        int at = source.Position;
        from = Math.Clamp(from, 0, Math.Min(at, seq.Position));
        seq.Extended = source.Extended;
        seq.RopeChosen = source.RopeChosen;
        if (EnsureKv(seq, at + 1))
        {
            _graphReady = false;
        }
        void Range(IntPtr dst, IntPtr src, long a, long b, string what)
        {
            if (b > a)
            {
                Check(Native.amqe_copy_async(_engine, dst + (nint)a, src + (nint)a, (nuint)(b - a), 3), what);
            }
        }
        for (int i = 0; i < source.Slots; i++)
        {
            if (Slot(i).Plan.Attention is not null)
            {
                long a = KvBytes(i, from, source), b = KvBytes(i, at, source);
                Range(seq.K[i], source.K[i], a, b, "follow");
                Range(seq.V[i], source.V[i], a, b, "follow");
            }
            if (source.State[i] != IntPtr.Zero)
            {
                Check(Native.amqe_copy_async(_engine, seq.State[i], source.State[i], (nuint)Slot(i).StateBytes, 3), "follow");
                if (source.Conv[i] != IntPtr.Zero)
                {
                    Check(Native.amqe_copy_async(_engine, seq.Conv[i], source.Conv[i], (nuint)Slot(i).ConvHistoryBytes, 3), "follow");
                }
            }
            if (source.NgramTok[i] != IntPtr.Zero)
            {
                var ng = Slot(i).Ngram!;
                Check(Native.amqe_copy_async(_engine, seq.NgramTok[i], source.NgramTok[i], (nuint)ng.TokBytes, 3), "follow");
                Check(Native.amqe_copy_async(_engine, seq.NgramConv[i], source.NgramConv[i], (nuint)ng.ConvBytes, 3), "follow");
            }
        }
        FollowIndex(source, seq, from, at);
        if (HasDrafter && _block is null && source.MtpValid && source.MtpPending != IntPtr.Zero && seq.MtpPending != IntPtr.Zero)
        {
            // The drafter's rows run one position behind the model's; a sequence it had passed by needs all of them.
            if (_mtp is not null && source.MtpK != IntPtr.Zero)
            {
                long a = seq.MtpValid ? MtpKvBytes(Math.Max(0, from - 1), source) : 0, b = MtpKvBytes(at, source);
                Range(seq.MtpK, source.MtpK, a, b, "follow");
                Range(seq.MtpV, source.MtpV, a, b, "follow");
            }
            Check(Native.amqe_copy_async(_engine, seq.MtpPending, source.MtpPending, (nuint)(MtpWidth * 4), 3), "follow");
            seq.MtpValid = true;
        }
        else
        {
            seq.MtpValid = false;
        }
        seq.RopeDelta = source.RopeDelta;
        UploadPos(seq.Pos, at, ExactSpec(seq), ropeDelta: seq.RopeDelta);
        Check(Native.amqe_sync(_engine), "follow");
        seq.Position = at;
        seq.VerifyRows = 0;
    }

    // A block-sparse indexer's rows for Follow: keys from `from` on, and the blocks from the one
    // `from` falls in (a block is written once it is whole). Nothing without an indexer.
    private void FollowIndex(GpuSequence source, GpuSequence seq, int from, int at)
    {
        if (seq.SparsePrefix != source.SparsePrefix)
        {
            seq.SparsePrefix = source.SparsePrefix;   // a prefix goes with the rows it stands on
            _graphReady = false;
        }
        if (!HasIndex)
        {
            return;
        }
        void Rows(IntPtr dstKeys, IntPtr srcKeys, IntPtr dstBlocks, IntPtr srcBlocks, IndexDevice ix, int start)
        {
            long a = IndexKeyBytes(ix, start), b = IndexKeyBytes(ix, at);
            if (b > a)
            {
                Check(Native.amqe_copy_async(_engine, dstKeys + (nint)a, srcKeys + (nint)a, (nuint)(b - a), 3), "follow");
            }
            long block = ix.Op.HeadDim * 4L;
            long c = Math.Max(0, IndexBlockBytes(ix, start) - block), d = IndexBlockBytes(ix, at);
            if (d > c)
            {
                Check(Native.amqe_copy_async(_engine, dstBlocks + (nint)c, srcBlocks + (nint)c, (nuint)(d - c), 3), "follow");
            }
        }
        for (int i = 0; i < source.Slots; i++)
        {
            if (Slot(i).Index is { } ix)
            {
                Rows(seq.IxKeys![i], source.IxKeys![i], seq.IxBlocks![i], source.IxBlocks![i], ix, from);
            }
        }
        if (_mtp?.Layer?.Index is { } mix && source.MtpIxKeys != IntPtr.Zero && seq.MtpIxKeys != IntPtr.Zero && source.MtpValid)
        {
            Rows(seq.MtpIxKeys, source.MtpIxKeys, seq.MtpIxBlocks, source.MtpIxBlocks, mix, seq.MtpValid ? Math.Max(0, from - 1) : 0);
        }
    }
}
