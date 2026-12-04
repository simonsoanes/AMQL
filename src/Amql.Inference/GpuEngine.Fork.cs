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
    /// The source keeps its mark; the fork has none. Sequences run by visits (looped
    /// plans) cannot be forked: their slots do not batch either.
    /// </para>
    /// </summary>
    public GpuSequence Fork(GpuSequence source)
    {
        if (_visits is not null)
        {
            throw NotOnVisits("a fork");
        }
        if (_shard?.Coordinator is not null && !_tpQuiet)
        {
            return ShardFork(source);   // forked here, then on every worker
        }
        Live(source);
        if (source.VerifyRows != 0)
        {
            throw new InvalidOperationException("a sequence is forked between steps, not with a verify's rows still to accept");
        }
        int at = source.Position;
        var seq = NewSequence();
        try
        {
            SetExactRows(seq, source.ExactRows, source.ExactF16);
            seq.Extended = source.Extended;
            seq.RopeChosen = source.RopeChosen;
            EnsureKv(seq, at + 1);
            seq.WinBase = source.WinBase;
            for (int i = 0; i < _layers.Length; i++)
            {
                long kv = Windowed(i) ? WinBytes(i, at - source.WinBase)
                    : _layers[i].Plan.Attention is not null ? KvBytes(i, at, source) : 0;
                if (kv > 0)
                {
                    Check(Native.amqe_copy_async(_engine, seq.K[i], source.K[i], (nuint)kv, 3), "fork");
                    Check(Native.amqe_copy_async(_engine, seq.V[i], source.V[i], (nuint)kv, 3), "fork");
                }
                if (source.State[i] != IntPtr.Zero)
                {
                    Check(Native.amqe_copy_async(_engine, seq.State[i], source.State[i], (nuint)_layers[i].StateBytes, 3), "fork");
                    if (source.Conv[i] != IntPtr.Zero)
                    {
                        Check(Native.amqe_copy_async(_engine, seq.Conv[i], source.Conv[i], (nuint)_layers[i].ConvHistoryBytes, 3), "fork");
                    }
                }
                if (source.NgramTok[i] != IntPtr.Zero)
                {
                    var ng = _layers[i].Ngram!;
                    Check(Native.amqe_copy_async(_engine, seq.NgramTok[i], source.NgramTok[i], (nuint)ng.TokBytes, 3), "fork");
                    Check(Native.amqe_copy_async(_engine, seq.NgramConv[i], source.NgramConv[i], (nuint)ng.ConvBytes, 3), "fork");
                }
            }
            ForkIndex(source, seq, at);   // a block-sparse indexer's rows; nothing without one
            seq.MtpValid = false;
            if (HasDrafter && source.MtpValid && source.MtpPending != IntPtr.Zero && seq.MtpPending != IntPtr.Zero)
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
}
