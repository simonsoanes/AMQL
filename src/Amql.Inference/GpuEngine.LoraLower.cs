namespace Amql.Inference;

// ── The layers below a LoRA, read once for a training run ────────────────────────────────────────────────────
//
// A LoRA trainer's factors change nothing below the lowest layer they sit at: the residual entering that layer, for a
// given stretch of tokens after a given context, is the same at every step. So a pass may keep it (the rows of the
// residual entering layer L, every stream of a multi-stream residual) and a later pass over the same tokens after the
// same context may start there, running layers L and up only (Forward's firstLayer).
//
// Why that is the whole of it: a layer reads the residual (_x), the token ids (an n-gram embedding), the rotary
// tables, and its own per-sequence state (KV rows, recurrent state and convolution history, n-gram history, index
// keys), nothing of another layer's. So layer L and up see exactly what they would have seen; the layers below are not
// run, and their per-sequence state for the rows of such a pass is not written. The sequence's state below L is then
// stale for those rows: a pass that starts at L must be followed by a rewind to a mark at or before its first row, or a
// reset, before anything runs the layers below again (the trainer's passes always are). LowerLayersRefusal names
// what breaks the argument: state that crosses layers (windowed caches that slide by every layer's rows), probes and
// taps someone has switched on, distributed or looped plans.
//
// LowerUndrafted: drafters. A pass here, from or keeping kept rows, feeds no drafter's caches but an MTP drafter's.
// A block drafter's caches are built from rows tapped at some layers (possibly below L, which such a pass does not
// run) into the engine's tap scratch, then committed to the sequence's own ring (BlockCatchUp); an attached drafter
// reads the sequence's own KV cache (every layer's) when that sequence drafts. Both are read only by a Draft of that
// same sequence, and the trainer's sequence never drafts or verifies (its greedy decodes step one token at a time). So
// such a pass skips the taps and the catch-up, and leaves the sequence's drafter marked behind (MtpValid false): a
// Draft on it would give nothing, never stale drafts. The tap scratch is then not written by these passes at all, so
// what an owner's Verify tapped there is untouched until its Accept (a full trainer pass would have overwritten it
// whenever its rows reached the window). An MTP drafter reads only the final hidden state and the tokens, which a pass
// from L computes exactly: it is fed as before.
//
// ResetFrom starts a sequence again for the layers from L only, keeping the layers below and the mark: the trainer's
// prefix, read in full once (its KV and state below L kept under the mark), is read again for new factors from its
// kept residual, layers L and up.

/// <summary>The residual entering one layer for a stretch of tokens, kept on the device or in host memory.</summary>
public sealed class LoraLowerRows
{
    internal LoraLowerRows(int layer, int rows, long bytes)
    {
        Layer = layer;
        Rows = rows;
        Bytes = bytes;
    }

    /// <summary>The layer whose input the rows are.</summary>
    public int Layer { get; }

    /// <summary>The tokens they stand for.</summary>
    public int Rows { get; }

    public long Bytes { get; }

    public bool OnDevice => Device != IntPtr.Zero;

    /// <summary>Whether a pass has kept them (a pass may start from them only then).</summary>
    public bool Filled { get; internal set; }

    internal IntPtr Device;
    internal float[]? Host;
    internal bool Freed;
}

public sealed partial class GpuEngine
{
    private int _lowerLayer = -1;
    private IntPtr _lowerFrom, _lowerInto;
    private int _passRow;
    private int _lowerHeld;

    /// <summary>Floats in one row of the residual: the hidden width times the streams of a multi-stream residual.</summary>
    public int ResidualWidth => _resWidth;

    /// <summary>Kept residual rows not freed yet.</summary>
    public int LowerRowsHeld => _lowerHeld;

    /// <summary>Why a pass here may not start at <paramref name="layer"/> from a kept residual, or null.</summary>
    public string? LowerLayersRefusal(int layer)
    {
        // First: a visit engine holds no layers of its own (_layers is empty), and its BatchRefusal is null when it batches.
        if (_visits is not null)
            return "a plan run by visits (looped depth) has no pass that starts at a layer";
        if (layer <= 0 || layer >= _layers.Length)
            return layer <= 0 ? "no layer below the lowest LoRA layer" : "no such layer";
        if (_shard is not null)
            return "a distributed model runs its layers apart";
        if (_window > 0)
            return "windowed caches slide by rows run, every layer's";
        if (SelectionProbe is not null || RoutingTap is not null || QueryProbe is not null || BlockListProbe is not null || ResidualTap is not null ||
            MixerInputTap is not null || BlockTapProbe is not null || _massOut != IntPtr.Zero || _gramLayer >= 0)
            return "a probe or a tap reads every layer";
        return null;
    }

    /// <summary>Room for <paramref name="rows"/> rows of the residual entering <paramref name="layer"/>: on the
    /// device, or in host memory (uploaded for each pass that starts from them).</summary>
    public LoraLowerRows NewLowerRows(int layer, int rows, bool onDevice)
    {
        if (rows < 1)
            throw new ArgumentOutOfRangeException(nameof(rows));
        long bytes = (long)rows * _resWidth * 4;
        var r = new LoraLowerRows(layer, rows, bytes);
        if (onDevice)
            r.Device = Alloc(bytes);
        else
            r.Host = new float[(long)rows * _resWidth];
        _lowerHeld++;
        return r;
    }

    public void FreeLowerRows(LoraLowerRows r)
    {
        if (r.Freed)
            return;
        r.Freed = true;
        if (r.Device != IntPtr.Zero)
        {
            Free(r.Device);
            r.Device = IntPtr.Zero;
        }
        r.Host = null;
        _lowerHeld--;
    }

    /// <summary>Starts the sequence again at position 0 for the layers from <paramref name="layer"/> on: their
    /// recurrent state and histories zeroed, the layers below left as they are, and the mark kept. Only a pass that
    /// starts at that layer may follow (or a rewind).</summary>
    public void ResetFrom(GpuSequence seq, int layer)
    {
        if (LowerLayersRefusal(layer) is { } why)
            throw new InvalidOperationException($"a reset from layer {layer}: {why}");
        Live(seq);
        seq.RopeDelta = 0;
        seq.RopeImages = null;
        UploadPos(seq.Pos, 0, ExactSpec(seq));
        if (seq.MtpPos != IntPtr.Zero)
            UploadPos(seq.MtpPos, 0, ExactSpec(seq));
        for (int i = layer; i < _layers.Length; i++)
        {
            if (seq.State[i] != IntPtr.Zero)
            {
                Check(Native.amqe_memset(_engine, seq.State[i], 0, (nuint)_layers[i].StateBytes), "reset");
                if (seq.Conv[i] != IntPtr.Zero)
                    Check(Native.amqe_memset(_engine, seq.Conv[i], 0, (nuint)_layers[i].ConvHistoryBytes), "reset");
            }
            if (seq.NgramTok[i] != IntPtr.Zero)
            {
                var ng = _layers[i].Ngram!;
                Check(Native.amqe_ngram_init(_engine, seq.NgramTok[i], ng.Eos, ng.N - 1, seq.NgramConv[i], (nuint)ng.ConvBytes), "reset ngram");
            }
        }
        Check(Native.amqe_sync(_engine), "reset");
        seq.Position = 0;
        seq.RopeChosen = false;
        seq.MtpValid = _mtp is not null;
        seq.VerifyRows = 0;
    }

    /// <summary>A prefill that keeps the residual entering the rows' layer (<paramref name="start"/> false: every
    /// layer runs) or starts there from them (true: the layers below are not run). Their rows are the tokens'.</summary>
    public float[] PrefillLower(GpuSequence seq, LoraTraining t, ReadOnlySpan<int> tokens, LoraLowerRows rows, bool start)
    {
        BeginLower(t, rows, tokens.Length, start);
        try
        {
            var logits = Prefill(seq, tokens);
            if (!start)
                Kept(t, rows);
            return logits;
        }
        finally
        {
            EndLower();
        }
    }

    private void BeginLower(LoraTraining t, LoraLowerRows rows, int tokens, bool start)
    {
        LiveTraining(t);
        if (rows.Freed)
            throw new ObjectDisposedException(nameof(LoraLowerRows));
        if (rows.Rows != tokens)
            throw new ArgumentException($"kept rows for {rows.Rows} tokens, not {tokens}");
        if (LowerLayersRefusal(rows.Layer) is { } why)
            throw new InvalidOperationException($"a pass from layer {rows.Layer}: {why}");
        if (start && !rows.Filled)
            throw new InvalidOperationException("a pass starts only from rows a pass has kept");
        IntPtr at = rows.Device;
        if (at == IntPtr.Zero)
        {
            if (t.LowerStageBytes < rows.Bytes)
            {
                if (t.LowerStage != IntPtr.Zero)
                    Free(t.LowerStage);
                t.LowerStage = IntPtr.Zero;
                t.LowerStageBytes = 0;
                t.LowerStage = Alloc(rows.Bytes);
                t.LowerStageBytes = rows.Bytes;
            }
            at = t.LowerStage;
            if (start)
                Upload(at, rows.Host!);
        }
        _lowerLayer = rows.Layer;
        if (start)
            _lowerFrom = at;
        else
            _lowerInto = at;
    }

    // After a pass that kept the rows: the host's copy, where they live there.
    private void Kept(LoraTraining t, LoraLowerRows rows)
    {
        if (rows.Host is not null)
            Download(rows.Host, t.LowerStage);
        else
            Check(Native.amqe_sync(_engine), "kept rows");
        rows.Filled = true;
    }

    // Always, however the pass ended: no pass after it starts from or keeps rows.
    private void EndLower()
    {
        _lowerLayer = -1;
        _lowerFrom = _lowerInto = IntPtr.Zero;
        _passRow = 0;
    }

    // Forward's hooks: the chunk's rows of the kept residual into the residual, or the residual into them.
    private void LowerStart(int rows)
    {
        long bytes = (long)_resWidth * 4;
        Check(Native.amqe_copy_async(_engine, _x, _lowerFrom + (nint)(_passRow * bytes), (nuint)(rows * bytes), 3), "kept rows");
    }

    private void LowerKeep(int rows)
    {
        long bytes = (long)_resWidth * 4;
        Check(Native.amqe_copy_async(_engine, _lowerInto + (nint)(_passRow * bytes), _x, (nuint)(rows * bytes), 3), "kept rows");
    }
}
