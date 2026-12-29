using Amql.Inference;

namespace Amql.Train;

/// <summary>
/// What a loop adapter's trainer (src/Amql.Train/Loop/LoopForward.cs) needs of the model: the residual that enters a
/// layer (the prelude), one layer on its own, and the layers from one on with the final norm or read (the coda). They
/// compute what <see cref="Hidden"/> computes, split where the loop is: the prelude, then the layers, then the coda give
/// <see cref="Hidden"/>'s value. Only the layer-major path is offered: not sharded, not by visits, without taps or
/// recorded expert choices. A streamed model (<see cref="ParameterStream"/>) runs each layer inside the stream's scope
/// (<see cref="StreamedLayer"/>, and <see cref="LoopScope"/> for the trainer's own segments), inside one
/// <see cref="LoopMicro"/> a sequence.
/// </summary>
public sealed partial class TrainableModel
{
    /// <summary>Why the model cannot be split for a loop, or null.</summary>
    public string? LoopRefusal()
    {
        if (_plan.RunsByVisit)
        {
            return "the model already runs by a schedule of visits";
        }
        if (_shard is not null)
        {
            return "a sharded model";
        }
        if (Stream is not null && !RecomputeLayers)
        {
            return "a streamed model without recompute";
        }
        if (Hooks is not null || Choices is not null)
        {
            return "taps or recorded expert choices";
        }
        return null;
    }

    private void LoopCheck()
    {
        if (LoopRefusal() is { } why)
        {
            throw new InvalidOperationException($"loop training: {why}");
        }
    }

    /// <summary>The residual entering layer <paramref name="end"/>: the embedding (on every stream of a multi-stream
    /// model), then layers [0, end). [Batch·Seq, streams·hidden].</summary>
    public Var LoopPrelude(Tape tape, TokenBatch batch, int end)
    {
        LoopCheck();
        if (batch.Seq > _maxSeq)
        {
            throw new ArgumentException($"sequence of {batch.Seq} exceeds the model's training length {_maxSeq}");
        }
        var x = EmbedBatch(tape, batch);
        if (_plan.FinalMixer is not null)
        {
            x = ExpandStreams(tape, x);
        }
        for (int l = 0; l < end; l++)
        {
            x = LoopSegment(tape, x, l, batch);
        }
        return x;
    }

    /// <summary>Layer <paramref name="l"/> alone on the residual <paramref name="x"/>.</summary>
    public Var LoopLayer(Tape tape, Var x, int l, TokenBatch batch)
    {
        LoopCheck();
        return _plan.FinalMixer is not null ? HyperLayer(tape, x, l, batch, batch.Ids) : Layer(tape, x, l, batch.Batch, batch.Seq, batch.Ids);
    }

    /// <summary>Layers [<paramref name="from"/>, end) on <paramref name="x"/>, each recomputed in the backward pass when
    /// <see cref="RecomputeLayers"/>, then the final norm (or a multi-stream model's final read): [Batch·Seq, hidden].</summary>
    public Var LoopCoda(Tape tape, Var x, int from, TokenBatch batch)
    {
        LoopCheck();
        for (int l = from; l < _plan.Layers.Count; l++)
        {
            x = LoopSegment(tape, x, l, batch);
        }
        return _plan.FinalMixer is not null ? HyperRead(tape, x, _plan.FinalMixer).Read : Norm(tape, x, _plan.FinalNorm!, _plan.HiddenSize);
    }

    private Var LoopSegment(Tape tape, Var x, int l, TokenBatch batch) =>
        Stream is not null ? StreamedLayer(tape, x, l, (t, input) => LoopLayer(t, input, l, batch))
        : RecomputeLayers ? Ops.Recompute(tape, x, (t, input) => LoopLayer(t, input, l, batch)) : LoopLayer(tape, x, l, batch);

    /// <summary>A sequence's outer scope under streaming (the final norm and the head are read in it); null resident.
    /// Every layer scope opens inside it; the caller keeps it open through the backward pass.</summary>
    public IDisposable? LoopMicro() => Stream?.OpenMicro(backward: false);

    /// <summary>Layer <paramref name="l"/>'s weights made resident for a forward or a recomputed backward (with
    /// <paramref name="backward"/>) under streaming; null resident.</summary>
    public IDisposable? LoopScope(int l, bool backward) => Stream?.OpenLayer(l, backward);

    /// <summary>The frozen head as the trainer's loss reads it: its weight [vocab, hidden], multiplier and soft cap.</summary>
    public (Var Head, float Multiplier, float? Softcap) LoopHead()
    {
        var o = _plan.Output!;
        if (o.StoredRows != o.VocabSize)
        {
            throw new InvalidOperationException($"loop training: a head of {o.StoredRows} stored rows for a vocabulary of {o.VocabSize}");
        }
        return (Wd(o.Projection, o.StoredRows, o.HiddenSize), (float)(o.Multiplier ?? 1.0), o.LogitSoftcapping is { } cap ? (float)cap : null);
    }
}
