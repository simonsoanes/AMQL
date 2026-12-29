namespace Amql.Train;

/// <summary>
/// A frozen model's forward with a loop adapter's bridge (docs/loop-adapter-training.md, "The method"): the layers
/// [Start, End) run <c>T</c> times, every pass after the first begun by the entry and joined by the mixers, as the
/// inference runtime runs them (<c>GenericRuntime.LoopAdapter.cs</c>), then the layers after the range and the final
/// norm. Pass 0 has no bridge in it, so it is run untaped. Each layer of an extra pass is a recomputed segment with its
/// bridge inside: the bridge's intermediates are made again in the backward pass, never kept.
///
/// The gradient flows into the bridge through every later pass and the coda, and through the previous pass's exit
/// that the entry and the mixers read (no detach), as in the reference trainer. The anchor (the residual entering the
/// range) is a constant: the layers below are frozen.
/// </summary>
public static class LoopForward
{
    /// <summary>Why the bridge cannot run over the model, or null.</summary>
    public static string? Refusal(TrainableModel model, LoopBridgeShape shape)
    {
        var plan = model.Plan;
        if (model.LoopRefusal() is { } why)
        {
            return why;
        }
        if (plan.ResidualStreams != shape.Streams || plan.HiddenSize != shape.Hidden)
        {
            return $"the bridge is for a residual of {shape.Streams} x {shape.Hidden}, the model's is {plan.ResidualStreams} x {plan.HiddenSize}";
        }
        if (shape.End > plan.Layers.Count)
        {
            return $"a loop over layers {shape.Start} to {shape.End - 1} of a model with {plan.Layers.Count}";
        }
        for (int l = shape.Start; l < shape.End; l++)
        {
            if (plan.Layers[l].Ngram is not null)
            {
                return $"layer {l} of the loop adds an n-gram embedding";
            }
            if (plan.Layers[l].Attention?.Window is not null)
            {
                return $"layer {l} of the loop attends over a sliding window";
            }
        }
        return shape.Refusal();
    }

    /// <summary>The range's layers once, untaped: the residual pass 0 leaves, from the anchor. [rows, width]; the
    /// caller owns it.</summary>
    public static Tensor FirstPass(TrainableModel model, LoopBridgeShape shape, Tensor anchor, TokenBatch batch)
    {
        var b = model.Backend;
        using var tape = new Tape(b) { Recording = false };
        var x = Var.Constant(anchor);
        for (int l = shape.Start; l < shape.End; l++)
        {
            int layer = l;
            x = LoopOps.Recompute(tape, model, layer, x, (t, input) => model.LoopLayer(t, input, layer, batch));
        }
        var kept = b.Alloc(x.Rows, x.Cols);
        b.Copy(x.Value, kept);
        return kept;
    }

    /// <summary>
    /// The hidden rows after the final norm at <paramref name="passes"/> passes, [Batch·Seq, hidden], on
    /// <paramref name="tape"/>. <paramref name="anchor"/> is the residual entering the range;
    /// <paramref name="firstExit"/> what pass 0 left (<see cref="FirstPass"/>), both owned by the caller. One pass is the
    /// model as it stands.
    /// </summary>
    public static Var Hidden(Tape tape, TrainableModel model, LoopBridge bridge, TokenBatch batch, Tensor anchor, Tensor firstExit,
        int passes, int trainedPasses)
    {
        var s = bridge.Shape;
        if (passes < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(passes), $"{passes} passes");
        }
        int group = s.Hidden;
        double eps = s.Eps;
        var previous = Var.Constant(firstExit);
        for (int pass = 1; pass < passes; pass++)
        {
            var (p, left) = LoopOps.Slots(pass, passes, s.Slots, trainedPasses);
            Var x = previous;
            for (int l = s.Start; l < s.End; l++)
            {
                int layer = l;
                bool mixes = bridge.Mixers.TryGetValue(layer, out var mixer);
                if (layer == s.Start)
                {
                    // The entry (and a mixer before the first layer) read only the previous exit; the anchor is a constant.
                    x = LoopOps.Recompute(tape, model, layer, previous, (t, prev) =>
                    {
                        var y = LoopOps.Entry(t, Var.Constant(anchor), prev, bridge.Entry, p, left, group, eps);
                        if (mixes)
                        {
                            y = LoopOps.Mix(t, y, prev, mixer!, p, left, group, eps);
                        }
                        return model.LoopLayer(t, y, layer, batch);
                    });
                }
                else if (mixes)
                {
                    x = LoopOps.Recompute2(tape, model, layer, x, previous, (t, input, prev) =>
                        model.LoopLayer(t, LoopOps.Mix(t, input, prev, mixer!, p, left, group, eps), layer, batch));
                }
                else
                {
                    x = LoopOps.Recompute(tape, model, layer, x, (t, input) => model.LoopLayer(t, input, layer, batch));
                }
            }
            previous = x;
        }
        return model.LoopCoda(tape, previous, s.End, batch);
    }
}
