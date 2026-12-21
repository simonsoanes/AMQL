namespace Amql.Train;

/// <summary>
/// The model's side of streamed training (<see cref="ParameterStream"/>): the names of its units, and each layer run
/// inside a scope the stream opens (its weights resident for the forward, again with their gradients for the
/// recomputed backward). Everything else goes through <see cref="ParameterSet.Get"/>, which tells the stream which
/// weights are read; the arithmetic is the resident path's, kernel for kernel.
/// </summary>
public sealed partial class TrainableModel
{
    internal const string EmbedUnit = "embed";
    internal const string FinalUnit = "final";
    internal const string HeadUnit = "head";

    internal static string LayerUnit(int layer) => $"L{layer}";

    internal static string ExpertUnit(string layerUnit, int expert) => $"{layerUnit}.E{expert}";

    /// <summary>The stream that holds this model's weights; null keeps them all resident (the default).</summary>
    public ParameterStream? Stream { get; internal set; }

    /// <summary>Why this model cannot be trained streamed, or null.</summary>
    internal string? StreamRefusal()
    {
        if (_plan.RunsByVisit) return "a plan that runs by visit (a depth loop, a block residual or a row-exact operator)";
        if (_shard is not null) return "tensor-parallel training (--tp, --tp-local)";
        if (_plan.Layers.Count == 0) return "a model without layers";
        if (!RecomputeLayers) return "--no-recompute (a layer's weights would have to stay resident until its backward)";
        return null;
    }

    /// <summary>
    /// One layer under streaming: <see cref="Ops.Recompute"/>'s arithmetic exactly (the layer run without keeping its
    /// activations, then again in the backward pass), each run inside a scope of the stream: weights for the forward,
    /// weights and gradients for the backward. A tape that does not record (evaluation) runs the layer once, in a
    /// forward scope.
    /// </summary>
    private Var StreamedLayer(Tape tape, Var x, int layer, Func<Tape, Var, Var> segment)
    {
        var s = Stream!;
        var b = tape.Backend;
        if (!tape.Recording)
        {
            using (s.OpenLayer(layer, backward: false))
            {
                return segment(tape, x);
            }
        }
        if (!RecomputeLayers)
        {
            throw new InvalidOperationException("streamed training recomputes every layer");
        }
        Tensor result;
        using (s.OpenLayer(layer, backward: false))
        using (var first = new Tape(b) { Recording = false })
        {
            var output = segment(first, Var.Constant(x.Value));
            result = b.Alloc(output.Rows, output.Cols);
            b.Copy(output.Value, result);
        }
        var y = tape.Output(result, true);
        tape.Record(y, () =>
        {
            using var scope = s.OpenLayer(layer, backward: true);
            using var again = new Tape(b) { Parent = tape };
            var inner = again.Input(x.Value, x.RequiresGrad);
            var output = segment(again, inner);
            again.Backward(output, rootGrad: y.Grad!);
            if (x.RequiresGrad && inner.Grad is not null)
            {
                b.Axpby(1f, inner.Grad, 1f, tape.GradOf(x));
            }
        });
        return y;
    }
}
