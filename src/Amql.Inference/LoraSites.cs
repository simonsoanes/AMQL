using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// Where a LoRA sits in one layer: on the down-projection of <see cref="Ffn"/>. With a <see cref="Gate"/> the
/// FFN is a routed FFN's shared expert, whose output joins the experts' sum scaled per row by
/// <c>sigmoid(Gate·x)</c> (x the FFN input); without one it is the layer's dense FFN.
/// </summary>
public sealed record LoraSite(DenseFfnOp Ffn, OperandRef? Gate);

/// <summary>The down-projections a LoRA's own path can run beside: the one rule the trainer
/// (<c>LoraTrainer</c>), the managed seam (<see cref="RowLoraPath"/>) and the device seam
/// (<see cref="GpuEngine.LoadLora"/>) all read.</summary>
public static class LoraSites
{
    /// <summary>
    /// The down-projection a LoRA can sit on in layer <paramref name="index"/>, or null with why not. A dense FFN
    /// reaching the residual without a post-norm; or a routed FFN's shared expert, whose output (times its gate)
    /// is added to the routed experts' sum and the total to the residual: directly, or through a multi-stream
    /// residual's write gates. Anything else between the down-projection and the residual is refused, since
    /// neither the trainer's backward pass nor a served addend would follow it.
    /// </summary>
    public static LoraSite? Of(ComponentOpPlan plan, int index, out string? why)
    {
        var layer = plan.Layers[index];
        why = null;
        if (layer.Ffn?.Dense is not null && layer.PostFfnNorm is null)
        {
            return new LoraSite(layer.Ffn.Dense, null);
        }
        if (layer.Ffn?.Routed is not { } routed)
        {
            why = layer.Ffn?.Dense is null ? "it has no FFN" : "a post-FFN norm would rescale the update";
            return null;
        }
        why = routed.SharedExpert is null ? "its FFN is routed experts with no shared expert"
            : routed.Hybrid is not null ? "its experts run beside a dense FFN under a norm"
            : routed.StackOnly ? "its experts run on another node"
            : layer.PostFfnNorm is not null ? "a post-FFN norm would rescale the update"
            : layer.MixerHyperConnection is null && (layer.ParallelResidual || layer.OutputScale is not null || plan.ResidualScale != 1.0)
                ? "the FFN's output is scaled or joined to the attention's on its way to the residual"
            : null;
        return why is null ? new LoraSite(routed.SharedExpert!, routed.SharedExpertGate) : null;
    }

    /// <summary>The layer whose site's down-projection is the stored tensor <paramref name="key"/>
    /// (<c>object/tensor</c>, as <see cref="LoraTargetWeights.Key"/> writes it), or -1.</summary>
    public static int LayerOf(ComponentOpPlan plan, string key)
    {
        for (int i = 0; i < plan.Layers.Count; i++)
        {
            if (Of(plan, i, out _) is { } site && site.Ffn.Down.ObjectId + "/" + site.Ffn.Down.TensorName == key)
            {
                return i;
            }
        }
        return -1;
    }
}
