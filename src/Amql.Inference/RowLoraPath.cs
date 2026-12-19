namespace Amql.Inference;

/// <summary>
/// A LoRA's own path beside the frozen weights on the managed runtime: for each layer it updates,
/// <c>scale · B · (A · act)</c> added to the FFN's output, with act the down-projection's input; times the
/// row's shared-expert scale <c>sigmoid(gate·x)</c> where the update sits on a shared expert, as the merged
/// down-projection's output is scaled. It is the reference the device seam (<see cref="GpuEngine.LoadLora"/>)
/// is compared with, and what the trainer's forward pass runs.
/// </summary>
public static class RowLoraPath
{
    /// <summary>One layer's update, as the path reads it: A is rank × inter, B is hidden × rank, row-major.</summary>
    public sealed record Layer(LoraSite Site, int Rank, double Scale, float[] A, float[] B);

    /// <summary>The updates of <paramref name="targets"/> by layer, each at <paramref name="weight"/>; a target that
    /// is not the down-projection of a layer's site (<see cref="LoraSites.Of"/>) is refused by name.</summary>
    public static Dictionary<int, Layer> Layers(ComponentOpPlan plan, IReadOnlyList<LoraTargetWeights> targets, double weight = 1.0)
    {
        var layers = new Dictionary<int, Layer>();
        foreach (var t in targets)
        {
            int at = LoraSites.LayerOf(plan, t.Key);
            if (at < 0)
            {
                throw new InvalidDataException($"{t.Key} is not a down-projection a LoRA's own path can run beside " +
                    "(a dense FFN's, or a shared expert's, reaching the residual directly)");
            }
            var site = LoraSites.Of(plan, at, out _)!;
            if (t.Rows != plan.HiddenSize || t.Cols != site.Ffn.IntermediateSize)
            {
                throw new InvalidDataException($"{t.Key} is {t.Rows}×{t.Cols}, the model's {plan.HiddenSize}×{site.Ffn.IntermediateSize}");
            }
            if (layers.ContainsKey(at))
            {
                throw new InvalidDataException($"{t.Key} is updated twice");
            }
            layers[at] = new Layer(site, t.Rank, t.Scale * weight, t.A, t.B);
        }
        return layers;
    }

    /// <summary>Runs <paramref name="targets"/> beside <paramref name="runtime"/>'s weights from now on
    /// (<see cref="GenericRuntime.FfnAdapter"/>); null takes the path away.</summary>
    public static void Attach(GenericRuntime runtime, IReadOnlyList<LoraTargetWeights>? targets, double weight = 1.0)
    {
        if (targets is null)
        {
            runtime.FfnAdapter = null;
            return;
        }
        var layers = Layers(runtime.Plan, targets, weight);
        runtime.FfnAdapter = (layer, hf) => layers.TryGetValue(layer, out var l) ? Addend(runtime, l, hf) : null;
    }

    /// <summary>The update's contribution to its layer's FFN output for every row of <paramref name="hf"/>
    /// (the FFN's input), rows × hidden; null when B is all zero and it adds nothing.</summary>
    public static Tensor2D? Addend(GenericRuntime rt, Layer l, Tensor2D hf)
    {
        if (Array.TrueForAll(l.B, b => b == 0f))
        {
            return null;
        }
        int hidden = rt.Plan.HiddenSize, inter = l.Site.Ffn.IntermediateSize, rank = l.Rank, rows = hf.Rows;
        var act = Intermediate(rt, l.Site.Ffn, hf, hidden);
        float[]? gate = l.Site.Gate is { } gateRef ? rt.Weights.Vector(gateRef, hidden) : null;
        var u = new double[rank];
        var output = new float[rows * hidden];
        for (int r = 0; r < rows; r++)
        {
            var a = act.Row(r);
            double rowScale = gate is null ? l.Scale : l.Scale * GenericRuntime.SharedExpertScale(hf.Row(r), gate);
            for (int k = 0; k < rank; k++)
            {
                var ak = l.A.AsSpan(k * inter, inter);
                double s = 0;
                for (int j = 0; j < inter; j++)
                {
                    s += ak[j] * a[j];
                }
                u[k] = s * rowScale;
            }
            var o = output.AsSpan(r * hidden, hidden);
            for (int h = 0; h < hidden; h++)
            {
                double s = 0;
                for (int k = 0; k < rank; k++)
                {
                    s += l.B[h * rank + k] * u[k];
                }
                o[h] = (float)s;
            }
        }
        return new Tensor2D(output, rows, hidden);
    }

    /// <summary>A dense FFN's intermediate for every row of <paramref name="h"/>: what its down-projection reads.</summary>
    public static Tensor2D Intermediate(GenericRuntime rt, DenseFfnOp dense, Tensor2D h, int hidden)
    {
        var act = Activations.For(dense.Activation, dense.IsGated);
        var up = TensorOps.MatMulTransposedB(h, rt.Weights.Matrix(dense.Up, dense.IntermediateSize, hidden));
        var gate = dense.Gate is null
            ? null
            : TensorOps.MatMulTransposedB(h, rt.Weights.Matrix(dense.Gate, dense.IntermediateSize, hidden));
        for (int i = 0; i < up.Data.Length; i++)
        {
            up.Data[i] = gate is null ? act(up.Data[i]) : act(gate.Data[i]) * up.Data[i];
        }
        return up;
    }
}
