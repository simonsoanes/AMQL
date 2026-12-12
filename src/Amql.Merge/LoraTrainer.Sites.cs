using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Merge;

/// <summary>
/// Where a LoRA sits in one layer: on the down-projection of <see cref="Ffn"/>. With a <see cref="Gate"/> the
/// FFN is a routed FFN's shared expert, whose output joins the experts' sum scaled per row by
/// <c>sigmoid(Gate·x)</c> (x the FFN input); without one it is the layer's dense FFN.
/// </summary>
public sealed record LoraSite(DenseFfnOp Ffn, OperandRef? Gate);

public static partial class LoraTrainer
{
    /// <summary>
    /// The down-projection a LoRA can sit on in layer <paramref name="index"/>, or null with why not. A dense FFN
    /// reaching the residual without a post-norm (<see cref="PredicateBaker.IsEligible"/>, as before); or a routed
    /// FFN's shared expert, whose output (times its gate) is added to the routed experts' sum and the total to the
    /// residual: directly, or through a multi-stream residual's write gates. Anything else between the
    /// down-projection and the residual is refused, since the backward pass would not follow it.
    /// </summary>
    public static LoraSite? SiteOf(ComponentOpPlan plan, int index, out string? why)
    {
        var layer = plan.Layers[index];
        why = null;
        if (PredicateBaker.IsEligible(layer))
            return new LoraSite(layer.Ffn!.Dense!, null);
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

    private static LoraSite Site(ComponentOpPlan plan, int index) =>
        SiteOf(plan, index, out var why) ?? throw new MergeException($"layer {index} takes no LoRA: {why}");

    /// <summary>
    /// The loss gradient on one row of a layer's FFN output, from the gradient on the residual row it is written to:
    /// the row itself for a single-stream residual; <c>Σ_s gate_s · dx_s</c> for a multi-stream one, whose write is
    /// <c>x_s += out · gate_s</c> (the gates read the residual before the write, so they do not depend on the output).
    /// Then times the row's shared-expert scale, when the LoRA sits on a shared expert. Null when the row is the
    /// gradient as it is (a dense FFN in a single-stream residual).
    /// </summary>
    private static float[]? OutputGrad(ReadOnlySpan<float> dx, int hidden, ReadOnlySpan<float> writeGates, float scale, bool scaled)
    {
        if (writeGates.IsEmpty && !scaled)
            return null;
        var g = new float[hidden];
        for (int i = 0; i < hidden; i++)
        {
            double sum = 0;
            if (writeGates.IsEmpty)
                sum = dx[i];
            else
                for (int s = 0; s < writeGates.Length; s++)
                    sum += writeGates[s] * dx[s * hidden + i];
            g[i] = (float)(sum * scale);
        }
        return g;
    }

    /// <summary>
    /// Back through a multi-stream residual's final read (GenericRuntime.HyperRead, without the write gates it does
    /// not use there): from the gradient on the read <paramref name="dRead"/> (rows × hidden) to the gradient on the
    /// streams (rows × streams·hidden). With n the per-stream RMS norm of x (times w + offset),
    /// <c>m = silu(Down·n / S)</c>, <c>σ = sigmoid(Up·m)</c> and <c>read = Σ_s σ_s ⊙ n_s / S</c>.
    /// </summary>
    internal static float[] MixerReadBackward(GenericRuntime rt, HyperConnectionOp op, Tensor2D x, float[] dRead)
    {
        int streams = op.Streams, hidden = op.HiddenSize, width = op.Width, low = op.Lowrank, rows = x.Rows;
        var w = rt.Weights.Vector(op.Norm, width);
        var down = rt.Weights.Matrix(op.Down, low, width).Data;   // low × width
        var up = rt.Weights.Matrix(op.Up, width, low).Data;       // width × low
        var dx = new float[rows * width];
        var n = new double[width];
        var inv = new double[streams];
        var pre = new double[low];
        var m = new double[low];
        var dPre = new double[low];
        var dn = new double[width];
        var dGate = new double[width];
        for (int r = 0; r < rows; r++)
        {
            var xr = x.Row(r);
            for (int s = 0; s < streams; s++)
            {
                double ss = 0;
                for (int i = 0; i < hidden; i++)
                    ss += (double)xr[s * hidden + i] * xr[s * hidden + i];
                inv[s] = 1.0 / Math.Sqrt(ss / hidden + op.Eps);
                for (int i = 0; i < hidden; i++)
                    n[s * hidden + i] = xr[s * hidden + i] * inv[s] * (w[s * hidden + i] + op.NormWeightOffset);
            }
            for (int k = 0; k < low; k++)
            {
                double sum = 0;
                for (int j = 0; j < width; j++)
                    sum += down[k * width + j] * n[j];
                pre[k] = sum / streams;
                m[k] = Silu(pre[k]);
            }
            // read_i = Σ_s σ(g_si)·n_si / S: its gradient on each n directly, and on each gate.
            var dr = dRead.AsSpan(r * hidden, hidden);
            for (int j = 0; j < width; j++)
            {
                double gj = 0;
                for (int k = 0; k < low; k++)
                    gj += up[j * low + k] * m[k];
                double sig = 1 / (1 + Math.Exp(-gj));
                double d = dr[j % hidden] / streams;
                dn[j] = d * sig;
                dGate[j] = d * n[j] * sig * (1 - sig);
            }
            // Through Up, the SiLU and Down to n.
            for (int k = 0; k < low; k++)
            {
                double dm = 0;
                for (int j = 0; j < width; j++)
                    dm += up[j * low + k] * dGate[j];
                double sig = 1 / (1 + Math.Exp(-pre[k]));
                dPre[k] = dm * sig * (1 + pre[k] * (1 - sig)) / streams;
            }
            for (int j = 0; j < width; j++)
            {
                double sum = 0;
                for (int k = 0; k < low; k++)
                    sum += down[k * width + j] * dPre[k];
                dn[j] += sum;
            }
            // Back through each stream's RMS norm, as the final norm's backward does.
            for (int s = 0; s < streams; s++)
            {
                double dot = 0;
                for (int i = 0; i < hidden; i++)
                    dot += dn[s * hidden + i] * (w[s * hidden + i] + op.NormWeightOffset) * xr[s * hidden + i];
                for (int i = 0; i < hidden; i++)
                {
                    int j = s * hidden + i;
                    double gy = dn[j] * (w[j] + op.NormWeightOffset);
                    dx[r * width + j] = (float)(gy * inv[s] - xr[j] * dot * inv[s] * inv[s] * inv[s] / hidden);
                }
            }
        }
        return dx;
    }

    private static double Silu(double z) => z / (1 + Math.Exp(-z));
}
