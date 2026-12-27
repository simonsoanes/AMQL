using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// The row-exact path's mixers and FFNs that are not softmax attention over
/// plain projections: delta-rule linear attention with a per-channel bounded
/// decay, softmax attention with low-rank normed projections and a shared key
/// part, a softcapped-GLU dense FFN, packed experts in a latent width with a
/// shared expert, and a depth mix with a score scale, gains or raw values.
/// A token at a time; this is the reference the device paths are held to.
/// </summary>
public sealed partial class GenericRuntime
{
    /// <summary>
    /// Why this (host) row path cannot run the plan, or null when it can. Plans
    /// without the ops of this file are judged by <see cref="RowPathRefusal"/>,
    /// which stays the contract of the device engine and the trainer: they
    /// refuse every plan this method alone accepts.
    /// </summary>
    internal static string? HostRowPathRefusal(ComponentOpPlan plan)
    {
        bool extended = plan.BlockResidual is { OutputQuery.HasOptions: true } || plan.Layers.Any(l =>
            l.ChannelDelta is not null || l.LatentAttention is not null || l.MixerInputMix is { HasOptions: true } ||
            l.FfnInputMix is { HasOptions: true } || l.Ffn?.Dense?.GatePolicy is not null || l.Ffn?.Routed is { Latent: not null });
        if (!extended)
        {
            return RowPathRefusal(plan);
        }
        if (plan.StateLoop is not null || plan.DepthLoop is not null || plan.Diffusion is not null || plan.FinalMixer is not null ||
            plan.FinalRead is not null || plan.ResidualScale != 1.0)
        {
            return "a loop, masked diffusion, a gated residual or a residual scale beside channel-delta or latent-attention layers";
        }
        if (plan.Embedding is null || plan.Output is null || plan.FinalNorm is null)
        {
            return "no embedding, final norm or output head";
        }
        if (plan.Embedding.Norm is { Kind: not NormType.RmsNorm } || plan.FinalNorm.Kind != NormType.RmsNorm || plan.FinalNorm.Bias is not null ||
            plan.Output.Multiplier is not null)
        {
            return "a LayerNorm at the embedding or the final norm, or an output multiplier";
        }
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            var layer = plan.Layers[l];
            if (layer.Branch is not null || layer.StreamResidual is not null || layer.LinearAttention is not null || layer.Conv is not null ||
                layer.Attention is not null || layer.MixerHyperConnection is not null || layer.Ngram is not null ||
                layer.OutputScale is not null || layer.ParallelResidual || layer.MessageGates is not null ||
                layer.MixerOutputConv is not null || layer.FfnOutputConv is not null || layer.QInputNorm is not null ||
                layer.PostAttentionNorm is not null || layer.PostFfnNorm is not null)
            {
                return $"layer {l}: a layer form the row path does not run beside channel-delta or latent-attention layers";
            }
            if ((layer.ChannelDelta is null) == (layer.LatentAttention is null))
            {
                return $"layer {l}: neither channel-delta nor latent attention";
            }
            foreach (var norm in new[] { layer.PreAttentionNorm, layer.PreFfnNorm })
            {
                if (norm is null or { Kind: not NormType.RmsNorm } or { Bias: not null })
                {
                    return $"layer {l}: an input norm that is missing or not an RMS norm";
                }
            }
            if (layer.MixerInputMix is { Count: not 1 })
            {
                return $"layer {l}: a mixer input mix of several queries";
            }
            bool dense = layer.Ffn?.Dense is { GatePolicy: ExpertGateSoftcappedGlu, Gate: not null };
            bool routed = layer.Ffn?.Routed is { Packed: not null, GatePolicy: ExpertGateSoftcappedGlu, Hybrid: null, RouterScale: null,
                ExpertScale: null, RouterInputNormEps: null, RoutingPolicy: ExpertRoutingPolicy.SigmoidNormalisedOverSelected } r &&
                r.SharedExpert is null or { GatePolicy: ExpertGateSoftcappedGlu, Gate: not null };
            if (!dense && !routed)
            {
                return $"layer {l}: an FFN other than a softcapped GLU or sigmoid-routed packed experts with one";
            }
        }
        return null;
    }

    private static float Sigmoid(double x) => (float)(1.0 / (1.0 + Math.Exp(-x)));

    /// <summary>The mixer of a layer on the row path, by the op it carries.</summary>
    private float[] RowMixer(LayerPlan layer, VisitSlot slot, float[] qIn, float[] kIn, float[] vIn) =>
        layer.ChannelDelta is { } delta ? ChannelDeltaRow(delta, slot, qIn)
        : layer.LatentAttention is { } latent ? LatentAttentionRow(latent, slot, qIn)
        : RowAttention(layer.Attention!, slot, qIn, kIn, vIn);

    /// <summary>The FFN of a layer on the row path, by the op it carries.</summary>
    private float[] RowFfn(int l, LayerPlan layer, float[] x)
    {
        if (layer.Ffn!.Dense is { } dense)
        {
            return SoftcappedGluRow(dense, x);
        }
        var routed = layer.Ffn.Routed!;
        if (routed.Latent is not { } latent)
        {
            var mixed = PackedExpertsRow(l, routed, x);
            return routed.SharedExpert is { } s ? RowMath.Add(mixed, SoftcappedGluRow(s, x)) : mixed;
        }
        // The router reads x; the experts read and write the latent width.
        int d = x.Length;
        var z = Rows.Matrix(latent.Down, latent.Size, d).MatVec(x);
        var y = PackedExpertsRow(l, routed, x, z);
        y = RowNorm(y, latent.Norm);
        var output = Rows.Matrix(latent.Up, d, latent.Size).MatVec(y);
        return routed.SharedExpert is { } shared ? RowMath.Add(output, SoftcappedGluRow(shared, x)) : output;
    }

    /// <summary><c>Down · (cap(g)·sigmoid(g) · cap(u))</c>, <c>cap(a) = c·tanh(a/c)</c>.</summary>
    private float[] SoftcappedGluRow(DenseFfnOp ffn, float[] x)
    {
        var policy = (ExpertGateSoftcappedGlu)ffn.GatePolicy!;
        int d = x.Length, width = ffn.IntermediateSize;
        var g = Rows.Matrix(ffn.Gate!, width, d).MatVec(x);
        var u = Rows.Matrix(ffn.Up, width, d).MatVec(x);
        double gateCap = policy.GateCap, upCap = policy.UpCap;
        for (int j = 0; j < width; j++)
        {
            double gate = g[j], up = u[j];
            g[j] = (float)(Math.Tanh(gate / gateCap) * gateCap / (1.0 + Math.Exp(-gate)) * (Math.Tanh(up / upCap) * upCap));
        }
        return Rows.Matrix(ffn.Down, d, width).MatVec(g);
    }

    /// <summary>
    /// One token of delta-rule linear attention with a per-channel bounded
    /// decay. The convolutions' history and the state live in the slot
    /// (<see cref="VisitSlot.Delta"/>), so marks and rewinds carry them; the write
    /// and read are <see cref="DeltaStepsKernel.Recurrent"/> with one step.
    /// </summary>
    private float[] ChannelDeltaRow(ChannelDeltaOp op, VisitSlot slot, float[] x)
    {
        int d = x.Length, heads = op.Heads, kd = op.KeyDim, vd = op.ValueDim, kw = op.KeyWidth, vw = op.ValueWidth;
        int channels = 2 * kw + vw, kernel = op.ConvKernel;
        var state = slot.Delta ??= new LinearAttentionState(heads, kd, vd, channels, kernel);

        // q, k and v through their own causal convolutions: one stream, one history.
        var stream = new float[channels];
        Rows.Matrix(op.Q.Weight, kw, d).MatVec(x).CopyTo(stream, 0);
        Rows.Matrix(op.K.Weight, kw, d).MatVec(x).CopyTo(stream, kw);
        Rows.Matrix(op.V.Weight, vw, d).MatVec(x).CopyTo(stream, 2 * kw);
        var taps = new float[channels * kernel];
        Rows.Vector(op.Q.Conv, kw * kernel).CopyTo(taps, 0);
        Rows.Vector(op.K.Conv, kw * kernel).CopyTo(taps, kw * kernel);
        Rows.Vector(op.V.Conv, vw * kernel).CopyTo(taps, 2 * kw * kernel);
        var conv = GatedDeltaKernel.ConvStepFlat(stream, taps, kernel, silu: true, state);

        // The log-decay per key channel, in [lower, 0).
        var low = Rows.Matrix(op.DecayDown, op.DecayRank, d).MatVec(x);
        var g = Rows.Matrix(op.DecayUp, kw, op.DecayRank).MatVec(low);
        var bias = Rows.Vector(op.DecayBias, kw);
        var scale = Rows.Vector(op.DecayScale, heads);
        for (int h = 0; h < heads; h++)
        {
            double a = Math.Exp(scale[h]);
            for (int c = 0; c < kd; c++)
            {
                int i = h * kd + c;
                g[i] = (float)(op.DecayLowerBound / (1.0 + Math.Exp(-a * ((double)g[i] + bias[i]))));
            }
        }
        var beta = Rows.Matrix(op.Beta, heads, d).MatVec(x);
        for (int h = 0; h < heads; h++)
        {
            beta[h] = Sigmoid(beta[h]);
        }

        var o = DeltaStepsKernel.Recurrent(
            new Tensor2D(conv.AsSpan(0, kw).ToArray(), 1, kw), new Tensor2D(conv.AsSpan(kw, kw).ToArray(), 1, kw),
            new Tensor2D(conv.AsSpan(2 * kw, vw).ToArray(), 1, vw), new Tensor2D(g, 1, kw), new Tensor2D(beta, 1, heads),
            steps: 1, keyGroups: heads, heads, kd, vd, DeltaStepOrder.StepMajor, state, decayPerKey: true);

        // Per head: the norm, its weight, then the sigmoid gate.
        var gate = Rows.Matrix(op.Gate, vw, d).MatVec(x);
        var normed = GatedDeltaKernel.GatedRMSNorm(new Tensor2D(o.Data, heads, vd), new Tensor2D(gate, heads, vd),
            Rows.Vector(op.NormWeight, vd), op.NormEps, sigmoidGate: true);
        return Rows.Matrix(op.OutProj, d, vw).MatVec(normed.Data);
    }

    /// <summary>
    /// One token of softmax attention with low-rank normed projections: the
    /// token's keys (each head's own part and the part all heads share) and
    /// values join the slot, and the query attends over every row there.
    /// </summary>
    private float[] LatentAttentionRow(LatentAttentionOp op, VisitSlot slot, float[] x)
    {
        int d = x.Length, heads = op.Heads, content = op.ContentDim, shared = op.SharedDim, kd = op.KeyDim, vd = op.ValueDim;
        var query = op.Query;
        var qLow = Rows.Matrix(query.Down, query.Rank, d).MatVec(x);
        var q = Rows.Matrix(query.Up, heads * kd, query.Rank).MatVec(
            RowMath.RmsNorm(qLow, Rows.Vector(query.Norm, query.Rank), op.FactorNormEps));

        var kv = op.KeyValue;
        var c = Rows.Matrix(kv.Down, kv.Rank + shared, d).MatVec(x);
        var both = Rows.Matrix(kv.Up, heads * (content + vd), kv.Rank).MatVec(
            RowMath.RmsNorm(c.AsSpan(0, kv.Rank), Rows.Vector(kv.Norm, kv.Rank), op.FactorNormEps));
        var keys = new float[heads * kd];
        var values = new float[heads * vd];
        for (int h = 0; h < heads; h++)
        {
            both.AsSpan(h * (content + vd), content).CopyTo(keys.AsSpan(h * kd, content));
            c.AsSpan(kv.Rank, shared).CopyTo(keys.AsSpan(h * kd + content, shared));
            both.AsSpan(h * (content + vd) + content, vd).CopyTo(values.AsSpan(h * vd, vd));
        }
        slot.Keys.Add(keys);
        slot.Values.Add(values);

        int rows = slot.Keys.Count;
        var output = new float[heads * vd];
        var scores = new double[rows];
        var acc = new double[vd];
        double scoreScale = op.ScoreScale;
        for (int h = 0; h < heads; h++)
        {
            var qh = q.AsSpan(h * kd, kd);
            double max = double.NegativeInfinity;
            for (int j = 0; j < rows; j++)
            {
                scores[j] = RowMath.Dot(qh, slot.Keys[j].AsSpan(h * kd, kd)) * scoreScale;
                max = Math.Max(max, scores[j]);
            }
            double sum = 0;
            for (int j = 0; j < rows; j++)
            {
                scores[j] = Math.Exp(scores[j] - max);
                sum += scores[j];
            }
            Array.Clear(acc);
            for (int j = 0; j < rows; j++)
            {
                double p = scores[j] / sum;
                var vj = slot.Values[j].AsSpan(h * vd, vd);
                for (int i = 0; i < vd; i++)
                {
                    acc[i] += p * vj[i];
                }
            }
            for (int i = 0; i < vd; i++)
            {
                output[h * vd + i] = (float)acc[i];
            }
        }
        if (op.OutputGateProjection is { } gateProj)
        {
            var gate = Rows.Matrix(gateProj, heads * vd, d).MatVec(x);
            for (int i = 0; i < output.Length; i++)
            {
                output[i] *= Sigmoid(gate[i]);
            }
        }
        return Rows.Matrix(op.OProj, d, heads * vd).MatVec(output);
    }

    /// <summary>
    /// The depth mix with its options: states scored as
    /// <c>query · (rms(s_i) ⊙ gain) · scale</c> (no gain: as they are; no scale:
    /// 1/√hidden), and the mix of the raw states when the op says so.
    /// </summary>
    private float[][] DepthMixWithOptions(DepthMixOp mix, List<float[]> bank, float[] current)
    {
        int d = current.Length, count = mix.Count;
        var queries = (float[])Rows.Vector(mix.Queries, count * d).Clone();
        if (mix.Gain is { } gainRef)
        {
            // (s ⊙ gain) · q = s · (gain ⊙ q): folded into the query.
            var gain = Rows.Vector(gainRef, d);
            for (int i = 0; i < queries.Length; i++)
            {
                queries[i] *= gain[i % d];
            }
        }
        var raw = new float[bank.Count + 1][];
        bank.CopyTo(raw);
        raw[^1] = current;
        var normed = raw.Select(s => RowMath.Unweighted(s, mix.Eps)).ToArray();
        var values = mix.RawValues ? raw : normed;
        double scale = mix.ScoreScale ?? 1.0 / Math.Sqrt(d);
        var result = new float[count][];
        var weights = new double[raw.Length];
        for (int q = 0; q < count; q++)
        {
            var query = queries.AsSpan(q * d, d);
            double max = double.NegativeInfinity;
            for (int i = 0; i < raw.Length; i++)
            {
                weights[i] = RowMath.Dot(query, normed[i]) * scale;
                max = Math.Max(max, weights[i]);
            }
            double sum = 0;
            for (int i = 0; i < raw.Length; i++)
            {
                weights[i] = Math.Exp(weights[i] - max);
                sum += weights[i];
            }
            var acc = new double[d];
            for (int i = 0; i < raw.Length; i++)
            {
                double w = weights[i] / sum;
                for (int j = 0; j < d; j++)
                {
                    acc[j] += w * values[i][j];
                }
            }
            result[q] = Array.ConvertAll(acc, a => (float)a);
        }
        return result;
    }
}
