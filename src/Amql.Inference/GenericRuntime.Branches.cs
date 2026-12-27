using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// The row-exact path for stacks of single-branch layers
/// (<see cref="BranchLayerOp"/>), with or without a state loop
/// (<see cref="StateLoopOp"/>): one token at a time through the visit schedule,
/// each visit with its own cache slot (keys and values of a softmax layer, the
/// convolution history and delta-rule state of a delta-steps layer).
/// </summary>
public sealed partial class GenericRuntime
{
    private bool RunsBranches => _plan.StateLoop is not null || _plan.Layers.Any(l => l.Branch is not null);

    private bool _branchPathChecked;
    private float[][]? _passVectors;
    private readonly Dictionary<(OperandRef Weight, int Row), float[]> _conditionHeads = new();

    /// <summary>Why the single-branch row path cannot run this plan, or null when it can.</summary>
    public static string? BranchPathRefusal(ComponentOpPlan plan)
    {
        if (plan.Diffusion is not null || plan.FinalMixer is not null || plan.FinalRead is not null || plan.ResidualScale != 1.0 ||
            plan.DepthLoop is not null || plan.BlockResidual is not null)
        {
            return "masked diffusion, a gated or block residual, a residual scale or a depth loop beside single-branch layers";
        }
        if (plan.Embedding is null || plan.Output is null || plan.FinalNorm is null)
        {
            return "no embedding, final norm or output head";
        }
        if (plan.Embedding.Norm is { Kind: not NormType.RmsNorm } || plan.FinalNorm.Kind != NormType.RmsNorm || plan.FinalNorm.Bias is not null)
        {
            return "a LayerNorm at the embedding or the final norm";
        }
        if (plan.Output.Multiplier is not null)
        {
            return "an output multiplier";
        }
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            var layer = plan.Layers[l];
            if (layer.Branch is null)
            {
                return $"layer {l}: not a single-branch layer";
            }
            if (layer.LinearAttention is not null || layer.Conv is not null || layer.MixerHyperConnection is not null ||
                layer.StreamResidual is not null || layer.Ngram is not null || layer.OutputScale is not null || layer.ParallelResidual ||
                layer.MessageGates is not null || layer.MixerInputMix is not null || layer.FfnInputMix is not null ||
                layer.MixerOutputConv is not null || layer.FfnOutputConv is not null || layer.QInputNorm is not null)
            {
                return $"layer {l}: an operator beside the single branch";
            }
            int branches = (layer.Attention is not null ? 1 : 0) + (layer.Branch.DeltaSteps is not null ? 1 : 0) + (layer.Ffn is not null ? 1 : 0);
            if (branches != 1 || layer.Ffn is { Dense: null })
            {
                return $"layer {l}: {branches} branches where a single-branch layer has one (attention, delta steps or a dense FFN)";
            }
            if (layer.Attention is { } attn && (attn.Position is not PositionNone || !attn.Causal || attn.VFromK || attn.OutputGate ||
                attn.HeadGate is not null || attn.Indexer is not null || attn.TokenIndexer is not null || attn.QNorm is not null ||
                attn.KNorm is not null || attn.ParameterFreeQkNorm.Q || attn.ParameterFreeQkNorm.K || attn.LogitSoftcapping is not null ||
                attn.QBias is not null || attn.KBias is not null || attn.VBias is not null || attn.OBias is not null ||
                attn.NumQHeads % attn.NumKvHeads != 0))
            {
                return $"layer {l}: an attention variant the row path does not implement";
            }
        }
        return null;
    }

    /// <summary>The conditioning vectors of a state loop run <c>Passes</c> times:
    /// one per pass (see <c>StateLoopSurface</c>); the last also conditions the
    /// layers after the loop.</summary>
    internal static float[][] PassVectors(StateLoopOp loop, RowOperands rows)
    {
        int width = loop.Width, half = width / 2;
        var l1 = rows.Matrix(loop.ConditionerIn, width, 2 * width);
        var b1 = rows.Vector(loop.ConditionerInBias, width);
        var l2 = rows.Matrix(loop.ConditionerOut, width, width);
        var b2 = rows.Vector(loop.ConditionerOutBias, width);
        double budget = Math.Min(loop.Passes, loop.BudgetPasses) / (double)loop.BudgetPasses;
        var vectors = new float[loop.Passes][];
        var features = new float[2 * width];
        for (int t = 0; t < loop.Passes; t++)
        {
            double progress = (t + 1) / (double)loop.Passes;
            for (int i = 0; i < half; i++)
            {
                double f = Math.Exp(-Math.Log(100.0) * i / half) * 100.0;
                features[i] = (float)Math.Cos(progress * f);
                features[half + i] = (float)Math.Sin(progress * f);
                features[width + i] = (float)Math.Cos(budget * f);
                features[width + half + i] = (float)Math.Sin(budget * f);
            }
            var hidden = l1.MatVec(features);
            for (int i = 0; i < width; i++)
            {
                double x = (double)hidden[i] + b1[i];
                hidden[i] = (float)(x / (1.0 + Math.Exp(-x)));
            }
            var c = l2.MatVec(hidden);
            for (int i = 0; i < width; i++)
            {
                c[i] += b2[i];
            }
            vectors[t] = c;
        }
        return vectors;
    }

    /// <summary><c>W·c + b</c> for pass vector <paramref name="row"/>; computed once.</summary>
    private float[] Condition(ConditionHead head, int row)
    {
        if (_conditionHeads.TryGetValue((head.Weight, row), out var cached))
        {
            return cached;
        }
        var c = _passVectors![row];
        var value = Rows.Matrix(head.Weight, head.Width, c.Length).MatVec(c);
        var bias = Rows.Vector(head.Bias, head.Width);
        for (int i = 0; i < value.Length; i++)
        {
            value[i] += bias[i];
        }
        return _conditionHeads[(head.Weight, row)] = value;
    }

    /// <summary>One token through a schedule of single-branch layers; returns
    /// the last visit's output (1 × hidden).</summary>
    private Tensor2D StepBranches(int token)
    {
        if (!_branchPathChecked)
        {
            if (BranchPathRefusal(_plan) is { } refusal)
            {
                throw new UnsupportedOperatorException($"the single-branch row path cannot run this plan: {refusal}");
            }
            _branchPathChecked = true;
        }
        var loop = _plan.StateLoop;
        if (loop is not null && _passVectors is null)
        {
            _passVectors = PassVectors(loop, Rows);
        }
        var h = EmbedRow(token);
        var schedule = _plan.Schedule;
        float[]? loopIn = null, state = null, passIn = null;
        LastLoopPasses = loop?.Passes ?? 0;
        for (int v = 0; v < schedule.Count; v++)
        {
            var visit = schedule[v];
            int vector = -1;
            if (loop is not null && visit.Layer >= loop.Start)
            {
                vector = visit.Layer < loop.End ? visit.Pass : loop.Passes - 1;
            }
            if (loop is not null && visit.Layer == loop.Start)
            {
                if (visit.Pass == 0)
                {
                    loopIn = h;
                    state = h;
                }
                passIn = RowMath.Add(state!, loopIn!);
                h = passIn;
                if (visit.Pass > 0)
                {
                    var normed = RowNorm(passIn, loop.EntryNorm);
                    var scale = Condition(loop.EntryScale, vector);
                    var shift = Condition(loop.EntryShift, vector);
                    var mix = loop.EntryInputMix is { } m ? Condition(m, vector) : null;
                    h = new float[normed.Length];
                    for (int i = 0; i < h.Length; i++)
                    {
                        double x = (1.0 + scale[i]) * normed[i] + shift[i];
                        if (mix is not null)
                        {
                            x += (double)mix[i] * loopIn![i];
                        }
                        h[i] = (float)x;
                    }
                }
            }
            _currentVisit = v;
            h = RunBranchLayer(_plan.Layers[visit.Layer], Slot(visit.CacheSlot), h, vector);
            if (loop is not null && visit.Layer == loop.End - 1)
            {
                // new = state + sigmoid(P·x_in + b) ⊙ softplus(gain) ⊙ (x − state); the exit gate blends it in.
                var p = Rows.Matrix(loop.Update, loop.HiddenSize, loop.HiddenSize).MatVec(passIn!);
                var bias = Rows.Vector(loop.UpdateBias, loop.HiddenSize);
                var gain = Rows.Vector(loop.UpdateGain, loop.HiddenSize);
                var exit = Condition(loop.ExitGate, vector);
                var next = new float[h.Length];
                for (int i = 0; i < next.Length; i++)
                {
                    double alpha = 1.0 / (1.0 + Math.Exp(-((double)p[i] + bias[i]))) * Softplus(gain[i]);
                    double candidate = state![i] + alpha * ((double)h[i] - state[i]);
                    double gate = (visit.Pass == 0 ? 1.0 : 0.0) + exit[i];
                    next[i] = (float)(state[i] + gate * (candidate - state[i]));
                }
                state = next;
                h = next;
            }
            SteerRow(h, v, SessionPosition);
            VisitOutputCapture?.Invoke(v, h);
        }
        _lastBank = null;
        SessionPosition++;
        return new Tensor2D(h, 1, h.Length);
    }

    private static double Softplus(double x) => x > 20 ? x : Math.Log(1.0 + Math.Exp(x));

    private float[] RunBranchLayer(LayerPlan layer, VisitSlot slot, float[] h, int vector)
    {
        var branch = layer.Branch!;
        var y = RowNorm(h, branch.Norm);
        var mod = vector >= 0 ? branch.Modulation : null;
        if (mod is not null)
        {
            var scale = Condition(mod.Scale, vector);
            var shift = Condition(mod.Shift, vector);
            for (int i = 0; i < y.Length; i++)
            {
                y[i] = (float)((1.0 + scale[i]) * y[i] + shift[i]);
            }
            if (mod.AdapterDown is { } down)
            {
                var a = Rows.Matrix(down, mod.AdapterRank, y.Length).MatVec(y);
                var gate = Condition(mod.AdapterGate!, vector);
                for (int i = 0; i < a.Length; i++)
                {
                    a[i] *= gate[i];
                }
                var up = Rows.Matrix(mod.AdapterUp!, y.Length, mod.AdapterRank).MatVec(a);
                for (int i = 0; i < y.Length; i++)
                {
                    y[i] += up[i];
                }
            }
        }

        float[] output;
        if (layer.Attention is { } attn)
        {
            output = Part(VisitPart.Attention, RowAttention(attn, slot, y, y, y));
        }
        else if (branch.DeltaSteps is { } delta)
        {
            output = Part(VisitPart.Attention, DeltaStepsRow(delta, slot, y));
        }
        else
        {
            output = Part(VisitPart.Ffn, DenseRow(layer.Ffn!.Dense!, y));
        }
        var result = new float[h.Length];
        var outGate = mod is not null ? Condition(mod.Gate, vector) : null;
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = outGate is null ? h[i] + output[i] : (float)(h[i] + (1.0 + outGate[i]) * output[i]);
        }
        return result;
    }

    /// <summary>An ungated FFN on the row path: <c>down(act(up(x)))</c>.</summary>
    private float[] DenseRow(DenseFfnOp ffn, float[] x)
    {
        var mid = Rows.Matrix(ffn.Up, ffn.IntermediateSize, ffn.HiddenSize).MatVec(x);
        for (int i = 0; i < mid.Length; i++)
        {
            float m = mid[i];
            mid[i] = ffn.Activation switch
            {
                Activation.ReluSquared => m > 0f ? m * m : 0f,
                Activation.Relu => m > 0f ? m : 0f,
                Activation.Silu => Activations.Silu(m),
                Activation.Gelu or Activation.GeluTanh => Activations.GeluTanh(m),
                _ => throw new UnsupportedOperatorException($"activation {ffn.Activation} has no single-branch FFN implementation"),
            };
        }
        return Rows.Matrix(ffn.Down, ffn.HiddenSize, ffn.IntermediateSize).MatVec(mid);
    }

    /// <summary>One token of the delta-steps mixer (see <c>DeltaStepsSurface</c>).</summary>
    private float[] DeltaStepsRow(DeltaStepsOp op, VisitSlot slot, float[] x)
    {
        int d = op.HiddenSize, valueWidth = op.ValueWidth, keyWidth = op.KeyWidth, steps = op.Steps, heads = op.ValueHeads;
        var state = slot.Delta ??= new LinearAttentionState(heads, op.KeyDim, op.ValueDim, op.ConvChannels, op.ConvKernel);
        var z = Rows.Matrix(op.Gate, valueWidth, d).MatVec(x);
        var v = Rows.Matrix(op.Value, steps * valueWidth, d).MatVec(x);
        var k = Rows.Matrix(op.Key, steps * keyWidth, d).MatVec(x);
        var q = Rows.Matrix(op.Query, keyWidth, d).MatVec(x);
        var b = Rows.Matrix(op.Strength, steps * heads, d).MatVec(x);
        var a = Rows.Matrix(op.Decay, heads, d).MatVec(x);

        var stream = new float[op.ConvChannels];
        v.CopyTo(stream, 0);
        k.CopyTo(stream, v.Length);
        q.CopyTo(stream, v.Length + k.Length);
        var conv = GatedDeltaKernel.ConvStepFlat(stream, Rows.Vector(op.Conv, op.ConvChannels * op.ConvKernel), op.ConvKernel, silu: true, state);

        var rate = Rows.Vector(op.DecayRate, heads);
        var decayBias = Rows.Vector(op.DecayBias, heads);
        var g = new float[heads];
        for (int h = 0; h < heads; h++)
        {
            g[h] = (float)(-Math.Exp(rate[h]) * Softplus((double)a[h] + decayBias[h]));
        }
        for (int i = 0; i < b.Length; i++)
        {
            b[i] = (float)(1.0 / (1.0 + Math.Exp(-b[i])));
        }
        var o = DeltaStepsKernel.Recurrent(
            new Tensor2D(conv.AsSpan(v.Length + k.Length, keyWidth).ToArray(), 1, keyWidth),
            new Tensor2D(conv.AsSpan(v.Length, k.Length).ToArray(), 1, k.Length),
            new Tensor2D(conv.AsSpan(0, v.Length).ToArray(), 1, v.Length),
            new Tensor2D(g, 1, heads), new Tensor2D(b, 1, b.Length),
            steps, op.KeyGroups, heads, op.KeyDim, op.ValueDim, DeltaStepOrder.StepMajor, state);
        var normed = DeltaStepsKernel.GatedGroupNorm(o, new Tensor2D(z, 1, valueWidth), Rows.Vector(op.OutNorm, valueWidth), op.NormEps, op.NormGroup);
        var context = Part(VisitPart.AttentionContext, normed.Data);
        return Rows.Matrix(op.Out, d, valueWidth).MatVec(context);
    }

    private static LinearAttentionState CloneDelta(LinearAttentionState s)
    {
        int heads = s.S.Length, kDim = s.S[0].GetLength(0), vDim = s.S[0].GetLength(1);
        var copy = new LinearAttentionState(heads, kDim, vDim, s.ConvHistory.GetLength(0), s.ConvHistory.GetLength(1) + 1);
        for (int h = 0; h < heads; h++)
        {
            Array.Copy(s.S[h], copy.S[h], s.S[h].Length);
        }
        Array.Copy(s.ConvHistory, copy.ConvHistory, s.ConvHistory.Length);
        return copy;
    }
}
