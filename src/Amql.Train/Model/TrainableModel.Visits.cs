using Amql.Inference;

namespace Amql.Train;

/// <summary>
/// The visit schedule (<see cref="ComponentOpPlan.Schedule"/>) as the runtime's
/// row-exact path runs it (GenericRuntime.StepVisits), over whole sequences at
/// once: a depth loop's passes run its layers again with the same weights (their
/// gradients collect over every visit), a later pass restarts from the state saved
/// before the loop and its message gates read the previous pass's bank and output;
/// under a block residual the stream carries its bank of block inputs, which depth
/// mixes attend over. Every visit has its own cache slot, so a visit over a whole
/// sequence is the runtime's visit stepped token by token.
/// </summary>
public sealed partial class TrainableModel
{
    /// <summary>Why the visit path cannot train this plan, or null.</summary>
    private static string? VisitRefusal(ComponentOpPlan plan, Amql.Vindex3.OperandStore? store = null, bool nvfp4Native = false)
    {
        if (GenericRuntime.RowPathRefusal(plan) is { } refusal)
        {
            return $"the row-exact path: {refusal}";
        }
        var slots = plan.Schedule.Select(v => v.CacheSlot).ToList();
        if (slots.Distinct().Count() != slots.Count)
        {
            return "a visit schedule whose visits share a cache slot";
        }
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            var layer = plan.Layers[l];
            if (layer.MixerOutputConv is { Dynamic: true } || layer.FfnOutputConv is { Dynamic: true })
            {
                return $"layer {l}: a residual convolution with dynamic taps on a sub-block's output";
            }
            if (layer.Ffn?.Routed is { } routed && ExpertRefusal(routed, store, nvfp4Native) is { } why)
            {
                return $"layer {l}: {why}";
            }
        }
        return null;
    }

    /// <summary>The stack's output (before the final norm) by visit.</summary>
    private Var Visits(Tape tape, Var x, TokenBatch batch)
    {
        var p = _plan;
        var bank = new List<Var>();
        var loop = p.DepthLoop;
        Var? saved = null;
        List<Var>? savedBank = null;
        List<Var>? messageBank = null;
        Var? messageOut = null;
        var schedule = p.Schedule;
        for (int v = 0; v < schedule.Count; v++)
        {
            var visit = schedule[v];
            if (loop is not null && visit.Layer == loop.Start)
            {
                if (visit.Pass == 0)
                {
                    saved = x;
                    savedBank = bank.ToList();
                }
                else
                {
                    messageBank = bank.Skip(savedBank!.Count + loop.SkipBlocks).ToList();
                    messageOut = x;
                    x = saved!;
                    bank = savedBank.ToList();
                }
            }
            int l = visit.Layer;
            var layer = p.Layers[l];
            Messages? messages = visit.Pass > 0 && layer.MessageGates is not null ? new Messages(messageBank!, messageOut!) : null;
            var before = bank.ToList();
            var input = x;
            // Values from outside a recomputed segment (the bank, the messages) take
            // their gradients through the tape's parent.
            x = RecomputeLayers
                ? Ops.Recompute(tape, input, (t, h) => RowLayer(t, h, l, before, messages, batch.Batch, batch.Seq))
                : RowLayer(tape, input, l, before, messages, batch.Batch, batch.Seq);
            if (layer.OpensBlock)
            {
                bank.Add(input);
            }
            // Tap v, the visit's output (TrainableModel.Persona.cs): nothing at all unless hooks are set.
            if (Hooks is not null)
            {
                x = AtTap(tape, x, v);
                if (_stoppedAtTap)
                {
                    return x;
                }
            }
        }
        if (p.BlockResidual is { } block)
        {
            x = DepthMix(tape, block.OutputQuery, bank, x)[0];
        }
        return x;
    }

    /// <summary>The previous pass's bank and output, which a later pass's message gates read.</summary>
    private sealed record Messages(List<Var> Bank, Var Output);

    /// <summary>One visit of a layer (GenericRuntime.RunRowLayer).</summary>
    private Var RowLayer(Tape tape, Var h, int l, List<Var> bank, Messages? messages, int batch, int seq)
    {
        var layer = _plan.Layers[l];
        var attn = layer.Attention!;
        Var xq = h, xk = h, xv = h;
        if (layer.MixerInputMix is { } mix)
        {
            var mixed = DepthMix(tape, mix, bank, h);
            (xq, xk, xv) = mix.Count == 3 ? (mixed[0], mixed[1], mixed[2]) : (mixed[0], mixed[0], mixed[0]);
        }
        if (messages is not null)
        {
            xq = GateInput(tape, layer, "q", xq, messages);
            xk = GateInput(tape, layer, "k", xk, messages);
            xv = GateInput(tape, layer, "v", xv, messages);
        }
        var qIn = RowNorm(tape, xq, layer.QInputNorm ?? layer.PreAttentionNorm);
        var kIn = ReferenceEquals(xk, xq) && layer.KInputNorm is null ? qIn : RowNorm(tape, xk, layer.KInputNorm ?? layer.PreAttentionNorm);
        var vIn = ReferenceEquals(xv, xq) && layer.VInputNorm is null ? qIn : RowNorm(tape, xv, layer.VInputNorm ?? layer.PreAttentionNorm);

        var mixerOut = ConditionedAttention(tape, attn, qIn, kIn, vIn, batch, seq);
        if (layer.MixerOutputConv is { } mixerConv)
        {
            mixerOut = ResidualConv(tape, mixerConv, mixerOut, null, batch, seq);
        }

        Var residual;
        var ffnBank = bank;
        if (layer.OpensBlock)
        {
            ffnBank = bank.Append(h).ToList();
            residual = mixerOut;
        }
        else
        {
            residual = Ops.Add(tape, h, mixerOut);
        }

        var ffnIn = layer.FfnInputMix is { } ffnMix ? DepthMix(tape, ffnMix, ffnBank, residual)[0] : residual;
        if (messages is not null)
        {
            ffnIn = GateInput(tape, layer, "ffn", ffnIn, messages);
        }
        var ffnOut = RoutedFfn(tape, layer.Ffn!.Routed!, RowNorm(tape, ffnIn, layer.PreFfnNorm), null);
        if (layer.FfnOutputConv is { } ffnConv)
        {
            ffnOut = ResidualConv(tape, ffnConv, ffnOut, null, batch, seq);
        }
        return Ops.Add(tape, residual, ffnOut);
    }

    private Var RowNorm(Tape tape, Var x, NormOp? norm) =>
        norm is null ? x : Ops.Norm(tape, x, NormKind.Rms, norm.Width, W(norm.Weight, 1, norm.Width), norm.WeightOffset, null, norm.Eps);

    private Var Unweighted(Tape tape, Var x, double eps) => Ops.Norm(tape, x, NormKind.Rms, x.Cols, null, 0f, null, eps);

    // ── depth mixes and message gates ────────────────────────────────────

    /// <summary>GenericRuntime.DepthMix: every state (the bank, then the current one)
    /// RMS-normalised without a weight and weighted by softmax(query·state/√hidden);
    /// one output per query row.</summary>
    private Var[] DepthMix(Tape tape, DepthMixOp mix, List<Var> bank, Var current) =>
        DepthMix(tape, W(mix.Queries, mix.Count, current.Cols), 0, mix.Count, mix.Eps, bank, current);

    private Var[] DepthMix(Tape tape, Var queries, int firstRow, int count, double eps, List<Var> bank, Var current)
    {
        int d = current.Cols;
        var states = bank.Append(current).Select(s => Unweighted(tape, s, eps)).ToList();
        var result = new Var[count];
        for (int q = 0; q < count; q++)
        {
            var scores = states.Select(s => Ops.LinearSlice(tape, s, queries, firstRow + q, 1)).ToArray();
            var weights = Ops.RowSoftmax(tape, Ops.Scale(tape, Ops.Concat(tape, scores), (float)(1.0 / Math.Sqrt(d))));
            Var? acc = null;
            for (int i = 0; i < states.Count; i++)
            {
                int column = i;
                var spread = Ops.GatherCols(tape, weights, Map($"col:{column}:{d}", () => new int[d].Select(_ => column).ToArray()));
                var term = Ops.Mul(tape, spread, states[i]);
                acc = acc is null ? term : Ops.Add(tape, acc, term);
            }
            result[q] = acc!;
        }
        return result;
    }

    /// <summary>GenericRuntime.GateInput: <c>(1 − tanh(F·g))·h + tanh(G·g)·m</c>,
    /// <c>g = D·[rms(h); rms(m)]</c>, m the depth mix of the site's query over the
    /// previous pass's bank and output.</summary>
    private Var GateInput(Tape tape, LayerPlan layer, string site, Var h, Messages previous)
    {
        if (layer.MessageGates!.FirstOrDefault(g => g.Input == site) is not { } gate)
        {
            return h;
        }
        int d = h.Cols, rank = gate.Rank;
        int queryRows = checked((int)_store.ShapeOf(gate.Query.ObjectId, gate.Query.TensorName)[0]);
        var message = DepthMix(tape, W(gate.Query, queryRows, d), gate.QueryRow, 1, gate.MixEps, previous.Bank, previous.Output)[0];
        var cat = Ops.Concat(tape, Unweighted(tape, h, gate.Eps), Unweighted(tape, message, gate.Eps));
        var g = Ops.Linear(tape, cat, W(gate.Down, rank, 2 * d));
        var forget = Ops.Softcap(tape, Ops.Linear(tape, g, W(gate.Forget, d, rank)), 1f);
        var gain = Ops.Softcap(tape, Ops.Linear(tape, g, W(gate.Gain, d, rank)), 1f);
        return Ops.Add(tape, Ops.Add(tape, h, Ops.Mul(tape, forget, h), 1f, -1f), Ops.Mul(tape, gain, message));
    }

    // ── conditioned attention ────────────────────────────────────────────

    /// <summary>GenericRuntime.RowAttention over whole sequences: the query channel
    /// scale, the clip and the log-scale of queries; the key and value residual
    /// convolutions, the clip of keys and the value RMS; the relative bias and the
    /// sinks; the output gate with its own projection.</summary>
    private Var ConditionedAttention(Tape tape, AttentionOp attn, Var qIn, Var kIn, Var vIn, int batch, int seq)
    {
        int d = qIn.Cols, heads = attn.NumQHeads, hd = attn.HeadDim;
        var q = Ops.Linear(tape, qIn, W(attn.QProj, attn.QDim, d));
        if (attn.QueryChannelScale is { } qs)
        {
            q = Ops.MulRow(tape, q, W(qs, 1, attn.QDim));
        }
        if (attn.QkClip is { } clip)
        {
            q = Ops.Clip(tape, q, hd, clip);
        }
        if (attn.LogScaling is { } log)
        {
            q = Ops.Mul(tape, q, LogScale(batch, seq, log, attn.QDim));
        }

        var k = Ops.Linear(tape, kIn, W(attn.KProj, attn.KvDim, d));
        var v = Ops.Linear(tape, vIn, W(attn.VProj, attn.KvDim, d));
        if (attn.KeyConv is { } keyConv)
        {
            k = ResidualConv(tape, keyConv, k, kIn, batch, seq);
        }
        if (attn.ValueConv is { } valueConv)
        {
            v = ResidualConv(tape, valueConv, v, vIn, batch, seq);
        }
        if (attn.QkClip is { } kClip)
        {
            k = Ops.Clip(tape, k, hd, kClip);
        }
        if (attn.ParameterFreeQkNorm.V)
        {
            v = Ops.Norm(tape, v, NormKind.Rms, hd, null, 0f, null, attn.ParameterFreeQkNormEps);
        }

        Var? profile = null;
        int extent = 0;
        if (attn.RelativeBias is { } bias)
        {
            int n = qIn.Rows;
            var r = Ops.Linear(tape, qIn, W(bias.Projection, heads * bias.Rank, d));
            r = Ops.MulRow(tape, r, W(bias.ChannelScale, 1, heads * bias.Rank));
            r = Ops.Clip(tape, r, bias.Rank, bias.Clip);
            if (attn.LogScaling is { } log2)
            {
                r = Ops.Mul(tape, r, LogScale(batch, seq, log2, heads * bias.Rank));
            }
            var table = W(bias.Table, bias.Rank, bias.Extent);
            profile = Ops.Reshape(tape, Ops.MatMul(tape, Ops.Reshape(tape, r, n * heads, bias.Rank), table), n, heads * bias.Extent);
            extent = bias.Extent;
        }
        Var? sinks = attn.Sink switch
        {
            null => null,
            { Projected: true } s => Ops.Linear(tape, qIn, W(s.Weight, heads, d)),
            { } s => Ops.Rows(tape, W(s.Weight, 1, heads), Map($"zeros:{qIn.Rows}", () => new int[qIn.Rows])),
        };

        var shape = new AttentionShape(batch, seq, heads, attn.NumKvHeads, hd, (float)attn.ScoreScale, 0f, attn.Causal,
            attn.Window is { } w ? checked((int)Math.Min(w, int.MaxValue)) : 0);
        var o = profile is null && sinks is null
            ? Ops.Attention(tape, q, k, v, shape)
            : Ops.AttentionEx(tape, q, k, v, shape, profile, extent, sinks);
        if (attn.OutputGateProjection is { } gate)
        {
            o = Ops.Mul(tape, o, Ops.Act(tape, ActKind.Sigmoid, Ops.Linear(tape, qIn, W(gate, attn.QDim, d))));
        }
        return Ops.Linear(tape, o, W(attn.OProj, d, attn.QDim));
    }

    private readonly Dictionary<string, Tensor> _constants = new();

    /// <summary>[batch·seq, width]: each row's <c>1 + α·ln(max(1, (t + 1)/floor))</c>.</summary>
    private Var LogScale(int batch, int seq, PositionLogScaleOp log, int width)
    {
        string key = $"log:{batch}:{seq}:{log.Floor}:{log.Alpha}:{width}";
        if (!_constants.TryGetValue(key, out var t))
        {
            var values = new float[batch * seq * width];
            for (int r = 0; r < batch * seq; r++)
            {
                int pos = r % seq;
                float tau = (float)(1.0 + log.Alpha * Math.Log(Math.Max(1.0, (pos + 1) / (double)log.Floor)));
                values.AsSpan(r * width, width).Fill(tau);
            }
            t = _b.Alloc(batch * seq, width);
            _b.Upload(t, values);
            _constants[key] = t;
        }
        return Var.Constant(t);
    }

    /// <summary>GenericRuntime.ResidualConv: <c>(conv(x) + x)/√(n + 1)</c> with static
    /// taps (n = K) or with taps projected from <paramref name="tapInput"/> (n = 2K).</summary>
    private Var ResidualConv(Tape tape, ResidualConvOp op, Var x, Var? tapInput, int batch, int seq)
    {
        int c = op.Channels, kernel = op.Kernel;
        if (x.Cols != c)
        {
            throw new InvalidOperationException($"a residual conv of {c} channels was given {x.Cols}");
        }
        if (!op.Dynamic)
        {
            var conv = Ops.CausalConv(tape, x, Wd(op.Weight!, c, kernel), null, batch, seq, kernel, silu: false);
            return Ops.Scale(tape, Ops.Add(tape, conv, x), (float)(1.0 / Math.Sqrt(kernel + 1)));
        }
        var input = tapInput ?? throw new InvalidOperationException("a dynamic residual conv needs the input its taps are projected from");
        var dyn = Ops.Linear(tape, input, W(op.TapProjection!, op.Heads * kernel, input.Cols));
        var mixed = Ops.DynamicConv(tape, x, W(op.StaticTaps!, kernel, c), dyn, batch, seq, kernel, op.Heads);
        return Ops.Scale(tape, Ops.Add(tape, mixed, x), (float)(1.0 / Math.Sqrt(2 * kernel + 1)));
    }

    /// <summary>Touches every weight the visit path reads.</summary>
    private void LoadVisitWeights()
    {
        int d = _plan.HiddenSize;
        foreach (var layer in _plan.Layers)
        {
            foreach (var n in new[] { layer.QInputNorm, layer.KInputNorm, layer.VInputNorm })
            {
                if (n is not null) NormWeights(n);
            }
            foreach (var mix in new[] { layer.MixerInputMix, layer.FfnInputMix })
            {
                if (mix is not null) W(mix.Queries, mix.Count, d);
            }
            foreach (var gate in layer.MessageGates ?? Array.Empty<MessageGateOp>())
            {
                W(gate.Query, checked((int)_store.ShapeOf(gate.Query.ObjectId, gate.Query.TensorName)[0]), d);
                W(gate.Down, gate.Rank, 2 * d);
                W(gate.Forget, d, gate.Rank);
                W(gate.Gain, d, gate.Rank);
            }
            if (layer.Attention is { } a)
            {
                Wo(a.QueryChannelScale, 1, a.QDim);
                if (a.RelativeBias is { } bias)
                {
                    W(bias.Projection, a.NumQHeads * bias.Rank, d);
                    W(bias.ChannelScale, 1, a.NumQHeads * bias.Rank);
                    W(bias.Table, bias.Rank, bias.Extent);
                }
                if (a.Sink is { } sink)
                {
                    W(sink.Weight, sink.Projected ? a.NumQHeads : 1, sink.Projected ? d : a.NumQHeads);
                }
                Wo(a.OutputGateProjection, a.QDim, d);
                foreach (var (conv, width) in new[] { (a.KeyConv, d), (a.ValueConv, d) })
                {
                    if (conv is not null) LoadConv(conv, width);
                }
            }
            foreach (var conv in new[] { layer.MixerOutputConv, layer.FfnOutputConv })
            {
                if (conv is not null) LoadConv(conv, d);
            }
        }
        if (_plan.BlockResidual is { } block)
        {
            W(block.OutputQuery.Queries, block.OutputQuery.Count, d);
        }
    }

    private void LoadConv(ResidualConvOp op, int inputWidth)
    {
        if (op.Dynamic)
        {
            W(op.StaticTaps!, op.Kernel, op.Channels);
            W(op.TapProjection!, op.Heads * op.Kernel, inputWidth);
        }
        else
        {
            Wd(op.Weight!, op.Channels, op.Kernel);
        }
    }
}
