using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// The managed path of a multi-stream residual with static gates
/// (<see cref="StreamResidualSurface"/>) and of the operators that so far only
/// occur under one: routed experts in a latent width
/// (<see cref="StreamLatentExpertsOp"/>), the token top-k attention indexer
/// (<see cref="TokenIndexerOp"/>), the ungated FFN with a clamped squared ReLU,
/// and linear attention that makes several delta-rule steps per token
/// (<see cref="LinearAttentionOp.DeltaSteps"/>). Each is read from the plan;
/// nothing here knows which model a container holds.
/// </summary>
public sealed partial class GenericRuntime
{
    // ── the layer ────────────────────────────────────────────────────────────

    private Tensor2D RunStreamLayer(Tensor2D x, int layer, LayerPlan layerPlan, int[] queryPositions, int[] kvPositions, bool appendKv,
        int[][]? positionStreams)
    {
        var sites = layerPlan.StreamResidual!;
        if (x.Cols != _plan.ResidualWidth)
        {
            throw new ArgumentException($"layer {layer}: a {x.Cols}-wide residual, the stream residual carries {_plan.ResidualWidth}");
        }

        // The experts' own read is of the streams as the layer receives them.
        Tensor2D? expertInput = sites.ExpertRead is { } expertRead ? StreamRead(x, expertRead) : null;

        long t = TraceStart;
        var h = StreamRead(x, sites.Mixer);
        Report(layer, "mixer_stream_read", sites.Mixer.ReadLogit, h, t);
        var mixerOut = RunMixer(h, layer, layerPlan, queryPositions, kvPositions, appendKv, positionStreams);
        StreamWrite(x, mixerOut, sites.Mixer);

        if (sites.Ffn is { } ffnSite)
        {
            t = TraceStart;
            var hf = StreamRead(x, ffnSite);
            Report(layer, "ffn_stream_read", ffnSite.ReadLogit, hf, t);
            Tensor2D ffnOut;
            if (sites.LatentExperts is { } experts)
            {
                t = TraceStart;
                ffnOut = RunLatentExperts(hf, expertInput ?? hf, layer, experts);
                Report(layer, "ffn_routed", experts.Router, ffnOut, t);
            }
            else
            {
                ffnOut = RunFfn(hf, layer, layerPlan.Ffn ?? throw new InvalidOperationException($"layer {layer}: an FFN site without an FFN"));
            }
            StreamWrite(x, ffnOut, ffnSite);
        }

        ApplyPatches(x, layer, queryPositions);
        Report(layer, "residual_out", null, x, 0);
        return x;
    }

    // ── stream sites ─────────────────────────────────────────────────────────

    /// <summary>The read: the streams mixed by <c>sigmoid(read_logit)</c>, then the site's norm.</summary>
    private Tensor2D StreamRead(Tensor2D x, StreamSiteOp site)
    {
        int streams = site.Streams, hidden = site.HiddenSize;
        if (x.Cols != site.Width)
        {
            throw new ArgumentException($"a stream read of {site.Width} features over a residual of {x.Cols}");
        }
        var gates = StreamGates(site.ReadLogit, streams, 1f);
        var read = new float[x.Rows * hidden];
        for (int r = 0; r < x.Rows; r++)
        {
            var row = read.AsSpan(r * hidden, hidden);
            for (int s = 0; s < streams; s++)
            {
                var stream = x.Data.AsSpan((r * streams + s) * hidden, hidden);
                float g = gates[s];
                for (int i = 0; i < hidden; i++)
                {
                    row[i] += g * stream[i];
                }
            }
        }
        var result = new Tensor2D(read, x.Rows, hidden);
        ApplyNorm(result, site.Norm, hidden);
        return result;
    }

    /// <summary>The write: every stream keeps its retention factor of itself and
    /// takes <c>2·sigmoid(write_logit)</c> of the output.</summary>
    private void StreamWrite(Tensor2D x, Tensor2D output, StreamSiteOp site)
    {
        int streams = site.Streams, hidden = site.HiddenSize;
        if (output.Cols != hidden || output.Rows != x.Rows)
        {
            throw new ArgumentException($"a stream write of {output.Rows}x{output.Cols} into {x.Rows} rows of {streams}x{hidden}");
        }
        var write = StreamGates(site.WriteLogit ?? throw new InvalidOperationException("a stream site without a write gate was written"),
            streams, 2f);
        float[]? keep = null;
        if (site.RetentionLogit is { } retention)
        {
            var logits = _weights.Vector(retention, streams);
            keep = new float[streams];
            for (int s = 0; s < streams; s++)
            {
                keep[s] = (float)(1.0 - site.MaxForget * (1.0 / (1.0 + Math.Exp(logits[s]))));
            }
        }
        for (int r = 0; r < x.Rows; r++)
        {
            var o = output.Data.AsSpan(r * hidden, hidden);
            for (int s = 0; s < streams; s++)
            {
                var stream = x.Data.AsSpan((r * streams + s) * hidden, hidden);
                float w = write[s];
                if (keep is null)
                {
                    for (int i = 0; i < hidden; i++)
                    {
                        stream[i] += w * o[i];
                    }
                }
                else
                {
                    float k = keep[s];
                    for (int i = 0; i < hidden; i++)
                    {
                        stream[i] = stream[i] * k + w * o[i];
                    }
                }
            }
        }
    }

    private float[] StreamGates(OperandRef logits, int streams, float scale)
    {
        var values = _weights.Vector(logits, streams);
        var gates = new float[streams];
        for (int s = 0; s < streams; s++)
        {
            gates[s] = (float)(scale / (1.0 + Math.Exp(-values[s])));
        }
        return gates;
    }

    // ── ungated FFN with a clamped squared ReLU ──────────────────────────────

    /// <summary><c>down(act(up(x)))</c>, <c>act(v) = relu(c·tanh(v/c))²</c>.</summary>
    private Tensor2D RunClampedDense(Tensor2D x, DenseFfnOp dense)
    {
        if (dense.IsGated || dense.GateBias is not null)
        {
            throw new UnsupportedOperatorException("a clamped squared ReLU on a gated FFN has no managed implementation");
        }
        double clamp = dense.ActivationClamp
            ?? throw new ContainerException("an FFN with a clamped squared ReLU states no clamp");
        var up = TensorOps.MatMulTransposedB(x, _weights.Matrix(dense.Up, dense.IntermediateSize, x.Cols));
        FfnKernel.AddRowBias(up, OptionalVector(dense.UpBias, dense.IntermediateSize));
        var data = up.Data;
        for (int i = 0; i < data.Length; i++)
        {
            data[i] = Activations.ClampedReluSquared(data[i], clamp);
        }
        var down = TensorOps.MatMulTransposedB(up, _weights.Matrix(dense.Down, dense.HiddenSize, dense.IntermediateSize));
        FfnKernel.AddRowBias(down, OptionalVector(dense.DownBias, dense.HiddenSize));
        return down;
    }

    // ── routed experts in a latent width ─────────────────────────────────────

    /// <summary>Research and test hook: (layer, row position in the pass, the experts chosen).</summary>
    public Action<int, int, int[]>? LatentExpertTrace { get; set; }

    private Tensor2D RunLatentExperts(Tensor2D x, Tensor2D expertInput, int layer, StreamLatentExpertsOp op)
    {
        if (op.RoutingPolicy != ExpertRoutingPolicy.SigmoidNormalisedOverSelected)
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: latent experts routed by {op.RoutingPolicy} have no managed implementation");
        }
        int hidden = op.HiddenSize, latent = op.LatentSize, width = op.IntermediateSize, experts = op.NumExperts;
        int rows = x.Rows;
        var scores = TensorOps.MatMulTransposedB(expertInput, _weights.Matrix(op.Router, experts, hidden));
        var z = TensorOps.MatMulTransposedB(expertInput, _weights.Matrix(op.LatentDown, latent, hidden));
        var bias = op.SelectionBias is { } b ? _weights.Vector(b, experts) : null;
        var up = Rows.Experts(op.Up, experts, width, latent);
        var down = Rows.Experts(op.Down, experts, latent, width);
        Func<float, float> act = ExpertActivation(op.Activation, op.ActivationClamp);

        var mixed = new float[rows * latent];
        var upRow = new float[latent];
        var downRow = new float[width];
        var hiddenAct = new float[width];
        var score = new double[experts];
        for (int r = 0; r < rows; r++)
        {
            for (int e = 0; e < experts; e++)
            {
                score[e] = 1.0 / (1.0 + Math.Exp(-scores.Data[r * experts + e]));
            }
            var chosen = Enumerable.Range(0, experts)
                .OrderByDescending(e => bias is null ? score[e] : score[e] + bias[e])
                .ThenBy(e => e)
                .Take(op.TopK)
                .ToArray();
            LatentExpertTrace?.Invoke(layer, r, chosen);
            double total = chosen.Sum(e => score[e]) + 1e-20;
            var zRow = z.Data.AsSpan(r * latent, latent);
            var acc = new double[latent];
            foreach (int e in chosen)
            {
                double weight = score[e] / total * op.RouteScale;
                for (int j = 0; j < width; j++)
                {
                    up.Row(e, j, upRow);
                    hiddenAct[j] = act((float)RowMath.Dot(upRow, zRow));
                }
                for (int i = 0; i < latent; i++)
                {
                    down.Row(e, i, downRow);
                    acc[i] += weight * RowMath.Dot(downRow, hiddenAct);
                }
            }
            for (int i = 0; i < latent; i++)
            {
                mixed[r * latent + i] = (float)acc[i];
            }
        }
        var routed = new Tensor2D(mixed, rows, latent);
        ApplyNorm(routed, op.LatentNorm, latent);
        var output = TensorOps.MatMulTransposedB(routed, _weights.Matrix(op.LatentUp, hidden, latent));
        if (op.Shared is { } shared)
        {
            AddInPlace(output, RunFfn(x, layer, new LayerFfn { Dense = shared }));
        }
        return output;
    }

    private static Func<float, float> ExpertActivation(Activation activation, double? clamp)
    {
        if (activation != Activation.ClampedReluSquared)
        {
            return Activations.For(activation, gated: false);
        }
        double c = clamp ?? throw new ContainerException("experts with a clamped squared ReLU state no clamp");
        return v => Activations.ClampedReluSquared(v, c);
    }

    // ── token top-k attention indexer ────────────────────────────────────────

    // Per indexed layer: every cached position's indexer key, HeadDim each.
    private readonly Dictionary<int, List<float>> _tokenIndexKeys = new();

    private void ResetTokenIndexerState() => _tokenIndexKeys.Clear();

    /// <summary>Research and test hook: (layer, the query's position, the key positions it keeps, ascending).</summary>
    public Action<int, int, int[]>? TokenSelectionTrace { get; set; }

    /// <summary>
    /// Runs the indexer over this pass's rows and returns, per query row, the key
    /// positions it keeps (ascending) — a null entry keeps every visible key, and
    /// a null result means no row sees more keys than the indexer keeps, so the
    /// dense attention is exactly what the selected one computes.
    /// </summary>
    private int[]?[]? SelectTokenKeys(Tensor2D h, int layer, TokenIndexerOp ix, int[] queryPositions, int[] kvPositions,
        bool appendKv, int kvSeq)
    {
        int hd = ix.HeadDim, heads = ix.Heads, hidden = ix.HiddenSize;
        if (!_tokenIndexKeys.TryGetValue(layer, out var keys))
        {
            _tokenIndexKeys[layer] = keys = new List<float>();
        }
        if (appendKv)
        {
            var k = TensorOps.MatMulTransposedB(h, _weights.Matrix(ix.K, hd, hidden));
            ApplyNorm(k, ix.KNorm, hd);
            keys.AddRange(k.Data);
        }
        if (keys.Count != kvSeq * hd)
        {
            throw new InvalidOperationException(
                $"layer {layer}: the token indexer holds {keys.Count / hd} keys for {kvSeq} cached positions");
        }
        bool any = false;
        foreach (int p in queryPositions)
        {
            any |= p + 1 > ix.TopK;
        }
        if (!any)
        {
            return null;
        }
        int first = kvPositions.Length - kvSeq;
        for (int j = 0; j < kvSeq; j++)
        {
            if (first < 0 || kvPositions[first + j] != j)
            {
                throw new UnsupportedOperatorException($"layer {layer}: token selection is judged over contiguous positions from 0");
            }
        }

        var qIn = h.Clone();
        ApplyNorm(qIn, ix.QInputNorm, hidden);
        var q = TensorOps.MatMulTransposedB(qIn, _weights.Matrix(ix.Q, heads * hd, hidden));
        var weights = TensorOps.MatMulTransposedB(h, _weights.Matrix(ix.HeadWeights, heads, hidden));
        double weightScale = 1.0 / Math.Sqrt(hd) / Math.Sqrt(heads);
        var keyArray = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(keys).ToArray();

        var selection = new int[]?[queryPositions.Length];
        KernelPool.For(queryPositions.Length, r =>
        {
            int p = queryPositions[r];
            int visible = p + 1;
            if (visible <= ix.TopK)
            {
                return;
            }
            var scores = new double[visible];
            for (int s = 0; s < visible; s++)
            {
                double total = 0;
                var key = keyArray.AsSpan(s * hd, hd);
                for (int head = 0; head < heads; head++)
                {
                    double dot = TensorOps.Dot(q.Data.AsSpan(r * q.Cols + head * hd, hd), key);
                    total += weights.Data[r * heads + head] * weightScale * Math.Max(dot, 0.0);
                }
                scores[s] = total;
            }
            var keep = Enumerable.Range(0, visible).OrderByDescending(s => scores[s]).ThenBy(s => s).Take(ix.TopK).ToArray();
            Array.Sort(keep);
            selection[r] = keep;
        });
        if (TokenSelectionTrace is { } trace)
        {
            for (int r = 0; r < selection.Length; r++)
            {
                trace(layer, queryPositions[r], selection[r] ?? Enumerable.Range(0, queryPositions[r] + 1).ToArray());
            }
        }
        return selection;
    }

    // ── linear attention with several delta-rule steps per token ─────────────

    /// <summary>
    /// The linear-attention mixer when a token makes <see cref="LinearAttentionOp.DeltaSteps"/>
    /// delta-rule steps or gates before its output norm. Only the projections,
    /// the causal conv and the split of its stream (q, then every head's keys
    /// step by step, then every head's values) are here; the recurrence and the
    /// gate-first norm are <see cref="DeltaStepsKernel"/>'s.
    /// </summary>
    private Tensor2D RunDeltaStepsAttention(Tensor2D h, int layer, LinearAttentionOp op)
    {
        int t = h.Rows, steps = op.DeltaSteps, heads = op.NumVHeads, kd = op.HeadKDim, vd = op.HeadVDim;
        if (op.NumVHeads % op.NumKHeads != 0)
        {
            throw new ContainerException($"layer {layer}: {op.NumKHeads} key heads do not divide {op.NumVHeads} value heads");
        }
        var state = StateFor(layer, op);

        var projected = TensorOps.MatMulTransposedBMany(h,
            _weights.Matrix(op.InProjQkv, op.ConvDim, op.HiddenSize),
            _weights.Matrix(op.InProjZ, op.ValueDim, op.HiddenSize),
            _weights.Matrix(op.InProjB, heads * steps, op.HiddenSize),
            _weights.Matrix(op.InProjA, heads, op.HiddenSize));
        var mixed = projected[0];
        var z = projected[1];
        var b = projected[2];
        var a = projected[3];

        var convWeight = _weights.Vector(op.Conv1d, op.ConvDim * op.ConvKernel);
        var walked = new Tensor2D(t == 1
            ? GatedDeltaKernel.ConvStepFlat(mixed.Data, convWeight, op.ConvKernel, silu: true, state)
            : GatedDeltaKernel.ConvForwardRows(mixed.Data, t, convWeight, op.ConvKernel, silu: true, state), t, op.ConvDim);
        var q = ColRange(walked, 0, op.KeyDim);
        var k = ColRange(walked, op.KeyDim, steps * op.KeyDim);
        var v = ColRange(walked, op.KeyDim + steps * op.KeyDim, steps * op.ValueDim);

        var aLog = _weights.Vector(op.ALog, heads);
        var dtBias = _weights.Vector(op.DtBias, heads);
        var g = new float[t * heads];
        for (int i = 0; i < g.Length; i++)
        {
            int head = i % heads;
            double x = a.Data[i] + dtBias[head];
            double softPlus = x > 20 ? x : Math.Log(1.0 + Math.Exp(x));
            g[i] = (float)(-Math.Exp(aLog[head]) * softPlus);
        }
        var beta = new float[b.Data.Length];
        for (int i = 0; i < beta.Length; i++)
        {
            beta[i] = 1f / (1f + MathF.Exp(-b.Data[i]));
        }

        var core = DeltaStepsKernel.Recurrent(q, k, v, new Tensor2D(g, t, heads), new Tensor2D(beta, t, heads * steps),
            steps, op.NumKHeads, heads, kd, vd, DeltaStepOrder.HeadMajor, state);
        Report(layer, "linear_core", null, core, 0);

        Tensor2D gated;
        if (op.GateBeforeNorm)
        {
            if (op.SigmoidGate)
            {
                throw new UnsupportedOperatorException($"layer {layer}: a sigmoid gate before the output norm has no managed implementation");
            }
            gated = DeltaStepsKernel.GatedGroupNorm(core, z, _weights.Vector(op.NormWeight, op.ValueDim), op.NormEps, vd);
        }
        else
        {
            var perHead = GatedDeltaKernel.GatedRMSNorm(
                new Tensor2D(core.Data, t * heads, vd), new Tensor2D(z.Data, t * heads, vd),
                _weights.Vector(op.NormWeight, vd), op.NormEps, op.SigmoidGate);
            gated = new Tensor2D(perHead.Data, t, op.ValueDim);
        }
        Report(layer, "linear_norm", op.NormWeight, gated, 0);
        var output = TensorOps.MatMulTransposedB(gated, _weights.Matrix(op.OutProj, op.HiddenSize, op.ValueDim));
        Report(layer, "linear_out", op.OutProj, output, 0);
        return output;
    }
}
