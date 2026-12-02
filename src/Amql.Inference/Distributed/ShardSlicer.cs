using Amql.Vindex3;

namespace Amql.Inference.Distributed;

/// <summary>A slice of a stored 2-D tensor (or a 1-D bias): rows <c>[Start, Start + Count)</c>,
/// or with <see cref="Columns"/> those columns of every row.</summary>
public readonly record struct TensorSlice(bool Columns, int Start, int Count)
{
    public override string ToString() => $"{(Columns ? "columns" : "rows")} [{Start}, {Start + Count})";
}

/// <summary>An operand as the device engine's reads give it (see <see cref="WeightLoader.ReadAsDevice"/>).</summary>
public sealed record DeviceReads(float[] Values, byte[]? StoredBf16, byte[]? Fp4Elements, byte[]? Fp4Scales);

/// <summary>One node's shard: an ordinary plan with fewer heads and narrower FFNs (and
/// nothing where the node holds nothing), and the slices of the stored tensors its
/// operands stand for. <see cref="WeightLoader.WithSlices"/> serves them.</summary>
public sealed class ShardSlice
{
    public required int Node { get; init; }
    public required ComponentOpPlan Plan { get; init; }
    public required IReadOnlyDictionary<OperandRef, TensorSlice> Slices { get; init; }
}

/// <summary>Turns a <see cref="ShardPlan"/> into each node's sliced plan.</summary>
public static class ShardSlicer
{
    public static ShardSlice Slice(ComponentOpPlan full, ShardPlan plan, int node)
    {
        if (plan.Layers != full.Layers.Count)
        {
            throw new ArgumentException($"the shard plan has {plan.Layers} layers, the model {full.Layers.Count}");
        }
        if ((uint)node >= (uint)plan.Nodes)
        {
            throw new ArgumentOutOfRangeException(nameof(node));
        }
        bool coordinator = node == 0;
        var slices = new Dictionary<OperandRef, TensorSlice>();
        void Add(OperandRef? operand, TensorSlice slice)
        {
            if (operand is null)
            {
                return;
            }
            if (slices.TryGetValue(operand, out var known) && known != slice)
            {
                throw new UnsupportedOperatorException(
                    $"tensor parallelism: '{operand.ObjectId}/{operand.TensorName}' is read as two different slices");
            }
            slices[operand] = slice;
        }
        var layers = new List<LayerPlan>(full.Layers.Count);
        for (int l = 0; l < full.Layers.Count; l++)
        {
            var lp = full.Layers[l];
            var mixer = plan.Mixer(l, node);
            var ffn = plan.Ffn(l, node);
            AttentionOp? attention = null;
            LinearAttentionOp? linear = null;
            ConvOp? conv = null;
            if (mixer.Kind == ShardKind.Whole)
            {
                (attention, linear, conv) = (lp.Attention, lp.LinearAttention, lp.Conv);
            }
            else if (mixer.Kind == ShardKind.Range)
            {
                var a = lp.Attention ?? throw new InvalidOperationException($"layer {l}: a range of a mixer that is not softmax attention");
                int qpg = a.NumQHeads / a.NumKvHeads, hd = a.HeadDim, rowsPerHead = a.OutputGate ? 2 * hd : hd;
                int g0 = mixer.Start, gn = mixer.Count;
                var q = new TensorSlice(false, g0 * qpg * rowsPerHead, gn * qpg * rowsPerHead);
                var kv = new TensorSlice(false, g0 * hd, gn * hd);
                Add(a.QProj, q);
                Add(a.QBias, q);
                Add(a.KProj, kv);
                Add(a.KBias, kv);
                Add(a.VProj, kv);
                Add(a.VBias, kv);
                Add(a.OProj, new TensorSlice(true, g0 * qpg * hd, gn * qpg * hd));
                attention = Heads(a, gn * qpg, gn, g0 == 0 ? a.OBias : null);
            }
            LayerFfn? layerFfn = null;
            if (ffn.Kind == ShardKind.Whole)
            {
                layerFfn = lp.Ffn;
            }
            else if (ffn.Kind == ShardKind.Range)
            {
                var d = lp.Ffn?.Dense ?? throw new InvalidOperationException($"layer {l}: a range of an FFN that is not dense");
                int r0 = ffn.Start * plan.FfnUnitRows;
                int rn = Math.Min(d.IntermediateSize, (ffn.Start + ffn.Count) * plan.FfnUnitRows) - r0;
                var rows = new TensorSlice(false, r0, rn);
                Add(d.Gate, rows);
                Add(d.GateBias, rows);
                Add(d.Up, rows);
                Add(d.UpBias, rows);
                Add(d.Down, new TensorSlice(true, r0, rn));
                layerFfn = new LayerFfn
                {
                    Dense = new DenseFfnOp
                    {
                        Up = d.Up, Down = d.Down, Gate = d.Gate, GateBias = d.GateBias, UpBias = d.UpBias,
                        DownBias = r0 == 0 ? d.DownBias : null,
                        Activation = d.Activation, IntermediateSize = rn, HiddenSize = d.HiddenSize,
                    },
                };
            }
            bool routedHere = ffn.Kind == ShardKind.Whole && lp.Ffn?.Routed is not null;
            layers.Add(new LayerPlan
            {
                Attention = attention,
                LinearAttention = linear,
                Conv = conv,
                PreAttentionNorm = coordinator ? lp.PreAttentionNorm : null,
                PostAttentionNorm = coordinator ? lp.PostAttentionNorm : null,
                PreFfnNorm = coordinator || routedHere ? lp.PreFfnNorm : null,
                PostFfnNorm = coordinator || routedHere ? lp.PostFfnNorm : null,
                Ffn = layerFfn,
                OutputScale = coordinator ? lp.OutputScale : null,
                ParallelResidual = lp.ParallelResidual,
            });
        }
        var output = coordinator ? full.Output : null;
        if (plan.Head is not null)
        {
            // A divided head: the node's rows of the projection (a tied table's rows serve the
            // embedding too), scored here without the multiplier or softcapping, which the
            // coordinator applies once to the assembled row.
            var o = full.Output!;
            var (r0, rn) = plan.HeadRows(node);
            output = null;
            if (rn > 0)
            {
                Add(o.Projection, new TensorSlice(false, r0, rn));
                output = new OutputOp { Projection = o.Projection, VocabSize = rn, HiddenSize = o.HiddenSize, ReusesEmbedding = o.ReusesEmbedding };
            }
        }
        var sliced = new ComponentOpPlan
        {
            ComponentId = full.ComponentId,
            Embedding = coordinator ? full.Embedding : null,
            Layers = layers,
            FinalNorm = full.FinalNorm,
            Output = output,
            ResidualScale = full.ResidualScale,
        };
        return new ShardSlice { Node = node, Plan = sliced, Slices = slices };
    }

    /// <summary>The attention over fewer heads: the same operator, its counts cut.</summary>
    private static AttentionOp Heads(AttentionOp a, int qHeads, int kvHeads, OperandRef? oBias) => new()
    {
        NumQHeads = qHeads,
        NumKvHeads = kvHeads,
        HeadDim = a.HeadDim,
        ScoreScale = a.ScoreScale,
        LogitSoftcapping = a.LogitSoftcapping,
        Window = a.Window,
        Causal = a.Causal,
        Position = a.Position,
        VFromK = a.VFromK,
        OutputGate = a.OutputGate,
        HeadGate = a.HeadGate,
        QkNormScope = a.QkNormScope,
        QkNormWeightOffset = a.QkNormWeightOffset,
        ParameterFreeQkNorm = a.ParameterFreeQkNorm,
        QNorm = a.QNorm,
        KNorm = a.KNorm,
        ParameterFreeQkNormEps = a.ParameterFreeQkNormEps,
        QProj = a.QProj,
        KProj = a.KProj,
        VProj = a.VProj,
        OProj = a.OProj,
        QBias = a.QBias,
        KBias = a.KBias,
        VBias = a.VBias,
        OBias = oBias,
        RopeInterleaved = a.RopeInterleaved,
        Indexer = a.Indexer,
        SeparateInputs = a.SeparateInputs,
        QueryChannelScale = a.QueryChannelScale,
        QkClip = a.QkClip,
        LogScaling = a.LogScaling,
        RelativeBias = a.RelativeBias,
        Sink = a.Sink,
        OutputGateProjection = a.OutputGateProjection,
        KeyConv = a.KeyConv,
        ValueConv = a.ValueConv,
    };
}
