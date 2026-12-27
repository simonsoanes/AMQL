using Amql.Vindex3;

namespace Amql.Inference.Distributed;

/// <summary>One range of a <see cref="TensorSlice"/>: indices <c>[Start, Start + Count)</c> of its axis.</summary>
public readonly record struct SliceRange(int Start, int Count)
{
    public int End => Start + Count;
}

/// <summary>A slice of a stored 2-D tensor (or a 1-D vector): rows, or with <see cref="Columns"/>
/// columns of every row, taken as one or more ranges along that axis in order, laid side by side
/// (a shard of linear attention holds three row ranges of its q|k|v projection). One range is
/// <c>[Start, Start + Count)</c>; ranges are kept in the order given, adjacent ones merged.</summary>
public readonly struct TensorSlice : IEquatable<TensorSlice>
{
    private readonly SliceRange[]? _ranges;

    /// <summary>One range: rows (or columns) <c>[start, start + count)</c>.</summary>
    public TensorSlice(bool columns, int start, int count)
    {
        Columns = columns;
        _ranges = [new SliceRange(start, count)];
    }

    /// <summary>Several ranges along one axis, in order (empty ones dropped, adjacent ones joined).</summary>
    public TensorSlice(bool columns, IEnumerable<SliceRange> ranges)
    {
        Columns = columns;
        var list = new List<SliceRange>();
        foreach (var r in ranges)
        {
            if (r.Count == 0)
            {
                continue;
            }
            if (list.Count > 0 && list[^1].End == r.Start)
            {
                list[^1] = new SliceRange(list[^1].Start, list[^1].Count + r.Count);
            }
            else
            {
                list.Add(r);
            }
        }
        if (list.Count == 0)
        {
            throw new ArgumentException("a slice holds at least one index", nameof(ranges));
        }
        _ranges = [.. list];
    }

    /// <summary>Whether the ranges are of columns (of every row) rather than of rows.</summary>
    public bool Columns { get; }

    /// <summary>The ranges, in the order the slice lays them out.</summary>
    public IReadOnlyList<SliceRange> Ranges => _ranges ?? [];

    /// <summary>Whether the slice is one range (a single contiguous read of rows).</summary>
    public bool IsSingle => Ranges.Count == 1;

    /// <summary>Where the slice's one range starts; a slice of several ranges has no single start.</summary>
    public int Start => IsSingle ? _ranges![0].Start
        : throw new InvalidOperationException($"{this} is several ranges: it has no single start");

    /// <summary>Indices the slice holds along its axis, over every range.</summary>
    public int Count
    {
        get
        {
            int n = 0;
            foreach (var r in Ranges)
            {
                n += r.Count;
            }
            return n;
        }
    }

    /// <summary>The whole tensor's index of the slice's <paramref name="i"/>-th index along its axis.</summary>
    public int At(int i)
    {
        foreach (var r in Ranges)
        {
            if (i < r.Count)
            {
                return r.Start + i;
            }
            i -= r.Count;
        }
        throw new ArgumentOutOfRangeException(nameof(i));
    }

    public bool Equals(TensorSlice other) => Columns == other.Columns && Ranges.SequenceEqual(other.Ranges);

    public override bool Equals(object? obj) => obj is TensorSlice s && Equals(s);

    public override int GetHashCode()
    {
        var h = new HashCode();
        h.Add(Columns);
        foreach (var r in Ranges)
        {
            h.Add(r);
        }
        return h.ToHashCode();
    }

    public static bool operator ==(TensorSlice a, TensorSlice b) => a.Equals(b);

    public static bool operator !=(TensorSlice a, TensorSlice b) => !a.Equals(b);

    public override string ToString() => $"{(Columns ? "columns" : "rows")} {string.Join(" + ", Ranges.Select(r => $"[{r.Start}, {r.End})"))}";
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
            else if (mixer.Kind == ShardKind.Range && lp.LinearAttention is { } lin)
            {
                foreach (var (operand, slice) in LinearSlices(lin, mixer.Start, mixer.Count))
                {
                    Add(operand, slice);
                }
                linear = LinearHeads(lin, mixer.Count);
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
                // A dense FFN, or (experts divided) the dense FFN beside the experts.
                var d = lp.Ffn?.Dense ?? (plan.ExpertsDivided(l) ? lp.Ffn?.Routed?.Hybrid?.Dense : null)
                    ?? throw new InvalidOperationException($"layer {l}: a range of an FFN that is not dense");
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
            if (plan.ExpertsDivided(l) && plan.Experts(l, node) is { Holds: true } held)
            {
                // The node's experts: a stack of fewer experts, read as whole per-expert tensors.
                // The router, its scales and every norm stay on the coordinator.
                var r = lp.Ffn!.Routed!;
                int first = held.Kind == ShardKind.Whole ? 0 : held.Start;
                int count = held.Kind == ShardKind.Whole ? r.NumExperts : held.Count;
                layerFfn = new LayerFfn { Dense = layerFfn?.Dense, Routed = ExpertShare(r, first, count) };
            }
            bool routedHere = ffn.Kind == ShardKind.Whole && lp.Ffn?.Routed is not null && !plan.ExpertsDivided(l);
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
                // The gated residual and the n-gram embedding are the coordinator's,
                // as every norm is: the workers read and return hidden-wide rows.
                MixerHyperConnection = coordinator ? lp.MixerHyperConnection : null,
                FfnHyperConnection = coordinator ? lp.FfnHyperConnection : null,
                Ngram = coordinator ? lp.Ngram : null,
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
            // A worker keeps the final mixer only for the plan's hidden size and
            // stream count, as it keeps the final norm; it never reads it.
            FinalMixer = full.FinalMixer,
            Output = output,
            ResidualScale = full.ResidualScale,
            NgramFormat = full.NgramFormat,
            PromptChunkRows = full.PromptChunkRows,
        };
        return new ShardSlice { Node = node, Plan = sliced, Slices = slices };
    }

    /// <summary>Experts <c>[first, first + count)</c> of a routed FFN as a stack of their own: no
    /// router, scales, bias, dense FFN or norms (the coordinator's); a shared expert with the first.</summary>
    private static RoutedFfnOp ExpertShare(RoutedFfnOp r, int first, int count) => new()
    {
        Router = r.Router,   // names the stack; not read (StackOnly)
        NumExperts = count,
        FirstExpert = first,
        StackOnly = true,
        TopK = r.TopK,
        ExpertIntermediateSize = r.ExpertIntermediateSize,
        HiddenSize = r.HiddenSize,
        Activation = r.Activation,
        RoutingPolicy = r.RoutingPolicy,
        ExpertGatePrefix = r.ExpertGatePrefix,
        ExpertUpPrefix = r.ExpertUpPrefix,
        ExpertDownPrefix = r.ExpertDownPrefix,
        ExpertGateStem = r.ExpertGateStem,
        ExpertUpStem = r.ExpertUpStem,
        ExpertDownStem = r.ExpertDownStem,
        SharedExpert = first == 0 ? r.SharedExpert : null,
        SharedExpertGate = first == 0 ? r.SharedExpertGate : null,
        GatePolicy = r.GatePolicy,
        Packed = first == 0 && count == r.NumExperts ? r.Packed : null,   // a packed stack is only ever whole
    };

    /// <summary>
    /// The slices of a linear attention's key heads <c>[k0, k0 + kn)</c> with their value heads
    /// (value head h reads key head <c>h / (NumVHeads / NumKHeads)</c>, so key head g owns the
    /// contiguous value heads <c>[g·r, (g+1)·r)</c>): their q, k and v rows of the in-projection
    /// (three ranges of one tensor), their z rows, their a and b rows, their channels of the
    /// depthwise conv (stored channel by channel, <c>ConvKernel</c> taps each), their entries of
    /// the per-value-head A_log and dt bias, and their columns of the output projection. The
    /// norm weight (per value-head dimension) is whole on every holder.
    /// </summary>
    public static List<(OperandRef Operand, TensorSlice Slice)> LinearSlices(LinearAttentionOp lin, int k0, int kn)
    {
        int r = lin.NumVHeads / lin.NumKHeads, kd = lin.HeadKDim, vd = lin.HeadVDim, kernel = lin.ConvKernel;
        int v0 = k0 * r, vn = kn * r;
        // The conv stream's channels are the in-projection's q|k|v rows.
        SliceRange[] channels =
        [
            new(k0 * kd, kn * kd),
            new(lin.KeyDim + k0 * kd, kn * kd),
            new(2 * lin.KeyDim + v0 * vd, vn * vd),
        ];
        var heads = new TensorSlice(false, v0, vn);
        return
        [
            (lin.InProjQkv, new TensorSlice(false, channels)),
            (lin.InProjZ, new TensorSlice(false, v0 * vd, vn * vd)),
            (lin.InProjA, heads),
            (lin.InProjB, heads),
            (lin.Conv1d, new TensorSlice(false, channels.Select(c => new SliceRange(c.Start * kernel, c.Count * kernel)))),
            (lin.ALog, heads),
            (lin.DtBias, heads),
            (lin.OutProj, new TensorSlice(true, v0 * vd, vn * vd)),
        ];
    }

    /// <summary>The linear attention over <paramref name="keyHeads"/> key heads (and their value heads).</summary>
    private static LinearAttentionOp LinearHeads(LinearAttentionOp lin, int keyHeads) => new()
    {
        InProjQkv = lin.InProjQkv,
        InProjZ = lin.InProjZ,
        InProjA = lin.InProjA,
        InProjB = lin.InProjB,
        Conv1d = lin.Conv1d,
        ALog = lin.ALog,
        DtBias = lin.DtBias,
        NormWeight = lin.NormWeight,
        OutProj = lin.OutProj,
        NumKHeads = keyHeads,
        HeadKDim = lin.HeadKDim,
        NumVHeads = keyHeads * (lin.NumVHeads / lin.NumKHeads),
        HeadVDim = lin.HeadVDim,
        ConvKernel = lin.ConvKernel,
        HiddenSize = lin.HiddenSize,
        NormEps = lin.NormEps,
        SigmoidGate = lin.SigmoidGate,
    };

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
