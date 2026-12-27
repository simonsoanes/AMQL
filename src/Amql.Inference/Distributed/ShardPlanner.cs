using Amql.Vindex3;

namespace Amql.Inference.Distributed;

/// <summary>
/// Divides a planned model over nodes in proportion to their capacities
/// (docs/tensor-parallel.md, "Capacity"):
/// <list type="number">
/// <item>counts the bytes of every placeable piece: the coordinator's fixed pieces
/// (embedding, head, norms), whole operators, and each divisible operator per unit (a
/// KV-head group with its share of the KV cache at the planned context; 32 FFN rows);</item>
/// <item>a coordinator capacity of 0 means its fixed pieces alone: every operator goes to the other nodes;</item>
/// <item>gives each node a target of <c>capacity / Σ capacity</c> of the total, and fails
/// with the numbers when the total exceeds the capacities;</item>
/// <item>places the fixed pieces on node 0, whole operators largest first on the node
/// furthest below its target, then each divisible operator, layer by layer, by largest
/// remainder over what each node still lacks of its target (a node may get none of one).</item>
/// </list>
/// Pure: no device, no files; deterministic in the plan, the capacities and the options.
/// </summary>
public static class ShardPlanner
{
    public static ShardPlan Build(ComponentOpPlan plan, IReadOnlyList<long> capacities, ShardOptions? options = null)
    {
        options ??= new ShardOptions();
        if (capacities.Count < 1)
        {
            throw new ArgumentException("a shard plan needs at least one node", nameof(capacities));
        }
        if (capacities.Any(c => c < 0))
        {
            throw new ArgumentException("a capacity cannot be negative", nameof(capacities));
        }
        if (options.FfnUnitRows < 1 || options.FfnUnitRows % 32 != 0)
        {
            throw new ArgumentException("FFN units are a positive multiple of 32 rows", nameof(options));
        }
        if (options.VocabularyUnitRows < 1)
        {
            throw new ArgumentException("vocabulary units are at least one row", nameof(options));
        }
        if (GpuEngine.TakesVisitPath(plan))
        {
            throw new UnsupportedOperatorException("tensor parallelism: a plan that runs by visit (a depth loop, a block residual, a multi-stream residual with static gates or a row-exact layer op)");
        }
        if (options.DrafterBytes < 0)
        {
            throw new ArgumentException("the drafter's bytes cannot be negative", nameof(options));
        }
        int nodes = capacities.Count;
        var caps = capacities.ToArray();
        var ops = Operators(plan, options);
        // Mixers a drafter on the coordinator reads the caches of: whole there, whatever could divide them.
        var pinned = new HashSet<int>(options.CoordinatorMixers);
        bool Pinned(ShardOperator op) => op.Slot == ShardSlot.Mixer && pinned.Contains(op.Layer);
        for (int k = 0; k < ops.Count; k++)
        {
            if (Pinned(ops[k]))
            {
                var op = ops[k];
                ops[k] = op with { Divisible = false, Units = 1, UnitRows = 0, UnitBytes = op.Bytes, What = op.What + "; whole on the coordinator: the drafter reads its cache" };
            }
        }
        // Node 0's fixed pieces: the norms (and routers, a drafter) and the staging buffers for workers' partials.
        long staging = StagingBytes(plan, nodes, options);
        long fixedBytes = FixedBytes(plan, options) + staging;
        long capacity = caps.Sum();
        // The head by vocabulary (a divisible operator placed after the layers' operators), and
        // an untied embedding on the coordinator's device only when its share has room for it.
        ShardOperator? headOp = null;
        bool embeddingOnDevice = false;
        string? headWhole = null;
        if ((options.Divisions & ShardDivisions.Vocabulary) != 0 && plan.Output is { } output && output.VocabSize > 0
            && plan.FinalMixer is null   // the gated residual's final read stays whole on the coordinator
            && (headWhole = WholeHeadReason(output, options)) is null)
        {
            headOp = HeadOperator(output, options);
            (fixedBytes, embeddingOnDevice) = VocabularyFixedBytes(plan, options, ops.Sum(o => o.Bytes) + headOp.Bytes, caps, staging);
        }
        if (capacities[0] == 0 && nodes > 1)
        {
            // The coordinator gives nothing beyond its fixed pieces: every operator goes to the other nodes.
            caps[0] = fixedBytes;
            capacity = caps.Sum();
        }
        long total = fixedBytes + ops.Sum(o => o.Bytes) + (headOp?.Bytes ?? 0);
        if (total > capacity)
        {
            throw new ShardPlanException(
                $"the model needs {ShardPlan.Gb(total)} ({ShardPlan.Gb(fixedBytes)} fixed on the coordinator, " +
                $"{ShardPlan.Gb(ops.Where(o => !o.Divisible).Sum(o => o.Bytes))} in whole operators, " +
                $"{ShardPlan.Gb(ops.Where(o => o.Divisible).Sum(o => o.Bytes))} divisible, KV for {options.PlannedSequences} x {options.PlannedContext} positions included) " +
                $"but the nodes offer {ShardPlan.Gb(capacity)} ({string.Join(" + ", caps.Select(ShardPlan.Gb))})");
        }
        if (fixedBytes > caps[0])
        {
            string drafter = (options.DrafterBytes > 0 ? $", the drafter {ShardPlan.Gb(options.DrafterBytes)}" : "") +
                (staging > 0 ? $", staging buffers {ShardPlan.Gb(staging)}" : "");
            throw new ShardPlanException(
                $"the coordinator's fixed pieces ({(headOp is null ? "embedding, head, norms" : "norms")}{drafter}) need {ShardPlan.Gb(fixedBytes)} but it offers {ShardPlan.Gb(caps[0])}");
        }
        var target = new double[nodes];
        for (int n = 0; n < nodes; n++)
        {
            target[n] = capacity == 0 ? 0 : (double)total * caps[n] / capacity;
        }
        var load = new long[nodes];
        load[0] = fixedBytes;
        int layers = plan.Layers.Count;
        var mixers = new OperatorShard[layers][];
        var ffns = new OperatorShard[layers][];
        var experts = new OperatorShard[layers][];
        for (int l = 0; l < layers; l++)
        {
            mixers[l] = Enumerable.Repeat(OperatorShard.None, nodes).ToArray();
            ffns[l] = Enumerable.Repeat(OperatorShard.None, nodes).ToArray();
            experts[l] = Enumerable.Repeat(OperatorShard.None, nodes).ToArray();
        }
        OperatorShard[][] SlotOf(ShardOperator op) => op.Experts ? experts : op.Ffn ? ffns : mixers;

        // The mixers the drafter reads, first, on the coordinator.
        foreach (var op in ops.Where(Pinned))
        {
            if (load[0] + op.Bytes > caps[0])
            {
                throw new ShardPlanException(
                    $"layer {op.Layer}'s {op.What} ({ShardPlan.Gb(op.Bytes)}) must be on the coordinator, which has {ShardPlan.Gb(caps[0] - load[0])} left");
            }
            load[0] += op.Bytes;
            mixers[op.Layer][0] = OperatorShard.Whole;
        }

        // Whole operators, largest first (ties: in layer order), each on the node furthest
        // below its target among those it fits on.
        foreach (var op in ops.Where(o => !o.Divisible && !Pinned(o)).OrderByDescending(o => o.Bytes).ThenBy(o => o.Layer).ThenBy(o => o.Slot))
        {
            int best = -1;
            for (int n = 0; n < nodes; n++)
            {
                if (load[n] + op.Bytes > caps[n])
                {
                    continue;
                }
                if (best < 0 || target[n] - load[n] > target[best] - load[best])
                {
                    best = n;
                }
            }
            if (best < 0)
            {
                throw new ShardPlanException(
                    $"layer {op.Layer}'s {op.What} ({ShardPlan.Gb(op.Bytes)}, whole) fits on no node: room left is " +
                    string.Join(", ", Enumerable.Range(0, nodes).Select(n => $"node {n} {ShardPlan.Gb(caps[n] - load[n])}")));
            }
            load[best] += op.Bytes;
            SlotOf(op)[op.Layer][best] = OperatorShard.Whole;
        }

        // Divisible operators in layer order: each split by largest remainder over what each
        // node still lacks of its target, in contiguous ranges in node order.
        foreach (var op in ops.Where(o => o.Divisible))
        {
            var room = new double[nodes];
            double sum = 0;
            for (int n = 0; n < nodes; n++)
            {
                room[n] = Math.Max(0, target[n] - load[n]);
                sum += room[n];
            }
            if (sum <= 0)
            {
                // Every node is at its target (rounding): split by what each can still take.
                for (int n = 0; n < nodes; n++)
                {
                    room[n] = Math.Max(0, caps[n] - load[n]);
                    sum += room[n];
                }
                if (sum <= 0)
                {
                    throw new ShardPlanException($"no room left for layer {op.Layer}'s {op.What} ({ShardPlan.Gb(op.Bytes)})");
                }
            }
            var units = new int[nodes];
            var frac = new double[nodes];
            int given = 0;
            for (int n = 0; n < nodes; n++)
            {
                double quota = op.Units * room[n] / sum;
                units[n] = (int)Math.Floor(quota);
                frac[n] = quota - units[n];
                given += units[n];
            }
            // Largest remainder; ties go to the node furthest below target, then the lower index.
            var order = Enumerable.Range(0, nodes)
                .OrderByDescending(n => frac[n]).ThenByDescending(n => room[n]).ThenBy(n => n).ToArray();
            for (int k = 0; given < op.Units; k = (k + 1) % nodes)
            {
                if (room[order[k]] <= 0 && order.Any(n => room[n] > 0))
                {
                    continue;
                }
                units[order[k]]++;
                given++;
            }
            int start = 0;
            for (int n = 0; n < nodes; n++)
            {
                SlotOf(op)[op.Layer][n] = OperatorShard.Units(start, units[n]);
                load[n] += UnitsBytes(op, start, units[n]);
                start += units[n];
            }
        }

        // The head last: by largest remainder over what each node still lacks of its target,
        // so its fine units (1,024 rows) take up what the layers' coarser units left.
        ShardHead? head = null;
        if (headOp is not null)
        {
            var units = LargestRemainder(headOp, target, load, caps);
            var shards = new OperatorShard[nodes];
            int start = 0;
            for (int n = 0; n < nodes; n++)
            {
                shards[n] = OperatorShard.Units(start, units[n]);
                load[n] += UnitsBytes(headOp, start, units[n]);
                start += units[n];
            }
            head = new ShardHead(headOp, shards, plan.Output!.VocabSize, embeddingOnDevice);
        }
        for (int n = 0; n < nodes; n++)
        {
            if (load[n] > caps[n])
            {
                throw new ShardPlanException(
                    $"node {n} would hold {ShardPlan.Gb(load[n])} but offers {ShardPlan.Gb(caps[n])}: the units do not divide finely enough " +
                    $"(give it more room, or the others more)");
            }
        }
        return new ShardPlan(caps, load, fixedBytes, ops.ToArray(), mixers, ffns, options, experts, head) { HeadWhole = headWhole, StagingBytes = staging };
    }

    /// <summary>Why the head cannot be divided by vocabulary rows, or null when it can: a unit's
    /// row cut of the projection that the stored format cannot take
    /// (<see cref="ShardOptions.SliceRefusal"/>). The head and the embedding then stay whole on
    /// the coordinator, as in the first round, and the plan says why.</summary>
    private static string? WholeHeadReason(OutputOp output, ShardOptions o)
    {
        if (o.SliceRefusal is not { } refusal)
        {
            return null;
        }
        int unit = o.VocabularyUnitRows;
        for (int start = 0; start < output.VocabSize; start += unit)
        {
            if (refusal(output.Projection, new TensorSlice(false, start, Math.Min(unit, output.VocabSize - start))) is { } why)
            {
                return why;
            }
        }
        return null;
    }

    /// <summary>The head as a divisible operator: units of <see cref="ShardPlan.VocabularyUnitRows"/>
    /// rows of the scored vocabulary (a padded table's unused rows are in none), the last unit
    /// shorter. Its bytes are the scored rows' share of the stored table.</summary>
    private static ShardOperator HeadOperator(OutputOp output, ShardOptions o)
    {
        int rows = output.VocabSize, unit = o.VocabularyUnitRows;
        long table = Bytes(o, output.Projection, output.StoredRows, output.HiddenSize);
        long bytes = (long)Math.Round((double)table * rows / output.StoredRows);
        long perUnit = Math.Min(bytes, (long)Math.Round((double)bytes * unit / rows));
        return new ShardOperator(-1, false, $"head, {rows} vocabulary rows{(output.ReusesEmbedding ? " (tied: the embedding's rows)" : "")}",
            true, (rows + unit - 1) / unit, unit, bytes, perUnit);
    }

    /// <summary>
    /// The coordinator's fixed bytes when the head divides: every norm, and an untied embedding
    /// only when its share has room for it. The rule (deterministic): with the embedding counted
    /// in the total, node 0's target is <c>total × capacity₀ / Σ capacity</c>; the embedding is on
    /// its device when the norms and the embedding fit within that target, and otherwise its rows
    /// are read on the host (no device bytes) and it is out of the total. A tied table is the
    /// head's rows, in no fixed piece.
    /// </summary>
    private static (long Bytes, bool EmbeddingOnDevice) VocabularyFixedBytes(ComponentOpPlan plan, ShardOptions o, long placed, long[] caps,
        long staging)
    {
        // The drafter and the staging buffers are fixed pieces too: the embedding goes to the device only beside them.
        long norms = NormBytes(o, plan.FinalNorm) + o.DrafterBytes + staging;
        foreach (var l in plan.Layers)
        {
            norms += NormBytes(o, l.PreAttentionNorm) + NormBytes(o, l.PostAttentionNorm) + NormBytes(o, l.PreFfnNorm) + NormBytes(o, l.PostFfnNorm);
            if (l.Ffn?.Routed is { } r && SeparateExperts(o))
            {
                norms += RouterBytes(o, r);   // routers beside divided experts, as FixedBytes counts them
            }
            if (l.Attention is { Indexer: { } ix } a && WholeAttentionReason(a, o) is null)
            {
                norms += IndexerBytes(o, ix, plan.HiddenSize);   // indexers of divided attention, likewise
            }
        }
        if (plan.Output is { ReusesEmbedding: true } || plan.Embedding is not { } e)
        {
            return (norms, false);
        }
        long embedding = Bytes(o, e.Table, e.VocabSize, e.HiddenSize);
        long capacity = caps.Sum();
        double target0 = capacity == 0 ? 0 : (double)(norms + embedding + placed) * caps[0] / capacity;
        return norms + embedding <= target0 ? (norms + embedding, true) : (norms, false);
    }

    /// <summary>Units of a divisible operator for each node, by largest remainder over what each
    /// still lacks of its target (as the layers' operators are split in <see cref="Build"/>).</summary>
    private static int[] LargestRemainder(ShardOperator op, double[] target, long[] load, long[] caps)
    {
        int nodes = caps.Length;
        var room = new double[nodes];
        double sum = 0;
        for (int n = 0; n < nodes; n++)
        {
            room[n] = Math.Max(0, target[n] - load[n]);
            sum += room[n];
        }
        if (sum <= 0)
        {
            for (int n = 0; n < nodes; n++)
            {
                room[n] = Math.Max(0, caps[n] - load[n]);
                sum += room[n];
            }
            if (sum <= 0)
            {
                throw new ShardPlanException($"no room left for the {op.What} ({ShardPlan.Gb(op.Bytes)})");
            }
        }
        var units = new int[nodes];
        var frac = new double[nodes];
        int given = 0;
        for (int n = 0; n < nodes; n++)
        {
            double quota = op.Units * room[n] / sum;
            units[n] = (int)Math.Floor(quota);
            frac[n] = quota - units[n];
            given += units[n];
        }
        var order = Enumerable.Range(0, nodes)
            .OrderByDescending(n => frac[n]).ThenByDescending(n => room[n]).ThenBy(n => n).ToArray();
        for (int k = 0; given < op.Units; k = (k + 1) % nodes)
        {
            if (room[order[k]] <= 0 && order.Any(n => room[n] > 0))
            {
                continue;
            }
            units[order[k]]++;
            given++;
        }
        return units;
    }

    /// <summary>Bytes of <paramref name="count"/> units of an operator from <paramref name="start"/>
    /// (the last FFN unit may hold fewer rows than the others; the first unit carries
    /// <see cref="ShardOperator.FirstBytes"/>).</summary>
    public static long UnitsBytes(ShardOperator op, int start, int count)
    {
        if (count == 0)
        {
            return 0;
        }
        long first = start == 0 ? op.FirstBytes : 0;
        if (start + count < op.Units)
        {
            return op.UnitBytes * count + first;
        }
        // Up to the end: what is left after the units before.
        return op.Bytes - op.FirstBytes - op.UnitBytes * start + first;
    }

    /// <summary>Why an attention cannot be divided by KV-head groups, or null when it can. One
    /// with a block-sparse indexer divides only where <paramref name="options"/> allow
    /// <see cref="ShardDivisions.IndexedAttention"/> (the indexer then whole on the coordinator);
    /// without options (training's question) it stays whole.</summary>
    public static string? WholeAttentionReason(AttentionOp attn, ShardOptions? options = null)
    {
        if (attn.QNorm is { } qn && qn.Width != attn.HeadDim)
        {
            return "a q norm over every head";
        }
        if (attn.KNorm is { } kn && kn.Width != attn.HeadDim)
        {
            return "a k norm over every head";
        }
        if (attn.QkNormScope != QkNormScope.PerHead && (attn.ParameterFreeQkNorm.Any || attn.QNorm is not null || attn.KNorm is not null))
        {
            return "a QK norm over the whole projection";
        }
        if (attn.Indexer is not null && (options is null || !options.Divisions.HasFlag(ShardDivisions.IndexedAttention)))
        {
            return "a sparse indexer";
        }
        if (attn.RelativeBias is not null)
        {
            return "a relative bias";
        }
        if (attn.Sink is not null)
        {
            return "attention sinks";
        }
        if (attn.IsConditioned || attn.HeadGate is not null || attn.VFromK)
        {
            return "a conditioned attention";
        }
        if (attn.NumKvHeads < 1 || attn.NumQHeads % attn.NumKvHeads != 0)
        {
            return "query heads that do not group over the KV heads";
        }
        return null;
    }

    /// <summary>Why a linear attention cannot be divided by key heads, or null when it can: a
    /// single key head, value heads that do not group over the key heads, or a cut of one of its
    /// tensors that the stored format cannot take (<see cref="ShardOptions.SliceRefusal"/>; each
    /// key head's cut is checked, and a run of whole key heads is then a run of cuts that each
    /// fall on a boundary).</summary>
    public static string? WholeLinearAttentionReason(LinearAttentionOp lin, ShardOptions? options = null)
    {
        if (lin.NumKHeads < 2)
        {
            return "one key head";
        }
        if (lin.NumVHeads % lin.NumKHeads != 0)
        {
            return "value heads that do not group over the key heads";
        }
        if (options?.SliceRefusal is { } refusal)
        {
            for (int g = 0; g < lin.NumKHeads; g++)
            {
                foreach (var (operand, slice) in ShardSlicer.LinearSlices(lin, g, 1))
                {
                    if (refusal(operand, slice) is { } why)
                    {
                        return why;
                    }
                }
            }
        }
        return null;
    }

    private static long Bytes(ShardOptions o, OperandRef? operand, long rows, long cols) =>
        operand is null ? 0 : o.BytesOf?.Invoke(operand) ?? rows * cols * 2;

    private static long SmallBytes(ShardOptions o, OperandRef? operand, long elements) =>
        operand is null ? 0 : elements * (o.ElementBytesOf?.Invoke(operand) ?? 4L);

    private static long NormBytes(ShardOptions o, NormOp? n) => n is null ? 0
        : SmallBytes(o, n.Weight, n.Width) + SmallBytes(o, n.Bias, n.Width);

    private static long KvPerHeadPosition(string format, int headDim) => format switch
    {
        "f32" => 2L * headDim * 4,
        "nvfp4" => 2L * (headDim / 2 + headDim / 16 + 4),
        _ => 2L * headDim * 2,
    };

    /// <summary>An attention's whole KV cache at the planned context, every planned sequence.</summary>
    internal static long KvBytes(AttentionOp a, ShardOptions o) =>
        KvPerHeadPosition(o.KvFormat, a.HeadDim) * KvPositions(a, o) * Math.Max(1, o.PlannedSequences) * a.NumKvHeads;

    private static long KvPositions(AttentionOp a, ShardOptions o) =>
        a.Window is { } w ? Math.Min(o.PlannedContext, 2 * (w + 64) + GpuEngine.ChunkRows) : o.PlannedContext;

    private static long FixedBytes(ComponentOpPlan plan, ShardOptions o)
    {
        long bytes = o.DrafterBytes;
        if (plan.Embedding is { } e)
        {
            bytes += Bytes(o, e.Table, e.VocabSize, e.HiddenSize);
        }
        if (plan.Output is { ReusesEmbedding: false } head)
        {
            bytes += Bytes(o, head.Projection, head.StoredRows, head.HiddenSize);
        }
        bytes += NormBytes(o, plan.FinalNorm) + HyperBytes(o, plan.FinalMixer);
        foreach (var l in plan.Layers)
        {
            bytes += NormBytes(o, l.PreAttentionNorm) + NormBytes(o, l.PostAttentionNorm) + NormBytes(o, l.PreFfnNorm) + NormBytes(o, l.PostFfnNorm);
            bytes += HyperBytes(o, l.MixerHyperConnection) + HyperBytes(o, l.FfnHyperConnection);
            if (l.Ngram is { } ng)
            {
                bytes += NgramBytes(o, ng);
            }
            if (l.Ffn?.Routed is { } r && SeparateExperts(o))
            {
                bytes += RouterBytes(o, r);
            }
            if (l.Attention is { Indexer: { } ix } a && WholeAttentionReason(a, o) is null)
            {
                bytes += IndexerBytes(o, ix, plan.HiddenSize);
            }
        }
        return bytes;
    }

    /// <summary>The coordinator's gated residual read/write: its norm and low-rank
    /// mix (never divided; the workers read and return hidden-wide rows).</summary>
    private static long HyperBytes(ShardOptions o, HyperConnectionOp? h) => h is null ? 0
        : h.Width * 4L + Bytes(o, h.Down, h.Lowrank, h.Width) + Bytes(o, h.Up, h.Width, h.Lowrank)
          + (h.Inject is null ? 0 : Bytes(o, h.Inject, h.Streams, h.Width));

    /// <summary>The coordinator's n-gram embedding: its projections, norms, conv,
    /// table shards and per-sequence histories. A table too large for the
    /// coordinator is the plan's to refuse (the lean working set reads it instead).</summary>
    private static long NgramBytes(ShardOptions o, NgramEmbeddingOp ng)
    {
        var surface = ng.Surface;
        long width = ng.Width;
        long bytes = Bytes(o, ng.KeyProj, width, surface.EmbedDim) + Bytes(o, ng.ValueProj, ng.HiddenSize, surface.EmbedDim)
            + 3 * width * 4L + width * surface.ConvKernel * 4L;
        var layout = NgramHashing.For(surface, ng.PleIndex);
        for (int s = 0; s < ng.Shards.Count; s++)
        {
            long rows = (s + 1 < ng.Shards.Count ? ng.ShardStarts[s + 1] : layout.PaddedRows) - ng.ShardStarts[s];
            bytes += Bytes(o, ng.Shards[s], rows, ng.RowWidth);
        }
        long state = (surface.NgramSize - 1) * 4L + (long)(surface.ConvKernel - 1) * surface.NgramSize * width * 4;
        return bytes + state * Math.Max(1, o.PlannedSequences);
    }

    /// <summary>
    /// The coordinator's device buffers for workers' partials beyond its one scratch (GpuEngine's ShardSettle):
    /// with several worker holders of an operator, each partial but one is staged in a buffer of its own
    /// (<see cref="ShardOptions.ExchangeBytes"/> each), and where a layer's dense FFN and experts may share an
    /// exchange the second partials get a scratch and staging buffers too. Counted for the most there can be
    /// (every worker holding part of an operator; experts folding wherever they are divided beside a dense FFN),
    /// so it depends only on the node count, the model and the options, and every node computes the same. Zero
    /// when the options give no exchange size (training's, whose plans therefore do not change).
    /// </summary>
    public static long StagingBytes(ComponentOpPlan plan, int nodes, ShardOptions o)
    {
        if (o.ExchangeBytes <= 0 || nodes < 2)
        {
            return 0;
        }
        long buffers = nodes - 2;   // the most worker holders, less the one the scratch takes
        if (SeparateExperts(o) && plan.Layers.Any(l => l.Ffn?.Routed?.Hybrid is not null))
        {
            buffers += 1 + (nodes - 2);   // a folded exchange's second scratch and its staging buffers
        }
        return buffers * o.ExchangeBytes;
    }

    /// <summary>What the coordinator holds of a layer whose experts are divided: the router, its
    /// scale, the experts' scale and selection bias, the norms around the experts.</summary>
    private static long RouterBytes(ShardOptions o, RoutedFfnOp r) =>
        Bytes(o, r.Router, r.NumExperts, r.HiddenSize)
        + SmallBytes(o, r.RouterScale, r.HiddenSize) + SmallBytes(o, r.ExpertScale, r.NumExperts)
        + SmallBytes(o, r.SelectionBias, r.NumExperts)
        + (r.Hybrid is { } h ? NormBytes(o, h.DenseOut) + NormBytes(o, h.RoutedIn) + NormBytes(o, h.RoutedOut) : 0);

    /// <summary>What the coordinator holds of an attention divided under its block-sparse indexer:
    /// the indexer's projection and norms, and its raw keys (one row a position) and block keys
    /// (one row a block) for every planned sequence at the planned context.</summary>
    private static long IndexerBytes(ShardOptions o, SparseIndexerOp ix, int hidden)
    {
        long positions = o.PlannedContext * Math.Max(1, o.PlannedSequences);
        return Bytes(o, ix.QkProj, (long)(ix.Heads + 1) * ix.HeadDim, hidden)
            + SmallBytes(o, ix.QNorm, ix.HeadDim) + SmallBytes(o, ix.KNorm, ix.HeadDim)
            + (positions + positions / ix.CompressRatio) * ix.HeadDim * 4L;
    }

    /// <summary>Whether routed experts are their own operator (the router and every norm on the
    /// coordinator, a dense FFN beside them divided by rows). Otherwise a routed FFN is one
    /// whole operator with its router and norms, as in the first version (training's plans).</summary>
    private static bool SeparateExperts(ShardOptions o) => (o.Divisions & ShardDivisions.Experts) != 0;

    /// <summary>Why a layer's expert stack cannot be cut by expert (it is then placed whole in
    /// its slot), or null when it can. A stack stored one tensor per expert always can.</summary>
    public static string? WholeExpertsReason(RoutedFfnOp r)
    {
        if (r.Packed is not null)
        {
            // 3-D tensors the slices do not serve (such stacks also run by visit, which tensor
            // parallelism refuses before planning).
            return "a packed stack the slices cannot serve";
        }
        return null;
    }

    private static List<ShardOperator> Operators(ComponentOpPlan plan, ShardOptions o)
    {
        var ops = new List<ShardOperator>();
        int hidden = plan.HiddenSize;
        long seqs = Math.Max(1, o.PlannedSequences);
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            var lp = plan.Layers[l];
            if (lp.Attention is { } a)
            {
                long weights = Bytes(o, a.QProj, a.QProjWidth, hidden) + Bytes(o, a.KProj, a.KvDim, hidden) + Bytes(o, a.VProj, a.KvDim, hidden)
                    + Bytes(o, a.OProj, hidden, a.QDim)
                    + SmallBytes(o, a.QBias, a.QProjWidth) + SmallBytes(o, a.KBias, a.KvDim) + SmallBytes(o, a.VBias, a.KvDim)
                    + SmallBytes(o, a.OBias, hidden) + NormBytes(o, a.QNorm) + NormBytes(o, a.KNorm);
                long kvPerHead = KvPerHeadPosition(o.KvFormat, a.HeadDim) * KvPositions(a, o) * seqs;
                long total = weights + kvPerHead * a.NumKvHeads;
                if (WholeAttentionReason(a, o) is { } why)
                {
                    ops.Add(new ShardOperator(l, false, $"softmax attention ({why})", false, 1, 0, total, total));
                }
                else
                {
                    // An indexer's weights and rows are the coordinator's fixed pieces (IndexerBytes).
                    int units = a.NumKvHeads;
                    string selected = a.Indexer is null ? "" : ", blocks selected on the coordinator";
                    ops.Add(new ShardOperator(l, false, $"softmax attention, {units} KV heads of {a.NumQHeads / units} queries{selected}", true, units, 0,
                        total, total / units));
                }
            }
            else if (lp.LinearAttention is { } lin)
            {
                long weights = Bytes(o, lin.InProjQkv, lin.ConvDim, hidden) + Bytes(o, lin.InProjZ, lin.ValueDim, hidden)
                    + Bytes(o, lin.InProjA, lin.NumVHeads, hidden) + Bytes(o, lin.InProjB, lin.NumVHeads, hidden)
                    + lin.ConvDim * (long)lin.ConvKernel * 4 + lin.NumVHeads * 8L + lin.HeadVDim * 4L
                    + Bytes(o, lin.OutProj, hidden, lin.ValueDim);
                long state = ((long)lin.NumVHeads * lin.HeadKDim * lin.HeadVDim + (long)lin.ConvDim * (lin.ConvKernel - 1)) * 4 * seqs;
                long total = weights + state;
                if (!o.Divisions.HasFlag(ShardDivisions.LinearAttention))
                {
                    ops.Add(new ShardOperator(l, false, "linear attention", false, 1, 0, total, total));
                }
                else if (WholeLinearAttentionReason(lin, o) is { } why)
                {
                    ops.Add(new ShardOperator(l, false, $"linear attention ({why})", false, 1, 0, total, total));
                }
                else
                {
                    // A unit is a key head with its value heads: its share of the weights, its
                    // heads' recurrent state and its channels' conv history (the norm weight,
                    // which every holder has whole, is a few hundred bytes counted once).
                    int units = lin.NumKHeads;
                    ops.Add(new ShardOperator(l, false, $"linear attention, {units} key heads of {lin.NumVHeads / units} value heads", true, units, 0,
                        total, total / units));
                }
            }
            else if (lp.Conv is { } conv)
            {
                long weights = Bytes(o, conv.InProj, 3L * hidden, hidden) + Bytes(o, conv.OutProj, hidden, hidden) + conv.ConvDim * (long)conv.KernelSize * 4;
                ops.Add(new ShardOperator(l, false, "short convolution", false, 1, 0, weights, weights));
            }
            if (lp.Ffn?.Routed is { } routed && SeparateExperts(o))
            {
                if (routed.Hybrid is { } beside)
                {
                    ops.Add(DenseOperator(o, l, beside.Dense, "dense FFN beside experts"));
                }
                ops.Add(ExpertsOperator(o, l, routed, hidden));
            }
            else if (lp.Ffn?.Routed is { } r)
            {
                long experts = 0;
                if (r.Packed is { } packed)
                {
                    experts = Bytes(o, packed.GateUp.Elements, 2L * r.NumExperts * r.ExpertIntermediateSize, hidden)
                        + Bytes(o, packed.Down.Elements, (long)r.NumExperts * hidden, r.ExpertIntermediateSize);
                }
                else
                {
                    string stack = r.Router.ObjectId;
                    for (int e = 0; e < r.NumExperts; e++)
                    {
                        experts += Bytes(o, new OperandRef(stack, $"{r.ExpertGatePrefix}{e}.{r.ExpertGateStem}"), r.ExpertIntermediateSize, hidden)
                            + Bytes(o, new OperandRef(stack, $"{r.ExpertUpPrefix}{e}.{r.ExpertUpStem}"), r.ExpertIntermediateSize, hidden)
                            + Bytes(o, new OperandRef(stack, $"{r.ExpertDownPrefix}{e}.{r.ExpertDownStem}"), hidden, r.ExpertIntermediateSize);
                    }
                }
                long dense = r.Hybrid is { } h ? DenseBytes(o, h.Dense) + NormBytes(o, h.DenseOut) + NormBytes(o, h.RoutedIn) + NormBytes(o, h.RoutedOut) : 0;
                long shared = r.SharedExpert is { } s ? DenseBytes(o, s) : 0;
                long total = Bytes(o, r.Router, r.NumExperts, hidden) + experts + dense + shared;
                ops.Add(new ShardOperator(l, true, $"routed experts ({r.NumExperts}, top {r.TopK}{(r.Hybrid is null ? "" : ", beside a dense FFN")})",
                    false, 1, 0, total, total));
            }
            else if (lp.Ffn?.Dense is { } d)
            {
                ops.Add(DenseOperator(o, l, d, "dense FFN"));
            }
        }
        return ops;
    }

    private static ShardOperator DenseOperator(ShardOptions o, int layer, DenseFfnOp d, string what)
    {
        long total = DenseBytes(o, d);
        int unit = o.FfnUnitRows;
        int units = (d.IntermediateSize + unit - 1) / unit;
        long perUnit = (long)Math.Round((double)total * unit / d.IntermediateSize);
        return new ShardOperator(layer, true, $"{what}, {d.IntermediateSize} rows", true, units, unit, total, Math.Min(perUnit, total));
    }

    /// <summary>A layer's routed experts as their own operator: units are experts (each its gate,
    /// up and down rows); a shared expert and its gate go with the first unit.</summary>
    private static ShardOperator ExpertsOperator(ShardOptions o, int layer, RoutedFfnOp r, int hidden)
    {
        long stack = 0;
        if (r.Packed is { } packed)
        {
            stack = Bytes(o, packed.GateUp.Elements, 2L * r.NumExperts * r.ExpertIntermediateSize, hidden)
                + Bytes(o, packed.Down.Elements, (long)r.NumExperts * hidden, r.ExpertIntermediateSize);
        }
        else
        {
            string id = r.Router.ObjectId;
            for (int e = 0; e < r.NumExperts; e++)
            {
                stack += Bytes(o, new OperandRef(id, $"{r.ExpertGatePrefix}{e}.{r.ExpertGateStem}"), r.ExpertIntermediateSize, hidden)
                    + Bytes(o, new OperandRef(id, $"{r.ExpertUpPrefix}{e}.{r.ExpertUpStem}"), r.ExpertIntermediateSize, hidden)
                    + Bytes(o, new OperandRef(id, $"{r.ExpertDownPrefix}{e}.{r.ExpertDownStem}"), hidden, r.ExpertIntermediateSize);
            }
        }
        long shared = (r.SharedExpert is { } s ? DenseBytes(o, s) : 0) + Bytes(o, r.SharedExpertGate, 1, hidden);
        string what = $"routed experts ({r.NumExperts}, top {r.TopK}{(r.SharedExpert is null ? "" : ", a shared expert with the first")})";
        if (WholeExpertsReason(r) is { } why)
        {
            return new ShardOperator(layer, true, $"{what}, whole: {why}", false, 1, 0, stack + shared, stack + shared) { Experts = true };
        }
        long perExpert = stack / r.NumExperts;
        return new ShardOperator(layer, true, what, true, r.NumExperts, 0, stack + shared, perExpert) { Experts = true, FirstBytes = shared };
    }

    private static long DenseBytes(ShardOptions o, DenseFfnOp d) =>
        Bytes(o, d.Up, d.IntermediateSize, d.HiddenSize) + Bytes(o, d.Gate, d.IntermediateSize, d.HiddenSize)
        + Bytes(o, d.Down, d.HiddenSize, d.IntermediateSize)
        + SmallBytes(o, d.UpBias, d.IntermediateSize) + SmallBytes(o, d.GateBias, d.IntermediateSize) + SmallBytes(o, d.DownBias, d.HiddenSize);
}
