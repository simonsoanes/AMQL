using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>
/// The multi-stream gated residual (hyper-connections) and the hashed n-gram
/// embedding as GenericRuntime.HyperConnection.cs computes them, and the
/// block-sparse attention's key selection (GenericRuntime.SparseAttention.cs). The
/// residual is <c>streams × hidden</c> wide; each sub-block reads a gated mean of
/// the streams and writes back into every stream with its own gate. The sparse
/// selection is made on the host from the indexer's values, as the runtime makes
/// it; like the choice of experts it is not differentiated, so the indexer's own
/// weights take no gradient.
/// </summary>
public sealed partial class TrainableModel
{
    private static string? HyperRefusal(ComponentOpPlan plan)
    {
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            var layer = plan.Layers[l];
            if (layer.MixerHyperConnection is null && layer.FfnHyperConnection is null)
            {
                continue;   // a worker's share: the coordinator holds the gated residual
            }
            if (layer.MixerHyperConnection is null || layer.FfnHyperConnection is null)
            {
                return $"layer {l}: a layer without its gated residual in a multi-stream stack";
            }
            if (layer.Ffn?.Routed?.Hybrid is not null)
            {
                return $"layer {l}: experts beside a dense FFN in a multi-stream stack";
            }
        }
        return null;
    }

    /// <summary>The stack of a multi-stream plan: the embedding on every stream,
    /// the layers, then the final read in place of a final norm.</summary>
    private Var ExpandStreams(Tape tape, Var x)
    {
        var p = _plan;
        int streams = p.ResidualStreams, hidden = p.HiddenSize;
        return Ops.GatherCols(tape, x, Map($"mod:{streams}:{hidden}", () => Enumerable.Range(0, streams * hidden).Select(c => c % hidden).ToArray()));
    }

    private Var HyperStack(Tape tape, Var x, TokenBatch batch, int[] ids, int first)
    {
        var p = _plan;
        if (first == 0) x = ExpandStreams(tape, x);
        for (int l = first; l < p.Layers.Count; l++)
        {
            int layer = l;
            x = Stream is not null ? StreamedLayer(tape, x, layer, (t, input) => HyperLayer(t, input, layer, batch, ids))
                : RecomputeLayers
                ? Ops.Recompute(tape, x, (t, input) => HyperLayer(t, input, layer, batch, ids))
                : HyperLayer(tape, x, layer, batch, ids);
        }
        return HyperRead(tape, x, p.FinalMixer!).Read;
    }

    private Var HyperLayer(Tape tape, Var x, int l, TokenBatch batch, int[] ids)
    {
        var layer = _plan.Layers[l];
        if (layer.Ngram is { } ngram)
        {
            x = Ops.Add(tape, x, NgramEmbedding(tape, x, ngram, ids, batch.Batch, batch.Seq));
        }
        var mixerHc = layer.MixerHyperConnection!;
        var (h, inject) = HyperRead(tape, x, mixerHc);
        x = HyperWrite(tape, x, Mixer(tape, h, layer, batch.Batch, batch.Seq), inject!, mixerHc);

        var ffnHc = layer.FfnHyperConnection!;
        var (hf, ffnInject) = HyperRead(tape, x, ffnHc);
        var ffn = layer.Ffn!;
        var f = ffn.Dense is { } dense ? DenseFfn(tape, hf, dense) : RoutedFfn(tape, ffn.Routed!, hf, null);
        return HyperWrite(tape, x, f, ffnInject!, ffnHc);
    }

    /// <summary>Each <paramref name="group"/>-wide slice normalised on its own, times its slice of the weight (+ offset).</summary>
    private Var GroupedNorm(Tape tape, Var x, OperandRef weight, int group, double eps, float offset) =>
        Ops.MulRow(tape, Ops.Norm(tape, x, NormKind.Rms, group, null, 0f, null, eps), W(weight, 1, x.Cols), offset);

    /// <summary>The read: <c>mean_s(sigmoid(Up·silu(Down·n/S)) ⊙ n)</c>, n the per-stream
    /// norm; with an inject weight also the write gates <c>2·sigmoid(Inject·n/S)</c>.</summary>
    private (Var Read, Var? Inject) HyperRead(Tape tape, Var x, HyperConnectionOp op)
    {
        int streams = op.Streams, hidden = op.HiddenSize, width = op.Width;
        var normed = GroupedNorm(tape, x, op.Norm, hidden, op.Eps, op.NormWeightOffset);
        var mix = Ops.Act(tape, ActKind.Silu, Ops.Scale(tape, Ops.Linear(tape, normed, W(op.Down, op.Lowrank, width)), 1f / streams));
        var gates = Ops.Act(tape, ActKind.Sigmoid, Ops.Linear(tape, mix, W(op.Up, width, op.Lowrank)));
        var gated = Ops.Mul(tape, gates, normed);
        Var? sum = null;
        for (int s = 0; s < streams; s++)
        {
            var stream = Ops.GatherCols(tape, gated, Range(s * hidden, hidden));
            sum = sum is null ? stream : Ops.Add(tape, sum, stream);
        }
        var read = Ops.Scale(tape, sum!, 1f / streams);
        Var? inject = null;
        if (op.Inject is { } injectRef)
        {
            inject = Ops.Scale(tape, Ops.Act(tape, ActKind.Sigmoid,
                Ops.Scale(tape, Ops.Linear(tape, normed, W(injectRef, streams, width)), 1f / streams)), 2f);
        }
        return (read, inject);
    }

    /// <summary>The write: <c>x_s += out · inject_s</c> on every stream.</summary>
    private Var HyperWrite(Tape tape, Var x, Var output, Var inject, HyperConnectionOp op)
    {
        int streams = op.Streams, hidden = op.HiddenSize;
        var spread = Ops.GatherCols(tape, output, Map($"mod:{streams}:{hidden}",
            () => Enumerable.Range(0, streams * hidden).Select(c => c % hidden).ToArray()));
        var gate = Ops.GatherCols(tape, inject, Map($"div:{streams}:{hidden}",
            () => Enumerable.Range(0, streams * hidden).Select(c => c / hidden).ToArray()));
        return Ops.Add(tape, x, Ops.Mul(tape, spread, gate));
    }

    // ── n-gram embedding ─────────────────────────────────────────────────

    /// <summary>GenericRuntime.RunNgramEmbedding over whole sequences, each starting
    /// from the end-of-sequence history a session starts from.</summary>
    private Var NgramEmbedding(Tape tape, Var x, NgramEmbeddingOp op, int[] tokens, int batch, int seq)
    {
        var surface = op.Surface;
        int n = surface.NgramSize, heads = surface.NgramHeads, rowWidth = op.RowWidth, embedDim = surface.EmbedDim;
        int hidden = op.HiddenSize, streams = op.Streams, width = op.Width;
        int rows = batch * seq;
        var layout = NgramHashing.For(surface, op.PleIndex);

        // Each token's hashed rows, as (row, local id) per head and shard.
        var picks = new List<int>[heads, op.Shards.Count];
        var locals = new List<int>[heads, op.Shards.Count];
        for (int h = 0; h < heads; h++)
        {
            for (int s = 0; s < op.Shards.Count; s++)
            {
                picks[h, s] = new List<int>();
                locals[h, s] = new List<int>();
            }
        }
        Span<long> hashed = stackalloc long[heads];
        for (int b = 0; b < batch; b++)
        {
            var history = Enumerable.Repeat(surface.EosTokenId, n - 1).Concat(tokens.Skip(b * seq).Take(seq)).ToArray();
            for (int t = 0; t < seq; t++)
            {
                int at = n - 1 + t;
                NgramHashing.Rows(layout, surface, history.AsSpan(0, at), history[at], hashed);
                for (int h = 0; h < heads; h++)
                {
                    int shard = ShardOf(op.ShardStarts, hashed[h]);
                    picks[h, shard].Add(b * seq + t);
                    locals[h, shard].Add(checked((int)(hashed[h] - op.ShardStarts[shard])));
                }
            }
        }
        var headParts = new Var[heads];
        for (int h = 0; h < heads; h++)
        {
            var parts = new List<(Var, IndexTensor)>();
            for (int s = 0; s < op.Shards.Count; s++)
            {
                if (picks[h, s].Count == 0)
                {
                    continue;
                }
                var table = ShardTable(op, s);
                var got = Ops.Rows(tape, table, tape.Own(_b.Indices(locals[h, s].ToArray())));
                parts.Add((got, tape.Own(_b.Indices(picks[h, s].ToArray()))));
            }
            headParts[h] = Ops.ScatterRows(tape, parts, rows, rowWidth);
        }
        var embedding = heads == 1 ? headParts[0] : Ops.Concat(tape, headParts);

        var key = GroupedNorm(tape, Ops.Linear(tape, embedding, W(op.KeyProj, width, embedDim)), op.NormKey, hidden, op.Eps, op.NormWeightOffset);
        var value = Ops.Linear(tape, embedding, W(op.ValueProj, hidden, embedDim));
        var query = GroupedNorm(tape, x, op.NormQuery, hidden, op.Eps, op.NormWeightOffset);
        var dots = Ops.Reshape(tape, Ops.Linear(tape, Ops.Reshape(tape, Ops.Mul(tape, key, query), rows * streams, hidden), Ones(hidden)),
            rows, streams);
        var gate = Ops.Act(tape, ActKind.Sigmoid, Ops.SignedRoot(tape, Ops.Scale(tape, dots, (float)(1.0 / Math.Sqrt(hidden))), 1e-6f));
        var gated = Ops.Mul(tape,
            Ops.GatherCols(tape, value, Map($"mod:{streams}:{hidden}", () => Enumerable.Range(0, width).Select(c => c % hidden).ToArray())),
            Ops.GatherCols(tape, gate, Map($"div:{streams}:{hidden}", () => Enumerable.Range(0, width).Select(c => c / hidden).ToArray())));
        var convInput = GroupedNorm(tape, gated, op.NormConv, hidden, op.Eps, op.NormWeightOffset);
        int kernel = surface.ConvKernel;
        var conv = Ops.Act(tape, ActKind.Silu, Ops.DilatedConv(tape, convInput, Wd(op.Conv, width, kernel), batch, seq, kernel, n));
        return Ops.Add(tape, gated, conv);
    }

    private Var ShardTable(NgramEmbeddingOp op, int shard)
    {
        var r = op.Shards[shard];
        int shardRows = checked((int)_store.ShapeOf(r.ObjectId, r.TensorName)[0]);
        var table = W(r, shardRows, op.RowWidth);
        Parameters.KeepFullMoments(r);     // read by rows: f32 moments under a compact state format
        return table;
    }

    private static int ShardOf(IReadOnlyList<long> starts, long row)
    {
        int lo = 0, hi = starts.Count - 1;
        while (lo < hi)
        {
            int mid = (lo + hi + 1) / 2;
            if (starts[mid] <= row)
            {
                lo = mid;
            }
            else
            {
                hi = mid - 1;
            }
        }
        return lo;
    }

    /// <summary>[1, width] of ones (a constant).</summary>
    private Var Ones(int width)
    {
        string key = $"ones:{width}";
        if (!_constants.TryGetValue(key, out var t))
        {
            t = _b.Alloc(1, width);
            _b.Fill(t, 1f);
            _constants[key] = t;
        }
        return Var.Constant(t);
    }

    // ── block-sparse attention: the keys each query keeps ─────────────────

    /// <summary>
    /// GenericRuntime.SelectSparseKeys over whole sequences, as a constant score
    /// bias of 0 on the keys each query keeps and −∞ on the rest ([rows,
    /// heads·seq], indexed by backward distance); null when no query has more
    /// complete blocks than its budget (the dense attention is then exact).
    /// </summary>
    private Var? SparseMask(Tape tape, Var h, SparseIndexerOp ix, int heads, int batch, int seq)
    {
        int hd = ix.HeadDim, ixHeads = ix.Heads, ratio = ix.CompressRatio, topK = ix.BlockTopK;
        if (seq / ratio <= topK)
        {
            return null;
        }
        var mask = Choose(() => SparseKeep(h, ix, heads, batch, seq));
        // A fresh tensor each call: the selection depends on the values. The tape that reads it frees it.
        var tensor = _b.Alloc(batch * seq, heads * seq);
        _b.Upload(tensor, mask);
        return tape.Leaf(tensor, requiresGrad: false);
    }

    private float[] SparseKeep(Var h, SparseIndexerOp ix, int heads, int batch, int seq)
    {
        int hd = ix.HeadDim, ixHeads = ix.Heads, ratio = ix.CompressRatio, topK = ix.BlockTopK;
        int hidden = h.Cols;
        float[] qk;
        using (var probe = new Tape(_b) { Recording = false })
        {
            qk = Ops.Linear(probe, Var.Constant(h.Value), W(ix.QkProj, (ixHeads + 1) * hd, hidden)).Value.ToArray();
        }
        var qNorm = W(ix.QNorm, 1, hd).Value.ToArray();
        var kNorm = W(ix.KNorm, 1, hd).Value.ToArray();
        int cols = (ixHeads + 1) * hd;
        var mask = new float[batch * seq * heads * seq];
        double scale = 1.0 / Math.Sqrt(hd);
        var positions = Enumerable.Range(0, seq).ToArray();
        for (int b = 0; b < batch; b++)
        {
            var q = new Tensor2D(new float[seq * ixHeads * hd], seq, ixHeads * hd);
            for (int t = 0; t < seq; t++)
            {
                Array.Copy(qk, (b * seq + t) * cols, q.Data, t * ixHeads * hd, ixHeads * hd);
            }
            GenericRuntime.ApplyPerHead(q, ixHeads, hd, qNorm, ix.Eps, ix.NormWeightOffset);
            Rope.Apply(q, ixHeads, hd, ix.Position, positions, ix.RopeInterleaved);

            int complete = seq / ratio;
            var pooled = new Tensor2D(new float[complete * hd], complete, hd);
            var starts = new int[complete];
            for (int blk = 0; blk < complete; blk++)
            {
                starts[blk] = blk * ratio;
                for (int d = 0; d < hd; d++)
                {
                    float sum = 0f;
                    for (int i = 0; i < ratio; i++)
                    {
                        sum += qk[(b * seq + blk * ratio + i) * cols + ixHeads * hd + d];
                    }
                    pooled.Data[blk * hd + d] = sum / ratio;
                }
            }
            GenericRuntime.ApplyPerHead(pooled, 1, hd, kNorm, ix.Eps, ix.NormWeightOffset);
            Rope.Apply(pooled, 1, hd, ix.Position, starts, ix.RopeInterleaved);

            for (int p = 0; p < seq; p++)
            {
                int nb = (p + 1) / ratio;
                if (nb <= topK)
                {
                    continue; // every visible key
                }
                var scores = new double[nb];
                for (int blk = 0; blk < nb; blk++)
                {
                    double total = 0;
                    for (int head = 0; head < ixHeads; head++)
                    {
                        double dot = TensorOps.Dot(q.Data.AsSpan(p * q.Cols + head * hd, hd), pooled.Data.AsSpan(blk * hd, hd));
                        total += Math.Max(dot, 0.0);
                    }
                    scores[blk] = total * scale;
                }
                var keep = new bool[p + 1];
                foreach (int blk in Enumerable.Range(0, nb).OrderByDescending(x => scores[x]).ThenBy(x => x).Take(topK))
                {
                    for (int i = 0; i < ratio; i++)
                    {
                        keep[blk * ratio + i] = true;
                    }
                }
                for (int pos = nb * ratio; pos <= p; pos++)
                {
                    keep[pos] = true;
                }
                for (int head = 0; head < heads; head++)
                {
                    long rowAt = ((long)(b * seq + p) * heads + head) * seq;
                    for (int j = 0; j <= p; j++)
                    {
                        if (!keep[j])
                        {
                            mask[rowAt + (p - j)] = float.NegativeInfinity;
                        }
                    }
                }
            }
        }
        return mask;
    }

    private void LoadHyperWeights()
    {
        void Hc(HyperConnectionOp? op)
        {
            if (op is null) return;
            W(op.Norm, 1, op.Width);
            W(op.Down, op.Lowrank, op.Width);
            W(op.Up, op.Width, op.Lowrank);
            Wo(op.Inject, op.Streams, op.Width);
        }
        string scope = Parameters.Scope;
        Parameters.Scope = FinalUnit;
        Hc(_plan.FinalMixer);
        for (int l = _loadFrom; l < _plan.Layers.Count; l++)
        {
            var layer = _plan.Layers[l];
            Parameters.Scope = LayerUnit(l);
            Hc(layer.MixerHyperConnection);
            Hc(layer.FfnHyperConnection);
            if (layer.Ngram is { } ng)
            {
                for (int s = 0; s < ng.Shards.Count; s++)
                {
                    ShardTable(ng, s);
                }
                W(ng.KeyProj, ng.Width, ng.Surface.EmbedDim);
                W(ng.ValueProj, ng.HiddenSize, ng.Surface.EmbedDim);
                W(ng.NormKey, 1, ng.Width);
                W(ng.NormQuery, 1, ng.Width);
                W(ng.NormConv, 1, ng.Width);
                Wd(ng.Conv, ng.Width, ng.Surface.ConvKernel);
            }
        }
        Parameters.Scope = scope;
    }

    private void LoadIndexerWeights(SparseIndexerOp ix, int hidden)
    {
        W(ix.QkProj, (ix.Heads + 1) * ix.HeadDim, hidden);
        W(ix.QNorm, 1, ix.HeadDim);
        W(ix.KNorm, 1, ix.HeadDim);
    }
}
