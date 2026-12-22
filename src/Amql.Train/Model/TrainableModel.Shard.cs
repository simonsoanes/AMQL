using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>The operators a coordinator's layer sends to the workers (TrainCluster implements it).</summary>
internal interface IShardExchange
{
    /// <summary>A forward pass begins on every worker; disposing it ends the pass there.</summary>
    IDisposable BeginPass();

    /// <summary>Marks the run failed: something between a request and its answer threw.</summary>
    void Fail(Exception cause);

    /// <summary>Sends <paramref name="inputs"/> to every worker holding part of the operator
    /// (null when none does); the coordinator computes its own part before <see cref="IPendingExchange.End"/>.</summary>
    IPendingExchange? Begin(Tape tape, int layer, bool ffn, Var[] inputs, int batch, int seq);
}

internal interface IPendingExchange
{
    /// <summary>The workers' partials summed, as one operation on <paramref name="tape"/>
    /// whose backward sends the output's gradient and adds the gradients on the inputs.</summary>
    Var End(Tape tape);
}

/// <summary>
/// Tensor-parallel training (docs/tensor-parallel.md, "Training";
/// docs/tensor-parallel-training-review.md). A model built here is one node's shard: the
/// coordinator's (node 0: the embedding, every norm, the residual, the head, its share of
/// each operator) or a worker's (only its share of the operators, run on request). Nothing
/// here runs for an ordinary model: <see cref="_shard"/> is null and <see cref="Hidden"/>
/// never reaches <see cref="ShardHidden"/>.
/// </summary>
public sealed partial class TrainableModel
{
    internal sealed class ShardContext
    {
        public required int Node { get; init; }
        public required ComponentOpPlan Full { get; init; }
        public required ShardPlan Plan { get; init; }
        public required IReadOnlyDictionary<OperandRef, TensorSlice> Slices { get; init; }

        /// <summary>The coordinator's link to the workers; null on a worker.</summary>
        public IShardExchange? Exchange { get; init; }

        /// <summary>The run across the nodes, on the coordinator.</summary>
        public TrainCluster? Cluster { get; set; }
    }

    private readonly ShardContext? _shard;

    private TrainableModel(ComponentOpPlan plan, OperandStore store, IBackend backend, TrainSelection selection, int maxSeq, ShardContext shard,
        bool nvfp4Aware, Nvfp4NativeSettings? nvfp4Native)
    {
        _plan = plan;
        _b = backend;
        _maxSeq = maxSeq;
        _store = store;
        _shard = shard;
        Parameters = new ParameterSet(store, backend, selection, shard.Slices, nvfp4Aware, nvfp4Native);
        if (shard.Node == 0)
        {
            LoadAll();
        }
        else
        {
            foreach (var layer in plan.Layers)
            {
                LoadLayer(layer);
            }
        }
    }

    /// <summary>The run this coordinator's model belongs to; null for an ordinary model.</summary>
    public TrainCluster? Cluster => _shard?.Cluster;

    /// <summary>Which node of a tensor-parallel run this model is (null: not one).</summary>
    public int? ShardNode => _shard?.Node;

    internal static TrainableModel ForNode(ComponentOpPlan full, ShardPlan plan, int node, OperandStore store, IBackend backend,
        TrainSelection selection, int maxSeq, IShardExchange? exchange, bool nvfp4Aware = false, Nvfp4NativeSettings? nvfp4Native = null)
    {
        if (TrainShard.Refusal(full) is { } why)
        {
            throw new UnsupportedOperatorException("tensor-parallel training: " + why);
        }
        if ((node == 0) != (exchange is not null))
        {
            throw new ArgumentException("the coordinator (node 0), and only it, has an exchange");
        }
        var slice = TrainShard.Slice(full, plan, node);
        return new TrainableModel(slice.Plan, store, backend, selection, maxSeq, new ShardContext
        {
            Node = node, Full = full, Plan = plan, Slices = slice.Slices, Exchange = exchange,
        }, nvfp4Aware, nvfp4Native);
    }

    internal ShardContext Shard => _shard ?? throw new InvalidOperationException("not a tensor-parallel model");

    // ── the coordinator ─────────────────────────────────────────────────

    /// <summary><see cref="Hidden"/>'s layers and final norm across the nodes: the same
    /// loop, with <see cref="ShardLayer"/> for <see cref="Layer"/>, recomputed the same way.</summary>
    private Var ShardHidden(Tape tape, Var x, TokenBatch batch)
    {
        var exchange = _shard!.Exchange ?? throw new InvalidOperationException("a worker's shard runs operators on request, not a forward pass");
        tape.Own(exchange.BeginPass());
        var p = _plan;
        if (p.FinalMixer is not null)
        {
            // The gated residual: the streams, the hyper reads and writes and the
            // n-gram embedding are the coordinator's; the operators divide as before.
            int streams = p.ResidualStreams, hidden = p.HiddenSize;
            x = Ops.GatherCols(tape, x, Map($"mod:{streams}:{hidden}", () => Enumerable.Range(0, streams * hidden).Select(c => c % hidden).ToArray()));
            for (int l = 0; l < p.Layers.Count; l++)
            {
                int layer = l;
                x = RecomputeLayers
                    ? Ops.Recompute(tape, x, (t, input) => ShardHyperLayer(t, input, layer, batch))
                    : ShardHyperLayer(tape, x, layer, batch);
            }
            return HyperRead(tape, x, p.FinalMixer).Read;
        }
        for (int l = 0; l < p.Layers.Count; l++)
        {
            int layer = l;
            x = RecomputeLayers
                ? Ops.Recompute(tape, x, (t, input) => ShardLayer(t, input, layer, batch.Batch, batch.Seq, batch.Ids))
                : ShardLayer(tape, x, layer, batch.Batch, batch.Seq, batch.Ids);
        }
        return Norm(tape, x, p.FinalNorm!, p.HiddenSize);
    }

    /// <summary><see cref="HyperLayer"/> on the coordinator, with the mixer and the
    /// FFN each replaced by <see cref="Exchange"/>: the gated reads and writes, the
    /// n-gram embedding and the residual are its own.</summary>
    private Var ShardHyperLayer(Tape tape, Var x, int l, TokenBatch batch)
    {
        var lp = _plan.Layers[l];
        var full = _shard!.Full.Layers[l];
        if (lp.Ngram is { } ngram)
        {
            x = Ops.Add(tape, x, NgramEmbedding(tape, x, ngram, batch.Ids, batch.Batch, batch.Seq));
        }
        var mixerHc = lp.MixerHyperConnection!;
        var (h, inject) = HyperRead(tape, x, mixerHc);
        Var mix = Exchange(tape, l, false, [h], batch.Batch, batch.Seq, () => Operator(tape, lp, false, [h], batch.Batch, batch.Seq));
        x = HyperWrite(tape, x, mix, inject!, mixerHc);
        if (full.Ffn is { IsPresent: true })
        {
            var ffnHc = lp.FfnHyperConnection!;
            var (hf, ffnInject) = HyperRead(tape, x, ffnHc);
            Var f = Exchange(tape, l, true, [hf], batch.Batch, batch.Seq, () => Operator(tape, lp, true, [hf], batch.Batch, batch.Seq));
            x = HyperWrite(tape, x, f, ffnInject!, ffnHc);
        }
        return x;
    }

    /// <summary>
    /// <see cref="Layer"/> on the coordinator, line for line, with the mixer and the FFN each
    /// replaced by <see cref="Exchange"/>: the coordinator's own part (if it holds one) plus
    /// the workers' partials. The norms, the residual and the layer scale are the
    /// coordinator's (its plan has every norm); which operators the layer has is read from
    /// the full plan, since the coordinator may hold none of one.
    /// </summary>
    private Var ShardLayer(Tape tape, Var x, int l, int batch, int seq, int[] ids)
    {
        var lp = _plan.Layers[l];
        var full = _shard!.Full.Layers[l];
        int hidden = _plan.HiddenSize;
        if (lp.Ngram is { } ngram)
        {
            // The coordinator's, as under the gated residual.
            x = Ops.Add(tape, x, NgramEmbedding(tape, x, ngram, ids, batch, seq));
        }
        var h = lp.PreAttentionNorm is { } pre ? Norm(tape, x, pre, hidden) : x;
        Var mix = Exchange(tape, l, false, [h], batch, seq, () => Operator(tape, lp, false, [h], batch, seq));
        if (lp.PostAttentionNorm is { } post)
        {
            mix = Norm(tape, mix, post, hidden);
        }
        bool parallel = lp.ParallelResidual;
        if (!parallel)
        {
            x = Residual(tape, x, mix);
        }
        if (full.Ffn is { IsPresent: true })
        {
            var hf = parallel ? h : lp.PreFfnNorm is { } pf ? Norm(tape, x, pf, hidden) : x;
            Var[] inputs = TrainShard.FfnInputs(full) == 2 ? [hf, x] : [hf];
            var f = Exchange(tape, l, true, inputs, batch, seq, () => Operator(tape, lp, true, inputs, batch, seq));
            if (lp.PostFfnNorm is { } pfn)
            {
                f = Norm(tape, f, pfn, hidden);
            }
            x = parallel ? Residual(tape, x, Ops.Add(tape, mix, f)) : Residual(tape, x, f);
        }
        else if (parallel)
        {
            x = Residual(tape, x, mix);
        }
        if (lp.OutputScale is { } os)
        {
            x = OutputScale(tape, x, os);
        }
        return x;
    }

    /// <summary>An operator over the nodes: the inputs to every worker holding part of it,
    /// the coordinator's own part meanwhile, then own + Σ workers (in node order).</summary>
    private Var Exchange(Tape tape, int l, bool ffn, Var[] inputs, int batch, int seq, Func<Var> own)
    {
        var shard = _shard!;
        bool here = (ffn ? shard.Plan.Ffn(l, 0) : shard.Plan.Mixer(l, 0)).Holds;
        var pending = shard.Exchange!.Begin(tape, l, ffn, inputs, batch, seq);
        Var? mine;
        try
        {
            mine = here ? own() : null;
        }
        catch (Exception e)
        {
            // The workers' answers to this exchange are unread: the run cannot go on.
            shard.Exchange.Fail(e);
            throw;
        }
        Var? theirs = pending?.End(tape);
        if (mine is null && theirs is null)
        {
            throw new InvalidOperationException($"layer {l}'s {(ffn ? "FFN" : "mixer")} is held by no node");
        }
        return mine is null ? theirs! : theirs is null ? mine : Ops.Add(tape, mine, theirs);
    }

    // ── any node: one operator over this node's share ───────────────────

    /// <summary>
    /// The mixer or the FFN of layer <paramref name="lp"/> (this node's plan) as
    /// <see cref="Layer"/> computes it: <see cref="Mixer"/> of the normed input; a dense FFN
    /// of the normed input; routed experts of the normed input, or beside a dense FFN of the
    /// normed input and the residual (<paramref name="inputs"/>[1]).
    /// </summary>
    internal Var Operator(Tape tape, LayerPlan lp, bool ffn, Var[] inputs, int batch, int seq)
    {
        if (!ffn)
        {
            return Mixer(tape, inputs[0], lp, batch, seq);
        }
        var f = lp.Ffn ?? throw new InvalidOperationException("this node holds no part of the layer's FFN");
        return f.Dense is { } dense ? DenseFfn(tape, inputs[0], dense)
            : f.Routed!.Hybrid is { } hybrid ? HybridFfn(tape, inputs[0], inputs[1], f.Routed, hybrid)
            : RoutedFfn(tape, f.Routed, inputs[0], null);
    }

    /// <summary>A worker's operator <paramref name="ffn"/> of layer <paramref name="layer"/>.</summary>
    internal Var WorkerOperator(Tape tape, int layer, bool ffn, Var[] inputs, int batch, int seq)
    {
        var shard = Shard;
        if (shard.Node == 0)
        {
            throw new InvalidOperationException("the coordinator runs its operators inside its own forward pass");
        }
        if (batch * seq != inputs[0].Rows || batch < 1 || seq < 1 || seq > _maxSeq)
        {
            throw new ArgumentException($"{inputs[0].Rows} rows as {batch} sequences of {seq} (longest {_maxSeq})");
        }
        if (!(ffn ? shard.Plan.Ffn(layer, shard.Node) : shard.Plan.Mixer(layer, shard.Node)).Holds)
        {
            throw new InvalidOperationException($"node {shard.Node} holds no part of layer {layer}'s {(ffn ? "FFN" : "mixer")}");
        }
        return Operator(tape, _plan.Layers[layer], ffn, inputs, batch, seq);
    }
}
