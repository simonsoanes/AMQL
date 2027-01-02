using Amql.Inference;

namespace Amql.Train;

// Virtual tokens in the forward pass (docs/prompt-prefix-tuning.md): what GenericRuntime.PrimeVirtualTokens and a
// prefill after it compute, made of differentiable operations so the vectors can be trained with the model frozen.
//
// Prompt: the batch's embedded rows follow P rows of the prompt parameter in each sequence, the layers run over the
// P + S rows, and the hidden rows of the S tokens are returned (the virtual rows predict nothing).
// Prefix: every softmax-attention layer's keys and values follow P rows of its prefix parameters, its queries stay the
// S rows (AttentionShape.Queries), and every rotary position is shifted by P, as the runtime's positions are.

public sealed partial class TrainableModel
{
    private VirtualTokens? _virtual;
    private Dictionary<AttentionOp, int>? _attentionLayers;
    private readonly Dictionary<(int Batch, int Seq, int From), IndexTensor> _shiftedPositions = new();

    /// <summary>
    /// The prompt or prefix being trained, put in every forward pass; null (the default) runs the model alone. Refused
    /// for a plan virtual tokens are not built for (<see cref="VirtualTokenAdapter.PlanRefusal"/>) and on a model that
    /// streams, shards, caches frozen layers or has hooks or expert choices: none of those paths put them in.
    /// </summary>
    public VirtualTokens? Virtual
    {
        get => _virtual;
        set
        {
            if (value is not null)
            {
                if ((VirtualTokenAdapter.PlanRefusal(_plan, value.Tuning)
                        ?? (value.Tuning == VirtualTuning.Prefix ? VirtualTokenAdapter.PrefixRefusal(_plan, value.Tokens) : null)) is { } why)
                {
                    throw new UnsupportedOperatorException(why);
                }
                if (value.Hidden != _plan.HiddenSize)
                {
                    throw new ArgumentException($"virtual tokens of width {value.Hidden} for a model of hidden size {_plan.HiddenSize}");
                }
                if (_shard is not null || Stream is not null || Hooks is not null || Choices is not null || _frozenEnd > 0)
                {
                    throw new UnsupportedOperatorException("virtual tokens train on one whole model, held in memory, with no hooks, expert choices or frozen-layer cache");
                }
                if (value.Tuning == VirtualTuning.Prefix)
                {
                    var layers = VirtualTokenAdapter.PrefixLayers(_plan);
                    foreach (var (layer, kvDim) in layers)
                    {
                        if (value.PrefixOf(layer) is not { } kv || kv.Key.Value.Cols != kvDim || kv.Key.Value.Rows != value.Tokens ||
                            kv.Value.Value.Cols != kvDim || kv.Value.Value.Rows != value.Tokens)
                        {
                            throw new ArgumentException($"the prefix has no {value.Tokens}×{kvDim} keys and values for softmax-attention layer {layer}");
                        }
                    }
                    if (value.Parameters.Count != 2 * layers.Count)
                    {
                        throw new ArgumentException("the prefix has layers that are not this model's softmax-attention layers");
                    }
                    _attentionLayers ??= Enumerable.Range(0, _plan.Layers.Count).Where(l => _plan.Layers[l].Attention is not null)
                        .ToDictionary(l => _plan.Layers[l].Attention!, l => l, (IEqualityComparer<AttentionOp>)ReferenceEqualityComparer.Instance);
                }
            }
            _virtual = value;
        }
    }

    /// <summary>Called by <see cref="SoftmaxAttention"/> with each softmax-attention layer's keys and values as its cache
    /// would hold them (after the norms and the rotary turn), for every row of the pass. Read them inside the call.
    /// For making a prefix from real tokens' rows.</summary>
    public Action<int, Tensor, Tensor>? KvProbe { get; set; }

    /// <summary>The rows the first layer reads for <paramref name="ids"/> (the embedding with its norm and scale),
    /// [ids, hidden] row-major: a prompt's initial rows made from real tokens.</summary>
    public float[] EmbeddedRows(int[] ids)
    {
        using var tape = new Tape(_b) { Recording = false };
        return EmbedBatch(tape, new TokenBatch { Ids = ids, Targets = new int[ids.Length], Batch = 1, Seq = ids.Length }).Value.ToArray();
    }

    /// <summary>The keys and values every softmax-attention layer caches for <paramref name="ids"/> at positions 0 onwards
    /// (the model alone, no virtual tokens): a prefix's initial rows made from real tokens.</summary>
    public List<VirtualPrefixLayer> CachedRows(int[] ids)
    {
        if (_virtual is not null)
        {
            throw new InvalidOperationException("cached rows are read from the model alone");
        }
        var layers = new List<VirtualPrefixLayer>();
        KvProbe = (layer, k, v) => layers.Add(new VirtualPrefixLayer(layer, k.Cols, k.ToArray(), v.ToArray()));
        try
        {
            using var tape = new Tape(_b) { Recording = false };
            Hidden(tape, new TokenBatch { Ids = ids, Targets = new int[ids.Length], Batch = 1, Seq = ids.Length });
        }
        finally
        {
            KvProbe = null;
        }
        return layers;
    }

    /// <summary>Prompt tuning: the hidden rows of the batch's own tokens after the virtual rows, [Batch·Seq, hidden].</summary>
    private Var PromptHidden(Tape tape, TokenBatch batch, VirtualTokens v)
    {
        int b = batch.Batch, s = batch.Seq, p = v.Tokens, n = p + s, hidden = _plan.HiddenSize;
        if (n > _maxSeq)
        {
            throw new ArgumentException($"{p} virtual tokens and a sequence of {s} exceed the model's training length {_maxSeq}");
        }
        var tokens = EmbedBatch(tape, batch);
        var repeat = new int[b * p];
        var promptRows = new int[b * p];
        var tokenRows = new int[b * s];
        for (int i = 0; i < b; i++)
        {
            for (int j = 0; j < p; j++)
            {
                repeat[i * p + j] = j;
                promptRows[i * p + j] = i * n + j;
            }
            for (int t = 0; t < s; t++)
            {
                tokenRows[i * s + t] = i * n + p + t;
            }
        }
        var prompt = Ops.Rows(tape, v.Prompt!.Var, tape.Own(_b.Indices(repeat)));
        var picks = tape.Own(_b.Indices(tokenRows));
        var joined = Ops.ScatterRows(tape, [(prompt, tape.Own(_b.Indices(promptRows))), (tokens, picks)], b * n, hidden);
        // The pass over P + S rows. An n-gram embedding reads each virtual row as the end-of-sequence id its history
        // starts with (VirtualTokenAdapter.NgramStandIn), as the runtime and the engine read it; nothing else reads them.
        // Under hyper-connections every stream starts as a copy of the joined rows (HyperStack's ExpandStreams).
        var ids = new int[b * n];
        int standIn = VirtualTokenAdapter.NgramStandIn(_plan);
        for (int i = 0; i < b; i++)
        {
            Array.Fill(ids, standIn, i * n, p);
            Array.Copy(batch.Ids, i * s, ids, i * n + p, s);
        }
        var targets = new int[b * n];
        Array.Fill(targets, -1);
        var wide = new TokenBatch { Ids = ids, Targets = targets, Batch = b, Seq = n, Chat = batch.Chat };
        var h = AbovePrefix(tape, wide, joined, 0);
        return Ops.Rows(tape, h, picks);
    }

    /// <summary>
    /// Under a prefix, over block-sparse attention: every key is kept while a sequence's own blocks fit the indexer's
    /// budget, as the runtime keeps them (the prefix's blocks always, on top of the budget), so the dense attention over
    /// P + S keys is exact. A longer sequence would need the indexer's choice among its own blocks beside the prefix,
    /// which the masked attention (square shapes only) does not take: refused with the length that fits.
    /// </summary>
    private void CheckSparsePrefix(SparseIndexerOp ix, int seq)
    {
        if (_virtual is { Tuning: VirtualTuning.Prefix } && seq / ix.CompressRatio > ix.BlockTopK)
        {
            throw new ArgumentException($"a prefix over block-sparse attention trains on sequences whose blocks fit the indexer's budget: " +
                $"at most {(ix.BlockTopK + 1) * ix.CompressRatio - 1} tokens, not {seq}");
        }
    }

    /// <summary>Rotary positions for a prefix run: each row's position in its sequence plus P.</summary>
    private IndexTensor ShiftedPositions(int batch, int seq, int from)
    {
        if (!_shiftedPositions.TryGetValue((batch, seq, from), out var t))
        {
            t = _b.Indices(Enumerable.Range(0, batch * seq).Select(i => from + i % seq).ToArray());
            _shiftedPositions[(batch, seq, from)] = t;
        }
        return t;
    }

    /// <summary>The rotary positions <see cref="SoftmaxAttention"/> turns by: shifted by P under a prefix.</summary>
    private IndexTensor AttentionPositions(int batch, int seq)
    {
        if (_virtual is not { Tuning: VirtualTuning.Prefix } v)
        {
            return Positions(batch, seq);
        }
        if (v.Tokens + seq > _maxSeq)
        {
            // The real rows turn by positions P..P+S-1, and the rotary table holds _maxSeq of them.
            throw new ArgumentException($"{v.Tokens} virtual tokens and a sequence of {seq} exceed the model's training length {_maxSeq}");
        }
        return ShiftedPositions(batch, seq, v.Tokens);
    }

    /// <summary>
    /// Under a prefix, the layer's keys and values with its P prefix rows before each sequence's S rows
    /// ([Batch·(P+S), kv dim] each) and the shape that reads them (P + S keys, the last S rows queries); otherwise
    /// what it was given.
    /// </summary>
    private (Var K, Var V, AttentionShape Shape) WithPrefix(Tape tape, AttentionOp a, Var k, Var v, AttentionShape shape)
    {
        if (_virtual is not { Tuning: VirtualTuning.Prefix } vt)
        {
            return (k, v, shape);
        }
        int layer = _attentionLayers![a];
        var (pk, pv) = vt.PrefixOf(layer) ?? throw new InvalidOperationException($"the prefix has nothing for layer {layer}");
        int b = shape.Batch, s = shape.Seq, p = vt.Tokens, n = p + s;
        if (n > _maxSeq)
        {
            // The real rows turn by positions P..P+S-1, and the rotary table holds _maxSeq of them.
            throw new ArgumentException($"{p} virtual tokens and a sequence of {s} exceed the model's training length {_maxSeq}");
        }
        var repeat = new int[b * p];
        var prefixRows = new int[b * p];
        var tokenRows = new int[b * s];
        for (int i = 0; i < b; i++)
        {
            for (int j = 0; j < p; j++)
            {
                repeat[i * p + j] = j;
                prefixRows[i * p + j] = i * n + j;
            }
            for (int t = 0; t < s; t++)
            {
                tokenRows[i * s + t] = i * n + p + t;
            }
        }
        var rep = tape.Own(_b.Indices(repeat));
        var pre = tape.Own(_b.Indices(prefixRows));
        var own = tape.Own(_b.Indices(tokenRows));
        var kFull = Ops.ScatterRows(tape, [(Ops.Rows(tape, pk.Var, rep), pre), (k, own)], b * n, k.Cols);
        var vFull = Ops.ScatterRows(tape, [(Ops.Rows(tape, pv.Var, rep), pre), (v, own)], b * n, v.Cols);
        return (kFull, vFull, shape with { Seq = n, Queries = s });
    }
}
