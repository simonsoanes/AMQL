using System.Text.Json.Nodes;
using Amql.Vindex3;

namespace Amql.Hf.TokenizerBuild;

/// <summary>
/// What the estimates need of the model: hidden size, whether the head is tied, the weights other
/// than the embedding and head (and the share a token passes through when experts are routed), the
/// context length. Read from a container's system graph, or given.
/// </summary>
public sealed record TokenizerModelFacts(
    string? Container,
    int Hidden,
    bool Tied,
    long BodyParams,
    long ActiveBodyParams,
    long? ContextLength,
    int BytesPerParam = 4)
{
    /// <summary>1 for a tied head, 2 for an untied one: embedding rows per token.</summary>
    public int EmbeddingCopies => Tied ? 1 : 2;

    public JsonObject ToJson() => new()
    {
        ["container"] = Container,
        ["hidden"] = Hidden,
        ["tied"] = Tied,
        ["body_params"] = BodyParams,
        ["active_body_params"] = ActiveBodyParams,
        ["context_length"] = ContextLength,
        ["bytes_per_param"] = BytesPerParam,
    };

    /// <summary>From given numbers; with no body size, <c>12·layers·hidden²</c> (attention and a gated
    /// feed-forward of about 2.7× the width).</summary>
    public static TokenizerModelFacts FromNumbers(int hidden, long? bodyParams, int? layers, bool untied, long? context)
    {
        long body = bodyParams ?? (layers is { } l ? 12L * l * hidden * hidden
            : throw new TokenizerException("the model's body size is needed: --body-params, --layers, or a container"));
        return new TokenizerModelFacts(null, hidden, !untied, body, body, context);
    }

    /// <summary>Reads the primary text component of a container: its hidden size, tied head and
    /// context length from the graph, its body from the tensor shapes in the segment headers (every
    /// object of the component other than the embedding and the head), and for routed experts the
    /// active share from the graph's expert count and top-k.</summary>
    public static TokenizerModelFacts FromContainer(string dir)
    {
        using var container = Vindex3Container.Open(dir);
        var graph = container.Graph ?? throw new TokenizerException($"container '{dir}' has no system graph");
        var component = graph.Components.FirstOrDefault(c => c.Role == ComponentRole.PrimaryText)
                        ?? throw new TokenizerException($"container '{dir}' has no primary text component");
        var surface = component.Execution;
        bool tied = surface?.Head?.HeadReusesEmbedding ?? !graph.Objects.Any(o => o.Component == component.Id && o.Kind == ObjectKind.OutputHead);
        long body = 0, experts = 0;
        int bytesPerParam = 4;
        foreach (var obj in graph.Objects.Where(o => o.Component == component.Id))
        {
            var entry = container.Index.Representations.Values.FirstOrDefault(r => r.Object == obj.Id);
            if (entry is null)
            {
                continue;
            }
            long elements = 0;
            string? dtype = null;
            using (var segment = SegmentFile.Open(Path.Combine(dir, entry.Segment)))
            {
                foreach (var t in segment.Header.Tensors)
                {
                    elements += t.Shape.Aggregate(1L, (p, d) => p * d);
                    dtype ??= t.Dtype;
                }
            }
            switch (obj.Kind)
            {
                case ObjectKind.Embedding:
                    bytesPerParam = dtype?.ToUpperInvariant() switch
                    {
                        "BF16" or "F16" => 2,
                        "F64" => 8,
                        _ => 4,
                    };
                    break;
                case ObjectKind.OutputHead:
                    break;
                case ObjectKind.ExpertBank:
                    experts += elements;
                    body += elements;
                    break;
                default:
                    body += elements;
                    break;
            }
        }
        long active = body;
        if (surface?.Ffn?.Moe is { } moe && moe.Experts > 0)
        {
            if (experts == 0)
            {
                int moeLayers = component.NumLayers - (moe.DensePrefixLayers ?? 0);
                int matrices = surface.Ffn.FfnType == FfnType.Gated ? 3 : 2;
                experts = Math.Min(body, (long)moeLayers * moe.Experts * matrices * component.HiddenSize * moe.ExpertIntermediateSize);
            }
            active = body - (long)(experts * (1.0 - (double)moe.TopK / moe.Experts));
        }
        return new TokenizerModelFacts(Path.GetFullPath(dir), component.HiddenSize, tied, body, active, surface?.ContextLength, bytesPerParam);
    }
}

/// <summary>Where the sweet spot is and what bound it.</summary>
public sealed record SweetSpot(int Vocab, string BoundBy, double? Cost, bool Confirmed);

/// <summary>
/// The estimates of docs/tokenizer-generator.md, "The sweet spot": model size <c>P(V)</c>, work per
/// byte <c>C(V) = (N(V)/B)·(A_body + V·h)</c>, learnability (support), the embedding's share, and the
/// stopping rule. Fed one merge at a time; <see cref="Reevaluate"/> recomputes over the whole curve
/// after a setting changes.
/// </summary>
public sealed class TokenizerEstimator
{
    private readonly int _baseVocab;
    private readonly long _baseTokens;
    private readonly long _bytes;
    private int _bestCostVocab;
    private double _bestCost = double.PositiveInfinity;
    private int? _learnVocab;

    public TokenizerEstimator(TokenizerModelFacts? model, int baseVocab, long baseTokens, long bytes)
    {
        Model = model;
        _baseVocab = baseVocab;
        _baseTokens = baseTokens;
        _bytes = Math.Max(1, bytes);
        _bestCostVocab = baseVocab;
        if (model is not null)
        {
            _bestCost = Cost(baseVocab, baseTokens)!.Value;
        }
    }

    public TokenizerModelFacts? Model { get; }
    public long Support { get; set; } = 100;
    public double MaxEmbeddingShare { get; set; } = 0.30;
    public long? TrainTokens { get; set; }
    public double Epochs { get; set; } = 1;
    public int? Patience { get; set; }
    public int MaxVocab { get; set; } = 262144;

    public void Configure(TokenizerSpec spec)
    {
        Support = spec.EffectiveSupport;
        MaxEmbeddingShare = spec.MaxEmbeddingShare;
        TrainTokens = spec.TrainTokens;
        Epochs = spec.Epochs;
        Patience = spec.Patience;
        MaxVocab = spec.MaxVocab;
    }

    // ── the formulas ──

    public double? Cost(int vocab, long tokens) =>
        Model is { } m ? (double)tokens / _bytes * (m.ActiveBodyParams + (double)vocab * m.Hidden) : null;

    public double? CostRelative(int vocab, long tokens) =>
        Cost(vocab, tokens) is { } c && Cost(_baseVocab, _baseTokens) is { } c0 && c0 > 0 ? c / c0 : null;

    public long? EmbeddingParams(int vocab) => Model is { } m ? (long)vocab * m.Hidden * m.EmbeddingCopies : null;

    public long? Params(int vocab) => Model is { } m ? m.BodyParams + EmbeddingParams(vocab)!.Value : null;

    public double? EmbeddingShare(int vocab) => Params(vocab) is { } p && p > 0 ? (double)EmbeddingParams(vocab)!.Value / p : null;

    /// <summary>Training tokens at a size: the setting, or the corpus's tokens times the epochs.</summary>
    public double TrainTokensAt(long tokens) => TrainTokens ?? tokens * Epochs;

    /// <summary>A merge's count scaled to the training run: <c>count·T/N</c>.</summary>
    public double ScaledCount(long count, long tokens) => tokens > 0 ? count * TrainTokensAt(tokens) / tokens : 0;

    public bool SupportOk(long count, long tokens) => ScaledCount(count, tokens) >= Support;

    /// <summary>The largest size whose embedding share is within the limit.</summary>
    public int? ShareVocab => Model is { } m
        ? (int)Math.Min(int.MaxValue, Math.Floor(MaxEmbeddingShare * m.BodyParams / ((double)m.Hidden * m.EmbeddingCopies * (1 - MaxEmbeddingShare))))
        : null;

    /// <summary>The largest size before the first merge whose scaled count fell below the support.</summary>
    public int? LearnVocab => _learnVocab;

    public int BestCostVocab => _bestCostVocab;

    public double? BestCost => Model is null ? null : _bestCost;

    public int PatienceAt(int vocab) => Patience ?? Math.Max(256, (int)(0.02 * vocab));

    // ── the curve ──

    /// <summary>Takes the merge that made size <paramref name="vocab"/>.</summary>
    public void Observe(int vocab, long count, long tokens)
    {
        if (Model is not null && Cost(vocab, tokens) is { } c && c < _bestCost)
        {
            _bestCost = c;
            _bestCostVocab = vocab;
        }
        if (_learnVocab is null && !SupportOk(count, tokens))
        {
            _learnVocab = vocab - 1;
        }
    }

    /// <summary>Recomputes over every merge so far.</summary>
    public void Reevaluate(IReadOnlyList<BpeMerge> merges)
    {
        _bestCostVocab = _baseVocab;
        _bestCost = Model is null ? double.PositiveInfinity : Cost(_baseVocab, _baseTokens)!.Value;
        _learnVocab = null;
        for (int i = 0; i < merges.Count; i++)
        {
            Observe(_baseVocab + i + 1, merges[i].Count, merges[i].TokensAfter);
        }
    }

    /// <summary>
    /// The sweet spot so far: <c>min(argmin C, V_learn, V_share, max_vocab)</c> and which bound it.
    /// Confirmed when the generator may stop: past the cost's minimum by the patience, or at a bound
    /// with the minimum at or beyond it, or at <c>max_vocab</c>, or with no merge left.
    /// </summary>
    public SweetSpot Evaluate(int currentVocab, IReadOnlyList<BpeMerge> merges, bool exhausted)
    {
        var candidates = new List<(int Vocab, string By)> { (_bestCostVocab, "cost") };
        if (_learnVocab is { } learn) candidates.Add((Math.Max(_baseVocab, learn), "support"));
        if (ShareVocab is { } share) candidates.Add((Math.Max(_baseVocab, share), "share"));
        candidates.Add((MaxVocab, "max_vocab"));
        var best = candidates[0];
        foreach (var c in candidates.Skip(1))
        {
            if (c.Vocab <= best.Vocab)
            {
                best = c;
            }
        }
        int bound = candidates.Skip(1).Min(c => c.Vocab);
        bool pastMinimum = currentVocab - _bestCostVocab >= PatienceAt(_bestCostVocab);
        bool confirmed = exhausted || currentVocab >= MaxVocab || pastMinimum ||
                         (currentVocab >= bound && _bestCostVocab >= bound);
        int vocab = Math.Min(best.Vocab, currentVocab);
        long tokens = vocab == _baseVocab ? _baseTokens : merges[vocab - _baseVocab - 1].TokensAfter;
        return new SweetSpot(vocab, best.By, Cost(vocab, tokens), confirmed);
    }
}
