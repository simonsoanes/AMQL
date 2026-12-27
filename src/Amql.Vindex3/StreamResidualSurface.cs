using System.Text.Json.Serialization;

namespace Amql.Vindex3;

/// <summary>
/// A multi-stream residual with static gates: the residual is
/// <see cref="Streams"/> parallel streams of hidden width, and each site that
/// reads or writes it carries one learned scalar per stream.
/// <code>
/// read   = norm( Σ_s sigmoid(read_logit[s]) · x_s )
/// write  : x_s ← x_s · (1 − MaxForget · sigmoid(−retention_logit[s])) + out · 2 · sigmoid(write_logit[s])
/// </code>
/// The embedding is repeated into every stream; a final read (the final-norm
/// object's <c>streams.read_logit</c>, then its norm) narrows the streams to
/// the hidden state the head reads. A site without a retention logit keeps
/// every stream whole.
/// <para>Per layer (stack-relative, layer index first): the mixer site is
/// <c>mixer_streams.read_logit</c>, <c>.write_logit</c>, <c>.retention_logit</c>
/// [streams] and <c>mixer_streams.norm.weight</c> [hidden]; the FFN site is
/// <c>ffn_streams.*</c> the same way. A layer in <see cref="MixerOnlyLayers"/>
/// has no FFN and no FFN site.</para>
/// <para>Where a layer's experts read a state of their own
/// (<see cref="MoeSurface.LatentSize"/>), that state is a third read,
/// <c>expert_streams.read_logit</c> and <c>expert_streams.norm.weight</c>,
/// taken from the streams as the layer receives them — before its mixer
/// writes.</para>
/// </summary>
public sealed class StreamResidualSurface
{
    public required int Streams { get; init; }

    /// <summary>The most a write can take off a stream (the retention factor
    /// is <c>1 − MaxForget · sigmoid(−retention_logit)</c>).</summary>
    public double MaxForget { get; init; }

    /// <summary>Layers that are a mixer alone (0-based); every other layer
    /// must carry an FFN.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<int>? MixerOnlyLayers { get; init; }
}

/// <summary>
/// Token top-k attention: a softmax layer that carries an indexer attends only
/// to the <see cref="TopK"/> visible tokens its indexer scores highest; with no
/// more than that visible, the attention is exactly dense.
/// <code>
/// q_h(t)  = Q · layernorm_q(x_t)            [Heads × HeadDim]
/// k(s)    = layernorm_k(K · x_s)            [HeadDim]
/// w_h(t)  = W · x_t · HeadDim^-½ · Heads^-½ [Heads]
/// score(t, s) = Σ_h w_h(t) · relu(q_h(t) · k(s))
/// </code>
/// Ties keep the earlier token. Which layers carry one is the stack's own
/// tensors (stack-relative, layer index first): <c>attn.indexer.q.weight</c>
/// [Heads·HeadDim, hidden], <c>attn.indexer.q_in_norm.weight</c>/<c>.bias</c>
/// [hidden], <c>attn.indexer.k.weight</c> [HeadDim, hidden],
/// <c>attn.indexer.k_norm.weight</c>/<c>.bias</c> [HeadDim] and
/// <c>attn.indexer.head_weights.weight</c> [Heads, hidden]. A softmax layer
/// without them is dense.
/// </summary>
public sealed class TokenIndexerSurface
{
    public required int Heads { get; init; }
    public required int HeadDim { get; init; }
    public required int TopK { get; init; }

    /// <summary>The two LayerNorms' epsilon.</summary>
    public required double Eps { get; init; }
}
