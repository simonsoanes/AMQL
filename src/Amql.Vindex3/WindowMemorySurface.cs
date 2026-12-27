using System.Text.Json.Serialization;

namespace Amql.Vindex3;

/// <summary>
/// A grid activations or cached rows are rounded to: <see cref="Block"/>
/// consecutive elements share one scale, each element is stored in
/// <see cref="Element"/> and the scale in <see cref="Scale"/>.
/// <list type="bullet">
///   <item><c>e4m3</c> elements, <c>pow2</c> scale: the scale is
///   <c>2^ceil(log2(max(amax, 1e-4) / 448))</c>.</item>
///   <item><c>e2m1</c> elements, <c>pow2</c> scale:
///   <c>2^ceil(log2(max(amax, 6·2^-126) / 6))</c>.</item>
///   <item><c>e2m1</c> elements, <c>e4m3</c> scale: <c>max(amax, 6·2^-9) / 6</c>
///   rounded to E4M3.</item>
/// </list>
/// A value is <c>round(clamp(x / scale)) · scale</c>: the rows are kept as f32
/// holding exactly the values the grid can.
/// </summary>
public sealed class BlockQuantSpec
{
    public required string Element { get; init; }
    public required string Scale { get; init; }
    public required int Block { get; init; }

    public static BlockQuantSpec Fp8Pow2(int block = 32) => new() { Element = "e4m3", Scale = "pow2", Block = block };
    public static BlockQuantSpec Fp4Pow2(int block = 32) => new() { Element = "e2m1", Scale = "pow2", Block = block };
    public static BlockQuantSpec Fp4E4m3(int block = 16) => new() { Element = "e2m1", Scale = "e4m3", Block = block };
}

/// <summary>
/// Activation quantisation the weights were trained under. With
/// <see cref="ScaledProductInput"/>, every product with a block-scaled weight
/// (FP8 or FP4 elements with a scale companion) reads its input rounded to
/// that grid; a product with a plain weight reads it as it is. A component
/// without this surface runs with full-precision activations.
/// </summary>
public sealed class ActivationQuantSurface
{
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public BlockQuantSpec? ScaledProductInput { get; init; }
}

/// <summary>
/// Doubly-stochastic stream mixing: the residual is <see cref="Streams"/>
/// copies of hidden width (the embedding repeated). Each sub-block (the mixer,
/// then the FFN) has a site that projects the streams to three sets of
/// coefficients, with <c>m = (P · flat(x)) · rsqrt(mean(flat(x)²) + NormEps)</c>
/// over the whole S·hidden row:
/// <code>
/// read[s]   = sigmoid(m[s] · scale[0] + base[s]) + Eps
/// write[s]  = 2 · sigmoid(m[S + s] · scale[1] + base[S + s])
/// mix[j, k] = softmax_k(m[2S + jS + k] · scale[2] + base[2S + jS + k]) + Eps,
///             then columns and (Iterations − 1) × (rows, columns) divided by their sum + Eps
/// </code>
/// The sub-block reads <c>norm(Σ_s r[s] · x_s)</c>, where r is the read the
/// <b>previous</b> site computed (stream 0 alone for the first site of the
/// stack), and the streams become <c>x'_k = write[k] · out + Σ_j mix[j, k] · x_j</c>.
/// The read of the last site feeds the final norm.
/// <para>Per layer (stack-relative, layer index first): <c>attn_mix.proj.weight</c>
/// [(2 + S)·S, S·hidden], <c>attn_mix.base</c> [(2 + S)·S], <c>attn_mix.scale</c>
/// [3], <c>attn_norm.weight</c> [hidden]; the FFN site is <c>ffn_mix.*</c> and
/// <c>ffn_norm.weight</c>.</para>
/// </summary>
public sealed class StreamMixSurface
{
    public required int Streams { get; init; }
    public required int Iterations { get; init; }
    public required double Eps { get; init; }

    /// <summary>The epsilon of the row statistic and of the sub-block norms.</summary>
    public required double NormEps { get; init; }
}

/// <summary>One layer of a <see cref="WindowMemorySurface"/>.</summary>
public sealed class WindowMemoryLayer
{
    /// <summary>The layer whose compressed memory this layer reads (itself when
    /// it makes one); null for a layer that attends over its window alone.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? MemorySource { get; init; }

    /// <summary>The layer whose selection of memory entries this layer uses
    /// (itself when it selects).</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? SelectionSource { get; init; }

    /// <summary>Tokens pooled into one memory entry by a layer that makes a
    /// memory (1: every token is an entry).</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? Ratio { get; init; }
}

/// <summary>Rotary frequencies stretched past a trained length (YaRN): pairs
/// whose wavelength fits <see cref="OriginalLength"/> keep their frequency,
/// those far beyond it are divided by <see cref="Factor"/>, with a linear ramp
/// between <see cref="BetaFast"/> and <see cref="BetaSlow"/> turns.</summary>
public sealed class RotaryStretch
{
    public required double Factor { get; init; }
    public required double BetaFast { get; init; }
    public required double BetaSlow { get; init; }
    public required long OriginalLength { get; init; }
}

/// <summary>
/// Window-and-memory attention, on the layers whose policy row says
/// <c>window_memory</c>. With x the layer's normalised input at position t:
/// <code>
/// qr   = rmsnorm(QDown · x)                              [QueryRank]
/// q_h  = (QUp · qr)[h]                                   [Heads × HeadDim]
/// kv   = rmsnorm(KV · x)                                 [HeadDim]: one latent, key and value of every head
/// ctx_h = Σ_j p_h(j) · kv(j),   p_h = softmax over { q_h · kv(j) · HeadDim^-½ } ∪ { sink_h }
/// out  = Out · (OutGroups ∘ ctx)                         OutGroups block-diagonal over OutputGroups groups of heads
/// </code>
/// The sink is a learned logit per head that takes probability and adds
/// nothing. The trailing <see cref="RotaryDim"/> elements of q_h and kv are
/// rotated by position (adjacent pairs), and ctx_h is rotated back by the
/// query's position before the output projection.
/// <para>j ranges over the last <see cref="Window"/> tokens (their latents
/// rounded to <see cref="WindowFormat"/>) and, on a layer with a
/// <see cref="WindowMemoryLayer.MemorySource"/>, over at most
/// <see cref="SelectTopK"/> entries of that layer's memory. A memory layer
/// pools every Ratio tokens into one entry,
/// <c>rmsnorm(Σ_i softmax_i(G · x_i) ⊙ (M · x_i))</c> per channel (Ratio 1:
/// <c>rmsnorm(M · x)</c>), rotated at the group's first position and rounded
/// to <see cref="MemoryFormat"/>; an entry is visible once its last token is
/// at or before the query. Each entry also has an index key
/// <c>rmsnorm(K · entry)</c> (before rotation and rounding of the entry;
/// rotated, rounded to <see cref="IndexFormat"/>).</para>
/// <para>A selecting layer scores the visible entries
/// <c>score(t, m) = Σ_h w_h(t) · relu(iq_h(t) · key(m))</c>, with
/// <c>iq = SelectQ · qr</c> (rotated, rounded to IndexFormat) and
/// <c>w = SelectW · x · SelectHeadDim^-½ · SelectHeads^-½</c>, and keeps the
/// best SelectTopK (ties to the earlier entry). The layer
/// <see cref="CandidateSource"/> also keeps, per query, the
/// <see cref="CandidateBlocks"/> best blocks of <see cref="CandidateBlockSize"/>
/// entries (a block scores as its best entry; the block holding the newest
/// visible entry is always kept); selecting layers after it choose inside
/// those blocks only.</para>
/// <para>Window-only layers rotate with <see cref="RotaryBase"/>; layers with
/// a memory with <see cref="MemoryRotaryBase"/> and
/// <see cref="MemoryRotaryStretch"/>.</para>
/// <para>Stack tensors, layer index first: <c>attn.q_down.weight</c>,
/// <c>attn.q_norm.weight</c>, <c>attn.q_up.weight</c>, <c>attn.kv.weight</c>,
/// <c>attn.kv_norm.weight</c>, <c>attn.sink</c> [Heads],
/// <c>attn.out_groups.weight</c> [Groups·OutputRank, Heads·HeadDim/Groups],
/// <c>attn.out.weight</c> [hidden, Groups·OutputRank]; a memory layer's
/// <c>attn.memory.kv.weight</c>, <c>attn.memory.gate.weight</c> (Ratio above
/// 1), <c>attn.memory.norm.weight</c>, <c>attn.memory.key.weight</c>
/// [SelectHeadDim, HeadDim], <c>attn.memory.key_norm.weight</c>; a selecting
/// layer's <c>attn.select.q.weight</c> [SelectHeads·SelectHeadDim, QueryRank]
/// and <c>attn.select.head_weights.weight</c> [SelectHeads, hidden].</para>
/// </summary>
public sealed class WindowMemorySurface
{
    public required int Heads { get; init; }
    public required int HeadDim { get; init; }
    public required int QueryRank { get; init; }
    public required int OutputGroups { get; init; }
    public required int OutputRank { get; init; }
    public required int RotaryDim { get; init; }
    public required int Window { get; init; }
    public required double NormEps { get; init; }

    public required double RotaryBase { get; init; }
    public required double MemoryRotaryBase { get; init; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public RotaryStretch? MemoryRotaryStretch { get; init; }

    public required List<WindowMemoryLayer> Layers { get; init; }

    public int SelectHeads { get; init; }
    public int SelectHeadDim { get; init; }
    public int SelectTopK { get; init; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? CandidateSource { get; init; }
    public int CandidateBlocks { get; init; }
    public int CandidateBlockSize { get; init; }

    /// <summary>The grid a window latent is rounded to after rotation; null keeps f32.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public BlockQuantSpec? WindowFormat { get; init; }

    /// <summary>The grid a memory entry is rounded to after rotation.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public BlockQuantSpec? MemoryFormat { get; init; }

    /// <summary>The grid index keys and index queries are rounded to.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public BlockQuantSpec? IndexFormat { get; init; }
}
