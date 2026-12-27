using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// One site of a multi-stream residual with static gates (see
/// <see cref="StreamResidualSurface"/>) over a residual of
/// <see cref="Streams"/> × <see cref="HiddenSize"/>:
/// <code>
/// read   = norm( Σ_s sigmoid(ReadLogit[s]) · x_s )
/// write  : x_s ← x_s · (1 − MaxForget · sigmoid(−RetentionLogit[s])) + out · 2 · sigmoid(WriteLogit[s])
/// </code>
/// A site that only reads (the final read, an expert read) has no write logit.
/// </summary>
public sealed class StreamSiteOp
{
    /// <summary>[streams].</summary>
    public required OperandRef ReadLogit { get; init; }

    /// <summary>The norm of the mixed read.</summary>
    public required NormOp Norm { get; init; }

    /// <summary>[streams]; null on a site that never writes.</summary>
    public OperandRef? WriteLogit { get; init; }

    /// <summary>[streams]; null keeps every stream whole on a write.</summary>
    public OperandRef? RetentionLogit { get; init; }

    public required int Streams { get; init; }
    public required int HiddenSize { get; init; }
    public double MaxForget { get; init; }

    public int Width => Streams * HiddenSize;
}

/// <summary>A layer under a multi-stream residual with static gates: the mixer
/// reads and writes through <see cref="Mixer"/>; the FFN (dense, or
/// <see cref="LatentExperts"/>) through <see cref="Ffn"/>, which is null on a
/// layer that is a mixer alone.</summary>
public sealed class StreamResidualLayerOp
{
    public required StreamSiteOp Mixer { get; init; }
    public StreamSiteOp? Ffn { get; init; }

    /// <summary>The read the layer's experts take from the streams as the layer
    /// receives them, before its mixer writes.</summary>
    public StreamSiteOp? ExpertRead { get; init; }

    public StreamLatentExpertsOp? LatentExperts { get; init; }
}

/// <summary>
/// Routed experts in a latent width (see <see cref="MoeSurface.LatentSize"/>):
/// <code>
/// scores  = sigmoid(Router · r)                       r: the layer's expert read
/// chosen  = top-k of scores (+ SelectionBias)         the bias chooses, it does not weigh
/// w_e     = scores[e] / (Σ_chosen scores + 1e-20) · RouteScale
/// routed  = LatentUp · rmsnorm( Σ_e w_e · Down_e · act(Up_e · (LatentDown · r)) )
/// out     = routed + Shared(x)                        x: the layer's FFN read
/// </code>
/// </summary>
public sealed class StreamLatentExpertsOp
{
    public required OperandRef Router { get; init; }
    public OperandRef? SelectionBias { get; init; }
    public required OperandRef LatentDown { get; init; }
    public required NormOp LatentNorm { get; init; }
    public required OperandRef LatentUp { get; init; }

    /// <summary>[experts, intermediate, latent] and [experts, latent, intermediate], as stored.</summary>
    public required PackedOperand Up { get; init; }
    public required PackedOperand Down { get; init; }

    /// <summary>The always-on expert at hidden width, when the layer has one.</summary>
    public DenseFfnOp? Shared { get; init; }

    public required int NumExperts { get; init; }
    public required int TopK { get; init; }
    public required int IntermediateSize { get; init; }
    public required int LatentSize { get; init; }
    public required int HiddenSize { get; init; }
    public required Activation Activation { get; init; }
    public double? ActivationClamp { get; init; }
    public required ExpertRoutingPolicy RoutingPolicy { get; init; }
    public double RouteScale { get; init; } = 1.0;
}

/// <summary>The token top-k indexer of one softmax layer (see
/// <see cref="TokenIndexerSurface"/>).</summary>
public sealed class TokenIndexerOp
{
    /// <summary>[Heads·HeadDim, hidden].</summary>
    public required OperandRef Q { get; init; }

    /// <summary>LayerNorm over hidden, applied to what <see cref="Q"/> reads.</summary>
    public required NormOp QInputNorm { get; init; }

    /// <summary>[HeadDim, hidden].</summary>
    public required OperandRef K { get; init; }

    /// <summary>LayerNorm over HeadDim, applied to the projected key.</summary>
    public required NormOp KNorm { get; init; }

    /// <summary>[Heads, hidden].</summary>
    public required OperandRef HeadWeights { get; init; }

    public required int Heads { get; init; }
    public required int HeadDim { get; init; }
    public required int TopK { get; init; }
    public required int HiddenSize { get; init; }
}
