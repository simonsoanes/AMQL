using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>y = x · Wᵀ, W stored [<see cref="Rows"/>, <see cref="Cols"/>].
/// <see cref="RoundInput"/>: the weight is block-scaled and the container
/// states that such a product reads its input rounded
/// (<see cref="ActivationQuantSurface.ScaledProductInput"/>).</summary>
public sealed class ProductOp
{
    public required OperandRef Weight { get; init; }
    public required int Rows { get; init; }
    public required int Cols { get; init; }
    public bool RoundInput { get; init; }
}

/// <summary>One site of a doubly-stochastic stream residual
/// (<see cref="StreamMixSurface"/>): the projection its coefficients come
/// from, and the norm its sub-block reads through.</summary>
public sealed class MixSiteOp
{
    public required ProductOp Projection { get; init; }
    public required OperandRef Base { get; init; }
    public required OperandRef Scale { get; init; }
    public required OperandRef Norm { get; init; }
}

/// <summary>A layer that makes a compressed memory.</summary>
public sealed class MemoryMakeOp
{
    public required int Ratio { get; init; }
    public required ProductOp Values { get; init; }
    public ProductOp? Gates { get; init; }
    public required OperandRef Norm { get; init; }
    public required ProductOp Key { get; init; }
    public required OperandRef KeyNorm { get; init; }
}

/// <summary>A layer that selects memory entries.</summary>
public sealed class MemorySelectOp
{
    public required ProductOp Query { get; init; }
    public required ProductOp HeadWeights { get; init; }
    public bool MakesCandidates { get; init; }
    public bool UsesCandidates { get; init; }
}

/// <summary>Window-and-memory attention of one layer (<see cref="WindowMemorySurface"/>).</summary>
public sealed class WindowMemoryOp
{
    public required ProductOp QueryDown { get; init; }
    public required OperandRef QueryNorm { get; init; }
    public required ProductOp QueryUp { get; init; }
    public required ProductOp Latent { get; init; }
    public required OperandRef LatentNorm { get; init; }
    public required OperandRef Sink { get; init; }
    public required ProductOp OutputGroups { get; init; }
    public required ProductOp Output { get; init; }

    public MemoryMakeOp? Make { get; init; }
    public MemorySelectOp? Select { get; init; }
    public int? MemorySource { get; init; }
    public int? SelectionSource { get; init; }

    /// <summary>The rotary frequency of each trailing pair on this layer.</summary>
    public required float[] Frequencies { get; init; }
}

/// <summary>Routed experts with a clamped SwiGLU and one always-on expert.</summary>
public sealed class ClampedExpertsOp
{
    public required ProductOp Router { get; init; }
    public OperandRef? SelectionBias { get; init; }

    /// <summary>[experts, 2 · intermediate, hidden]: each expert's gate rows, then its up rows.</summary>
    public required PackedOperand GateUp { get; init; }

    /// <summary>[experts, hidden, intermediate].</summary>
    public required PackedOperand Down { get; init; }

    /// <summary>The experts' products read rounded inputs (<see cref="ProductOp.RoundInput"/>).</summary>
    public bool RoundInput { get; init; }

    public ProductOp? SharedGate { get; init; }
    public ProductOp? SharedUp { get; init; }
    public ProductOp? SharedDown { get; init; }

    public required int Experts { get; init; }
    public required int TopK { get; init; }
    public required int Intermediate { get; init; }
    public required float Limit { get; init; }
    public required float RouteScale { get; init; }
    public required ExpertRoutingPolicy Policy { get; init; }
}

/// <summary>What a stream-mixed stack's layers share.</summary>
public sealed class StreamMixStack
{
    public required int Streams { get; init; }
    public required int HiddenSize { get; init; }
    public required int Iterations { get; init; }
    public required float Eps { get; init; }
    public required double NormEps { get; init; }
    public required WindowMemorySurface Attention { get; init; }
    public BlockQuantSpec? ProductInput { get; init; }
    public List<StreamMixLayerOp> Layers { get; } = new();

    public int Width => Streams * HiddenSize;
}

/// <summary>One layer of a stream-mixed stack: an optional n-gram embedding,
/// then attention and routed experts, each between a read of the streams and
/// a write back into them.</summary>
public sealed class StreamMixLayerOp
{
    public required StreamMixStack Stack { get; init; }
    public required int Layer { get; init; }
    public required MixSiteOp MixerSite { get; init; }
    public required MixSiteOp FfnSite { get; init; }
    public required WindowMemoryOp Attention { get; init; }
    public required ClampedExpertsOp Ffn { get; init; }
    public NgramEmbeddingOp? Ngram { get; init; }
    public int Streams => Stack.Streams;
}
