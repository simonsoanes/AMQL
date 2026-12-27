using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>A projection with its own short causal depthwise convolution
/// (<see cref="Conv"/> [channels, 1, kernel], the last tap on the current token).</summary>
public sealed class ConvProjection
{
    public required OperandRef Weight { get; init; }
    public required OperandRef Conv { get; init; }
}

/// <summary>
/// Delta-rule linear attention with a per-channel bounded decay (see
/// <see cref="ChannelDeltaSurface"/>). The write and read are
/// <see cref="DeltaStepsKernel.Recurrent"/> with one step and a log-decay per
/// key channel; this op is the projections, convolutions, decay value and
/// gated norm around it.
/// </summary>
public sealed class ChannelDeltaOp
{
    public required ConvProjection Q { get; init; }
    public required ConvProjection K { get; init; }
    public required ConvProjection V { get; init; }

    /// <summary>[rank, hidden] then [heads·key_dim, rank]: the decay's input.</summary>
    public required OperandRef DecayDown { get; init; }
    public required OperandRef DecayUp { get; init; }
    public required int DecayRank { get; init; }

    /// <summary>[heads·key_dim], added to the decay's input.</summary>
    public required OperandRef DecayBias { get; init; }

    /// <summary>[heads]: A, the decay input's log-scale per head.</summary>
    public required OperandRef DecayScale { get; init; }

    public required double DecayLowerBound { get; init; }

    /// <summary>[heads, hidden]: the write strength, through a sigmoid.</summary>
    public required OperandRef Beta { get; init; }

    /// <summary>[heads·value_dim, hidden]: the output gate, through a sigmoid.</summary>
    public required OperandRef Gate { get; init; }

    /// <summary>[value_dim]: the output norm's weight, per head.</summary>
    public required OperandRef NormWeight { get; init; }
    public required double NormEps { get; init; }

    public required OperandRef OutProj { get; init; }

    public required int Heads { get; init; }
    public required int KeyDim { get; init; }
    public required int ValueDim { get; init; }
    public required int ConvKernel { get; init; }
    public required int HiddenSize { get; init; }

    public int KeyWidth => Heads * KeyDim;
    public int ValueWidth => Heads * ValueDim;
}

/// <summary>A low-rank projection with a weighted RMS norm between its factors:
/// <c>Up · rmsnorm(Down · x)</c>, the norm over the first <see cref="Rank"/>
/// outputs of <see cref="Down"/> (which may have more rows: see
/// <see cref="LatentAttentionOp.KeyValue"/>).</summary>
public sealed class NormedFactors
{
    public required OperandRef Down { get; init; }
    public required OperandRef Norm { get; init; }
    public required OperandRef Up { get; init; }
    public required int Rank { get; init; }
}

/// <summary>Softmax attention with low-rank normed projections and a key part
/// shared by all heads (see <see cref="LatentAttentionSurface"/>).</summary>
public sealed class LatentAttentionOp
{
    public required NormedFactors Query { get; init; }

    /// <summary>Down is [rank + shared, hidden]: its last <see cref="SharedDim"/>
    /// outputs are the key part every head shares.</summary>
    public required NormedFactors KeyValue { get; init; }

    public required OperandRef OProj { get; init; }

    /// <summary>[heads·value_dim, hidden]; null without an output gate.</summary>
    public OperandRef? OutputGateProjection { get; init; }

    public required int Heads { get; init; }
    public required int ContentDim { get; init; }
    public required int SharedDim { get; init; }
    public required int ValueDim { get; init; }
    public required double FactorNormEps { get; init; }
    public required int HiddenSize { get; init; }

    public int KeyDim => ContentDim + SharedDim;
    public double ScoreScale => 1.0 / Math.Sqrt(KeyDim);
}

/// <summary>The projections around routed experts that work in a latent width:
/// <c>Up · rmsnorm(Σ_e w_e · expert_e(Down · x))</c>.</summary>
public sealed class LatentExpertsOp
{
    public required OperandRef Down { get; init; }
    public required NormOp Norm { get; init; }
    public required OperandRef Up { get; init; }
    public required int Size { get; init; }
}
