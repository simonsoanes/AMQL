using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// A single-branch layer: <c>x + gate ⊙ branch(modulate(norm(x)))</c>, the
/// branch being the layer's one operator: softmax attention
/// (<see cref="LayerPlan.Attention"/>), the delta-steps mixer
/// (<see cref="DeltaSteps"/>) or a dense FFN (<see cref="LayerPlan.Ffn"/>).
/// Gate and modulation exist only under pass conditioning.
/// </summary>
public sealed class BranchLayerOp
{
    public required NormOp Norm { get; init; }
    public DeltaStepsOp? DeltaSteps { get; init; }
    public PassModulationOp? Modulation { get; init; }
}

/// <summary>The delta rule with several writes per token (see <c>DeltaStepsSurface</c>).</summary>
public sealed class DeltaStepsOp
{
    public required int Steps { get; init; }
    public required int KeyGroups { get; init; }
    public required int KeyDim { get; init; }
    public required int ValueHeads { get; init; }
    public required int ValueDim { get; init; }
    public required int ConvKernel { get; init; }
    public required int NormGroup { get; init; }
    public required double NormEps { get; init; }
    public required int HiddenSize { get; init; }

    public required OperandRef Gate { get; init; }
    public required OperandRef Value { get; init; }
    public required OperandRef Key { get; init; }
    public required OperandRef Query { get; init; }
    public required OperandRef Strength { get; init; }
    public required OperandRef Decay { get; init; }
    public required OperandRef Conv { get; init; }
    public required OperandRef DecayRate { get; init; }
    public required OperandRef DecayBias { get; init; }
    public required OperandRef OutNorm { get; init; }
    public required OperandRef Out { get; init; }

    public int ValueWidth => ValueHeads * ValueDim;
    public int KeyWidth => KeyGroups * KeyDim;

    /// <summary>Channels of the convolution: [v × steps | k × steps | q].</summary>
    public int ConvChannels => Steps * ValueWidth + Steps * KeyWidth + KeyWidth;
}

/// <summary>An affine head of the conditioning vector: <c>W·c + b</c>.</summary>
public sealed record ConditionHead(OperandRef Weight, OperandRef Bias, int Width);

/// <summary>A layer's pass conditioning (see <c>StateLoopSurface</c>).</summary>
public sealed class PassModulationOp
{
    public required ConditionHead Scale { get; init; }
    public required ConditionHead Shift { get; init; }
    public required ConditionHead Gate { get; init; }
    public ConditionHead? AdapterGate { get; init; }
    public OperandRef? AdapterDown { get; init; }
    public OperandRef? AdapterUp { get; init; }
    public int AdapterRank { get; init; }
}

/// <summary>A range of layers run several times on a carried state (see <c>StateLoopSurface</c>).</summary>
public sealed class StateLoopOp
{
    public required int Start { get; init; }
    public required int End { get; init; }
    public required int Passes { get; init; }
    public required int MaxPasses { get; init; }
    public required int Width { get; init; }
    public required int BudgetPasses { get; init; }
    public required int HiddenSize { get; init; }

    public required OperandRef ConditionerIn { get; init; }
    public required OperandRef ConditionerInBias { get; init; }
    public required OperandRef ConditionerOut { get; init; }
    public required OperandRef ConditionerOutBias { get; init; }

    public required NormOp EntryNorm { get; init; }
    public required ConditionHead EntryScale { get; init; }
    public required ConditionHead EntryShift { get; init; }
    public ConditionHead? EntryInputMix { get; init; }
    public required ConditionHead ExitGate { get; init; }

    public required OperandRef Update { get; init; }
    public required OperandRef UpdateBias { get; init; }
    public required OperandRef UpdateGain { get; init; }

    public StateLoopOp WithPasses(int passes) => new()
    {
        Start = Start, End = End, Passes = passes, MaxPasses = MaxPasses, Width = Width, BudgetPasses = BudgetPasses, HiddenSize = HiddenSize,
        ConditionerIn = ConditionerIn, ConditionerInBias = ConditionerInBias, ConditionerOut = ConditionerOut, ConditionerOutBias = ConditionerOutBias,
        EntryNorm = EntryNorm, EntryScale = EntryScale, EntryShift = EntryShift, EntryInputMix = EntryInputMix, ExitGate = ExitGate,
        Update = Update, UpdateBias = UpdateBias, UpdateGain = UpdateGain,
    };
}
