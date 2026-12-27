using System.Text.Json.Serialization;

namespace Amql.Vindex3;

/// <summary>
/// Layer roles of a stack whose layers are single branches (one pre-norm, then a
/// mixer alone or an FFN alone) and of the operators below. Like every role,
/// each is a key of the layer role map (<see cref="LayerRoleMap"/>), written by
/// the importer that knows the checkpoint's spellings.
/// </summary>
public static class BranchRoles
{
    // The delta-steps mixer (see DeltaStepsSurface): its six input projections,
    // the convolution, the decay parameters, the output norm and projection.
    public const string DeltaGate = "delta_gate";
    public const string DeltaValue = "delta_value";
    public const string DeltaKey = "delta_key";
    public const string DeltaQuery = "delta_query";
    public const string DeltaStrength = "delta_strength";
    public const string DeltaDecay = "delta_decay";
    public const string DeltaConv = "delta_conv";
    public const string DeltaDecayRate = "delta_decay_rate";
    public const string DeltaDecayBias = "delta_decay_bias";
    public const string DeltaOutNorm = "delta_out_norm";
    public const string DeltaOut = "delta_out";

    // Pass conditioning of a layer (see StateLoopSurface): heads of the
    // conditioning vector (parts weight and bias) and the low-rank adapter.
    public const string PassScale = "pass_scale";
    public const string PassShift = "pass_shift";
    public const string PassGate = "pass_gate";
    public const string PassAdapterGate = "pass_adapter_gate";
    public const string PassAdapterDown = "pass_adapter_down";
    public const string PassAdapterUp = "pass_adapter_up";
}

/// <summary>
/// The delta rule with several writes per token (layers whose policy row says
/// <see cref="LayerOperators.DeltaSteps"/>). From the layer's normalised input x:
/// <code>
/// z = Gate·x   [value_heads·value_dim]          v = Value·x  [steps·value_heads·value_dim]
/// k = Key·x    [steps·key_groups·key_dim]       q = Query·x  [key_groups·key_dim]
/// b = Strength·x [steps·value_heads]            a = Decay·x  [value_heads]
/// c = silu(causal depthwise conv of [v | k | q])   (kernel <see cref="ConvKernel"/>, the last tap on the current token)
/// per value head h, key group h / (value_heads / key_groups), state S [key_dim, value_dim]:
///   S ← exp(−exp(rate_h) · softplus(a_h + bias_h)) · S
///   for each step s:  S ← S + k̂_s ⊗ (sigmoid(b_s,h) · (v_s,h − Sᵀ k̂_s))      k̂, q̂ L2-normalised (eps 1e-6)
///   o_h = Sᵀ q̂ · key_dim^-½
/// y = Out · (rms over groups of <see cref="NormGroup"/> channels of (o · silu(z))) · norm weight
/// </code>
/// v, k and b hold their steps one after another (step-major). Position-free.
/// One step with <see cref="KeyGroups"/> = <see cref="ValueHeads"/> is the
/// recurrence of the one-write operator (its output norm differs: that one
/// normalises, then gates).
/// </summary>
public sealed class DeltaStepsSurface
{
    public required int Steps { get; init; }
    public required int KeyGroups { get; init; }
    public required int KeyDim { get; init; }
    public required int ValueHeads { get; init; }
    public required int ValueDim { get; init; }
    public required int ConvKernel { get; init; }

    /// <summary>Channels the output norm normalises together.</summary>
    public required int NormGroup { get; init; }

    /// <summary>The output norm's epsilon.</summary>
    public required double NormEps { get; init; }
}

/// <summary>
/// Layers <c>[Start, End)</c> run <see cref="Passes"/> times on a latent state
/// they carry between passes (each pass with its own cache slots, weights
/// shared). With h the output of layer <c>Start − 1</c> and K the passes:
/// <code>
/// state = h
/// for t in 0 … K−1:
///   x_in = state + h
///   x    = x_in                                                   (t = 0)
///        = (1 + Scale·c) ⊙ rms(x_in)·w + Shift·c (+ (InputMix·c) ⊙ h)   (t > 0)
///   x    = the loop's layers applied to x
///   new  = state + sigmoid(Update·x_in + b) ⊙ softplus(gain) ⊙ (x − state)
///   state = state + ([t = 0] + ExitGate·c) ⊙ (new − state)
/// the layers from End on read state
/// </code>
/// c is pass t's conditioning vector (below); every head here is affine
/// (weight and bias). A layer that carries pass-conditioning roles
/// (<see cref="BranchRoles.PassScale"/> …) is modulated by the same vector: its
/// pre-norm output n becomes <c>y = (1 + S·c) ⊙ n + B·c</c>, then
/// <c>y + Up·((A·c) ⊙ Down·y)</c> when it has the adapter, and its branch output
/// is multiplied by <c>1 + G·c</c> before the residual add. The loop's layers
/// use pass t's vector; layers after the loop use the last one.
/// <para>
/// The vector: <c>c(t, K) = L2·silu(L1·[e(p); e(u)] + b1) + b2</c> with progress
/// <c>p = (t + 1) / K</c>, budget <c>u = min(K, BudgetPasses) / BudgetPasses</c>
/// and <c>e(x) = [cos(100·x·f); sin(100·x·f)]</c>,
/// <c>f_i = 100^(−i / (Width/2))</c>, i &lt; Width/2. It depends on the weights
/// and K only, so a runtime computes it once per K.
/// </para>
/// <para>All tensors named here are in <see cref="Object"/>; a name is a stem
/// with <c>.weight</c> (and <c>.bias</c> for the heads), except
/// <see cref="EntryNorm"/> and <see cref="UpdateGain"/>, which are whole names.</para>
/// </summary>
public sealed class StateLoopSurface
{
    public required int Start { get; init; }
    public required int End { get; init; }

    /// <summary>Passes when nothing asks for another count.</summary>
    public required int Passes { get; init; }

    /// <summary>The most passes the model was trained to run.</summary>
    public required int MaxPasses { get; init; }

    /// <summary>The object that holds the loop's own tensors.</summary>
    public required string Object { get; init; }

    /// <summary>Width of the conditioning vector (even).</summary>
    public required int Width { get; init; }

    /// <summary>What the pass budget is measured against.</summary>
    public required int BudgetPasses { get; init; }

    /// <summary>The conditioner's two linear layers, L1 [Width, 2·Width] and L2 [Width, Width].</summary>
    public required string ConditionerIn { get; init; }
    public required string ConditionerOut { get; init; }

    /// <summary>The re-entry norm's weight [hidden] and its epsilon.</summary>
    public required string EntryNorm { get; init; }
    public required double EntryNormEps { get; init; }

    public required string EntryScale { get; init; }
    public required string EntryShift { get; init; }

    /// <summary>Null: a re-entry does not mix the loop's input back in.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? EntryInputMix { get; init; }

    public required string ExitGate { get; init; }

    /// <summary>The state update's projection [hidden, hidden] with bias, and its gain [hidden].</summary>
    public required string Update { get; init; }
    public required string UpdateGain { get; init; }

    /// <summary>Rank of the layers' conditioned adapter; 0 for none.</summary>
    public int AdapterRank { get; init; }
}
