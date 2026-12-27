using System.Text.Json.Serialization;

namespace Amql.Vindex3;

/// <summary>
/// Delta-rule linear attention whose state decays per key channel, on the
/// layers whose policy row says <c>linear_attention</c>. With x the layer's
/// normalised input and one state <c>S</c> [key_dim, value_dim] per head:
/// <code>
/// q, k, v = silu(conv(Wq·x)), silu(conv(Wk·x)), silu(conv(Wv·x))   causal depthwise, <see cref="ConvKernel"/> taps
/// g[h,c]  = <see cref="DecayLowerBound"/> · sigmoid(exp(A[h]) · ((Fb·Fa·x)[h,c] + bias[h,c]))   the log-decay, in [lower, 0)
/// S[c,:] ← exp(g[h,c]) · S[c,:];   S ← S + k ⊗ (sigmoid(B·x)[h] · (v − Sᵀk));   o = Sᵀq · key_dim^-½
/// out     = Wo · (rmsnorm(o) · w · sigmoid(G·x))
/// </code>
/// q and k are L2-normalised per head (eps 1e-6); the norm is per head over
/// the value dim with the stack's pre-norm epsilon. Position-free.
/// <para>Layer roles (<see cref="LatentRoles"/>): <c>delta_q</c>, <c>delta_k</c>,
/// <c>delta_v</c> [heads·dim, hidden] each with a part <c>conv</c>
/// [heads·dim, 1, kernel] (the last tap on the current token);
/// <c>delta_decay</c> parts <c>down</c> [rank, hidden], <c>up</c>
/// [heads·key_dim, rank], <c>bias</c> [heads·key_dim] and <c>scale</c> [heads]
/// (A); <c>delta_beta</c> [heads, hidden]; <c>delta_gate</c>
/// [heads·value_dim, hidden]; <c>delta_norm</c> [value_dim]; <c>delta_out</c>
/// [hidden, heads·value_dim].</para>
/// </summary>
public sealed class ChannelDeltaSurface
{
    public required int Heads { get; init; }
    public required int KeyDim { get; init; }
    public required int ValueDim { get; init; }
    public required int ConvKernel { get; init; }

    /// <summary>The most a channel's log-decay can be (negative): the decay is
    /// never below <c>exp(lower)</c> a token.</summary>
    public required double DecayLowerBound { get; init; }
}

/// <summary>
/// Softmax attention whose projections are low-rank with a norm between the
/// factors, and whose keys carry a part shared by every head, on the layers
/// whose policy row says <c>mla</c>. With x the layer's normalised input:
/// <code>
/// q_h = (QB · rmsnorm(QA·x))[h]                       [content + shared]
/// c   = KvA·x                                         [kv_rank + shared]
/// (kc_h, v_h) = (KvB · rmsnorm(c[:kv_rank]))[h]       [content], [value]
/// k_h = kc_h ++ c[kv_rank:]                           the same tail for every head
/// ctx_h = Σ_j softmax_j(q_h·k_h(j) · (content + shared)^-½) v_h(j)      causal
/// out = Wo · (ctx ⊙ sigmoid(G·x))                     (the gate when <see cref="OutputGate"/>)
/// </code>
/// The factor norms have weights and the epsilon <see cref="FactorNormEps"/>.
/// No position encoding is applied to the shared part here (the layers'
/// position policy must be <c>none</c>).
/// <para>Layer roles (<see cref="LatentRoles"/>): <c>latent_q</c> parts
/// <c>down</c> [q_rank, hidden], <c>norm</c> [q_rank], <c>up</c>
/// [heads·(content + shared), q_rank]; <c>latent_kv</c> parts <c>down</c>
/// [kv_rank + shared, hidden], <c>norm</c> [kv_rank], <c>up</c>
/// [heads·(content + value), kv_rank]; the existing <c>out_gate_proj</c>
/// [heads·value, hidden] and <c>o</c> [hidden, heads·value].</para>
/// </summary>
public sealed class LatentAttentionSurface
{
    public required int Heads { get; init; }
    public required int QueryRank { get; init; }
    public required int KeyValueRank { get; init; }

    /// <summary>Width of a head's own key part.</summary>
    public required int ContentDim { get; init; }

    /// <summary>Width of the key part every head shares.</summary>
    public required int SharedDim { get; init; }

    public required int ValueDim { get; init; }
    public required double FactorNormEps { get; init; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public bool OutputGate { get; init; }
}

/// <summary>Layer roles of <see cref="ChannelDeltaSurface"/> and
/// <see cref="LatentAttentionSurface"/>.</summary>
public static class LatentRoles
{
    public const string DeltaQ = "delta_q";
    public const string DeltaK = "delta_k";
    public const string DeltaV = "delta_v";
    public const string DeltaDecay = "delta_decay";
    public const string DeltaBeta = "delta_beta";
    public const string DeltaGate = "delta_gate";
    public const string DeltaNorm = "delta_norm";
    public const string DeltaOut = "delta_out";

    public const string LatentQ = "latent_q";
    public const string LatentKv = "latent_kv";

    /// <summary>The projections around packed experts that work in a latent
    /// width (<c>MoeSurface.LatentSize</c> with <c>PackedExperts</c>): parts
    /// <c>down</c> [latent, hidden], <c>norm</c> [latent], <c>up</c> [hidden, latent].</summary>
    public const string ExpertLatent = "expert_latent";
}
