using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// Binds the layers of a stack that declares delta-rule linear attention with
/// a per-channel decay (<see cref="ChannelDeltaSurface"/>) or softmax attention
/// with low-rank normed projections (<see cref="LatentAttentionSurface"/>):
/// the mixer by the layer's operator, a softcapped-GLU dense FFN or packed
/// experts (in a latent width, with a shared expert, when the surface says so),
/// and the options of a block residual's depth mix. Everything is read from the
/// surface and the role map; no family is named.
/// </summary>
public static partial class Planner
{
    private static bool HasLatentLayers(ExecutionSurface surface) =>
        surface.ChannelDelta is not null || surface.LatentAttention is not null;

    private static LayerPlan BuildLatentLayer(OperandStore store, string stackId, int layer, AttentionLayerPolicy policy,
        ExecutionSurface surface, FfnSurface ffnSurface, NormSurface normSurface, LayerRoleMap roles, int hidden)
    {
        ChannelDeltaOp? delta = null;
        LatentAttentionOp? latent = null;
        if (policy.Operator == LayerOperators.LinearAttention && surface.ChannelDelta is { } deltaSurface)
        {
            delta = BindChannelDelta(store, stackId, layer, deltaSurface, normSurface, roles, hidden);
        }
        else if (policy.Operator == LayerOperators.Mla && surface.LatentAttention is { } latentSurface)
        {
            if (policy.Position is not PositionNone)
            {
                throw new UnsupportedOperatorException(
                    $"layer {layer}: latent attention with position policy {policy.Position.GetType().Name} has no managed implementation " +
                    "(the shared key part is used unrotated)");
            }
            latent = BindLatentAttention(store, stackId, layer, latentSurface, roles, hidden);
        }
        else
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: operator '{policy.Operator}' in a stack of channel-delta and latent-attention layers has no managed implementation");
        }
        if (normSurface.Pre.Kind != NormType.RmsNorm || (normSurface.PreFfn ?? normSurface.Post!).Kind != NormType.RmsNorm)
        {
            throw new UnsupportedOperatorException($"layer {layer}: these mixers are implemented behind RMS norms only");
        }
        var preAttention = BindRoleNorm(store, stackId, layer, roles, TensorRoles.AttnIn, normSurface.Pre, hidden)
            ?? throw new ContainerException($"operand closure: layer {layer}: no attention input norm");
        var preFfn = BindRoleNorm(store, stackId, layer, roles, TensorRoles.FfnIn, normSurface.PreFfn ?? normSurface.Post!, hidden)
            ?? throw new ContainerException($"operand closure: layer {layer}: no FFN input norm");
        if (ffnSurface.GatePolicy is not ExpertGateSoftcappedGlu)
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: expert gate policy '{ffnSurface.GatePolicy.GetType().Name}' behind these mixers has no managed implementation");
        }
        var ffn = ffnSurface.Moe is { PackedExperts: true } moe ? BindLatentExperts(store, stackId, layer, ffnSurface, moe, normSurface, roles, hidden) : null;
        if (ffn is null)
        {
            var dense = BuildDenseFfn(store, stackId, layer, ffnSurface, roles, hidden)
                ?? throw new ContainerException($"operand closure: layer {layer}: neither routed experts nor a dense FFN");
            if (dense.Gate is null || dense.GateBias is not null || dense.UpBias is not null || dense.DownBias is not null)
            {
                throw new UnsupportedOperatorException($"layer {layer}: a softcapped GLU needs a gate projection and no biases");
            }
            CheckShape(store, dense.Gate, layer, "dense gate", ffnSurface.IntermediateSize, hidden);
            CheckShape(store, dense.Up, layer, "dense up", ffnSurface.IntermediateSize, hidden);
            CheckShape(store, dense.Down, layer, "dense down", hidden, ffnSurface.IntermediateSize);
            ffn = new LayerFfn { Dense = SoftcappedDense(dense, ffnSurface.GatePolicy) };
        }
        return new LayerPlan
        {
            ChannelDelta = delta,
            LatentAttention = latent,
            PreAttentionNorm = preAttention,
            PreFfnNorm = preFfn,
            Ffn = ffn,
        };
    }

    private static DenseFfnOp SoftcappedDense(DenseFfnOp dense, ExpertGatePolicy policy) => new()
    {
        Gate = dense.Gate,
        Up = dense.Up,
        Down = dense.Down,
        Activation = dense.Activation,
        IntermediateSize = dense.IntermediateSize,
        HiddenSize = dense.HiddenSize,
        GatePolicy = policy,
    };

    private static ChannelDeltaOp BindChannelDelta(OperandStore store, string stackId, int layer, ChannelDeltaSurface s,
        NormSurface normSurface, LayerRoleMap roles, int hidden)
    {
        if (s.Heads < 1 || s.KeyDim < 1 || s.ValueDim < 1 || s.ConvKernel < 1 || !(s.DecayLowerBound < 0))
        {
            throw new ContainerException(
                $"channel delta: {s.Heads} heads of key {s.KeyDim} and value {s.ValueDim}, a conv of {s.ConvKernel} and a decay bound of {s.DecayLowerBound}");
        }
        long keyWidth = (long)s.Heads * s.KeyDim, valueWidth = (long)s.Heads * s.ValueDim;
        OperandRef Part(string role, string part, string what, params long[] shape)
        {
            var op = RoleOperand(store, stackId, layer, roles, role, part)
                     ?? throw new ContainerException($"operand closure: layer {layer}: channel delta implies '{role}.{part}' ({what}), and the layer has none");
            CheckShape(store, op, layer, what, shape);
            return op;
        }
        ConvProjection Conv(string role, long width) => new()
        {
            Weight = Part(role, "weight", $"{role} projection", width, hidden),
            Conv = Part(role, "conv", $"{role} convolution", width, 1, s.ConvKernel),
        };
        var down = RoleOperand(store, stackId, layer, roles, LatentRoles.DeltaDecay, "down")
                   ?? throw new ContainerException($"operand closure: layer {layer}: channel delta implies '{LatentRoles.DeltaDecay}.down', and the layer has none");
        if (store.ShapeOf(down.ObjectId, down.TensorName) is not [var rank, var cols] || cols != hidden || rank < 1)
        {
            throw new ContainerException($"layer {layer}: '{down.TensorName}' is not [rank, {hidden}]");
        }
        return new ChannelDeltaOp
        {
            Q = Conv(LatentRoles.DeltaQ, keyWidth),
            K = Conv(LatentRoles.DeltaK, keyWidth),
            V = Conv(LatentRoles.DeltaV, valueWidth),
            DecayDown = down,
            DecayRank = checked((int)rank),
            DecayUp = Part(LatentRoles.DeltaDecay, "up", "decay up", keyWidth, rank),
            DecayBias = Part(LatentRoles.DeltaDecay, "bias", "decay bias", keyWidth),
            // One log-scale per head. Any other shape is refused here rather than read some way.
            DecayScale = Part(LatentRoles.DeltaDecay, "scale", "decay scale (one per head)", s.Heads),
            DecayLowerBound = s.DecayLowerBound,
            Beta = Part(LatentRoles.DeltaBeta, "weight", "write strength", s.Heads, hidden),
            Gate = Part(LatentRoles.DeltaGate, "weight", "output gate", valueWidth, hidden),
            NormWeight = Part(LatentRoles.DeltaNorm, "weight", "output norm", s.ValueDim),
            NormEps = normSurface.Pre.Eps,
            OutProj = Part(LatentRoles.DeltaOut, "weight", "output projection", hidden, valueWidth),
            Heads = s.Heads,
            KeyDim = s.KeyDim,
            ValueDim = s.ValueDim,
            ConvKernel = s.ConvKernel,
            HiddenSize = hidden,
        };
    }

    private static LatentAttentionOp BindLatentAttention(OperandStore store, string stackId, int layer, LatentAttentionSurface s,
        LayerRoleMap roles, int hidden)
    {
        if (s.Heads < 1 || s.QueryRank < 1 || s.KeyValueRank < 1 || s.ContentDim < 0 || s.SharedDim < 0 ||
            s.ContentDim + s.SharedDim < 1 || s.ValueDim < 1)
        {
            throw new ContainerException(
                $"latent attention: {s.Heads} heads, ranks {s.QueryRank}/{s.KeyValueRank}, key {s.ContentDim}+{s.SharedDim}, value {s.ValueDim}");
        }
        OperandRef Part(string role, string part, string what, params long[] shape)
        {
            var op = RoleOperand(store, stackId, layer, roles, role, part)
                     ?? throw new ContainerException($"operand closure: layer {layer}: latent attention implies '{role}.{part}' ({what}), and the layer has none");
            CheckShape(store, op, layer, what, shape);
            return op;
        }
        long valueWidth = (long)s.Heads * s.ValueDim;
        return new LatentAttentionOp
        {
            Query = new NormedFactors
            {
                Down = Part(LatentRoles.LatentQ, "down", "query down", s.QueryRank, hidden),
                Norm = Part(LatentRoles.LatentQ, "norm", "query factor norm", s.QueryRank),
                Up = Part(LatentRoles.LatentQ, "up", "query up", (long)s.Heads * (s.ContentDim + s.SharedDim), s.QueryRank),
                Rank = s.QueryRank,
            },
            KeyValue = new NormedFactors
            {
                Down = Part(LatentRoles.LatentKv, "down", "key-value down", s.KeyValueRank + s.SharedDim, hidden),
                Norm = Part(LatentRoles.LatentKv, "norm", "key-value factor norm", s.KeyValueRank),
                Up = Part(LatentRoles.LatentKv, "up", "key-value up", (long)s.Heads * (s.ContentDim + s.ValueDim), s.KeyValueRank),
                Rank = s.KeyValueRank,
            },
            OProj = Part(TensorRoles.O, "weight", "output projection", hidden, valueWidth),
            OutputGateProjection = s.OutputGate ? Part(TensorRoles.OutGateProj, "weight", "output gate", valueWidth, hidden) : null,
            Heads = s.Heads,
            ContentDim = s.ContentDim,
            SharedDim = s.SharedDim,
            ValueDim = s.ValueDim,
            FactorNormEps = s.FactorNormEps,
            HiddenSize = hidden,
        };
    }

    /// <summary>Packed experts with a softcapped GLU, in the hidden width or a
    /// latent one, with the shared expert when the layer carries it. Null when
    /// the layer has no router (a dense layer of the same stack).</summary>
    private static LayerFfn? BindLatentExperts(OperandStore store, string stackId, int layer, FfnSurface ffn, MoeSurface moe,
        NormSurface normSurface, LayerRoleMap roles, int hidden)
    {
        var router = RoleOperand(store, stackId, layer, roles, TensorRoles.Router);
        var gateUp = RoleOperand(store, stackId, layer, roles, TensorRoles.PackedGateUp);
        var down = RoleOperand(store, stackId, layer, roles, TensorRoles.PackedDown);
        if (router is null && gateUp is null && down is null)
        {
            return null;
        }
        if (router is null || gateUp is null || down is null)
        {
            throw new ContainerException(
                $"operand closure: layer {layer}: packed experts need a router and both projections (router {router is not null}, " +
                $"gate-up {gateUp is not null}, down {down is not null})");
        }
        if (moe.GateUpLayout is not GateUpLayouts.InterleavedRows)
        {
            throw new UnsupportedOperatorException($"layer {layer}: packed experts with gate-up layout '{moe.GateUpLayout}' have no managed implementation");
        }
        if (moe.RoutingPolicy != ExpertRoutingPolicy.SigmoidNormalisedOverSelected)
        {
            throw new UnsupportedOperatorException($"layer {layer}: packed experts routed by {moe.RoutingPolicy} have no managed implementation");
        }
        int width = moe.LatentSize ?? hidden;
        CheckShape(store, router, layer, "router", moe.Experts, hidden);
        CheckShape(store, gateUp, layer, "packed gate-up", moe.Experts, 2L * moe.ExpertIntermediateSize, width);
        CheckShape(store, down, layer, "packed down", moe.Experts, width, moe.ExpertIntermediateSize);
        var bias = RoleOperand(store, stackId, layer, roles, TensorRoles.Router, "bias");
        if (moe.SelectionBias && bias is null)
        {
            throw new ContainerException($"operand closure: layer {layer}: a selection bias is declared but the router has none");
        }
        LatentExpertsOp? latent = null;
        if (moe.LatentSize is not null)
        {
            OperandRef Part(string part, params long[] shape)
            {
                var op = RoleOperand(store, stackId, layer, roles, LatentRoles.ExpertLatent, part)
                         ?? throw new ContainerException($"operand closure: layer {layer}: experts in a latent width imply '{LatentRoles.ExpertLatent}.{part}'");
                CheckShape(store, op, layer, $"expert latent {part}", shape);
                return op;
            }
            latent = new LatentExpertsOp
            {
                Down = Part("down", width, hidden),
                Norm = NormOp.From(Part("norm", width), normSurface.PreFfn ?? normSurface.Post!, width),
                Up = Part("up", hidden, width),
                Size = width,
            };
        }
        DenseFfnOp? shared = null;
        var sharedGate = RoleOperand(store, stackId, layer, roles, TensorRoles.SharedGate);
        var sharedUp = RoleOperand(store, stackId, layer, roles, TensorRoles.SharedUp);
        var sharedDown = RoleOperand(store, stackId, layer, roles, TensorRoles.SharedDown);
        if (sharedGate is not null || sharedUp is not null || sharedDown is not null)
        {
            if (sharedGate is null || sharedUp is null || sharedDown is null)
            {
                throw new ContainerException($"operand closure: layer {layer}: a shared expert needs its gate, up and down projections");
            }
            if (store.ShapeOf(stackId, sharedUp.TensorName) is not [var sharedWidth, var sharedIn] || sharedIn != hidden)
            {
                throw new ContainerException($"layer {layer}: '{sharedUp.TensorName}' is not [width, {hidden}]");
            }
            CheckShape(store, sharedGate, layer, "shared gate", sharedWidth, hidden);
            CheckShape(store, sharedDown, layer, "shared down", hidden, sharedWidth);
            shared = new DenseFfnOp
            {
                Gate = sharedGate,
                Up = sharedUp,
                Down = sharedDown,
                Activation = ffn.Activation,
                IntermediateSize = checked((int)sharedWidth),
                HiddenSize = hidden,
                GatePolicy = ffn.GatePolicy,
            };
        }
        PackedOperand Packed(string role, OperandRef elements) => new()
        {
            Elements = elements,
            Scale = RoleOperand(store, stackId, layer, roles, role, "scale"),
            Amax = RoleOperand(store, stackId, layer, roles, role, "amax"),
            Denominator = RoleOperand(store, stackId, layer, roles, role, "denominator"),
        };
        return new LayerFfn
        {
            Routed = new RoutedFfnOp
            {
                Router = router,
                NumExperts = moe.Experts,
                TopK = moe.TopK,
                ExpertIntermediateSize = moe.ExpertIntermediateSize,
                HiddenSize = hidden,
                Activation = ffn.Activation,
                RoutingPolicy = moe.RoutingPolicy,
                ExpertGatePrefix = string.Empty,
                ExpertUpPrefix = string.Empty,
                ExpertDownPrefix = string.Empty,
                Packed = new PackedExpertsOp
                {
                    GateUp = Packed(TensorRoles.PackedGateUp, gateUp),
                    Down = Packed(TensorRoles.PackedDown, down),
                    InterleavedGateUp = true,
                },
                SelectionBias = moe.SelectionBias ? bias : null,
                RouteScale = moe.RouteScale ?? 1.0,
                GatePolicy = ffn.GatePolicy,
                Latent = latent,
                SharedExpert = shared,
            },
        };
    }

    /// <summary>A block residual's depth mix with the surface's options: the
    /// score scale, raw values, and the gain the states are scored through.</summary>
    private static DepthMixOp BindMix(OperandStore store, BlockResidualSurface block, string tensor, string? gain, int hidden, int layer)
    {
        var mix = BindMix(store, block.QueryObject, tensor, block.Eps, hidden, layer);
        if (block.ScoreScale is null && !block.RawValues && gain is null)
        {
            return mix;
        }
        OperandRef? gainRef = null;
        if (gain is not null)
        {
            Require(store, block.QueryObject, gain, layer, "depth-mix gain");
            gainRef = new OperandRef(block.QueryObject, gain);
            CheckShape(store, gainRef, layer, "depth-mix gain", hidden);
            if (mix.Count != 1)
            {
                throw new ContainerException($"layer {layer}: a depth-mix gain beside {mix.Count} queries (one gain scores one query)");
            }
        }
        return new DepthMixOp
        {
            Queries = mix.Queries, Count = mix.Count, Eps = mix.Eps,
            ScoreScale = block.ScoreScale, RawValues = block.RawValues, Gain = gainRef,
        };
    }

    private static string? GainAt(IReadOnlyList<string?>? gains, int layer, int numLayers, string what)
    {
        if (gains is null)
        {
            return null;
        }
        if (gains.Count != numLayers)
        {
            throw new ContainerException($"block residual: {gains.Count} {what} gains for {numLayers} layers");
        }
        return gains[layer];
    }
}
