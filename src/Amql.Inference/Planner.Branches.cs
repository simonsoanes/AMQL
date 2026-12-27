using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// Planning of single-branch layers (<see cref="ExecutionSurface.BranchLayers"/>),
/// the delta-steps mixer and the state loop with pass conditioning: binding by
/// role, nothing here knows a checkpoint's spellings.
/// </summary>
public static partial class Planner
{
    private static LayerPlan BuildBranchLayer(OperandStore store, string stackId, int layer, AttentionLayerPolicy policy,
        ExecutionSurface surface, FfnSurface ffnSurface, NormSurface normSurface, LayerRoleMap roles, int hiddenSize)
    {
        if (surface.HyperConnections is not null || surface.StreamResidual is not null || surface.ParallelResidual ||
            surface.NgramEmbedding is not null || surface.BlockResidual is not null || surface.DepthLoop is not null)
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: single-branch layers under a gated, multi-stream, parallel or block residual, an n-gram embedding or a depth loop have no managed implementation");
        }
        bool softmax = policy.Operator == LayerOperators.Softmax;
        bool delta = policy.Operator == LayerOperators.DeltaSteps;
        bool ffnOnly = policy.Operator == LayerOperators.None;
        if (!softmax && !delta && !ffnOnly)
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: operator '{policy.Operator}' has no single-branch implementation (required primitive: {policy.Operator})");
        }
        if (softmax && policy.Position is not PositionNone)
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: single-branch softmax attention runs position-free; position policy '{policy.Position.GetType().Name}' has no implementation there");
        }
        string normRole = ffnOnly ? TensorRoles.FfnIn : TensorRoles.AttnIn;
        var norm = BindRoleNorm(store, stackId, layer, roles, normRole, normSurface.Pre, hiddenSize)
            ?? throw new ContainerException($"layer {layer}: a single-branch layer reads one pre-norm (role {normRole}), and the layer carries none");
        if (norm.Kind != NormType.RmsNorm || norm.Bias is not null)
        {
            throw new UnsupportedOperatorException($"layer {layer}: single-branch layers run under an RMS norm");
        }

        LayerFfn? ffn = null;
        if (ffnOnly)
        {
            var dense = BuildDenseFfn(store, stackId, layer, ffnSurface, roles, hiddenSize)
                ?? throw new ContainerException($"layer {layer}: operator 'none' and no FFN either: the layer has no branch");
            if (dense.IsGated || dense.UpBias is not null || dense.DownBias is not null ||
                dense.Activation is not (Activation.ReluSquared or Activation.Relu or Activation.Silu or Activation.Gelu or Activation.GeluTanh))
            {
                throw new UnsupportedOperatorException(
                    $"layer {layer}: a single-branch FFN is ungated and bias-free with relu, relu², silu or gelu; this one is not");
            }
            ffn = new LayerFfn { Dense = dense };
        }
        var branch = new BranchLayerOp
        {
            Norm = norm,
            DeltaSteps = delta ? BindDeltaSteps(store, stackId, layer, surface, roles, hiddenSize) : null,
            Modulation = BindPassModulation(store, stackId, layer, surface, roles, hiddenSize),
        };
        return new LayerPlan
        {
            Attention = softmax ? BuildSoftmaxAttention(store, stackId, layer, policy, surface, normSurface, roles) : null,
            PreAttentionNorm = ffnOnly ? null : norm,
            PreFfnNorm = ffnOnly ? norm : null,
            Ffn = ffn,
            Branch = branch,
        };
    }

    private static DeltaStepsOp BindDeltaSteps(OperandStore store, string stackId, int layer, ExecutionSurface surface,
        LayerRoleMap roles, int hiddenSize)
    {
        var s = surface.DeltaSteps
            ?? throw new ContainerException($"layer {layer}: operator '{LayerOperators.DeltaSteps}' but the surface describes no delta-steps mixer");
        if (s.Steps < 1 || s.KeyGroups < 1 || s.ValueHeads < s.KeyGroups || s.ValueHeads % s.KeyGroups != 0 || s.KeyDim < 1 ||
            s.ValueDim < 1 || s.ConvKernel < 1 || s.NormGroup < 1 || s.ValueHeads * s.ValueDim % s.NormGroup != 0)
        {
            throw new ContainerException(
                $"delta steps: {s.Steps} steps, {s.KeyGroups} key groups × {s.KeyDim}, {s.ValueHeads} value heads × {s.ValueDim}, kernel {s.ConvKernel}, norm groups of {s.NormGroup}");
        }
        int valueWidth = s.ValueHeads * s.ValueDim, keyWidth = s.KeyGroups * s.KeyDim;
        OperandRef Bind(string role, string what, params long[] shape)
        {
            var operand = RoleOperand(store, stackId, layer, roles, role)
                ?? throw new ContainerException($"layer {layer}: the delta-steps mixer has no {what} (role {role})");
            var actual = store.ShapeOf(operand.ObjectId, operand.TensorName);
            if (actual.Aggregate(1L, (a, b) => a * b) != shape.Aggregate(1L, (a, b) => a * b) || actual[0] != shape[0])
            {
                throw new ContainerException(
                    $"layer {layer}: {what} is [{string.Join("x", actual)}], the surface implies [{string.Join("x", shape)}]");
            }
            return operand;
        }
        int channels = s.Steps * valueWidth + s.Steps * keyWidth + keyWidth;
        return new DeltaStepsOp
        {
            Steps = s.Steps, KeyGroups = s.KeyGroups, KeyDim = s.KeyDim, ValueHeads = s.ValueHeads, ValueDim = s.ValueDim,
            ConvKernel = s.ConvKernel, NormGroup = s.NormGroup, NormEps = s.NormEps, HiddenSize = hiddenSize,
            Gate = Bind(BranchRoles.DeltaGate, "gate projection", valueWidth, hiddenSize),
            Value = Bind(BranchRoles.DeltaValue, "value projection", s.Steps * valueWidth, hiddenSize),
            Key = Bind(BranchRoles.DeltaKey, "key projection", s.Steps * keyWidth, hiddenSize),
            Query = Bind(BranchRoles.DeltaQuery, "query projection", keyWidth, hiddenSize),
            Strength = Bind(BranchRoles.DeltaStrength, "write-strength projection", s.Steps * s.ValueHeads, hiddenSize),
            Decay = Bind(BranchRoles.DeltaDecay, "decay projection", s.ValueHeads, hiddenSize),
            Conv = Bind(BranchRoles.DeltaConv, "convolution", channels, s.ConvKernel),
            DecayRate = Bind(BranchRoles.DeltaDecayRate, "decay rate", s.ValueHeads),
            DecayBias = Bind(BranchRoles.DeltaDecayBias, "decay bias", s.ValueHeads),
            OutNorm = Bind(BranchRoles.DeltaOutNorm, "output norm", valueWidth),
            Out = Bind(BranchRoles.DeltaOut, "output projection", hiddenSize, valueWidth),
        };
    }

    private static PassModulationOp? BindPassModulation(OperandStore store, string stackId, int layer, ExecutionSurface surface,
        LayerRoleMap roles, int hiddenSize)
    {
        var scaleWeight = RoleOperand(store, stackId, layer, roles, BranchRoles.PassScale);
        if (surface.StateLoop is not { } loop)
        {
            if (scaleWeight is not null)
            {
                throw new ContainerException($"layer {layer}: pass-conditioning tensors without a state loop");
            }
            return null;
        }
        if (scaleWeight is null)
        {
            if (layer >= loop.Start)
            {
                throw new ContainerException($"layer {layer}: a layer of or after the state loop carries no pass conditioning");
            }
            return null;
        }
        if (layer < loop.Start)
        {
            throw new ContainerException($"layer {layer}: pass conditioning on a layer before the state loop, where no pass has run");
        }
        ConditionHead Head(string role, int width)
        {
            var weight = RoleOperand(store, stackId, layer, roles, role)
                ?? throw new ContainerException($"layer {layer}: pass conditioning has no {role} weight");
            var bias = RoleOperand(store, stackId, layer, roles, role, "bias")
                ?? throw new ContainerException($"layer {layer}: pass conditioning has no {role} bias");
            RequireShape(store, weight, width, loop.Width);
            RequireShape(store, bias, width);
            return new ConditionHead(weight, bias, width);
        }
        var down = RoleOperand(store, stackId, layer, roles, BranchRoles.PassAdapterDown);
        var up = RoleOperand(store, stackId, layer, roles, BranchRoles.PassAdapterUp);
        if ((loop.AdapterRank > 0) != (down is not null) || (down is null) != (up is null))
        {
            throw new ContainerException($"layer {layer}: adapter rank {loop.AdapterRank} against the layer's adapter tensors (down: {down is not null}, up: {up is not null})");
        }
        if (down is not null)
        {
            RequireShape(store, down, loop.AdapterRank, hiddenSize);
            RequireShape(store, up!, hiddenSize, loop.AdapterRank);
        }
        return new PassModulationOp
        {
            Scale = Head(BranchRoles.PassScale, hiddenSize),
            Shift = Head(BranchRoles.PassShift, hiddenSize),
            Gate = Head(BranchRoles.PassGate, hiddenSize),
            AdapterGate = down is null ? null : Head(BranchRoles.PassAdapterGate, loop.AdapterRank),
            AdapterDown = down,
            AdapterUp = up,
            AdapterRank = loop.AdapterRank,
        };
    }

    private static void RequireShape(OperandStore store, OperandRef operand, params long[] shape)
    {
        var actual = store.ShapeOf(operand.ObjectId, operand.TensorName);
        if (!actual.SequenceEqual(shape))
        {
            throw new ContainerException(
                $"{operand.ObjectId}/{operand.TensorName} is [{string.Join("x", actual)}], the surface implies [{string.Join("x", shape)}]");
        }
    }

    private static (StateLoopOp? Loop, IReadOnlyList<LayerVisit>? Visits) BindStateLoop(OperandStore store, ExecutionSurface surface,
        int numLayers, int hiddenSize, List<LayerPlan> layers)
    {
        if (surface.StateLoop is not { } s)
        {
            return (null, null);
        }
        if (!surface.BranchLayers)
        {
            throw new UnsupportedOperatorException("a state loop over layers that are not single branches has no managed implementation");
        }
        if (s.Start < 1 || s.End <= s.Start || s.End > numLayers || s.Passes < 1 || s.MaxPasses < s.Passes || s.BudgetPasses < 1 ||
            s.Width < 2 || s.Width % 2 != 0)
        {
            throw new ContainerException(
                $"state loop [{s.Start}, {s.End}) x{s.Passes} (at most {s.MaxPasses}, budget {s.BudgetPasses}, width {s.Width}) over {numLayers} layers");
        }
        OperandRef Named(string name, params long[] shape)
        {
            Require(store, s.Object, name, -1, "state loop");
            var operand = new OperandRef(s.Object, name);
            RequireShape(store, operand, shape);
            return operand;
        }
        ConditionHead Head(string stem) =>
            new(Named(stem + ".weight", hiddenSize, s.Width), Named(stem + ".bias", hiddenSize), hiddenSize);
        var loop = new StateLoopOp
        {
            Start = s.Start, End = s.End, Passes = s.Passes, MaxPasses = s.MaxPasses, Width = s.Width, BudgetPasses = s.BudgetPasses,
            HiddenSize = hiddenSize,
            ConditionerIn = Named(s.ConditionerIn + ".weight", s.Width, 2 * s.Width),
            ConditionerInBias = Named(s.ConditionerIn + ".bias", s.Width),
            ConditionerOut = Named(s.ConditionerOut + ".weight", s.Width, s.Width),
            ConditionerOutBias = Named(s.ConditionerOut + ".bias", s.Width),
            EntryNorm = new NormOp { Weight = Named(s.EntryNorm, hiddenSize), Kind = NormType.RmsNorm, Eps = s.EntryNormEps, Width = hiddenSize },
            EntryScale = Head(s.EntryScale),
            EntryShift = Head(s.EntryShift),
            EntryInputMix = s.EntryInputMix is { } mix ? Head(mix) : null,
            ExitGate = Head(s.ExitGate),
            Update = Named(s.Update + ".weight", hiddenSize, hiddenSize),
            UpdateBias = Named(s.Update + ".bias", hiddenSize),
            UpdateGain = Named(s.UpdateGain, hiddenSize),
        };
        return (loop, LoopDepth.Visits(numLayers, s.Start, s.End, s.Passes));
    }
}
