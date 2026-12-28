using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// The planner: container → <see cref="ComponentOpPlan"/>. It reads the
/// graph and surfaces only — per-layer policy rows are table reads, no
/// layer-pattern arithmetic; norms come from the declared surface; an
/// operator this build has not judged refuses with the primitive named.
/// Operand closure is enforced: every surface-implied tensor must exist in
/// the object's segment, or the whole component refuses.
/// </summary>
public static partial class Planner
{
    /// <summary>
    /// The KV cache format a container records as the one it was tuned with: <c>kv_format</c> in its index's
    /// <c>quantisation</c> record (<c>"fp16"</c>, <c>"f32"</c> or <c>"nvfp4"</c>). Null when it records none or
    /// one this build does not know.
    /// </summary>
    public static string? TunedKvFormat(Vindex3Index index) =>
        index.Extra is { } extra && extra.TryGetValue("quantisation", out var q) && q.ValueKind == System.Text.Json.JsonValueKind.Object
            && q.TryGetProperty("kv_format", out var f) && f.ValueKind == System.Text.Json.JsonValueKind.String
            ? f.GetString()!.Trim().ToLowerInvariant() switch
            {
                "nvfp4" or "fp4" => "nvfp4",
                "fp16" or "f16" => "fp16",
                "f32" or "fp32" => "f32",
                _ => null,
            }
            : null;

    /// <summary>
    /// The form a container records for its n-gram table rows in memory: <c>ngram_format</c> in its index's
    /// <c>quantisation</c> record (<c>"stored"</c>, <c>"q8"</c> or <c>"nvfp4"</c>). The table is stored as it was
    /// trained and rounded as it loads, so this names what the model was measured with, and what a machine
    /// has to hold. Null when it records none or one this build does not know.
    /// </summary>
    public static string? TunedNgramFormat(Vindex3Index index) =>
        index.Extra is { } extra && extra.TryGetValue("quantisation", out var q) && q.ValueKind == System.Text.Json.JsonValueKind.Object
            && q.TryGetProperty("ngram_format", out var f) && f.ValueKind == System.Text.Json.JsonValueKind.String
            ? f.GetString()!.Trim().ToLowerInvariant() switch
            {
                "nvfp4" or "fp4" => "nvfp4",
                "q8" or "int8" => "q8",
                "stored" => "stored",
                _ => null,
            }
            : null;

    public static ComponentOpPlan Plan(Vindex3Container container, string componentId, OperandStore store)
    {
        var plan = PlanStack(container, componentId, store);
        if (LoopDepth.RequestedIterations is not null && (plan.DepthLoop is not null || plan.StateLoop is not null ||
            container.Graph?.Component(componentId).Role == ComponentRole.PrimaryText))
        {
            plan = LoopDepth.ApplyRequested(plan);
        }
        if (container.Graph is not { } graph || graph.Component(componentId).Role != ComponentRole.PrimaryText)
        {
            return plan;
        }
        var drafter = DrafterPlan.Build(graph, store, plan);
        var block = BlockDrafterPlan.Build(graph, store, plan);
        return drafter is null && block is null ? plan : plan.With(drafter, block);
    }

    private static ComponentOpPlan PlanStack(Vindex3Container container, string componentId, OperandStore store)
    {
        var graph = container.Graph
            ?? throw new ContainerException("container records no system graph — cannot plan execution");
        var component = graph.Component(componentId);
        var surface = component.Execution
            ?? throw new ContainerException(
                $"component '{componentId}' has no execution surface — nothing to execute");
        if (surface.Unread is { Count: > 0 } unread)
        {
            // Written by another build: what this build would plan is not what
            // the graph says (amql-cli graph upgrade rewrites the ones it knows).
            throw new UnsupportedOperatorException(
                $"component '{componentId}' records surface facts this build does not read ({string.Join(", ", unread.Keys)}); " +
                "if an older build encoded it, rewrite its graph with 'amql-cli graph upgrade <container>'");
        }
        var normSurface = surface.Norm;

        var objects = graph.Objects.Where(o => o.Component == componentId).ToList();
        // Head-ownership contract: a score head and its surface come together
        // or not at all — one without the other is a container defect.
        bool ownsClassifierHead = objects.Any(o => o.Kind == ObjectKind.ClassifierHead);
        if (ownsClassifierHead != (surface.Classifier is not null) && surface.OptionMarker is null)
        {
            throw new ContainerException(ownsClassifierHead
                ? $"component '{componentId}' owns a classifier_head object but its surface declares no classifier"
                : $"component '{componentId}' declares a classifier surface but owns no classifier_head object");
        }
        if (objects.Any(o => o.Kind == ObjectKind.EncoderStack))
        {
            // A refusal by name, not a malformed container: encoders (nomic-bert,
            // ModernBERT/Von) import and export faithfully, they just do not run here.
            throw new UnsupportedOperatorException(
                $"component '{componentId}' is a bidirectional encoder_stack — this build's runtime executes causal decoders only");
        }
        var stack = objects.FirstOrDefault(o => o.Kind == ObjectKind.DecoderStack)
            ?? throw new ContainerException(
                $"component '{componentId}' owns no decoder_stack object — execution requires one");
        var embedObj = objects.FirstOrDefault(o => o.Kind == ObjectKind.Embedding);
        var finalNormObj = objects.FirstOrDefault(o => o.Kind == ObjectKind.FinalNorm)
            ?? throw new ContainerException(
                $"component '{componentId}' owns no final_norm object");
        var headObj = objects.FirstOrDefault(o => o.Kind == ObjectKind.OutputHead);

        var policies = component.Attention
            ?? throw new ContainerException(
                $"component '{componentId}' carries no per-layer attention table");
        if (policies.Count != component.NumLayers)
        {
            throw new ContainerException(
                $"component '{componentId}': attention table has {policies.Count} rows for {component.NumLayers} layers");
        }

        var attnSurface = surface.Attention
            ?? throw new ContainerException(
                $"component '{componentId}': a decoder stack implies an attention surface (required primitive: attention)");
        var ffnSurface = surface.Ffn
            ?? throw new ContainerException(
                $"component '{componentId}': a decoder stack implies an ffn surface (required primitive: ffn)");

        // The diffusion surface and the bidirectional mask come together: the
        // objective reads logits that only a full-span stack produces, and a
        // bidirectional decoder has no generation procedure without one.
        // The one exception is a readout, which scores the whole prompt once.
        bool readout = surface.Head?.ReadoutRows is not null;
        if ((surface.Diffusion is not null) != attnSurface.Bidirectional && !(readout && surface.Diffusion is null))
        {
            throw new ContainerException(attnSurface.Bidirectional
                ? $"component '{componentId}': a bidirectional decoder stack declares neither a diffusion objective nor a readout"
                : $"component '{componentId}': a masked diffusion surface over a causal attention surface");
        }
        if (surface.Diffusion is { Objective: not "masked_diffusion" } other)
        {
            throw new UnsupportedOperatorException(
                $"component '{componentId}': diffusion objective '{other.Objective}' has no managed implementation");
        }

        if (normSurface.Post is null)
        {
            throw new ContainerException(
                $"component '{componentId}': no post norm spec was judged — a pre-ffn norm site is implied " +
                "and this build refuses to fabricate one");
        }

        // Which tensor plays which role: judged on import and persisted; a
        // container from before roles existed has its map judged here from
        // the segment's own names — the same rules either way.
        var roles = surface.Roles ?? TensorRoles.Judge(store.TensorNames(stack.Id));

        // An n-gram embedding added to the model (amql-cli ngram embed) keeps its tensors in
        // an object of its own, named as the stack's own would be; a checkpoint's is in the stack.
        var ngramObj = objects.FirstOrDefault(o => o.Kind == ObjectKind.NgramEmbedding);
        if (ngramObj is not null && surface.NgramEmbedding is null)
        {
            throw new ContainerException($"component '{componentId}' owns an ngram_embedding object but its surface declares no n-gram embedding");
        }
        if (surface.NgramEmbedding?.TokenizerSha256 is { } builtFor)
        {
            string tokenizerFile = Path.Combine(container.Root, "tokenizer.json");
            string? now = File.Exists(tokenizerFile) ? NgramTokenizerHash(tokenizerFile) : null;
            if (now != builtFor)
            {
                throw new ContainerException(
                    $"component '{componentId}': the n-gram embedding was built for another tokenizer ({builtFor[..12]}, the container's is " +
                    $"{(now is null ? "missing" : now[..12])}); its rows are hashed from token ids. Rebuild it ('amql-cli ngram embed build') or remove it");
            }
        }
        string ngramOwner = ngramObj?.Id ?? stack.Id;

        var layers = new List<LayerPlan>(component.NumLayers);
        var streamMix = surface.StreamMix is null && surface.WindowMemory is null
            ? null : DescribeStreamMix(surface, attnSurface, normSurface, component.HiddenSize, component.NumLayers);
        for (int l = 0; l < component.NumLayers; l++)
        {
            if (streamMix is not null)
            {
                // Doubly-stochastic streams round window-and-memory attention (Planner.WindowMemory.cs).
                layers.Add(BuildStreamMixLayer(store, stack.Id, ngramOwner, l, policies[l], surface, ffnSurface, normSurface, streamMix));
                continue;
            }
            if (surface.StreamResidual is { } streamResidual)
            {
                // Static-gated streams: the layer is bound whole by its sites (Planner.StreamResidual.cs).
                layers.Add(BuildStreamLayer(store, stack.Id, l, policies[l], surface, attnSurface, ffnSurface, normSurface, component.HiddenSize, streamResidual));
                continue;
            }
            var built = BuildLayer(store, stack.Id, l, policies[l], surface, ffnSurface, normSurface, roles, component.HiddenSize, ngramOwner);
            layers.Add(DecorateDepth(store, stack.Id, l, built, surface, normSurface, roles, component.HiddenSize, component.NumLayers));
        }
        var (depthLoop, visits) = DepthSchedule(surface, component.NumLayers, layers);
        var (stateLoop, stateVisits) = BindStateLoop(store, surface, component.NumLayers, component.HiddenSize, layers);
        visits = stateVisits ?? visits;
        var blockResidual = BindBlockResidual(store, surface, component.HiddenSize);
        if (surface.NgramEmbedding is { } ngram && ngram.Layers.Any(l => l < 0 || l >= component.NumLayers))
        {
            throw new ContainerException($"component '{componentId}': the n-gram embedding names layers outside the stack");
        }
        // The n-gram embedding adds into the residual before a layer's first read: every stream
        // of a gated residual, or the one residual of a plain stack (one key, one gate).

        // Under a gated residual, its final mixer stands where the final norm does.
        HyperConnectionOp? finalMixer = surface.HyperConnections is { } hc
            ? BindHyperConnection(store, finalNormObj.Id, string.Empty, hc, normSurface.FinalNorm, component.HiddenSize, inject: false, layer: -1)
            : null;

        var settings = ModelSettings.Load(container.Root);
        var finalNormOp = finalMixer is not null
            ? null
            : NormOp.From(Bound(store, finalNormObj.Id, normSurface.FinalNormWeight ?? "weight"), normSurface.FinalNorm, component.HiddenSize,
                store.ContainsTensor(finalNormObj.Id, "bias") ? new OperandRef(finalNormObj.Id, "bias") : null);
        return new ComponentOpPlan
        {
            ComponentId = componentId,
            KvFormat = settings.Choice("kv_format") ?? TunedKvFormat(container.Index),
            NgramFormat = settings.Choice("ngram_format") ?? TunedNgramFormat(container.Index),
            DrafterChoice = settings.Choice("drafter"),
            PromptChunkRows = settings.Whole("prompt_chunk"),
            FourBitReads = settings.Whole("four_bit_reads"),
            Embedding = BuildEmbedding(store, embedObj, surface, component.HiddenSize),
            Layers = layers,
            FinalNorm = finalNormOp,
            FinalMixer = finalMixer,
            FinalRead = surface.StreamResidual is { } finalStreams && finalNormOp is not null
                ? BindFinalRead(store, finalNormObj.Id, finalStreams, finalNormOp)
                : null,
            Output = BuildOutput(store, embedObj, headObj, surface, component.HiddenSize),
            ResidualScale = surface.ResidualScale ?? 1.0,
            Diffusion = surface.Diffusion is { } diffusion
                ? new MaskedDiffusionOp { MaskTokenId = diffusion.MaskTokenId }
                : null,
            DepthLoop = depthLoop,
            StateLoop = stateLoop,
            Visits = visits,
            BlockResidual = blockResidual,
        };
    }

    private static LayerPlan BuildLayer(
        OperandStore store,
        string stackId,
        int layer,
        AttentionLayerPolicy policy,
        ExecutionSurface surface,
        FfnSurface ffnSurface,
        NormSurface normSurface,
        LayerRoleMap roles,
        int hiddenSize,
        string ngramOwner)
    {
        if (surface.BranchLayers)
        {
            return BuildBranchLayer(store, stackId, layer, policy, surface, ffnSurface, normSurface, roles, hiddenSize);
        }
        bool linear = policy.Operator == LayerOperators.LinearAttention;
        bool softmax = policy.Operator == LayerOperators.Softmax;
        bool conv = policy.Operator == LayerOperators.Conv;
        if (!linear && !softmax && !conv)
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: operator '{policy.Operator}' has no managed implementation (required primitive: {policy.Operator})");
        }
        if (softmax && policy.Position is PositionUnresolved unresolved)
        {
            // Softmax layers embed position; an unresolved policy cannot be
            // executed. Linear layers are position-free — their policy row
            // is carried and ignored.
            throw new UnsupportedOperatorException(
                $"layer {layer}: position policy '{unresolved.Kind}' has no managed implementation");
        }
        if (ffnSurface.GatePolicy is not (ExpertGateGated or ExpertGateSoftcappedGlu) ||
            (ffnSurface.GatePolicy is ExpertGateSoftcappedGlu && ffnSurface.Moe is not { PackedExperts: true }))
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: expert gate policy '{ffnSurface.GatePolicy.GetType().Name}' has no managed implementation");
        }

        if (surface.HyperConnections is { } hyper)
        {
            return BuildHyperLayer(store, stackId, layer, policy, surface, ffnSurface, normSurface, roles, hiddenSize, hyper,
                softmax, linear, conv, ngramOwner);
        }

        // ── norm sites, by role: which exist is the block's shape ─────────
        // (pre-only, sandwich, post-only); the pre-attention site reads the
        // pre spec, every other site the post spec.
        NormOp? preAttention = BindRoleNorm(store, stackId, layer, roles, TensorRoles.AttnIn, normSurface.Pre, hiddenSize);
        NormOp? postAttention = BindRoleNorm(store, stackId, layer, roles, TensorRoles.AttnOut, normSurface.Post!, hiddenSize);
        NormOp? preFfn = BindRoleNorm(store, stackId, layer, roles, TensorRoles.FfnIn, normSurface.PreFfn ?? normSurface.Post!, hiddenSize);
        NormOp? postFfn = BindRoleNorm(store, stackId, layer, roles, TensorRoles.FfnOut, normSurface.Post!, hiddenSize);
        if (preAttention is null && postAttention is null && preFfn is null && postFfn is null)
        {
            throw new UnsupportedOperatorException($"layer {layer}: no norm of any role found — refusing an unnormalised block");
        }
        if (surface.ParallelResidual && (preAttention is null || preFfn is not null || postAttention is not null))
        {
            throw new ContainerException(
                $"layer {layer}: a parallel block reads one input norm, but the layer's norms do not have that shape");
        }

        // ── the token mixer ─────────────────────────────────────────────
        return new LayerPlan
        {
            Attention = softmax ? BuildSoftmaxAttention(store, stackId, layer, policy, surface, normSurface, roles) : null,
            LinearAttention = linear ? BuildLinearAttention(store, stackId, layer, surface, normSurface, hiddenSize) : null,
            Conv = conv ? BuildConv(store, stackId, layer, surface, hiddenSize) : null,
            PreAttentionNorm = preAttention,
            PostAttentionNorm = postAttention,
            PreFfnNorm = preFfn,
            PostFfnNorm = postFfn,
            Ffn = BuildFfn(store, stackId, layer, ffnSurface, roles, hiddenSize, normSurface),
            OutputScale = RoleOperand(store, stackId, layer, roles, TensorRoles.LayerScale),
            ParallelResidual = surface.ParallelResidual,
            Ngram = surface.NgramEmbedding is { } ng && ng.Layers.ToList().IndexOf(layer) is var pleIndex and >= 0
                ? BindNgram(store, ngramOwner, layer, ng, pleIndex, streams: 1, normSurface.Pre, hiddenSize)
                : null,
        };
    }

    /// <summary>SHA-256 of a tokenizer file, lower-case hex: what an n-gram embedding built here records.</summary>
    public static string NgramTokenizerHash(string tokenizerFile)
    {
        using var s = File.OpenRead(tokenizerFile);
        return Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(s));
    }

    /// <summary>The layer-qualified tensor for a role, when this layer has it.</summary>
    private static string? RoleTensor(OperandStore store, string stackId, int layer, LayerRoleMap roles, string role, string part = "weight")
    {
        if (roles.Name(role, part) is not { } name)
        {
            return null;
        }
        string full = $"{layer}.{name}";
        return store.ContainsTensor(stackId, full) ? full : null;
    }

    private static OperandRef? RoleOperand(OperandStore store, string stackId, int layer, LayerRoleMap roles, string role, string part = "weight") =>
        RoleTensor(store, stackId, layer, roles, role, part) is { } name ? new OperandRef(stackId, name) : null;

    private static NormOp? BindRoleNorm(OperandStore store, string stackId, int layer, LayerRoleMap roles, string role, NormSpec spec, int width)
    {
        if (RoleTensor(store, stackId, layer, roles, role) is not { } weight)
        {
            return null;
        }
        return NormOp.From(new OperandRef(stackId, weight), spec, width,
            RoleOperand(store, stackId, layer, roles, role, "bias"));
    }

    private static AttentionOp BuildSoftmaxAttention(
        OperandStore store,
        string stackId,
        int layer,
        AttentionLayerPolicy policy,
        ExecutionSurface surface,
        NormSurface normSurface,
        LayerRoleMap roles)
    {
        var attnSurface = surface.Attention!;
        if (attnSurface.Sinks is not null)
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: the persisted attention surface declares learned sinks with no managed implementation");
        }
        if (attnSurface.Bidirectional && policy.Window is not null)
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: a sliding window over bidirectional attention has no managed implementation");
        }

        var geometry = LayerHeads(store, stackId, layer, policy, attnSurface, roles);

        bool perHeadGate = attnSurface.OutputGate is { ValueKind: System.Text.Json.JsonValueKind.Object } gateFacts &&
                           gateFacts.TryGetProperty("per_head_gate", out var phg) && phg.ValueKind == System.Text.Json.JsonValueKind.True;
        OperandRef? headGate = null;
        if (perHeadGate)
        {
            string gateName = $"{layer}.self_attn.gate_proj.weight";
            Require(store, stackId, gateName, layer, "per-head output gate (gate_proj)");
            headGate = new OperandRef(stackId, gateName);
        }

        OperandRef Projection(string role) =>
            RoleOperand(store, stackId, layer, roles, role)
            ?? throw new ContainerException(
                $"operand closure: layer {layer}: a softmax layer implies the '{role}' projection but the segment carries none " +
                $"(looked for '{roles.Name(role) ?? string.Join("' / '", TensorRoles.Aliases[role].Select(s => s + ".weight"))}')");

        return new AttentionOp
        {
            NumQHeads = attnSurface.NumQHeads,
            NumKvHeads = geometry.NumKvHeads,
            HeadDim = geometry.HeadDim,
            ScoreScale = attnSurface.ScoreScale,
            LogitSoftcapping = attnSurface.LogitSoftcapping,
            Window = policy.Window,
            Causal = !attnSurface.Bidirectional,
            Position = policy.Position,
            RopeInterleaved = attnSurface.RopeInterleaved,
            VFromK = policy.VFromK,
            OutputGate = attnSurface.OutputGate is not null && !perHeadGate,
            HeadGate = headGate,
            QkNormScope = attnSurface.QkNormScope,
            QkNormWeightOffset = attnSurface.QkNormWeightOffset,
            ParameterFreeQkNorm = attnSurface.ParameterFreeQkNorm,
            ParameterFreeQkNormEps = normSurface.Pre.Eps,
            Indexer = surface.SparseAttention is { } sparse
                ? BindIndexer(store, stackId, layer, sparse, policy.Position, attnSurface, normSurface)
                : null,
            QNorm = BindOptionalQkNorm(store, stackId, layer, roles, TensorRoles.QNorm, attnSurface, normSurface, geometry),
            KNorm = BindOptionalQkNorm(store, stackId, layer, roles, TensorRoles.KNorm, attnSurface, normSurface, geometry),
            QProj = Projection(TensorRoles.Q),
            KProj = Projection(TensorRoles.K),
            VProj = Projection(policy.SharedKvProjection ? TensorRoles.K : TensorRoles.V),
            OProj = Projection(TensorRoles.O),
            QBias = RoleOperand(store, stackId, layer, roles, TensorRoles.Q, "bias"),
            KBias = RoleOperand(store, stackId, layer, roles, TensorRoles.K, "bias"),
            VBias = RoleOperand(store, stackId, layer, roles, policy.SharedKvProjection ? TensorRoles.K : TensorRoles.V, "bias"),
            OBias = RoleOperand(store, stackId, layer, roles, TensorRoles.O, "bias"),
            SeparateInputs = RoleTensor(store, stackId, layer, roles, TensorRoles.QInNorm) is not null,
            QueryChannelScale = RoleOperand(store, stackId, layer, roles, TensorRoles.QChannelScale),
            QkClip = attnSurface.QkClip,
            LogScaling = attnSurface.LogScaling is { } logScaling && logScaling.Layers.Contains(layer)
                ? new PositionLogScaleOp { Floor = logScaling.Floor, Alpha = logScaling.Alpha }
                : null,
            RelativeBias = BindRelativeBias(store, stackId, layer, roles, attnSurface, store.ShapeOf(stackId, Projection(TensorRoles.Q).TensorName)[1]),
            Sink = BindSink(store, stackId, layer, roles, attnSurface),
            OutputGateProjection = attnSurface.SeparateOutputGate
                ? RoleOperand(store, stackId, layer, roles, TensorRoles.OutGateProj)
                  ?? throw new ContainerException($"operand closure: layer {layer}: a separate output gate is declared but the layer has no '{TensorRoles.OutGateProj}' projection")
                : null,
            KeyConv = BindProjectionConv(store, stackId, layer, roles, TensorRoles.KConv, surface, geometry),
            ValueConv = BindProjectionConv(store, stackId, layer, roles, TensorRoles.VConv, surface, geometry),
        };
    }

    /// <summary>The layer's heads: the stack's, unless the layer's own projections
    /// are not those heads' and are its policy row's (Gemma 4's full layers differ
    /// from its sliding ones). The tensors decide, because a row that was never
    /// updated with a reshaped stack says nothing about it.</summary>
    private static HeadGeometry LayerHeads(OperandStore store, string stackId, int layer, AttentionLayerPolicy policy,
        AttentionSurface attnSurface, LayerRoleMap roles)
    {
        var stack = new HeadGeometry { HeadDim = attnSurface.HeadDim, NumKvHeads = attnSurface.NumKvHeads };
        if (policy.Geometry is not { } own || (own.HeadDim == stack.HeadDim && own.NumKvHeads == stack.NumKvHeads) ||
            RoleTensor(store, stackId, layer, roles, TensorRoles.Q) is not { } q ||
            RoleTensor(store, stackId, layer, roles, TensorRoles.K) is not { } k)
        {
            return stack;
        }
        long qRows = store.ShapeOf(stackId, q)[0], kRows = store.ShapeOf(stackId, k)[0];
        bool Fits(HeadGeometry g)
        {
            long qDim = (long)attnSurface.NumQHeads * g.HeadDim;
            return kRows == (long)g.NumKvHeads * g.HeadDim && (qRows == qDim || (attnSurface.OutputGate is not null && qRows == 2 * qDim));
        }
        return !Fits(stack) && Fits(own) ? own : stack;
    }

    /// <summary>Binds a weighted QK norm operand when the learned tensor
    /// exists. The pair is symmetric in the reference — one without the
    /// other is a defect this build refuses. Its width — one head, or the
    /// whole projection (OLMo 2) — is read from the tensor's shape.</summary>
    private static NormOp? BindOptionalQkNorm(
        OperandStore store, string stackId, int layer, LayerRoleMap roles, string role,
        AttentionSurface attnSurface, NormSurface normSurface, HeadGeometry geometry)
    {
        string otherRole = role == TensorRoles.QNorm ? TensorRoles.KNorm : TensorRoles.QNorm;
        string? name = RoleTensor(store, stackId, layer, roles, role);
        string? other = RoleTensor(store, stackId, layer, roles, otherRole);
        if ((name is null) != (other is null))
        {
            throw new ContainerException(
                $"operand closure: layer {layer}: weighted QK norm pair is asymmetric " +
                $"('{role}' present: {name is not null}, '{otherRole}' present: {other is not null})");
        }
        if (name is null)
        {
            return null;
        }
        int width = checked((int)store.ShapeOf(stackId, name)[0]);
        int heads = role == TensorRoles.QNorm ? attnSurface.NumQHeads : geometry.NumKvHeads;
        if (width != geometry.HeadDim && width != heads * geometry.HeadDim)
        {
            throw new ContainerException(
                $"layer {layer}: '{name}' has width {width} — neither one head ({geometry.HeadDim}) nor the projection ({heads * geometry.HeadDim})");
        }
        return new NormOp
        {
            Weight = new OperandRef(stackId, name),
            Kind = NormType.RmsNorm,
            Eps = normSurface.Pre.Eps,
            WeightOffset = attnSurface.QkNormWeightOffset,
            Width = width,
        };
    }

    /// <summary>Builds the linear-attention operator (GatedDeltaNet) for a
    /// linear layer. Geometry comes from the persisted linear surface; the
    /// tensor names are the GatedDeltaNet's (linear_attn.in_proj_qkv, conv1d, A_log, …).</summary>
    private static LinearAttentionOp BuildLinearAttention(
        OperandStore store, string stackId, int layer,
        ExecutionSurface surface, NormSurface normSurface, int hiddenSize)
    {
        if (surface.LinearAttention is not { } json)
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: operator 'linear_attention' declared but no linear attention surface was persisted");
        }

        int KeyHeads = Int(json, "key_heads") ?? throw new UnsupportedOperatorException($"layer {layer}: linear surface missing 'key_heads'");
        int KeyHeadDim = Int(json, "key_head_dim") ?? throw new UnsupportedOperatorException($"layer {layer}: linear surface missing 'key_head_dim'");
        int ValueHeads = Int(json, "value_heads") ?? throw new UnsupportedOperatorException($"layer {layer}: linear surface missing 'value_heads'");
        int ValueHeadDim = Int(json, "value_head_dim") ?? throw new UnsupportedOperatorException($"layer {layer}: linear surface missing 'value_head_dim'");
        int ConvKernel = Int(json, "conv_kernel") ?? throw new UnsupportedOperatorException($"layer {layer}: linear surface missing 'conv_kernel'");

        string[] operands =
        {
            "in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight",
            "conv1d.weight", "A_log", "dt_bias", "norm.weight", "out_proj.weight",
        };
        foreach (var name in operands)
        {
            Require(store, stackId, $"{layer}.linear_attn.{name}", layer, $"linear attention ({name})");
        }

        return new LinearAttentionOp
        {
            InProjQkv = new OperandRef(stackId, $"{layer}.linear_attn.in_proj_qkv.weight"),
            InProjZ = new OperandRef(stackId, $"{layer}.linear_attn.in_proj_z.weight"),
            InProjA = new OperandRef(stackId, $"{layer}.linear_attn.in_proj_a.weight"),
            InProjB = new OperandRef(stackId, $"{layer}.linear_attn.in_proj_b.weight"),
            Conv1d = new OperandRef(stackId, $"{layer}.linear_attn.conv1d.weight"),
            ALog = new OperandRef(stackId, $"{layer}.linear_attn.A_log"),
            DtBias = new OperandRef(stackId, $"{layer}.linear_attn.dt_bias"),
            NormWeight = new OperandRef(stackId, $"{layer}.linear_attn.norm.weight"),
            OutProj = new OperandRef(stackId, $"{layer}.linear_attn.out_proj.weight"),
            NumKHeads = KeyHeads,
            HeadKDim = KeyHeadDim,
            NumVHeads = ValueHeads,
            HeadVDim = ValueHeadDim,
            ConvKernel = ConvKernel,
            HiddenSize = hiddenSize,
            NormEps = normSurface.Pre.Eps,
            DeltaSteps = Int(json, "delta_steps") ?? 1,
            GateBeforeNorm = json.TryGetProperty("gate_before_norm", out var gateFirst) && gateFirst.ValueKind == System.Text.Json.JsonValueKind.True,
            SigmoidGate = (json.TryGetProperty("gate_activation", out var gateAct) ? gateAct.GetString() : null) switch
            {
                null or "silu" => false,
                "sigmoid" => true,
                var other => throw new UnsupportedOperatorException(
                    $"layer {layer}: gated-norm activation '{other}' has no managed implementation"),
            },
        };

        static int? Int(System.Text.Json.JsonElement json, string name) =>
            json.ValueKind == System.Text.Json.JsonValueKind.Object &&
            json.TryGetProperty(name, out var v) && v.ValueKind == System.Text.Json.JsonValueKind.Number
                ? v.GetInt32()
                : null;
    }

    private static ConvOp BuildConv(
        OperandStore store, string stackId, int layer,
        ExecutionSurface surface, int hiddenSize)
    {
        // Short-conv tensor names: conv.in_proj, conv.conv, conv.out_proj
        string inProjName = $"{layer}.conv.in_proj.weight";
        string convWeightName = $"{layer}.conv.conv.weight";
        string convBiasName = $"{layer}.conv.conv.bias";
        string outProjName = $"{layer}.conv.out_proj.weight";

        Require(store, stackId, inProjName, layer, "conv in_proj");
        Require(store, stackId, convWeightName, layer, "conv weight");
        Require(store, stackId, outProjName, layer, "conv out_proj");

        // Conv bias is optional — try to resolve, null if missing
        OperandRef? convBias = null;
        try
        {
            store.Resolve(stackId, convBiasName);
            convBias = new OperandRef(stackId, convBiasName);
        }
        catch
        {
            // Bias not present — that's OK
        }

        // Depthwise conv over hidden channels; the kernel width (LFM2: 3,
        // LFM3: 7) is the weight's last dim, [hidden, 1, K] or [hidden, K].
        int convDim = hiddenSize;
        var convShape = store.ShapeOf(stackId, convWeightName);
        int convKernel = checked((int)convShape[^1]);
        if (convShape[0] != convDim)
        {
            throw new ContainerException(
                $"layer {layer}: conv weight has {convShape[0]} channels, hidden size is {convDim}");
        }
        var inShape = store.ShapeOf(stackId, inProjName);
        if (inShape[0] != 3L * convDim)
        {
            throw new ContainerException(
                $"layer {layer}: conv in_proj has {inShape[0]} rows — the gated short conv needs 3×hidden (B, C, x)");
        }

        return new ConvOp
        {
            InProj = new OperandRef(stackId, inProjName),
            ConvWeight = new OperandRef(stackId, convWeightName),
            ConvBias = convBias,
            OutProj = new OperandRef(stackId, outProjName),
            ConvDim = convDim,
            KernelSize = convKernel,
            HiddenSize = hiddenSize,
        };
    }

    private static LayerFfn? BuildFfn(OperandStore store, string stackId, int layer, FfnSurface ffnSurface, LayerRoleMap roles, int hiddenSize, NormSurface normSurface)
    {
        if (ffnSurface.Moe is { PackedExperts: true } packed)
        {
            return BindPackedExperts(store, stackId, layer, ffnSurface, packed, roles, hiddenSize);
        }
        if (ffnSurface.Moe is { } routedMoe && roles.Experts is { } experts)
        {
            // Routed where this layer's own tensors include the router; a
            // dense layer in the same stack (Qwen3-MoE's mlp_only_layers)
            // falls through to the dense FFN below.
            string routerName = $"{layer}.{roles.Name(TensorRoles.Router)}";
            if (store.ContainsTensor(stackId, routerName))
            {
                for (int e = 0; e < routedMoe.Experts; e++)
                {
                    if (experts.Gate is { } g)
                    {
                        Require(store, stackId, $"{layer}.{experts.Name(e, g)}", layer, $"expert {e} gate");
                    }
                    Require(store, stackId, $"{layer}.{experts.Name(e, experts.Up)}", layer, $"expert {e} up");
                    Require(store, stackId, $"{layer}.{experts.Name(e, experts.Down)}", layer, $"expert {e} down");
                }
                if (experts.Gate is null)
                {
                    throw new UnsupportedOperatorException($"layer {layer}: ungated experts have no managed implementation");
                }
                var sharedUp = RoleOperand(store, stackId, layer, roles, TensorRoles.SharedUp);
                var sharedDown = RoleOperand(store, stackId, layer, roles, TensorRoles.SharedDown);
                DenseFfnOp? shared = null;
                if (sharedUp is not null && sharedDown is not null)
                {
                    shared = new DenseFfnOp
                    {
                        Gate = RoleOperand(store, stackId, layer, roles, TensorRoles.SharedGate),
                        Up = sharedUp,
                        Down = sharedDown,
                        Activation = ffnSurface.Activation,
                        IntermediateSize = (int)store.ShapeOf(stackId, sharedUp.TensorName)[0],
                        HiddenSize = hiddenSize,
                    };
                }
                return new LayerFfn
                {
                    Routed = new RoutedFfnOp
                    {
                        Router = new OperandRef(stackId, routerName),
                        NumExperts = routedMoe.Experts,
                        TopK = routedMoe.TopK,
                        ExpertIntermediateSize = routedMoe.ExpertIntermediateSize,
                        HiddenSize = hiddenSize,
                        Activation = ffnSurface.Activation,
                        RoutingPolicy = routedMoe.RoutingPolicy,
                        ExpertGatePrefix = $"{layer}.{experts.Prefix}",
                        ExpertUpPrefix = $"{layer}.{experts.Prefix}",
                        ExpertDownPrefix = $"{layer}.{experts.Prefix}",
                        ExpertGateStem = experts.Gate,
                        ExpertUpStem = experts.Up,
                        ExpertDownStem = experts.Down,
                        RouterInputNormEps = routedMoe.RouterInputNorm ? normSurface.Pre.Eps : null,
                        RouterScale = RoleOperand(store, stackId, layer, roles, TensorRoles.RouterScale),
                        ExpertScale = RoleOperand(store, stackId, layer, roles, TensorRoles.ExpertScale),
                        Hybrid = routedMoe.Hybrid
                            ? new HybridFfn
                            {
                                Dense = BuildDenseFfn(store, stackId, layer, ffnSurface, roles, hiddenSize)
                                        ?? throw new ContainerException($"layer {layer}: experts beside a dense FFN, but the layer carries none"),
                                DenseOut = BindRoleNorm(store, stackId, layer, roles, TensorRoles.DenseOut, normSurface.Post!, hiddenSize),
                                RoutedIn = BindRoleNorm(store, stackId, layer, roles, TensorRoles.RoutedIn, normSurface.Post!, hiddenSize),
                                RoutedOut = BindRoleNorm(store, stackId, layer, roles, TensorRoles.RoutedOut, normSurface.Post!, hiddenSize),
                            }
                            : null,
                        SharedExpert = shared,
                        SharedExpertGate = shared is null ? null : RoleOperand(store, stackId, layer, roles, TensorRoles.SharedExpertGate),
                    },
                };
            }
        }
        else if (ffnSurface.Moe is { } moe && (store.ContainsTensor(stackId, $"{layer}.mlp.router.weight") ||
                                                !store.ContainsTensor(stackId, $"{layer}.mlp.down_proj.weight")))
        {
            // Containers judged before expert roles existed name the AMQL layout. A
            // layer that kept its dense FFN and has no router (moe-merge routes only
            // the layers its experts changed) falls through to the dense FFN below.
            Require(store, stackId, $"{layer}.mlp.router.weight", layer, "moe router");
            var routed = new RoutedFfnOp
            {
                Router = new OperandRef(stackId, $"{layer}.mlp.router.weight"),
                NumExperts = moe.Experts,
                TopK = moe.TopK,
                ExpertIntermediateSize = moe.ExpertIntermediateSize,
                HiddenSize = hiddenSize,
                Activation = ffnSurface.Activation,
                RoutingPolicy = moe.RoutingPolicy,
                ExpertGatePrefix = $"{layer}.mlp.experts.",
                ExpertUpPrefix = $"{layer}.mlp.experts.",
                ExpertDownPrefix = $"{layer}.mlp.experts.",
            };
            for (int e = 0; e < moe.Experts; e++)
            {
                Require(store, stackId, $"{layer}.mlp.experts.{e}.gate_proj.weight", layer, "expert gate");
                Require(store, stackId, $"{layer}.mlp.experts.{e}.up_proj.weight", layer, "expert up");
                Require(store, stackId, $"{layer}.mlp.experts.{e}.down_proj.weight", layer, "expert down");
            }
            return new LayerFfn { Routed = routed };
        }

        return BuildDenseFfn(store, stackId, layer, ffnSurface, roles, hiddenSize) is { } dense ? new LayerFfn { Dense = dense } : null;
    }

    private static DenseFfnOp? BuildDenseFfn(OperandStore store, string stackId, int layer, FfnSurface ffnSurface, LayerRoleMap roles, int hiddenSize)
    {
        // Gated or plain is the checkpoint's shape: a gate projection exists or not.
        var gate = RoleOperand(store, stackId, layer, roles, TensorRoles.Gate);
        var up = RoleOperand(store, stackId, layer, roles, TensorRoles.Up);
        var down = RoleOperand(store, stackId, layer, roles, TensorRoles.Down);
        if (up is null && down is null && gate is null)
        {
            return null; // a layer with no FFN at all
        }
        if (up is null || down is null)
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: the FFN is incomplete (up: {up is not null}, down: {down is not null})");
        }
        return new DenseFfnOp
        {
            Gate = gate,
            Up = up,
            Down = down,
            GateBias = RoleOperand(store, stackId, layer, roles, TensorRoles.Gate, "bias"),
            UpBias = RoleOperand(store, stackId, layer, roles, TensorRoles.Up, "bias"),
            DownBias = RoleOperand(store, stackId, layer, roles, TensorRoles.Down, "bias"),
            Activation = ffnSurface.Activation,
            IntermediateSize = ffnSurface.IntermediateSize,
            HiddenSize = hiddenSize,
        };
    }

    private static EmbeddingOp? BuildEmbedding(OperandStore store, LogicalObject? embedObj, ExecutionSurface surface, int hiddenSize)
    {
        if (embedObj is null)
        {
            return null;
        }
        string table = surface.Head?.EmbeddingWeight ?? "weight";
        Require(store, embedObj.Id, table, 0, "embedding table");
        OperandRef? normWeight = null;
        if (surface.Head?.EmbeddingNorm is { Weight: { } weightName })
        {
            Require(store, embedObj.Id, weightName, 0, "embedding norm weight");
            normWeight = new OperandRef(embedObj.Id, weightName);
        }
        return new EmbeddingOp
        {
            Table = new OperandRef(embedObj.Id, table),
            VocabSize = surface.Head?.VocabSize ?? 0,
            HiddenSize = hiddenSize,
            Norm = surface.Head?.EmbeddingNorm,
            NormWeight = normWeight,
            Scale = surface.Head?.EmbedScale,
        };
    }

    private static OutputOp? BuildOutput(OperandStore store, LogicalObject? embedObj, LogicalObject? headObj, ExecutionSurface surface, int hiddenSize)
    {
        var headSurface = surface.Head;
        if (headObj is null || headSurface is null)
        {
            return null;
        }
        if (headSurface.UnpaddedVocabSize is { } unpadded && (unpadded <= 0 || unpadded > headSurface.VocabSize))
        {
            throw new ContainerException($"head surface: {unpadded} unpadded tokens of a {headSurface.VocabSize}-row vocabulary");
        }
        if (headSurface.ReadoutRows is { } answers)
        {
            if (answers < 2 || headSurface.HeadReusesEmbedding)
            {
                throw new ContainerException($"head surface: a readout of {answers} rows{(headSurface.HeadReusesEmbedding ? " tied to the embedding" : "")}");
            }
            Require(store, headObj.Id, "weight", 0, "readout");
            return new OutputOp
            {
                Projection = new OperandRef(headObj.Id, "weight"),
                VocabSize = answers,
                HiddenSize = hiddenSize,
                Multiplier = headSurface.OutputMultiplier,
                Readout = true,
            };
        }
        int scored = headSurface.UnpaddedVocabSize ?? headSurface.VocabSize;
        int? tableRows = scored < headSurface.VocabSize ? headSurface.VocabSize : null;
        if (headSurface.HeadReusesEmbedding)
        {
            var embed = embedObj ?? throw new ContainerException(
                "head surface reuses the embedding, but this component owns no embedding object");
            string table = headSurface.EmbeddingWeight ?? "weight";
            Require(store, embed.Id, table, 0, "embedding table (tied head)");
            return new OutputOp
            {
                Projection = new OperandRef(embed.Id, table),
                VocabSize = scored,
                TableRows = tableRows,
                HiddenSize = hiddenSize,
                ReusesEmbedding = true,
                Multiplier = headSurface.OutputMultiplier,
                LogitSoftcapping = headSurface.FinalLogitSoftcapping,
            };
        }

        Require(store, headObj.Id, "weight", 0, "output head");
        return new OutputOp
        {
            Projection = new OperandRef(headObj.Id, "weight"),
            VocabSize = scored,
            TableRows = tableRows,
            HiddenSize = hiddenSize,
            ReusesEmbedding = false,
            Multiplier = headSurface.OutputMultiplier,
            LogitSoftcapping = headSurface.FinalLogitSoftcapping,
        };
    }

    // ── gated residual, block-sparse attention indexer, n-gram embedding ──

    /// <summary>A gated-residual layer: no norm sites; a gated residual around the mixer
    /// and around the FFN, and on its listed layers the n-gram embedding.</summary>
    private static LayerPlan BuildHyperLayer(
        OperandStore store, string stackId, int layer, AttentionLayerPolicy policy, ExecutionSurface surface,
        FfnSurface ffnSurface, NormSurface normSurface, LayerRoleMap roles, int hiddenSize, HyperConnectionSurface hyper,
        bool softmax, bool linear, bool conv, string ngramOwner)
    {
        if (conv)
        {
            throw new UnsupportedOperatorException($"layer {layer}: a short-conv layer inside a gated residual has no managed implementation");
        }
        if (surface.ParallelResidual)
        {
            throw new ContainerException($"layer {layer}: a gated residual over a parallel block is not a judged shape");
        }
        foreach (var role in new[] { TensorRoles.AttnIn, TensorRoles.AttnOut, TensorRoles.FfnIn, TensorRoles.FfnOut })
        {
            if (RoleTensor(store, stackId, layer, roles, role) is { } stray)
            {
                throw new ContainerException($"layer {layer}: '{stray}' is a layer norm, but a gated-residual layer has none");
            }
        }
        var ffn = BuildFfn(store, stackId, layer, ffnSurface, roles, hiddenSize, normSurface)
            ?? throw new ContainerException($"layer {layer}: a gated-residual layer implies an FFN, and the segment carries none");

        NgramEmbeddingOp? ngram = null;
        if (surface.NgramEmbedding is { } ng && ng.Layers.ToList().IndexOf(layer) is var pleIndex and >= 0)
        {
            ngram = BindNgram(store, ngramOwner, layer, ng, pleIndex, hyper.Streams, normSurface.Pre, hiddenSize);
        }

        return new LayerPlan
        {
            Attention = softmax ? BuildSoftmaxAttention(store, stackId, layer, policy, surface, normSurface, roles) : null,
            LinearAttention = linear ? BuildLinearAttention(store, stackId, layer, surface, normSurface, hiddenSize) : null,
            Ffn = ffn,
            MixerHyperConnection = BindHyperConnection(store, stackId, $"{layer}.attn_hyper_connection.", hyper, normSurface.Pre, hiddenSize,
                inject: true, layer),
            FfnHyperConnection = BindHyperConnection(store, stackId, $"{layer}.mlp_hyper_connection.", hyper, normSurface.Pre, hiddenSize,
                inject: true, layer),
            Ngram = ngram,
        };
    }

    private static HyperConnectionOp BindHyperConnection(OperandStore store, string objectId, string prefix,
        HyperConnectionSurface hyper, NormSpec spec, int hiddenSize, bool inject, int layer)
    {
        if (spec.Kind != NormType.RmsNorm)
        {
            throw new UnsupportedOperatorException($"layer {layer}: a gated residual over a {spec.Kind} has no managed implementation");
        }
        long width = (long)hyper.Streams * hiddenSize;
        OperandRef Shaped(string stem, params long[] shape)
        {
            string name = prefix + stem;
            Require(store, objectId, name, layer, "gated residual");
            var actual = store.ShapeOf(objectId, name);
            if (!actual.SequenceEqual(shape))
            {
                throw new ContainerException(
                    $"operand closure: '{objectId}/{name}' has shape [{string.Join(", ", actual)}], the gated residual needs [{string.Join(", ", shape)}]");
            }
            return new OperandRef(objectId, name);
        }
        return new HyperConnectionOp
        {
            Norm = Shaped("hc_norm.weight", width),
            Down = Shaped("input_mix_weight_down.weight", hyper.Lowrank, width),
            Up = Shaped("input_mix_weight_up.weight", width, hyper.Lowrank),
            Inject = inject ? Shaped("block_inject_weight.weight", hyper.Streams, width) : null,
            Streams = hyper.Streams,
            Lowrank = hyper.Lowrank,
            HiddenSize = hiddenSize,
            Eps = spec.Eps,
            NormWeightOffset = spec.WeightOffset,
        };
    }

    private static SparseIndexerOp BindIndexer(OperandStore store, string stackId, int layer, SparseAttentionSurface sparse,
        PositionPolicy attentionPosition, AttentionSurface attnSurface, NormSurface normSurface)
    {
        string prefix = $"{layer}.self_attn.indexer.";
        var qk = Shaped("index_qk_proj.weight", (long)(sparse.Heads + sparse.KvHeads) * sparse.HeadDim, -1);
        var qNorm = Shaped("q_layernorm.weight", sparse.HeadDim);
        var kNorm = Shaped("k_layernorm.weight", sparse.HeadDim);
        if (sparse.KvHeads != 1)
        {
            throw new UnsupportedOperatorException($"layer {layer}: a sparse-attention indexer with {sparse.KvHeads} key heads has no managed implementation");
        }
        if (sparse.CompressRatio <= 0 || sparse.Budget % sparse.CompressRatio != 0)
        {
            throw new ContainerException($"layer {layer}: sparse-attention budget {sparse.Budget} is not a whole number of {sparse.CompressRatio}-token blocks");
        }
        // The indexer rotates the same leading dims, at the same frequencies,
        // as the attention: the attention's rotary width over the indexer head.
        PositionPolicy position = attentionPosition switch
        {
            PositionNone none => none,
            PositionRope rope => new PositionPartialRope
            {
                Theta = rope.Theta, Scaling = rope.Scaling, Mrope = rope.Mrope,
                RotaryFactor = (double)attnSurface.HeadDim / sparse.HeadDim,
            },
            PositionPartialRope partial => new PositionPartialRope
            {
                Theta = partial.Theta, Scaling = partial.Scaling, Mrope = partial.Mrope,
                RotaryFactor = (double)partial.RotaryWidth(attnSurface.HeadDim) / sparse.HeadDim,
            },
            var other => throw new UnsupportedOperatorException(
                $"layer {layer}: a sparse-attention indexer under position policy '{other.GetType().Name}' has no managed implementation"),
        };
        if (position is PositionPartialRope p && (p.RotaryFactor > 1.0 || p.RotaryWidth(sparse.HeadDim) % 2 != 0))
        {
            throw new ContainerException($"layer {layer}: the attention's rotary width does not fit the sparse-attention indexer's head of {sparse.HeadDim}");
        }
        return new SparseIndexerOp
        {
            QkProj = qk,
            QNorm = qNorm,
            KNorm = kNorm,
            Heads = sparse.Heads,
            HeadDim = sparse.HeadDim,
            Budget = sparse.Budget,
            CompressRatio = sparse.CompressRatio,
            Eps = normSurface.Pre.Eps,
            NormWeightOffset = attnSurface.QkNormWeightOffset,
            Position = position,
            RopeInterleaved = attnSurface.RopeInterleaved,
        };

        OperandRef Shaped(string stem, params long[] shape)
        {
            string name = prefix + stem;
            Require(store, stackId, name, layer, "sparse-attention indexer");
            var actual = store.ShapeOf(stackId, name);
            if (actual.Length != shape.Length || actual.Zip(shape).Any(d => d.Second >= 0 && d.First != d.Second))
            {
                throw new ContainerException(
                    $"operand closure: '{stackId}/{name}' has shape [{string.Join(", ", actual)}], the sparse-attention indexer needs [{string.Join(", ", shape)}]");
            }
            return new OperandRef(stackId, name);
        }
    }

    private static NgramEmbeddingOp BindNgram(OperandStore store, string stackId, int layer, NgramEmbeddingSurface surface,
        int pleIndex, int streams, NormSpec spec, int hiddenSize)
    {
        string prefix = $"{layer}.ple.";
        // Without a conv after the gate (kernel 0) there are no conv tensors: their
        // operands then name the key norm and are never read.
        bool conv = surface.ConvKernel > 0;
        foreach (var stem in new[] { "key_proj.weight", "value_proj.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight", "conv1d.weight" })
        {
            if (conv || !stem.Contains("conv", StringComparison.Ordinal))
            {
                Require(store, stackId, prefix + stem, layer, "n-gram embedding");
            }
        }
        if (surface.TokenClasses)
        {
            Require(store, stackId, "ple.token_class", layer, "n-gram token classes");
        }
        if (surface.NgramHeads <= 0 || surface.EmbedDim % surface.NgramHeads != 0)
        {
            throw new ContainerException($"layer {layer}: the n-gram embedding width {surface.EmbedDim} does not split over {surface.NgramHeads} heads");
        }
        var shards = new List<OperandRef>(surface.Shards);
        var starts = new List<long>(surface.Shards);
        long rows = 0;
        int rowWidth = surface.EmbedDim / surface.NgramHeads;
        for (int i = 0; i < surface.Shards; i++)
        {
            string name = $"{prefix}ple_embedding.ngram_embedding.shard_{i}.weight";
            Require(store, stackId, name, layer, $"n-gram table shard {i}");
            var shape = store.ShapeOf(stackId, name);
            if (shape.Length != 2 || shape[1] != rowWidth)
            {
                throw new ContainerException($"operand closure: '{name}' is not a [rows, {rowWidth}] slice of the n-gram table");
            }
            shards.Add(new OperandRef(stackId, name));
            starts.Add(rows);
            rows += shape[0];
        }
        long needed = NgramHashing.For(surface, pleIndex).PaddedRows;
        if (rows != needed)
        {
            throw new ContainerException($"layer {layer}: the n-gram shards hold {rows} rows, the hash heads need {needed}");
        }
        return new NgramEmbeddingOp
        {
            Surface = surface,
            PleIndex = pleIndex,
            Shards = shards,
            ShardStarts = starts,
            KeyProj = new OperandRef(stackId, prefix + "key_proj.weight"),
            ValueProj = new OperandRef(stackId, prefix + "value_proj.weight"),
            NormKey = new OperandRef(stackId, prefix + "norm_key.weight"),
            NormQuery = new OperandRef(stackId, prefix + "norm_query.weight"),
            NormConv = new OperandRef(stackId, prefix + (conv ? "norm_conv.weight" : "norm_key.weight")),
            Conv = new OperandRef(stackId, prefix + (conv ? "conv1d.weight" : "norm_key.weight")),
            TokenClass = surface.TokenClasses ? new OperandRef(stackId, "ple.token_class") : null,
            Streams = streams,
            HiddenSize = hiddenSize,
            Eps = spec.Eps,
            NormWeightOffset = spec.WeightOffset,
        };
    }

    private static OperandRef Bound(OperandStore store, string objectId, string tensorName)
    {
        Require(store, objectId, tensorName, -1, "norm");
        return new OperandRef(objectId, tensorName);
    }

    private static void Require(OperandStore store, string objectId, string tensorName, int layer, string what)
    {
        if (!store.ContainsTensor(objectId, tensorName))
        {
            string layerLabel = layer >= 0 ? $"layer {layer}: " : string.Empty;
            throw new ContainerException(
                $"operand closure: {layerLabel}surface implies '{objectId}/{tensorName}' ({what}) " +
                "but the segment carries no such tensor");
        }
    }
}
