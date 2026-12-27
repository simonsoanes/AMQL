using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// Binding of a multi-stream residual with static gates
/// (<see cref="StreamResidualSurface"/>): each layer's sites, its mixer, and its
/// FFN — dense, routed experts in a latent width, or none. Tensor names are
/// the ones the surfaces document; nothing is judged from a family.
/// </summary>
public static partial class Planner
{
    private static LayerPlan BuildStreamLayer(OperandStore store, string stackId, int layer, AttentionLayerPolicy policy,
        ExecutionSurface surface, AttentionSurface attnSurface, FfnSurface ffnSurface, NormSurface normSurface, int hiddenSize,
        StreamResidualSurface streams)
    {
        bool linear = policy.Operator == LayerOperators.LinearAttention;
        bool softmax = policy.Operator == LayerOperators.Softmax;
        if (!linear && !softmax)
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: operator '{policy.Operator}' under a stream residual has no managed implementation");
        }
        if (surface.HyperConnections is not null || surface.ParallelResidual || surface.NgramEmbedding is not null ||
            surface.DepthLoop is not null || surface.BlockResidual is not null || surface.ResidualConv is not null ||
            surface.SparseAttention is not null)
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: a stream residual beside another residual form, a depth loop, an n-gram embedding or block-sparse attention is not a judged shape");
        }
        if (streams.Streams < 1 || streams.MaxForget is < 0 or > 1)
        {
            throw new ContainerException($"stream residual: {streams.Streams} streams, max_forget {streams.MaxForget}");
        }

        bool mixerOnly = streams.MixerOnlyLayers?.Contains(layer) ?? false;
        bool routed = store.ContainsTensor(stackId, $"{layer}.experts.router.weight");
        bool dense = store.ContainsTensor(stackId, $"{layer}.ffn.up.weight");
        if (mixerOnly ? routed || dense : routed == dense)
        {
            throw new ContainerException(mixerOnly
                ? $"layer {layer}: listed as a mixer alone, but the segment carries an FFN for it"
                : $"layer {layer}: the segment carries {(routed ? "both a dense FFN and routed experts" : "no FFN")}, and the layer is not listed as a mixer alone");
        }

        AttentionOp? attention = null;
        if (softmax)
        {
            if (policy.Position is not PositionNone)
            {
                throw new UnsupportedOperatorException(
                    $"layer {layer}: a positional rotation on softmax attention under a stream residual has no managed implementation");
            }
            int heads = attnSurface.NumQHeads;
            int kvHeads = policy.Geometry?.NumKvHeads ?? attnSurface.NumKvHeads;
            int headDim = policy.Geometry?.HeadDim ?? attnSurface.HeadDim;
            attention = new AttentionOp
            {
                NumQHeads = heads,
                NumKvHeads = kvHeads,
                HeadDim = headDim,
                ScoreScale = attnSurface.ScoreScale,
                Position = policy.Position,
                QProj = Shaped(store, stackId, $"{layer}.attn.q.weight", layer, heads * headDim, hiddenSize),
                KProj = Shaped(store, stackId, $"{layer}.attn.k.weight", layer, kvHeads * headDim, hiddenSize),
                VProj = Shaped(store, stackId, $"{layer}.attn.v.weight", layer, kvHeads * headDim, hiddenSize),
                OProj = Shaped(store, stackId, $"{layer}.attn.o.weight", layer, hiddenSize, heads * headDim),
                TokenIndexer = BindTokenIndexer(store, stackId, layer, surface.TokenIndexer, hiddenSize),
            };
        }

        LayerFfn? ffn = null;
        StreamLatentExpertsOp? experts = null;
        if (routed)
        {
            experts = BindLatentExperts(store, stackId, layer, ffnSurface, normSurface.Post ?? normSurface.Pre, hiddenSize);
        }
        else if (dense)
        {
            ffn = new LayerFfn { Dense = UngatedDense(store, stackId, $"{layer}.ffn", layer, ffnSurface, ffnSurface.IntermediateSize, hiddenSize) };
        }

        return new LayerPlan
        {
            Attention = attention,
            LinearAttention = linear ? BuildLinearAttention(store, stackId, layer, surface, normSurface, hiddenSize) : null,
            Ffn = ffn,
            StreamResidual = new StreamResidualLayerOp
            {
                Mixer = BindStreamSite(store, stackId, $"{layer}.mixer_streams.", layer, streams, normSurface.Pre, hiddenSize, writes: true),
                Ffn = mixerOnly
                    ? null
                    : BindStreamSite(store, stackId, $"{layer}.ffn_streams.", layer, streams, normSurface.Post ?? normSurface.Pre, hiddenSize, writes: true),
                ExpertRead = routed
                    ? BindStreamSite(store, stackId, $"{layer}.expert_streams.", layer, streams, normSurface.Post ?? normSurface.Pre, hiddenSize, writes: false)
                    : null,
                LatentExperts = experts,
            },
        };
    }

    /// <summary>The read that narrows the streams under the final norm.</summary>
    private static StreamSiteOp BindFinalRead(OperandStore store, string finalNormId, StreamResidualSurface streams, NormOp finalNorm)
    {
        Require(store, finalNormId, "streams.read_logit", -1, "final stream read");
        ExpectCount(store, finalNormId, "streams.read_logit", streams.Streams);
        return new StreamSiteOp
        {
            ReadLogit = new OperandRef(finalNormId, "streams.read_logit"),
            Norm = finalNorm,
            Streams = streams.Streams,
            HiddenSize = finalNorm.Width,
        };
    }

    private static StreamSiteOp BindStreamSite(OperandStore store, string stackId, string prefix, int layer,
        StreamResidualSurface streams, NormSpec spec, int hiddenSize, bool writes)
    {
        Require(store, stackId, prefix + "read_logit", layer, "stream read gate");
        Require(store, stackId, prefix + "norm.weight", layer, "stream read norm");
        ExpectCount(store, stackId, prefix + "read_logit", streams.Streams);
        OperandRef? write = null, retention = null;
        if (writes)
        {
            Require(store, stackId, prefix + "write_logit", layer, "stream write gate");
            ExpectCount(store, stackId, prefix + "write_logit", streams.Streams);
            write = new OperandRef(stackId, prefix + "write_logit");
            if (store.ContainsTensor(stackId, prefix + "retention_logit"))
            {
                ExpectCount(store, stackId, prefix + "retention_logit", streams.Streams);
                retention = new OperandRef(stackId, prefix + "retention_logit");
            }
        }
        return new StreamSiteOp
        {
            ReadLogit = new OperandRef(stackId, prefix + "read_logit"),
            Norm = NormOp.From(new OperandRef(stackId, prefix + "norm.weight"), spec, hiddenSize),
            WriteLogit = write,
            RetentionLogit = retention,
            Streams = streams.Streams,
            HiddenSize = hiddenSize,
            MaxForget = streams.MaxForget,
        };
    }

    private static DenseFfnOp UngatedDense(OperandStore store, string stackId, string prefix, int layer, FfnSurface ffnSurface,
        int intermediate, int hiddenSize)
    {
        if (ffnSurface.FfnType != FfnType.Dense)
        {
            throw new UnsupportedOperatorException($"layer {layer}: a gated FFN under a stream residual has no managed implementation");
        }
        if (ffnSurface.Activation == Activation.ClampedReluSquared && ffnSurface.ActivationClamp is not > 0)
        {
            throw new ContainerException($"layer {layer}: a clamped squared ReLU without a positive clamp");
        }
        return new DenseFfnOp
        {
            Up = Shaped(store, stackId, prefix + ".up.weight", layer, intermediate, hiddenSize),
            Down = Shaped(store, stackId, prefix + ".down.weight", layer, hiddenSize, intermediate),
            Activation = ffnSurface.Activation,
            ActivationClamp = ffnSurface.ActivationClamp,
            IntermediateSize = intermediate,
            HiddenSize = hiddenSize,
        };
    }

    private static StreamLatentExpertsOp BindLatentExperts(OperandStore store, string stackId, int layer, FfnSurface ffnSurface, NormSpec latentNorm,
        int hiddenSize)
    {
        if (ffnSurface.Moe is not { LatentSize: { } latent } moe)
        {
            throw new ContainerException($"layer {layer}: the segment carries routed experts, the surface describes none in a latent width");
        }
        if (ffnSurface.FfnType != FfnType.Dense)
        {
            throw new UnsupportedOperatorException($"layer {layer}: gated experts in a latent width have no managed implementation");
        }
        if (moe.RoutingPolicy != ExpertRoutingPolicy.SigmoidNormalisedOverSelected || moe.Hybrid || moe.RouterInputNorm)
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: experts in a latent width are routed by sigmoid scores normalised over the chosen ones; " +
                $"'{moe.RoutingPolicy}', a dense FFN beside them or a router input norm has no managed implementation");
        }
        if (ffnSurface.Activation == Activation.ClampedReluSquared && ffnSurface.ActivationClamp is not > 0)
        {
            throw new ContainerException($"layer {layer}: a clamped squared ReLU without a positive clamp");
        }
        string p = $"{layer}.experts.";
        int experts = moe.Experts, width = moe.ExpertIntermediateSize;
        bool selectionBias = store.ContainsTensor(stackId, p + "router.selection_bias");
        if (selectionBias != moe.SelectionBias)
        {
            throw new ContainerException(
                $"layer {layer}: the surface {(moe.SelectionBias ? "declares" : "declares no")} selection bias, the segment {(selectionBias ? "carries one" : "carries none")}");
        }
        if (selectionBias)
        {
            ExpectCount(store, stackId, p + "router.selection_bias", experts);
        }
        bool shared = store.ContainsTensor(stackId, p + "shared.up.weight");
        return new StreamLatentExpertsOp
        {
            Router = Shaped(store, stackId, p + "router.weight", layer, experts, hiddenSize),
            SelectionBias = selectionBias ? new OperandRef(stackId, p + "router.selection_bias") : null,
            LatentDown = Shaped(store, stackId, p + "latent_down.weight", layer, latent, hiddenSize),
            LatentNorm = NormOp.From(Shaped(store, stackId, p + "latent_norm.weight", layer, latent), latentNorm, latent),
            LatentUp = Shaped(store, stackId, p + "latent_up.weight", layer, hiddenSize, latent),
            Up = Packed(store, stackId, p + "up", layer, experts, width, latent),
            Down = Packed(store, stackId, p + "down", layer, experts, latent, width),
            // The always-on expert's width is its own tensor's.
            Shared = shared
                ? UngatedDense(store, stackId, p + "shared", layer, ffnSurface,
                    checked((int)store.ShapeOf(stackId, p + "shared.up.weight")[0]), hiddenSize)
                : null,
            NumExperts = experts,
            TopK = moe.TopK,
            IntermediateSize = width,
            LatentSize = latent,
            HiddenSize = hiddenSize,
            Activation = ffnSurface.Activation,
            ActivationClamp = ffnSurface.ActivationClamp,
            RoutingPolicy = moe.RoutingPolicy,
            RouteScale = moe.RouteScale ?? 1.0,
        };
    }

    /// <summary>An expert stack with the companion its stored format has (<c>_scale</c>).</summary>
    private static PackedOperand Packed(OperandStore store, string stackId, string name, int layer, int experts, int rows, int cols)
    {
        Shaped(store, stackId, name, layer, experts, rows, cols);
        return new PackedOperand
        {
            Elements = new OperandRef(stackId, name),
            Scale = store.ContainsTensor(stackId, name + "_scale") ? new OperandRef(stackId, name + "_scale") : null,
        };
    }

    private static TokenIndexerOp? BindTokenIndexer(OperandStore store, string stackId, int layer, TokenIndexerSurface? surface, int hiddenSize)
    {
        string p = $"{layer}.attn.indexer.";
        bool present = store.ContainsTensor(stackId, p + "q.weight");
        if (!present)
        {
            return null;
        }
        if (surface is null)
        {
            throw new ContainerException($"layer {layer}: the segment carries a token indexer, the surface describes none");
        }
        if (surface.TopK < 1 || surface.Heads < 1)
        {
            throw new ContainerException($"token indexer: {surface.Heads} heads, top-k {surface.TopK}");
        }
        var layerNorm = new NormSpec { Kind = NormType.LayerNorm, Eps = surface.Eps };
        NormOp Norm(string stem, int width)
        {
            Shaped(store, stackId, p + stem + ".weight", layer, width);
            Shaped(store, stackId, p + stem + ".bias", layer, width);
            return NormOp.From(new OperandRef(stackId, p + stem + ".weight"), layerNorm, width, new OperandRef(stackId, p + stem + ".bias"));
        }
        return new TokenIndexerOp
        {
            Q = Shaped(store, stackId, p + "q.weight", layer, surface.Heads * surface.HeadDim, hiddenSize),
            QInputNorm = Norm("q_in_norm", hiddenSize),
            K = Shaped(store, stackId, p + "k.weight", layer, surface.HeadDim, hiddenSize),
            KNorm = Norm("k_norm", surface.HeadDim),
            HeadWeights = Shaped(store, stackId, p + "head_weights.weight", layer, surface.Heads, hiddenSize),
            Heads = surface.Heads,
            HeadDim = surface.HeadDim,
            TopK = surface.TopK,
            HiddenSize = hiddenSize,
        };
    }

    /// <summary>The operand, required and of exactly this shape.</summary>
    private static OperandRef Shaped(OperandStore store, string objectId, string name, int layer, params long[] shape)
    {
        Require(store, objectId, name, layer, "stream residual operand");
        var found = store.ShapeOf(objectId, name);
        if (!found.SequenceEqual(shape))
        {
            throw new ContainerException(
                $"layer {layer}: '{objectId}/{name}' is [{string.Join(", ", found)}], the surface implies [{string.Join(", ", shape)}]");
        }
        return new OperandRef(objectId, name);
    }

    private static void ExpectCount(OperandStore store, string objectId, string name, int count)
    {
        long found = store.ShapeOf(objectId, name).Aggregate(1L, (a, b) => a * b);
        if (found != count)
        {
            throw new ContainerException($"'{objectId}/{name}' holds {found} values, the surface implies {count}");
        }
    }
}
