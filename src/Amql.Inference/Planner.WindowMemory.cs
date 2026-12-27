using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// Binding of a stack of doubly-stochastic stream sites round window-and-memory
/// attention and clamped routed experts (<see cref="StreamMixSurface"/>,
/// <see cref="WindowMemorySurface"/>). Tensor names are the ones the surfaces
/// document; nothing is judged from a family.
/// </summary>
public static partial class Planner
{
    /// <summary>What the layers share, once the surfaces are known to be ones this build runs together.</summary>
    private static StreamMixStack DescribeStreamMix(ExecutionSurface surface, AttentionSurface attention, NormSurface norms, int hiddenSize, int layers)
    {
        if (surface.StreamMix is not { } mix || surface.WindowMemory is not { } memory)
        {
            throw new UnsupportedOperatorException(
                "doubly-stochastic stream mixing and window-and-memory attention are run together only: the surface states one of them");
        }
        if (surface.HyperConnections is not null || surface.StreamResidual is not null || surface.ParallelResidual || surface.BranchLayers ||
            surface.DepthLoop is not null || surface.StateLoop is not null || surface.BlockResidual is not null || surface.MessageGates is not null ||
            surface.ResidualConv is not null || surface.SparseAttention is not null || surface.TokenIndexer is not null ||
            surface.Diffusion is not null || surface.ResidualScale is not null and not 1.0)
        {
            throw new UnsupportedOperatorException("doubly-stochastic stream mixing beside another residual form, a loop or another attention is not a judged shape");
        }
        if (mix.Streams < 2 || mix.Iterations < 1 || memory.Layers.Count != layers || memory.Window < 1 ||
            memory.RotaryDim % 2 != 0 || memory.RotaryDim > memory.HeadDim || memory.OutputGroups < 1 || memory.Heads % memory.OutputGroups != 0 ||
            attention.NumQHeads != memory.Heads || attention.HeadDim != memory.HeadDim || attention.AttentionBias == true)
        {
            throw new ContainerException("the stream-mix and window-memory surfaces do not describe one stack");
        }
        if (norms.Pre is not { Kind: NormType.RmsNorm, WeightOffset: 0f } || norms.FinalNorm is not { Kind: NormType.RmsNorm })
        {
            throw new UnsupportedOperatorException("doubly-stochastic stream mixing reads through RMS norms with a plain weight");
        }
        foreach (var grid in new[] { memory.WindowFormat, memory.MemoryFormat, memory.IndexFormat, surface.ActivationQuant?.ScaledProductInput })
        {
            if (grid is not null)
            {
                ActivationQuant.Kind(grid);   // refuses a grid with no implementation
            }
        }
        return new StreamMixStack
        {
            Streams = mix.Streams,
            HiddenSize = hiddenSize,
            Iterations = mix.Iterations,
            Eps = (float)mix.Eps,
            NormEps = mix.NormEps,
            Attention = memory,
            ProductInput = surface.ActivationQuant?.ScaledProductInput,
        };
    }

    private static LayerPlan BuildStreamMixLayer(OperandStore store, string stackId, string ngramOwner, int layer, AttentionLayerPolicy policy,
        ExecutionSurface surface, FfnSurface ffn, NormSurface norms, StreamMixStack stack)
    {
        if (policy.Operator != LayerOperators.WindowMemory)
        {
            throw new UnsupportedOperatorException($"layer {layer}: operator '{policy.Operator}' under doubly-stochastic streams has no managed implementation");
        }
        int hidden = stack.HiddenSize, s = stack.Streams;
        MixSiteOp Site(string name, string norm)
        {
            string p = $"{layer}.{name}.";
            ExpectCount(store, stackId, p + "base", (2 + s) * s);
            ExpectCount(store, stackId, p + "scale", 3);
            return new MixSiteOp
            {
                Projection = Product(store, stackId, p + "proj.weight", layer, (2 + s) * s, stack.Width, stack),
                Base = new OperandRef(stackId, p + "base"),
                Scale = new OperandRef(stackId, p + "scale"),
                Norm = Shaped(store, stackId, $"{layer}.{norm}.weight", layer, hidden),
            };
        }
        var ngram = surface.NgramEmbedding is { } ng && ng.Layers.ToList().IndexOf(layer) is var at and >= 0
            ? BindNgram(store, ngramOwner, layer, ng, at, s, norms.Pre, hidden) : null;
        if (ngram is { InputQuant: null } && stack.ProductInput is { } grid)
        {
            bool key = BlockScaled(store, ngram.KeyProj), value = BlockScaled(store, ngram.ValueProj);
            if (key != value)
            {
                throw new ContainerException($"layer {layer}: one of the n-gram projections is block-scaled and the other is not, but they read one input");
            }
            ngram = key ? ngram.Rounding(grid) : ngram;
        }
        var op = new StreamMixLayerOp
        {
            Stack = stack,
            Layer = layer,
            MixerSite = Site("attn_mix", "attn_norm"),
            FfnSite = Site("ffn_mix", "ffn_norm"),
            Attention = BindWindowMemory(store, stackId, layer, stack),
            Ffn = BindClampedExperts(store, stackId, layer, ffn, stack),
            Ngram = ngram,
        };
        stack.Layers.Add(op);
        return new LayerPlan { StreamMix = op };
    }

    private static bool BlockScaled(OperandStore store, OperandRef weight) => store.ContainsTensor(weight.ObjectId, weight.TensorName + "_scale");

    private static ProductOp Product(OperandStore store, string stackId, string name, int layer, int rows, int cols, StreamMixStack stack)
    {
        var weight = Shaped(store, stackId, name, layer, rows, cols);
        bool round = stack.ProductInput is not null && BlockScaled(store, weight);
        if (round && cols % stack.ProductInput!.Block != 0)
        {
            throw new ContainerException($"layer {layer}: '{name}' reads rows of {cols}, which do not divide into blocks of {stack.ProductInput.Block}");
        }
        return new ProductOp { Weight = weight, Rows = rows, Cols = cols, RoundInput = round };
    }

    private static WindowMemoryOp BindWindowMemory(OperandStore store, string stackId, int layer, StreamMixStack stack)
    {
        var g = stack.Attention;
        var row = g.Layers[layer];
        int hidden = stack.HiddenSize, d = g.HeadDim, width = g.Heads * d;
        string p = $"{layer}.attn.";
        ProductOp Weight(string name, int rows, int cols) => Product(store, stackId, p + name + ".weight", layer, rows, cols, stack);
        OperandRef Scale(string name, int length) => Shaped(store, stackId, p + name + ".weight", layer, length);

        bool makes = row.MemorySource == layer, selects = row.SelectionSource == layer;
        if (row.MemorySource is null != row.SelectionSource is null || row.MemorySource > layer || row.SelectionSource > layer ||
            makes != (row.Ratio is not null) || row.Ratio < 1 ||
            row.MemorySource is { } from && (g.Layers[from].Ratio is null || g.Layers[row.SelectionSource!.Value].MemorySource != from))
        {
            throw new ContainerException($"layer {layer}: its memory and selection sources are not a memory made and selected from at or before it");
        }
        bool uses = selects && g.CandidateSource is { } source && layer > source;
        if (uses && g.Layers[g.CandidateSource!.Value].MemorySource != row.MemorySource)
        {
            throw new ContainerException($"layer {layer}: chooses inside candidate blocks of another memory");
        }
        ExpectCount(store, stackId, p + "sink", g.Heads);
        return new WindowMemoryOp
        {
            QueryDown = Weight("q_down", g.QueryRank, hidden),
            QueryNorm = Scale("q_norm", g.QueryRank),
            QueryUp = Weight("q_up", width, g.QueryRank),
            Latent = Weight("kv", d, hidden),
            LatentNorm = Scale("kv_norm", d),
            Sink = new OperandRef(stackId, p + "sink"),
            OutputGroups = Weight("out_groups", g.OutputGroups * g.OutputRank, width / g.OutputGroups),
            Output = Weight("out", hidden, g.OutputGroups * g.OutputRank),
            Make = makes
                ? new MemoryMakeOp
                {
                    Ratio = row.Ratio!.Value,
                    Values = Weight("memory.kv", d, hidden),
                    Gates = row.Ratio > 1 ? Weight("memory.gate", d, hidden) : null,
                    Norm = Scale("memory.norm", d),
                    Key = Weight("memory.key", g.SelectHeadDim, d),
                    KeyNorm = Scale("memory.key_norm", g.SelectHeadDim),
                }
                : null,
            Select = selects
                ? new MemorySelectOp
                {
                    Query = Weight("select.q", g.SelectHeads * g.SelectHeadDim, g.QueryRank),
                    HeadWeights = Weight("select.head_weights", g.SelectHeads, hidden),
                    MakesCandidates = g.CandidateSource == layer,
                    UsesCandidates = uses,
                }
                : null,
            MemorySource = row.MemorySource,
            SelectionSource = row.SelectionSource,
            Frequencies = row.MemorySource is null
                ? RotaryFrequencies(g.RotaryDim, g.RotaryBase, null)
                : RotaryFrequencies(g.RotaryDim, g.MemoryRotaryBase, g.MemoryRotaryStretch),
        };
    }

    /// <summary>A frequency per pair, stretched when a stretch is given (<see cref="RotaryStretch"/>).</summary>
    internal static float[] RotaryFrequencies(int width, double @base, RotaryStretch? stretch)
    {
        var frequencies = new float[width / 2];
        double Pair(double turns) => width * Math.Log(stretch!.OriginalLength / (turns * 2 * Math.PI)) / (2 * Math.Log(@base));
        double low = stretch is null ? 0 : Math.Max(Math.Floor(Pair(stretch.BetaFast)), 0);
        double high = stretch is null ? 0 : Math.Min(Math.Ceiling(Pair(stretch.BetaSlow)), width - 1);
        for (int i = 0; i < frequencies.Length; i++)
        {
            double f = 1.0 / Math.Pow(@base, 2.0 * i / width);
            if (stretch is not null)
            {
                double ramp = Math.Clamp((i - low) / Math.Max(high - low, 1e-3), 0, 1);
                f = f / stretch.Factor * ramp + f * (1 - ramp);
            }
            frequencies[i] = (float)f;
        }
        return frequencies;
    }

    private static ClampedExpertsOp BindClampedExperts(OperandStore store, string stackId, int layer, FfnSurface ffn, StreamMixStack stack)
    {
        if (ffn is not { Moe: { LatentSize: null, Hybrid: false, RouterInputNorm: false } moe, FfnType: FfnType.Gated, Activation: Activation.Silu,
                GatePolicy: ExpertGateClampedSwiglu { Limit: > 0 } gate } ||
            moe.RoutingPolicy != ExpertRoutingPolicy.SqrtSoftplusNormalisedOverSelected)
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: under doubly-stochastic streams the FFN is routed experts with a clamped SwiGLU, scored by the root of a softplus; the surface describes another");
        }
        if (moe.TopK < 1 || moe.TopK > moe.Experts)
        {
            throw new ContainerException($"layer {layer}: {moe.TopK} of {moe.Experts} experts");
        }
        string p = $"{layer}.experts.";
        int hidden = stack.HiddenSize, inner = moe.ExpertIntermediateSize;
        bool biased = store.ContainsTensor(stackId, p + "router.selection_bias");
        if (biased != moe.SelectionBias)
        {
            throw new ContainerException($"layer {layer}: the surface and the segment disagree about a selection bias");
        }
        if (biased)
        {
            ExpectCount(store, stackId, p + "router.selection_bias", moe.Experts);
        }
        var gateUp = Packed(store, stackId, p + "gate_up", layer, moe.Experts, 2 * inner, hidden);
        var down = Packed(store, stackId, p + "down", layer, moe.Experts, hidden, inner);
        if (gateUp.Scale is null != down.Scale is null)
        {
            throw new ContainerException($"layer {layer}: one of the expert stacks is block-scaled and the other is not");
        }
        bool shared = store.ContainsTensor(stackId, p + "shared.gate.weight");
        return new ClampedExpertsOp
        {
            Router = Product(store, stackId, p + "router.weight", layer, moe.Experts, hidden, stack),
            SelectionBias = biased ? new OperandRef(stackId, p + "router.selection_bias") : null,
            GateUp = gateUp,
            Down = down,
            RoundInput = stack.ProductInput is not null && gateUp.Scale is not null,
            SharedGate = shared ? Product(store, stackId, p + "shared.gate.weight", layer, inner, hidden, stack) : null,
            SharedUp = shared ? Product(store, stackId, p + "shared.up.weight", layer, inner, hidden, stack) : null,
            SharedDown = shared ? Product(store, stackId, p + "shared.down.weight", layer, hidden, inner, stack) : null,
            Experts = moe.Experts,
            TopK = moe.TopK,
            Intermediate = inner,
            Limit = (float)gate.Limit,
            RouteScale = (float)(moe.RouteScale ?? 1.0),
            Policy = moe.RoutingPolicy,
        };
    }
}
