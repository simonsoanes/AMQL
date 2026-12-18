using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// A drafter that drafts a block of tokens in one pass (<see cref="BlockDraftPolicy"/>): it
/// taps the mixer input of a few of the model's layers at every position the model keeps,
/// projects their concatenation to its width and fills its own windowed caches with the keys
/// and values of that; a draft runs the token chosen last and mask tokens through its layers,
/// each attention and MLP between the two halves of a two-tap convolution whose taps each row
/// sets, scores every row with the model's head and picks one path through each row's best
/// candidates with a low-rank pair table. It has no embedding or head of its own.
/// </summary>
public sealed class BlockDrafterPlan
{
    /// <summary>The object a container keeps the drafter's tensors in.</summary>
    public const string Stack = "drafter.block";

    public required BlockDraftPolicy Policy { get; init; }
    public required int HiddenSize { get; init; }

    /// <summary>[hidden, taps × model hidden]: the taps' concatenation to the drafter's width.</summary>
    public required OperandRef Fc { get; init; }
    public required OperandRef HiddenNorm { get; init; }
    public required OperandRef FinalNorm { get; init; }

    /// <summary>[rank, hidden], and the pair table's two halves, [vocab, rank] each; null when the
    /// policy's rank is 0.</summary>
    public required OperandRef? SelectorProjection { get; init; }
    public required OperandRef? Predecessors { get; init; }
    public required OperandRef? Successors { get; init; }

    public required List<BlockDrafterLayer> Layers { get; init; }

    /// <summary>The container's block drafter over this target, or null when it has none.</summary>
    public static BlockDrafterPlan? Build(SystemGraph graph, OperandStore store, ComponentOpPlan target)
    {
        if (graph.Objects.FirstOrDefault(o => o.Id == Stack) is not { Representations.Count: > 0 } stack)
        {
            return null;
        }
        var component = graph.Component(stack.Component);
        var policy = component.BlockDraft ?? throw new ContainerException($"the drafter '{component.Id}' records no block-draft policy");
        int hidden = component.HiddenSize;
        if (policy.TapLayers.Count == 0 || policy.TapLayers.Any(l => l < 1 || l >= target.Layers.Count))
        {
            throw new ContainerException($"the drafter taps layers {string.Join(", ", policy.TapLayers)} of a model with {target.Layers.Count}");
        }
        OperandRef Ref(string name) => store.ContainsTensor(Stack, name)
            ? new OperandRef(Stack, name)
            : throw new ContainerException($"the drafter has no tensor '{name}'");
        var fc = Ref("fc.weight");
        var fcShape = store.ShapeOf(Stack, fc.TensorName);
        if (fcShape[0] != hidden || fcShape[1] != (long)policy.TapLayers.Count * target.HiddenSize)
        {
            throw new ContainerException($"the drafter's fc is [{string.Join(", ", fcShape)}], not [{hidden}, {policy.TapLayers.Count * target.HiddenSize}]");
        }
        var layers = new List<BlockDrafterLayer>();
        for (int i = 0; i < component.NumLayers; i++)
        {
            string p = $"layers.{i}.";
            layers.Add(new BlockDrafterLayer
            {
                InputNorm = Ref(p + "input_layernorm.weight"),
                PostNorm = Ref(p + "post_attention_layernorm.weight"),
                Q = Ref(p + "self_attn.q_proj.weight"),
                K = Ref(p + "self_attn.k_proj.weight"),
                V = Ref(p + "self_attn.v_proj.weight"),
                O = Ref(p + "self_attn.o_proj.weight"),
                QNorm = Ref(p + "self_attn.q_norm.weight"),
                KNorm = Ref(p + "self_attn.k_norm.weight"),
                Gate = Ref(p + "mlp.gate_proj.weight"),
                Up = Ref(p + "mlp.up_proj.weight"),
                Down = Ref(p + "mlp.down_proj.weight"),
                AttnConvBase = Ref(p + "attention_conv.base_kernel"),
                AttnConvProjection = Ref(p + "attention_conv.kernel_projection.weight"),
                MlpConvBase = Ref(p + "mlp_conv.base_kernel"),
                MlpConvProjection = Ref(p + "mlp_conv.kernel_projection.weight"),
            });
        }
        return new BlockDrafterPlan
        {
            Policy = policy,
            HiddenSize = hidden,
            Fc = fc,
            HiddenNorm = Ref("hidden_norm.weight"),
            FinalNorm = Ref("norm.weight"),
            SelectorProjection = policy.Rank > 0 ? Ref("candidate_selector.hidden_projection.weight") : null,
            Predecessors = policy.Rank > 0 ? Ref("candidate_selector.predecessor_codebook") : null,
            Successors = policy.Rank > 0 ? Ref("candidate_selector.successor_codebook") : null,
            Layers = layers,
        };
    }
}

/// <summary>One layer of a <see cref="BlockDrafterPlan"/>. A convolution's base is [2][2][hidden]
/// (before the attention or MLP, then after it; the row's own tap, then the row before's), and
/// its projection gives each row's additions to those taps, [2 × 2 × hidden / group, hidden].</summary>
public sealed class BlockDrafterLayer
{
    public required OperandRef InputNorm { get; init; }
    public required OperandRef PostNorm { get; init; }
    public required OperandRef Q { get; init; }
    public required OperandRef K { get; init; }
    public required OperandRef V { get; init; }
    public required OperandRef O { get; init; }
    public required OperandRef QNorm { get; init; }
    public required OperandRef KNorm { get; init; }
    public required OperandRef Gate { get; init; }
    public required OperandRef Up { get; init; }
    public required OperandRef Down { get; init; }
    public required OperandRef AttnConvBase { get; init; }
    public required OperandRef AttnConvProjection { get; init; }
    public required OperandRef MlpConvBase { get; init; }
    public required OperandRef MlpConvProjection { get; init; }
}
