using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Merge;

/// <summary>What <see cref="Attach.BlockDrafterPlain"/> builds: a block drafter of its own shape, nothing
/// copied from the model's layers (the <c>plain</c> start of docs/block-drafter-generation.md, 3.2).</summary>
public sealed class BlockPlainOptions
{
    public int Layers { get; init; } = 5;
    public int Heads { get; init; } = 16;
    public int KvHeads { get; init; } = 2;

    /// <summary>Head width; null is half the model's widest attention head.</summary>
    public int? HeadDim { get; init; }

    /// <summary>The dense MLP's width; null is three times the model's hidden width.</summary>
    public int? Intermediate { get; init; }

    /// <summary>A sigmoid gate on each head's output (q_proj twice as tall).</summary>
    public bool OutputGate { get; init; }

    /// <summary>The model layers whose completed output is tapped; null spaces five evenly through the second half.</summary>
    public IReadOnlyList<int>? TargetLayers { get; init; }

    public int Block { get; init; } = 8;
    public int Window { get; init; } = 2048;
    public int ConvGroup { get; init; } = 16;
    public int TopK { get; init; } = 16;
    public int? MaskToken { get; init; }
    public int Seed { get; init; } = 1;

    /// <summary>A path selector of this rank (DFlash 2's pair-score lattice), freshly made; 0 for none.</summary>
    public int SelectorRank { get; init; }
}

public static partial class Attach
{
    /// <summary>
    /// Makes a block drafter of its own shape as the container's, replacing one it has. Its projections
    /// are random (normal, 1/√fan-in; the output projections also 1/√(2 × layers), so the residual starts
    /// near the taps), its norms one, its convolutions the identity and its final norm the model's. Every
    /// head is turned in full at the model's rotary base. It has no pair table (rank 0) and drafts nothing
    /// useful until trained.
    /// </summary>
    public static AttachReport BlockDrafterPlain(string containerDir, BlockPlainOptions o)
    {
        var container = Vindex3Container.Open(containerDir);
        var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        int hidden = plan.HiddenSize, depth = plan.Layers.Count;
        if (o.Layers < 1 || o.Block < 2 || hidden % o.ConvGroup != 0 || o.TopK is < 1 or > 16 || o.Heads < 1 || o.KvHeads < 1 || o.Heads % o.KvHeads != 0)
        {
            throw new MergeException("a block drafter needs a layer, blocks of two or more, a convolution group that divides the width, 1-16 candidates and query heads a multiple of the KV heads");
        }
        var attention = plan.Layers.Select(l => l.Attention).Where(a => a is not null).Select(a => a!).ToList();
        if (attention.Count == 0)
        {
            throw new MergeException("the model has no attention layer to take a rotary base from");
        }
        var widest = attention.MaxBy(a => a.HeadDim)!;
        double theta = widest.Position switch
        {
            PositionRope r => r.Theta,
            PositionPartialRope p => p.Theta,
            _ => 10_000.0,
        };
        int headDim = o.HeadDim ?? Math.Max(32, widest.HeadDim / 2);
        int inter = o.Intermediate ?? 3 * hidden;
        double eps = widest.QNorm?.Eps ?? plan.FinalNorm?.Eps ?? 1e-6;
        var targets = (o.TargetLayers ?? Enumerable.Range(0, 5).Select(i => depth / 2 - 1 + i * Math.Max(1, depth / 10)).ToList()).ToList();
        if (targets.Count == 0 || targets.Any(t => t < 0 || t + 1 >= depth) || targets.Distinct().Count() != targets.Count)
        {
            throw new MergeException($"target layers {string.Join(", ", targets)} do not fit a model of {depth}");
        }
        int mask = o.MaskToken ?? MaskTokenOf(containerDir)
            ?? throw new MergeException("the tokenizer names no mask or padding token; give one");

        var rng = new Random(o.Seed);
        float[] Normal(long count, double std)
        {
            var v = new float[count];
            for (long i = 0; i < count; i += 2)
            {
                // Box-Muller: two normals from two uniforms.
                double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble(), r = Math.Sqrt(-2.0 * Math.Log(u1)) * std;
                v[i] = (float)(r * Math.Cos(2 * Math.PI * u2));
                if (i + 1 < count) v[i + 1] = (float)(r * Math.Sin(2 * Math.PI * u2));
            }
            return v;
        }
        var tensors = new List<NamedTensorData>();
        void Vec(string name, float[] v) => tensors.Add(Bf16(name, v, v.Length));
        void Mat(string name, int rows, int cols, double scale = 1.0) =>
            tensors.Add(Bf16(name, Normal((long)rows * cols, scale / Math.Sqrt(cols)), rows, cols));

        int qDim = o.Heads * headDim, qRows = qDim * (o.OutputGate ? 2 : 1), kvDim = o.KvHeads * headDim;
        double residual = 1.0 / Math.Sqrt(2.0 * o.Layers);
        int groups = hidden / o.ConvGroup;
        var convBase = new float[4 * hidden];
        Array.Fill(convBase, 1f, 0, hidden);             // before: the row's own tap
        Array.Fill(convBase, 1f, 2 * hidden, hidden);    // after: the row's own tap
        var convProjection = new float[4 * groups * hidden];
        for (int i = 0; i < o.Layers; i++)
        {
            string p = $"layers.{i}.";
            Vec(p + "input_layernorm.weight", Ones(hidden));
            Vec(p + "post_attention_layernorm.weight", Ones(hidden));
            Mat(p + "self_attn.q_proj.weight", qRows, hidden);
            Mat(p + "self_attn.k_proj.weight", kvDim, hidden);
            Mat(p + "self_attn.v_proj.weight", kvDim, hidden);
            Mat(p + "self_attn.o_proj.weight", hidden, qDim, residual);
            Vec(p + "self_attn.q_norm.weight", Ones(headDim));
            Vec(p + "self_attn.k_norm.weight", Ones(headDim));
            Mat(p + "mlp.gate_proj.weight", inter, hidden);
            Mat(p + "mlp.up_proj.weight", inter, hidden);
            Mat(p + "mlp.down_proj.weight", hidden, inter, residual);
            foreach (string conv in new[] { "attention_conv", "mlp_conv" })
            {
                tensors.Add(Bf16(p + conv + ".base_kernel", convBase, 2, 2, hidden));
                tensors.Add(Bf16(p + conv + ".kernel_projection.weight", convProjection, 4 * groups, hidden));
            }
        }
        Mat("fc.weight", hidden, targets.Count * hidden);
        Vec("hidden_norm.weight", Ones(hidden));
        float[] finalNorm = Ones(hidden);
        if (plan.FinalNorm is { } final)
        {
            if (final.Kind != NormType.RmsNorm || final.Bias is not null || final.Width != hidden)
            {
                throw new MergeException("the model's final norm is not an RMS norm over the row");
            }
            finalNorm = store.ResolveWidened(final.Weight).Values.Select(x => x + final.WeightOffset).ToArray();
        }
        Vec("norm.weight", finalNorm);
        if (o.SelectorRank > 0)
        {
            tensors.AddRange(SelectorTensors(o.SelectorRank, hidden, plan.Output?.VocabSize ?? throw new MergeException("the model has no output head"), o.Seed));
        }

        var policy = new BlockDraftPolicy
        {
            Block = o.Block, MaskToken = mask, TapLayers = targets.Select(t => t + 1).ToList(), Window = o.Window,
            Heads = o.Heads, KvHeads = o.KvHeads, HeadDim = headDim, Intermediate = inter,
            RopeTheta = theta, RotaryDim = null, RopeInterleaved = false, OutputGate = o.OutputGate, ScoreScale = null,
            NormEps = eps, ConvGroup = o.ConvGroup, TopK = o.TopK, Rank = o.SelectorRank,
        };
        var component = new Component
        {
            Id = BlockDrafterComponent, Role = ComponentRole.Drafter, SourceArtifact = "model", NumLayers = o.Layers, HiddenSize = hidden, BlockDraft = policy,
        };
        var obj = new LogicalObject
        {
            Id = BlockDrafterPlan.Stack, Component = BlockDrafterComponent, Kind = ObjectKind.DecoderStack,
            SourceBindings = [new SourceBinding { Artifact = "model", TensorPrefix = "model", Tensors = tensors.Count, Bytes = tensors.Sum(t => t.PayloadLength) }],
            Representations = [new Representation { Encoding = Encoding(container), Fidelity = Fidelity.Canonical }],
        };
        store.Dispose();
        return Write(containerDir, container, [component], [(obj, tensors)],
            [$"{o.Layers}-layer block drafter of its own shape, blocks of {o.Block}, tapping layers {string.Join(", ", policy.TapLayers)}, " +
             $"{o.Heads}x{headDim} heads ({o.KvHeads} KV){(o.OutputGate ? " gated" : "")}, full rotary at {theta:G}, MLP {inter} wide" +
             (o.SelectorRank > 0 ? $", a path selector of rank {o.SelectorRank} over the top {o.TopK}" : "") + $": {tensors.Count} tensors",
             "untrained: random projections; it drafts nothing useful until trained"]);
    }
}
