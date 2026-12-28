using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Merge;

/// <summary>What <see cref="Attach.BlockDrafterFromMtp"/> builds.</summary>
public sealed class BlockFromMtpOptions
{
    /// <summary>Drafter layers, each a copy of the model's own drafter layer to start from.</summary>
    public int Layers { get; init; } = 2;

    /// <summary>The model layers whose completed output is tapped (the mixer input of the layer
    /// after each); null spaces five evenly through the second half.</summary>
    public IReadOnlyList<int>? TargetLayers { get; init; }

    public int Block { get; init; } = 8;
    public int Window { get; init; } = 2048;
    public int ConvGroup { get; init; } = 16;
    public int TopK { get; init; } = 16;

    /// <summary>Routed experts folded into the dense MLP beside the shared one (a routed layer);
    /// the experts whose router rows are largest.</summary>
    public int Experts { get; init; } = 8;

    /// <summary>The token the rows after the block's first stand for; null takes the tokenizer's
    /// mask token, else its padding token.</summary>
    public int? MaskToken { get; init; }

    /// <summary>Rounds the projections to 4 bits; null keeps them BF16 (to train from).</summary>
    public Fp4Format? Format { get; init; }

    /// <summary>A path selector of this rank (DFlash 2's pair-score lattice), freshly made; 0 for none.</summary>
    public int SelectorRank { get; init; }
}

public static partial class Attach
{
    /// <summary>
    /// Makes a block drafter (<see cref="BlockDraftPolicy"/>) from the model's own one-token drafter
    /// (its MTP layer), as the container's, replacing one it has. Each layer starts as a copy of
    /// the MTP layer's attention and an MLP from its FFN: the MLP itself when dense, else the
    /// shared expert (at half, its gate's value at zero) and <see cref="BlockFromMtpOptions.Experts"/>
    /// routed experts (each at 1/top-k), side by side. Norms the MTP layer has not (it reads a
    /// gated residual) start at one; the norms' weight offsets are folded into their weights. Its
    /// convolutions start as the identity (the row's own tap one, the previous row's and every
    /// per-row addition zero), its projection of the taps reads the deepest tap alone, and it has
    /// no pair table (rank 0). It drafts poorly until trained: this is where training starts.
    /// </summary>
    public static AttachReport BlockDrafterFromMtp(string containerDir, BlockFromMtpOptions o)
    {
        var container = Vindex3Container.Open(containerDir);
        var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        int hidden = plan.HiddenSize, depth = plan.Layers.Count;
        if (o.Layers < 1 || o.Block < 2 || hidden % o.ConvGroup != 0 || o.TopK is < 1 or > 16)
        {
            throw new MergeException("a block drafter needs a layer, blocks of two or more, a convolution group that divides the width and 1-16 candidates");
        }
        var mtp = MtpLayer(plan, store);
        var a = mtp.Attention!;
        if (a.HeadGate is not null || a.VFromK || a.QBias is not null || a.KBias is not null || a.VBias is not null || a.OBias is not null
            || a.LogitSoftcapping is not null || a.QkNormScope != QkNormScope.PerHead || a.QNorm is null || a.KNorm is null)
        {
            throw new MergeException("the model's drafter layer has an attention this block drafter does not copy (head gates, biases, shared values, softcapping or norms not per head)");
        }
        var (theta, rotary, interleaved) = a.Position switch
        {
            PositionRope r when r.Scaling is null => (r.Theta, a.HeadDim, a.RopeInterleaved),
            PositionPartialRope p when p.Scaling is null => (p.Theta, p.RotaryWidth(a.HeadDim), a.RopeInterleaved),
            _ => throw new MergeException("the model's drafter layer turns its positions in a way this block drafter does not (scaled, or not rotary)"),
        };
        var targets = (o.TargetLayers ?? Enumerable.Range(0, 5).Select(i => depth / 2 - 1 + i * Math.Max(1, depth / 10)).ToList()).ToList();
        if (targets.Count == 0 || targets.Any(t => t < 0 || t + 1 >= depth) || targets.Distinct().Count() != targets.Count)
        {
            throw new MergeException($"target layers {string.Join(", ", targets)} do not fit a model of {depth}");
        }
        int mask = o.MaskToken ?? MaskTokenOf(containerDir)
            ?? throw new MergeException("the tokenizer names no mask or padding token; give one");

        var tensors = new List<NamedTensorData>();
        int rounded = 0;
        float[] Read(OperandRef r) => store.ResolveWidened(r).Values;
        void Vec(string name, float[] v) => tensors.Add(Bf16(name, v, v.Length));
        void Mat(string name, float[] v, int rows, int cols)
        {
            if (o.Format is { } fp4 && cols % 32 == 0)
            {
                tensors.AddRange(QuantiseContainer.Quantise(name, v, rows, cols, fp4));
                rounded++;
            }
            else
            {
                tensors.Add(Bf16(name, v, rows, cols));
            }
        }
        float[] Norm(NormOp? n, int width)
        {
            if (n is null)
            {
                return Ones(width);
            }
            if (n.Kind != NormType.RmsNorm || n.Bias is not null || n.Width != width)
            {
                throw new MergeException("the model's drafter layer has a norm that is not an RMS norm over the row");
            }
            var w = Read(n.Weight);
            return w.Select(x => x + n.WeightOffset).ToArray();
        }

        int qRows = a.NumQHeads * a.HeadDim * (a.OutputGate ? 2 : 1), kvDim = a.NumKvHeads * a.HeadDim, qDim = a.NumQHeads * a.HeadDim;
        var q = Read(a.QProj);
        var k = Read(a.KProj);
        var v = Read(a.VProj);
        var oProj = Read(a.OProj);
        // The planner gives the q/k norms their offset (QkNormWeightOffset) as their own.
        var qNorm = Norm(a.QNorm, a.HeadDim);
        var kNorm = Norm(a.KNorm, a.HeadDim);
        var inNorm = Norm(mtp.PreAttentionNorm, hidden);
        var postNorm = Norm(mtp.PreFfnNorm, hidden);
        var (gate, up, down, inter) = DenseMlp(mtp.Ffn!, store, hidden, o.Experts);

        int groups = hidden / o.ConvGroup;
        var convBase = new float[4 * hidden];
        Array.Fill(convBase, 1f, 0, hidden);             // before: the row's own tap
        Array.Fill(convBase, 1f, 2 * hidden, hidden);    // after: the row's own tap
        var convProjection = new float[4 * groups * hidden];
        for (int i = 0; i < o.Layers; i++)
        {
            string p = $"layers.{i}.";
            Vec(p + "input_layernorm.weight", inNorm);
            Vec(p + "post_attention_layernorm.weight", postNorm);
            Mat(p + "self_attn.q_proj.weight", q, qRows, hidden);
            Mat(p + "self_attn.k_proj.weight", k, kvDim, hidden);
            Mat(p + "self_attn.v_proj.weight", v, kvDim, hidden);
            Mat(p + "self_attn.o_proj.weight", oProj, hidden, qDim);
            Vec(p + "self_attn.q_norm.weight", qNorm);
            Vec(p + "self_attn.k_norm.weight", kNorm);
            Mat(p + "mlp.gate_proj.weight", gate, inter, hidden);
            Mat(p + "mlp.up_proj.weight", up, inter, hidden);
            Mat(p + "mlp.down_proj.weight", down, hidden, inter);
            foreach (string conv in new[] { "attention_conv", "mlp_conv" })
            {
                tensors.Add(Bf16(p + conv + ".base_kernel", convBase, 2, 2, hidden));
                tensors.Add(Bf16(p + conv + ".kernel_projection.weight", convProjection, 4 * groups, hidden));
            }
        }
        var fc = new float[(long)hidden * targets.Count * hidden];
        long last = (long)(targets.Count - 1) * hidden, width = (long)targets.Count * hidden;
        for (int r = 0; r < hidden; r++)
        {
            fc[r * width + last + r] = 1f;
        }
        Mat("fc.weight", fc, hidden, targets.Count * hidden);
        Vec("hidden_norm.weight", Ones(hidden));
        Vec("norm.weight", plan.FinalNorm is { } final ? Norm(final, hidden) : Ones(hidden));
        if (o.SelectorRank > 0)
        {
            tensors.AddRange(SelectorTensors(o.SelectorRank, hidden, plan.Output?.VocabSize ?? throw new MergeException("the model has no output head"), 1));
        }

        var policy = new BlockDraftPolicy
        {
            Block = o.Block, MaskToken = mask, TapLayers = targets.Select(t => t + 1).ToList(), Window = o.Window,
            Heads = a.NumQHeads, KvHeads = a.NumKvHeads, HeadDim = a.HeadDim, Intermediate = inter,
            RopeTheta = theta, RotaryDim = rotary == a.HeadDim ? null : rotary, RopeInterleaved = interleaved,
            OutputGate = a.OutputGate, ScoreScale = Math.Abs(a.ScoreScale - 1.0 / Math.Sqrt(a.HeadDim)) < 1e-9 ? null : a.ScoreScale,
            NormEps = a.QNorm.Eps, ConvGroup = o.ConvGroup, TopK = o.TopK, Rank = o.SelectorRank,
        };
        var component = new Component
        {
            Id = BlockDrafterComponent, Role = ComponentRole.Drafter, SourceArtifact = "model", NumLayers = o.Layers, HiddenSize = hidden, BlockDraft = policy,
        };
        var obj = new LogicalObject
        {
            Id = BlockDrafterPlan.Stack, Component = BlockDrafterComponent, Kind = ObjectKind.DecoderStack,
            SourceBindings = [new SourceBinding { Artifact = "model", TensorPrefix = "model", Tensors = tensors.Count, Bytes = tensors.Sum(t => t.PayloadLength) }],
            Representations = [new Representation { Encoding = Encoding(container), Fidelity = o.Format is null ? Fidelity.Canonical : Fidelity.Approximate }],
        };
        store.Dispose();
        return Write(containerDir, container, [component], [(obj, tensors)],
            [$"{o.Layers}-layer block drafter from the model's drafter layer, blocks of {o.Block}, tapping layers {string.Join(", ", policy.TapLayers)}, " +
             $"{a.NumQHeads}x{a.HeadDim} heads{(a.OutputGate ? " gated" : "")}, MLP {inter} wide: {tensors.Count} tensors" +
             (o.Format is null ? "" : $", {rounded} matrices to {o.Format}"),
             "untrained: it drafts poorly until trained"]);
    }

    /// <summary>The model's one-token drafter layer: the stack's last full-attention layer (the last
    /// under a gated residual, else the last with a dense FFN, as the engine reads it) over the
    /// drafter's own tensors (<c>layers.0.*</c> of <see cref="MtpStack"/>).</summary>
    private static LayerPlan MtpLayer(ComponentOpPlan plan, OperandStore store)
    {
        if (!store.ContainsTensor(MtpStack, "layers.0.self_attn.q_proj.weight"))
        {
            throw new MergeException("the container has no drafter layer of its own (mtp.stack) to start from");
        }
        int trunk = plan.FinalMixer is not null
            ? plan.Layers.FindLastIndex(l => l.Attention is not null && l.MixerHyperConnection is not null)
            : plan.Layers.FindLastIndex(l => l.Attention is not null && l.Ffn?.Dense is not null);
        if (trunk < 0)
        {
            throw new MergeException("the model has no full-attention layer whose shape its drafter layer could have");
        }
        string from = $"{trunk}.";
        OperandRef Rebind(OperandRef r) => r.TensorName.StartsWith(from, StringComparison.Ordinal)
            ? new OperandRef(MtpStack, "layers.0." + r.TensorName[from.Length..])
            : throw new MergeException($"cannot find the drafter's copy of {r.ObjectId}/{r.TensorName}");
        string RebindPrefix(string prefix) => prefix.StartsWith(from, StringComparison.Ordinal) ? "layers.0." + prefix[from.Length..] : prefix;
        var source = plan.Layers[trunk];
        return PlanRebind.Copy(new LayerPlan
        {
            PreAttentionNorm = source.MixerHyperConnection is null ? source.PreAttentionNorm : null,
            PreFfnNorm = source.FfnHyperConnection is null ? source.PreFfnNorm : null,
            Attention = source.Attention, Ffn = source.Ffn,
        }, Rebind, RebindPrefix);
    }

    /// <summary>A dense SiLU MLP from the drafter layer's FFN, as [inter, hidden] gate and up and
    /// [hidden, inter] down.</summary>
    private static (float[] Gate, float[] Up, float[] Down, int Inter) DenseMlp(LayerFfn ffn, OperandStore store, int hidden, int experts)
    {
        var parts = new List<(float[] Gate, float[] Up, float[] Down, int Width, float Scale)>();
        void Dense(DenseFfnOp d, float scale)
        {
            if (!d.IsGated || d.Activation != Activation.Silu || d.GateBias is not null || d.UpBias is not null || d.DownBias is not null)
            {
                throw new MergeException("the drafter layer's MLP is not a gated SiLU MLP without biases");
            }
            parts.Add((store.ResolveWidened(d.Gate!).Values, store.ResolveWidened(d.Up).Values, store.ResolveWidened(d.Down).Values,
                d.IntermediateSize, scale));
        }
        if (ffn.Dense is { } dense)
        {
            Dense(dense, 1f);
        }
        else if (ffn.Routed is { } routed)
        {
            if (routed.Activation != Activation.Silu)
            {
                throw new MergeException("the drafter layer's experts are not gated SiLU");
            }
            if (routed.SharedExpert is { } shared)
            {
                Dense(shared, routed.SharedExpertGate is null ? 1f : 0.5f);
            }
            var router = store.ResolveWidened(routed.Router).Values;
            var chosen = Enumerable.Range(0, routed.NumExperts)
                .OrderByDescending(e => Enumerable.Range(0, hidden).Sum(c => (double)router[(long)e * hidden + c] * router[(long)e * hidden + c]))
                .ThenBy(e => e).Take(Math.Min(experts, routed.NumExperts)).ToList();
            int width = routed.ExpertIntermediateSize;
            foreach (int e in chosen)
            {
                var (g, u, dn) = Expert(store, routed, e, width, hidden);
                parts.Add((g, u, dn, width, 1f / routed.TopK));
            }
        }
        else
        {
            throw new MergeException("the drafter layer has no FFN");
        }
        int inter = parts.Sum(p => p.Width);
        var gate = new float[(long)inter * hidden];
        var up = new float[(long)inter * hidden];
        var down = new float[(long)hidden * inter];
        int at = 0;
        foreach (var p in parts)
        {
            Array.Copy(p.Gate, 0, gate, (long)at * hidden, (long)p.Width * hidden);
            Array.Copy(p.Up, 0, up, (long)at * hidden, (long)p.Width * hidden);
            for (int r = 0; r < hidden; r++)
            {
                for (int c = 0; c < p.Width; c++)
                {
                    down[(long)r * inter + at + c] = p.Down[(long)r * p.Width + c] * p.Scale;
                }
            }
            at += p.Width;
        }
        return (gate, up, down, inter);
    }

    /// <summary>One routed expert's gate, up ([width, hidden]) and down ([hidden, width]): stored one
    /// tensor per expert, or packed as checkpoints ship them ([experts, 2 × width, hidden] gate rows
    /// then up rows, and [experts, hidden, width]).</summary>
    private static (float[] Gate, float[] Up, float[] Down) Expert(OperandStore store, RoutedFfnOp routed, int e, int width, int hidden)
    {
        var gateRef = new OperandRef(MtpStack, routed.ExpertGatePrefix + e + "." + routed.ExpertGateStem);
        if (store.ContainsTensor(gateRef.ObjectId, gateRef.TensorName))
        {
            return (store.ResolveWidened(gateRef).Values,
                store.ResolveWidened(new OperandRef(MtpStack, routed.ExpertUpPrefix + e + "." + routed.ExpertUpStem)).Values,
                store.ResolveWidened(new OperandRef(MtpStack, routed.ExpertDownPrefix + e + "." + routed.ExpertDownStem)).Values);
        }
        var gateUp = new OperandRef(MtpStack, routed.ExpertGatePrefix + "gate_up_proj");
        var downRef = new OperandRef(MtpStack, routed.ExpertGatePrefix + "down_proj");
        if (!store.ContainsTensor(gateUp.ObjectId, gateUp.TensorName) || !store.ContainsTensor(downRef.ObjectId, downRef.TensorName))
        {
            throw new MergeException($"the drafter layer's expert {e} is stored neither alone nor packed");
        }
        float[] Slice(OperandRef r, long count)
        {
            var dtype = store.DtypeOf(r.ObjectId, r.TensorName);
            int size = dtype switch
            {
                Dtype.BF16 or Dtype.F16 => 2,
                Dtype.F32 => 4,
                _ => throw new MergeException($"the drafter layer's packed experts are {dtype}; this reads BF16, F16 or F32"),
            };
            var bytes = store.ReadStoredRange(r.ObjectId, r.TensorName, e * count * size, checked((int)(count * size)));
            return BitPattern.WidenToF32(dtype, bytes);
        }
        var both = Slice(gateUp, 2L * width * hidden);
        var down = Slice(downRef, (long)hidden * width);
        return (both[..(width * hidden)], both[(width * hidden)..], down);
    }

    /// <summary>
    /// A fresh path selector as SpecForge makes one: the projection H [rank, hidden] uniform in ±1/√hidden (a
    /// linear layer's default), the predecessor codebook A [vocab, rank] normal with deviation 0.02 and the successor
    /// codebook B [vocab, rank] zero, so it starts as the drafter's own top-k (the transition term is zero) and B
    /// learns first. BF16, as the engine reads the codebooks.
    /// </summary>
    internal static IEnumerable<NamedTensorData> SelectorTensors(int rank, int hidden, int vocab, int seed)
    {
        var rng = new Random(seed);
        double bound = 1.0 / Math.Sqrt(hidden);
        var h = new float[(long)rank * hidden];
        for (long i = 0; i < h.LongLength; i++) h[i] = (float)(bound * (2 * rng.NextDouble() - 1));
        var a = new float[(long)vocab * rank];
        for (long i = 0; i < a.LongLength; i += 2)
        {
            double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble(), r = Math.Sqrt(-2.0 * Math.Log(u1)) * 0.02;
            a[i] = (float)(r * Math.Cos(2 * Math.PI * u2));
            if (i + 1 < a.LongLength) a[i + 1] = (float)(r * Math.Sin(2 * Math.PI * u2));
        }
        yield return Bf16("candidate_selector.hidden_projection.weight", h, rank, hidden);
        yield return Bf16("candidate_selector.predecessor_codebook", a, vocab, rank);
        yield return Bf16("candidate_selector.successor_codebook", new float[(long)vocab * rank], vocab, rank);
    }

    /// <summary>The tokenizer's mask token, else its padding token.</summary>
    private static int? MaskTokenOf(string containerDir)
    {
        string path = Path.Combine(containerDir, "tokenizer.json");
        if (!File.Exists(path))
        {
            return null;
        }
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(path));
        if (!doc.RootElement.TryGetProperty("added_tokens", out var added))
        {
            return null;
        }
        var tokens = added.EnumerateArray()
            .Select(t => (Id: t.GetProperty("id").GetInt32(), Content: t.GetProperty("content").GetString() ?? ""))
            .ToList();
        foreach (var want in new Func<string, bool>[]
                 {
                     c => c.Contains("mask", StringComparison.OrdinalIgnoreCase),
                     c => c.Contains("pad", StringComparison.OrdinalIgnoreCase),
                 })
        {
            if (tokens.FirstOrDefault(t => want(t.Content)) is { Content.Length: > 0 } hit)
            {
                return hit.Id;
            }
        }
        return null;
    }

    private static float[] Ones(int n)
    {
        var v = new float[n];
        Array.Fill(v, 1f);
        return v;
    }

    private static NamedTensorData Bf16(string name, float[] values, params long[] shape)
    {
        var bytes = new byte[values.LongLength * 2];
        for (long i = 0; i < values.LongLength; i++)
        {
            ushort h = BitPattern.EncodeBf16(values[i]);
            bytes[2 * i] = (byte)h;
            bytes[2 * i + 1] = (byte)(h >> 8);
        }
        return new NamedTensorData { Name = name, Dtype = Dtype.BF16, Shape = shape, Data = bytes };
    }
}

public static partial class Attach
{
    /// <summary>
    /// Writes a trained block drafter's tensors over the container's (its policy kept): every
    /// tensor it has, by name, from <paramref name="weights"/>, the projections rounded to
    /// <paramref name="format"/> when given and the rest BF16. A base kernel is [2, 2, hidden].
    /// </summary>
    public static AttachReport BlockDrafterWeights(string containerDir, IReadOnlyDictionary<string, float[]> weights, Fp4Format? format)
    {
        var container = Vindex3Container.Open(containerDir);
        var component = container.Graph?.Components.FirstOrDefault(c => c.Id == BlockDrafterComponent && c.BlockDraft is not null)
            ?? throw new MergeException("the container has no block drafter to write over");
        var policy = component.BlockDraft!;
        int hidden = component.HiddenSize;
        var tensors = new List<NamedTensorData>();
        int rounded = 0;
        foreach (var (name, values) in weights.OrderBy(kv => kv.Key, StringComparer.Ordinal))
        {
            if (name.EndsWith(".base_kernel", StringComparison.Ordinal))
            {
                tensors.Add(Bf16(name, values, 2, 2, hidden));
            }
            else if (values.Length == hidden || name.EndsWith("norm.weight", StringComparison.Ordinal))
            {
                tensors.Add(Bf16(name, values, values.Length));
            }
            else
            {
                int cols = name == "fc.weight" ? policy.TapLayers.Count * hidden
                    : name.EndsWith("_codebook", StringComparison.Ordinal) ? policy.Rank
                    : name.EndsWith("o_proj.weight", StringComparison.Ordinal) ? policy.Heads * policy.HeadDim
                    : name.EndsWith("down_proj.weight", StringComparison.Ordinal) ? policy.Intermediate
                    : hidden;
                int rows = checked((int)(values.LongLength / cols));
                if ((long)rows * cols != values.LongLength)
                {
                    throw new MergeException($"the drafter's '{name}' holds {values.LongLength} values, not rows of {cols}");
                }
                if (format is { } fp4 && BlockDrafterMatrix(name) && cols % 32 == 0)
                {
                    tensors.AddRange(QuantiseContainer.Quantise(name, values, rows, cols, fp4));
                    rounded++;
                }
                else
                {
                    tensors.Add(Bf16(name, values, rows, cols));
                }
            }
        }
        var obj = new LogicalObject
        {
            Id = BlockDrafterPlan.Stack, Component = BlockDrafterComponent, Kind = ObjectKind.DecoderStack,
            SourceBindings = [new SourceBinding { Artifact = "model", TensorPrefix = "model", Tensors = tensors.Count, Bytes = tensors.Sum(t => t.PayloadLength) }],
            Representations = [new Representation { Encoding = Encoding(container), Fidelity = format is null ? Fidelity.Canonical : Fidelity.Approximate }],
        };
        return Write(containerDir, container, [component], [(obj, tensors)],
            [$"trained block drafter: {tensors.Count} tensors" + (format is null ? "" : $", {rounded} matrices to {format}")]);
    }
}
