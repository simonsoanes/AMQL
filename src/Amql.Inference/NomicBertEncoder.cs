using Amql.Hf;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// The nomic-bert encoder (nomic-embed-text-v1.5 and its family): a
/// bidirectional BERT stack with RoPE, post-LayerNorm with bias, and a
/// SwiGLU FFN. Imports as an <c>encoder_stack</c> the causal planner refuses,
/// so — like <see cref="ModernBertEncoder"/> for Von — it runs on its own
/// kernels: word + token-type embeddings, an embedding LayerNorm, then per
/// layer attention → residual → norm1 and SwiGLU → residual → norm2.
/// <para>
/// The forward returns every position's hidden state; the embedding
/// container's pooling rule (mean over the sequence, L2-normalised for
/// nomic-embed) turns that into one vector.
/// </para>
/// </summary>
public sealed class NomicBertEncoder
{
    private sealed record Layer(
        Tensor2D Wqkv, Tensor2D Wo, float[] Norm1W, float[] Norm1B,
        Tensor2D Fc11, Tensor2D Fc12, Tensor2D Fc2, float[] Norm2W, float[] Norm2B,
        float[] InvFreq);

    private readonly float[] _words;
    private readonly float[] _tokenTypes;
    private readonly float[] _embNormW, _embNormB;
    private readonly Layer[] _layers;
    private readonly double _eps;

    public int HiddenSize { get; }
    public int NumHeads { get; }
    public int HeadDim { get; }
    public int IntermediateSize { get; }
    public int VocabSize { get; }
    public int NumLayers => _layers.Length;
    public long ContextLength { get; }

    private NomicBertEncoder(float[] words, float[] tokenTypes, float[] embNormW, float[] embNormB,
        Layer[] layers, double eps, int hidden, int heads, int headDim, int intermediate, int vocab, long context)
    {
        _words = words;
        _tokenTypes = tokenTypes;
        _embNormW = embNormW;
        _embNormB = embNormB;
        _layers = layers;
        _eps = eps;
        HiddenSize = hidden;
        NumHeads = heads;
        HeadDim = headDim;
        IntermediateSize = intermediate;
        VocabSize = vocab;
        ContextLength = context;
    }

    /// <summary>Whether the component is a nomic-bert encoder this class serves.</summary>
    public static bool Serves(Vindex3Container container, string componentId = "target") =>
        container.Index.Family == "nomic_bert" &&
        container.Graph?.Objects.Any(o => o.Component == componentId && o.Kind == ObjectKind.EncoderStack) == true;

    public static NomicBertEncoder Load(Vindex3Container container, OperandStore store, string componentId = "target")
    {
        var graph = container.Graph ?? throw new ContainerException("container records no system graph");
        var component = graph.Component(componentId);
        var surface = component.Execution
            ?? throw new UnsupportedOperatorException($"component '{componentId}' has no execution surface");
        var attention = surface.Attention
            ?? throw new UnsupportedOperatorException("nomic-bert declares no attention surface");
        if (attention.NumKvHeads != attention.NumQHeads)
        {
            throw new UnsupportedOperatorException("grouped-query attention in a nomic-bert encoder has no kernel in this build");
        }
        int hidden = component.HiddenSize;
        int heads = attention.NumQHeads;
        int headDim = attention.HeadDim;
        int inter = surface.Ffn?.IntermediateSize
            ?? throw new UnsupportedOperatorException("nomic-bert declares no FFN surface");
        if (heads * headDim != hidden)
        {
            throw new UnsupportedOperatorException($"heads x head_dim ({heads}x{headDim}) != hidden {hidden}");
        }
        int vocab = surface.Head?.VocabSize ?? throw new ContainerException("encoder declares no vocabulary size");
        double eps = surface.Norm.Pre.Eps;

        float[] Vec(string obj, string name, int width)
        {
            var r = store.Resolve(obj, name);
            if (r.Shape.Length != 1 || r.Shape[0] != width)
            {
                throw new ContainerException($"{obj}/{name}: expected [{width}], found [{string.Join("x", r.Shape)}]");
            }
            return BitPattern.WidenToF32(r.Dtype, r.Payload);
        }
        Tensor2D Mat(string obj, string name, int rows, int cols)
        {
            var r = store.Resolve(obj, name);
            if (r.Shape.Length != 2 || r.Shape[0] != rows || r.Shape[1] != cols)
            {
                throw new ContainerException($"{obj}/{name}: expected [{rows}x{cols}], found [{string.Join("x", r.Shape)}]");
            }
            var f32 = BitPattern.WidenToF32(r.Dtype, r.Payload);
            var t = new Tensor2D(f32, rows, cols);
            if (CudaShim.Enabled)
            {
                t.DeviceWeightF32 = CudaShim.UploadRawF32($"{obj}/{name}", f32, rows, cols);
            }
            return t;
        }

        var words = Mat("target.embedding", "word_embeddings.weight", vocab, hidden).Data;
        var tokenTypes = Mat("target.embedding", "token_type_embeddings.weight", 2, hidden).Data;
        var embNormW = Vec("target.final_norm", "weight", hidden);
        var embNormB = Vec("target.final_norm", "bias", hidden);

        var policies = component.Attention ?? throw new ContainerException("encoder declares no per-layer attention table");
        var layers = new Layer[component.NumLayers];
        const string stack = "target.encoder_stack";
        for (int l = 0; l < layers.Length; l++)
        {
            var policy = policies[l];
            if (policy.Operator != LayerOperators.Softmax || policy.Span != AttentionSpan.Full ||
                policy.Position is not PositionRope rope)
            {
                throw new UnsupportedOperatorException($"layer {l}: nomic-bert serves full-span RoPE softmax attention only");
            }
            layers[l] = new Layer(
                Mat(stack, $"{l}.attn.Wqkv.weight", 3 * hidden, hidden),
                Mat(stack, $"{l}.attn.out_proj.weight", hidden, hidden),
                Vec(stack, $"{l}.norm1.weight", hidden),
                Vec(stack, $"{l}.norm1.bias", hidden),
                Mat(stack, $"{l}.mlp.fc11.weight", inter, hidden),
                Mat(stack, $"{l}.mlp.fc12.weight", inter, hidden),
                Mat(stack, $"{l}.mlp.fc2.weight", hidden, inter),
                Vec(stack, $"{l}.norm2.weight", hidden),
                Vec(stack, $"{l}.norm2.bias", hidden),
                InverseFrequencies(rope.Theta, headDim));
        }

        return new NomicBertEncoder(words, tokenTypes, embNormW, embNormB, layers, eps,
            hidden, heads, headDim, inter, vocab, surface.ContextLength ?? long.MaxValue);
    }

    /// <summary>Runs the encoder over one sequence and returns its hidden
    /// states (T × hidden). Every position attends to every position.</summary>
    public Tensor2D Forward(IReadOnlyList<int> ids)
    {
        int t = ids.Count;
        if (t == 0)
        {
            throw new ArgumentException("cannot encode an empty sequence", nameof(ids));
        }
        if (t > ContextLength)
        {
            throw new ArgumentException($"sequence of {t} tokens exceeds the {ContextLength}-token context");
        }
        int h = HiddenSize;
        var x = new Tensor2D(new float[t * h], t, h);
        for (int i = 0; i < t; i++)
        {
            int id = ids[i];
            if ((uint)id >= (uint)VocabSize)
            {
                throw new ArgumentException($"token id {id} is outside the {VocabSize}-entry vocabulary");
            }
            var row = x.Row(i);
            _words.AsSpan(id * h, h).CopyTo(row);
            // token_type_ids are all zero for embedding inputs.
            for (int j = 0; j < h; j++)
            {
                row[j] += _tokenTypes[j];
            }
        }
        LayerNorm(x, _embNormW, _embNormB, _eps);

        var pos = new int[t];
        for (int i = 0; i < t; i++)
        {
            pos[i] = i;
        }

        foreach (var layer in _layers)
        {
            // ── attention, then residual + norm1 (post-LN) ────────────
            var qkv = EncoderGemm.MatMulTransposedB(x, layer.Wqkv);
            ApplyRope(qkv, pos, layer.InvFreq);
            var context = Attend(qkv, t);
            var attnOut = EncoderGemm.MatMulTransposedB(context, layer.Wo);
            AddInPlace(x.Data, attnOut.Data);
            LayerNorm(x, layer.Norm1W, layer.Norm1B, _eps);

            // ── SwiGLU FFN, then residual + norm2 ─────────────────────
            // fc12 is the gate, fc11 the up projection (verified against the
            // official ONNX export: Sigmoid reads fc12).
            var up = EncoderGemm.MatMulTransposedB(x, layer.Fc11);
            var gate = EncoderGemm.MatMulTransposedB(x, layer.Fc12);
            var gated = new Tensor2D(new float[t * IntermediateSize], t, IntermediateSize);
            Parallel.For(0, t, i =>
            {
                var g = gate.Row(i);
                var u = up.Row(i);
                var o = gated.Row(i);
                for (int j = 0; j < IntermediateSize; j++)
                {
                    float s = g[j];
                    o[j] = s / (1f + MathF.Exp(-s)) * u[j];
                }
            });
            var mlpOut = EncoderGemm.MatMulTransposedB(gated, layer.Fc2);
            AddInPlace(x.Data, mlpOut.Data);
            LayerNorm(x, layer.Norm2W, layer.Norm2B, _eps);
        }
        return x;
    }

    /// <summary>LayerNorm with weight and bias, row by row.</summary>
    private static void LayerNorm(Tensor2D x, float[] weight, float[] bias, double eps)
    {
        int cols = x.Cols;
        KernelPool.For(x.Rows, r =>
        {
            var row = x.Data.AsSpan(r * cols, cols);
            double mean = 0;
            for (int i = 0; i < cols; i++)
            {
                mean += row[i];
            }
            mean /= cols;
            double var = 0;
            for (int i = 0; i < cols; i++)
            {
                double d = row[i] - mean;
                var += d * d;
            }
            double inv = 1.0 / Math.Sqrt(var / cols + eps);
            for (int i = 0; i < cols; i++)
            {
                row[i] = (float)((row[i] - mean) * inv * weight[i] + bias[i]);
            }
        });
    }

    private static float[] InverseFrequencies(double theta, int headDim)
    {
        var inv = new float[headDim / 2];
        for (int i = 0; i < inv.Length; i++)
        {
            inv[i] = 1f / MathF.Pow((float)theta, (2 * i) / (float)headDim);
        }
        return inv;
    }

    /// <summary>Rotate-half RoPE on the q and k thirds of the fused projection.</summary>
    private void ApplyRope(Tensor2D qkv, int[] pos, float[] invFreq)
    {
        int h = HiddenSize, d = HeadDim, half = d / 2;
        Parallel.For(0, qkv.Rows, i =>
        {
            Span<float> cos = stackalloc float[half];
            Span<float> sin = stackalloc float[half];
            for (int f = 0; f < half; f++)
            {
                float angle = pos[i] * invFreq[f];
                cos[f] = MathF.Cos(angle);
                sin[f] = MathF.Sin(angle);
            }
            var row = qkv.Row(i);
            for (int part = 0; part < 2; part++)
            {
                for (int head = 0; head < NumHeads; head++)
                {
                    var v = row.Slice(part * h + head * d, d);
                    for (int f = 0; f < half; f++)
                    {
                        float a = v[f], b = v[f + half];
                        v[f] = a * cos[f] - b * sin[f];
                        v[f + half] = b * cos[f] + a * sin[f];
                    }
                }
            }
        });
    }

    /// <summary>Full bidirectional softmax attention per head; the output is
    /// heads concatenated back to T × hidden.</summary>
    private Tensor2D Attend(Tensor2D qkv, int t)
    {
        int h = HiddenSize, d = HeadDim;
        float scale = 1f / MathF.Sqrt(d);
        var output = new float[t * h];
        Parallel.For(0, NumHeads * t, work =>
        {
            int head = work / t, i = work % t;
            var q = qkv.Row(i).Slice(head * d, d);
            var scores = new float[t];
            float max = float.NegativeInfinity;
            for (int j = 0; j < t; j++)
            {
                float s = TensorOps.Dot(q, qkv.Row(j).Slice(h + head * d, d)) * scale;
                scores[j] = s;
                if (s > max)
                {
                    max = s;
                }
            }
            double sum = 0;
            for (int j = 0; j < t; j++)
            {
                float e = MathF.Exp(scores[j] - max);
                scores[j] = e;
                sum += e;
            }
            var o = output.AsSpan(i * h + head * d, d);
            float inv = (float)(1.0 / sum);
            for (int j = 0; j < t; j++)
            {
                float p = scores[j] * inv;
                if (p == 0f)
                {
                    continue;
                }
                var v = qkv.Row(j).Slice(2 * h + head * d, d);
                for (int k = 0; k < d; k++)
                {
                    o[k] += p * v[k];
                }
            }
        });
        return new Tensor2D(output, t, h);
    }

    private static void AddInPlace(float[] a, float[] b)
    {
        Parallel.For(0, a.Length, i => a[i] += b[i]);
    }
}
