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

    private static long _nextModel;

    /// <summary>Device-resident weights for the fused GPU forward.</summary>
    private sealed class GpuWeights
    {
        public bool Fp16;
        public long GraphId;
        public IntPtr Words, TokenTypes, EmbLnW, EmbLnB;
        public IntPtr[] Wqkv = Array.Empty<IntPtr>(), Wo = Array.Empty<IntPtr>();
        public IntPtr[] N1W = Array.Empty<IntPtr>(), N1B = Array.Empty<IntPtr>();
        public IntPtr[] Fc11 = Array.Empty<IntPtr>(), Fc12 = Array.Empty<IntPtr>(), Fc2 = Array.Empty<IntPtr>();
        public IntPtr[] N2W = Array.Empty<IntPtr>(), N2B = Array.Empty<IntPtr>();
    }

    private readonly float[] _words;
    private readonly float[] _tokenTypes;
    private readonly float[] _embNormW, _embNormB;
    private readonly Layer[] _layers;
    private readonly double _eps;
    private readonly GpuWeights? _gpu;
    private int _reportedFallback;
    internal bool UsingFp16 => _gpu is { Fp16: true } && _reportedFallback == 0;
    private readonly float _ropeTheta;

    [System.Runtime.InteropServices.DllImport("amql_cuda")]
    private static extern int amql_nomic_forward(int[] ids, int t,
        int hidden, int heads, int headDim, int inter, int layers, float eps, float ropeTheta, int vocab,
        IntPtr words, IntPtr tokenTypes, IntPtr embLnW, IntPtr embLnB,
        IntPtr[] wqkv, IntPtr[] wo, IntPtr[] n1w, IntPtr[] n1b,
        IntPtr[] fc11, IntPtr[] fc12, IntPtr[] fc2, IntPtr[] n2w, IntPtr[] n2b,
        float[] output);

    [System.Runtime.InteropServices.DllImport("amql_cuda")]
    private static extern int amql_nomic_fast_available();

    [System.Runtime.InteropServices.DllImport("amql_cuda")]
    private static extern int amql_nomic_independent();

    internal bool Independent { get; }

    private static bool IndependentAvailable()
    {
        if (Environment.GetEnvironmentVariable("AMQL_NOMIC_INDEPENDENT") == "0") return false;
        try { return amql_nomic_independent() != 0; }
        catch (EntryPointNotFoundException) { return false; }
    }

    [System.Runtime.InteropServices.DllImport("amql_cuda")]
    private static extern int amql_nomic_forward_ex(int[] ids, int t,
        int hidden, int heads, int headDim, int inter, int layers, float eps, float ropeTheta, int vocab,
        IntPtr words, IntPtr tokenTypes, IntPtr embLnW, IntPtr embLnB,
        IntPtr[] wqkv, IntPtr[] wo, IntPtr[] n1w, IntPtr[] n1b,
        IntPtr[] fc11, IntPtr[] fc12, IntPtr[] fc2, IntPtr[] n2w, IntPtr[] n2b,
        float[] output, int fp16, long model);

    private static bool FastAvailable()
    {
        if (!CudaShim.Enabled) return false;
        try { return amql_nomic_fast_available() != 0; }
        catch (EntryPointNotFoundException) { return false; } // older native library
    }

    public int HiddenSize { get; }
    public int NumHeads { get; }
    public int HeadDim { get; }
    public int IntermediateSize { get; }
    public int VocabSize { get; }
    public int NumLayers => _layers.Length;
    public long ContextLength { get; }

    private NomicBertEncoder(float[] words, float[] tokenTypes, float[] embNormW, float[] embNormB,
        Layer[] layers, double eps, int hidden, int heads, int headDim, int intermediate, int vocab, long context,
        GpuWeights? gpu, float ropeTheta)
    {
        _words = words;
        _tokenTypes = tokenTypes;
        _embNormW = embNormW;
        _embNormB = embNormB;
        _layers = layers;
        _eps = eps;
        _gpu = gpu;
        Independent = gpu is not null && IndependentAvailable();
        _ropeTheta = ropeTheta;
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
        bool fast = FastAvailable();
        bool fp16 = fast && Environment.GetEnvironmentVariable("AMQL_NOMIC_FP16") != "0";
        bool graphs = fast && Environment.GetEnvironmentVariable("AMQL_NOMIC_GRAPHS") != "0";
        const string stack = "target.encoder_stack";
        IntPtr Projection(Tensor2D t) => fp16 ? t.DeviceWeightF16 : t.DeviceWeightF32;

        Tensor2D Mat(string obj, string name, int rows, int cols)
        {
            var r = store.Resolve(obj, name);
            if (r.Shape.Length != 2 || r.Shape[0] != rows || r.Shape[1] != cols)
            {
                throw new ContainerException($"{obj}/{name}: expected [{rows}x{cols}], found [{string.Join("x", r.Shape)}]");
            }
            var f32 = BitPattern.WidenToF32(r.Dtype, r.Payload);
            var t = new Tensor2D(f32, rows, cols);
            if (fp16 && obj == stack)
            {
                var bytes = new byte[f32.Length * sizeof(ushort)];
                var halves = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Half>(bytes);
                for (int i = 0; i < f32.Length; i++) halves[i] = (Half)f32[i];
                t.DeviceWeightF16 = CudaShim.UploadRawF16($"nomic/{obj}/{name}", bytes, rows, cols);
            }
            else if (CudaShim.Enabled)
            {
                t.DeviceWeightF32 = CudaShim.UploadRawF32($"{obj}/{name}", f32, rows, cols);
            }
            return t;
        }

        var wordsT = Mat("target.embedding", "word_embeddings.weight", vocab, hidden);
        var tokenTypesT = Mat("target.embedding", "token_type_embeddings.weight", 2, hidden);
        var words = wordsT.Data;
        var tokenTypes = tokenTypesT.Data;
        var embNormW = Vec("target.final_norm", "weight", hidden);
        var embNormB = Vec("target.final_norm", "bias", hidden);

        var policies = component.Attention ?? throw new ContainerException("encoder declares no per-layer attention table");
        var layers = new Layer[component.NumLayers];
        float ropeTheta = 10000f;
        for (int l = 0; l < layers.Length; l++)
        {
            var policy = policies[l];
            if (policy.Operator != LayerOperators.Softmax || policy.Span != AttentionSpan.Full ||
                policy.Position is not PositionRope rope)
            {
                throw new UnsupportedOperatorException($"layer {l}: nomic-bert serves full-span RoPE softmax attention only");
            }
            ropeTheta = (float)rope.Theta;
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

        // Build the GPU-resident weight set for the fused forward. The matrices already
        // carry a device copy from Mat(); upload the small norm vectors too. If any upload
        // fails (or no CUDA), the encoder falls back to the managed CPU path.
        GpuWeights? gpu = null;
        if (CudaShim.Enabled && headDim is > 0 and <= 256 &&
            wordsT.DeviceWeightF32 != IntPtr.Zero && tokenTypesT.DeviceWeightF32 != IntPtr.Zero)
        {
            IntPtr Up(float[] v, string key) => CudaShim.UploadRawF32(key, v, 1, v.Length);
            var g = new GpuWeights
            {
                Fp16 = fp16,
                GraphId = graphs ? Interlocked.Increment(ref _nextModel) : 0,
                Words = wordsT.DeviceWeightF32,
                TokenTypes = tokenTypesT.DeviceWeightF32,
                EmbLnW = Up(embNormW, "nomic/emb_ln.w"),
                EmbLnB = Up(embNormB, "nomic/emb_ln.b"),
                Wqkv = layers.Select(x => Projection(x.Wqkv)).ToArray(),
                Wo = layers.Select(x => Projection(x.Wo)).ToArray(),
                Fc11 = layers.Select(x => Projection(x.Fc11)).ToArray(),
                Fc12 = layers.Select(x => Projection(x.Fc12)).ToArray(),
                Fc2 = layers.Select(x => Projection(x.Fc2)).ToArray(),
                N1W = layers.Select((x, l) => Up(x.Norm1W, $"nomic/{l}/n1.w")).ToArray(),
                N1B = layers.Select((x, l) => Up(x.Norm1B, $"nomic/{l}/n1.b")).ToArray(),
                N2W = layers.Select((x, l) => Up(x.Norm2W, $"nomic/{l}/n2.w")).ToArray(),
                N2B = layers.Select((x, l) => Up(x.Norm2B, $"nomic/{l}/n2.b")).ToArray(),
            };
            bool allPresent = g.EmbLnW != IntPtr.Zero && g.EmbLnB != IntPtr.Zero &&
                g.Wqkv.All(p => p != IntPtr.Zero) && g.Wo.All(p => p != IntPtr.Zero) &&
                g.Fc11.All(p => p != IntPtr.Zero) && g.Fc12.All(p => p != IntPtr.Zero) && g.Fc2.All(p => p != IntPtr.Zero) &&
                g.N1W.All(p => p != IntPtr.Zero) && g.N1B.All(p => p != IntPtr.Zero) &&
                g.N2W.All(p => p != IntPtr.Zero) && g.N2B.All(p => p != IntPtr.Zero);
            if (allPresent)
            {
                gpu = g;
            }
        }

        if (gpu is null && CudaShim.Enabled)
            Console.Error.WriteLine("Nomic GPU weights unavailable. Using CPU inference.");
        return new NomicBertEncoder(words, tokenTypes, embNormW, embNormB, layers, eps,
            hidden, heads, headDim, inter, vocab, surface.ContextLength ?? long.MaxValue, gpu, ropeTheta);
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
        // GPU-resident forward: the whole stack runs on the device, activation never
        // returns to the host between projections. Falls back to the managed path below
        // if the native call reports any failure.
        if (_gpu is { } g)
        {
            var outBuf = new float[t * h];
            int rc = g.Fp16 || g.GraphId != 0
                ? amql_nomic_forward_ex(ids.ToArray(), t, h, NumHeads, HeadDim, IntermediateSize, NumLayers,
                    (float)_eps, _ropeTheta, VocabSize,
                    g.Words, g.TokenTypes, g.EmbLnW, g.EmbLnB,
                    g.Wqkv, g.Wo, g.N1W, g.N1B, g.Fc11, g.Fc12, g.Fc2, g.N2W, g.N2B, outBuf, g.Fp16 ? 1 : 0, g.GraphId)
                : amql_nomic_forward(ids.ToArray(), t, h, NumHeads, HeadDim, IntermediateSize, NumLayers,
                    (float)_eps, _ropeTheta, VocabSize,
                    g.Words, g.TokenTypes, g.EmbLnW, g.EmbLnB,
                    g.Wqkv, g.Wo, g.N1W, g.N1B, g.Fc11, g.Fc12, g.Fc2, g.N2W, g.N2B, outBuf);
            if (rc == 0)
            {
                return new Tensor2D(outBuf, t, h);
            }
            if (Interlocked.Exchange(ref _reportedFallback, 1) == 0)
                Console.Error.WriteLine($"Nomic GPU forward failed (code {rc}, {t} tokens). Falling back to CPU.");
        }
        // EncoderGemm can redispatch to the shared CUDA buffers. An isolated
        // forward that failed has no device gate, so expose host weights only.
        Tensor2D Project(Tensor2D input, Tensor2D weight) =>
            EncoderGemm.MatMulTransposedB(input, Independent
                ? new Tensor2D(weight.Data, weight.Rows, weight.Cols) : weight);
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
            var qkv = Project(x, layer.Wqkv);
            ApplyRope(qkv, pos, layer.InvFreq);
            var context = Attend(qkv, t);
            var attnOut = Project(context, layer.Wo);
            AddInPlace(x.Data, attnOut.Data);
            LayerNorm(x, layer.Norm1W, layer.Norm1B, _eps);

            // ── SwiGLU FFN, then residual + norm2 ─────────────────────
            // fc12 is the gate, fc11 the up projection (verified against the
            // official ONNX export: Sigmoid reads fc12).
            var up = Project(x, layer.Fc11);
            var gate = Project(x, layer.Fc12);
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
            var mlpOut = Project(gated, layer.Fc2);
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
