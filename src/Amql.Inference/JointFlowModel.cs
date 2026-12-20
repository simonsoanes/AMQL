using Amql.Hf;
using Amql.Vindex3;
using static Amql.Inference.ImageOps;

namespace Amql.Inference;

/// <summary>Text-to-image execution of a judged <see cref="ImagePlan"/> whose denoiser is a joint
/// transformer over text then image rows, modulated by the noise level, conditioned by a
/// decoder-only text stack and decoded by a convolutional latent decoder. Every tensor name
/// and unstated fact comes from the plan. No image-input slots.</summary>
internal sealed class JointFlowModel : NativeImageModel
{
    public const string Kind = ImagePlan.JointModulated;

    private readonly ImageWeightCache _cache;
    private readonly SemaphoreSlim _generation = new(1, 1);
    private readonly string _root;
    private readonly Action<Action> _turn;
    private readonly HfTokenizer _tokenizer;
    private readonly ConditionerPlan _text;
    private readonly DenoiserPlan _flow;
    private readonly DecoderPlan _codec;
    private readonly float[] _sigmas;
    private readonly int _width;
    public override string Quantization { get; }

    public JointFlowModel(string root, ImagePipeline pipeline, ImagePlan plan, OperandStore store, Action<Action> turn)
    {
        _root = Path.GetFullPath(root);
        _turn = turn;
        _cache = new ImageWeightCache(turn);
        (_text, _flow, _codec) = (plan.Conditioner, plan.Denoiser, plan.Decoder);
        _sigmas = ImageFlow.Schedule(pipeline);
        _width = checked(_flow.Heads * _flow.HeadDim);
        _tokenizer = HfTokenizer.FromModelDir(root);
        // ImagePlanner has already validated the logical shapes. Report the stored formats.
        var formats = new HashSet<string>(StringComparer.Ordinal);
        void Record(string id, string stem)
        {
            string name = stem + ".weight";
            formats.Add(store.RawFp4LayoutOf(id, name) is { } fp ? fp.Mxfp4 ? "MXFP4" : "NVFP4"
                : store.TensorInfo(id, name).Dtype.ToString());
        }
        Record(ImagePipeline.Text, _text.Embedding);
        Record(ImagePipeline.Flow, _flow.Tensors["image_in"]);
        Record(ImagePipeline.Flow, _flow.Tensors["out"]);
        for (int i = 0; i < _flow.Layers; i++)
            foreach (string role in new[] { "q", "k", "v", "o", "ffn_gate", "ffn_up", "ffn_down" })
                Record(ImagePipeline.Flow, Block(role, i));
        Quantization = string.Join("+", formats.Order());
    }

    private string Block(string role, int layer) => ImagePlan.Layer(_flow.Block[role], layer);
    private string Layer(string role, int layer) => ImagePlan.Layer(_text.Roles[role], layer);

    public override void ValidateSize(int width, int height)
    {
        int step = 2 * _codec.Scale;
        if (width <= 0 || height <= 0 || width > 4096 || height > 4096 || width % step != 0 || height % step != 0)
            throw new ImageException($"Use multiples of {step} up to 4096 pixels.");
    }

    public override IDisposable SuspendResidency(bool background = false) => _cache.Suspend(background);
    public override void Dispose() => _cache.Dispose();

    public override RgbImage Generate(string prompt, int width, int height, int seed, CancellationToken cancel = default)
    {
        ValidateSize(width, height);
        ArgumentException.ThrowIfNullOrWhiteSpace(prompt);
        cancel.ThrowIfCancellationRequested();
        _generation.Wait(cancel);
        try { return GenerateCore(prompt, width, height, seed, cancel); }
        catch { _cache.Trim(); throw; }
        finally { _generation.Release(); }
    }

    private RgbImage GenerateCore(string prompt, int width, int height, int seed, CancellationToken cancel)
    {
        var clock = System.Diagnostics.Stopwatch.StartNew();
        void Mark(string phase)
        {
            if (Environment.GetEnvironmentVariable("AMQL_IMAGE_PROFILE") == "1")
                Console.Error.WriteLine($"image {phase}: {clock.Elapsed.TotalMilliseconds:F1} ms");
            clock.Restart();
        }
        using var container = Vindex3Container.Open(_root);
        using var store = container.CreateOperandStore();
        float[] context;
        using (var text = new ImageOps(store, ImagePipeline.Text, _turn, cancel, _cache))
            context = EncodePrompt(store, text, prompt);
        Mark("conditioner");
        int w = width / _codec.Scale, h = height / _codec.Scale;
        var latent = new float[checked(w * h * _flow.Channels)];
        var random = new Random(seed);
        for (int i = 0; i < latent.Length; i++)
            latent[i] = (float)(Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(Math.Tau * random.NextDouble()));
        using (var flow = new ImageOps(store, ImagePipeline.Flow, _turn, cancel, _cache))
        {
            var text = ProjectText(flow, context);
            var rotary = Rotary.Joint(_flow, text.Length / _width, w, h);
            var zero = Time(flow, 0);
            Mark("flow setup");
            for (int i = 0; i + 1 < _sigmas.Length; i++)
            {
                float[] velocity = Predict(flow, latent, text, rotary, zero, _sigmas[i]);
                ImageFlow.Step(latent, velocity, _sigmas[i], _sigmas[i + 1]);
                Mark($"flow step {i + 1}");
            }
        }
        Mark("flow release");
        using var vae = new ImageOps(store, ImagePipeline.Codec, _turn, cancel, _cache);
        var result = vae.Decode(_codec, latent, w, h);
        Mark("decoder");
        return result;
    }

    private float[] EncodePrompt(OperandStore store, ImageOps ops, string prompt)
    {
        var ids = _tokenizer.EncodeToIds(_text.PromptTemplate.Replace("{prompt}", prompt, StringComparison.Ordinal)).ToArray();
        int drop = _text.DropPrefix.Length == 0 ? 0 : _tokenizer.EncodeToIds(_text.DropPrefix).Count;
        if (ids.Length > _text.MaxTokens) throw new ImageException($"Image prompt exceeds {_text.MaxTokens} tokens.");
        if (drop >= ids.Length) throw new ImageException("The prompt template leaves no conditioning tokens.");
        int width = _text.Width, dim = _text.HeadDim;
        float eps = _text.Eps, offset = _text.NormWeightOffset;
        var rotary = Rotary.Text(dim, ids.Length, _text.RopeTheta, _text.RopeInterleaved);
        var x = new float[checked(ids.Length * width)];
        store.ReadRowsWidened(new OperandRef(ImagePipeline.Text, _text.Embedding + ".weight"),
            Array.ConvertAll(ids, id => (long)id), x);
        for (int layer = 0; layer < _text.Layers; layer++)
        {
            float[] Gains(string role) => ops.Vector(Layer(role, layer) + ".weight");
            var input = Norm(x, width, eps, Gains(TensorRoles.AttnIn), offset: offset);
            var q = Norm(ops.Linear(input, Layer(TensorRoles.Q, layer)), dim, eps, Gains(TensorRoles.QNorm), offset: offset);
            var k = Norm(ops.Linear(input, Layer(TensorRoles.K, layer)), dim, eps, Gains(TensorRoles.KNorm), offset: offset);
            rotary.Apply(q, _text.Heads);
            rotary.Apply(k, _text.KvHeads);
            var attention = ops.Attention(q, k, ops.Linear(input, Layer(TensorRoles.V, layer)),
                _text.Heads, _text.KvHeads, dim, ids.Length);
            Add(x, ops.Linear(attention, Layer(TensorRoles.O, layer)));
            input = Norm(x, width, eps, Gains(TensorRoles.FfnIn), offset: offset);
            Add(x, ops.FeedForward(input, Layer(TensorRoles.Gate, layer), Layer(TensorRoles.Up, layer),
                Layer(TensorRoles.Down, layer)));
        }
        if (!_text.BeforeFinalNorm && _text.FinalNorm is { } final)
            x = Norm(x, width, eps, ops.Vector(final + ".weight"), offset: offset);
        return x[(drop * width)..];
    }

    private float[] ProjectText(ImageOps ops, float[] context)
    {
        var gains = ops.Vector(_flow.Tensors["text_norm"] + ".weight");
        var x = ops.Linear(Norm(context, gains.Length, _flow.Eps, gains, offset: _flow.TextNormWeightOffset),
            _flow.Tensors["text_in"]);
        if (!_flow.Tensors.TryGetValue("text_out", out var outer)) return x;
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            x[i] = 0.5f * v * (1 + MathF.Tanh(0.79788456f * (v + 0.044715f * v * v * v)));
        }
        return ops.Linear(x, outer);
    }

    private float[] Time(ImageOps ops, float sigma)
    {
        int half = _flow.TimeFeatures / 2;
        var features = new float[2 * half];
        for (int i = 0; i < half; i++)
        {
            float angle = sigma * _flow.TimeScale * MathF.Pow(10000, -i / (float)half);
            var (sin, cos) = MathF.SinCos(angle);
            (features[i], features[half + i]) = _flow.TimeCosFirst ? (cos, sin) : (sin, cos);
        }
        var hidden = ops.Linear(features, _flow.Tensors["time_in"]);
        var embedding = ops.Linear(Array.ConvertAll(hidden, Silu), _flow.Tensors["time_out"]);
        return Array.ConvertAll(embedding, Silu);
    }

    private float[] Predict(ImageOps ops, float[] latent, float[] text, Rotary rotary, float[] zero, float sigma)
    {
        int prefix = text.Length / _width;
        float[] x = [.. text, .. ops.Linear(latent, _flow.Tensors["image_in"])];
        var time = Time(ops, sigma);
        var modulation = ops.Linear(_flow.ModulationReadsZeroTime ? [.. zero, .. time] : time, _flow.Tensors["modulation"]);
        if (modulation.Length != 8 * _width) throw new ImageException("Expected eight modulation chunks.");
        if (_flow.GateTanh)
            for (int i = 0; i < modulation.Length; i++)
                if ((i / _width) % 2 == 1) modulation[i] = MathF.Tanh(modulation[i]);

        void Modulate(float[] values, int part)
        {
            for (int start = 0; start < x.Length; start += _width)
            {
                int at = (part + (start < text.Length ? 0 : 4)) * _width;
                for (int j = 0; j < _width; j++)
                    values[start + j] *= (part % 2 == 0 ? 1 : 0) + modulation[at + j];
            }
        }
        int heads = _flow.Heads, dim = _flow.HeadDim;
        float eps = _flow.Eps;
        if (!ops.TryJointBlocks(x, modulation, rotary.Pairs, prefix, heads, dim, _flow.Layers, eps, _flow.Block))
        for (int layer = 0; layer < _flow.Layers; layer++)
        {
            var input = Norm(x, _width, eps, center: true);
            Modulate(input, 0);
            var q = Norm(ops.Linear(input, Block("q", layer)), dim, eps, ops.Vector(Block("q_norm", layer) + ".weight"));
            var k = Norm(ops.Linear(input, Block("k", layer)), dim, eps, ops.Vector(Block("k_norm", layer) + ".weight"));
            rotary.Apply(q, heads);
            rotary.Apply(k, heads);
            var attention = ops.Attention(q, k, ops.Linear(input, Block("v", layer)), heads, heads, dim, prefix);
            var residual = ops.Linear(attention, Block("o", layer));
            Modulate(residual, 1);
            Add(x, residual);
            input = Norm(x, _width, eps, center: true);
            Modulate(input, 2);
            residual = ops.FeedForward(input, Block("ffn_gate", layer), Block("ffn_up", layer), Block("ffn_down", layer));
            Modulate(residual, 3);
            Add(x, residual);
        }
        var output = Norm(x[text.Length..], _width, eps, center: true);
        var scale = ops.Linear(time, _flow.Tensors["out_modulation"]);
        for (int i = 0; i < output.Length; i++) output[i] *= 1 + scale[i % _width];
        return ops.Linear(output, _flow.Tensors["out"]);
    }

    // Rotary tables: the text stack's pairs are split halves or adjacent dims as its family's
    // conventions say; the joint stack's are adjacent pairs with independent frequency ranges per axis.
    private sealed class Rotary(int dim, int count, bool adjacent)
    {
        private readonly (float Sin, float Cos)[] _angles = new (float, float)[count * (dim / 2)];

        private float[]? _pairs;
        public float[] Pairs => _pairs ??= System.Runtime.InteropServices.MemoryMarshal
            .Cast<(float Sin, float Cos), float>(_angles.AsSpan()).ToArray();

        public static Rotary Text(int dim, int count, float theta, bool adjacent)
        {
            var table = new Rotary(dim, count, adjacent);
            for (int row = 0; row < count; row++)
            for (int i = 0; i < dim / 2; i++)
                table._angles[row * (dim / 2) + i] = MathF.SinCos(row * MathF.Pow(theta, -2f * i / dim));
            return table;
        }

        public static Rotary Joint(DenoiserPlan plan, int prefix, int w, int h)
        {
            var axes = plan.RopeAxes;
            var table = new Rotary(axes.Sum(), prefix + w * h, true);
            int index = 0;
            for (int row = 0; row < prefix + w * h; row++)
            for (int a = 0; a < 3; a++)
            {
                int pos = row < prefix ? row : a switch
                {
                    0 => plan.RopeFrameAfterText ? prefix : 0,
                    1 => (row - prefix) / w - (plan.RopeCentred ? (h + 1) / 2 : 0),
                    _ => (row - prefix) % w - (plan.RopeCentred ? (w + 1) / 2 : 0),
                };
                for (int i = 0; i < axes[a]; i += 2)
                    table._angles[index++] = MathF.SinCos(pos * MathF.Pow(plan.RopeTheta, -(float)i / axes[a]));
            }
            return table;
        }

        public void Apply(float[] x, int heads)
        {
            if (x.Length != checked(count * heads * dim)) throw new ImageException("Invalid rotary input.");
            for (int row = 0; row < count; row++)
            for (int head = 0; head < heads; head++)
            for (int i = 0; i < dim / 2; i++)
            {
                var (sin, cos) = _angles[row * (dim / 2) + i];
                int a = (row * heads + head) * dim + (adjacent ? 2 * i : i);
                int b = a + (adjacent ? 1 : dim / 2);
                (x[a], x[b]) = (cos * x[a] - sin * x[b], sin * x[a] + cos * x[b]);
            }
        }
    }
}
