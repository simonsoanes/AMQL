using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Merge;

/// <summary>
/// The recurrent layout a converted layer takes: a gated delta rule (the runtime's <c>linear_attention</c>
/// operator, Gated DeltaNet) with <see cref="KeyHeads"/> query/key heads of <see cref="KeyHeadDim"/>, repeated to
/// <see cref="ValueHeads"/> value heads of <see cref="ValueHeadDim"/>, a depthwise causal conv of
/// <see cref="ConvKernel"/> taps over the q/k/v stream, and a gated RMS norm whose gate on z is a sigmoid or SiLU.
/// One layout serves every linear layer of a component (it is the component's surface).
/// </summary>
public sealed record GdnGeometry(int KeyHeads, int KeyHeadDim, int ValueHeads, int ValueHeadDim, int ConvKernel, bool SigmoidGate)
{
    public int KeyDim => KeyHeads * KeyHeadDim;
    public int ValueDim => ValueHeads * ValueHeadDim;
    public int ConvDim => 2 * KeyDim + ValueDim;

    /// <summary>Why the GPU engine cannot run layers of this layout, or null. Such a model runs only on the managed
    /// (CPU) runtime: <see cref="DecodeSession"/> falls back to it when the engine refuses the plan.</summary>
    public string? EngineRefusal() => GpuEngine.LinearGeometryRefusal(KeyHeads, KeyHeadDim, ValueHeads, ValueHeadDim, ConvKernel);

    /// <summary>Bytes of one sequence's recurrent state: the f32 delta-rule state (value heads × dk × dv) and the
    /// f32 conv history (kernel − 1 rows of the q/k/v stream). Constant in the context length.</summary>
    public long StateBytes => 4L * ValueHeads * KeyHeadDim * ValueHeadDim + 4L * (ConvKernel - 1) * ConvDim;
}

/// <summary>One converted layer's gated-delta mixer: each tensor's shape and f32 values, keyed by its name under
/// <c>{layer}.linear_attn.</c> (<c>in_proj_qkv.weight</c>, <c>A_log</c>, …).</summary>
public sealed record ConvertedMixer(int Layer, IReadOnlyDictionary<string, (long[] Shape, float[] Values)> Tensors);

/// <summary>
/// Converts softmax attention layers into gated-delta (linear attention) layers: the new mixer is initialised from
/// the attention projections (Q→q, K→k, V→v, O→out, after "The Mamba in the Llama", Wang et al. 2024, and LoLCATs,
/// Zhang et al. 2024) and written into a new container the runtime loads. Everything is read from the plan and the
/// graph, never from a family name. See docs/optimise.md, "Convert attention to recurrent layers".
/// </summary>
public static class MixerConversion
{
    public const string Module = "linear_attn";

    /// <summary>The tensors of a gated-delta mixer, as the planner binds them.</summary>
    public static readonly string[] TensorNames =
    [
        "in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight",
        "conv1d.weight", "A_log", "dt_bias", "norm.weight", "out_proj.weight",
    ];

    /// <summary>Conv taps of a new surface (the Gated DeltaNet default).</summary>
    public const int DefaultConvKernel = 4;

    /// <summary>Why the stack cannot be converted at all, or null.</summary>
    public static string? StackRefusal(ComponentOpPlan plan)
    {
        if (plan.DepthLoop is not null || plan.BlockResidual is not null || plan.Visits is not null)
            return "a looped or block-residual stack reads layers out of order; its layers cannot be converted independently";
        if (plan.Diffusion is not null) return "a masked-diffusion stack is not converted";
        if (plan.FinalMixer is not null || plan.Layers.Any(l => l.MixerHyperConnection is not null))
            return "a hyper-connection stack is not converted";
        if (plan.Layers.Any(l => l.Ngram is not null || l.MixerInputMix is not null || l.FfnInputMix is not null))
            return "a stack with depth-linked inputs is not converted";
        // A row-exact layer anywhere (a selection-biased or packed MoE router, a conditioned attention, a q input norm,
        // …) makes the whole stack run by visit, whose path has no gated-delta layer: a converted model would not run.
        if (plan.RunsByVisit)
            return "the stack runs by visit (it has row-exact layers); the visit path has no gated-delta layers";
        return null;
    }

    /// <summary>Why the decoder stack <paramref name="stackId"/> cannot take converted mixers, or null: every tensor
    /// must be F32, F16 or BF16. A quantised stack (FP8, NVFP4, integer codes with their scale companions) would need
    /// its new mixers quantised the same way, which is not done here.</summary>
    public static string? PrecisionRefusal(OperandStore store, string stackId)
    {
        foreach (var name in store.TensorNames(stackId))
        {
            var dtype = store.DtypeOf(stackId, name);
            if (dtype is not (Dtype.F32 or Dtype.F16 or Dtype.BF16))
                return $"the decoder stack stores {name} as {dtype}: a quantised stack is not converted (convert the full-precision model, then quantise)";
        }
        return null;
    }

    /// <summary>Why layer <paramref name="layer"/> cannot be converted, or null.</summary>
    public static string? LayerRefusal(ComponentOpPlan plan, int layer)
    {
        if (layer < 0 || layer >= plan.Layers.Count) return $"layer {layer} is outside the {plan.Layers.Count}-layer stack";
        var lp = plan.Layers[layer];
        if (lp.LinearAttention is not null || lp.Conv is not null)
            return $"layer {layer} is already recurrent";
        if (lp.Attention is not { } a) return $"layer {layer} has no softmax attention";
        if (lp.IsRowOnly) return $"layer {layer} runs row by row";
        string? Has(bool present, string what) => present ? $"layer {layer}: {what} has no gated-delta counterpart" : null;
        return Has(a.Indexer is not null, "a sparse indexer")
            ?? Has(a.RelativeBias is not null, "a relative position bias")
            ?? Has(a.Sink is not null, "attention sinks")
            ?? Has(a.OutputGateProjection is not null, "a separate output-gate projection")
            ?? Has(a.KeyConv is not null || a.ValueConv is not null, "a key/value convolution")
            ?? Has(a.SeparateInputs, "separate attention inputs")
            ?? Has(a.HeadGate is not null, "a per-head gate")
            ?? Has(a.QueryChannelScale is not null, "a query channel scale")
            ?? Has(a.LogScaling is not null, "position log-scaling");
    }

    /// <summary>The surface's existing gated-delta layout, or null when the component has no linear layers yet.</summary>
    public static GdnGeometry? ExistingGeometry(ExecutionSurface surface)
    {
        if (surface.LinearAttention is not { ValueKind: JsonValueKind.Object } json) return null;
        int Get(string name) => json.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32()
            : throw new MergeException($"the linear attention surface has no '{name}'");
        bool sigmoid = json.TryGetProperty("gate_activation", out var act) && act.GetString() == "sigmoid";
        return new(Get("key_heads"), Get("key_head_dim"), Get("value_heads"), Get("value_head_dim"), Get("conv_kernel"), sigmoid);
    }

    /// <summary>
    /// The layout a softmax layer converts into: the component's existing one when it has linear layers, otherwise
    /// one key head and one value head per query head (K and V heads repeated across their GQA group, so nothing is
    /// averaged), head dims equal to the attention head dim, a 4-tap conv and a sigmoid output gate.
    /// </summary>
    public static GdnGeometry GeometryFor(ExecutionSurface surface, AttentionOp a) =>
        ExistingGeometry(surface) ?? new(a.NumQHeads, a.HeadDim, a.NumQHeads, a.HeadDim, DefaultConvKernel, SigmoidGate: true);

    /// <summary>Why <paramref name="a"/> cannot take layout <paramref name="g"/>, or null.</summary>
    public static string? GeometryRefusal(GdnGeometry g, AttentionOp a, int layer)
    {
        if (g.KeyHeadDim != a.HeadDim || g.ValueHeadDim != a.HeadDim)
            return $"layer {layer}: head dim {a.HeadDim} differs from the gated-delta layout's {g.KeyHeadDim}/{g.ValueHeadDim}";
        if (g.ValueHeads != a.NumQHeads)
            return $"layer {layer}: {a.NumQHeads} query heads differ from the gated-delta layout's {g.ValueHeads} value heads";
        if (g.ValueHeads % g.KeyHeads != 0 || a.NumQHeads % a.NumKvHeads != 0)
            return $"layer {layer}: head counts do not divide";
        // The attention's output gate is a sigmoid of its gate half; under a SiLU layout that half would be read
        // through the wrong function.
        if (a.OutputGate && !g.SigmoidGate)
            return $"layer {layer}: its sigmoid output gate cannot become the gated-delta layout's SiLU gate";
        return null;
    }

    /// <summary>
    /// The gated-delta mixer initialised from attention layer <paramref name="layer"/>:
    /// <list type="bullet">
    /// <item>q: the query heads (the query half of a gated query projection). With fewer key heads than value heads (an
    /// existing layout), each key head's q is the mean of the query heads that share it.</item>
    /// <item>k and v: each value head takes its query head's KV head (GQA repeat); a shared key head averages the KV
    /// heads of its query heads.</item>
    /// <item>out: the output projection unchanged (value heads = query heads, same order).</item>
    /// <item>z: the attention's sigmoid output gate where it has one, else zero (σ(0) = ½, compensated by a norm weight
    /// of 2; under a SiLU gate, silu(0) = 0, so the layer starts silent and transfer training grows it).</item>
    /// <item>conv: identity (the current position's tap 1), so the stream is silu(projection).</item>
    /// <item>decay: in_proj_a zero, A and dt spread across heads on log scales (A ∈ [1, 16], dt ∈ [1e-3, 1e-1], the
    /// Mamba-2 initial ranges), giving each head its own memory length; β: in_proj_b zero, β = ½.</item>
    /// </list>
    /// Dropped (no counterpart): RoPE (the conv and decay carry position), q/k norms (the delta rule L2-normalises q
    /// and k), projection biases, a sliding window and a logit softcap.
    /// </summary>
    public static ConvertedMixer Initialise(OperandStore store, AttentionOp a, GdnGeometry g, int layer, int hidden)
    {
        if (GeometryRefusal(g, a, layer) is { } why) throw new MergeException(why);
        float[] Read(OperandRef r, long elements)
        {
            var v = store.ResolveWidened(r).Values;
            if (v.LongLength != elements) throw new MergeException($"layer {layer}: {r.TensorName} holds {v.LongLength} values, expected {elements}");
            return v;
        }
        int d = a.HeadDim;
        var wq = Read(a.QProj, (long)a.QProjWidth * hidden);
        var wk = Read(a.KProj, (long)a.KvDim * hidden);
        var wv = a.VFromK ? wk : Read(a.VProj, (long)a.KvDim * hidden);
        var wo = Read(a.OProj, (long)hidden * a.QDim);
        // Row r of query head h (the query half when the projection interleaves [q | gate] per head).
        int QRow(int h, int i) => a.OutputGate ? h * 2 * d + i : h * d + i;
        int qGroup = a.NumQHeads / a.NumKvHeads;          // query heads per KV head
        int kGroup = g.ValueHeads / g.KeyHeads;          // value (= query) heads per key head

        var qkv = new float[(long)g.ConvDim * hidden];
        void Row(float[] dst, long dstRow, float[] src, long srcRow, float weight)
        {
            var to = dst.AsSpan((int)(dstRow * hidden), hidden);
            var from = src.AsSpan((int)(srcRow * hidden), hidden);
            for (int c = 0; c < hidden; c++) to[c] += weight * from[c];
        }
        for (int j = 0; j < g.KeyHeads; j++)
            for (int m = 0; m < kGroup; m++)
            {
                int h = j * kGroup + m;
                for (int i = 0; i < d; i++)
                {
                    Row(qkv, j * d + i, wq, QRow(h, i), 1f / kGroup);
                    Row(qkv, g.KeyDim + j * d + i, wk, (h / qGroup) * d + i, 1f / kGroup);
                }
            }
        for (int h = 0; h < g.ValueHeads; h++)
            for (int i = 0; i < d; i++)
                Row(qkv, 2L * g.KeyDim + h * d + i, wv, (h / qGroup) * d + i, 1f);

        var z = new float[(long)g.ValueDim * hidden];
        if (a.OutputGate)
            for (int h = 0; h < g.ValueHeads; h++)
                for (int i = 0; i < d; i++)
                    Row(z, h * d + i, wq, h * 2 * d + d + i, 1f);

        var conv = new float[(long)g.ConvDim * g.ConvKernel];
        for (int c = 0; c < g.ConvDim; c++) conv[(long)c * g.ConvKernel + g.ConvKernel - 1] = 1f;

        var aLog = new float[g.ValueHeads];
        var dtBias = new float[g.ValueHeads];
        for (int h = 0; h < g.ValueHeads; h++)
        {
            double f = g.ValueHeads == 1 ? 0.5 : h / (double)(g.ValueHeads - 1);
            double aValue = Math.Exp(f * Math.Log(16.0));                       // 1 … 16
            double dt = Math.Exp(Math.Log(1e-3) + f * (Math.Log(1e-1) - Math.Log(1e-3)));   // 1e-3 … 1e-1
            aLog[h] = (float)Math.Log(aValue);
            dtBias[h] = (float)Math.Log(Math.Exp(dt) - 1.0);                  // softplus⁻¹(dt)
        }
        float normValue = a.OutputGate || !g.SigmoidGate ? 1f : 2f;
        var norm = Enumerable.Repeat(normValue, g.ValueHeadDim).ToArray();

        return new ConvertedMixer(layer, new SortedDictionary<string, (long[], float[])>(StringComparer.Ordinal)
        {
            ["in_proj_qkv.weight"] = ([g.ConvDim, hidden], qkv),
            ["in_proj_z.weight"] = ([g.ValueDim, hidden], z),
            ["in_proj_a.weight"] = ([g.ValueHeads, hidden], new float[(long)g.ValueHeads * hidden]),
            ["in_proj_b.weight"] = ([g.ValueHeads, hidden], new float[(long)g.ValueHeads * hidden]),
            ["conv1d.weight"] = ([g.ConvDim, 1, g.ConvKernel], conv),
            ["A_log"] = ([g.ValueHeads], aLog),
            ["dt_bias"] = ([g.ValueHeads], dtBias),
            ["norm.weight"] = ([g.ValueHeadDim], norm),
            ["out_proj.weight"] = ([hidden, g.ValueDim], (float[])wo.Clone()),
        });
    }

    /// <summary>The attention operands a converted layer no longer reads.</summary>
    public static IEnumerable<OperandRef> AttentionOperands(AttentionOp a) =>
        new[] { a.QProj, a.KProj, a.VProj, a.OProj, a.QBias, a.KBias, a.VBias, a.OBias, a.QNorm?.Weight, a.QNorm?.Bias,
            a.KNorm?.Weight, a.KNorm?.Bias }.OfType<OperandRef>().Distinct();

    /// <summary>KV-cache bytes one softmax layer holds for a sequence of <paramref name="context"/> tokens at
    /// <paramref name="bytesPerElement"/> (2: BF16 or F16 keys and values); a sliding window caps it
    /// (<paramref name="window"/> when given, a plan's new window, else the layer's own).</summary>
    public static long KvCacheBytes(AttentionOp a, long context, long? window = null, int bytesPerElement = 2)
    {
        long positions = (window ?? a.Window) is { } w && w > 0 ? Math.Min(context, w) : context;
        int kvHeads = a.VFromK ? a.NumKvHeads : 2 * a.NumKvHeads;
        return positions * kvHeads * a.HeadDim * bytesPerElement;
    }

    // ── container ────────────────────────────────────────────────────────

    /// <summary>
    /// Writes <paramref name="dest"/>: <paramref name="source"/> with each of <paramref name="mixers"/>' layers turned
    /// into a gated-delta layer (its attention tensors replaced by the mixer's, its policy row's operator
    /// <c>linear_attention</c>, the component surface given layout <paramref name="g"/> when it had none). The stack
    /// segment, index, graph and token-map are rebuilt; every other file is copied byte for byte. Matrices and the conv
    /// are stored in the attention projections' dtype (F32, BF16 or F16: a quantised stack is refused); A_log, dt_bias
    /// and the norm in F32.
    /// </summary>
    public static void Write(string source, string dest, IReadOnlyList<ConvertedMixer> mixers, GdnGeometry g)
    {
        if (Path.Exists(dest)) throw new MergeException($"convert output '{dest}' already exists");
        if (mixers.Count == 0 || mixers.Select(m => m.Layer).Distinct().Count() != mixers.Count)
            throw new MergeException("convert needs distinct layers");
        using var container = Vindex3Container.Open(source);
        var graph = container.Graph ?? throw new MergeException("the container records no system graph");
        var component = graph.Components.FirstOrDefault(c => c.Role == ComponentRole.PrimaryText)
            ?? throw new MergeException("the container records no primary text component");
        var stack = graph.Objects.FirstOrDefault(o => o.Component == component.Id && o.Kind == ObjectKind.DecoderStack)
            ?? throw new MergeException("the text component owns no decoder stack");
        if (stack.Representations.Count != 1)
            throw new MergeException("refusing to rewrite a decoder stack with several representations");
        string stackRepId = $"{stack.Id}@{stack.Representations[0].Encoding}";
        var entry = container.Index.Representations[stackRepId];
        var surface = component.Execution ?? throw new MergeException("the text component has no execution surface");
        if (ExistingGeometry(surface) is { } existing && existing != g)
            throw new MergeException("the gated-delta layout differs from the component's existing linear layers");

        using var store = container.CreateOperandStore();
        if (PrecisionRefusal(store, stack.Id) is { } precision) throw new MergeException(precision);
        var plan = Planner.Plan(container, component.Id, store);
        if (StackRefusal(plan) is { } stackWhy) throw new MergeException(stackWhy);
        var removed = new HashSet<string>(StringComparer.Ordinal);
        foreach (var m in mixers)
        {
            if (LayerRefusal(plan, m.Layer) is { } why) throw new MergeException(why);
            if (GeometryRefusal(g, plan.Layers[m.Layer].Attention!, m.Layer) is { } shape) throw new MergeException(shape);
            foreach (var r in AttentionOperands(plan.Layers[m.Layer].Attention!))
            {
                if (r.ObjectId != stack.Id) throw new MergeException($"layer {m.Layer}: {r.TensorName} lives outside the decoder stack");
                removed.Add(r.TensorName);
            }
            if (!TensorNames.All(m.Tensors.ContainsKey) || m.Tensors.Count != TensorNames.Length)
                throw new MergeException($"layer {m.Layer}: the mixer does not carry exactly the gated-delta tensors");
        }
        var matrixDtype = store.DtypeOf(stack.Id, plan.Layers[mixers[0].Layer].Attention!.QProj.TensorName);

        string stage = dest + ".partial-" + Guid.NewGuid().ToString("N");
        try
        {
            Directory.CreateDirectory(stage);
            var named = new List<NamedTensorData>();
            string segmentPath = Path.Combine(container.Root, entry.Segment);
            using (var segment = SegmentFile.Open(segmentPath))
            {
                foreach (var t in segment.Header.Tensors)
                {
                    if (removed.Contains(t.Name)) continue;
                    named.Add(new NamedTensorData { Name = t.Name, Dtype = DtypeExtensions.FromLabel(t.Dtype), Shape = t.Shape, Data = segment.ReadBytes(t.Name) });
                }
            }
            foreach (var m in mixers)
                foreach (var (name, (shape, values)) in m.Tensors)
                {
                    string full = $"{m.Layer}.{Module}.{name}";
                    if (named.Any(t => t.Name == full)) throw new MergeException($"the stack already carries {full}");
                    var dtype = name is "A_log" or "dt_bias" or "norm.weight" ? Dtype.F32 : matrixDtype;
                    named.Add(new NamedTensorData { Name = full, Dtype = dtype, Shape = shape, Data = Encode(values, dtype) });
                }
            Directory.CreateDirectory(Path.GetDirectoryName(Path.Combine(stage, entry.Segment))!);
            var written = SegmentWriter.Write(Path.Combine(stage, entry.Segment), stackRepId, named);

            // Index: the stack's new hashes and counts, and what was converted.
            var index = JsonNode.Parse(File.ReadAllBytes(Path.Combine(container.Root, "index.json")))!.AsObject();
            var rep = index["representations"]![stackRepId]!.AsObject();
            rep["tensor_count"] = named.Count;
            rep["payload_bytes"] = written.PayloadBytes;
            rep["payload_sha256"] = written.PayloadSha256Hex;
            rep["segment_sha256"] = written.SegmentSha256Hex;
            var layers = new JsonArray();
            foreach (int l in index["convert"]?["layers"]?.AsArray().Select(n => n!.GetValue<int>()) ?? []) layers.Add(l);
            foreach (int l in mixers.Select(m => m.Layer).Order()) layers.Add(l);
            index["convert"] = new JsonObject
            {
                ["operator"] = LayerOperators.LinearAttention,
                ["layers"] = layers,
                ["from_model"] = container.Index.Model,
            };
            File.WriteAllBytes(Path.Combine(stage, "index.json"), JsonSerializer.SerializeToUtf8Bytes(index, ViJson.Options));

            // Graph: the converted rows' operator, and the surface's layout when it had none.
            string graphRel = container.Index.SystemGraph!;
            var graphNode = JsonNode.Parse(File.ReadAllBytes(Path.Combine(container.Root, graphRel)))!.AsObject();
            var comp = graphNode["components"]!.AsArray().First(c => c!["id"]!.GetValue<string>() == component.Id)!.AsObject();
            var rows = comp["attention"]!.AsArray();
            foreach (var m in mixers)
            {
                var row = rows[m.Layer]!.AsObject();
                row["operator"] = LayerOperators.LinearAttention;
                row["span"] = "full";
                row.Remove("window");
            }
            var execution = comp["execution"]!.AsObject();
            if (execution["linear_attention"] is null)
            {
                execution["linear_attention"] = new JsonObject
                {
                    ["key_heads"] = g.KeyHeads,
                    ["key_head_dim"] = g.KeyHeadDim,
                    ["value_heads"] = g.ValueHeads,
                    ["value_head_dim"] = g.ValueHeadDim,
                    ["conv_kernel"] = g.ConvKernel,
                    ["state_dtype"] = "float32",
                    ["gate_activation"] = g.SigmoidGate ? "sigmoid" : "silu",
                };
            }
            Directory.CreateDirectory(Path.GetDirectoryName(Path.Combine(stage, graphRel))!);
            File.WriteAllBytes(Path.Combine(stage, graphRel), JsonSerializer.SerializeToUtf8Bytes(graphNode, ViJson.Options));

            // Token-map provenance: the removed tensors leave each converted layer's row, the new ones join it.
            string? mapRel = container.Index.TokenMap;
            if (mapRel is not null)
            {
                var manifest = JsonNode.Parse(File.ReadAllBytes(Path.Combine(container.Root, mapRel)))!;
                foreach (var row in manifest["layer_table"]?.AsArray() ?? [])
                {
                    if (row is not JsonObject obj || obj["tensors"] is not JsonObject tensors) continue;
                    int layer = obj["layer"]?.GetValue<int>() ?? -1;
                    if (mixers.FirstOrDefault(m => m.Layer == layer) is not { } mixer) continue;
                    foreach (var key in tensors.Select(p => p.Key).Where(removed.Contains).ToArray()) tensors.Remove(key);
                    foreach (var name in mixer.Tensors.Keys) tensors[$"{layer}.{Module}.{name}"] = new JsonObject { ["operation"] = "converted" };
                }
                File.WriteAllBytes(Path.Combine(stage, mapRel), JsonSerializer.SerializeToUtf8Bytes(manifest, ViJson.Options));
            }

            foreach (var file in Directory.EnumerateFiles(container.Root, "*", SearchOption.AllDirectories))
            {
                string rel = Path.GetRelativePath(container.Root, file).Replace('\\', '/');
                if (rel is "index.json" || rel == graphRel || rel == mapRel || rel == entry.Segment) continue;
                string to = Path.Combine(stage, rel);
                Directory.CreateDirectory(Path.GetDirectoryName(to)!);
                File.Copy(file, to);
            }
            Directory.Move(stage, dest);
        }
        finally
        {
            if (Directory.Exists(stage)) Directory.Delete(stage, true);
        }
    }

    private static byte[] Encode(float[] values, Dtype dtype)
    {
        switch (dtype)
        {
            case Dtype.F32:
            {
                var bytes = new byte[values.LongLength * 4];
                Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
                return bytes;
            }
            case Dtype.BF16:
            {
                var bytes = new byte[values.LongLength * 2];
                for (long i = 0; i < values.LongLength; i++)
                    BitConverter.TryWriteBytes(bytes.AsSpan((int)(2 * i), 2), BitPattern.EncodeBf16(values[i]));
                return bytes;
            }
            case Dtype.F16:
            {
                var bytes = new byte[values.LongLength * 2];
                for (long i = 0; i < values.LongLength; i++)
                    BitConverter.TryWriteBytes(bytes.AsSpan((int)(2 * i), 2), (Half)values[i]);
                return bytes;
            }
            default:
                throw new MergeException($"cannot store a converted mixer as {dtype}");
        }
    }

    // ── trained weights as a file ────────────────────────────────────────

    /// <summary>Saves converted mixers (f32, exact) as safetensors, the layout in the metadata; returns the file's
    /// SHA-256 (hex). The tensors are named <c>{layer}.linear_attn.{name}</c>.</summary>
    public static string Save(string path, IReadOnlyList<ConvertedMixer> mixers, GdnGeometry g)
    {
        var payloads = mixers.SelectMany(m => m.Tensors.Select(t => new TensorPayload
        {
            Name = $"{m.Layer}.{Module}.{t.Key}",
            Dtype = Dtype.F32,
            Shape = t.Value.Shape,
            Data = Encode(t.Value.Values, Dtype.F32),
        }));
        SafetensorsWriter.Write(path, payloads, new Dictionary<string, string>
        {
            ["format"] = "amql-converted-mixers-v1",
            ["geometry"] = JsonSerializer.Serialize(g),
        });
        return Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(path)));
    }

    /// <summary>Reads what <see cref="Save"/> wrote, checking its SHA-256 when one is given.</summary>
    public static (List<ConvertedMixer> Mixers, GdnGeometry Geometry) Load(string path, string? sha256 = null)
    {
        if (sha256 is not null && Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(path))) != sha256)
            throw new MergeException($"'{path}' does not match the hash its report recorded");
        using var file = SafetensorsFile.Open(path);
        if (file.Metadata is null || !file.Metadata.TryGetValue("format", out var format) || format != "amql-converted-mixers-v1" ||
            !file.Metadata.TryGetValue("geometry", out var geometry))
            throw new MergeException($"'{path}' is not a converted-mixer file");
        var g = JsonSerializer.Deserialize<GdnGeometry>(geometry) ?? throw new MergeException("no geometry");
        var byLayer = new SortedDictionary<int, SortedDictionary<string, (long[], float[])>>();
        foreach (var name in file.TensorNames)
        {
            int dot = name.IndexOf('.');
            string prefix = "." + Module + ".";
            if (dot <= 0 || !int.TryParse(name.AsSpan(0, dot), out int layer) || !name[dot..].StartsWith(prefix, StringComparison.Ordinal))
                throw new MergeException($"unexpected tensor '{name}' in '{path}'");
            var info = file.GetTensor(name);
            var bytes = file.ReadBytes(name);
            var values = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
            if (!byLayer.TryGetValue(layer, out var tensors)) byLayer[layer] = tensors = new(StringComparer.Ordinal);
            tensors[name[(dot + prefix.Length)..]] = (info.Shape, values);
        }
        return (byLayer.Select(p => new ConvertedMixer(p.Key, p.Value)).ToList(), g);
    }
}
