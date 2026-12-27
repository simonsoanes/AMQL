using System.Text.Json;

using Amql.Vindex3;

namespace Amql.Hf;

/// <summary>Raised when an HF checkpoint's config declares facts this build
/// cannot faithfully map into a VINDEX3 graph. Mirrors the reference's
/// G1 stage: refuse the checkpoint, never approximate an architecture.</summary>
public sealed class ModelConfigException : Exception
{
    public ModelConfigException(string message) : base(message) { }

    public ModelConfigException(string message, Exception inner) : base(message, inner) { }
}

/// <summary>Geometry of the persisted linear-attention surface.</summary>
public sealed record LinearAttentionFacts(
    int ConvKernelDim,
    int KeyHeads,
    int KeyHeadDim,
    int ValueHeads,
    int ValueHeadDim);

/// <summary>Routed-expert facts: AMQL's own <c>moe</c> block (an MoE-ified
/// export), or a checkpoint's standard keys (<c>num_experts</c> /
/// <c>num_local_experts</c>, <c>num_experts_per_tok</c>,
/// <c>norm_topk_prob</c>). An expert intermediate size of 0 means "read it
/// from the expert tensors".</summary>
public sealed record MoeFacts(
    int Experts,
    int TopK,
    int ExpertIntermediateSize,
    ExpertRoutingPolicy RoutingPolicy);

/// <summary>The wrapper config's <c>vision_config</c> dimensionality — the
/// tower's judged facts (read from the checkpoint, never invented).</summary>
public sealed record VisionFacts(int HiddenSize, int NumLayers);

/// <summary>Top-level classifier facts a <c>ForSequenceClassification</c>
/// checkpoint carries above its text stack — lifted so the ingest can build
/// a classifier container, not silently drop the head facts.</summary>
public sealed record ClassificationFacts(
    int NumLabels,
    string ProblemType,
    string? Template,
    bool HasScoreTensor)
{
    /// <summary>The checkpoint name of the head's weight, e.g. <c>score.weight</c>.</summary>
    public string WeightTensor { get; init; } = "score.weight";

    /// <summary>The head's bias tensor, when the checkpoint ships one.</summary>
    public string? BiasTensor { get; init; }

    /// <summary><c>id2label</c> as a list indexed by label id.</summary>
    public IReadOnlyList<string>? Labels { get; init; }

    public int? PadTokenId { get; init; }
}

/// <summary>
/// G1 output: architecture facts lifted from <c>config.json</c> — the
/// read-only inputs the graph/surface builder turns into a system graph.
/// A multimodal wrapper config (<c>Qwen3_5ForConditionalGeneration</c>)
/// carries the text stack in <c>text_config</c>; that nesting is unwrapped
/// here so the mapper never sees it.
/// </summary>
public sealed record TextArchitectureFacts(
    string ModelType,
    int HiddenSize,
    int NumLayers,
    int NumQueryHeads,
    int NumKvHeads,
    int HeadDim,
    int IntermediateSize,
    string HiddenAct,
    double RmsNormEps,
    int VocabSize,
    bool TieWordEmbeddings,
    bool AttentionBias,
    bool AttentionOutputGate,
    long MaxPositionEmbeddings,
    IReadOnlyList<string> LayerTypes,
    JsonElement RopeParameters,
    LinearAttentionFacts? LinearAttention,
    double PartialRotaryFactor,
    MoeFacts? Moe,
    VisionFacts? Vision,
    double? AttentionMultiplier,
    double? EmbeddingMultiplier,
    double? ResidualMultiplier,
    double? LogitsScaling)
{
    /// <summary>Window (in positions) of the <c>sliding_attention</c> layers.</summary>
    public long? SlidingWindow { get; init; }

    /// <summary>LFM3's <c>use_sandwich_norm</c>: a post norm on each
    /// sub-block's output before the residual add.</summary>
    public bool UseSandwichNorm { get; init; }

    /// <summary>The wrapper config's own <c>model_type</c> (e.g. <c>lfm3_vl</c>)
    /// when the text stack sits in <c>text_config</c>.</summary>
    public string? WrapperModelType { get; init; }

    /// <summary>The wrapper config minus its <c>text_config</c> (vision tower,
    /// projector and media token facts), carried verbatim so a multimodal
    /// export can be rebuilt; null for a plain text config.</summary>
    public JsonElement? WrapperConfig { get; init; }

    /// <summary>The module the wrapper names when it is one of the root's sub-configs (<c>x_config</c> holds
    /// the module <c>x</c>), so the text stack is looked for under it first; null otherwise.</summary>
    public string? WrapperModule { get; init; }

    /// <summary>The first <c>architectures</c> entry, e.g. <c>A2DQwen3LMHeadModel</c>.</summary>
    public string? Architecture { get; init; }

    /// <summary>The remote-code class map (<c>auto_map</c>), verbatim.</summary>
    public JsonElement? AutoMap { get; init; }

    /// <summary>The id of the tokenizer's <c>mask_token</c>, resolved through the
    /// checkpoint's tokenizer files; null when it declares none.</summary>
    public int? MaskTokenId { get; init; }

    /// <summary>Whether the config spelled out a per-layer table (<c>layer_types</c>
    /// or a sliding-window period) rather than leaving every layer implied full.</summary>
    public bool LayerTypesDeclared { get; init; }

    /// <summary>Whether the config states <c>tie_word_embeddings</c> at all;
    /// when it does not, the checkpoint's tensors decide (no head tensor = tied).</summary>
    public bool TieDeclared { get; init; }

    /// <summary><c>use_sliding_window</c> when the config states it (Qwen2/3 set it
    /// false while still carrying a <c>sliding_window</c> size).</summary>
    public bool? UseSlidingWindow { get; init; }

    /// <summary>Gemma's <c>query_pre_attn_scalar</c>: scores scale by its inverse
    /// square root instead of the head dim's.</summary>
    public double? QueryPreAttnScalar { get; init; }

    /// <summary><c>attn_logit_softcapping</c>: scores pass through cap·tanh(s/cap).</summary>
    public double? AttnLogitSoftcapping { get; init; }

    /// <summary><c>final_logit_softcapping</c>: logits pass through cap·tanh(l/cap).</summary>
    public double? FinalLogitSoftcapping { get; init; }

    /// <summary>Cohere's <c>logit_scale</c>: logits are multiplied by it.</summary>
    public double? LogitScale { get; init; }

    /// <summary>SmolLM3's <c>no_rope_layers</c>: per layer, 1 rotates and 0 is NoPE.</summary>
    public IReadOnlyList<int>? NoRopeLayers { get; init; }

    /// <summary><c>layer_rope_theta</c>: each layer's own rotary base; 0 is a layer
    /// with no position encoding.</summary>
    public IReadOnlyList<double>? LayerRopeTheta { get; init; }

    /// <summary><c>post_norm_eps</c>: the epsilon of the norms on a sub-block's output,
    /// when it is not the input norms'.</summary>
    public double? PostNormEps { get; init; }

    /// <summary><c>qk_scale_factor</c>: what the (normalised) queries are multiplied by,
    /// on top of the score scale.</summary>
    public double? QkScaleFactor { get; init; }

    /// <summary><c>output_multiplier</c>: the logits are multiplied by it (before any softcap).</summary>
    public double? OutputMultiplier { get; init; }

    /// <summary>The config key the norm epsilon was read from. <c>layer_norm_eps</c>
    /// / <c>layer_norm_epsilon</c> name a LayerNorm; <c>rms_norm_eps</c> an RMSNorm.</summary>
    public string? NormEpsKey { get; init; }

    /// <summary>The text config exactly as the checkpoint wrote it. Export starts
    /// from it and overwrites every fact the container judges, so keys this build
    /// has no notion of still reach the exported checkpoint.</summary>
    public JsonElement? SourceConfig { get; init; }
}

/// <summary>G1 reader: <c>config.json</c> → <see cref="TextArchitectureFacts"/>.</summary>
public static class ModelConfig
{
    /// <param name="architecture">A definition that fills in what the config leaves
    /// unstated (<c>amql-cli bootstrap</c>): its key names are read under the standard
    /// ones and its defaults stand where the config says nothing. The config kept for
    /// export is still the checkpoint's own.</param>
    public static TextArchitectureFacts ReadTextFacts(string configPath, Bootstrap.ArchitectureDefinition? architecture = null)
    {
        JsonDocument doc;
        try
        {
            doc = JsonDocument.Parse(File.ReadAllBytes(configPath));
        }
        catch (JsonException e)
        {
            throw new ModelConfigException($"'{configPath}' is not valid JSON: {e.Message}", e);
        }
        catch (IOException e)
        {
            throw new ModelConfigException($"cannot read '{configPath}': {e.Message}", e);
        }

        using (doc)
        {
            var sourceRoot = doc.RootElement;
            if (sourceRoot.ValueKind != JsonValueKind.Object)
            {
                throw new ModelConfigException($"'{configPath}': config root is not an object");
            }
            var root = sourceRoot;
            if (architecture is not null)
            {
                var node = System.Text.Json.Nodes.JsonNode.Parse(sourceRoot.GetRawText())!.AsObject();
                if (node["text_config"] is System.Text.Json.Nodes.JsonObject textNode)
                {
                    node["text_config"] = architecture.ApplyToConfig(textNode);
                }
                else
                {
                    node = architecture.ApplyToConfig(node);
                }
                root = JsonDocument.Parse(node.ToJsonString()).RootElement.Clone();
            }

            string? wrapperModule = null;
            // A wrapper one level down (the root's one sub-config that holds
            // text_config, beside its own perception configs): that sub-config
            // is the wrapper.
            if (!root.TryGetProperty("text_config", out _))
            {
                var inner = root.EnumerateObject()
                    .Where(p => p.Value.ValueKind == JsonValueKind.Object &&
                                p.Value.TryGetProperty("text_config", out var t) && t.ValueKind == JsonValueKind.Object)
                    .ToList();
                // Where more than one holds a text_config (a text model beside a speech decoder of
                // its own), the wrapper is the one whose text model hears or sees.
                if (inner.Count > 1)
                {
                    inner = inner.Where(p => p.Value.TryGetProperty("audio_config", out _) || p.Value.TryGetProperty("vision_config", out _)).ToList();
                }
                if (inner.Count == 1)
                {
                    root = inner[0].Value;
                    if (inner[0].Name.EndsWith("_config", StringComparison.Ordinal))
                    {
                        wrapperModule = inner[0].Name[..^"_config".Length];
                    }
                }
            }

            // Unwrap a multimodal wrapper: the text stack always lives in
            // text_config; a plain text config IS the text config.
            bool wrapped = root.TryGetProperty("text_config", out var nested) && nested.ValueKind == JsonValueKind.Object;
            JsonElement text = wrapped ? nested : root;

            // nomic-bert spells its dimensions in the GPT-2 vocabulary
            // (n_embd/n_head/n_layer/n_inner/n_positions); read them under the
            // standard names the facts reader and the nomic mapper expect.
            // It is multi-head attention: every head is its own KV head.
            if (text.TryGetProperty("model_type", out var nomicType) && nomicType.GetString() == "nomic_bert" &&
                text.TryGetProperty("n_embd", out _))
            {
                var node = System.Text.Json.Nodes.JsonNode.Parse(text.GetRawText())!.AsObject();
                void Alias(string from, string to)
                {
                    if (node[from] is { } v && node[to] is null)
                        node[to] = v.GetValue<int>();
                }
                Alias("n_embd", "hidden_size");
                Alias("n_layer", "num_hidden_layers");
                Alias("n_head", "num_attention_heads");
                Alias("n_head", "num_key_value_heads");
                Alias("n_inner", "intermediate_size");
                Alias("n_positions", "max_position_embeddings");
                text = JsonDocument.Parse(node.ToJsonString()).RootElement.Clone();
            }

            var layerTypes = new List<string>();
            if (text.TryGetProperty("layer_types", out var types) && types.ValueKind == JsonValueKind.Array)
            {
                layerTypes.AddRange(types.EnumerateArray().Select(t => t.GetString() ?? string.Empty));
            }
            bool layerTypesDeclared = layerTypes.Count > 0;
            if (layerTypes.Count == 0 && text.TryGetProperty("sliding_window_pattern", out var swp) &&
                swp.ValueKind == JsonValueKind.Number && swp.GetInt32() > 1 &&
                text.TryGetProperty("num_hidden_layers", out var swpLayers))
            {
                // The period form of a sliding/full alternation (older Gemma 2/3
                // configs): every pattern-th layer is full, the rest slide.
                int period = swp.GetInt32();
                for (int i = 0; i < swpLayers.GetInt32(); i++)
                {
                    layerTypes.Add((i + 1) % period == 0 ? "full_attention" : "sliding_attention");
                }
                layerTypesDeclared = true;
            }
            if (layerTypes.Count == 0 && text.TryGetProperty("global_attn_every_n_layers", out var every) &&
                text.TryGetProperty("num_hidden_layers", out var mbLayers))
            {
                // Pre-5.x ModernBERT configs carry the alternation as a period
                // rather than a table: layer i is global when i % n == 0, the
                // rule ModernBertEncoderLayer applies.
                int n = every.GetInt32();
                for (int i = 0; i < mbLayers.GetInt32(); i++)
                {
                    layerTypes.Add(i % n == 0 ? "full_attention" : "sliding_attention");
                }
            }
            if (layerTypes.Count == 0)
            {
                // Encoder models (nomic-bert) have no layer_types table; every
                // layer is full bidirectional attention. Synthesise one entry
                // per num_hidden_layers.
                int numLayers = text.TryGetProperty("num_hidden_layers", out var nhl)
                    ? nhl.GetInt32()
                    : text.TryGetProperty("n_layer", out var nl)
                        ? nl.GetInt32()
                        : 0;
                if (numLayers > 0)
                {
                    for (int i = 0; i < numLayers; i++)
                    {
                        layerTypes.Add("full_attention");
                    }
                }
                else
                {
                    throw new ModelConfigException(
                        "'layer_types' is absent and num_hidden_layers/n_layer could not be determined — " +
                        "this build refuses to guess a per-layer operator table");
                }
            }

            RefuseUnservedFacts(text);

            JsonElement rope = text.TryGetProperty("rope_parameters", out var rp) && rp.ValueKind == JsonValueKind.Object
                ? rp.Clone()
                : LegacyRopeParameters(text);

            LinearAttentionFacts? linear = null;
            if (text.TryGetProperty("linear_conv_kernel_dim", out var ck) &&
                text.TryGetProperty("linear_num_key_heads", out var khe) &&
                text.TryGetProperty("linear_key_head_dim", out var khd) &&
                text.TryGetProperty("linear_num_value_heads", out var vhe) &&
                text.TryGetProperty("linear_value_head_dim", out var vhd))
            {
                linear = new LinearAttentionFacts(
                    ck.GetInt32(), khe.GetInt32(), khd.GetInt32(), vhe.GetInt32(), vhd.GetInt32());
            }

            MoeFacts? moe = null;
            if (text.TryGetProperty("moe", out var moeElement) &&
                moeElement.ValueKind == JsonValueKind.Object &&
                moeElement.TryGetProperty("experts", out var expertsEl) &&
                moeElement.TryGetProperty("top_k", out var topKEl) &&
                moeElement.TryGetProperty("expert_intermediate_size", out var eisEl))
            {
                ExpertRoutingPolicy policy = moeElement.TryGetProperty("routing_policy", out var policyEl) &&
                    policyEl.GetString() == "normalised_over_selected"
                    ? ExpertRoutingPolicy.NormalisedOverSelected
                    : ExpertRoutingPolicy.SoftmaxThenSelect;
                moe = new MoeFacts(expertsEl.GetInt32(), topKEl.GetInt32(), eisEl.GetInt32(), policy);
            }
            else
            {
                moe = StandardMoe(text);
            }

            VisionFacts? vision = null;
            if (root.TryGetProperty("vision_config", out var visionElement) &&
                visionElement.ValueKind == JsonValueKind.Object)
            {
                int? vHidden = visionElement.TryGetProperty("hidden_size", out var vh) ? vh.GetInt32() : null;
                // The Qwen3.5 vision config names its depth field "depth"
                // ("num_hidden_layers" is the standard HF spelling).
                int? vLayers = visionElement.TryGetProperty("num_hidden_layers", out var vl)
                    ? vl.GetInt32()
                    : visionElement.TryGetProperty("depth", out var vd)
                        ? vd.GetInt32()
                        : null;
                if (vHidden is int vh2 && vLayers is int vl2)
                {
                    vision = new VisionFacts(vh2, vl2);
                }
            }

            // Partial rotary factor, in the reference's precedence
            // (`PreTrainedConfig::standardize_rope_params`, transformers 5.x):
            //  1. top-level `partial_rotary_factor` — the legacy flat form,
            //     which the reference copies INTO rope_parameters;
            //  2. rope_parameters.full_attention.partial_rotary_factor — the
            //     per-layer-type form (Gemma 4);
            //  3. rope_parameters.partial_rotary_factor — the 5.x flat form.
            // Qwen3.8 writes forms 1 and 3 together (both 0.25); reading form
            // 1 first matches the reference exactly.
            double partialRotaryFactor = 1.0;
            if (text.TryGetProperty("partial_rotary_factor", out var topLevelPf))
            {
                partialRotaryFactor = topLevelPf.GetDouble();
            }
            else if (rope.TryGetProperty("full_attention", out var fa) &&
                     fa.ValueKind == JsonValueKind.Object &&
                     fa.TryGetProperty("partial_rotary_factor", out var faPf))
            {
                partialRotaryFactor = faPf.GetDouble();
            }
            else if (rope.TryGetProperty("partial_rotary_factor", out var flatPf))
            {
                partialRotaryFactor = flatPf.GetDouble();
            }

            // ModernBERT spells it hidden_activation; reading only hidden_act
            // would silently default a GELU encoder to SiLU.
            string hiddenAct = text.TryGetProperty("hidden_act", out var act) ? act.GetString() ?? "silu"
                : text.TryGetProperty("hidden_activation", out var hact) ? hact.GetString() ?? "silu"
                : text.TryGetProperty("activation_function", out var af)
                    ? af.GetString() switch { "swiglu" => "silu", var a => a ?? "silu" }
                    : "silu";
            string? normEpsKey = new[] { "rms_norm_eps", "layer_norm_eps", "layer_norm_epsilon", "norm_eps", "norm_epsilon" }
                .FirstOrDefault(k => text.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number);
            double rmsNormEps = normEpsKey is not null ? text.GetProperty(normEpsKey).GetDouble() : 1e-6;

            return new TextArchitectureFacts(
                ModelType: text.GetProperty("model_type").GetString() ?? "unknown",
                HiddenSize: Int(text, "hidden_size"),
                NumLayers: Int(text, "num_hidden_layers"),
                NumQueryHeads: Int(text, "num_attention_heads"),
                NumKvHeads: Int(text, "num_key_value_heads", required: false),
                HeadDim: Int(text, "head_dim", required: false) != 0
                    ? Int(text, "head_dim", required: false)
                    : Int(text, "hidden_size") / Int(text, "num_attention_heads"),
                // Qwen4 (qwen4_exp) has no dense FFN and so no intermediate_size:
                // every layer is routed, and the expert width stands in for it.
                IntermediateSize: text.TryGetProperty("intermediate_size", out _) || !text.TryGetProperty("moe_intermediate_size", out _)
                    ? Int(text, "intermediate_size")
                    : Int(text, "moe_intermediate_size"),
                HiddenAct: hiddenAct,
                RmsNormEps: rmsNormEps,
                VocabSize: Int(text, "vocab_size"),
                TieWordEmbeddings: (text.TryGetProperty("tie_word_embeddings", out var tie) ||
                                    root.TryGetProperty("tie_word_embeddings", out tie)) &&
                                   tie.ValueKind == JsonValueKind.True,
                AttentionBias: text.TryGetProperty("attention_bias", out var ab) && ab.GetBoolean(),
                AttentionOutputGate: text.TryGetProperty("attn_output_gate", out var og) && og.GetBoolean(),
                MaxPositionEmbeddings: Long(text, "max_position_embeddings"),
                LayerTypes: layerTypes,
                RopeParameters: rope,
                LinearAttention: linear,
                PartialRotaryFactor: partialRotaryFactor,
                Moe: moe,
                Vision: vision,
                // IBM Granite carries four explicit scalings where other
                // families bake the equivalents into constants: the attention
                // score scale (replacing 1/sqrt(head_dim)), an embedding
                // multiplier, a residual multiplier applied at both decoder
                // adds, and a divisor on the logits. Absent means the family
                // does not use them; present-but-1.0 is recorded as absent so
                // the graph stays clean.
                AttentionMultiplier: OptionalDouble(text, "attention_multiplier"),
                EmbeddingMultiplier: OptionalDouble(text, "embedding_multiplier"),
                ResidualMultiplier: OptionalDouble(text, "residual_multiplier"),
                LogitsScaling: OptionalDouble(text, "logits_scaling"))
            {
                SlidingWindow = text.TryGetProperty("sliding_window", out var sw) && sw.ValueKind == JsonValueKind.Number
                    ? sw.GetInt64()
                    : null,
                UseSandwichNorm = text.TryGetProperty("use_sandwich_norm", out var sn) && sn.ValueKind == JsonValueKind.True,
                WrapperModelType = wrapped && root.TryGetProperty("model_type", out var wmt) ? wmt.GetString() : null,
                WrapperConfig = wrapped ? WithoutTextConfig(root) : null,
                WrapperModule = wrapperModule,
                Architecture = root.TryGetProperty("architectures", out var archs) &&
                               archs.ValueKind == JsonValueKind.Array && archs.GetArrayLength() > 0
                    ? archs[0].GetString()
                    : null,
                AutoMap = root.TryGetProperty("auto_map", out var autoMap) && autoMap.ValueKind == JsonValueKind.Object
                    ? autoMap.Clone()
                    : null,
                MaskTokenId = ResolveMaskTokenId(root, Path.GetDirectoryName(Path.GetFullPath(configPath))!),
                LayerTypesDeclared = layerTypesDeclared,
                TieDeclared = text.TryGetProperty("tie_word_embeddings", out var td) && td.ValueKind is JsonValueKind.True or JsonValueKind.False ||
                              root.TryGetProperty("tie_word_embeddings", out var rtd) && rtd.ValueKind is JsonValueKind.True or JsonValueKind.False,
                UseSlidingWindow = text.TryGetProperty("use_sliding_window", out var usw) &&
                                   usw.ValueKind is JsonValueKind.True or JsonValueKind.False
                    ? usw.GetBoolean()
                    : null,
                QueryPreAttnScalar = NumberOrNull(text, "query_pre_attn_scalar"),
                AttnLogitSoftcapping = NumberOrNull(text, "attn_logit_softcapping"),
                FinalLogitSoftcapping = NumberOrNull(text, "final_logit_softcapping"),
                LogitScale = OptionalDouble(text, "logit_scale"),
                NoRopeLayers = text.TryGetProperty("no_rope_layers", out var nrl) && nrl.ValueKind == JsonValueKind.Array
                    ? nrl.EnumerateArray().Select(e => e.GetInt32()).ToList()
                    : null,
                LayerRopeTheta = text.TryGetProperty("layer_rope_theta", out var lrt) && lrt.ValueKind == JsonValueKind.Array &&
                                 lrt.EnumerateArray().All(e => e.ValueKind == JsonValueKind.Number)
                    ? lrt.EnumerateArray().Select(e => e.GetDouble()).ToList()
                    : null,
                PostNormEps = NumberOrNull(text, "post_norm_eps"),
                QkScaleFactor = OptionalDouble(text, "qk_scale_factor"),
                OutputMultiplier = OptionalDouble(text, "output_multiplier"),
                NormEpsKey = normEpsKey,
                SourceConfig = sourceRoot.Clone(),
            };
        }
    }

    /// <summary>The mask token's id. The token itself is named in
    /// <c>tokenizer_config.json</c> (or a <c>tokenizer_config</c> block inside
    /// config.json); its id comes from <c>added_tokens.json</c> or the
    /// <c>added_tokens</c> list of <c>tokenizer.json</c>.</summary>
    private static int? ResolveMaskTokenId(JsonElement root, string dir)
    {
        static string? MaskName(JsonElement obj) =>
            obj.TryGetProperty("mask_token", out var m)
                ? m.ValueKind switch
                {
                    JsonValueKind.String => m.GetString(),
                    JsonValueKind.Object when m.TryGetProperty("content", out var c) => c.GetString(),
                    _ => null,
                }
                : null;

        string? name = root.TryGetProperty("tokenizer_config", out var embedded) && embedded.ValueKind == JsonValueKind.Object
            ? MaskName(embedded)
            : null;
        string tokenizerConfig = Path.Combine(dir, "tokenizer_config.json");
        if (name is null && File.Exists(tokenizerConfig))
        {
            using var tc = JsonDocument.Parse(File.ReadAllBytes(tokenizerConfig));
            name = MaskName(tc.RootElement);
        }
        if (name is null)
        {
            return null;
        }

        string added = Path.Combine(dir, "added_tokens.json");
        if (File.Exists(added))
        {
            using var at = JsonDocument.Parse(File.ReadAllBytes(added));
            if (at.RootElement.TryGetProperty(name, out var id))
            {
                return id.GetInt32();
            }
        }
        string tokenizer = Path.Combine(dir, "tokenizer.json");
        if (File.Exists(tokenizer))
        {
            using var tj = JsonDocument.Parse(File.ReadAllBytes(tokenizer));
            if (tj.RootElement.TryGetProperty("added_tokens", out var list) && list.ValueKind == JsonValueKind.Array)
            {
                foreach (var t in list.EnumerateArray())
                {
                    if (t.TryGetProperty("content", out var c) && c.GetString() == name)
                    {
                        return t.GetProperty("id").GetInt32();
                    }
                }
            }
        }
        // Encoders (ModernBERT's [MASK]) keep theirs in the base vocabulary, not
        // the added tokens; only a family that needs the id refuses without it.
        return null;
    }

    /// <summary>Configs written before transformers grouped the rope facts
    /// into <c>rope_parameters</c> carry <c>rope_theta</c> at the top level and
    /// any scaling in <c>rope_scaling</c> (whose kind is spelled <c>type</c> or
    /// <c>rope_type</c>). Both are folded into the grouped shape, so a
    /// Qwen3/Qwen2/Llama checkpoint in the old layout keeps its theta rather
    /// than reading as the 10 000 default.</summary>
    /// <summary>A checkpoint's standard MoE keys. Softmax routing over the top
    /// k is served, renormalised over the selected experts or not as
    /// <c>norm_topk_prob</c> says (absent: renormalised, Mixtral's rule). Other
    /// routers (sigmoid scores, grouped selection, a routed scale) are
    /// refused by name.</summary>
    private static MoeFacts? StandardMoe(JsonElement text)
    {
        int? Int(params string[] keys)
        {
            foreach (var key in keys)
            {
                if (text.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number)
                {
                    return v.GetInt32();
                }
            }
            return null;
        }
        if (Int("num_experts", "num_local_experts", "n_routed_experts") is not { } experts || experts <= 0 ||
            Int("num_experts_per_tok", "num_experts_per_token", "moe_top_k", "top_k_experts") is not { } topK || topK <= 0)
        {
            return null;
        }
        if (text.TryGetProperty("scoring_func", out var scoring) && scoring.GetString() is { } func && func != "softmax")
        {
            throw new ModelConfigException($"MoE router scoring '{func}' is not served — this build routes by softmax over the experts");
        }
        if (Int("n_group") is > 1 || Int("topk_group") is > 1)
        {
            throw new ModelConfigException("grouped expert selection (n_group / topk_group) is not served");
        }
        if (text.TryGetProperty("routed_scaling_factor", out var scale) && scale.ValueKind == JsonValueKind.Number &&
            scale.GetDouble() != 1.0)
        {
            throw new ModelConfigException($"routed_scaling_factor {scale.GetDouble()} is not served");
        }
        bool normalise = text.TryGetProperty("routing_policy", out var policy) && policy.ValueKind == JsonValueKind.String
            ? policy.GetString() == "normalised_over_selected"
            : !text.TryGetProperty("norm_topk_prob", out var norm) || norm.ValueKind != JsonValueKind.False;
        return new MoeFacts(experts, topK, Int("moe_intermediate_size", "expert_intermediate_size") ?? 0,
            normalise ? ExpertRoutingPolicy.NormalisedOverSelected : ExpertRoutingPolicy.SoftmaxThenSelect);
    }

    private static JsonElement LegacyRopeParameters(JsonElement text)
    {
        var node = new System.Text.Json.Nodes.JsonObject();
        if (text.TryGetProperty("rope_scaling", out var scaling) && scaling.ValueKind == JsonValueKind.Object)
        {
            foreach (var p in scaling.EnumerateObject())
            {
                node[p.Name == "type" ? "rope_type" : p.Name] = System.Text.Json.Nodes.JsonNode.Parse(p.Value.GetRawText());
            }
        }
        node["rope_type"] ??= "default";
        if (text.TryGetProperty("rope_theta", out var theta) && theta.ValueKind == JsonValueKind.Number)
        {
            node["rope_theta"] = theta.GetDouble();
        }
        if (text.TryGetProperty("rope_local_base_freq", out var local) && local.ValueKind == JsonValueKind.Number)
        {
            // Older Gemma 3 configs: rope_theta and rope_scaling belong to the
            // full-attention layers; the sliding layers rotate unscaled at
            // rope_local_base_freq — transformers' own conversion, keyed by
            // layer type so each layer resolves its own block.
            var perType = new System.Text.Json.Nodes.JsonObject
            {
                ["full_attention"] = node,
                ["sliding_attention"] = new System.Text.Json.Nodes.JsonObject
                {
                    ["rope_type"] = "default",
                    ["rope_theta"] = local.GetDouble(),
                },
            };
            return JsonDocument.Parse(perType.ToJsonString()).RootElement.Clone();
        }
        return JsonDocument.Parse(node.ToJsonString()).RootElement.Clone();
    }

    /// <summary>Config facts that change the arithmetic and have no operator here:
    /// refused by name rather than run as if they were absent.</summary>
    private static void RefuseUnservedFacts(JsonElement text)
    {
        foreach (var (key, what) in new[]
                 {
                     ("hidden_size_per_layer_input", "per-layer input embeddings"),
                     ("num_kv_shared_layers", "layers that reuse another layer's keys and values"),
                 })
        {
            if (text.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number && v.GetInt64() > 0)
            {
                throw new ModelConfigException($"{key} = {v.GetInt64()}: {what} are not served");
            }
        }
        if (text.TryGetProperty("use_bidirectional_attention", out var bidirectional) &&
            (bidirectional.ValueKind == JsonValueKind.True ||
             bidirectional.ValueKind == JsonValueKind.String && bidirectional.GetString() == "all"))
        {
            throw new ModelConfigException("use_bidirectional_attention: a decoder whose text attends both ways is not served");
        }
    }

    private static JsonElement WithoutTextConfig(JsonElement root)
    {
        var node = System.Text.Json.Nodes.JsonNode.Parse(root.GetRawText())!.AsObject();
        node.Remove("text_config");
        return JsonDocument.Parse(node.ToJsonString()).RootElement.Clone();
    }

    private static int Int(JsonElement obj, string name, bool required = true)
    {
        if (obj.TryGetProperty(name, out var value))
        {
            return value.GetInt32();
        }
        if (required)
        {
            throw new ModelConfigException($"config is missing required field '{name}'");
        }
        return 0;
    }

    private static long Long(JsonElement obj, string name)
    {
        if (obj.TryGetProperty(name, out var value))
        {
            return value.GetInt64();
        }
        throw new ModelConfigException($"config is missing required field '{name}'");
    }

    /// <summary>A number when present and not null; null otherwise.</summary>
    private static double? NumberOrNull(JsonElement obj, string name) =>
        obj.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.Number ? value.GetDouble() : null;

    /// <summary>Reads an optional scaling factor, treating an explicit 1.0 the
    /// same as absence: it is the identity, and recording it would put noise in
    /// every graph for the families that spell out their defaults.</summary>
    private static double? OptionalDouble(JsonElement obj, string name)
    {
        if (!obj.TryGetProperty(name, out var value) || value.ValueKind != JsonValueKind.Number)
        {
            return null;
        }
        double parsed = value.GetDouble();
        return parsed == 1.0 ? null : parsed;
    }

    /// <summary>The problem types a classifier head can declare — HF's
    /// <c>problem_type</c> vocabulary. Anything else is refused on ingest rather
    /// than carried under a name nothing can serve or export faithfully.</summary>
    public static readonly IReadOnlyList<string> ProblemTypes = new[]
    {
        "single_label_classification", "multi_label_classification", "regression",
    };

    /// <summary>
    /// Lifts the top-level classifier facts from config.json when a
    /// <c>ForSequenceClassification</c> checkpoint is detected, and checks
    /// them against the score tensor, which is the authority. Returns null when
    /// the checkpoint carries no classifier head (ordinary decoder).
    /// <para>Refused by name: a classifier architecture with no score tensor; a
    /// score tensor that is not rank 2; an <c>id2label</c> that does not number
    /// exactly the tensor's rows 0..n-1; a <c>label2id</c> that is not its
    /// inverse; a bias of the wrong width; an unknown <c>problem_type</c>.</para>
    /// </summary>
    public static ClassificationFacts? ReadClassificationFacts(string configPath, HfInventory inventory)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(configPath));
        var root = doc.RootElement;

        bool isClassifier = root.TryGetProperty("architectures", out var arch) && arch.ValueKind == JsonValueKind.Array &&
                            arch.EnumerateArray().Any(a =>
                                a.GetString()?.Contains("SequenceClassification", StringComparison.OrdinalIgnoreCase) == true);

        var scoreNames = inventory.TensorNames
            .Where(n => n == "score.weight" || n.EndsWith(".score.weight", StringComparison.Ordinal))
            .ToList();
        if (!isClassifier && scoreNames.Count == 0)
        {
            return null;
        }
        if (scoreNames.Count == 0)
        {
            throw new ModelConfigException(
                "config declares a SequenceClassification architecture but no 'score.weight' / 'model.score.weight' tensor is in the inventory");
        }
        if (scoreNames.Count > 1)
        {
            throw new ModelConfigException(
                $"the inventory has {scoreNames.Count} score heads ({string.Join(", ", scoreNames)}) — refusing to guess which one classifies");
        }

        string weightName = scoreNames[0];
        var weight = inventory.Get(weightName);
        if (weight.Shape.Length != 2)
        {
            throw new ModelConfigException($"'{weightName}' has shape [{string.Join("x", weight.Shape)}]; a score head is [num_labels, hidden]");
        }
        int numLabels = checked((int)weight.Shape[0]);

        string biasName = weightName[..^"weight".Length] + "bias";
        bool hasBias = inventory.TryGet(biasName, out var bias);
        if (hasBias && (bias.Shape.Length != 1 || bias.Shape[0] != numLabels))
        {
            throw new ModelConfigException($"'{biasName}' has shape [{string.Join("x", bias.Shape)}]; expected [{numLabels}]");
        }

        IReadOnlyList<string>? labels = null;
        if (root.TryGetProperty("id2label", out var id2Label) && id2Label.ValueKind == JsonValueKind.Object)
        {
            var table = new string?[numLabels];
            foreach (var entry in id2Label.EnumerateObject())
            {
                if (!int.TryParse(entry.Name, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int id) ||
                    id < 0 || id >= numLabels || table[id] is not null || entry.Value.ValueKind != JsonValueKind.String)
                {
                    throw new ModelConfigException(
                        $"id2label entry '{entry.Name}' is not a unique string label for a row of the [{numLabels}, …] score head");
                }
                table[id] = entry.Value.GetString();
            }
            if (table.Any(l => l is null))
            {
                throw new ModelConfigException(
                    $"id2label names {table.Count(l => l is not null)} labels but the score head has {numLabels} rows");
            }
            labels = table!;

            if (root.TryGetProperty("label2id", out var label2Id) && label2Id.ValueKind == JsonValueKind.Object)
            {
                int seen = 0;
                foreach (var entry in label2Id.EnumerateObject())
                {
                    seen++;
                    if (!entry.Value.TryGetInt32(out int id) || id < 0 || id >= numLabels || labels[id] != entry.Name)
                    {
                        throw new ModelConfigException($"label2id maps '{entry.Name}' to {entry.Value} — not the inverse of id2label");
                    }
                }
                if (seen != numLabels)
                {
                    throw new ModelConfigException($"label2id has {seen} entries for {numLabels} labels — not the inverse of id2label");
                }
            }
        }

        // HF's own default when the config says nothing: one output is a
        // regression, several are single-label classes.
        string problemType = root.TryGetProperty("problem_type", out var pt) && pt.ValueKind == JsonValueKind.String
            ? pt.GetString()!
            : numLabels == 1 ? "regression" : "single_label_classification";
        if (!ProblemTypes.Contains(problemType))
        {
            throw new ModelConfigException(
                $"problem_type '{problemType}' is not one of {string.Join(", ", ProblemTypes)}");
        }

        string? template = root.TryGetProperty("nli_template", out var tpl) && tpl.ValueKind == JsonValueKind.String
            ? tpl.GetString()
            : null;

        int? padTokenId = PadToken(root) ??
                          (root.TryGetProperty("text_config", out var tc) && tc.ValueKind == JsonValueKind.Object ? PadToken(tc) : null);

        return new ClassificationFacts(numLabels, problemType, template, HasScoreTensor: true)
        {
            WeightTensor = weightName,
            BiasTensor = hasBias ? biasName : null,
            Labels = labels,
            PadTokenId = padTokenId,
        };

        static int? PadToken(JsonElement e) =>
            e.TryGetProperty("pad_token_id", out var p) && p.TryGetInt32(out int v) ? v : null;
    }
}