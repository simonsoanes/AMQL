using System.Text.Json;
using Amql.Safetensors;

namespace Amql.Gguf;

/// <summary>
/// Converts a GGUF file into an HF checkpoint directory (config.json +
/// model.safetensors + tokenizer.json), dequantising quantised tensor
/// formats to F32 on the fly. The resulting checkpoint can then be
/// encoded into a VINDEX3 container via ModelToContainer.Encode.
/// </summary>
public static class HfCheckpointFromGguf
{
    /// <summary>
    /// Produce a temporary HF checkpoint from a GGUF file. Returns the
    /// checkpoint directory path (ready for ModelToContainer.Encode).
    /// </summary>
    public static string Convert(string ggufPath, string outputDir)
    {
        Directory.CreateDirectory(outputDir);
        using var gguf = GgufReader.Open(ggufPath);

        string arch = gguf.Arch;
        if (string.IsNullOrEmpty(arch))
            throw new GgufException("GGUF file has no general.architecture key");

        bool qwen35 = arch == "qwen35" || arch == "qwen35moe" || arch == "qwen3" || arch == "qwen3moe";
        if (!qwen35)
            throw new GgufException($"architecture '{arch}' is not yet supported by from-gguf. Supported: qwen35, qwen35moe, qwen3, qwen3moe");

        var facts = ReadFacts(gguf);
        WriteConfig(outputDir, facts);
        WriteTokenizer(outputDir, gguf);
        WriteSafetensors(outputDir, gguf, facts);
        // A decision-model tag (Ollama's capability metadata, carried in the
        // GGUF) marks the container for the decisions endpoint rather than
        // chat: the model answers typed questions, not conversations.
        if (facts.DecisionModel)
            File.WriteAllText(Path.Combine(outputDir, "decision.json"), "{ \"renderer\": \"tev1\" }\n");
        return outputDir;
    }

    private sealed class ModelFacts
    {
        public string ModelType = "";
        public int HiddenSize, NumLayers, NumAttentionHeads, NumKvHeads, HeadDim;
        public int IntermediateSize, VocabSize, MaxPositionEmbeddings;
        public float RmsNormEps = 1e-6f;
        public bool AttnOutputGate;
        public float RopeTheta = 10_000_000f;
        public float PartialRotaryFactor;
        public int[]? MropeSections;
        public bool TieWordEmbeddings;
        public bool DecisionModel;
        public readonly List<string> LayerTypes = new();
        public bool HasMoe;
        public int Experts, TopK, ExpertIntermediate;
        public int LinearKeyHeads, LinearKeyHeadDim, LinearValueHeads, LinearValueHeadDim, LinearConvKernel;
        public bool HasLinearLayers;
    }

    private static ModelFacts ReadFacts(GgufReader gguf)
    {
        var f = new ModelFacts();
        string arch = gguf.Arch;

        f.HiddenSize = GetI32(gguf, $"{arch}.embedding_length");
        f.NumLayers = GetI32(gguf, $"{arch}.block_count");
        f.NumAttentionHeads = GetI32(gguf, $"{arch}.attention.head_count");
        f.NumKvHeads = TryI32(gguf, $"{arch}.attention.head_count_kv") ?? f.NumAttentionHeads;
        // llama.cpp writes the full-attention head dim as attention.key_length;
        // Qwen3.5's is 256 against a hidden size of 2560 over 16 heads, so
        // hidden/heads (160) would be wrong.
        f.HeadDim = TryI32(gguf, $"{arch}.attention.key_length") ?? f.HiddenSize / f.NumAttentionHeads;
        f.IntermediateSize = GetI32(gguf, $"{arch}.feed_forward_length");
        // llama.cpp's converter omits vocab_size; the embedding's row count
        // (or the tokenizer's token count) is the same fact.
        f.VocabSize = TryI32(gguf, $"{arch}.vocab_size")
            ?? (gguf.Contains("token_embd.weight") ? (int?)gguf.GetTensor("token_embd.weight").Dims[^1] : null)
            ?? (gguf.TryGet("tokenizer.ggml.tokens", out var toks) ? (int?)toks.AsArray().Items.Count : null)
            ?? throw new GgufException("GGUF carries neither vocab_size, token_embd.weight nor a tokenizer vocab");
        f.MaxPositionEmbeddings = TryI32(gguf, $"{arch}.context_length")
            ?? TryI32(gguf, $"{arch}.rope.dimension_count") ?? 32768;
        f.RmsNormEps = TryF32(gguf, $"{arch}.attention.layer_norm_epsilon")
            ?? TryF32(gguf, $"{arch}.attention.layer_norm_rms_epsilon") ?? 1e-6f;
        f.AttnOutputGate = TryBool(gguf, $"{arch}.attention.out_gate") ?? false;
        f.RopeTheta = TryF32(gguf, $"{arch}.rope.freq_base") ?? 10_000_000f;

        if (TryF32(gguf, $"{arch}.rope.partial_rotary_factor") is { } prf)
            f.PartialRotaryFactor = prf;
        else if (TryI32(gguf, $"{arch}.rope.dimension_count") is { } rotDim && rotDim < f.HeadDim)
            f.PartialRotaryFactor = rotDim / (float)f.HeadDim;

        if (gguf.TryGet($"{arch}.rope.dimension_sections", out var sections))
        {
            var (_, items) = sections.AsArray();
            // llama.cpp pads the sections to four entries with a trailing 0;
            // the config states the three real ones.
            f.MropeSections = items.Select(v => System.Convert.ToInt32(v)).Where((v, i) => i < 3 || v != 0).ToArray();
        }

        f.TieWordEmbeddings = !gguf.Contains("output.weight");
        if (gguf.TryGet("general.tags", out var tags))
        {
            var (_, tagItems) = tags.AsArray();
            f.DecisionModel = tagItems.Any(t => (string)t == "decision-model");
        }

        // Detect layer types from the tensor name table: if a layer has
        // attn_qkv.weight, it's linear_attention; if attn_q.weight, full.
        f.LayerTypes.Clear();
        for (int i = 0; i < f.NumLayers; i++)
            f.LayerTypes.Add("full_attention");

        foreach (var t in gguf.Tensors)
        {
            if (!t.Name.StartsWith("blk.", StringComparison.Ordinal)) continue;
            string rest = t.Name[4..];
            int dot = rest.IndexOf('.');
            if (dot < 0) continue;
            if (!int.TryParse(rest[..dot], out int layer)) continue;
            string tail = rest[(dot + 1)..];
            if (tail.StartsWith("attn_qkv", StringComparison.Ordinal)
                || tail.StartsWith("attn_gate", StringComparison.Ordinal)
                || tail.StartsWith("ssm_", StringComparison.Ordinal))
            {
                f.LayerTypes[layer] = "linear_attention";
                f.HasLinearLayers = true;
            }
            // A gated full-attention layer's q projection emits q and gate
            // together: twice the heads × head_dim rows.
            if (tail == "attn_q.weight" && t.Dims[^1] == 2L * f.NumAttentionHeads * f.HeadDim)
                f.AttnOutputGate = true;
        }

        // MoE.
        if (TryI32(gguf, $"{arch}.expert_count") is { } experts and > 0)
        {
            f.HasMoe = true;
            f.Experts = experts;
            f.TopK = TryI32(gguf, $"{arch}.expert_feed_forward_count") ?? 2;
            f.ExpertIntermediate = TryI32(gguf, $"{arch}.expert_feed_forward_length") ?? f.IntermediateSize;
        }

        // Linear (GDN) head config. AMQL's own export writes head_count_k /
        // head_dim_k / head_count_v / head_dim_v; llama.cpp's converter writes
        // group_count / state_size / time_step_rank / inner_size for the same
        // facts.
        f.LinearKeyHeads = TryI32(gguf, $"{arch}.ssm.head_count_k")
            ?? TryI32(gguf, $"{arch}.ssm.group_count") ?? 0;
        f.LinearKeyHeadDim = TryI32(gguf, $"{arch}.ssm.head_dim_k")
            ?? TryI32(gguf, $"{arch}.ssm.state_size") ?? 0;
        f.LinearValueHeads = TryI32(gguf, $"{arch}.ssm.head_count_v")
            ?? TryI32(gguf, $"{arch}.ssm.time_step_rank") ?? 0;
        f.LinearValueHeadDim = TryI32(gguf, $"{arch}.ssm.head_dim_v")
            ?? (TryI32(gguf, $"{arch}.ssm.inner_size") is { } inner && f.LinearValueHeads > 0
                ? inner / f.LinearValueHeads : 0);
        f.LinearConvKernel = TryI32(gguf, $"{arch}.ssm.conv_kernel") ?? 0;

        f.ModelType = "qwen3_5_text";
        return f;
    }

    private static int GetI32(GgufReader gguf, string key)
    {
        var v = gguf.Get(key);
        if (v.Kind == GgufValueType.Uint32 || v.Kind == GgufValueType.Int32)
            return (int)v.AsInt32();
        return (int)v.AsInt64();
    }

    private static int? TryI32(GgufReader gguf, string key)
    {
        if (!gguf.TryGet(key, out var v)) return null;
        if (v.Kind == GgufValueType.Uint32 || v.Kind == GgufValueType.Int32)
            return (int)v.AsInt32();
        return (int)v.AsInt64();
    }

    private static float? TryF32(GgufReader gguf, string key) =>
        gguf.TryGet(key, out var v) ? v.AsFloat() : null;

    private static bool? TryBool(GgufReader gguf, string key) =>
        gguf.TryGet(key, out var v) ? v.AsBool() : null;

    private static void WriteConfig(string dir, ModelFacts f)
    {
        var rope = new Dictionary<string, object>
        {
            ["rope_type"] = "default",
            ["rope_theta"] = f.RopeTheta,
        };
        // A factor of 0 would be read as "rotate nothing"; absence means the
        // full head dim rotates.
        if (f.PartialRotaryFactor > 0)
            rope["partial_rotary_factor"] = f.PartialRotaryFactor;
        if (f.MropeSections is { Length: > 0 })
        {
            rope["mrope_section"] = f.MropeSections;
            rope["mrope_interleaved"] = true;
        }
        var config = new Dictionary<string, object>
        {
            ["model_type"] = f.ModelType,
            ["hidden_size"] = f.HiddenSize,
            ["num_hidden_layers"] = f.NumLayers,
            ["num_attention_heads"] = f.NumAttentionHeads,
            ["num_key_value_heads"] = f.NumKvHeads,
            ["head_dim"] = f.HeadDim,
            ["intermediate_size"] = f.IntermediateSize,
            ["vocab_size"] = f.VocabSize,
            ["max_position_embeddings"] = f.MaxPositionEmbeddings,
            ["rms_norm_eps"] = f.RmsNormEps,
            ["attn_output_gate"] = f.AttnOutputGate,
            ["layer_types"] = f.LayerTypes,
            ["rope_parameters"] = rope,
            // llama.cpp infers tying from the absence of output.weight, and
            // its converter drops the head tensor for a tied model.
            ["tie_word_embeddings"] = f.TieWordEmbeddings,
            ["torch_dtype"] = "float32",
        };

        if (f.LinearKeyHeads > 0 || f.HasLinearLayers)
        {
            // The GGUF metadata may not carry the separate linear-attention
            // head dimensions.  Use the architecture-level defaults that
            // match real Qwen3.5 configs: key heads match KV heads, value
            // heads default to 2, both at headDim (or 128 if headDim < 128).
            int lkHeads = f.LinearKeyHeads > 0 ? f.LinearKeyHeads : f.NumKvHeads;
            int lkHeadDim = f.LinearKeyHeadDim > 0 ? f.LinearKeyHeadDim
                : (f.HeadDim >= 128 ? f.HeadDim : 128);
            int lvHeads = f.LinearValueHeads > 0 ? f.LinearValueHeads : Math.Min(2, f.NumKvHeads);
            int lvHeadDim = f.LinearValueHeadDim > 0 ? f.LinearValueHeadDim : lkHeadDim;
            int lcKernel = f.LinearConvKernel > 0 ? f.LinearConvKernel : 4;
            config["linear_num_key_heads"] = lkHeads;
            config["linear_key_head_dim"] = lkHeadDim;
            config["linear_num_value_heads"] = lvHeads;
            config["linear_value_head_dim"] = lvHeadDim;
            config["linear_conv_kernel_dim"] = lcKernel;
        }

        if (f.HasMoe)
        {
            config["moe"] = new Dictionary<string, object>
            {
                ["experts"] = f.Experts,
                ["top_k"] = f.TopK,
                ["expert_intermediate_size"] = f.ExpertIntermediate,
            };
        }

        File.WriteAllText(Path.Combine(dir, "config.json"),
            JsonSerializer.Serialize(config, new JsonSerializerOptions { WriteIndented = true }));
    }

    // The split regex the Qwen3.5 tokenizer.json declares (tokenizer.ggml.pre
    // "qwen35"), verified against Qwen/Qwen3.5-4B's own file.
    private const string Qwen35SplitPattern =
        @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    // The Qwen2/Qwen3 split regex. The HF file writes possessive quantifiers
    // (?+, ++) that .NET's Regex does not accept; the greedy forms split the
    // same text for this pattern.
    private const string Qwen2SplitPattern =
        @"(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";

    private static void WriteTokenizer(string dir, GgufReader gguf)
    {
        var tokens = new List<string>();
        var types = new List<int>();
        if (gguf.TryGet("tokenizer.ggml.tokens", out var tokensArr))
        {
            var (_, items) = tokensArr.AsArray();
            foreach (var item in items) tokens.Add((string)item);
        }
        if (gguf.TryGet("tokenizer.ggml.token_type", out var typesArr))
        {
            var (_, items) = typesArr.AsArray();
            foreach (var item in items) types.Add(System.Convert.ToInt32(item));
        }
        if (tokens.Count == 0)
            throw new GgufException("GGUF carries no tokenizer.ggml.tokens — cannot rebuild a tokenizer");
        while (types.Count < tokens.Count) types.Add(1);

        // ggml token types: 1 normal, 2 unknown, 3 control, 4 user-defined,
        // 5 unused (padding), 6 byte. The BPE vocab is the normal and byte
        // tokens; control and user-defined tokens are the special added
        // tokens (llama.cpp marks Qwen's tool/think markers user-defined).
        // Unused padding slots are not part of the HF vocab.
        var vocab = new Dictionary<string, int>();
        var added = new List<object>();
        for (int i = 0; i < tokens.Count; i++)
        {
            switch (types[i])
            {
                case 1:
                case 6:
                    vocab[tokens[i]] = i;
                    break;
                case 3:
                case 4:
                    added.Add(new Dictionary<string, object>
                    {
                        ["id"] = i,
                        ["content"] = tokens[i],
                        ["single_word"] = false,
                        ["lstrip"] = false,
                        ["normalized"] = false,
                        ["rstrip"] = false,
                        ["special"] = true,
                    });
                    break;
            }
        }

        var merges = new List<string>();
        if (gguf.TryGet("tokenizer.ggml.merges", out var mergesArr))
        {
            var (_, mergeItems) = mergesArr.AsArray();
            foreach (var item in mergeItems) merges.Add((string)item);
        }

        string pre = gguf.TryGet("tokenizer.ggml.pre", out var preVal) ? preVal.AsString() : "";
        string split = pre == "qwen35" ? Qwen35SplitPattern : Qwen2SplitPattern;
        var byteLevel = new Dictionary<string, object>
        {
            ["type"] = "ByteLevel",
            ["add_prefix_space"] = false,
            ["trim_offsets"] = false,
            ["use_regex"] = false,
        };
        var tokenizer = new Dictionary<string, object>
        {
            ["version"] = "1.0",
            ["truncation"] = null!,
            ["padding"] = null!,
            ["added_tokens"] = added,
            ["normalizer"] = new Dictionary<string, object> { ["type"] = "NFC" },
            ["pre_tokenizer"] = new Dictionary<string, object>
            {
                ["type"] = "Sequence",
                ["pretokenizers"] = new object[]
                {
                    new Dictionary<string, object>
                    {
                        ["type"] = "Split",
                        ["pattern"] = new Dictionary<string, object> { ["Regex"] = split },
                        ["behavior"] = "Isolated",
                        ["invert"] = false,
                    },
                    byteLevel,
                },
            },
            ["post_processor"] = byteLevel,
            ["decoder"] = byteLevel,
            ["model"] = new Dictionary<string, object>
            {
                ["type"] = "BPE",
                ["dropout"] = null!,
                ["unk_token"] = null!,
                ["continuing_subword_prefix"] = null!,
                ["end_of_word_suffix"] = null!,
                ["fuse_unk"] = false,
                ["byte_fallback"] = false,
                ["ignore_merges"] = false,
                ["vocab"] = vocab,
                ["merges"] = merges,
            },
        };
        File.WriteAllText(Path.Combine(dir, "tokenizer.json"),
            JsonSerializer.Serialize(tokenizer, new JsonSerializerOptions { WriteIndented = true }));

        // The chat template the GGUF carries is the one the model was trained
        // to be prompted with; the server renders it for every endpoint.
        if (gguf.TryGet("tokenizer.chat_template", out var template))
            File.WriteAllText(Path.Combine(dir, "chat_template.jinja"), template.AsString());

        string? TokenAt(int? id) => id is int i && i >= 0 && i < tokens.Count ? tokens[i] : null;
        int? eosId = TryI32(gguf, "tokenizer.ggml.eos_token_id");
        int? bosId = TryI32(gguf, "tokenizer.ggml.bos_token_id");
        int? padId = TryI32(gguf, "tokenizer.ggml.padding_token_id");
        var tokenizerConfig = new Dictionary<string, object>
        {
            ["add_bos_token"] = TryBool(gguf, "tokenizer.ggml.add_bos_token") ?? false,
            ["eos_token"] = TokenAt(eosId)!,
            ["pad_token"] = TokenAt(padId)!,
            ["bos_token"] = TokenAt(bosId)!,
        };
        File.WriteAllText(Path.Combine(dir, "tokenizer_config.json"),
            JsonSerializer.Serialize(tokenizerConfig, new JsonSerializerOptions { WriteIndented = true }));

        // Both stop tokens the family generates with: the GGUF's eos and the
        // base end-of-text, when the vocab has one.
        var stops = new List<int>();
        if (eosId is int e) stops.Add(e);
        int eot = tokens.IndexOf("<|endoftext|>");
        if (eot >= 0 && !stops.Contains(eot)) stops.Add(eot);
        if (stops.Count > 0)
        {
            File.WriteAllText(Path.Combine(dir, "generation_config.json"),
                JsonSerializer.Serialize(new Dictionary<string, object> { ["eos_token_id"] = stops },
                    new JsonSerializerOptions { WriteIndented = true }));
        }
    }

    private static void WriteSafetensors(string dir, GgufReader gguf, ModelFacts facts)
    {
        bool qwen35 = gguf.Arch is "qwen35" or "qwen35moe";

        // Pass 1: names and shapes, so the header can be written before any
        // payload. The embedding of a 248K vocab is gigabytes of F32 — one
        // tensor at a time in memory, streamed to disk, never a byte[] copy
        // (whose int length would overflow).
        var plan = new List<(string GgufName, string HfName, long[] Shape, long Elements)>();
        foreach (var t in gguf.Tensors)
        {
            string? hfName = MapTensorName(t.Name, facts);
            if (hfName is null)
            {
                Console.WriteLine($"warning: skipping unrecognised tensor '{t.Name}'");
                continue;
            }
            // GGUF stores ne[] as the HF shape REVERSED but keeps the bytes in
            // row-major source order (gguf-py does shape[::-1] and writes the
            // buffer unchanged). The dequantised buffer already IS the HF
            // [out, in] layout — physically transposing it double-transposes
            // every weight, which loads fine and then generates garbage.
            long[] hfShape = t.Dims.Reverse().ToArray();
            if (qwen35 && t.Name.EndsWith(".ssm_conv1d.weight", StringComparison.Ordinal))
                hfShape = new[] { t.Dims[1], 1, t.Dims[0] };
            long elements = 1;
            foreach (long d in t.Dims) elements *= d;
            plan.Add((t.Name, hfName, hfShape, elements));
        }

        var header = new Dictionary<string, object>();
        long offset = 0;
        foreach (var (_, hfName, shape, elements) in plan)
        {
            long byteLen = elements * 4;
            header[hfName] = new Dictionary<string, object>
            {
                ["dtype"] = "F32",
                ["shape"] = shape,
                ["data_offsets"] = new[] { offset, offset + byteLen },
            };
            offset += byteLen;
        }

        var headerJson = JsonSerializer.Serialize(header);
        byte[] headerBytes = System.Text.Encoding.UTF8.GetBytes(headerJson);
        // Safetensors convention: JSON header must be space-padded to a
        // multiple of 8 bytes. The header-length field is the padded length.
        int pad = (8 - headerBytes.Length % 8) % 8;
        if (pad > 0)
        {
            var padded = new byte[headerBytes.Length + pad];
            Array.Copy(headerBytes, padded, headerBytes.Length);
            for (int i = 0; i < pad; i++) padded[headerBytes.Length + i] = (byte)' ';
            headerBytes = padded;
        }
        long headerLen = headerBytes.Length;

        using var fs = new FileStream(Path.Combine(dir, "model.safetensors"), FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
        fs.Write(BitConverter.GetBytes(headerLen));
        fs.Write(headerBytes);

        // Pass 2: dequantise, undo the export transforms, stream the payload.
        const int chunkFloats = 1 << 20;
        foreach (var (ggufName, _, _, _) in plan)
        {
            float[] data = ReadAndDequant(gguf, ggufName);
            if (qwen35)
            {
                long[] shape = gguf.GetTensor(ggufName).Dims.Reverse().ToArray();
                InverseQwen35Transforms(ggufName, data, ref shape, facts);
            }
            for (int i = 0; i < data.Length; i += chunkFloats)
            {
                int n = Math.Min(chunkFloats, data.Length - i);
                fs.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan(i, n)));
            }
        }
    }

    private static float[] ReadAndDequant(GgufReader gguf, string name)
    {
        var t = gguf.GetTensor(name);
        byte[] packed = gguf.ReadBytes(name);
        long elements = 1;
        foreach (long d in t.Dims) elements *= d;
        return GgmlDequant.Dequant(t.Type, packed, (int)elements, t.Dims.Length > 0 ? (int)t.Dims[0] : 0);
    }

    /// <summary>
    /// Undoes the Qwen3.5 conventions llama.cpp's converter (and AMQL's own
    /// to-gguf) writes: zero-centred norms stored as (w + 1), the tiled V-head
    /// order of the linear-attention projections, A_log stored as -exp, and
    /// the squeezed conv1d. Each is the exact inverse of the export transform
    /// in HfCheckpointToGguf, so a to-gguf → from-gguf round trip reproduces
    /// the source checkpoint.
    /// </summary>
    private static void InverseQwen35Transforms(string name, float[] data, ref long[] hfShape, ModelFacts f)
    {
        // Norms: the family stores (w - 1) in the checkpoint and the GGUF
        // carries w. ssm_norm is the exception — exported unchanged.
        if (name == "output_norm.weight"
            || name.EndsWith(".attn_norm.weight", StringComparison.Ordinal)
            || name.EndsWith(".post_attention_norm.weight", StringComparison.Ordinal)
            || name.EndsWith(".attn_q_norm.weight", StringComparison.Ordinal)
            || name.EndsWith(".attn_k_norm.weight", StringComparison.Ordinal))
        {
            for (int i = 0; i < data.Length; i++) data[i] -= 1.0f;
            return;
        }

        if (!f.HasLinearLayers || f.LinearKeyHeads <= 0 || f.LinearValueHeads <= 0
            || f.LinearValueHeads % f.LinearKeyHeads != 0)
            return;
        int numK = f.LinearKeyHeads, vPerK = f.LinearValueHeads / f.LinearKeyHeads;
        int keyHd = f.LinearKeyHeadDim, valHd = f.LinearValueHeadDim;
        if (keyHd <= 0 || valHd <= 0) return;

        if (name.EndsWith(".ssm_conv1d.weight", StringComparison.Ordinal))
        {
            // [K, C] in the file, [C, 1, K] in the checkpoint; the V channels
            // follow the q|k window in tiled order.
            long k = hfShape[1], c = hfShape[0];
            hfShape = new[] { c, 1, k };
            long qk = 2L * numK * keyHd;
            InverseRowReorder(data, c, k, qk, numK, valHd, vPerK);
            return;
        }
        if (name.EndsWith(".attn_qkv.weight", StringComparison.Ordinal))
        {
            // rows are q | k | v; only the V window was permuted
            InverseRowReorder(data, hfShape[0], hfShape[1], 2L * numK * keyHd, numK, valHd, vPerK);
            return;
        }
        if (name.EndsWith(".attn_gate.weight", StringComparison.Ordinal))
        {
            InverseRowReorder(data, hfShape[0], hfShape[1], 0, numK, valHd, vPerK);
            return;
        }
        if (name.EndsWith(".ssm_out.weight", StringComparison.Ordinal))
        {
            InverseColReorder(data, hfShape[0], hfShape[1], numK, valHd, vPerK);
            return;
        }
        if (name.EndsWith(".ssm_alpha.weight", StringComparison.Ordinal)
            || name.EndsWith(".ssm_beta.weight", StringComparison.Ordinal)
            || name.EndsWith(".ssm_b", StringComparison.Ordinal))
        {
            InverseScalarReorder(data, numK, vPerK);
            return;
        }
        if (name.EndsWith(".ssm_a", StringComparison.Ordinal))
        {
            // stored as -exp(A_log), tiled over the value heads
            for (int i = 0; i < data.Length; i++)
            {
                if (data[i] >= 0)
                    throw new GgufException($"'{name}[{i}]' is {data[i]}: ssm_a must be -exp(A_log) < 0");
                data[i] = MathF.Log(-data[i]);
            }
            InverseScalarReorder(data, numK, vPerK);
            return;
        }
        if (name.EndsWith(".ssm_dt.bias", StringComparison.Ordinal))
            InverseScalarReorder(data, numK, vPerK);
    }

    /// <summary>The inverse of WriteRowReordered: a tiled row (vp, k, d)
    /// lands back at the grouped row (k, vp, d).</summary>
    private static void InverseRowReorder(float[] data, long rows, long cols, long start, int numK, int hd, int vPerK)
    {
        var src = (float[])data.Clone();
        long tiled = (long)numK * hd;
        for (long t = start; t < rows; t++)
        {
            long tt = t - start;
            long vp = tt / tiled;
            long k = tt % tiled / hd;
            long d = tt % hd;
            long g = start + (k * vPerK + vp) * hd + d;
            Array.Copy(src, t * cols, data, g * cols, cols);
        }
    }

    /// <summary>The inverse of WriteColReordered, over out_proj's input dim.</summary>
    private static void InverseColReorder(float[] data, long rows, long cols, int numK, int hd, int vPerK)
    {
        var src = (float[])data.Clone();
        long tiled = (long)numK * hd;
        for (long t = 0; t < cols; t++)
        {
            long vp = t / tiled;
            long k = t % tiled / hd;
            long d = t % hd;
            long g = (k * vPerK + vp) * hd + d;
            for (long r = 0; r < rows; r++)
                data[r * cols + g] = src[r * cols + t];
        }
    }

    /// <summary>The inverse of ReorderScalar1D's permutation: tiled head
    /// (vp, k) back to grouped head (k, vp).</summary>
    private static void InverseScalarReorder(float[] data, int numK, int vPerK)
    {
        var src = (float[])data.Clone();
        for (int t = 0; t < src.Length; t++)
        {
            int vp = t / numK, k = t % numK;
            data[k * vPerK + vp] = src[t];
        }
    }

    private static string? MapTensorName(string ggufName, ModelFacts facts)
    {
        // Embedding.
        if (ggufName == "token_embd.weight")
            return "model.language_model.embed_tokens.weight";

        // Output norm.
        if (ggufName == "output_norm.weight")
            return "model.language_model.norm.weight";

        // Output head.
        if (ggufName == "output.weight")
            return "lm_head.weight";

        // Layer-scoped tensors.
        foreach (var prefix in new[] { "blk." })
        {
            if (!ggufName.StartsWith(prefix, StringComparison.Ordinal)) continue;
            string rest = ggufName[prefix.Length..];
            int dot = rest.IndexOf('.');
            if (dot < 0) continue;
            if (!int.TryParse(rest[..dot], out int layer)) continue;
            string tail = rest[(dot + 1)..];
            string b = $"model.language_model.layers.{layer}.";

            // Detect layer type from the tensor name itself: linear layers
            // have attn_qkv / ssm_* tensors; full-attention layers have
            // attn_q / attn_k / attn_v.
            bool looksLinear = tail.StartsWith("attn_qkv", StringComparison.Ordinal)
                            || tail.StartsWith("attn_gate", StringComparison.Ordinal)
                            || tail.StartsWith("ssm_", StringComparison.Ordinal);

            if (looksLinear) return MapLinearTensor(b, tail);
            else return MapFullTensor(b, tail);
        }

        return null;
    }

    private static string? MapFullTensor(string prefix, string tail) => tail switch
    {
        "attn_norm.weight" => prefix + "input_layernorm.weight",
        "attn_q.weight" => prefix + "self_attn.q_proj.weight",
        "attn_k.weight" => prefix + "self_attn.k_proj.weight",
        "attn_v.weight" => prefix + "self_attn.v_proj.weight",
        "attn_q_norm.weight" => prefix + "self_attn.q_norm.weight",
        "attn_k_norm.weight" => prefix + "self_attn.k_norm.weight",
        "attn_output.weight" => prefix + "self_attn.o_proj.weight",
        "ffn_norm.weight" or "post_attention_norm.weight" => prefix + "post_attention_layernorm.weight",
        "ffn_gate.weight" => prefix + "mlp.gate_proj.weight",
        "ffn_up.weight" => prefix + "mlp.up_proj.weight",
        "ffn_down.weight" => prefix + "mlp.down_proj.weight",
        _ => null,
    };

    private static string? MapLinearTensor(string prefix, string tail) => tail switch
    {
        "attn_norm.weight" => prefix + "input_layernorm.weight",
        "attn_qkv.weight" => prefix + "linear_attn.in_proj_qkv.weight",
        "attn_gate.weight" => prefix + "linear_attn.in_proj_z.weight",
        "ssm_alpha.weight" => prefix + "linear_attn.in_proj_a.weight",
        "ssm_a" => prefix + "linear_attn.A_log",
        "ssm_beta.weight" or "ssm_b" => prefix + "linear_attn.in_proj_b.weight",
        "ssm_out.weight" => prefix + "linear_attn.out_proj.weight",
        "ssm_conv1d.weight" => prefix + "linear_attn.conv1d.weight",
        "ssm_dt.bias" => prefix + "linear_attn.dt_bias",
        "ssm_norm.weight" => prefix + "linear_attn.norm.weight",
        "post_attention_norm.weight" => prefix + "post_attention_layernorm.weight",
        "ffn_gate.weight" => prefix + "mlp.gate_proj.weight",
        "ffn_up.weight" => prefix + "mlp.up_proj.weight",
        "ffn_down.weight" => prefix + "mlp.down_proj.weight",
        _ => null,
    };
}