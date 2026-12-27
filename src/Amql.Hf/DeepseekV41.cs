using System.Text.Json;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Hf;

/// <summary>
/// DeepSeek-V4.1 (<c>model_type: deepseek_v41</c>): four residual streams mixed
/// by doubly-stochastic sites, attention over a sliding window of one shared
/// key-value latent and a selected compressed memory, routed experts with a
/// clamped SwiGLU, hashed n-gram tables on two layers, and weights trained with
/// their activations rounded to FP8. This is its config adapter: it reads the
/// checkpoint's keys and tensor names and describes the stack with generic
/// surfaces (<see cref="StreamMixSurface"/>, <see cref="WindowMemorySurface"/>,
/// <see cref="ActivationQuantSurface"/>, <see cref="NgramEmbeddingSurface"/>,
/// <see cref="MoeSurface"/>). Nothing outside this file knows the model.
/// <para>
/// What it changes on the way in, with no value altered: a weight's scale per
/// 32x32 block becomes a scale per 32 of every row (the MXFP8 layout); a layer's
/// experts become one tensor per projection, each expert's gate rows then its up
/// rows; the n-gram layer's key and value projections, one tensor in the
/// checkpoint, are two. The token classes the n-gram tables hash and the hash
/// multipliers, which the released code computes from the tokenizer, are
/// computed here and stored.
/// </para>
/// <para>
/// Not imported: the image tower (<c>vision.*</c>, <c>aligner.*</c>,
/// <c>image_*</c>, the routers' <c>bias_vl</c>) and the draft layers
/// (<c>mtp.*</c>). A checkpoint that has them is refused unless they are left
/// out (<see cref="ArchMapper.EncodeOptions.IncludeVision"/>,
/// <see cref="ArchMapper.EncodeOptions.IncludeMtp"/> false).
/// </para>
/// </summary>
public static class DeepseekV41
{
    public const string ModelType = "deepseek_v41";
    private const int Block = 32;

    public static bool Describes(string configPath)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(configPath));
        return doc.RootElement.ValueKind == JsonValueKind.Object &&
               doc.RootElement.TryGetProperty("model_type", out var t) && t.ValueKind == JsonValueKind.String &&
               t.GetString() == ModelType;
    }

    /// <summary>What the config says, as this adapter reads it.</summary>
    public sealed record Facts
    {
        public required int Vocab { get; init; }
        public required int Hidden { get; init; }
        public required int Intermediate { get; init; }
        public required int Layers { get; init; }
        public required int Heads { get; init; }
        public required int HeadDim { get; init; }
        public required int RotaryDim { get; init; }
        public required int QueryRank { get; init; }
        public required int OutputRank { get; init; }
        public required int OutputGroups { get; init; }
        public required double ClampLimit { get; init; }
        public required double NormEps { get; init; }
        public required long Context { get; init; }
        public required double RotaryBase { get; init; }
        public required double MemoryRotaryBase { get; init; }
        public required RotaryStretch Stretch { get; init; }
        public required int Experts { get; init; }
        public required int TopK { get; init; }
        public required double RouteScale { get; init; }
        public required int Window { get; init; }
        public required IReadOnlyList<int> Ratios { get; init; }
        public required IReadOnlyList<int> MemoryLayers { get; init; }
        public required IReadOnlyList<int> SelectLayers { get; init; }
        public required int SelectHeads { get; init; }
        public required int SelectHeadDim { get; init; }
        public required int SelectTopK { get; init; }
        public required int CandidateSource { get; init; }
        public required int CandidateBlocks { get; init; }
        public required int CandidateBlockSize { get; init; }
        public required int Streams { get; init; }
        public required int MixIterations { get; init; }
        public required double MixEps { get; init; }
        public required IReadOnlyList<int> NgramLayers { get; init; }
        public required IReadOnlyList<long> NgramRows { get; init; }
        public required int NgramSize { get; init; }
        public required long NgramVocabBase { get; init; }
        public required int NgramHeads { get; init; }
        public required int NgramHeadDim { get; init; }
        public required int NgramPadToken { get; init; }
        public required int NgramClasses { get; init; }

        public int NgramWidth => (NgramSize - 1) * NgramHeads * NgramHeadDim;
    }

    public static Facts ReadFacts(string configPath)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(configPath));
        var root = doc.RootElement;
        var c = Obj(root, "text_config");
        var quant = Obj(root, "quantization_config");

        // Keys that change the arithmetic and that this import does not model must be at the value it assumes.
        Expect(quant, "quant_method", "fp8");
        Expect(quant, "activation_scheme", "dynamic");
        Expect(quant, "scale_fmt", "ue8m0");
        Expect(quant, "expert_dtype", "fp4");
        if (!Ints(quant, "weight_block_size").SequenceEqual([Block, Block]))
        {
            throw Unmodelled("weight_block_size", "anything but 32x32");
        }
        Expect(c, "hidden_act", "silu");
        Expect(c, "scoring_func", "sqrtsoftplus");
        Expect(c, "topk_method", "noaux_tc");
        Expect(c, "norm_topk_prob", true);
        Expect(c, "tie_word_embeddings", false);
        if (c.TryGetProperty("attention_bias", out _))
        {
            Expect(c, "attention_bias", false);
        }
        Expect(c, "num_key_value_heads", 1);
        Expect(c, "n_shared_experts", 1);
        var rope = Obj(c, "rope_scaling");
        Expect(rope, "rope_type", "yarn");

        int layers = Int(c, "num_hidden_layers");
        var ratios = Ints(c, "compress_ratios");
        if (ratios.Count < layers || ratios.Any(r => r < 0))
        {
            throw new ModelConfigException($"config.json: compress_ratios lists {ratios.Count} layers of {layers}");
        }
        var facts = new Facts
        {
            Vocab = Int(c, "vocab_size"),
            Hidden = Int(c, "hidden_size"),
            Intermediate = Int(c, "moe_intermediate_size"),
            Layers = layers,
            Heads = Int(c, "num_attention_heads"),
            HeadDim = Int(c, "head_dim"),
            RotaryDim = Int(c, "qk_rope_head_dim"),
            QueryRank = Int(c, "q_lora_rank"),
            OutputRank = Int(c, "o_lora_rank"),
            OutputGroups = Int(c, "o_groups"),
            ClampLimit = Num(c, "swiglu_limit"),
            NormEps = Num(c, "rms_norm_eps"),
            Context = (long)Num(c, "max_position_embeddings"),
            RotaryBase = Num(c, "rope_theta"),
            MemoryRotaryBase = Num(c, "compress_rope_theta"),
            Stretch = new RotaryStretch
            {
                Factor = Num(rope, "factor"), BetaFast = Num(rope, "beta_fast"), BetaSlow = Num(rope, "beta_slow"),
                OriginalLength = (long)Num(rope, "original_max_position_embeddings"),
            },
            Experts = Int(c, "n_routed_experts"),
            TopK = Int(c, "num_experts_per_tok"),
            RouteScale = Num(c, "routed_scaling_factor"),
            Window = Int(c, "sliding_window"),
            Ratios = ratios.Take(layers).ToList(),
            MemoryLayers = Ints(c, "kv_source_layer_ids"),
            SelectLayers = Ints(c, "index_source_layer_ids"),
            SelectHeads = Int(c, "index_n_heads"),
            SelectHeadDim = Int(c, "index_head_dim"),
            SelectTopK = Int(c, "index_topk"),
            CandidateSource = Int(c, "candidate_source_layer_id"),
            CandidateBlocks = Int(c, "candidate_topk_blocks"),
            CandidateBlockSize = Int(c, "candidate_block_size"),
            Streams = Int(c, "hc_mult"),
            MixIterations = Int(c, "hc_sinkhorn_iters"),
            MixEps = Num(c, "hc_eps"),
            NgramLayers = Ints(c, "engram_layer_ids"),
            NgramRows = c.GetProperty("engram_num_embeddings").EnumerateArray().Select(e => e.GetInt64()).ToList(),
            NgramSize = Int(c, "engram_max_ngram_size"),
            NgramVocabBase = (long)Num(c, "engram_vocab_size"),
            NgramHeads = Int(c, "engram_n_heads"),
            NgramHeadDim = Int(c, "engram_head_dim"),
            NgramPadToken = Int(c, "engram_pad_token_id"),
            NgramClasses = Int(c, "engram_compressed_vocab_size"),
        };
        if (facts.TopK < 2)
        {
            throw Unmodelled("num_experts_per_tok", "a single expert, which the released code does not normalise");
        }
        if (!(facts.ClampLimit > 0))
        {
            throw Unmodelled("swiglu_limit", "experts without a clamp");
        }
        if (facts.NgramLayers.Count == 0 || facts.NgramRows.Count != facts.NgramLayers.Count)
        {
            throw Unmodelled("engram_layer_ids", "a stack without n-gram tables, or one with no row count for each");
        }
        MemoryLayersOf(facts);   // refuses sources that do not fit together
        return facts;
    }

    /// <summary>Each layer's place in the shared memories: a layer with a ratio reads
    /// the latest memory made at or before it and the latest selection from it.</summary>
    internal static List<WindowMemoryLayer> MemoryLayersOf(Facts f)
    {
        var rows = new List<WindowMemoryLayer>();
        int? memory = null, selection = null;
        for (int l = 0; l < f.Layers; l++)
        {
            int ratio = f.Ratios[l];
            bool makes = f.MemoryLayers.Contains(l), selects = f.SelectLayers.Contains(l);
            if (ratio == 0)
            {
                if (makes || selects)
                {
                    throw new ModelConfigException($"config.json: layer {l} has no compressed memory but is listed as a source of one");
                }
                rows.Add(new WindowMemoryLayer());
                continue;
            }
            if (makes)
            {
                memory = l;
                selection = null;
            }
            if (selects)
            {
                selection = l;
            }
            if (memory is null || selection is null || f.Ratios[memory.Value] != ratio)
            {
                throw new ModelConfigException(
                    $"config.json: layer {l} reads a memory of ratio {ratio}, and no layer at or before it makes one with a selection");
            }
            rows.Add(new WindowMemoryLayer { MemorySource = memory, SelectionSource = selection, Ratio = makes ? ratio : null });
        }
        return rows;
    }

    public static ExecutionSurface DescribeSurface(Facts f, NgramEmbeddingSurface ngram)
    {
        var norm = new NormSpec { Kind = NormType.RmsNorm, Eps = f.NormEps, WeightOffset = 0f };
        return new ExecutionSurface
        {
            ContextLength = f.Context,
            Attention = new AttentionSurface
            {
                NumQHeads = f.Heads,
                NumKvHeads = 1,
                HeadDim = f.HeadDim,
                ScoreScale = 1.0 / Math.Sqrt(f.HeadDim),
                AttentionBias = false,
            },
            Ffn = new FfnSurface
            {
                IntermediateSize = f.Intermediate,
                Activation = Activation.Silu,
                FfnType = FfnType.Gated,
                GatePolicy = new ExpertGateClampedSwiglu { Limit = f.ClampLimit },
                Moe = new MoeSurface
                {
                    Experts = f.Experts,
                    TopK = f.TopK,
                    ExpertIntermediateSize = f.Intermediate,
                    RoutingPolicy = ExpertRoutingPolicy.SqrtSoftplusNormalisedOverSelected,
                    SelectionBias = true,
                    RouteScale = f.RouteScale,
                    ExpertFormat = "as_stored",
                },
            },
            Norm = new NormSurface { Pre = norm, Post = norm, FinalNorm = norm, Placement = NormPlacement.PreOnly, FinalNormWeight = "weight" },
            Head = new HeadSurface { VocabSize = f.Vocab, HeadReusesEmbedding = false, EmbeddingWeight = "weight" },
            StreamMix = new StreamMixSurface { Streams = f.Streams, Iterations = f.MixIterations, Eps = f.MixEps, NormEps = f.NormEps },
            WindowMemory = new WindowMemorySurface
            {
                Heads = f.Heads,
                HeadDim = f.HeadDim,
                QueryRank = f.QueryRank,
                OutputGroups = f.OutputGroups,
                OutputRank = f.OutputRank,
                RotaryDim = f.RotaryDim,
                Window = f.Window,
                NormEps = f.NormEps,
                RotaryBase = f.RotaryBase,
                MemoryRotaryBase = f.MemoryRotaryBase,
                MemoryRotaryStretch = f.Stretch,
                Layers = MemoryLayersOf(f),
                SelectHeads = f.SelectHeads,
                SelectHeadDim = f.SelectHeadDim,
                SelectTopK = f.SelectTopK,
                CandidateSource = f.CandidateSource >= 0 ? f.CandidateSource : null,
                CandidateBlocks = f.CandidateBlocks,
                CandidateBlockSize = f.CandidateBlockSize,
                WindowFormat = BlockQuantSpec.Fp8Pow2(),
                MemoryFormat = BlockQuantSpec.Fp4E4m3(),
                IndexFormat = BlockQuantSpec.Fp4Pow2(),
            },
            ActivationQuant = new ActivationQuantSurface { ScaledProductInput = BlockQuantSpec.Fp8Pow2() },
            NgramEmbedding = ngram,
            Roles = new LayerRoleMap { Roles = new Dictionary<string, string>(StringComparer.Ordinal) },
            Provenance = new Dictionary<string, string>
            {
                ["activation_quant"] = "the released inference code: a product with an FP8 or FP4 weight reads its input rounded to FP8",
                ["window_memory"] = "the released inference code: window latents FP8, memory entries FP4 with E4M3 scales, index keys and queries FP4",
                ["ngram_embedding"] = "token classes from tokenizer.json and hash multipliers from the released code's generator",
            },
        };
    }

    private static NgramEmbeddingSurface DescribeNgrams(Facts f, string tokenizerFile, out int[] classes)
    {
        if (!File.Exists(tokenizerFile))
        {
            throw new ModelConfigException("the n-gram tables hash classes made from the tokenizer: put the checkpoint's tokenizer.json beside config.json");
        }
        (classes, int count) = NgramTokenClasses.FromTokenizer(tokenizerFile);
        if (count != f.NgramClasses || classes.Length != f.Vocab)
        {
            // Every hash depends on the count: a wrong one would read wrong rows without a sign of it.
            throw new ModelConfigException(
                $"tokenizer.json gives {classes.Length} tokens in {count} classes; config.json says {f.Vocab} tokens in {f.NgramClasses} classes");
        }
        long bound = Math.Max(1, long.MaxValue / count / 2);
        var ngram = new NgramEmbeddingSurface
        {
            Layers = f.NgramLayers.ToList(),
            NgramSize = f.NgramSize,
            HeadsPerNgram = f.NgramHeads,
            VocabSizeBase = f.NgramVocabBase,
            VocabSizeDivisor = 1,
            Seed = 0,
            EmbedDim = f.NgramWidth,
            ConvKernel = 0,
            EosTokenId = classes[f.NgramPadToken],
            VocabSize = count,
            Shards = 1,
            TokenizerSha256 = Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(tokenizerFile))),
            TokenClasses = true,
            Unbounded = true,
            Multipliers = f.NgramLayers.Select(l =>
            {
                var rng = new NumpyGenerator(10007UL * (ulong)l);
                return Enumerable.Range(0, f.NgramSize).Select(_ => rng.Integer(bound) * 2 + 1).ToList();
            }).ToList(),
        };
        for (int i = 0; i < f.NgramLayers.Count; i++)
        {
            long rows = NgramHashing.For(ngram, i).PaddedRows;
            if (rows != f.NgramRows[i])
            {
                throw new ModelConfigException($"config.json: the n-gram table of layer {f.NgramLayers[i]} has {f.NgramRows[i]} rows, its hash heads need {rows}");
            }
        }
        return ngram;
    }

    public static ContainerSpec Map(string modelId, string configPath, HfInventory inventory, ArchMapper.EncodeOptions options)
    {
        var f = ReadFacts(configPath);
        var ngram = DescribeNgrams(f, Path.Combine(Path.GetDirectoryName(configPath)!, "tokenizer.json"), out var classes);
        var source = new Source(inventory);
        int h = f.Hidden, d = f.HeadDim, heads = f.Heads;

        var stack = new List<NamedTensorData>();
        var tables = new List<NamedTensorData> { Floats("ple.token_class", Array.ConvertAll(classes, c => (float)c)) };
        int sites = (2 + f.Streams) * f.Streams;
        for (int l = 0; l < f.Layers; l++)
        {
            string p = $"layers.{l}.", a = p + "attn.";
            foreach (var (to, from) in new[] { ("attn_mix", "hc_attn"), ("ffn_mix", "hc_ffn") })
            {
                stack.Add(source.Plain($"{l}.{to}.proj.weight", $"{p}{from}_fn", sites, f.Streams * h));
                stack.Add(source.Plain($"{l}.{to}.base", $"{p}{from}_base", sites));
                stack.Add(source.Plain($"{l}.{to}.scale", $"{p}{from}_scale", 3));
            }
            stack.Add(source.Plain($"{l}.attn_norm.weight", p + "attn_norm.weight", h));
            stack.Add(source.Plain($"{l}.ffn_norm.weight", p + "ffn_norm.weight", h));

            stack.AddRange(source.Fp8($"{l}.attn.q_down.weight", a + "wq_a", f.QueryRank, h));
            stack.Add(source.Plain($"{l}.attn.q_norm.weight", a + "q_norm.weight", f.QueryRank));
            stack.AddRange(source.Fp8($"{l}.attn.q_up.weight", a + "wq_b", heads * d, f.QueryRank));
            stack.AddRange(source.Fp8($"{l}.attn.kv.weight", a + "wkv", d, h));
            stack.Add(source.Plain($"{l}.attn.kv_norm.weight", a + "kv_norm.weight", d));
            stack.Add(source.Plain($"{l}.attn.sink", a + "attn_sink", heads));
            stack.AddRange(source.Fp8($"{l}.attn.out_groups.weight", a + "wo_a", f.OutputGroups * f.OutputRank, heads * d / f.OutputGroups));
            stack.AddRange(source.Fp8($"{l}.attn.out.weight", a + "wo_b", h, f.OutputGroups * f.OutputRank));
            if (f.MemoryLayers.Contains(l))
            {
                stack.Add(source.Plain($"{l}.attn.memory.kv.weight", a + "compressor.wkv.weight", d, h));
                if (f.Ratios[l] > 1)
                {
                    stack.Add(source.Plain($"{l}.attn.memory.gate.weight", a + "compressor.wgate.weight", d, h));
                }
                stack.Add(source.Plain($"{l}.attn.memory.norm.weight", a + "compressor.norm.weight", d));
                stack.Add(source.Plain($"{l}.attn.memory.key.weight", a + "indexer.wk.weight", f.SelectHeadDim, d));
                stack.Add(source.Plain($"{l}.attn.memory.key_norm.weight", a + "indexer.k_norm.weight", f.SelectHeadDim));
            }
            if (f.SelectLayers.Contains(l))
            {
                stack.AddRange(source.Fp8($"{l}.attn.select.q.weight", a + "indexer.wq_b", f.SelectHeads * f.SelectHeadDim, f.QueryRank));
                stack.Add(source.Plain($"{l}.attn.select.head_weights.weight", a + "indexer.weights_proj.weight", f.SelectHeads, h));
            }

            stack.Add(source.Plain($"{l}.experts.router.weight", p + "ffn.gate.weight", f.Experts, h));
            stack.Add(source.Plain($"{l}.experts.router.selection_bias", p + "ffn.gate.bias", f.Experts));
            foreach (var (to, from) in new[] { ("gate", "w1"), ("up", "w3") })
            {
                stack.AddRange(source.Fp8($"{l}.experts.shared.{to}.weight", $"{p}ffn.shared_experts.{from}", f.Intermediate, h));
            }
            stack.AddRange(source.Fp8($"{l}.experts.shared.down.weight", p + "ffn.shared_experts.w2", h, f.Intermediate));
            stack.AddRange(source.Fp4Stack($"{l}.experts.gate_up", p + "ffn.experts.", ["w1", "w3"], f.Experts, f.Intermediate, h));
            stack.AddRange(source.Fp4Stack($"{l}.experts.down", p + "ffn.experts.", ["w2"], f.Experts, h, f.Intermediate));

            int at = f.NgramLayers.ToList().IndexOf(l);
            if (at >= 0)
            {
                string e = p + "engram.", t = $"{l}.ple.";
                tables.AddRange(source.Fp8Rows(t + "ple_embedding.ngram_embedding.shard_0.weight", e + "embed", f.NgramRows[at], f.NgramHeadDim));
                // One projection in the checkpoint: a key per stream, then the value they share.
                int width = f.Streams * h;
                tables.AddRange(source.Fp8(t + "key_proj.weight", e + "wkv", width + h, f.NgramWidth, 0, width));
                tables.AddRange(source.Fp8(t + "value_proj.weight", e + "wkv", width + h, f.NgramWidth, width, h));
                tables.Add(source.Reshaped(t + "norm_key.weight", e + "k_weight", [f.Streams, h], [width]));
                tables.Add(source.Reshaped(t + "norm_query.weight", e + "q_weight", [f.Streams, h], [width]));
            }
        }
        var embedding = new List<NamedTensorData> { source.Plain("weight", "embed.weight", f.Vocab, h) };
        var final = new List<NamedTensorData> { source.Plain("weight", "norm.weight", h) };
        var head = new List<NamedTensorData> { source.Plain("weight", "head.weight", f.Vocab, h) };
        RefuseLeftovers(inventory, source.Used, options);

        var policies = Enumerable.Range(0, f.Layers).Select(l => new AttentionLayerPolicy
        {
            Operator = LayerOperators.WindowMemory,
            Span = AttentionSpan.Full,
            DeclaredSpan = f.Ratios[l] == 0
                ? $"the last {f.Window} tokens"
                : $"the last {f.Window} tokens and at most {f.SelectTopK} entries of a memory of ratio {f.Ratios[l]}",
            Position = PositionPolicy.None,   // the surface states each layer's rotation
            Geometry = new HeadGeometry { HeadDim = d, NumKvHeads = 1 },
        }).ToList();
        string encoding = embedding[0].Dtype.Label();
        LogicalObject Object(string id, ObjectKind kind, string prefix) => new()
        {
            Id = id,
            Component = "target",
            Kind = kind,
            SourceBindings = new List<SourceBinding> { new() { Artifact = "model.safetensors", TensorPrefix = prefix, Tensors = 0, Bytes = 0 } },
            Representations = new List<Representation> { new() { Encoding = encoding, Fidelity = Fidelity.Canonical } },
        };
        RepresentationSpec Rep(string id, List<NamedTensorData> tensors) => new() { ObjectId = id, Encoding = encoding, Tensors = tensors };
        return new ContainerSpec
        {
            Model = modelId,
            Family = "stream_mix_stack",
            HiddenSize = h,
            NumLayers = f.Layers,
            SystemGraph = new SystemGraph
            {
                Schema = SystemGraph.CurrentSchema,
                Components = new List<Component>
                {
                    new()
                    {
                        Id = "target",
                        Role = ComponentRole.PrimaryText,
                        SourceArtifact = "model.safetensors",
                        NumLayers = f.Layers,
                        HiddenSize = h,
                        Attention = policies,
                        Execution = DescribeSurface(f, ngram),
                    },
                },
                Objects = new List<LogicalObject>
                {
                    Object("target.embedding", ObjectKind.Embedding, "embed"),
                    Object("target.decoder_stack", ObjectKind.DecoderStack, "layers"),
                    Object("target.ngram_embedding", ObjectKind.NgramEmbedding, "layers"),
                    Object("target.final_norm", ObjectKind.FinalNorm, "norm"),
                    Object("target.output_head", ObjectKind.OutputHead, "head"),
                },
                Edges = new List<HiddenStateEdge>(),
            },
            Representations = new List<RepresentationSpec>
            {
                Rep("target.embedding", embedding), Rep("target.decoder_stack", stack), Rep("target.ngram_embedding", tables),
                Rep("target.final_norm", final), Rep("target.output_head", head),
            },
        };
    }

    /// <summary>Whatever was not read is a part left out on request, or not modelled.</summary>
    private static void RefuseLeftovers(HfInventory inventory, HashSet<string> used, ArchMapper.EncodeOptions options)
    {
        static bool Image(string n) => n.StartsWith("vision.", StringComparison.Ordinal) || n.StartsWith("aligner.", StringComparison.Ordinal) ||
            n.StartsWith("image_", StringComparison.Ordinal) || n.EndsWith(".ffn.gate.bias_vl", StringComparison.Ordinal);
        static bool Draft(string n) => n.StartsWith("mtp.", StringComparison.Ordinal);
        var unread = inventory.TensorNames.Where(n => !used.Contains(n) &&
            !(Draft(n) ? !options.IncludeMtp : Image(n) && !options.IncludeVision)).ToList();
        if (unread.Count > 0)
        {
            throw new ModelConfigException(
                $"checkpoint carries {unread.Count} tensor(s) this import does not model" +
                (unread.Any(n => Image(n) && !Draft(n)) ? " (the image tower: encode with --no-vision)" : string.Empty) +
                (unread.Any(Draft) ? " (the draft layers: encode with --no-mtp)" : string.Empty) + ": " +
                string.Join(", ", unread.Take(4)) + (unread.Count > 4 ? ", …" : string.Empty));
        }
    }

    private static NamedTensorData Floats(string name, float[] values)
    {
        var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
        return new NamedTensorData
        {
            Name = name, Dtype = Dtype.F32, Shape = [values.Length], SourceLength = bytes.Length,
            Source = (offset, count) => bytes.AsSpan((int)offset, count).ToArray(),
        };
    }

    /// <summary>The checkpoint's tensors in the container's layouts, each checked against the shape the config implies.</summary>
    private sealed class Source(HfInventory inventory)
    {
        public HashSet<string> Used { get; } = new(StringComparer.Ordinal);

        private TensorInfo Info(string name, Dtype[] kinds, params long[] shape)
        {
            if (!inventory.TryGet(name, out var info))
            {
                throw new ModelConfigException($"checkpoint has no '{name}', which config.json implies");
            }
            if (!kinds.Contains(info.Dtype) || !info.Shape.SequenceEqual(shape))
            {
                throw new ModelConfigException(
                    $"'{name}' is {info.Dtype.Label()} [{string.Join(", ", info.Shape)}], expected " +
                    $"{string.Join(" or ", kinds.Select(k => k.Label()))} [{string.Join(", ", shape)}]");
            }
            Used.Add(name);
            return info;
        }

        private NamedTensorData Bytes(string target, string name, Dtype kind, long[] shape, long first, long length) => new()
        {
            Name = target, Dtype = kind, Shape = shape, SourceLength = length,
            Source = (offset, count) => inventory.ReadBytes(name, first + offset, count),
        };

        public NamedTensorData Plain(string target, string name, params long[] shape) => Reshaped(target, name, shape, shape);

        public NamedTensorData Reshaped(string target, string name, long[] stored, long[] shape)
        {
            var info = Info(name, [Dtype.BF16, Dtype.F32], stored);
            return Bytes(target, name, info.Dtype, shape, 0, info.DataLength);
        }

        /// <summary>Rows [first, first + count) of an FP8 matrix with a scale per 32x32 block, as MXFP8: a scale per 32 of each row.</summary>
        public IEnumerable<NamedTensorData> Fp8(string target, string name, int rows, int cols, int first = 0, int count = -1)
        {
            count = count < 0 ? rows : count;
            if (cols % Block != 0 || first % Block != 0)
            {
                throw new ModelConfigException($"'{name}.weight' [{rows}, {cols}] from row {first} does not divide into blocks of {Block}");
            }
            int blocks = cols / Block;
            Info(name + ".weight", [Dtype.F8_E4M3], rows, cols);
            Info(name + ".scale", [Dtype.F8_E8M0], (rows + Block - 1) / Block, blocks);
            yield return Bytes(target, name + ".weight", Dtype.F8_E4M3, [count, cols], (long)first * cols, (long)count * cols);
            byte[]? grid = null;
            yield return new NamedTensorData
            {
                Name = target + "_scale", Dtype = Dtype.F8_E8M0, Shape = [count, blocks], SourceLength = (long)count * blocks,
                Source = (offset, bytes) =>
                {
                    grid ??= inventory.ReadBytes(name + ".scale");
                    var part = new byte[bytes];
                    for (int i = 0; i < bytes; i++)
                    {
                        long at = offset + i;
                        part[i] = grid[(first + at / blocks) / Block * blocks + at % blocks];
                    }
                    return part;
                },
            };
        }

        /// <summary>An FP8 table with a scale per 32 of each row, as it is.</summary>
        public IEnumerable<NamedTensorData> Fp8Rows(string target, string name, long rows, int cols)
        {
            var w = Info(name + ".weight", [Dtype.F8_E4M3], rows, cols);
            var s = Info(name + ".scale", [Dtype.F8_E8M0], rows, cols / Block);
            yield return Bytes(target, name + ".weight", Dtype.F8_E4M3, [rows, cols], 0, w.DataLength);
            yield return Bytes(target + "_scale", name + ".scale", Dtype.F8_E8M0, [rows, cols / Block], 0, s.DataLength);
        }

        /// <summary>Every expert's projections end to end as one MXFP4 tensor [experts, projections · rows, cols]:
        /// two E2M1 elements a byte, low nibble first, as the checkpoint packs them (I8).</summary>
        public IEnumerable<NamedTensorData> Fp4Stack(string target, string prefix, string[] projections, int experts, int rows, int cols)
        {
            string[] names = Enumerable.Range(0, experts).SelectMany(e => projections.Select(w => $"{prefix}{e}.{w}")).ToArray();
            foreach (string n in names)
            {
                Info(n + ".weight", [Dtype.I8, Dtype.U8], rows, cols / 2);
                Info(n + ".scale", [Dtype.F8_E8M0], rows, cols / Block);
            }
            long[] Shape(int width) => [experts, projections.Length * rows, width];
            yield return Joined(target, names, ".weight", Dtype.FP4, Shape(cols), (long)rows * cols / 2);
            yield return Joined(target + "_scale", names, ".scale", Dtype.U8, Shape(cols / Block), (long)rows * cols / Block);
        }

        private NamedTensorData Joined(string target, string[] names, string suffix, Dtype kind, long[] shape, long each) => new()
        {
            Name = target, Dtype = kind, Shape = shape, SourceLength = each * names.Length,
            Source = (offset, count) =>
            {
                var buffer = new byte[count];
                for (int written = 0; written < count;)
                {
                    long at = offset + written, within = at % each;
                    int take = (int)Math.Min(count - written, each - within);
                    inventory.ReadBytes(names[at / each] + suffix, within, take).CopyTo(buffer, written);
                    written += take;
                }
                return buffer;
            },
        };
    }

    // ── config readers ───────────────────────────────────────────────────────

    private static ModelConfigException Missing(string key) => new($"config.json is missing '{key}'");

    private static ModelConfigException Unmodelled(string key, string what) =>
        new($"config.json: '{key}' asks for {what}, which this import does not model");

    private static JsonElement Obj(JsonElement e, string key) =>
        e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Object ? v : throw Missing(key);

    private static double Num(JsonElement e, string key) =>
        e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : throw Missing(key);

    private static int Int(JsonElement e, string key) => checked((int)Num(e, key));

    private static List<int> Ints(JsonElement e, string key) =>
        e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Array ? v.EnumerateArray().Select(i => i.GetInt32()).ToList() : throw Missing(key);

    private static void Expect(JsonElement e, string key, string value)
    {
        string? found = e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : throw Missing(key);
        if (found != value)
        {
            throw Unmodelled(key, $"'{found}'");
        }
    }

    private static void Expect(JsonElement e, string key, bool value)
    {
        bool found = e.TryGetProperty(key, out var v) && v.ValueKind is JsonValueKind.True or JsonValueKind.False ? v.GetBoolean() : throw Missing(key);
        if (found != value)
        {
            throw Unmodelled(key, found ? "true" : "false");
        }
    }

    private static void Expect(JsonElement e, string key, int value)
    {
        if (Int(e, key) != value)
        {
            throw Unmodelled(key, Int(e, key).ToString());
        }
    }
}
