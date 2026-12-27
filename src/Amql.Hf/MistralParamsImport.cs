using System.Globalization;
using System.Text.Json;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Hf;

/// <summary>
/// Import of a checkpoint in Mistral's own layout: <c>params.json</c> beside
/// <c>consolidated*.safetensors</c>, with no <c>config.json</c> and no
/// transformers class (the Mistral 5 "NemoChonk" previews ship this way). Only
/// the hybrid stack those previews use is read: a pattern of sublayers
/// (<c>hybrid_layer_pattern</c>: <c>M</c> a multi-step delta-rule mixer,
/// <c>*</c> token top-k attention, <c>-</c> a dense FFN, <c>E</c> latent routed
/// experts) on a wide residual of several streams.
/// <para>
/// Everything specific to this checkpoint is here and nowhere else: its config
/// keys, its tensor names, which sublayer index holds what, the fusions the
/// generic operators want (q/k/v projections and convolutions end to end, the
/// experts of a layer in one tensor) and the weight rounding its loader applies
/// (a weight with a <c>qscale_weight</c> companion is rounded to FP8 E4M3 in
/// blocks of 32 with those power-of-two scales). What it writes is a system
/// graph of generic surfaces (<see cref="StreamResidualSurface"/>,
/// <see cref="TokenIndexerSurface"/>, the linear-attention surface with
/// <c>delta_steps</c>, <see cref="MoeSurface.LatentSize"/>) that the planner
/// and the runtimes read with no knowledge of where it came from.
/// </para>
/// <para>
/// Not imported: the vision tower and its projector (<c>vision_encoder.*</c>,
/// <c>patch_merger.*</c>, <c>pre_mm_projector_norm.*</c>,
/// <c>vision_language_adapter.*</c>) and the multi-token-prediction drafter
/// (<c>mtp_*</c>). They are refused unless left out
/// (<see cref="ArchMapper.EncodeOptions.IncludeVision"/>,
/// <see cref="ArchMapper.EncodeOptions.IncludeMtp"/> false). The tokenizer
/// (<c>tekken.json</c>) is not converted either.
/// </para>
/// </summary>
public static class MistralParamsImport
{
    public const string ParamsFile = "params.json";

    /// <summary>Whether <paramref name="modelDir"/> is a checkpoint this import reads.</summary>
    public static bool Matches(string modelDir)
    {
        string path = Path.Combine(modelDir, ParamsFile);
        if (!File.Exists(path) || File.Exists(Path.Combine(modelDir, "config.json")))
        {
            return false;
        }
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        return doc.RootElement.ValueKind == JsonValueKind.Object &&
               doc.RootElement.TryGetProperty("hybrid_layer_pattern", out var pattern) && pattern.ValueKind == JsonValueKind.String;
    }

    /// <summary>What <c>params.json</c> says, as this import reads it.</summary>
    public sealed record Facts
    {
        public required int Hidden { get; init; }
        public required int Vocab { get; init; }
        public required long Context { get; init; }
        public required double NormEps { get; init; }
        public required string Pattern { get; init; }

        // Token top-k attention.
        public required int Heads { get; init; }
        public required int KvHeads { get; init; }
        public required int HeadDim { get; init; }
        public required int IndexHeads { get; init; }
        public required int IndexHeadDim { get; init; }
        public required int IndexTopK { get; init; }
        public required double IndexNormEps { get; init; }

        // Delta-rule mixer.
        public required int DeltaHeads { get; init; }
        public required int DeltaKeyDim { get; init; }
        public required int DeltaValueDim { get; init; }
        public required int DeltaSteps { get; init; }
        public required int ConvKernel { get; init; }

        // FFNs.
        public required int DenseWidth { get; init; }
        public required double Clamp { get; init; }
        public required int Experts { get; init; }
        public required int TopK { get; init; }
        public required double RouteScale { get; init; }
        public required int ExpertWidth { get; init; }
        public required int ExpertLatent { get; init; }

        // Residual.
        public required int Streams { get; init; }
        public required double MaxForget { get; init; }

        /// <summary>One entry per block: the sublayer index of its mixer, whether
        /// the mixer is token top-k attention, and its FFN (<c>'-'</c>, <c>'E'</c>
        /// or <c>'\0'</c> for none) with that FFN's sublayer index.</summary>
        public required IReadOnlyList<Block> Blocks { get; init; }
    }

    public sealed record Block(int Mixer, bool Softmax, char Ffn, int FfnIndex);

    public static Facts ReadFacts(string paramsPath)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(paramsPath));
        var root = doc.RootElement;
        string pattern = Str(root, "hybrid_layer_pattern") ?? throw Missing("hybrid_layer_pattern");

        // Keys that change the arithmetic and that this import does not model must be at the value it assumes.
        Expect(root, "tied_embeddings", false);
        Expect(root, "ssmax_scaling", false);
        Expect(root, "lerope", false);
        ExpectNull(root, "yarn");
        ExpectNull(root, "ragged_attention");
        ExpectNull(root, "softmax_tanh_gating");
        ExpectNull(root, "llama_4_scaling");
        ExpectNull(root, "q_lora_rank");
        ExpectNull(root, "kv_lora_rank");
        ExpectNull(root, "kv_sharing");
        ExpectText(root, "nope", "nope");
        ExpectText(root, "ffn_type", "squared_relu");
        ExpectText(root, "layer_naming_convention", "megatron");
        if (Int(root, "n_layers") != pattern.Length)
        {
            throw new ModelConfigException($"params.json: n_layers {Int(root, "n_layers")} but hybrid_layer_pattern has {pattern.Length} sublayers");
        }

        var dsa = Obj(root, "dsa");
        Expect(dsa, "match_nope", true);
        if (Int(dsa, "rope_head_dim") != 0)
        {
            throw Unmodelled("dsa.rope_head_dim", "a rotary indexer");
        }
        var sharing = (Str(dsa, "sharing") ?? throw Missing("dsa.sharing")).Split(',');
        if (sharing.Length != pattern.Length)
        {
            throw new ModelConfigException($"params.json: dsa.sharing lists {sharing.Length} sublayers, the pattern has {pattern.Length}");
        }

        var moe = Obj(root, "moe");
        ExpectText(moe, "renorm_strategy", "NORMALIZED_SIGMOID");
        ExpectText(moe, "router_bias_space", "score");
        Expect(moe, "use_load_balancing_bias", true);
        Expect(moe, "expert_latent_rms_norm", true);
        Expect(moe, "shortcut_moe_pos1", true);
        if (Int(moe, "num_shared_experts") != 1 || Int(moe, "first_k_dense_replace") != 0)
        {
            throw Unmodelled("moe.num_shared_experts / moe.first_k_dense_replace", "other than one shared expert and no dense prefix");
        }

        var gdp = Obj(root, "gdp");
        ExpectText(gdp, "output_gate", "mamba2");
        var decay = Obj(gdp, "decay");
        ExpectText(decay, "activation", "softplus");
        ExpectNull(decay, "lower_bound");
        if (Int(gdp, "n_qk_heads") != Int(gdp, "n_v_heads"))
        {
            throw Unmodelled("gdp.n_qk_heads", "keys shared between value heads");
        }

        var wide = Obj(Obj(root, "residual"), "wide_residual");
        Expect(wide, "wide_embedding", false);
        var retention = Obj(wide, "retention");

        var blocks = new List<Block>();
        for (int i = 0; i < pattern.Length; i++)
        {
            char c = pattern[i];
            if (c is 'M' or '*')
            {
                char next = i + 1 < pattern.Length ? pattern[i + 1] : '\0';
                bool ffn = next is '-' or 'E';
                blocks.Add(new Block(i, c == '*', ffn ? next : '\0', ffn ? i + 1 : -1));
                if (c == '*' && sharing[i].Trim() != "full")
                {
                    throw Unmodelled($"dsa.sharing[{i}]", $"'{sharing[i].Trim()}' (an indexer shared between layers)");
                }
                if (ffn)
                {
                    i++;
                }
            }
            else
            {
                throw new ModelConfigException(
                    $"params.json: hybrid_layer_pattern has '{c}' at sublayer {i} where a mixer ('M' or '*') is expected");
            }
        }

        return new Facts
        {
            Hidden = Int(root, "dim"),
            Vocab = Int(root, "vocab_size"),
            Context = root.TryGetProperty("max_position_embeddings", out var ctx) && ctx.ValueKind == JsonValueKind.Number ? ctx.GetInt64() : 0,
            NormEps = Num(root, "norm_eps"),
            Pattern = pattern,
            Heads = Int(root, "n_heads"),
            KvHeads = Int(root, "n_kv_heads"),
            HeadDim = Int(root, "head_dim"),
            IndexHeads = Int(dsa, "n_heads"),
            IndexHeadDim = Int(dsa, "head_dim"),
            IndexTopK = Int(dsa, "topk"),
            IndexNormEps = Num(dsa, "norm_eps"),
            DeltaHeads = Int(gdp, "n_v_heads"),
            DeltaKeyDim = Int(gdp, "qk_head_dim"),
            DeltaValueDim = Int(gdp, "v_head_dim"),
            DeltaSteps = Int(gdp, "num_householder"),
            ConvKernel = Int(gdp, "conv_kernel_size"),
            DenseWidth = Int(root, "hidden_dim"),
            Clamp = Num(root, "squared_relu_tanh_clamp_scale"),
            Experts = Int(moe, "num_experts"),
            TopK = Int(moe, "num_experts_per_tok"),
            RouteScale = Num(moe, "routed_scale"),
            ExpertWidth = Int(moe, "expert_hidden_dim"),
            ExpertLatent = Int(moe, "expert_latent_dim"),
            Streams = Int(wide, "num_residuals"),
            MaxForget = Num(retention, "max_forget"),
            Blocks = blocks,
        };
    }

    /// <summary>The generic surfaces that describe this stack to the planner.</summary>
    public static ExecutionSurface DescribeSurface(Facts f)
    {
        var norm = new NormSpec { Kind = NormType.RmsNorm, Eps = f.NormEps, WeightOffset = 0f };
        var mixerOnly = Enumerable.Range(0, f.Blocks.Count).Where(b => f.Blocks[b].Ffn == '\0').ToList();
        var linear = JsonSerializer.SerializeToElement(new Dictionary<string, object>
        {
            ["key_heads"] = f.DeltaHeads,
            ["key_head_dim"] = f.DeltaKeyDim,
            ["value_heads"] = f.DeltaHeads,
            ["value_head_dim"] = f.DeltaValueDim,
            ["conv_kernel"] = f.ConvKernel,
            ["delta_steps"] = f.DeltaSteps,
            ["gate_before_norm"] = true,
        });
        return new ExecutionSurface
        {
            ContextLength = f.Context > 0 ? f.Context : null,
            Attention = new AttentionSurface
            {
                NumQHeads = f.Heads,
                NumKvHeads = f.KvHeads,
                HeadDim = f.HeadDim,
                ScoreScale = 1.0 / Math.Sqrt(f.HeadDim),
                AttentionBias = false,
            },
            Ffn = new FfnSurface
            {
                IntermediateSize = f.DenseWidth,
                Activation = Activation.ClampedReluSquared,
                ActivationClamp = f.Clamp,
                FfnType = FfnType.Dense,
                Moe = f.Blocks.Any(b => b.Ffn == 'E')
                    ? new MoeSurface
                    {
                        Experts = f.Experts,
                        TopK = f.TopK,
                        ExpertIntermediateSize = f.ExpertWidth,
                        RoutingPolicy = ExpertRoutingPolicy.SigmoidNormalisedOverSelected,
                        SelectionBias = true,
                        RouteScale = f.RouteScale,
                        LatentSize = f.ExpertLatent,
                        ExpertFormat = "as_stored",
                    }
                    : null,
            },
            Norm = new NormSurface { Pre = norm, Post = norm, FinalNorm = norm, Placement = NormPlacement.PreOnly, FinalNormWeight = "weight" },
            Head = new HeadSurface { VocabSize = f.Vocab, HeadReusesEmbedding = false, EmbeddingWeight = "weight" },
            LinearAttention = f.Blocks.Any(b => !b.Softmax) ? linear : null,
            StreamResidual = new StreamResidualSurface
            {
                Streams = f.Streams,
                MaxForget = f.MaxForget,
                MixerOnlyLayers = mixerOnly.Count > 0 ? mixerOnly : null,
            },
            TokenIndexer = f.Blocks.Any(b => b.Softmax)
                ? new TokenIndexerSurface { Heads = f.IndexHeads, HeadDim = f.IndexHeadDim, TopK = f.IndexTopK, Eps = f.IndexNormEps }
                : null,
            Roles = new LayerRoleMap { Roles = new Dictionary<string, string>(StringComparer.Ordinal) },
            Provenance = new Dictionary<string, string>
            {
                ["attention.score_scale"] = "the reference loader: softmax scores scaled by head_dim^-0.5, no rotation (nope)",
                ["linear_attention.gate_before_norm"] = "the reference loader: the output norm gates first (norm_before_gate false)",
                ["stream_residual"] = "params.json residual.wide_residual; streams start as the embedding repeated",
            },
        };
    }

    public static EncodeReport Encode(string modelDir, string containerOut, string modelName, ArchMapper.EncodeOptions? options)
    {
        options ??= new ArchMapper.EncodeOptions();
        string paramsPath = Path.Combine(modelDir, ParamsFile);
        var f = ReadFacts(paramsPath);
        using var inv = HfInventory.Open(modelDir);

        var used = new HashSet<string>(StringComparer.Ordinal);
        TensorInfo Info(string name)
        {
            if (!inv.TryGet(name, out var info))
            {
                throw new ModelConfigException($"checkpoint has no '{name}', which params.json implies");
            }
            used.Add(name);
            return info;
        }
        bool Has(string name) => inv.TryGet(name, out _);

        // A tensor as stored, or rounded as the reference loader rounds it when it has block scales.
        Part Plain(string name, params long[] shape)
        {
            var info = Info(name);
            if (shape.Length > 0 && !info.Shape.SequenceEqual(shape))
            {
                throw new ModelConfigException($"'{name}' is [{string.Join(", ", info.Shape)}], params.json implies [{string.Join(", ", shape)}]");
            }
            string scaleName = name.EndsWith(".weight", StringComparison.Ordinal) ? name[..^".weight".Length] + ".qscale_weight" : string.Empty;
            if (scaleName.Length > 0 && Has(scaleName))
            {
                var scale = Info(scaleName);
                return Part.BlockRounded(inv, name, info, scaleName, scale);
            }
            return Part.Stored(inv, name, info);
        }
        NamedTensorData One(string target, string name, params long[] shape) => Part.Join(target, new[] { Plain(name, shape) }, null);

        var stack = new List<NamedTensorData>();
        int h = f.Hidden;
        int qDim = f.DeltaHeads * f.DeltaKeyDim, kDim = qDim * f.DeltaSteps, vDim = f.DeltaHeads * f.DeltaValueDim * f.DeltaSteps;
        int outDim = f.DeltaHeads * f.DeltaValueDim;
        var policies = new List<AttentionLayerPolicy>();
        for (int b = 0; b < f.Blocks.Count; b++)
        {
            var block = f.Blocks[b];
            string src = $"layers.{block.Mixer}.";
            string a = src + "attention.";
            void Site(string site, string from, string normName, bool writes)
            {
                stack.Add(One($"{b}.{site}.read_logit", from + "reader.read_logit", f.Streams));
                stack.Add(One($"{b}.{site}.norm.weight", normName, h));
                if (writes)
                {
                    stack.Add(One($"{b}.{site}.write_logit", from + "writer.write_logit", f.Streams));
                    stack.Add(One($"{b}.{site}.retention_logit", from + "writer.discount.retention_logit", f.Streams));
                }
            }
            Site("mixer_streams", src + "attention_connection.", src + "attention_norm.weight", writes: true);

            if (block.Softmax)
            {
                int q = f.Heads * f.HeadDim, kv = f.KvHeads * f.HeadDim;
                stack.Add(One($"{b}.attn.q.weight", a + "wq.weight", q, h));
                stack.Add(One($"{b}.attn.k.weight", a + "wk.weight", kv, h));
                stack.Add(One($"{b}.attn.v.weight", a + "wv.weight", kv, h));
                stack.Add(One($"{b}.attn.o.weight", a + "wo.weight", h, q));
                string ix = a + "indexer.";
                stack.Add(One($"{b}.attn.indexer.q.weight", ix + "wq_b.weight", f.IndexHeads * f.IndexHeadDim, h));
                stack.Add(One($"{b}.attn.indexer.q_in_norm.weight", ix + "q_input_norm.weight", h));
                stack.Add(One($"{b}.attn.indexer.q_in_norm.bias", ix + "q_input_norm.bias", h));
                stack.Add(One($"{b}.attn.indexer.k.weight", ix + "wk.weight", f.IndexHeadDim, h));
                stack.Add(One($"{b}.attn.indexer.k_norm.weight", ix + "k_norm.weight", f.IndexHeadDim));
                stack.Add(One($"{b}.attn.indexer.k_norm.bias", ix + "k_norm.bias", f.IndexHeadDim));
                stack.Add(One($"{b}.attn.indexer.head_weights.weight", ix + "weights_proj.weight", f.IndexHeads, h));
            }
            else
            {
                // The generic linear-attention operator reads q, k and v as one projection and one convolution.
                stack.Add(Part.Join($"{b}.linear_attn.in_proj_qkv.weight",
                    new[] { Plain(a + "wq.weight", qDim, h), Plain(a + "wk.weight", kDim, h), Plain(a + "wv.weight", vDim, h) },
                    new long[] { qDim + kDim + vDim, h }));
                stack.Add(Part.Join($"{b}.linear_attn.conv1d.weight",
                    new[]
                    {
                        Plain(a + "q_conv1d.weight", qDim, f.ConvKernel), Plain(a + "k_conv1d.weight", kDim, f.ConvKernel),
                        Plain(a + "v_conv1d.weight", vDim, f.ConvKernel),
                    },
                    new long[] { qDim + kDim + vDim, f.ConvKernel }));
                stack.Add(One($"{b}.linear_attn.in_proj_z.weight", a + "wo_gate.weight", outDim, h));
                stack.Add(One($"{b}.linear_attn.in_proj_a.weight", a + "w_decay.weight", f.DeltaHeads, h));
                stack.Add(One($"{b}.linear_attn.in_proj_b.weight", a + "w_beta.weight", f.DeltaHeads * f.DeltaSteps, h));
                stack.Add(One($"{b}.linear_attn.A_log", a + "decay.A_log", f.DeltaHeads));
                stack.Add(One($"{b}.linear_attn.dt_bias", a + "decay.dt_bias", f.DeltaHeads));
                stack.Add(One($"{b}.linear_attn.norm.weight", a + "o_norm.weight", outDim));
                stack.Add(One($"{b}.linear_attn.out_proj.weight", a + "wo.weight", h, outDim));
            }
            policies.Add(new AttentionLayerPolicy
            {
                Operator = block.Softmax ? LayerOperators.Softmax : LayerOperators.LinearAttention,
                Span = AttentionSpan.Full,
                DeclaredSpan = block.Softmax ? $"full, the {f.IndexTopK} tokens its indexer keeps" : "recurrent state",
                Position = PositionPolicy.None,
                Geometry = block.Softmax ? new HeadGeometry { HeadDim = f.HeadDim, NumKvHeads = f.KvHeads } : null,
            });

            if (block.Ffn == '\0')
            {
                continue;
            }
            // A block's FFN is stored under its own sublayer index or, for the experts, under its mixer's.
            string own = $"layers.{block.FfnIndex}.";
            string ffn = Has(own + "ffn_norm.weight") ? own : src;
            Site("ffn_streams", ffn + "ffn_connection.", ffn + "ffn_norm.weight", writes: true);
            if (block.Ffn == '-')
            {
                stack.Add(One($"{b}.ffn.up.weight", ffn + "ffn.ffn.w1.weight", f.DenseWidth, h));
                stack.Add(One($"{b}.ffn.down.weight", ffn + "ffn.ffn.w2.weight", h, f.DenseWidth));
                continue;
            }
            stack.Add(One($"{b}.expert_streams.read_logit", ffn + "shortcut_moe_reader.read_logit", f.Streams));
            stack.Add(One($"{b}.expert_streams.norm.weight", ffn + "shortcut_moe_pre_norm.weight", h));
            stack.Add(One($"{b}.experts.router.weight", ffn + "gate.weight", f.Experts, h));
            stack.Add(One($"{b}.experts.router.selection_bias", ffn + "router_biases", f.Experts));
            stack.Add(One($"{b}.experts.latent_down.weight", ffn + "routed_expert_down_proj.weight", f.ExpertLatent, h));
            stack.Add(One($"{b}.experts.latent_norm.weight", ffn + "routed_expert_norm.weight", f.ExpertLatent));
            stack.Add(One($"{b}.experts.latent_up.weight", ffn + "routed_expert_up_proj.weight", h, f.ExpertLatent));
            int sharedWidth = checked((int)Info(ffn + "shared_experts.w1.weight").Shape[0]);
            stack.Add(One($"{b}.experts.shared.up.weight", ffn + "shared_experts.w1.weight", sharedWidth, h));
            stack.Add(One($"{b}.experts.shared.down.weight", ffn + "shared_experts.w2.weight", h, sharedWidth));
            stack.AddRange(StackExperts(inv, Info, Has, ffn, $"{b}.experts.up", "w1", f.Experts, f.ExpertWidth, f.ExpertLatent));
            stack.AddRange(StackExperts(inv, Info, Has, ffn, $"{b}.experts.down", "w2", f.Experts, f.ExpertLatent, f.ExpertWidth));
        }

        var embedding = new List<NamedTensorData> { One("weight", "tok_embeddings.weight", f.Vocab, h) };
        var head = new List<NamedTensorData> { One("weight", "output.weight", f.Vocab, h) };
        var final = new List<NamedTensorData>
        {
            One("weight", "norm.weight", h),
            One("streams.read_logit", "wide_residual_readout.read_logit", f.Streams),
        };

        // Whatever is left is either a part this import leaves out on request, or not modelled.
        static bool Vision(string n) => n.StartsWith("vision_encoder.", StringComparison.Ordinal) ||
            n.StartsWith("patch_merger.", StringComparison.Ordinal) || n.StartsWith("pre_mm_projector_norm.", StringComparison.Ordinal) ||
            n.StartsWith("vision_language_adapter.", StringComparison.Ordinal);
        static bool Drafter(string n) => n.StartsWith("mtp_", StringComparison.Ordinal);
        var left = inv.TensorNames.Where(n => !used.Contains(n)).ToList();
        var unmodelled = left.Where(n => !(Vision(n) && !options.IncludeVision) && !(Drafter(n) && !options.IncludeMtp)).ToList();
        if (unmodelled.Count > 0)
        {
            bool vision = unmodelled.Any(Vision), drafter = unmodelled.Any(Drafter);
            throw new ModelConfigException(
                $"checkpoint carries {unmodelled.Count} tensor(s) this import does not model" +
                (vision ? " (the vision tower: encode with --no-vision)" : string.Empty) +
                (drafter ? " (the multi-token-prediction drafter: encode with --no-mtp)" : string.Empty) + ": " +
                string.Join(", ", unmodelled.Take(4)) + (unmodelled.Count > 4 ? ", …" : string.Empty));
        }

        string encoding = embedding[0].Dtype.Label();
        LogicalObject Obj(string id, ObjectKind kind, string prefix) => new()
        {
            Id = id,
            Component = "target",
            Kind = kind,
            SourceBindings = new List<SourceBinding> { new() { Artifact = "consolidated.safetensors", TensorPrefix = prefix, Tensors = 0, Bytes = 0 } },
            Representations = new List<Representation> { new() { Encoding = encoding, Fidelity = Fidelity.Canonical } },
        };
        var graph = new SystemGraph
        {
            Schema = SystemGraph.CurrentSchema,
            Components = new List<Component>
            {
                new()
                {
                    Id = "target",
                    Role = ComponentRole.PrimaryText,
                    SourceArtifact = "consolidated.safetensors",
                    NumLayers = f.Blocks.Count,
                    HiddenSize = h,
                    Attention = policies,
                    Execution = DescribeSurface(f),
                },
            },
            Objects = new List<LogicalObject>
            {
                Obj("target.embedding", ObjectKind.Embedding, "tok_embeddings"),
                Obj("target.decoder_stack", ObjectKind.DecoderStack, "layers"),
                Obj("target.final_norm", ObjectKind.FinalNorm, "norm"),
                Obj("target.output_head", ObjectKind.OutputHead, "output"),
            },
            Edges = new List<HiddenStateEdge>(),
        };
        RepresentationSpec Rep(string id, List<NamedTensorData> tensors) => new() { ObjectId = id, Encoding = encoding, Tensors = tensors };
        var reps = new List<RepresentationSpec>
        {
            Rep("target.embedding", embedding), Rep("target.decoder_stack", stack), Rep("target.final_norm", final), Rep("target.output_head", head),
        };
        var result = ContainerEncoder.Encode(containerOut, new ContainerSpec
        {
            Model = modelName,
            Family = "hybrid_stream_stack",
            HiddenSize = h,
            NumLayers = f.Blocks.Count,
            SystemGraph = graph,
            Representations = reps,
        });

        // The checkpoint's own description rides along, as the source config of other imports does.
        File.Copy(paramsPath, Path.Combine(containerOut, ModelToContainer.SourceConfigFile), overwrite: true);
        var copied = new List<string> { ModelToContainer.SourceConfigFile };
        return new EncodeReport(modelName, containerOut, encoding, reps.Sum(r => r.Tensors.Sum(t => t.PayloadLength)),
            reps.Sum(r => r.Tensors.Count), TokenizerCopied: false, copied, result.Segments);
    }

    /// <summary>
    /// A layer's experts as one tensor per projection, [experts, rows, cols]: the
    /// checkpoint keeps one tensor per expert (<c>experts.E.w1.weight</c>). Packed
    /// MXFP4 (U8 [rows, cols/2] with a U8 E8M0 <c>weight_scale</c> [rows, cols/32])
    /// becomes FP4 at its logical shape with a <c>_scale</c> companion; plain
    /// experts stay as stored.
    /// </summary>
    private static IEnumerable<NamedTensorData> StackExperts(HfInventory inv, Func<string, TensorInfo> info, Func<string, bool> has,
        string prefix, string target, string projection, int experts, int rows, int cols)
    {
        string Name(int e) => $"{prefix}experts.{e}.{projection}.weight";
        var first = info(Name(0));
        bool packed = first.Dtype == Dtype.U8;
        var parts = new List<Part>(experts);
        var scales = new List<Part>(packed ? experts : 0);
        for (int e = 0; e < experts; e++)
        {
            var t = info(Name(e));
            long[] expected = packed ? new long[] { rows, cols / 2 } : new long[] { rows, cols };
            if (t.Dtype != first.Dtype || !t.Shape.SequenceEqual(expected))
            {
                throw new ModelConfigException(
                    $"'{Name(e)}' is {t.Dtype.Label()} [{string.Join(", ", t.Shape)}], expected {first.Dtype.Label()} [{string.Join(", ", expected)}]");
            }
            parts.Add(Part.Stored(inv, Name(e), t));
            if (packed)
            {
                var s = info(Name(e) + "_scale");
                if (s.Dtype is not (Dtype.U8 or Dtype.F8_E8M0) || cols % 32 != 0 || !s.Shape.SequenceEqual(new long[] { rows, cols / 32 }))
                {
                    throw new ModelConfigException(
                        $"'{Name(e)}_scale' is {s.Dtype.Label()} [{string.Join(", ", s.Shape)}]: packed MXFP4 has U8 exponents [{rows}, {cols / 32}]");
                }
                scales.Add(Part.Stored(inv, Name(e) + "_scale", s));
            }
            else if (has(Name(e) + "_scale"))
            {
                throw new ModelConfigException($"'{Name(e)}' is {t.Dtype.Label()} but carries a '_scale'");
            }
        }
        yield return Part.Join(target, parts, new long[] { experts, rows, cols }, packed ? Dtype.FP4 : null);
        if (packed)
        {
            yield return Part.Join(target + "_scale", scales, new long[] { experts, rows, cols / 32 }, Dtype.U8);
        }
    }

    /// <summary>A run of bytes of a tensor being written: a stored tensor, or one rounded on the way.</summary>
    private sealed class Part
    {
        public required Dtype Dtype { get; init; }
        public required long[] Shape { get; init; }
        public required long Length { get; init; }
        public required Func<long, int, byte[]> Read { get; init; }

        public static Part Stored(HfInventory inv, string name, TensorInfo info) => new()
        {
            Dtype = info.Dtype,
            Shape = info.Shape,
            Length = info.DataLength,
            Read = (offset, count) => inv.ReadBytes(name, offset, count),
        };

        /// <summary>
        /// The weight as the reference loader holds it: each block of 32 along a
        /// row divided by its scale, rounded to FP8 E4M3 (clamped to its range),
        /// and multiplied back. The result is exact in the stored type, so the
        /// tensor keeps it.
        /// </summary>
        public static Part BlockRounded(HfInventory inv, string name, TensorInfo info, string scaleName, TensorInfo scale)
        {
            const int Block = 32;
            if (info.Dtype is not (Dtype.BF16 or Dtype.F32) || info.Shape.Length != 2 || scale.Dtype != Dtype.F32 ||
                scale.Shape.Length != 2 || scale.Shape[0] != info.Shape[0] || scale.Shape[1] * Block != info.Shape[1])
            {
                throw new ModelConfigException(
                    $"'{name}' {info.Dtype.Label()} [{string.Join(", ", info.Shape)}] with '{scaleName}' {scale.Dtype.Label()} " +
                    $"[{string.Join(", ", scale.Shape)}]: block scales are F32, one per {Block} columns of a BF16 or F32 matrix");
            }
            int size = info.Dtype == Dtype.BF16 ? 2 : 4;
            long cols = info.Shape[1], blocksPerRow = scale.Shape[1];
            float[]? scales = null;
            return new Part
            {
                Dtype = info.Dtype,
                Shape = info.Shape,
                Length = info.DataLength,
                Read = (offset, count) =>
                {
                    scales ??= BitPattern.WidenToF32(Dtype.F32, inv.ReadBytes(scaleName));
                    long firstElement = offset / size, lastElement = (offset + count + size - 1) / size;
                    var raw = inv.ReadBytes(name, firstElement * size, checked((int)((lastElement - firstElement) * size)));
                    var values = BitPattern.WidenToF32(info.Dtype, raw);
                    for (int i = 0; i < values.Length; i++)
                    {
                        long element = firstElement + i;
                        float s = scales[(element / cols) * blocksPerRow + (element % cols) / Block];
                        if (s == 0f || float.IsNaN(s) || float.IsInfinity(s))
                        {
                            throw new ModelConfigException($"'{scaleName}' holds a scale of {s.ToString(CultureInfo.InvariantCulture)}");
                        }
                        float rounded = BitPattern.DecodeF8E4M3(BitPattern.EncodeF8E4M3(values[i] / s)) * s;
                        if (size == 2)
                        {
                            ushort bits = BitPattern.EncodeBf16(rounded);
                            raw[2 * i] = (byte)bits;
                            raw[2 * i + 1] = (byte)(bits >> 8);
                        }
                        else
                        {
                            BitConverter.TryWriteBytes(raw.AsSpan(4 * i, 4), rounded);
                        }
                    }
                    int skip = checked((int)(offset - firstElement * size));
                    return skip == 0 && raw.Length == count ? raw : raw.AsSpan(skip, count).ToArray();
                },
            };
        }

        /// <summary>The parts end to end as one tensor (one part: that tensor under a new name).</summary>
        public static NamedTensorData Join(string target, IReadOnlyList<Part> parts, long[]? shape, Dtype? dtype = null)
        {
            if (parts.Any(p => p.Dtype != parts[0].Dtype))
            {
                throw new ModelConfigException($"'{target}' would join tensors of different types ({string.Join(", ", parts.Select(p => p.Dtype.Label()).Distinct())})");
            }
            long total = parts.Sum(p => p.Length);
            var starts = new long[parts.Count];
            for (int i = 1; i < parts.Count; i++)
            {
                starts[i] = starts[i - 1] + parts[i - 1].Length;
            }
            return new NamedTensorData
            {
                Name = target,
                Dtype = dtype ?? parts[0].Dtype,
                Shape = shape ?? parts[0].Shape,
                SourceLength = total,
                Source = (offset, count) =>
                {
                    if (parts.Count == 1)
                    {
                        return parts[0].Read(offset, count);
                    }
                    var buffer = new byte[count];
                    int written = 0;
                    int p = Array.BinarySearch(starts, offset);
                    if (p < 0)
                    {
                        p = ~p - 1;
                    }
                    while (written < count)
                    {
                        long within = offset + written - starts[p];
                        int take = checked((int)Math.Min(count - written, parts[p].Length - within));
                        if (take > 0)
                        {
                            parts[p].Read(within, take).CopyTo(buffer, written);
                            written += take;
                        }
                        p++;
                    }
                    return buffer;
                },
            };
        }
    }

    // ── params.json readers ──────────────────────────────────────────────────

    private static ModelConfigException Missing(string key) => new($"params.json is missing '{key}'");

    private static ModelConfigException Unmodelled(string key, string what) =>
        new($"params.json: '{key}' asks for {what}, which this import does not model");

    private static JsonElement Obj(JsonElement e, string key) =>
        e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Object ? v : throw Missing(key);

    private static int Int(JsonElement e, string key) =>
        e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : throw Missing(key);

    private static double Num(JsonElement e, string key) =>
        e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : throw Missing(key);

    private static string? Str(JsonElement e, string key) =>
        e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static void Expect(JsonElement e, string key, bool value)
    {
        if (e.TryGetProperty(key, out var v) && v.ValueKind is JsonValueKind.True or JsonValueKind.False && v.GetBoolean() != value)
        {
            throw Unmodelled(key, v.GetBoolean() ? "true" : "false");
        }
    }

    private static void ExpectNull(JsonElement e, string key)
    {
        if (e.TryGetProperty(key, out var v) && v.ValueKind != JsonValueKind.Null)
        {
            throw Unmodelled(key, v.GetRawText());
        }
    }

    private static void ExpectText(JsonElement e, string key, string value)
    {
        if (Str(e, key) is { } found && found != value)
        {
            throw Unmodelled(key, $"'{found}'");
        }
    }
}
