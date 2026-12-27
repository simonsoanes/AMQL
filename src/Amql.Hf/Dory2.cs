using System.Text.Json;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Hf;

/// <summary>
/// NVIDIA Dory 2.0 (<c>model_type: dory2</c>): one residual sublayer per entry
/// of <c>layer_types</c> (a gated delta product mixer, grouped-query attention
/// without positions, or a squared-ReLU MLP), split into an input block, a
/// recurrent block run <c>n_recurrent_loops</c> times on a carried state, and an
/// output block; every recurrent and output sublayer is conditioned on the
/// loop's progress and budget. This is its config adapter: it reads the
/// checkpoint's keys and names and describes the stack with the generic
/// surfaces (single-branch layers, delta steps, a state loop) and a role map of
/// its tensors. Nothing outside this file knows the model.
/// <para>The arithmetic described is that of the reference implementation
/// (the vLLM model <c>dory2.py</c> the model card names); transformers has no
/// such model.</para>
/// </summary>
public static class Dory2
{
    public const string ModelType = "dory2";

    public static bool Describes(string configPath)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(configPath));
        return doc.RootElement.ValueKind == JsonValueKind.Object &&
               doc.RootElement.TryGetProperty("model_type", out var t) && t.ValueKind == JsonValueKind.String &&
               t.GetString() == ModelType;
    }

    public static Dory2Facts ReadFacts(string configPath)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(configPath));
        var c = doc.RootElement;
        int layers = Int(c, "num_hidden_layers", 52);
        List<string> types;
        if (c.TryGetProperty("layer_types", out var lt) && lt.ValueKind == JsonValueKind.Array)
        {
            types = lt.EnumerateArray().Select(e => e.GetString() ?? string.Empty).ToList();
        }
        else
        {
            // The config class's default pattern.
            types = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-"
                .Select(ch => ch == 'M' ? "linear_attention" : ch == '*' ? "full_attention" : "mlp").ToList();
        }
        if (types.Count != layers || types.Any(t => t is not ("linear_attention" or "full_attention" or "mlp")))
        {
            throw new ModelConfigException($"Dory 2 layer_types must list {layers} entries of linear_attention, full_attention or mlp");
        }
        var facts = new Dory2Facts
        {
            VocabSize = Int(c, "vocab_size", 131072),
            Hidden = Int(c, "hidden_size", 3072),
            LayerTypes = types,
            InputLayers = Int(c, "n_input_layers", 14),
            RecurrentLayers = Int(c, "n_recurrent_layers", 24),
            OutputLayers = Int(c, "n_output_layers", 14),
            Loops = Int(c, "n_recurrent_loops", 4),
            Heads = Int(c, "num_attention_heads", 24),
            KvHeads = Int(c, "num_key_value_heads", 8),
            HeadDim = Int(c, "head_dim", 128),
            Intermediate = Int(c, "intermediate_size", 12288),
            ValueHeads = Int(c, "linear_num_value_heads", 96),
            ValueDim = Int(c, "linear_value_head_dim", 32),
            KeyHeads = Int(c, "linear_num_key_heads", 8),
            KeyDim = Int(c, "linear_key_head_dim", 64),
            ConvKernel = Int(c, "linear_conv_kernel_dim", 4),
            Steps = Int(c, "linear_num_householder", 3),
            ConditionWidth = Int(c, "loop_conditioning_hidden_size", 256),
            ConditionMaxLoops = Int(c, "loop_conditioning_max_loops", 4),
            AdapterRank = Int(c, "loop_adapter_rank", 256),
            InputMixing = !c.TryGetProperty("loop_input_mixing", out var im) || im.ValueKind != JsonValueKind.False,
            Eps = c.TryGetProperty("rms_norm_eps", out var eps) && eps.ValueKind == JsonValueKind.Number ? eps.GetDouble() : 1e-5,
            Context = c.TryGetProperty("max_position_embeddings", out var mp) && mp.ValueKind == JsonValueKind.Number ? mp.GetInt64() : 0,
        };
        string act = c.TryGetProperty("hidden_act", out var ha) && ha.ValueKind == JsonValueKind.String ? ha.GetString()! : "relu2";
        if (act != "relu2")
        {
            throw new ModelConfigException($"Dory 2 hidden_act '{act}': the reference accepts relu2 only");
        }
        if (c.TryGetProperty("tie_word_embeddings", out var tie) && tie.ValueKind == JsonValueKind.True)
        {
            throw new ModelConfigException("Dory 2 with tied embeddings is not described by this adapter");
        }
        string kvMode = c.TryGetProperty("recurrent_kv_cache_mode", out var km) && km.ValueKind == JsonValueKind.String ? km.GetString()! : "per_loop";
        if (kvMode != "per_loop")
        {
            throw new ModelConfigException(
                $"Dory 2 recurrent_kv_cache_mode '{kvMode}': only per_loop (each loop its own keys and values, the exact form) is described");
        }
        if (facts.InputLayers < 1 || facts.RecurrentLayers < 1 || facts.OutputLayers < 0 || facts.Loops < 1 ||
            facts.InputLayers + facts.RecurrentLayers + facts.OutputLayers != layers)
        {
            throw new ModelConfigException(
                $"Dory 2 blocks of {facts.InputLayers} + {facts.RecurrentLayers} + {facts.OutputLayers} layers over {layers} (the input block needs at least one layer here)");
        }
        if (facts.Heads % facts.KvHeads != 0 || facts.ValueHeads % facts.KeyHeads != 0 || facts.ConditionWidth % 2 != 0)
        {
            throw new ModelConfigException("Dory 2 head counts do not divide, or the conditioning width is odd");
        }
        return facts;
    }

    /// <summary>The stack in the surfaces the planner reads.</summary>
    public static ExecutionSurface DescribeSurface(Dory2Facts f)
    {
        var norm = new NormSpec { Kind = NormType.RmsNorm, Eps = f.Eps, WeightOffset = 0f };
        int loopEnd = f.InputLayers + f.RecurrentLayers;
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
                IntermediateSize = f.Intermediate,
                Activation = Activation.ReluSquared,
                FfnType = FfnType.Dense,
            },
            Norm = new NormSurface
            {
                Pre = norm, Post = norm, FinalNorm = norm, Placement = NormPlacement.PreOnly, FinalNormWeight = "norm_f.weight",
            },
            Head = new HeadSurface
            {
                VocabSize = f.VocabSize,
                HeadReusesEmbedding = false,
                EmbeddingWeight = "embed_tokens.weight",
            },
            BranchLayers = true,
            DeltaSteps = new DeltaStepsSurface
            {
                Steps = f.Steps,
                KeyGroups = f.KeyHeads,
                KeyDim = f.KeyDim,
                ValueHeads = f.ValueHeads,
                ValueDim = f.ValueDim,
                ConvKernel = f.ConvKernel,
                NormGroup = f.ValueHeads * f.ValueDim / f.KeyHeads,
                NormEps = f.Eps,
            },
            StateLoop = new StateLoopSurface
            {
                Start = f.InputLayers,
                End = loopEnd,
                Passes = f.Loops,
                MaxPasses = Math.Max(f.Loops, f.ConditionMaxLoops),
                Object = "target.final_norm",
                Width = f.ConditionWidth,
                BudgetPasses = f.ConditionMaxLoops,
                ConditionerIn = "loop_conditioner.mlp.0",
                ConditionerOut = "loop_conditioner.mlp.2",
                EntryNorm = "loop_seam.entry_norm.weight",
                EntryNormEps = f.Eps,
                EntryScale = "loop_seam.entry_gamma",
                EntryShift = "loop_seam.entry_beta",
                EntryInputMix = f.InputMixing ? "loop_seam.input_mix" : null,
                ExitGate = "loop_seam.exit_gate",
                Update = "state_update.proj",
                UpdateGain = "state_update.base_alpha_raw",
                AdapterRank = f.AdapterRank,
            },
            Roles = Roles(),
            Provenance = new Dictionary<string, string>
            {
                ["delta_steps.norm_group"] = "vLLM dory2: the gated group norm runs over value_dim / linear_num_key_heads channels",
                ["state_loop.max_passes"] = "the larger of n_recurrent_loops and loop_conditioning_max_loops; the budget feature saturates at the latter",
                ["attention.position"] = "vLLM dory2: full attention has no positional embedding",
            },
        };
    }

    /// <summary>This checkpoint's layer tensors by role (layer-relative names).
    /// A layer is one of three kinds, so a name such as <c>mixer.q_proj.weight</c>
    /// plays the role its layer's operator reads.</summary>
    public static LayerRoleMap Roles()
    {
        var roles = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            [$"{TensorRoles.AttnIn}.weight"] = "norm.weight",
            [$"{TensorRoles.FfnIn}.weight"] = "norm.weight",
            [$"{TensorRoles.Q}.weight"] = "mixer.q_proj.weight",
            [$"{TensorRoles.K}.weight"] = "mixer.k_proj.weight",
            [$"{TensorRoles.V}.weight"] = "mixer.v_proj.weight",
            [$"{TensorRoles.O}.weight"] = "mixer.o_proj.weight",
            [$"{TensorRoles.Up}.weight"] = "mixer.up_proj.weight",
            [$"{TensorRoles.Down}.weight"] = "mixer.down_proj.weight",
            [$"{BranchRoles.DeltaGate}.weight"] = "mixer.z_proj.weight",
            [$"{BranchRoles.DeltaValue}.weight"] = "mixer.v_proj.weight",
            [$"{BranchRoles.DeltaKey}.weight"] = "mixer.k_proj.weight",
            [$"{BranchRoles.DeltaQuery}.weight"] = "mixer.q_proj.weight",
            [$"{BranchRoles.DeltaStrength}.weight"] = "mixer.b_proj.weight",
            [$"{BranchRoles.DeltaDecay}.weight"] = "mixer.a_proj.weight",
            [$"{BranchRoles.DeltaConv}.weight"] = "mixer.conv1d.weight",
            [$"{BranchRoles.DeltaDecayRate}.weight"] = "mixer.A_log",
            [$"{BranchRoles.DeltaDecayBias}.weight"] = "mixer.dt_bias",
            [$"{BranchRoles.DeltaOutNorm}.weight"] = "mixer.norm.weight",
            [$"{BranchRoles.DeltaOut}.weight"] = "mixer.out_proj.weight",
            [$"{BranchRoles.PassAdapterDown}.weight"] = "loop_conditioning.down_proj.weight",
            [$"{BranchRoles.PassAdapterUp}.weight"] = "loop_conditioning.up_proj.weight",
        };
        foreach (var (role, stem) in new[]
                 {
                     (BranchRoles.PassScale, "gamma_head"), (BranchRoles.PassShift, "beta_head"),
                     (BranchRoles.PassGate, "gate_head"), (BranchRoles.PassAdapterGate, "adapter_gate"),
                 })
        {
            roles[$"{role}.weight"] = $"loop_conditioning.{stem}.weight";
            roles[$"{role}.bias"] = $"loop_conditioning.{stem}.bias";
        }
        return new LayerRoleMap { Roles = roles };
    }

    private static int Int(JsonElement e, string key, int fallback) =>
        e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : fallback;
}

/// <summary>What the Dory 2 config says (defaults are the config class's own).</summary>
public sealed class Dory2Facts
{
    public int VocabSize { get; init; }
    public int Hidden { get; init; }
    public List<string> LayerTypes { get; init; } = new();
    public int InputLayers { get; init; }
    public int RecurrentLayers { get; init; }
    public int OutputLayers { get; init; }
    public int Loops { get; init; }
    public int Heads { get; init; }
    public int KvHeads { get; init; }
    public int HeadDim { get; init; }
    public int Intermediate { get; init; }
    public int ValueHeads { get; init; }
    public int ValueDim { get; init; }
    public int KeyHeads { get; init; }
    public int KeyDim { get; init; }
    public int ConvKernel { get; init; }
    public int Steps { get; init; }
    public int ConditionWidth { get; init; }
    public int ConditionMaxLoops { get; init; }
    public int AdapterRank { get; init; }
    public bool InputMixing { get; init; }
    public double Eps { get; init; }
    public long Context { get; init; }
}

public static partial class ArchMapper
{
    /// <summary>Dory 2: four objects under the checkpoint's own names, so export
    /// writes them back as they were. The loop's own tensors (conditioner, seam,
    /// state update) travel with the final norm: they belong to the stack, not to
    /// a layer.</summary>
    public static ContainerSpec MapDory2(string modelId, string configPath, HfInventory inventory, EncodeOptions options)
    {
        var f = Dory2.ReadFacts(configPath);
        const string p = "model.";
        var unmodelled = inventory.TensorNames
            .Where(n => !n.StartsWith(p, StringComparison.Ordinal) && !n.StartsWith("lm_head.", StringComparison.Ordinal))
            .ToList();
        if (unmodelled.Count > 0)
        {
            throw new ModelConfigException(
                $"Dory 2 checkpoint carries {unmodelled.Count} tensor(s) this build does not model: " +
                string.Join(", ", unmodelled.Take(4)) + (unmodelled.Count > 4 ? ", …" : string.Empty));
        }
        string encoding = EncodingFor(inventory, p + "embed_tokens.weight")
            ?? throw new ModelConfigException($"Dory 2 checkpoint has no '{p}embed_tokens.weight'");

        var embedding = new List<NamedTensorData>();
        var mixing = new List<NamedTensorData>();
        var head = new List<NamedTensorData>();
        foreach (string name in inventory.TensorNames)
        {
            if (name.StartsWith("lm_head.", StringComparison.Ordinal))
            {
                head.Add(ToTensorData(inventory, name, name["lm_head.".Length..]));
                continue;
            }
            string rel = name[p.Length..];
            if (rel.StartsWith("layers.", StringComparison.Ordinal))
            {
                continue;
            }
            (rel.StartsWith("embed_tokens.", StringComparison.Ordinal) ? embedding : mixing).Add(ToTensorData(inventory, name, rel));
        }
        var stack = BindUnder(inventory, p + "layers.");
        if (head.Count == 0 || !inventory.TryGet(p + "norm_f.weight", out _))
        {
            throw new ModelConfigException("Dory 2 checkpoint has no 'lm_head.weight' or no 'model.norm_f.weight'");
        }
        if (inventory.Get(p + "embed_tokens.weight").Shape[0] != f.VocabSize)
        {
            throw new ModelConfigException($"Dory 2 embedding rows differ from vocab_size {f.VocabSize}");
        }
        int layers = f.LayerTypes.Count;
        for (int l = 0; l < layers; l++)
        {
            string witness = f.LayerTypes[l] switch
            {
                "linear_attention" => "mixer.z_proj.weight",
                "full_attention" => "mixer.o_proj.weight",
                _ => "mixer.up_proj.weight",
            };
            if (!inventory.TryGet($"{p}layers.{l}.{witness}", out _))
            {
                throw new ModelConfigException($"layer {l}: layer_types says {f.LayerTypes[l]}, but the checkpoint has no {witness} there");
            }
            bool conditioned = inventory.TryGet($"{p}layers.{l}.loop_conditioning.gamma_head.weight", out _);
            if (conditioned != (l >= f.InputLayers))
            {
                throw new ModelConfigException($"layer {l}: loop conditioning {(conditioned ? "inside" : "missing after")} the input block");
            }
        }

        var policies = f.LayerTypes.Select(type => type switch
        {
            "full_attention" => new AttentionLayerPolicy
            {
                Operator = LayerOperators.Softmax,
                Span = AttentionSpan.Full,
                DeclaredSpan = "full, no positional embedding",
                Position = PositionPolicy.None,
                Geometry = new HeadGeometry { HeadDim = f.HeadDim, NumKvHeads = f.KvHeads },
            },
            "linear_attention" => new AttentionLayerPolicy
            {
                Operator = LayerOperators.DeltaSteps,
                DeclaredSpan = "recurrent state",
                Position = PositionPolicy.None,
            },
            _ => new AttentionLayerPolicy
            {
                Operator = LayerOperators.None,
                DeclaredSpan = "no mixer",
                Position = PositionPolicy.None,
            },
        }).ToList();

        LogicalObject Obj(string id, ObjectKind kind, string prefix) => new()
        {
            Id = id,
            Component = "target",
            Kind = kind,
            SourceBindings = new List<SourceBinding> { new() { Artifact = "model.safetensors", TensorPrefix = prefix, Tensors = 0, Bytes = 0 } },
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
                    SourceArtifact = "model.safetensors",
                    NumLayers = layers,
                    HiddenSize = f.Hidden,
                    Attention = policies,
                    Execution = Dory2.DescribeSurface(f),
                },
            },
            Objects = new List<LogicalObject>
            {
                Obj("target.embedding", ObjectKind.Embedding, "model"),
                Obj("target.decoder_stack", ObjectKind.DecoderStack, "model.layers"),
                Obj("target.final_norm", ObjectKind.FinalNorm, "model"),
                Obj("target.output_head", ObjectKind.OutputHead, "lm_head"),
            },
            Edges = new List<HiddenStateEdge>(),
        };
        return new ContainerSpec
        {
            Model = modelId,
            Family = Dory2.ModelType,
            HiddenSize = f.Hidden,
            NumLayers = layers,
            SystemGraph = graph,
            Representations = new List<RepresentationSpec>
            {
                Rep("target.embedding", encoding, embedding),
                Rep("target.decoder_stack", encoding, stack),
                Rep("target.final_norm", encoding, mixing),
                Rep("target.output_head", encoding, head),
            },
        };
    }
}
