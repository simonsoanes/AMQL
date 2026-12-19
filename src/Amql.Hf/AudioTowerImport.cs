using System.Text.Json;
using System.Text.RegularExpressions;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Hf;

/// <summary>
/// Import of an audio encoder whose output takes the place of placeholder tokens in the text
/// model's prompt. Its structure is read from its tensors (which convolutions, which layer
/// projections and norms, which projector) and its config (widths, heads, window sizes), with
/// what neither states taken from the conventions table under the encoder's own model_type.
/// The result is a program of generic steps in the perception component, which the CPU and
/// CUDA executors run as written.
/// </summary>
public static class AudioTowerImport
{
    public const string Component = "audio", Tower = "audio.perception_tower";

    /// <summary>The prefix the audio encoder's tensors live under: the one holding layers whose name says audio.</summary>
    public static string? TowerPrefix(HfInventory inventory, string textPrefix)
    {
        var stacks = inventory.TensorNames
            .Select(n => Regex.Match(n, @"^(.+?)\.layers\.\d+\."))
            .Where(m => m.Success && m.Groups[1].Value != textPrefix && m.Groups[1].Value.Contains("audio", StringComparison.Ordinal))
            .Select(m => m.Groups[1].Value)
            .Distinct()
            .ToList();
        return stacks.Count switch
        {
            0 => null,
            1 => stacks[0],
            _ => throw new ModelConfigException($"the checkpoint has {stacks.Count} audio stacks ({string.Join(", ", stacks)}); one is imported"),
        };
    }

    public static void Add(TextArchitectureFacts facts, HfInventory inventory, string textPrefix, string encoding,
        JsonElement? preprocessor, List<LogicalObject> objects, List<Component> components, List<RepresentationSpec> reps,
        Func<string, List<NamedTensorData>> bindUnder)
    {
        if (facts.WrapperConfig is not { ValueKind: JsonValueKind.Object } wrapper ||
            !wrapper.TryGetProperty("audio_config", out var audio) || audio.ValueKind != JsonValueKind.Object)
        {
            return;
        }
        string prefix = TowerPrefix(inventory, textPrefix)
            ?? throw new ModelConfigException("the config has an audio_config but the checkpoint has no audio encoder's layers");
        string modelType = Str(audio, "model_type") ?? throw new ModelConfigException("audio_config states no model_type");
        var conventions = FamilyConventions.For(modelType).AudioTower
            ?? throw new ModelConfigException(
                $"the audio encoder '{modelType}' has no audio_tower entry in the conventions table: its chunking, convolution " +
                "strides and positions are stated nowhere in the checkpoint, so this build refuses to guess them");
        var tensors = bindUnder(prefix + ".");
        var names = tensors.ToDictionary(t => t.Name, t => t.Shape, StringComparer.Ordinal);
        var program = BuildProgram(audio, conventions, names, facts.HiddenSize, out int layers);
        var frontEnd = FrontEnd(conventions, preprocessor, audio);

        int Token(string key) => wrapper.TryGetProperty(key, out var t) && t.ValueKind == JsonValueKind.Number
            ? t.GetInt32()
            : -1;
        int placeholder = Token("audio_token_id");
        if (placeholder < 0)
        {
            throw new ModelConfigException("the config states no audio_token_id: the prompt has nothing to put the audio in place of");
        }
        objects.Add(new LogicalObject
        {
            Id = Tower,
            Component = Component,
            Kind = ObjectKind.PerceptionTower,
            SourceBindings = new List<SourceBinding>
            {
                new() { Artifact = prefix, TensorPrefix = prefix, Tensors = tensors.Count, Bytes = inventory.BytesUnder(prefix + ".") },
            },
            Representations = new List<Representation> { new() { Encoding = encoding, Fidelity = Fidelity.Canonical } },
        });
        components.Add(new Component
        {
            Id = Component,
            Role = ComponentRole.Perception,
            SourceArtifact = prefix,
            NumLayers = layers,
            HiddenSize = Int(audio, "d_model") ?? Int(audio, "hidden_size") ?? 0,
            Perception = JsonSerializer.SerializeToElement(new
            {
                modality = "audio",
                transform = new { kind = "encoder" },
                front_end = frontEnd.ToJson(),
                program = program.ToJson(),
                placeholder = new { token = placeholder, begin = Token("audio_start_token_id"), end = Token("audio_end_token_id") },
                conventions = modelType,
                transcription = conventions.TryGetProperty("transcription", out var t) ? t.Clone() : (JsonElement?)null,
            }, ViJson.Options),
        });
        reps.Add(new RepresentationSpec { ObjectId = Tower, Encoding = encoding, Tensors = tensors });
    }

    /// <summary>The front end: sizes from the preprocessor config, the rule from the conventions.</summary>
    public static LogMelSpec FrontEnd(JsonElement conventions, JsonElement? preprocessor, JsonElement audio)
    {
        var node = System.Text.Json.Nodes.JsonNode.Parse(conventions.GetProperty("front_end").GetRawText())!.AsObject();
        if (preprocessor is { ValueKind: JsonValueKind.Object } p)
        {
            void From(string key, string to)
            {
                if (p.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number)
                {
                    node[to] = v.GetDouble() % 1 == 0 ? v.GetInt64() : v.GetDouble();
                }
            }
            From("sampling_rate", "sample_rate");
            From("feature_size", "mel_bins");
            From("hop_length", "hop");
            From("n_fft", "fft_size");
            From("n_fft", "window_length");
            From("n_samples", "pad_to_samples");
        }
        if (node["mel_bins"] is null && Int(audio, "num_mel_bins") is int bins)
        {
            node["mel_bins"] = bins;
        }
        node["frame_multiple"] = ChunkFrames(conventions, audio);
        LogMelSpec spec;
        try
        {
            spec = node.Deserialize<LogMelSpec>(ViJson.Options)!;
        }
        catch (JsonException e)
        {
            throw new ModelConfigException($"the audio front end is not fully stated (preprocessor config and conventions): {e.Message}", e);
        }
        if (Int(audio, "num_mel_bins") is int declared && declared != spec.MelBins)
        {
            throw new ModelConfigException($"the preprocessor makes {spec.MelBins} mel bins and the encoder takes {declared}");
        }
        try
        {
            spec.Check();
        }
        catch (ContainerException e)
        {
            throw new ModelConfigException(e.Message, e);
        }
        return spec;
    }

    private static int ChunkFrames(JsonElement conventions, JsonElement audio)
    {
        var rule = conventions.GetProperty("chunk_frames");
        string key = rule.GetProperty("config_key").GetString()!;
        return (Int(audio, key) ?? throw new ModelConfigException($"audio_config states no '{key}'")) * rule.GetProperty("times").GetInt32();
    }

    private static string Activation(string? configured) => configured switch
    {
        "gelu" => "gelu_erf",
        "gelu_new" or "gelu_pytorch_tanh" or "gelu_fast" => "gelu_tanh",
        "silu" or "swish" => "silu",
        "relu" => "relu",
        _ => throw new ModelConfigException($"the audio encoder's activation '{configured}' is not one this build runs"),
    };

    /// <summary>The program, from the tower's tensors (names relative to its prefix, with shapes).</summary>
    public static TowerProgram BuildProgram(JsonElement audio, JsonElement conventions, IReadOnlyDictionary<string, long[]> names,
        int textHidden, out int layerCount)
    {
        int width = Int(audio, "d_model") ?? Int(audio, "hidden_size") ?? throw new ModelConfigException("audio_config states no d_model");
        int heads = Int(audio, "encoder_attention_heads") ?? Int(audio, "num_attention_heads")
            ?? throw new ModelConfigException("audio_config states no attention heads");
        string act = Activation(Str(audio, "activation_function") ?? Str(audio, "hidden_act"));
        var conv = conventions.GetProperty("conv");
        int stride = conv.GetProperty("stride").GetInt32(), padding = conv.GetProperty("padding").GetInt32();
        string convAct = conv.GetProperty("activation").GetString()!;
        int chunk = ChunkFrames(conventions, audio);
        double eps = conventions.TryGetProperty("layer_norm_eps", out var e) ? e.GetDouble() : 1e-5;

        bool InLayers(string n) => n.StartsWith("layers.", StringComparison.Ordinal);
        string Stem(string n) => n[..n.LastIndexOf('.')];
        var outside = names.Where(kv => !InLayers(kv.Key) && kv.Key.EndsWith(".weight", StringComparison.Ordinal))
            .OrderBy(kv => kv.Key, StringComparer.Ordinal).ToList();

        // ── convolutions, in name order, each taking the channels the one before gives ──
        var steps = new List<TowerStep> { new() { Op = TowerStep.Ops.ChunkFrames, Size = chunk } };
        var convs = outside.Where(kv => kv.Value.Length == 4).ToList();
        if (convs.Count == 0)
        {
            throw new ModelConfigException("the audio encoder has no convolutions before its layers; this build has no other front for one");
        }
        int channels = 1, height = Int(audio, "num_mel_bins") ?? throw new ModelConfigException("audio_config states no num_mel_bins");
        int rowsPerChunk = chunk;
        foreach (var (name, shape) in convs)
        {
            if (shape[1] != channels)
            {
                throw new ModelConfigException($"the audio encoder's '{name}' takes {shape[1]} channels where {channels} arrive");
            }
            steps.Add(new TowerStep { Op = TowerStep.Ops.Conv2d, Tensor = Stem(name), Stride = stride, Padding = padding, Activation = convAct });
            channels = (int)shape[0];
            height = TowerProgram.Convolved(height, (int)shape[2], stride, padding);
            rowsPerChunk = TowerProgram.Convolved(rowsPerChunk, (int)shape[3], stride, padding);
        }
        steps.Add(new TowerStep { Op = TowerStep.Ops.FlattenChunks });

        // ── the projection of the flattened convolutions into the layers' width ──
        var linears = outside.Where(kv => kv.Value.Length == 2).ToList();
        var entry = linears.Where(kv => kv.Value[1] == (long)channels * height && kv.Value[0] == width).ToList();
        if (entry.Count != 1)
        {
            throw new ModelConfigException($"the audio encoder has {entry.Count} projections from {channels}×{height} to {width}; one was expected");
        }
        steps.Add(new TowerStep { Op = TowerStep.Ops.Linear, Tensor = Stem(entry[0].Key) });
        linears.Remove(entry[0]);
        var positions = conventions.GetProperty("positions");
        if (positions.GetProperty("restart").GetString() != "chunk")
        {
            throw new ModelConfigException("the audio encoder's positions are counted in a way this build does not run");
        }
        steps.Add(new TowerStep
        {
            Op = TowerStep.Ops.Positions, Kind = positions.GetProperty("kind").GetString(), MaxTimescale = positions.GetProperty("max_timescale").GetDouble(),
        });
        steps.Add(new TowerStep { Op = TowerStep.Ops.KeepHeard });

        // ── the layers ──
        var layerNames = names.Keys.Where(InLayers).Select(n => n["layers.".Length..]).ToList();
        layerCount = layerNames.Select(n => int.Parse(n[..n.IndexOf('.')], System.Globalization.CultureInfo.InvariantCulture)).Distinct().Count();
        LayerRoleMap roles;
        try
        {
            roles = TensorRoles.Judge(layerNames);
        }
        catch (ContainerException ex)
        {
            throw new ModelConfigException("the audio encoder's layers: " + ex.Message, ex);
        }
        string Need(string role) => roles.Name(role) is { } n ? "layers.{i}." + n[..n.LastIndexOf('.')]
            : throw new ModelConfigException($"the audio encoder's layers have no {role} this build recognises");
        if (roles.Name(TensorRoles.Gate) is not null || roles.Name(TensorRoles.AttnOut) is not null || roles.Name(TensorRoles.FfnOut) is not null)
        {
            throw new ModelConfigException("the audio encoder's layers are not pre-norm with a plain feed-forward, the one shape this build imports");
        }
        int window = 0;
        if (conventions.TryGetProperty("window_frames", out var wf))
        {
            string key = wf.GetProperty("config_key").GetString()!;
            int frames = Int(audio, key) ?? throw new ModelConfigException($"audio_config states no '{key}'");
            window = frames / chunk * rowsPerChunk;
        }
        steps.Add(new TowerStep
        {
            Op = TowerStep.Ops.Repeat, Count = layerCount, Steps =
            [
                new() { Op = TowerStep.Ops.Save, Name = "residual" },
                new() { Op = TowerStep.Ops.LayerNorm, Tensor = Need(TensorRoles.AttnIn), Eps = eps },
                new()
                {
                    Op = TowerStep.Ops.Attention, Q = Need(TensorRoles.Q), K = Need(TensorRoles.K), V = Need(TensorRoles.V), O = Need(TensorRoles.O),
                    Heads = heads, Window = window,
                },
                new() { Op = TowerStep.Ops.Add, Name = "residual" },
                new() { Op = TowerStep.Ops.Save, Name = "residual" },
                new() { Op = TowerStep.Ops.LayerNorm, Tensor = Need(TensorRoles.FfnIn), Eps = eps },
                new() { Op = TowerStep.Ops.Linear, Tensor = Need(TensorRoles.Up), Activation = act },
                new() { Op = TowerStep.Ops.Linear, Tensor = Need(TensorRoles.Down) },
                new() { Op = TowerStep.Ops.Add, Name = "residual" },
            ],
        });

        // ── the norm after the layers, then the projector to the text model's width ──
        var norms = outside.Where(kv => kv.Value.Length == 1 && kv.Value[0] == width &&
                                        !convs.Any(c => Stem(c.Key) == Stem(kv.Key))).ToList();
        if (norms.Count > 1)
        {
            throw new ModelConfigException($"the audio encoder has {norms.Count} norms after its layers; one was expected");
        }
        if (norms.Count == 1)
        {
            steps.Add(new TowerStep { Op = TowerStep.Ops.LayerNorm, Tensor = Stem(norms[0].Key), Eps = eps });
        }
        int at = width;
        while (linears.Count > 0)
        {
            var next = linears.Where(kv => kv.Value[1] == at).ToList();
            if (next.Count == 0)
            {
                throw new ModelConfigException($"the audio encoder's '{linears[0].Key}' does not follow from a width of {at}");
            }
            var (name, shape) = next[0];
            linears.Remove(next[0]);
            at = (int)shape[0];
            steps.Add(new TowerStep { Op = TowerStep.Ops.Linear, Tensor = Stem(name), Activation = linears.Count > 0 ? act : null });
        }
        if (at != textHidden)
        {
            throw new ModelConfigException($"the audio encoder puts out {at} wide; the text model takes {textHidden}");
        }
        var program = new TowerProgram { Steps = steps, OutWidth = textHidden };
        program.Check();
        return program;
    }

    private static int? Int(JsonElement e, string key) =>
        e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : null;

    private static string? Str(JsonElement e, string key) =>
        e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
}
