using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Vindex3;

namespace Amql.Hf;

/// <summary>
/// A speech generator: a decoder over codec codes whose input rows add a text track to the codes
/// of the frame before, and a small depth decoder that says the rest of each frame's codes from the
/// main decoder's state. Both decoders are imported through the generic text path from views of
/// the checkpoint that show each under the plain decoder names; what the checkpoint leaves
/// unstated (which tensor plays which part, the prompt layout) comes from the conventions entry
/// for the root config's model_type (<c>speech_generation</c>), and every id is resolved from the
/// config into the container's facts.
/// </summary>
public static class SpeechGenerationImport
{
    public const string Depth = "depth";
    public const string TextEmbedding = "speech.text_embedding";
    public const string TextProjection = "speech.text_projection";
    public const string CodeTables = "depth.code_tables";
    public const string CodeHeads = "depth.code_heads";
    public const string ContextProjection = "speech.context_projection";

    /// <summary>The main decoder's component when the generator sits beside a text model.</summary>
    public const string Beside = "talker";

    /// <summary>The conventions entry when the config at <paramref name="configPath"/> is a speech generator's.</summary>
    public static JsonElement? Conventions(string configPath)
    {
        if (!File.Exists(configPath))
        {
            return null;
        }
        using var doc = JsonDocument.Parse(File.ReadAllBytes(configPath));
        return doc.RootElement.TryGetProperty("model_type", out var t) && t.ValueKind == JsonValueKind.String &&
               FamilyConventions.For(t.GetString()!).SpeechGeneration is { } speech && !IsBeside(speech) ? speech : null;
    }

    /// <summary>The conventions entry when the config at <paramref name="configPath"/> holds a speech
    /// generator beside its text model (the text model is imported as usual; the generator joins it).</summary>
    public static JsonElement? BesideConventions(string configPath)
    {
        if (!File.Exists(configPath))
        {
            return null;
        }
        string text = File.ReadAllText(configPath);
        using var doc = JsonDocument.Parse(text);
        if (!doc.RootElement.TryGetProperty("model_type", out var t) || t.ValueKind != JsonValueKind.String ||
            FamilyConventions.For(t.GetString()!).SpeechGeneration is not { } speech || !IsBeside(speech))
        {
            return null;
        }
        // A checkpoint of the text model alone (its speech decoder's section absent) has nothing to put beside it.
        string decoder = speech.GetProperty("decoder").GetProperty("config").GetString()!;
        return At(JsonNode.Parse(text)!.AsObject(), decoder) is JsonObject ? speech : null;
    }

    private static bool IsBeside(JsonElement conventions) =>
        conventions.TryGetProperty("beside_text", out var b) && b.ValueKind == JsonValueKind.True;

    /// <summary>A config section by a dotted path from the root.</summary>
    private static JsonNode? At(JsonObject root, string path)
    {
        JsonNode? node = root;
        foreach (var part in path.Split('.'))
        {
            node = node is JsonObject o ? o[part] : null;
        }
        return node;
    }

    /// <summary>The speech generator's components and objects added beside <paramref name="text"/>, the
    /// container's primary text model, whose embedding the generator's text track shares.</summary>
    public static (ContainerSpec Spec, List<IDisposable> Open) AddBeside(ContainerSpec text, string modelId, string modelDir,
        JsonElement conventions, ArchMapper.EncodeOptions options)
    {
        var (main, _, components, objects, reps, open) = Build(modelId, modelDir, conventions, options, Beside);
        var spec = new ContainerSpec
        {
            Model = text.Model,
            Family = text.Family,
            HiddenSize = text.HiddenSize,
            NumLayers = text.NumLayers,
            SystemGraph = new SystemGraph
            {
                Schema = text.SystemGraph.Schema,
                Components = [.. text.SystemGraph.Components, .. components],
                Objects = [.. text.SystemGraph.Objects, .. objects],
                Edges = text.SystemGraph.Edges,
            },
            Representations = [.. text.Representations, .. reps],
            PrecisionMap = text.PrecisionMap,
        };
        return (spec, open);
    }

    /// <summary>The container spec: the main decoder as the primary text component, the depth
    /// decoder beside it, the text track and the depth module's per-code tables and heads. The
    /// inventories it opens are returned to be disposed after the container is written.</summary>
    public static (ContainerSpec Spec, TextArchitectureFacts Facts, List<IDisposable> Open) Map(string modelId, string modelDir,
        JsonElement conventions, ArchMapper.EncodeOptions options)
    {
        var (main, mainFacts, components, objects, reps, open) = Build(modelId, modelDir, conventions, options, "target");
        var root = JsonNode.Parse(File.ReadAllText(Path.Combine(modelDir, "config.json")))!.AsObject();
        var spec = new ContainerSpec
        {
            Model = main.Model,
            Family = root["model_type"]!.GetValue<string>(),
            HiddenSize = main.HiddenSize,
            NumLayers = main.NumLayers,
            SystemGraph = new SystemGraph
            {
                Schema = main.SystemGraph.Schema,
                Components = components,
                Objects = objects,
                Edges = main.SystemGraph.Edges,
            },
            Representations = reps,
            PrecisionMap = main.PrecisionMap,
        };
        return (spec, mainFacts with { SourceConfig = JsonDocument.Parse(root.ToJsonString()).RootElement.Clone() }, open);
    }

    /// <summary>The generator's components (the main decoder as <paramref name="mainId"/>, the depth decoder),
    /// the text track, the depth module's tables and heads, and the modules beside them.</summary>
    private static (ContainerSpec Main, TextArchitectureFacts MainFacts, List<Component> Components, List<LogicalObject> Objects,
        List<RepresentationSpec> Reps, List<IDisposable> Open) Build(string modelId, string modelDir, JsonElement conventions,
        ArchMapper.EncodeOptions options, string mainId)
    {
        var open = new List<IDisposable>();
        string configPath = Path.Combine(modelDir, "config.json");
        var root = JsonNode.Parse(File.ReadAllText(configPath))!.AsObject();
        var decoderConv = conventions.GetProperty("decoder");
        var depthConv = conventions.GetProperty("depth");
        string decoderKey = decoderConv.GetProperty("config").GetString()!;
        var decoderConfig = At(root, decoderKey)?.AsObject().DeepClone().AsObject()
            ?? throw new ModelConfigException($"{configPath}: no '{decoderKey}'");
        // A section that states no model_type takes the one of the section around it.
        if (decoderConfig["model_type"] is null && decoderKey.Contains('.') &&
            At(root, decoderKey[..decoderKey.LastIndexOf('.')]) is JsonObject outer && outer["model_type"] is { } outerType)
        {
            decoderConfig["model_type"] = outerType.DeepClone();
        }
        // The depth decoder's section: a dotted path from the root, or a key inside the decoder's.
        string depthKey = depthConv.GetProperty("config").GetString()!;
        var depthConfig = (depthKey.Contains('.') ? At(root, depthKey) : decoderConfig[depthKey])?.AsObject().DeepClone().AsObject()
            ?? throw new ModelConfigException($"{configPath}: no '{depthKey}'");
        decoderConfig.Remove(depthKey);
        string codesKey = depthConv.GetProperty("codes_key").GetString()!;
        int codes = (codesKey.Contains('.') ? At(root, codesKey) : decoderConfig[codesKey])?.GetValue<int>()
            ?? throw new ModelConfigException($"{configPath}: no '{codesKey}'");

        string scratch = Path.Combine(Path.GetTempPath(), "amql-speech-import-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(scratch);
        try
        {
            using var plain = HfInventory.Open(modelDir);
            var names = plain.TensorNames.ToList();

            (ContainerSpec, TextArchitectureFacts) Decoder(JsonObject config, JsonElement conv, string file)
            {
                string prefix = conv.GetProperty("prefix").GetString()!;
                string embedding = conv.GetProperty("embedding").GetString()!.Replace("{k}", "0");
                string head = conv.GetProperty("head").GetString()!.Replace("{k}", "0");
                // The plain decoder names, read from the module's own: its layers and final norm, the
                // embedding and the head the conventions name.
                var renames = new Dictionary<string, string>(StringComparer.Ordinal);
                foreach (var n in names.Where(n => n.StartsWith(prefix + ".layers.", StringComparison.Ordinal) ||
                                                   n == prefix + ".norm.weight"))
                {
                    renames["model." + n[(prefix.Length + 1)..]] = n;
                }
                renames["model.embed_tokens.weight"] = embedding;
                renames["lm_head.weight"] = head;
                config["tie_word_embeddings"] = false;   // the head is its own tensor
                string path = Path.Combine(scratch, file);
                File.WriteAllText(path, config.ToJsonString());
                var inventory = HfInventory.Open(modelDir, renames);
                open.Add(inventory);
                var facts = ModelConfig.ReadTextFacts(path);
                var spec = ArchMapper.MapToContainerSpec(modelId, facts, inventory,
                    options with { IncludeVision = false, IncludeMtp = false, Preprocessor = null }, null);
                return (spec, facts);
            }

            var (main, mainFacts) = Decoder(decoderConfig, decoderConv, "decoder.json");
            var (depth, _) = Decoder(depthConfig, depthConv, "depth.json");

            var components = new List<Component>();
            var objects = new List<LogicalObject>();
            var reps = new List<RepresentationSpec>();
            string Moved(string id, string to) => id.StartsWith("target.", StringComparison.Ordinal) ? to + id["target".Length..] : id;
            void Join(ContainerSpec part, string id, ComponentRole role, JsonElement? speech, string artifact)
            {
                var c = part.SystemGraph.Component("target");
                components.Add(id == "target" && role == c.Role && speech is null ? c : new Component
                {
                    Id = id,
                    Role = role,
                    SourceArtifact = id == "target" ? c.SourceArtifact : artifact,
                    NumLayers = c.NumLayers,
                    HiddenSize = c.HiddenSize,
                    Attention = c.Attention,
                    Execution = c.Execution,
                    Speech = speech,
                });
                foreach (var o in part.SystemGraph.Objects.Where(o => o.Component == "target"))
                {
                    objects.Add(new LogicalObject
                    {
                        Id = Moved(o.Id, id),
                        Component = id,
                        Kind = o.Kind,
                        SourceBindings = o.SourceBindings,
                        Representations = o.Representations,
                    });
                }
                reps.AddRange(part.Representations
                    .Where(r => part.SystemGraph.Objects.Any(o => o.Id == r.ObjectId && o.Component == "target"))
                    .Select(r => new RepresentationSpec { ObjectId = Moved(r.ObjectId, id), Encoding = r.Encoding, Tensors = r.Tensors }));
            }
            string encoding = main.Representations.First().Encoding;

            // The text track and the depth module's tables and heads, bound by name.
            var textConv = conventions.GetProperty("text_track");
            string textEmbedding = textConv.GetProperty("embedding").GetString()!;
            var projections = textConv.GetProperty("projection").EnumerateArray().Select(p => p.GetString()!).ToList();
            string tables = depthConv.GetProperty("embedding").GetString()!, heads = depthConv.GetProperty("head").GetString()!;
            List<NamedTensorData> Projection(IEnumerable<string> stems) => Tensors(plain, open, modelDir,
                stems.SelectMany((p, i) => new[] { ($"{p}.weight", $"{i}.weight"), ($"{p}.bias", $"{i}.bias") })
                    .Where(t => plain.TryGet(t.Item1, out _)).ToList());
            var extra = new List<(string Id, string Component, ObjectKind Kind, List<NamedTensorData> Tensors)>
            {
                (TextEmbedding, mainId, ObjectKind.Embedding, Tensors(plain, open, modelDir, [(textEmbedding, "weight")])),
                (TextProjection, mainId, ObjectKind.FeatureProjector, Projection(projections)),
                (CodeTables, Depth, ObjectKind.Embedding, Tensors(plain, open, modelDir,
                    Enumerable.Range(0, codes - 1).Select(k => (tables.Replace("{k}", $"{k}"), $"{k}.weight")).ToList())),
                (CodeHeads, Depth, ObjectKind.OutputHead, Tensors(plain, open, modelDir,
                    Enumerable.Range(0, codes - 1).Select(k => (heads.Replace("{k}", $"{k}"), $"{k}.weight")).ToList())),
            };
            int contextLayers = 0;
            if (conventions.TryGetProperty("context_track", out var contextConv))
            {
                var stems = contextConv.GetProperty("projection").EnumerateArray().Select(p => p.GetString()!).ToList();
                extra.Add((ContextProjection, mainId, ObjectKind.FeatureProjector, Projection(stems)));
                contextLayers = stems.Count;
            }

            var speech = Facts(root, decoderConfig, conventions, codes, projections.Count, textConv, mainId, contextLayers);
            Join(main, mainId, mainId == "target" ? main.SystemGraph.Component("target").Role : ComponentRole.SpeechDecoder, null,
                decoderConv.GetProperty("prefix").GetString()!);
            Join(depth, Depth, ComponentRole.Depth, speech, depthConv.GetProperty("prefix").GetString()!);
            foreach (var (id, component, kind, tensors) in extra)
            {
                objects.Add(new LogicalObject
                {
                    Id = id,
                    Component = component,
                    Kind = kind,
                    Representations = [new Representation { Encoding = encoding, Fidelity = Fidelity.Canonical }],
                });
                reps.Add(new RepresentationSpec { ObjectId = id, Encoding = encoding, Tensors = tensors });
            }

            // The speaker encoder (from the main checkpoint) and the codec decoder (from the codec's own,
            // in a folder beside it, or from the main checkpoint when the root's conventions place it there).
            using (var rootDoc = JsonDocument.Parse(File.ReadAllBytes(configPath)))
            {
                var speakerInventory = HfInventory.Open(modelDir);
                open.Add(speakerInventory);
                SpeechModulesImport.AddSpeakerEncoder(rootDoc.RootElement, speakerInventory, objects, components, reps);
                if (!conventions.TryGetProperty("codec_folder", out _))
                {
                    SpeechModulesImport.AddCodecDecoder(rootDoc.RootElement, speakerInventory, objects, components, reps, "model.safetensors");
                }
            }
            if (conventions.TryGetProperty("codec_folder", out var cf))
            {
                string codecDir = Path.Combine(modelDir, cf.GetString()!);
                if (File.Exists(Path.Combine(codecDir, "config.json")))
                {
                    using var codecDoc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(codecDir, "config.json")));
                    var codecInventory = HfInventory.Open(codecDir);
                    open.Add(codecInventory);
                    SpeechModulesImport.AddCodecDecoder(codecDoc.RootElement, codecInventory, objects, components, reps,
                        Path.GetFileName(codecDir) + "/model.safetensors");
                }
            }
            return (main, mainFacts, components, objects, reps, open);
        }
        catch
        {
            open.ForEach(o => o.Dispose());
            throw;
        }
        finally
        {
            try
            {
                Directory.Delete(scratch, recursive: true);
            }
            catch (IOException)
            {
            }
        }
    }

    private static List<NamedTensorData> Tensors(HfInventory plain, List<IDisposable> open, string modelDir, List<(string Name, string As)> named)
    {
        // A view of its own showing each tensor under its object-relative name.
        var inventory = HfInventory.Open(modelDir, named.ToDictionary(n => "speech:" + n.As, n => n.Name));
        open.Add(inventory);
        return ArchMapper.BindStem(inventory, "speech:");
    }

    /// <summary>The facts a generation loop reads: ids resolved from the config.</summary>
    private static JsonElement Facts(JsonObject root, JsonObject decoder, JsonElement conventions, int codes, int projections,
        JsonElement textConv, string mainId, int contextLayers)
    {
        var prompt = conventions.GetProperty("prompt");
        // A key at the root or in the decoder's section, or a dotted path from the root.
        JsonNode? Find(string key) => key.Contains('.') ? At(root, key) : root[key] ?? decoder[key];
        int Id(string key) => Find(key)?.GetValue<int>()
            ?? throw new ModelConfigException($"the speech prompt names '{key}', which the config does not have");
        JsonArray Prefix(string which) => prompt.GetProperty("codec_prefix").TryGetProperty(which, out var list)
            ? new(list.EnumerateArray().Select(e => e.GetString()! is "speaker" or "language" ? (JsonNode)e.GetString()! : Id(e.GetString()!)).ToArray())
            : [];
        JsonObject Named(string? key)
        {
            var map = new JsonObject();
            if (key is not null && Find(key) is JsonObject named)
            {
                foreach (var (name, id) in named)
                {
                    map[name] = id!.GetValue<int>();
                }
            }
            return map;
        }
        string? Str(JsonElement e, string key) => e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
        var ids = prompt.GetProperty("text_ids");
        var p = new JsonObject
        {
            ["text"] = prompt.GetProperty("text").GetString(),
            ["lead_tokens"] = prompt.GetProperty("lead_tokens").GetInt32(),
            ["trail_tokens"] = prompt.GetProperty("trail_tokens").GetInt32(),
            ["text_pad"] = Id(ids.GetProperty("pad").GetString()!),
            ["text_bos"] = Id(ids.GetProperty("bos").GetString()!),
            ["text_eos"] = Id(ids.GetProperty("eos").GetString()!),
            ["codec_prefix_auto"] = Prefix("auto"),
            ["codec_prefix_language"] = Prefix("language"),
            ["languages"] = Named(Str(prompt, "languages")),
            ["end"] = Id(prompt.GetProperty("end").GetString()!),
            ["min_frames"] = prompt.GetProperty("min_frames").GetInt32(),
        };
        if (Str(prompt, "speakers") is { } speakers)
        {
            p["speakers"] = Named(speakers);
        }
        var facts = new JsonObject
        {
            ["codes_per_frame"] = codes,
            ["text_projection_layers"] = projections,
            ["text_activation"] = textConv.GetProperty("activation").GetString(),
            ["prompt"] = p,
        };
        if (mainId != "target")
        {
            facts["decoder"] = mainId;
        }
        if (conventions.TryGetProperty("context_track", out var context))
        {
            // Heard or seen rows of a user's turn enter as the text model's hidden state after a layer.
            facts["context"] = new JsonObject
            {
                ["layer"] = Id(context.GetProperty("layer_key").GetString()!),
                ["projection_layers"] = contextLayers,
                ["activation"] = context.GetProperty("activation").GetString(),
                ["tokens"] = new JsonArray(context.GetProperty("tokens").EnumerateArray().Select(t => (JsonNode)Id(t.GetString()!)).ToArray()),
                ["turn_start"] = Id(context.GetProperty("turn_start").GetString()!),
                ["user"] = Id(context.GetProperty("user").GetString()!),
            };
        }
        if (conventions.TryGetProperty("sampling", out var sampling))
        {
            facts["sampling"] = JsonNode.Parse(sampling.GetRawText());
        }
        return JsonDocument.Parse(facts.ToJsonString()).RootElement.Clone();
    }
}
