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

    /// <summary>The conventions entry when the config at <paramref name="configPath"/> is a speech generator's.</summary>
    public static JsonElement? Conventions(string configPath)
    {
        if (!File.Exists(configPath))
        {
            return null;
        }
        using var doc = JsonDocument.Parse(File.ReadAllBytes(configPath));
        return doc.RootElement.TryGetProperty("model_type", out var t) && t.ValueKind == JsonValueKind.String &&
               FamilyConventions.For(t.GetString()!).SpeechGeneration is { } speech ? speech : null;
    }

    /// <summary>The container spec: the main decoder as the primary text component, the depth
    /// decoder beside it, the text track and the depth module's per-code tables and heads. The
    /// inventories it opens are returned to be disposed after the container is written.</summary>
    public static (ContainerSpec Spec, TextArchitectureFacts Facts, List<IDisposable> Open) Map(string modelId, string modelDir,
        JsonElement conventions, ArchMapper.EncodeOptions options)
    {
        var open = new List<IDisposable>();
        string configPath = Path.Combine(modelDir, "config.json");
        var root = JsonNode.Parse(File.ReadAllText(configPath))!.AsObject();
        var decoderConv = conventions.GetProperty("decoder");
        var depthConv = conventions.GetProperty("depth");
        string decoderKey = decoderConv.GetProperty("config").GetString()!;
        var decoderConfig = root[decoderKey]?.AsObject().DeepClone().AsObject()
            ?? throw new ModelConfigException($"{configPath}: no '{decoderKey}'");
        string depthKey = depthConv.GetProperty("config").GetString()!;
        var depthConfig = decoderConfig[depthKey]?.AsObject().DeepClone().AsObject()
            ?? throw new ModelConfigException($"{configPath}: no '{decoderKey}.{depthKey}'");
        decoderConfig.Remove(depthKey);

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

            var components = main.SystemGraph.Components.ToList();
            var objects = main.SystemGraph.Objects.ToList();
            var reps = main.Representations.ToList();
            string Moved(string id) => id.StartsWith("target.", StringComparison.Ordinal) ? Depth + id["target".Length..] : id;
            var depthComponent = depth.SystemGraph.Component("target");
            string encoding = reps.First().Encoding;

            // The text track and the depth module's tables and heads, bound by name.
            var textConv = conventions.GetProperty("text_track");
            string textEmbedding = textConv.GetProperty("embedding").GetString()!;
            var projections = textConv.GetProperty("projection").EnumerateArray().Select(p => p.GetString()!).ToList();
            int codes = decoderConfig[depthConv.GetProperty("codes_key").GetString()!]!.GetValue<int>();
            string tables = depthConv.GetProperty("embedding").GetString()!, heads = depthConv.GetProperty("head").GetString()!;
            var extra = new List<(string Id, string Component, ObjectKind Kind, List<NamedTensorData> Tensors)>
            {
                (TextEmbedding, "target", ObjectKind.Embedding, Tensors(plain, open, modelDir, [(textEmbedding, "weight")])),
                (TextProjection, "target", ObjectKind.FeatureProjector, Tensors(plain, open, modelDir,
                    projections.SelectMany((p, i) => new[] { ($"{p}.weight", $"{i}.weight"), ($"{p}.bias", $"{i}.bias") })
                        .Where(t => plain.TryGet(t.Item1, out _)).ToList())),
                (CodeTables, Depth, ObjectKind.Embedding, Tensors(plain, open, modelDir,
                    Enumerable.Range(0, codes - 1).Select(k => (tables.Replace("{k}", $"{k}"), $"{k}.weight")).ToList())),
                (CodeHeads, Depth, ObjectKind.OutputHead, Tensors(plain, open, modelDir,
                    Enumerable.Range(0, codes - 1).Select(k => (heads.Replace("{k}", $"{k}"), $"{k}.weight")).ToList())),
            };

            components.Add(new Component
            {
                Id = Depth,
                Role = ComponentRole.Depth,
                SourceArtifact = depthConv.GetProperty("prefix").GetString()!,
                NumLayers = depthComponent.NumLayers,
                HiddenSize = depthComponent.HiddenSize,
                Attention = depthComponent.Attention,
                Execution = depthComponent.Execution,
                Speech = Facts(root, decoderConfig, conventions, codes, projections.Count, textConv),
            });
            foreach (var o in depth.SystemGraph.Objects.Where(o => o.Component == "target"))
            {
                objects.Add(new LogicalObject
                {
                    Id = Moved(o.Id),
                    Component = Depth,
                    Kind = o.Kind,
                    SourceBindings = o.SourceBindings,
                    Representations = o.Representations,
                });
            }
            reps.AddRange(depth.Representations.Select(r => new RepresentationSpec { ObjectId = Moved(r.ObjectId), Encoding = r.Encoding, Tensors = r.Tensors }));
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
            // in a folder beside it), when the conventions know them.
            using (var rootDoc = JsonDocument.Parse(File.ReadAllBytes(configPath)))
            {
                var speakerInventory = HfInventory.Open(modelDir);
                open.Add(speakerInventory);
                SpeechModulesImport.AddSpeakerEncoder(rootDoc.RootElement, speakerInventory, objects, components, reps);
            }
            string codecDir = Path.Combine(modelDir, conventions.TryGetProperty("codec_folder", out var cf) ? cf.GetString()! : "speech_tokenizer");
            if (File.Exists(Path.Combine(codecDir, "config.json")))
            {
                using var codecDoc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(codecDir, "config.json")));
                var codecInventory = HfInventory.Open(codecDir);
                open.Add(codecInventory);
                SpeechModulesImport.AddCodecDecoder(codecDoc.RootElement, codecInventory, objects, components, reps,
                    Path.GetFileName(codecDir) + "/model.safetensors");
            }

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
    private static JsonElement Facts(JsonObject root, JsonObject decoder, JsonElement conventions, int codes, int projections, JsonElement textConv)
    {
        var prompt = conventions.GetProperty("prompt");
        int Id(string key) => (root[key] ?? decoder[key])?.GetValue<int>()
            ?? throw new ModelConfigException($"the speech prompt names '{key}', which the config does not have");
        JsonArray Prefix(string which) => new(prompt.GetProperty("codec_prefix").GetProperty(which).EnumerateArray()
            .Select(e => e.GetString()! is "speaker" or "language" ? (JsonNode)e.GetString()! : Id(e.GetString()!)).ToArray());
        var languages = new JsonObject();
        if (decoder[prompt.GetProperty("languages").GetString()!] is JsonObject named)
        {
            foreach (var (name, id) in named)
            {
                languages[name] = id!.GetValue<int>();
            }
        }
        var ids = prompt.GetProperty("text_ids");
        var facts = new JsonObject
        {
            ["codes_per_frame"] = codes,
            ["text_projection_layers"] = projections,
            ["text_activation"] = textConv.GetProperty("activation").GetString(),
            ["prompt"] = new JsonObject
            {
                ["text"] = prompt.GetProperty("text").GetString(),
                ["lead_tokens"] = prompt.GetProperty("lead_tokens").GetInt32(),
                ["trail_tokens"] = prompt.GetProperty("trail_tokens").GetInt32(),
                ["text_pad"] = Id(ids.GetProperty("pad").GetString()!),
                ["text_bos"] = Id(ids.GetProperty("bos").GetString()!),
                ["text_eos"] = Id(ids.GetProperty("eos").GetString()!),
                ["codec_prefix_auto"] = Prefix("auto"),
                ["codec_prefix_language"] = Prefix("language"),
                ["languages"] = languages,
                ["end"] = Id(prompt.GetProperty("end").GetString()!),
                ["min_frames"] = prompt.GetProperty("min_frames").GetInt32(),
            },
        };
        return JsonDocument.Parse(facts.ToJsonString()).RootElement.Clone();
    }
}
