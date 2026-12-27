using Amql.Vindex3;

namespace Amql.Hf;

/// <summary>Summary of one encoder run, printed by the CLI.</summary>
public sealed record EncodeReport(
    string ModelId,
    string ContainerRoot,
    string Encoding,
    long PayloadBytes,
    int Tensors,
    bool TokenizerCopied,
    IReadOnlyList<string> AncillaryCopied,
    IReadOnlyDictionary<string, SegmentWriteResult> Segments);

/// <summary>
/// The G0→G3 loader pipeline: inventory → architecture facts → system
/// graph → canonical container. This is the .NET analogue of the
/// reference's <c>inspect / invent → represent → encode</c> chain, bounded
/// to canonical (unquantised) materialisation of the text decoder.
/// </summary>
public static class ModelToContainer
{
    /// <summary>The source checkpoint's config.json, kept in the container root.</summary>
    public const string SourceConfigFile = "source_config.json";

    public static EncodeReport Encode(
        string modelDir,
        string containerOut,
        string? modelId = null,
        ArchMapper.EncodeOptions? options = null)
    {
        string modelName = modelId ?? Path.GetFileName(modelDir.TrimEnd('\\', '/'));
        string configPath = Path.Combine(modelDir, "config.json");
        if (ImagePipelineImport.Matches(modelDir))
            return ImagePipelineImport.Encode(modelDir, containerOut, modelName, options);
        // A checkpoint described by params.json instead of config.json has an import of its own.
        if (MistralParamsImport.Matches(modelDir))
            return MistralParamsImport.Encode(modelDir, containerOut, modelName, options);
        // A config the generic reader does not judge has its own adapter, which
        // reads its keys and describes its stack with the generic surfaces.
        bool adapted = ConfigAdapters.Reads(configPath);
        // A definition of what the checkpoint leaves unstated: given, or beside the config.
        options ??= new ArchMapper.EncodeOptions();
        string besideConfig = Path.Combine(modelDir, Bootstrap.ArchitectureDefinition.CheckpointFile);
        var architecture = adapted ? null
            : options.Architecture ?? (File.Exists(besideConfig) ? Bootstrap.ArchitectureDefinition.Load(besideConfig) : null);
        if (architecture is { Unserved.Count: > 0 })
        {
            throw new ModelConfigException(
                $"the architecture definition for '{architecture.ModelType}' records what this build has no operator for: " +
                string.Join("; ", architecture.Unserved));
        }
        options = options with { Architecture = architecture };
        string preprocessorPath = Path.Combine(modelDir, "preprocessor_config.json");
        if (options.Preprocessor is null && File.Exists(preprocessorPath))
        {
            using var pre = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(preprocessorPath));
            options = options with { Preprocessor = pre.RootElement.Clone() };
        }
        // A speech generator: two decoders and a text track, imported through views of the checkpoint.
        var speech = adapted || architecture is not null ? null : SpeechGenerationImport.Conventions(configPath);
        var facts = adapted || speech is not null ? null : ModelConfig.ReadTextFacts(configPath, architecture);
        if (architecture is not null)
        {
            // Against the config as written: under computed_as the facts already carry the other family's name.
            using var written = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(configPath));
            var root = written.RootElement;
            string? Type(System.Text.Json.JsonElement o) => o.ValueKind == System.Text.Json.JsonValueKind.Object &&
                o.TryGetProperty("model_type", out var t) && t.ValueKind == System.Text.Json.JsonValueKind.String ? t.GetString() : null;
            string? textType = root.TryGetProperty("text_config", out var nested) ? Type(nested) : null;
            if (Type(root) != architecture.ModelType && textType != architecture.ModelType)
            {
                throw new ModelConfigException(
                    $"the architecture definition is for model_type '{architecture.ModelType}', the checkpoint is '{textType ?? Type(root)}'");
            }
        }
        using var inventory = speech is not null ? null : architecture?.Tensors is null
            ? HfInventory.Open(modelDir)
            : HfInventory.Open(modelDir, RenamesFor(modelDir, architecture));
        var classification = adapted || inventory is null ? null : ModelConfig.ReadClassificationFacts(configPath, inventory);
        var speechOpen = new List<IDisposable>();
        ContainerSpec spec;
        if (speech is { } speechConventions)
        {
            (spec, facts, speechOpen) = SpeechGenerationImport.Map(modelName, modelDir, speechConventions, options);
        }
        else
        {
            spec = adapted
                ? ConfigAdapters.Map(modelName, configPath, inventory!, options ?? new ArchMapper.EncodeOptions())
                : ArchMapper.MapToContainerSpec(modelName, facts!, inventory!, options ?? new ArchMapper.EncodeOptions(),
                    classification);
            // A speech generator beside the text model (a talker that speaks the text model's words).
            if (!adapted && architecture is null && SpeechGenerationImport.BesideConventions(configPath) is { } beside)
            {
                (spec, speechOpen) = SpeechGenerationImport.AddBeside(spec, modelName, modelDir, beside, options ?? new ArchMapper.EncodeOptions());
            }
        }
        EncodeResult result;
        try
        {
            result = ContainerEncoder.Encode(containerOut, spec);
        }
        finally
        {
            speechOpen.ForEach(o => o.Dispose());
        }

        // The tokenizer travels with the container: if the checkpoint ships
        // tokenizer.json it is copied into the container root, so text
        // commands can run without an explicit --tokenizer.
        bool tokenizerCopied = false;
        string? tokenizerDir = TokenizerDir(modelDir);
        if (tokenizerDir is not null)
        {
            File.Copy(Path.Combine(tokenizerDir, "tokenizer.json"), Path.Combine(containerOut, "tokenizer.json"), overwrite: false);
            tokenizerCopied = true;
        }
        else if (SlowTokenizerFiles.HasOnlySlow(modelDir) && SlowTokenizerFiles.Write(modelDir, containerOut, out _))
        {
            // A checkpoint that ships only the slow files (vocab.json, merges.txt): its tokenizer.json is made from them.
            tokenizerCopied = true;
        }

        // The chat template and the processor configs travel with it too.
        // Without them a container re-exports as a checkpoint that can
        // tokenize but cannot format a conversation, and a multi-modal model
        // loses its image/video processor settings — neither is recoverable
        // from the tensors, so the container is the only place to keep them.
        var ancillaryCopied = HfAncillaryFiles.CopyInto(modelDir, containerOut);
        if (tokenizerDir is not null && tokenizerDir != modelDir)
        {
            // A tokenizer kept in a folder of its own brings the template and
            // tokenizer config written for it, over the root's.
            ancillaryCopied = ancillaryCopied
                .Concat(HfAncillaryFiles.CopyInto(tokenizerDir, containerOut)
                    .Select(f => Path.GetFileName(tokenizerDir) + "/" + f))
                .ToList();
        }

        // The config itself rides along too, as the base an export overwrites
        // with the container's judged facts: keys this build has no notion of
        // survive the round trip instead of being dropped.
        if (adapted)
        {
            File.Copy(configPath, Path.Combine(containerOut, SourceConfigFile), overwrite: true);
            ancillaryCopied = ancillaryCopied.Append(SourceConfigFile).ToList();
            // An adapter keeps quantised tensors as stored (NVFP4, MXFP8), so
            // the file that says how they are stored is still true of an export.
            string quant = Path.Combine(modelDir, HfAncillaryFiles.QuantConfigFile);
            if (File.Exists(quant))
            {
                File.Copy(quant, Path.Combine(containerOut, HfAncillaryFiles.QuantConfigFile), overwrite: true);
                ancillaryCopied = ancillaryCopied.Append(HfAncillaryFiles.QuantConfigFile).ToList();
            }
        }
        else if (facts!.SourceConfig is { } sourceConfig)
        {
            File.WriteAllText(Path.Combine(containerOut, SourceConfigFile), sourceConfig.GetRawText());
            ancillaryCopied = ancillaryCopied.Append(SourceConfigFile).ToList();
        }
        if (architecture is not null)
        {
            // The definition the container was built under stays with it.
            File.WriteAllText(Path.Combine(containerOut, Bootstrap.ArchitectureDefinition.ContainerFile), architecture.ToJson());
            ancillaryCopied = ancillaryCopied.Append(Bootstrap.ArchitectureDefinition.ContainerFile).ToList();
        }

        // A classifier's top-level facts, mirrored beside the graph (which is
        // the authority) so they can be read without parsing it.
        if (classification is not null)
        {
            var mirror = new System.Text.Json.Nodes.JsonObject
            {
                ["num_labels"] = classification.NumLabels,
                ["problem_type"] = classification.ProblemType,
                ["id2label"] = classification.Labels is { } labels
                    ? new System.Text.Json.Nodes.JsonObject(labels.Select((l, i) =>
                        KeyValuePair.Create(i.ToString(System.Globalization.CultureInfo.InvariantCulture), (System.Text.Json.Nodes.JsonNode?)l)))
                    : null,
                ["nli_template"] = classification.Template,
                ["pad_token_id"] = classification.PadTokenId,
                ["score_bias"] = classification.BiasTensor is not null,
            };
            File.WriteAllText(Path.Combine(containerOut, "classifier.json"),
                mirror.ToJsonString(new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
            ancillaryCopied = ancillaryCopied.Append("classifier.json").ToList();
        }

        long payload = spec.Representations.Sum(r => r.Tensors.Sum(t => t.PayloadLength));
        int tensors = spec.Representations.Sum(r => r.Tensors.Count);
        var encoding = result.Index.Representations.Values.FirstOrDefault()?.Encoding ?? "?";
        return new EncodeReport(modelName, containerOut, encoding, payload, tensors, tokenizerCopied,
            ancillaryCopied, result.Segments);
    }

    /// <summary>Where the checkpoint's <c>tokenizer.json</c> is: its root, or else the one
    /// folder directly under it that holds one (a checkpoint whose own tokenizer is
    /// code may ship a <c>tokenizer.json</c> and template for other tools beside it,
    /// as Qwen4's <c>tokenizer-compat/</c>). Null when there is none, or more than one.</summary>
    internal static string? TokenizerDir(string modelDir)
    {
        if (File.Exists(Path.Combine(modelDir, "tokenizer.json")))
        {
            return modelDir;
        }
        var found = Directory.EnumerateDirectories(modelDir)
            .Where(d => File.Exists(Path.Combine(d, "tokenizer.json")))
            .Take(2).ToList();
        return found.Count == 1 ? found[0] : null;
    }

    private static Dictionary<string, string> RenamesFor(string modelDir, Bootstrap.ArchitectureDefinition architecture)
    {
        using var plain = HfInventory.Open(modelDir);
        return architecture.TensorRenames(plain.TensorNames.ToList());
    }
}