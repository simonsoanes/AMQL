using System.Text.Json;

namespace Amql.Hf;

/// <summary>
/// The modelling conventions a checkpoint leaves unstated (see
/// <c>family-conventions.json</c>, embedded): the residue left after every fact
/// the config and the tensors do state has been read. Looked up by
/// <c>model_type</c>; a family with no entry follows the plain defaults
/// (RMSNorm·w, unscaled embeddings, half-split rotary pairs).
/// </summary>
public sealed record FamilyConventions
{
    public float NormWeightOffset { get; init; }
    public bool EmbedScaleSqrtHidden { get; init; }
    public bool RopeInterleaved { get; init; }
    public bool ZeroTailPartialRotary { get; init; }
    public bool RopeOnFullLayers { get; init; } = true;

    /// <summary>The factor on q·k for a config that states none; null is 1/√head_dim.</summary>
    public double? AttentionScale { get; init; }

    /// <summary>Each head's value is RMS-normalised, with no weight (Gemma 4).</summary>
    public bool ValueRmsNorm { get; init; }

    /// <summary>The expert router reads its input RMS-normalised, with no weight (Gemma 4).</summary>
    public bool RouterInputRmsNorm { get; init; }

    /// <summary>The final norm's affine convention, when it is not the layers' (<c>final_norm_weight_offset</c>).</summary>
    public float? FinalNormWeightOffset { get; init; }

    /// <summary>Every looked-up embedding row is RMS-normalised, with no weight (<c>embedding_norm</c>).</summary>
    public bool EmbeddingRmsNorm { get; init; }

    /// <summary>Each query head and key head is RMS-normalised, with no weight (<c>qk_norm</c>).</summary>
    public bool QkRmsNorm { get; init; }

    /// <summary>An audio encoder's unstated facts (<c>audio_tower</c>), read by the audio tower's import.</summary>
    public JsonElement? AudioTower { get; init; }

    /// <summary>A speech generator's unstated facts (<c>speech_generation</c>), read by its import.</summary>
    public JsonElement? SpeechGeneration { get; init; }

    /// <summary>A speaker encoder's unstated facts (<c>speaker_encoder</c>) and a codec decoder's
    /// (<c>codec_decoder</c>): read by <see cref="SpeechModulesImport"/>.</summary>
    public JsonElement? SpeakerEncoder { get; init; }
    public JsonElement? CodecDecoder { get; init; }

    /// <summary>An image pipeline's unstated facts (<c>image_generation</c>), keyed by its denoiser's
    /// <c>_class_name</c>: read by the image import's planner.</summary>
    public JsonElement? ImageGeneration { get; init; }

    /// <summary>Which of the facts above came from an entry (fact → source).</summary>
    public Dictionary<string, string> Provenance { get; init; } = new(StringComparer.Ordinal);

    public static readonly FamilyConventions None = new();

    private static readonly Lazy<Dictionary<string, JsonElement>> Table = new(Load);

    /// <summary>The conventions for a family, or <see cref="None"/>.</summary>
    public static FamilyConventions For(string modelType)
    {
        if (!Table.Value.TryGetValue(modelType, out var entry))
        {
            return None;
        }
        return Parse(entry, $"family-conventions.json[{modelType}]");
    }

    /// <summary>The families the table has an entry for.</summary>
    public static IReadOnlyCollection<string> Known => Table.Value.Keys;

    /// <summary>A family's entry as written, or null.</summary>
    public static JsonElement? Entry(string modelType) => Table.Value.TryGetValue(modelType, out var entry) ? entry : null;

    /// <summary>The conventions one entry states, each recorded as coming from <paramref name="source"/>.</summary>
    public static FamilyConventions Parse(JsonElement entry, string source)
    {
        var provenance = new Dictionary<string, string>(StringComparer.Ordinal);
        float offset = 0f;
        bool sqrtHidden = false, interleaved = false, zeroTail = false, ropeOnFull = true, valueNorm = false, routerNorm = false;
        bool embeddingNorm = false, qkNorm = false;
        float? finalOffset = null;
        double? attentionScale = null;
        JsonElement? audioTower = null, speechGeneration = null;
        JsonElement? speakerEncoder = null, codecDecoder = null, imageGeneration = null;
        foreach (var fact in entry.EnumerateObject())
        {
            switch (fact.Name)
            {
                case "norm_weight_offset":
                    offset = (float)fact.Value.GetDouble();
                    break;
                case "embed_scale":
                    sqrtHidden = fact.Value.GetString() == "sqrt_hidden"
                        ? true
                        : throw new ModelConfigException($"{source}: embed_scale '{fact.Value}' is not a known convention");
                    break;
                case "rope_interleaved":
                    interleaved = fact.Value.GetBoolean();
                    break;
                case "partial_rotary":
                    zeroTail = fact.Value.GetString() == "zero_tail"
                        ? true
                        : throw new ModelConfigException($"{source}: partial_rotary '{fact.Value}' is not a known convention");
                    break;
                case "rope_on_full_layers":
                    ropeOnFull = fact.Value.GetBoolean();
                    break;
                case "attention_scale":
                    attentionScale = fact.Value.GetDouble();
                    break;
                case "value_norm":
                    valueNorm = fact.Value.GetString() == "rms"
                        ? true
                        : throw new ModelConfigException($"{source}: value_norm '{fact.Value}' is not a known convention");
                    break;
                case "router_input_norm":
                    routerNorm = fact.Value.GetString() == "rms"
                        ? true
                        : throw new ModelConfigException($"{source}: router_input_norm '{fact.Value}' is not a known convention");
                    break;
                case "final_norm_weight_offset":
                    finalOffset = (float)fact.Value.GetDouble();
                    break;
                case "embedding_norm":
                    embeddingNorm = fact.Value.GetString() == "rms"
                        ? true
                        : throw new ModelConfigException($"{source}: embedding_norm '{fact.Value}' is not a known convention");
                    break;
                case "qk_norm":
                    qkNorm = fact.Value.GetString() == "rms"
                        ? true
                        : throw new ModelConfigException($"{source}: qk_norm '{fact.Value}' is not a known convention");
                    break;
                case "speech_generation":
                    speechGeneration = fact.Value.ValueKind == JsonValueKind.Object
                        ? fact.Value.Clone()
                        : throw new ModelConfigException($"{source}: speech_generation is not an object");
                    break;
                case "speaker_encoder":
                case "codec_decoder":
                    if (fact.Value.ValueKind != JsonValueKind.Object)
                    {
                        throw new ModelConfigException($"{source}: {fact.Name} is not an object");
                    }
                    if (fact.Name == "speaker_encoder")
                    {
                        speakerEncoder = fact.Value.Clone();
                    }
                    else
                    {
                        codecDecoder = fact.Value.Clone();
                    }
                    break;
                case "image_generation":
                    imageGeneration = fact.Value.ValueKind == JsonValueKind.Object
                        ? fact.Value.Clone()
                        : throw new ModelConfigException($"{source}: image_generation is not an object");
                    break;
                case "audio_tower":
                    audioTower = fact.Value.ValueKind == JsonValueKind.Object
                        ? fact.Value.Clone()
                        : throw new ModelConfigException($"{source}: audio_tower is not an object");
                    break;
                default:
                    throw new ModelConfigException($"{source}: unknown convention '{fact.Name}' — refusing rather than ignoring it");
            }
            provenance[fact.Name] = source;
        }
        return new FamilyConventions
        {
            NormWeightOffset = offset,
            EmbedScaleSqrtHidden = sqrtHidden,
            RopeInterleaved = interleaved,
            ZeroTailPartialRotary = zeroTail,
            RopeOnFullLayers = ropeOnFull,
            AttentionScale = attentionScale,
            ValueRmsNorm = valueNorm,
            RouterInputRmsNorm = routerNorm,
            FinalNormWeightOffset = finalOffset,
            EmbeddingRmsNorm = embeddingNorm,
            QkRmsNorm = qkNorm,
            AudioTower = audioTower,
            SpeechGeneration = speechGeneration,
            SpeakerEncoder = speakerEncoder,
            CodecDecoder = codecDecoder,
            ImageGeneration = imageGeneration,
            Provenance = provenance,
        };
    }

    private static Dictionary<string, JsonElement> Load()
    {
        var table = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
        using (var stream = typeof(FamilyConventions).Assembly.GetManifestResourceStream("Amql.Hf.family-conventions.json")
                            ?? throw new InvalidOperationException("embedded family-conventions.json is missing"))
        {
            Merge(table, JsonDocument.Parse(stream).RootElement);
        }
        if (Environment.GetEnvironmentVariable("AMQL_CONVENTIONS") is { Length: > 0 } overridePath)
        {
            Merge(table, JsonDocument.Parse(File.ReadAllBytes(overridePath)).RootElement);
        }
        return table;

        static void Merge(Dictionary<string, JsonElement> into, JsonElement root)
        {
            foreach (var family in root.EnumerateObject())
            {
                if (!family.Name.StartsWith('_') && family.Value.ValueKind == JsonValueKind.Object)
                {
                    into[family.Name] = family.Value.Clone();
                }
            }
        }
    }
}
