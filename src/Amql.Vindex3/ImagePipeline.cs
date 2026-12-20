using System.Text.Json;
using System.Text.Json.Serialization;

namespace Amql.Vindex3;

/// <summary>Diffusion pipeline metadata. Preserve the source configurations including
/// scheduler and processor conventions even when no executor understands them yet.</summary>
public sealed record ImagePipeline(JsonElement Manifest, JsonElement Scheduler,
    JsonElement Conditioner, JsonElement Denoiser, JsonElement Autoencoder)
{
    public const string Text = "conditioner.encoder_stack";
    public const string Flow = "image.denoiser";
    public const string Codec = "latent.autoencoder";

    /// <summary>What the pipeline's three networks are made of, judged once from their tensor
    /// names (by role, through the import's spelling table), configs and conventions. The
    /// executors read these resolved names and facts, never spellings.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public ImagePlan? Plan { get; init; }
}

/// <summary>The judged structure of an image pipeline. Every tensor name in it is a full
/// name inside its object; a per-layer name holds <c>{i}</c> where the layer index goes.</summary>
public sealed record ImagePlan
{
    public const string JointModulated = "joint_modulated";
    public required ConditionerPlan Conditioner { get; init; }
    public required DenoiserPlan Denoiser { get; init; }
    public required DecoderPlan Decoder { get; init; }

    /// <summary>Which facts were not read from the checkpoint, and where they came from.</summary>
    public Dictionary<string, string> Provenance { get; init; } = new(StringComparer.Ordinal);

    public static string Layer(string pattern, int layer) => pattern.Replace("{i}", layer.ToString(), StringComparison.Ordinal);
}

/// <summary>A decoder-only text stack whose hidden states condition the denoiser.</summary>
public sealed record ConditionerPlan
{
    public required string Embedding { get; init; }
    public required int Layers { get; init; }
    /// <summary>Role (a <c>TensorRoles</c> name) → per-layer tensor stem, without <c>.weight</c>.</summary>
    public required Dictionary<string, string> Roles { get; init; }
    public string? FinalNorm { get; init; }
    public required int Width { get; init; }
    public required int Heads { get; init; }
    public required int KvHeads { get; init; }
    public required int HeadDim { get; init; }
    public required float Eps { get; init; }
    public required float RopeTheta { get; init; }
    public float NormWeightOffset { get; init; }
    public bool RopeInterleaved { get; init; }
    /// <summary>The prompt as the pipeline wraps it; <c>{prompt}</c> marks the user's text.</summary>
    public required string PromptTemplate { get; init; }
    /// <summary>Leading text whose tokens are dropped from the conditioning.</summary>
    public string DropPrefix { get; init; } = "";
    /// <summary>Whether the conditioning is read before the stack's final norm.</summary>
    public bool BeforeFinalNorm { get; init; }
    public int MaxTokens { get; init; } = 2048;
}

/// <summary>A joint transformer over text then image rows, modulated by the noise level.</summary>
public sealed record DenoiserPlan
{
    /// <summary>The block structure the executor must implement.</summary>
    public required string Kind { get; init; }
    public required int Layers { get; init; }
    /// <summary>Whole-network role → tensor stem (no <c>.weight</c>).</summary>
    public required Dictionary<string, string> Tensors { get; init; }
    /// <summary>Block role → per-layer tensor stem with <c>{i}</c>.</summary>
    public required Dictionary<string, string> Block { get; init; }
    public required int Heads { get; init; }
    public required int HeadDim { get; init; }
    public required int Channels { get; init; }
    public required float Eps { get; init; }
    public required int[] RopeAxes { get; init; }
    public float RopeTheta { get; init; } = 10000;
    /// <summary>Image rows take the text length as their first-axis position.</summary>
    public bool RopeFrameAfterText { get; init; }
    /// <summary>Image row and column positions are centred on zero.</summary>
    public bool RopeCentred { get; init; }
    public float TextNormWeightOffset { get; init; }
    public int TimeFeatures { get; init; } = 256;
    public float TimeScale { get; init; } = 1000;
    /// <summary>Cosines lead the sinusoidal features.</summary>
    public bool TimeCosFirst { get; init; }
    /// <summary>The modulation reads the zero-noise embedding before the current one.</summary>
    public bool ModulationReadsZeroTime { get; init; }
    /// <summary>Modulation chunks that gate a residual pass through tanh.</summary>
    public bool GateTanh { get; init; }
}

/// <summary>A convolutional latent decoder: a middle (resnet, attention, resnet), then
/// upsampling stages of resnets, then a norm and output convolution.</summary>
public sealed record DecoderPlan
{
    /// <summary>Role → tensor stem; per-stage and per-resnet stems hold <c>{i}</c> / <c>{j}</c>.</summary>
    public required Dictionary<string, string> Tensors { get; init; }
    /// <summary>The name of a norm's gain inside its stem (e.g. <c>gamma</c>).</summary>
    public required string NormGain { get; init; }
    public required int Stages { get; init; }
    public required int Resnets { get; init; }
    public required int Scale { get; init; }
    public required float[] LatentMean { get; init; }
    public required float[] LatentStd { get; init; }
    public required bool[] TemporalUpsample { get; init; }
    public bool ResidualUpsample { get; init; }

    public string Stem(string role, int stage = 0, int resnet = 0) =>
        Tensors[role].Replace("{i}", stage.ToString(), StringComparison.Ordinal)
            .Replace("{j}", resnet.ToString(), StringComparison.Ordinal);
}
