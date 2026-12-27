using System.Text.Json;
using System.Text.Json.Serialization;

namespace Amql.Vindex3;

// ── Enumerations ───────────────────────────────────────────────────────────
// All serialise snake_case, matching the reference `#[serde(rename_all =
// "snake_case")]` spellings.

/// <summary>What part of the model system a component is — evidence-derived
/// in the reference (a nested '*_config' is perception, a declared
/// 'target_layer_ids' is a drafter, otherwise primary text).</summary>
public enum ComponentRole
{
    PrimaryText,
    Perception,
    Drafter,

    /// <summary>A small decoder another component's generation drives row by row (a speech generator's
    /// depth module, which says the rest of a frame's codes from the main decoder's state).</summary>
    Depth,

    /// <summary>A speech generator's decoder over codec codes that sits beside the primary text model
    /// and reads its words (and, for heard or seen rows, its hidden state) as it speaks them.</summary>
    SpeechDecoder,
    TextConditioner,
    ImageDenoiser,
    ImageAutoencoder,
}

/// <summary>The architectural vocabulary of logical objects. Identity is
/// conceptual (<c>{component}.{kind}</c>); physical tensor names bind an
/// object but never define it.</summary>
public enum ObjectKind
{
    Embedding,
    DecoderStack,
    FinalNorm,
    OutputHead,
    PerceptionTower,
    PerceptionAdapter,
    FeatureProjector,
    ExpertBank,
    EncoderStack,
    ClassifierHead,
    Denoiser,
    Autoencoder,

    /// <summary>A hashed n-gram embedding added to a model that did not ship with one
    /// (<c>amql-cli ngram embed</c>): its tensors, named as a stack's own would be
    /// (<c>{layer}.ple.*</c>), apart from the decoder stack.</summary>
    NgramEmbedding,
}

/// <summary>Fidelity of a materialisation: canonical or approximate
/// (quantised / derived).</summary>
public enum Fidelity
{
    Canonical,
    Approximate,
}

/// <summary>Attention span policy from the per-layer table. Positions
/// beyond a sliding window's reach are architecturally dead for that
/// layer before any semantic analysis runs.</summary>
public enum AttentionSpan
{
    Sliding,
    Full,
    Windowed,
}

/// <summary>
/// The layer operators the graph can declare. Kept as strings on purpose:
/// the container is the authority, and an operator this build has not
/// judged must <em>refuse</em> at plan time naming the primitive — never
/// fall back to a fabricated default. Compare the reference's exhaustive
/// match which fails compilation where the planner here throws.
/// </summary>
public static class LayerOperators
{
    public const string Softmax = "softmax";
    public const string GatedDelta = "gated_delta";
    public const string Kda = "kda";
    public const string Mamba2 = "mamba2";
    public const string Recurrent = "recurrent";
    public const string Mla = "mla";
    public const string ConvQkvAttention = "conv_qkv_attention";
    public const string Conv = "conv";

    /// <summary>Qwen3.5-style linear attention (conv + recurrent-key
    /// hybrid). Declared by the graph, refused by plan time — an operator
    /// this build has not judged must refuse, never approximate.</summary>
    public const string LinearAttention = "linear_attention";

    /// <summary>No mixer: the layer is its FFN alone, under one pre-norm.</summary>
    public const string None = "none";

    /// <summary>The delta rule with several writes per token (see <c>DeltaStepsSurface</c>).</summary>
    public const string DeltaSteps = "delta_steps";

    /// <summary>Attention over a window of shared key-value latents and a selected compressed
    /// memory (see <c>WindowMemorySurface</c>).</summary>
    public const string WindowMemory = "window_memory";

    public static readonly IReadOnlyList<string> Known =
        new[] { Softmax, GatedDelta, Kda, Mamba2, Recurrent, Mla, ConvQkvAttention, Conv, LinearAttention, None, DeltaSteps, WindowMemory };

    public static bool IsKnown(string op) => Known.Contains(op);
}

// ── System graph ───────────────────────────────────────────────────────────

/// <summary>The semantic IR of a model system: components, logical objects
/// and hidden-state edges. Schema-gated: a graph of another schema is
/// refused, not upgraded.</summary>
public sealed class SystemGraph
{
    public const int CurrentSchema = 7;

    public required int Schema { get; init; }
    public required List<Component> Components { get; init; }
    public required List<LogicalObject> Objects { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public ImagePipeline? Image { get; init; }

    public required List<HiddenStateEdge> Edges { get; init; }

    public Component Component(string id) =>
        Components.FirstOrDefault(c => c.Id == id)
        ?? throw new ContainerException($"system graph has no component '{id}'");

    public LogicalObject Object(string id) =>
        Objects.FirstOrDefault(o => o.Id == id)
        ?? throw new ContainerException($"system graph has no logical object '{id}'");
}

public sealed class Component
{
    public required string Id { get; init; }
    public required ComponentRole Role { get; init; }
    public required string SourceArtifact { get; init; }
    public required int NumLayers { get; init; }
    public required int HiddenSize { get; init; }

    /// <summary>Per-layer attention policy table. Absent means "no per-layer
    /// resolution recorded", which is honest only for components that do not
    /// carry one (perception towers today).</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<AttentionLayerPolicy>? Attention { get; init; }

    /// <summary>The resolved execution surface the generic runtime needs —
    /// every value judged at build time; an executor never defaults.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public ExecutionSurface? Execution { get; init; }

    /// <summary>Perception facts (modality/transform). Carried verbatim as
    /// opaque JSON; not executed by this build.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public JsonElement? Perception { get; init; }

    /// <summary>A speech generator's facts (tracks, prompt layout, codes per frame); null otherwise.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public JsonElement? Speech { get; init; }

    /// <summary>A block drafter's facts (null for any other component).</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public BlockDraftPolicy? BlockDraft { get; init; }
}

/// <summary>
/// A drafter that drafts a block of tokens in one pass from hidden states tapped out of the
/// model (a component's <see cref="Component.BlockDraft"/>). Its layers keep a windowed cache
/// of their own, filled from the taps of every position the model keeps; a draft runs the
/// token chosen last and <see cref="Block"/> − 1 mask tokens through them, and the model's own
/// head and a low-rank pair table pick one path through each row's best candidates.
/// </summary>
public sealed class BlockDraftPolicy
{
    /// <summary>Rows a draft runs: the token chosen last, then the mask tokens.</summary>
    public required int Block { get; init; }

    /// <summary>The token the rows after the first stand for.</summary>
    public required int MaskToken { get; init; }

    /// <summary>The model's layers whose mixer input (the gated residual's read, or the
    /// residual where a layer has none) is tapped, in the order the taps are concatenated.</summary>
    public required List<int> TapLayers { get; init; }

    /// <summary>Keys each query reaches back over, itself included.</summary>
    public required int Window { get; init; }

    public required int Heads { get; init; }
    public required int KvHeads { get; init; }
    public required int HeadDim { get; init; }
    public required int Intermediate { get; init; }

    /// <summary>The rotary base. Pair i of the turning channels turns by position ×
    /// theta^(−2i / <see cref="RotaryDim"/>).</summary>
    public required double RopeTheta { get; init; }

    /// <summary>The leading channels of each head that turn; all of them when null.</summary>
    public int? RotaryDim { get; init; }

    /// <summary>Whether a turning pair is two neighbouring channels rather than the two halves.</summary>
    public bool RopeInterleaved { get; init; }

    /// <summary>Whether the query projection gives each head a gate beside its queries (so it is
    /// twice the queries' width, laid out as the model's own gated attention), and each head's
    /// output is scaled by the gate's sigmoid.</summary>
    public bool OutputGate { get; init; }

    /// <summary>The attention scores' scale; 1/√<see cref="HeadDim"/> when null.</summary>
    public double? ScoreScale { get; init; }

    /// <summary>RMS norms' epsilon (each scales by its weight as stored).</summary>
    public required double NormEps { get; init; }

    /// <summary>Channels that share a per-row convolution tap.</summary>
    public required int ConvGroup { get; init; }

    /// <summary>Candidates a row offers the path, and the pair table's rank. Rank 0 is no pair
    /// table: each row's best candidate is its draft.</summary>
    public required int TopK { get; init; }
    public required int Rank { get; init; }
}

/// <summary>One layer's attention policy row — the sole authority for
/// span/window/position. The runtime reads this table; it never recomputes
/// layer patterns.</summary>
public sealed class AttentionLayerPolicy
{
    /// <summary>One of <see cref="LayerOperators"/>.</summary>
    public required string Operator { get; init; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public AttentionSpan? Span { get; init; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? Window { get; init; }

    public required PositionPolicy Position { get; init; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public HeadGeometry? Geometry { get; init; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public bool VFromK { get; init; }

    /// <summary>The layer has one projection for keys and values: each is the
    /// same K projection of the input, normalised (and, for keys, rotated) its
    /// own way. Not <see cref="VFromK"/>, which reuses the finished keys.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public bool SharedKvProjection { get; init; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DeclaredSpan { get; init; }
}

public sealed class HeadGeometry
{
    public required int HeadDim { get; init; }
    public required int NumKvHeads { get; init; }
}

/// <summary>A logical object: conceptual identity plus the physical traces
/// that bind it (source bindings) and the materialisations that realise it
/// (representations).</summary>
public sealed class LogicalObject
{
    public required string Id { get; init; }
    public required string Component { get; init; }
    public required ObjectKind Kind { get; init; }
    public List<SourceBinding> SourceBindings { get; init; } = new();
    public required List<Representation> Representations { get; init; }
}

/// <summary>The physical trace of an object: which artifact, under which
/// tensor prefix, how many tensors and payload bytes.</summary>
public sealed class SourceBinding
{
    public required string Artifact { get; init; }
    public required string TensorPrefix { get; init; }
    public required int Tensors { get; init; }
    public required long Bytes { get; init; }
}

public sealed class Representation
{
    public required string Encoding { get; init; }
    public required Fidelity Fidelity { get; init; }
}

/// <summary>Logical flow of residual states across a component boundary.
/// The edge is not the tensor: the fusion projector implementing its
/// consumer side is a separate tensor object.</summary>
public sealed class HiddenStateEdge
{
    public required string ProducerComponent { get; init; }
    public required List<int> ProducerLayers { get; init; }
    public required string ConsumerComponent { get; init; }
    public required string ConsumerObject { get; init; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? BlockSize { get; init; }
}