namespace Amql.MicroModel;

// Ported from Ariadne.MicroModel (Claude-ResponsiveMicroAI.md §3.1–3.2): the design of
// micromodels as an immutable descriptor + artifact + feature schema is Ariadne's.

/// <summary>
/// Immutable descriptor of one version of a micromodel: what it is called, which runtime runs it,
/// the feature schema it was trained against (the hash is the interlock, §3.4), its shape, and
/// the content address of its artifact. A version is never edited in place: a new one is made.
/// </summary>
/// <param name="ModelKey">Stable identity, e.g. <c>reflex.cartpole.controller</c>.</param>
/// <param name="Version">Immutable version number (1, 2, …).</param>
/// <param name="Runtime">Which runtime executes it.</param>
/// <param name="FeatureSchemaId">The schema's id, e.g. <c>cartpole.v1</c>.</param>
/// <param name="FeatureSchemaHash">The <see cref="Amql.MicroModel.FeatureSchemaHash"/> the model was trained against.</param>
/// <param name="InputDimension">Length of a feature vector.</param>
/// <param name="OutputDimension">Length of an output vector.</param>
/// <param name="OutputKind">How outputs are read.</param>
/// <param name="ArtifactUri">Where the artifact lives (null when the runtime keeps its state in the descriptor).</param>
/// <param name="ArtifactSha256">Content address (lower-case hex SHA-256) of the artifact, or null.</param>
/// <param name="ArtifactBytes">Artifact length in bytes (0 when none).</param>
/// <param name="MaxStalenessHours">§6.4: a local copy with no manifest contact for longer is Unavailable. 0 or less: unbounded.</param>
/// <param name="DecisionThreshold">BinaryGate only: the score at or above which the gate fires.</param>
public sealed record MicroModelDescriptor(
    string ModelKey,
    int Version,
    MicroModelRuntime Runtime,
    string FeatureSchemaId,
    string FeatureSchemaHash,
    int InputDimension,
    int OutputDimension,
    MicroModelOutputKind OutputKind,
    string? ArtifactUri,
    string? ArtifactSha256,
    long ArtifactBytes,
    int MaxStalenessHours,
    double? DecisionThreshold);

/// <summary>Execution runtime of a micromodel.</summary>
public enum MicroModelRuntime
{
    /// <summary>Exact-signature lookup table: deterministic, auditable, free.</summary>
    RuleTable,

    /// <summary>A small feed-forward network that can grow hidden layers and learns online (CPU or GPU).</summary>
    AdaptiveMlp,
}

/// <summary>How a micromodel's output vector is read.</summary>
public enum MicroModelOutputKind
{
    /// <summary>One score in [0, 1] (a sigmoid output); fires at or above the decision threshold.</summary>
    BinaryGate,

    /// <summary>A vector of scores (e.g. one per action).</summary>
    Scores,

    /// <summary>Continuous values (regression / control outputs).</summary>
    Continuous,
}

/// <summary>A prediction. Pure data.</summary>
/// <param name="Score">BinaryGate: the gate's score in [0, 1]. Continuous / Scores: the first output.</param>
/// <param name="Scores">The whole output vector for Scores and Continuous models with more than one output; null otherwise.</param>
/// <param name="Fired">BinaryGate: score at or above the decision threshold.</param>
/// <param name="Confidence">How sure the runtime is (RuleTable: 1 for a gated hit, 0 for a miss).</param>
/// <param name="ElapsedTicks">Stopwatch ticks spent predicting.</param>
public readonly record struct MicroModelPrediction(
    float Score,
    float[]? Scores,
    bool Fired,
    float Confidence,
    long ElapsedTicks);
