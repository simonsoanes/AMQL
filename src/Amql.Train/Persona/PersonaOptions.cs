namespace Amql.Train;

/// <summary>How a persona's micro-batches train (docs/persona-vectors.md, section 4, "How they combine").</summary>
public enum PersonaMode
{
    /// <summary>Anchors: the activation loss alone (a pass that stops at its top tap); holds by offset.</summary>
    Pin,

    /// <summary>Anchors: cross-entropy on the base's own replies with the persona's shift subtracted (C′), and the
    /// activation loss read on a pass with nothing added; holds by offset.</summary>
    Counter,

    /// <summary>The steered base's replies made beforehand (B′, <c>persona generate</c>): cross-entropy and the
    /// activation loss in its absolute form; holds by offset.</summary>
    Data,

    /// <summary>On-policy distillation from the base steered by the persona (B), the activation loss in its absolute
    /// form on the student's samples, and the anchors as in <see cref="Pin"/>.</summary>
    Teacher,
}

/// <summary>How held traits are held (<c>--persona-hold</c>).</summary>
public enum PersonaHold
{
    /// <summary>The preventative offset (C) on the run's own chat-shaped data and the activation loss (A).</summary>
    Both,

    /// <summary>The offset alone: held traits carry no weight in the activation loss (they are still measured).</summary>
    Offset,

    /// <summary>The activation loss alone: no offset.</summary>
    Loss,

    /// <summary>Neither: held traits are only measured.</summary>
    None,
}

/// <summary>
/// <c>train --persona</c>'s settings, saved with the run. Fixed when a run starts: the spec's hash, the vectors' hash,
/// the mode, the taps, the share and the rows. May change on resume: λ, μ, the hold gain and its limit, the
/// measuring interval and the gate (docs/persona-vectors.md, section 5).
/// </summary>
public sealed class PersonaOptions
{
    /// <summary>The spec's path when the run started (read again on resume).</summary>
    public string Spec { get; set; } = "";

    /// <summary>The spec's hash (<c>PersonaSpec.Hash</c>): what the persona is; its bands are outside it.</summary>
    public string SpecHash { get; set; } = "";

    /// <summary>The SHA-256 of the vectors file.</summary>
    public string VectorsHash { get; set; } = "";

    /// <summary>A hash of the trainable weights the run started from (taken at step 0): the base projections and
    /// anchors are that model's, so a store taken from other weights is refused.</summary>
    public string? StartWeights { get; set; }

    /// <summary>The frozen base under the run (the container's weights and a starting patch, as the command line hashes
    /// them), in the base projections store's key with <see cref="StartWeights"/>; null when the caller gives none.</summary>
    public string? BaseWeights { get; set; }

    public PersonaMode Mode { get; set; } = PersonaMode.Pin;

    /// <summary>Persona micro-batches a step: this share of <c>--accumulate</c>, at least one.</summary>
    public double Share { get; set; } = 0.25;

    /// <summary>λ: the activation loss's weight (and the floor's).</summary>
    public double Lambda { get; set; } = 1.0;

    /// <summary>μ: the weight of the persona's cross-entropy (counter, data) or reverse KL (teacher).</summary>
    public double Mu { get; set; } = 1.0;

    /// <summary>The loss taps (tap ids, visits counted from 0), resolved from the spec when the run started.</summary>
    public List<int> LossTaps { get; set; } = new();

    public PersonaHold Hold { get; set; } = PersonaHold.Both;

    /// <summary>κ: how far each measurement moves a held trait's offset, β ← clamp(β + κ·(z − c), ±β_max).</summary>
    public double HoldGain { get; set; } = 0.5;

    /// <summary>β_max, in gap units.</summary>
    public double HoldMax { get; set; } = 2.0;

    /// <summary>Held-out measurement every this many steps (0: at evaluations and the end only).</summary>
    public int MeasureEvery { get; set; } = 10;

    /// <summary><c>--persona-gate</c>: a checkpoint is eligible for <c>best/</c> only with every trait inside its accepted
    /// band on the held-out persona prompts.</summary>
    public bool Gate { get; set; }

    /// <summary>Mode data: the steered base's replies (<c>--persona-data</c>).</summary>
    public string? Data { get; set; }

    /// <summary>Mode teacher: the teacher is the base steered to this share of the persona's targets (s ≤ 1;
    /// docs/persona-vectors.md, "The teacher's scale").</summary>
    public double TeacherScale { get; set; } = 1;

    /// <summary>Mode teacher: continuations drawn from each persona prompt.</summary>
    public int Samples { get; set; } = 4;

    /// <summary>Most tokens of a reply: the anchors' replies, and mode teacher's continuations.</summary>
    public int MaxNewTokens { get; set; } = 64;
}

/// <summary>Where a persona run stands, saved in <c>state.json</c> (null without <c>--persona</c>).</summary>
public sealed class PersonaState
{
    // The dictionaries keep the ordinal comparer when read back from state.json (the serializer makes new ones).
    private SortedDictionary<string, double> _beta = new(StringComparer.Ordinal);
    private SortedDictionary<string, int> _lastInside = new(StringComparer.Ordinal);
    private SortedDictionary<string, double?[]> _bands = new(StringComparer.Ordinal);

    /// <summary>Each held trait's offset β (gap units), set by the controller.</summary>
    public SortedDictionary<string, double> Beta { get => _beta; set => _beta = new(value, StringComparer.Ordinal); }

    /// <summary>The last step at which each trait was inside its accepted band on the held-out persona prompts.</summary>
    public SortedDictionary<string, int> LastInside { get => _lastInside; set => _lastInside = new(value, StringComparer.Ordinal); }

    /// <summary>Moved traits that have reached their band once (a later exit is drift).</summary>
    public List<string> Arrived { get; set; } = new();

    /// <summary>The accepted bands the run last used, [min, max] (null: open): a resume with others logs
    /// <c>persona-bounds</c>.</summary>
    public SortedDictionary<string, double?[]> Bands { get => _bands; set => _bands = new(value, StringComparer.Ordinal); }

    /// <summary>Whether every trait was inside its band at the last measurement (the gate).</summary>
    public bool Inside { get; set; }

    /// <summary>The step of the last measurement.</summary>
    public int MeasuredAt { get; set; } = -1;

    /// <summary>Chat-shaped data micro-batches (where a hold's offset acts) since the controller last stepped.</summary>
    public int ChatSince { get; set; }
}
