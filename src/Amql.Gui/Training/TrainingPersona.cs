using System.Globalization;
using System.IO;

namespace Amql.Gui.Training;

// The Train page's Persona group (docs/persona-vectors.md, section 5, "The Train page gains a Persona group"), without
// any UI; the tests compile this file with TrainingModel.cs.
//
// ── The binding to `amql-cli train --persona`, in one place ──────────────────────────────────────────────────────────
// Every option name Studio writes, reads back, checks or sends to a server is in PersonaTrainOptions below and nowhere
// else; they are the trainer's (src/Amql.Cli/Program.TrainPersona.cs, PersonaOptionNames), and a test holds the two
// lists equal. The log lines Studio reads (persona-start, persona-eval, persona-drift) are read in PersonaReadings.cs.

/// <summary>The option names of <c>train --persona</c> (section 5), as the trainer takes them. The one place they are
/// written down in Studio.</summary>
public static class PersonaTrainOptions
{
    /// <summary><c>--persona &lt;spec.persona.json&gt;</c>: the spec the run creates and holds.</summary>
    public const string Spec = "--persona";

    /// <summary><c>--persona-mode pin|counter|data|teacher</c>.</summary>
    public const string Mode = "--persona-mode";

    /// <summary><c>--persona-share &lt;(0, 1]&gt;</c>: the share of a step's micro-batches that are persona batches (default a quarter).</summary>
    public const string Share = "--persona-share";

    /// <summary><c>--persona-gate</c>: a checkpoint is eligible for best/ only when every trait is inside its band.</summary>
    public const string Gate = "--persona-gate";

    /// <summary><c>--persona-lambda</c>: the activation loss's weight.</summary>
    public const string Lambda = "--persona-lambda";

    /// <summary><c>--persona-mu</c>: the behaviour (distillation) term's weight.</summary>
    public const string Mu = "--persona-mu";

    /// <summary><c>--persona-taps 12,18</c>: where the activation loss reads (a list of taps; default each trait's best).</summary>
    public const string Taps = "--persona-taps";

    /// <summary><c>--persona-hold offset|loss|both|none</c>: how held traits are held.</summary>
    public const string Hold = "--persona-hold";

    /// <summary><c>--persona-hold-gain</c> (κ) and <c>--persona-hold-max</c> (β max): the hold controller.</summary>
    public const string HoldGain = "--persona-hold-gain";

    public const string HoldMax = "--persona-hold-max";

    /// <summary><c>--persona-measure-every</c>: steps between held-out measurements (and the hold controller's updates).</summary>
    public const string MeasureEvery = "--persona-measure-every";

    /// <summary><c>--persona-max-tokens</c>: the longest greedy reply an anchor is answered with (default 64).</summary>
    public const string MaxTokens = "--persona-max-tokens";

    /// <summary><c>--persona-teacher-scale (0, 1]</c> and <c>--persona-samples</c>: mode teacher's steering scale and
    /// rollouts a prompt.</summary>
    public const string TeacherScale = "--persona-teacher-scale";

    public const string Samples = "--persona-samples";

    /// <summary><c>--persona-data &lt;file&gt;</c>: mode <c>data</c>'s sequences (from <c>persona generate</c>).</summary>
    public const string Data = "--persona-data";

    /// <summary>The modes, in the order the page offers them.</summary>
    public static readonly IReadOnlyList<string> Modes = ["counter", "pin", "data", "teacher"];

    /// <summary>The ways a held trait is held.</summary>
    public static readonly IReadOnlyList<string> HoldModes = ["offset", "loss", "both", "none"];

    /// <summary>Every option, for the remote allow-list and the round trip (the two that name a path are uploaded or left
    /// out by a server: <see cref="Spec"/> and <see cref="Data"/>).</summary>
    public static readonly IReadOnlyList<string> All =
        [Spec, Mode, Share, Gate, Lambda, Mu, Taps, Hold, HoldGain, HoldMax, MeasureEvery, MaxTokens, Data, TeacherScale, Samples];

    /// <summary>The options a server's <c>/amql/training</c> takes in a run's arguments (section 5, "Remote runs"): every
    /// persona option but the two paths and mode teacher's two; the spec goes up with the data and the server adds
    /// <c>--persona</c> (and <c>--confine</c>) itself. Mode <c>teacher</c> stays local, as <c>--teacher</c> does (the
    /// server refuses it).</summary>
    public static readonly IReadOnlySet<string> Remote = new HashSet<string>(StringComparer.Ordinal)
    {
        Mode, Share, Gate, Lambda, Mu, Taps, Hold, HoldGain, HoldMax, MeasureEvery, MaxTokens,
    };

    /// <summary>True: <c>amql-cli train</c> takes <c>--persona</c>. Kept as a switch (an older CLI ignores options it
    /// does not know, so a run would train without the persona and not say so): while false the group is disabled with
    /// <see cref="NotYet"/> and a run with it on is refused (as a server refuses one).</summary>
    public static bool TrainerTakesPersona { get; set; } = true;

    /// <summary>Why the group is off while <see cref="TrainerTakesPersona"/> is false.</summary>
    public const string NotYet = "Not available yet: amql-cli train does not take --persona (the persona training loss is not built). " +
        "The Persona page measures, bakes and flags meanwhile.";
}

/// <summary>The Persona group's settings. Off, it adds nothing to the command line; on, a setting left empty leaves the
/// spec's own <c>train</c> defaults (and the CLI's) in force.</summary>
public sealed class PersonaTrainingSettings
{
    public bool Enabled { get; set; }

    /// <summary>The spec file.</summary>
    public string Spec { get; set; } = string.Empty;

    /// <summary>pin, counter, data or teacher; empty for the trainer's default (pin).</summary>
    public string Mode { get; set; } = string.Empty;

    /// <summary>The persona micro-batches' share of a step; null for the trainer's default (a quarter).</summary>
    public double? Share { get; set; }

    /// <summary><b>Only keep checkpoints inside the boundaries</b>.</summary>
    public bool Gate { get; set; }

    /// <summary>Mode data's sequences (persona generate's output); required for that mode.</summary>
    public string Data { get; set; } = string.Empty;

    public double? Lambda { get; set; }

    public double? Mu { get; set; }

    public string Taps { get; set; } = string.Empty;

    /// <summary>offset, loss, both or none; empty for the trainer's default (both).</summary>
    public string Hold { get; set; } = string.Empty;

    /// <summary>The hold controller's gain (κ) and limit (β max); null for the trainer's defaults.</summary>
    public double? HoldGain { get; set; }

    public double? HoldMax { get; set; }

    public int? MeasureEvery { get; set; }

    /// <summary>The longest greedy anchor reply; null for the trainer's default.</summary>
    public int? MaxTokens { get; set; }

    /// <summary>Mode teacher's steering scale, in (0, 1], and rollouts a prompt; null for the trainer's defaults.</summary>
    public double? TeacherScale { get; set; }

    public int? Samples { get; set; }

    public PersonaTrainingSettings Clone() => (PersonaTrainingSettings)MemberwiseClone();
}

/// <summary>The Persona group's arguments, their reading back and what is wrong with them.</summary>
public static class TrainingPersona
{
    private static string Num(double v) => TrainingArguments.Number(v);

    /// <summary>The arguments the group adds to <c>train</c> (none when it is off).</summary>
    public static List<string> Arguments(PersonaTrainingSettings p)
    {
        var a = new List<string>();
        if (!p.Enabled)
        {
            return a;
        }
        void Add(string option, string value)
        {
            a.Add(option);
            a.Add(value);
        }
        Add(PersonaTrainOptions.Spec, p.Spec.Trim());
        if (p.Mode.Trim().Length > 0) Add(PersonaTrainOptions.Mode, p.Mode.Trim());
        if (p.Share is { } share) Add(PersonaTrainOptions.Share, Num(share));
        if (p.Mode.Trim() == "data" && p.Data.Trim().Length > 0) Add(PersonaTrainOptions.Data, p.Data.Trim());
        if (p.Lambda is { } lambda) Add(PersonaTrainOptions.Lambda, Num(lambda));
        if (p.Mu is { } mu) Add(PersonaTrainOptions.Mu, Num(mu));
        if (p.Taps.Trim().Length > 0) Add(PersonaTrainOptions.Taps, p.Taps.Trim());
        if (p.Hold.Trim().Length > 0) Add(PersonaTrainOptions.Hold, p.Hold.Trim());
        if (p.HoldGain is { } gain) Add(PersonaTrainOptions.HoldGain, Num(gain));
        if (p.HoldMax is { } max) Add(PersonaTrainOptions.HoldMax, Num(max));
        if (p.MeasureEvery is { } every) Add(PersonaTrainOptions.MeasureEvery, every.ToString(CultureInfo.InvariantCulture));
        if (p.MaxTokens is { } tokens) Add(PersonaTrainOptions.MaxTokens, tokens.ToString(CultureInfo.InvariantCulture));
        if (p.Mode.Trim() == "teacher")
        {
            if (p.TeacherScale is { } scale) Add(PersonaTrainOptions.TeacherScale, Num(scale));
            if (p.Samples is { } samples) Add(PersonaTrainOptions.Samples, samples.ToString(CultureInfo.InvariantCulture));
        }
        if (p.Gate) a.Add(PersonaTrainOptions.Gate);
        return a;
    }

    /// <summary>
    /// Reads one persona option of a <c>train</c> command line into <paramref name="p"/> (the inverse of
    /// <see cref="Arguments"/>): true when <paramref name="option"/> was one, taking its value from <paramref name="next"/>.
    /// Options the group has no field for are left to the caller (they stay in the extra arguments).
    /// </summary>
    public static bool TryParse(PersonaTrainingSettings p, string option, Func<string> next)
    {
        static double D(string v) => double.Parse(v, NumberStyles.Float, CultureInfo.InvariantCulture);
        static int I(string v) => int.Parse(v, NumberStyles.Integer, CultureInfo.InvariantCulture);
        switch (option)
        {
            case PersonaTrainOptions.Spec: p.Enabled = true; p.Spec = next(); return true;
            case PersonaTrainOptions.Mode: p.Mode = next(); return true;
            case PersonaTrainOptions.Share: p.Share = D(next()); return true;
            case PersonaTrainOptions.Gate: p.Gate = true; return true;
            case PersonaTrainOptions.Data: p.Data = next(); return true;
            case PersonaTrainOptions.Lambda: p.Lambda = D(next()); return true;
            case PersonaTrainOptions.Mu: p.Mu = D(next()); return true;
            case PersonaTrainOptions.Taps: p.Taps = next(); return true;
            case PersonaTrainOptions.Hold: p.Hold = next(); return true;
            case PersonaTrainOptions.HoldGain: p.HoldGain = D(next()); return true;
            case PersonaTrainOptions.HoldMax: p.HoldMax = D(next()); return true;
            case PersonaTrainOptions.MeasureEvery: p.MeasureEvery = I(next()); return true;
            case PersonaTrainOptions.MaxTokens: p.MaxTokens = I(next()); return true;
            case PersonaTrainOptions.TeacherScale: p.TeacherScale = D(next()); return true;
            case PersonaTrainOptions.Samples: p.Samples = I(next()); return true;
            default: return false;
        }
    }

    /// <summary>What stops a run with the group on (section 5's refusals that Studio can see before the trainer does).</summary>
    public static List<string> Problems(TrainingSettings s)
    {
        var problems = new List<string>();
        var p = s.Persona;
        if (!p.Enabled)
        {
            return problems;
        }
        if (!PersonaTrainOptions.TrainerTakesPersona)
        {
            problems.Add("Turn the Persona group off. " + PersonaTrainOptions.NotYet);
            return problems;
        }
        string spec = p.Spec.Trim();
        if (spec.Length == 0)
        {
            problems.Add("Choose the persona spec the run creates and holds (the Persona page makes one).");
        }
        else if (!File.Exists(spec))
        {
            problems.Add($"The persona spec does not exist: {spec}");
        }
        else
        {
            try
            {
                var loaded = Amql.Persona.PersonaSpec.Load(spec);
                Amql.Persona.PersonaRules.EnsureBuiltins(loaded);
                foreach (string refusal in Amql.Persona.PersonaRules.Validate(loaded).Refusals)
                {
                    problems.Add("The persona spec is refused: " + refusal);
                }
                if (loaded.Vectors?.Sha256 is not { Length: > 0 })
                {
                    problems.Add("The persona spec has no extracted vectors yet: extract them on the Persona page first (training reads the vectors extraction recorded).");
                }
            }
            catch (Exception e) when (e is Amql.Persona.PersonaSpecException or IOException or UnauthorizedAccessException)
            {
                problems.Add($"The persona spec {spec} does not load: {e.Message}");
            }
        }
        string mode = p.Mode.Trim();
        if (mode.Length > 0 && !PersonaTrainOptions.Modes.Contains(mode))
        {
            problems.Add("The persona mode is pin, counter, data or teacher.");
        }
        if (p.Hold.Trim().Length > 0 && !PersonaTrainOptions.HoldModes.Contains(p.Hold.Trim()))
        {
            problems.Add("Holding is offset, loss, both or none.");
        }
        if (p.Share is { } share && !(share > 0 && share <= 1))
        {
            problems.Add("The persona share of a step is more than 0 and at most 1.");
        }
        if (p.MeasureEvery is < 1)
        {
            problems.Add("Measure every is at least 1 step.");
        }
        if (p.Taps.Trim().Length > 0 && !p.Taps.Split(',').All(t => int.TryParse(t.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int tap) && tap >= 0))
        {
            problems.Add("The persona taps are a list of tap numbers, e.g. 12,18 (empty for each trait's best).");
        }
        if (p.HoldGain is < 0 || p.HoldMax is < 0 || p.MaxTokens is < 1)
        {
            problems.Add("The hold's gain and limit are 0 or more, and the longest anchor reply at least 1 token.");
        }
        if (mode == "teacher" && (p.TeacherScale is { } ts && !(ts > 0 && ts <= 1) || p.Samples is < 1))
        {
            problems.Add("Mode teacher's scale is more than 0 and at most 1, and its samples at least 1.");
        }
        if (mode == "data")
        {
            if (p.Data.Trim().Length == 0)
            {
                problems.Add("Mode data trains on the persona's own sequences: choose the file persona generate wrote (Generate data on the Persona page).");
            }
            else if (!File.Exists(p.Data.Trim()))
            {
                problems.Add($"The persona data file does not exist: {p.Data.Trim()}");
            }
            else if (Amql.Persona.ExtractionOnly.MarkedFolder(p.Data.Trim()) is { } marked)
            {
                problems.Add($"{p.Data.Trim()} is in {marked}, which holds replies written only to extract a trait; it is never training data (rule 6).");
            }
        }
        if (mode == "teacher")
        {
            if (s.OnPolicy)
            {
                problems.Add("Persona mode teacher cannot be combined with a teacher of another model: clear the teacher, or choose another mode.");
            }
            if (s.Classifying)
            {
                problems.Add("Persona mode teacher cannot be combined with classifying the data: choose pin, counter or data, or switch classification off.");
            }
            if (!s.IsLocal)
            {
                problems.Add("Persona mode teacher is for runs on this computer, as a teacher is: a server does not take it.");
            }
        }
        if (TrainingArguments.List(s.TpLocal).Count > 0 || TrainingArguments.List(s.TpNodes).Count > 0)
        {
            problems.Add("A persona run trains on one device for now (tensor parallelism is refused in the first version): leave Devices and Nodes empty.");
        }
        return problems;
    }

    /// <summary>What stops the group's settings on a server, beyond <see cref="Problems"/>.</summary>
    public static List<string> RemoteProblems(TrainingSettings s)
    {
        var problems = new List<string>();
        if (s.Persona.Enabled && s.Persona.Mode.Trim() == "data")
        {
            problems.Add("Persona mode data reads a data file of its own, which a server does not take yet: choose pin or counter for a run on a server.");
        }
        return problems;
    }
}
