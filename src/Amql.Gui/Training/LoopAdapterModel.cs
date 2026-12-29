using System.Globalization;
using System.IO;
using System.Text.Json.Nodes;

namespace Amql.Gui.Training;

// The "Train loop adapter" pipeline stage without any UI: its form, the amql-cli train-loop command line the form
// becomes (the contract in docs/loop-adapter-training.md, "The command line"), what stops it from starting, and what a
// run leaves in its folder (loop_training.json). LoopAdapterSession runs the command; the pipeline and the tests compile
// this file.

/// <summary>The stage's form. A number left empty (null) is amql-cli's own default, so the command line carries only
/// what was changed.</summary>
public sealed class LoopAdapterSettings
{
    /// <summary>The model container (its weights stay frozen; the adapter is written into its adapters folder).</summary>
    public string Container { get; set; } = string.Empty;

    /// <summary>The adapter's name (<c>--name</c>).</summary>
    public string Name { get; set; } = string.Empty;

    /// <summary>Training text: .jsonl files or folders of them (<c>--data</c>, once each).</summary>
    public List<string> DataFiles { get; set; } = new();

    /// <summary>Held-out rows (<c>--holdout</c>); empty to hold out the last rows of the data.</summary>
    public string HeldOut { get; set; } = string.Empty;

    public int? HeldOutRows { get; set; }
    public int? LoopStart { get; set; }
    public int? LoopEnd { get; set; }
    public int? EntryRank { get; set; }
    public int? MixerRank { get; set; }

    /// <summary>Layers a mixer runs before, comma-separated, or <c>none</c>; empty for the default.</summary>
    public string Mixers { get; set; } = string.Empty;

    public int? Slots { get; set; }

    /// <summary>Pass counts drawn per micro-batch, comma-separated; empty for the default (2,3).</summary>
    public string Passes { get; set; } = string.Empty;

    public int? Steps { get; set; }
    public double? LearningRate { get; set; }
    public int? Warmup { get; set; }
    public double? MinLearningRate { get; set; }
    public int? SequenceTokens { get; set; }
    public int? Accumulate { get; set; }
    public double? KlWeight { get; set; }
    public double? StopWeight { get; set; }
    public int? TopK { get; set; }
    public double? Focal { get; set; }

    /// <summary>Token ids the stop hazard counts, comma-separated; empty for the model's end tokens.</summary>
    public string StopTokens { get; set; } = string.Empty;

    public int? EvalEvery { get; set; }
    public int? AbortStep { get; set; }
    public double? AbortGain { get; set; }

    /// <summary>Where the adapter is written (<c>--out</c>); empty for the container's <c>adapters/loops/&lt;name&gt;</c>.</summary>
    public string Out { get; set; } = string.Empty;

    /// <summary>The run folder (<c>--run</c>): in a pipeline, a fresh folder in the stage's own.</summary>
    public string RunDirectory { get; set; } = string.Empty;

    public int? Seed { get; set; }
    public double? GpuMemory { get; set; }
    public bool Cpu { get; set; }

    /// <summary><c>--check</c>: the written adapter's held-out losses through the inference runtime, beside the trainer's.</summary>
    public bool Check { get; set; }

    public LoopAdapterSettings Clone()
    {
        var copy = (LoopAdapterSettings)MemberwiseClone();
        copy.DataFiles = new List<string>(DataFiles);
        return copy;
    }
}

/// <summary>What a loop adapter stage keeps in pipeline.json.</summary>
public sealed class LoopAdapterPageSettings
{
    public LoopAdapterSettings Form { get; set; } = new();
}

/// <summary>The <c>amql-cli train-loop</c> command line of a form, as docs/loop-adapter-training.md fixes it.</summary>
public static class LoopAdapterCommand
{
    public const string Command = "train-loop";

    /// <summary>amql-cli has <c>train-loop</c> (phase B). Kept so a build without it can turn the stage off again.</summary>
    public const bool Available = true;

    /// <summary>What the stage says while <see cref="Available"/> is false.</summary>
    public const string NotYet =
        "amql-cli has no train-loop yet: it arrives with phase B of the loop adapter work (docs/loop-adapter-training.md). " +
        "The stage keeps its settings and shows the command it will run, but cannot start until then.";

    private static string Num(double v) => TrainingArguments.Number(v);

    private static string Int(int v) => v.ToString(CultureInfo.InvariantCulture);

    /// <summary>The arguments after <c>train-loop</c>.</summary>
    public static List<string> Arguments(LoopAdapterSettings s)
    {
        var a = new List<string> { s.Container.Trim(), "--name", s.Name.Trim() };
        foreach (var file in s.DataFiles.Select(f => f.Trim()).Where(f => f.Length > 0))
        {
            a.AddRange(["--data", file]);
        }
        void Text(string option, string value)
        {
            if (value.Trim().Length > 0)
            {
                a.AddRange([option, value.Trim()]);
            }
        }
        void Whole(string option, int? value)
        {
            if (value is { } v)
            {
                a.AddRange([option, Int(v)]);
            }
        }
        void Real(string option, double? value)
        {
            if (value is { } v)
            {
                a.AddRange([option, Num(v)]);
            }
        }
        Text("--holdout", s.HeldOut);
        Whole("--holdout-rows", s.HeldOutRows);
        Whole("--loop-start", s.LoopStart);
        Whole("--loop-end", s.LoopEnd);
        Whole("--entry-rank", s.EntryRank);
        Whole("--mixer-rank", s.MixerRank);
        Text("--mixers", Compact(s.Mixers));
        Whole("--slots", s.Slots);
        Text("--passes", Compact(s.Passes));
        Whole("--steps", s.Steps);
        Real("--lr", s.LearningRate);
        Whole("--warmup", s.Warmup);
        Real("--min-lr", s.MinLearningRate);
        Whole("--seq", s.SequenceTokens);
        Whole("--accumulate", s.Accumulate);
        Real("--kl", s.KlWeight);
        Real("--stop", s.StopWeight);
        Whole("--top-k", s.TopK);
        Real("--focal", s.Focal);
        Text("--stop-tokens", Compact(s.StopTokens));
        Whole("--eval-every", s.EvalEvery);
        Whole("--abort-step", s.AbortStep);
        Real("--abort-gain", s.AbortGain);
        Text("--out", s.Out);
        Text("--run", s.RunDirectory);
        Whole("--seed", s.Seed);
        Real("--gpu-memory", s.GpuMemory);
        if (s.Cpu)
        {
            a.Add("--cpu");
        }
        if (s.Check)
        {
            a.Add("--check");
        }
        return a;
    }

    /// <summary>The arguments that continue the run in <paramref name="runDirectory"/> (the form must match it).</summary>
    public static List<string> Resume(LoopAdapterSettings s, string runDirectory)
    {
        var copy = s.Clone();
        copy.RunDirectory = runDirectory;
        var a = Arguments(copy);
        a.Add("--resume");
        return a;
    }

    /// <summary>The whole command line as text, for showing and copying.</summary>
    public static string CommandLine(IEnumerable<string> arguments) =>
        "amql-cli " + Command + " " + string.Join(' ', arguments.Select(a =>
            a.Length == 0 || a.Any(char.IsWhiteSpace) || a.Contains('"') ? "\"" + a.Replace("\"", "\\\"") + "\"" : a));

    /// <summary>A comma list without its spaces ("15, 19" → "15,19"); <c>none</c> kept as it is.</summary>
    private static string Compact(string text) =>
        string.Join(',', text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries));

    /// <summary>A comma list of whole numbers, or null when it is not one.</summary>
    public static List<int>? Numbers(string text)
    {
        var list = new List<int>();
        foreach (var part in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (!int.TryParse(part, NumberStyles.Integer, CultureInfo.InvariantCulture, out int n))
            {
                return null;
            }
            list.Add(n);
        }
        return list;
    }

    public static bool IsName(string name) =>
        name.Length > 0 && name != "." && name != ".." && name.All(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '_' or '.');

    /// <summary>What is wrong with the form, in words (empty when amql-cli would take it). The CLI checks again,
    /// against the model; this only catches what the form alone shows.</summary>
    public static List<string> Problems(LoopAdapterSettings s)
    {
        var p = new List<string>();
        if (s.Container.Trim().Length == 0)
        {
            p.Add("choose the model container.");
        }
        if (s.Name.Trim().Length == 0)
        {
            p.Add("give the adapter a name.");
        }
        else if (!IsName(s.Name.Trim()))
        {
            p.Add("the adapter's name takes letters, digits, '-', '_' and '.' only.");
        }
        if (!s.DataFiles.Any(f => f.Trim().Length > 0))
        {
            p.Add("add training data (.jsonl files or folders).");
        }
        if (s.LoopStart is < 0 || s.LoopEnd is < 1)
        {
            p.Add("the loop's layers cannot be negative.");
        }
        if (s.LoopStart is { } start && s.LoopEnd is { } end && end <= start)
        {
            p.Add("the loop's end layer must come after its start.");
        }
        if (s.EntryRank is < 1 || s.MixerRank is < 1)
        {
            p.Add("a rank is at least 1.");
        }
        if (s.Slots is < 1)
        {
            p.Add("there is at least one gate slot.");
        }
        string mixers = s.Mixers.Trim();
        if (mixers.Length > 0 && !mixers.Equals("none", StringComparison.OrdinalIgnoreCase))
        {
            if (Numbers(mixers) is not { } layers)
            {
                p.Add("mixer layers are whole numbers separated by commas, or 'none'.");
            }
            else if (layers.Distinct().Count() != layers.Count)
            {
                p.Add("a mixer layer is named twice.");
            }
            else if (s.LoopStart is { } a && s.LoopEnd is { } b && layers.FirstOrDefault(l => l < a || l >= b, -1) is var outside and >= 0)
            {
                p.Add($"mixer layer {outside} is outside the loop.");
            }
        }
        if (s.Passes.Trim().Length > 0)
        {
            int most = (s.Slots ?? 7) + 1;
            if (Numbers(s.Passes) is not { Count: > 0 } passes)
            {
                p.Add("the pass set is whole numbers separated by commas (2,3).");
            }
            else if (passes.Any(n => n < 2 || n > most))
            {
                p.Add($"each pass count is 2 to {most} (the slots + 1).");
            }
        }
        if (s.StopTokens.Trim().Length > 0 && Numbers(s.StopTokens) is null)
        {
            p.Add("stop tokens are token ids separated by commas.");
        }
        if (s.Steps is < 1 || s.Warmup is < 0 || s.SequenceTokens is < 1 || s.Accumulate is < 1 || s.TopK is < 1 || s.EvalEvery is < 1
            || s.AbortStep is < 0 || s.HeldOutRows is < 1)
        {
            p.Add("steps, sequence tokens, accumulation, top-k, held-out rows and the report interval are at least 1 (warm-up and the abort step at least 0).");
        }
        if (s.LearningRate is <= 0 || s.MinLearningRate is < 0 or > 1 || s.KlWeight is < 0 || s.StopWeight is < 0 || s.Focal is < 0 || s.GpuMemory is <= 0)
        {
            p.Add("the rate is above 0, the cosine floor 0 to 1, and the loss weights, focal γ and GPU memory not negative.");
        }
        return p;
    }

    /// <summary>Why the stage cannot start now: the missing command first, then the form's problems; null when it can.</summary>
    public static string? Refusal(LoopAdapterSettings s)
    {
#pragma warning disable CS0162 // Available is a constant until phase B
        if (!Available)
        {
            return NotYet;
        }
        var problems = Problems(s);
        return problems.Count > 0 ? string.Join(Environment.NewLine, problems) : null;
#pragma warning restore CS0162
    }

    /// <summary>The adapter folder the run writes: <c>--out</c>, else the container's <c>adapters/loops/&lt;name&gt;</c>.</summary>
    public static string AdapterFolder(LoopAdapterSettings s) =>
        s.Out.Trim().Length > 0 ? s.Out.Trim() : Path.Combine(s.Container.Trim(), "adapters", "loops", s.Name.Trim());
}

/// <summary>One held-out report: the loss a token at 1, 2 and 3 passes.</summary>
public sealed record LoopHeldOut(long Step, double Nll1, double? Nll2, double? Nll3)
{
    public double? Gain2 => Nll2 is { } n ? Nll1 - n : null;
}

/// <summary>What <c>loop_training.json</c> in a run folder says.</summary>
public sealed record LoopTrainingRecord(string State, long Step, long Steps, string? Message, IReadOnlyList<LoopHeldOut> HeldOut, string? Adapter)
{
    public LoopHeldOut? Latest => HeldOut.Count > 0 ? HeldOut[^1] : null;
}

/// <summary>Reads what a train-loop run leaves in its folder.</summary>
public static class LoopAdapterRuns
{
    public const string FileName = "loop_training.json";

    /// <summary>The run's record; null when the folder has none yet.</summary>
    public static LoopTrainingRecord? Read(string directory)
    {
        string path = Path.Combine(directory, FileName);
        if (!File.Exists(path))
        {
            return null;
        }
        return Parse(File.ReadAllText(path));
    }

    public static LoopTrainingRecord Parse(string json)
    {
        var o = JsonNode.Parse(json) as JsonObject ?? throw new InvalidDataException($"{FileName} is not a JSON object");
        var held = new List<LoopHeldOut>();
        if (o["heldOut"] is JsonArray rows)
        {
            foreach (var row in rows.OfType<JsonObject>())
            {
                held.Add(new LoopHeldOut(
                    row["step"]?.GetValue<long>() ?? 0,
                    row["nll1"]?.GetValue<double>() ?? double.NaN,
                    row["nll2"]?.GetValue<double>(),
                    row["nll3"]?.GetValue<double>()));
            }
        }
        return new LoopTrainingRecord(
            o["state"]?.GetValue<string>() ?? "running",
            o["step"]?.GetValue<long>() ?? 0,
            o["steps"]?.GetValue<long>() ?? 0,
            o["message"]?.GetValue<string>(),
            held,
            o["adapter"]?.GetValue<string>());
    }
}
