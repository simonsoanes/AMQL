using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Amql.Gui.Training;

// Corpus validation (docs/corpus-validation.md) as AMQL Studio sees it, without any UI: the Train page's --validate
// options, the Validate page's settings and the amql-cli validate arguments they become, the validate and progress lines
// of the logs, report.json and rows.jsonl, and the folder of earlier validations. Both front ends use it; the tests
// compile this file with TrainingModel.cs.

/// <summary>
/// The Train page's Validation card: files scored row by row as the run goes, summed by class and by file
/// (<c>train --validate</c>). Without files it adds nothing to the command line. Settings saved before it existed load
/// with no files.
/// </summary>
public sealed class ValidationTrainingSettings
{
    /// <summary>--validate, once per file, in order.</summary>
    public List<string> Files { get; set; } = new();

    /// <summary>--validate-class-field: the column or field that holds a row's class; empty for amql-cli's own
    /// (<c>class</c>, then <c>label</c>).</summary>
    public string ClassField { get; set; } = string.Empty;

    /// <summary>--validate-classify: a rules file whose classifier sorts the rows into classes before they are scored;
    /// empty for none.</summary>
    public string ClassifyRules { get; set; } = string.Empty;

    /// <summary>--validate-classify-server: the classifier's server, the id of one Studio knows (ClassifierServers) or
    /// an http(s) address; empty for the rules file's own. Its key reaches amql-cli in AMQL_CLASSIFY_API_KEY, or a
    /// remote server in the start body, never on a command line.</summary>
    public string ClassifyServer { get; set; } = string.Empty;

    /// <summary>--validate-classify-model: the model on that server that classifies; empty for the rules file's own.</summary>
    public string ClassifyModel { get; set; } = string.Empty;

    /// <summary>The address <see cref="ClassifyServer"/> stands for, filled in by the session layer when it is the id of
    /// a server Studio knows (never saved).</summary>
    [JsonIgnore]
    public string? ClassifyServerUrl { get; set; }

    /// <summary>The address --validate-classify-server is given: <see cref="ClassifyServerUrl"/>, else
    /// <see cref="ClassifyServer"/> when it is an address; null when neither is.</summary>
    [JsonIgnore]
    public string? ResolvedClassifyServer =>
        ClassifyServerUrl is { Length: > 0 } url ? url.Trim()
        : ClassifyTrainingSettings.IsAddress(ClassifyServer) ? ClassifyServer.Trim()
        : null;

    /// <summary>True when the rows are classified by a rules file first.</summary>
    [JsonIgnore]
    public bool Classifies => ClassifyRules.Trim().Length > 0;

    /// <summary>--validate-every: steps between validations; null for the held-out interval (--eval-every).</summary>
    public int? Every { get; set; }

    /// <summary>--validate-fail-above: rows whose mean loss is above this many nats are counted as failing; null for no limit.</summary>
    public double? FailAbove { get; set; }

    /// <summary>--validate-limit: score only the first N rows of the set; null for all of them.</summary>
    public int? Limit { get; set; }

    /// <summary>The files named, trimmed, empty entries left out.</summary>
    [JsonIgnore]
    public List<string> FileList => Files.Select(f => f.Trim()).Where(f => f.Length > 0).ToList();

    /// <summary>True when the run validates: it has a file to score.</summary>
    [JsonIgnore]
    public bool Enabled => FileList.Count > 0;

    public ValidationTrainingSettings Clone()
    {
        var copy = (ValidationTrainingSettings)MemberwiseClone();
        copy.Files = new List<string>(Files);
        return copy;
    }
}

/// <summary>Which weights the Validate page scores.</summary>
public enum ValidationWeights
{
    /// <summary>The container's own (no <c>--run</c>).</summary>
    Model,

    /// <summary>A training run's latest checkpoint (<c>--run</c>).</summary>
    RunLatest,

    /// <summary>A training run's best held-out weights (<c>--run … --best</c>).</summary>
    RunBest,

    /// <summary>A named checkpoint of a training run (<c>--run … --checkpoint step-NNNNNNN</c>).</summary>
    RunCheckpoint,
}

/// <summary>
/// The Validate page's form: <c>amql-cli validate</c> on its own. Every setting left empty or at its default adds
/// nothing to the command line, so the CLI's defaults hold.
/// </summary>
public sealed class ValidateSettings
{
    /// <summary>Where it runs: empty for this computer, else the id of a remote server Studio knows (RemoteServers),
    /// which runs it through <c>/amql/validation-runs</c> (docs/corpus-validation.md, "On a remote server").</summary>
    public string Target { get; set; } = string.Empty;

    /// <summary>On a server: the container of its model store whose model is scored; may be left empty for one of its
    /// training runs, whose own container is used.</summary>
    public string RemoteContainer { get; set; } = string.Empty;

    /// <summary>On a server: the name of its training run whose weights are scored, for any <see cref="Weights"/> but Model.</summary>
    public string RemoteRun { get; set; } = string.Empty;

    /// <summary>On a server: another validation run of that server whose report the change is measured from; empty for none.</summary>
    public string RemoteBaseline { get; set; } = string.Empty;

    /// <summary>True when it runs on this computer.</summary>
    [JsonIgnore]
    public bool IsLocal => Target.Trim().Length == 0;

    /// <summary>The container whose model is scored.</summary>
    public string Container { get; set; } = string.Empty;

    public ValidationWeights Weights { get; set; } = ValidationWeights.Model;

    /// <summary>--run: the training run whose weights are scored, for any <see cref="Weights"/> but Model.</summary>
    public string RunDirectory { get; set; } = string.Empty;

    /// <summary>--checkpoint: the checkpoint's folder name (<c>step-0000200</c>), for <see cref="ValidationWeights.RunCheckpoint"/>.</summary>
    public string Checkpoint { get; set; } = string.Empty;

    /// <summary>--patch: a weight patch to start from; empty for none.</summary>
    public string Patch { get; set; } = string.Empty;

    /// <summary>--data, once per file, in order.</summary>
    public List<string> DataFiles { get; set; } = new();

    /// <summary>--class-field; empty for amql-cli's own (<c>class</c>, then <c>label</c>).</summary>
    public string ClassField { get; set; } = string.Empty;

    /// <summary>--text-field; empty for <c>text</c>.</summary>
    public string TextField { get; set; } = string.Empty;

    /// <summary>--classify and its server and model: a classifier sorts the rows into classes first. Only
    /// <see cref="ClassifyTrainingSettings.Enabled"/>, Server, Model, RulesFile and the resolved address are used.</summary>
    public ClassifyTrainingSettings Classify
    {
        get => _classify;
        set => _classify = value ?? new ClassifyTrainingSettings();
    }

    private ClassifyTrainingSettings _classify = new();

    /// <summary>--class-by label: the classifier's label is the class, not the output the rules send the row to.</summary>
    public bool ClassByLabel { get; set; }

    /// <summary>--baseline: an earlier validation's report.json, to measure the change from; empty for none.</summary>
    public string Baseline { get; set; } = string.Empty;

    /// <summary>--fail-above: rows above this mean loss (nats) count as failing; null for no limit.</summary>
    public double? FailAbove { get; set; }

    /// <summary>--seq-len; null for amql-cli's default.</summary>
    public int? SeqLen { get; set; }

    /// <summary>--batch; null for amql-cli's default.</summary>
    public int? Batch { get; set; }

    /// <summary>--eos: each row ends with the end-of-sequence token, as a run trained with --eos learns it.</summary>
    public bool Eos { get; set; }

    /// <summary>--device: "auto", "cuda" or "cpu".</summary>
    public string Device { get; set; } = "auto";

    /// <summary>--gpu-memory: GB the model may use on the GPU; null for amql-cli's own.</summary>
    public double? GpuMemory { get; set; }

    /// <summary>--limit: score only the first N rows of the set; null for all.</summary>
    public int? Limit { get; set; }

    /// <summary>--out: the validation's folder.</summary>
    public string OutDirectory { get; set; } = string.Empty;

    /// <summary>Anything else, as typed (split on spaces, quotes respected), after everything else.</summary>
    public string ExtraArguments { get; set; } = string.Empty;

    /// <summary>The data files named, trimmed, empty entries left out.</summary>
    [JsonIgnore]
    public List<string> DataList => DataFiles.Select(d => d.Trim()).Where(d => d.Length > 0).ToList();

    /// <summary>True when the weights scored are a training run's.</summary>
    [JsonIgnore]
    public bool FromRun => Weights != ValidationWeights.Model;

    public ValidateSettings Clone()
    {
        var copy = (ValidateSettings)MemberwiseClone();
        copy.DataFiles = new List<string>(DataFiles);
        copy._classify = _classify.Clone();
        return copy;
    }
}

/// <summary>What the Validate page remembers between sessions (in settings.json).</summary>
public sealed class ValidatePageSettings
{
    /// <summary>The form as it was last left.</summary>
    public ValidateSettings Form { get; set; } = new();

    /// <summary>The folder validations are listed from and new ones go into; empty for the default (beside the runs folder).</summary>
    public string Folder { get; set; } = string.Empty;

    /// <summary>False once the output folder has been typed by hand, so choosing a model no longer renames it.</summary>
    public bool AutoName { get; set; } = true;
}

/// <summary>The amql-cli arguments of corpus validation: the Train page's <c>--validate*</c> options and <c>validate</c> on its own.</summary>
public static class ValidationArguments
{
    public const string Command = "validate";

    private static string Num(double v) => TrainingArguments.Number(v);

    private static string Int(int v) => v.ToString(CultureInfo.InvariantCulture);

    /// <summary>
    /// The <c>--validate*</c> options a training run is given: one <c>--validate</c> per file, then what was set. Nothing
    /// without files. A remote run's arguments leave out the files, the rules and the classifier's server
    /// (<see cref="TrainPathOptions"/>): they are sent, or go in the start body.
    /// </summary>
    public static List<string> Train(TrainingSettings s)
    {
        var a = new List<string>();
        var v = s.Validation;
        if (!v.Enabled)
        {
            return a;
        }
        foreach (var file in v.FileList)
        {
            a.AddRange(["--validate", file]);
        }
        if (v.Every is { } every) a.AddRange(["--validate-every", Int(every)]);
        if (v.ClassField.Trim().Length > 0) a.AddRange(["--validate-class-field", v.ClassField.Trim()]);
        if (v.Classifies)
        {
            a.AddRange(["--validate-classify", v.ClassifyRules.Trim()]);
            if (v.ResolvedClassifyServer is { } server) a.AddRange(["--validate-classify-server", server]);
            if (v.ClassifyModel.Trim().Length > 0) a.AddRange(["--validate-classify-model", v.ClassifyModel.Trim()]);
        }
        if (v.FailAbove is { } limit) a.AddRange(["--validate-fail-above", Num(limit)]);
        if (v.Limit is { } rows) a.AddRange(["--validate-limit", Int(rows)]);
        return a;
    }

    /// <summary>The options of a <c>train</c> command line that <see cref="Train"/> writes, read back into
    /// <paramref name="v"/>. Returns false for any other option.</summary>
    public static bool TryParseTrain(ValidationTrainingSettings v, string option, Func<string> next)
    {
        switch (option)
        {
            case "--validate": v.Files.Add(next()); return true;
            case "--validate-every": v.Every = int.Parse(next(), NumberStyles.Integer, CultureInfo.InvariantCulture); return true;
            case "--validate-class-field": v.ClassField = next(); return true;
            case "--validate-classify": v.ClassifyRules = next(); return true;
            case "--validate-classify-server": v.ClassifyServer = next(); return true;
            case "--validate-classify-model": v.ClassifyModel = next(); return true;
            case "--validate-fail-above": v.FailAbove = double.Parse(next(), NumberStyles.Float, CultureInfo.InvariantCulture); return true;
            case "--validate-limit": v.Limit = int.Parse(next(), NumberStyles.Integer, CultureInfo.InvariantCulture); return true;
            default: return false;
        }
    }

    /// <summary>The <c>--validate*</c> options left out of a remote run's arguments with the other paths: the files and
    /// the rules are sent (<c>…/data/validate</c>, <c>…/validate-rules</c>), and the classifier's server goes in the start
    /// body's <c>validate</c> block.</summary>
    public static readonly IReadOnlyList<string> TrainPathOptions = ["--validate", "--validate-classify", "--validate-classify-server"];

    /// <summary>What is wrong with the Validation card (empty when it is fine, or off). A dataset is never a missing file.</summary>
    public static List<string> TrainProblems(TrainingSettings s)
    {
        var problems = new List<string>();
        var v = s.Validation;
        foreach (var file in v.FileList.Where(f => !Amql.Hf.Datasets.DataFiles.Exists(f)))
        {
            problems.Add($"The validation file does not exist: {file}");
        }
        if (!v.Enabled)
        {
            if (v.ClassifyRules.Trim().Length > 0 || v.ClassField.Trim().Length > 0)
            {
                problems.Add("Validation has a class field or rules file but no file to validate: add a file, or clear them.");
            }
            return problems;
        }
        string rules = v.ClassifyRules.Trim();
        if (rules.Length > 0 && !File.Exists(rules))
        {
            problems.Add($"The validation rules file does not exist: {rules}");
        }
        if (rules.Length == 0 && (v.ClassifyServer.Trim().Length > 0 || v.ClassifyModel.Trim().Length > 0))
        {
            problems.Add("Validation names a classifier server or model but no rules file: choose the rules, or clear them.");
        }
        if (rules.Length > 0 && v.ClassifyServer.Trim().Length > 0 && v.ResolvedClassifyServer is null)
        {
            problems.Add($"The validation classifier's server '{v.ClassifyServer.Trim()}' is not one Studio knows any more, nor an http:// or https:// address: choose it again.");
        }
        if (!s.IsLocal)
        {
            foreach (var file in v.FileList.Where(f => !Amql.Hf.Datasets.DataFiles.IsRemote(f) && RemoteValidation.Ext(f) is null))
            {
                problems.Add($"A server does not take {Path.GetFileName(file)} as a validation file: it takes {string.Join(", ", RemoteValidation.Extensions)}.");
            }
            if (rules.Length > 0 && s.TrainLoaded)
            {
                problems.Add("Training the loaded model validates by field classes only: a server keeps no classifier key for a run in its own process. Clear the validation rules, or train its container.");
            }
        }
        if (v.Every is < 1)
        {
            problems.Add("Validate every must be at least 1 step (empty: as often as the held-out loss).");
        }
        if (v.FailAbove is { } limit && !(limit > 0 && double.IsFinite(limit)))
        {
            problems.Add("Fail above is a loss in nats, more than 0 (empty for no limit).");
        }
        if (v.Limit is < 1)
        {
            problems.Add("Validate at most must be at least 1 row (empty for every row).");
        }
        return problems;
    }

    /// <summary>
    /// <c>validate &lt;container&gt; --data … --out …</c>. A setting left empty or at its default is left out, so the
    /// command line says what was chosen. The classifier's API key is never on it (it goes in an environment variable).
    /// </summary>
    public static List<string> Start(ValidateSettings s)
    {
        var a = new List<string> { s.Container.Trim() };
        void Add(string flag, string value) => a.AddRange([flag, value]);
        var data = s.DataList;
        foreach (var file in data.Count == 0 ? new List<string> { "" } : data)
        {
            Add("--data", file);
        }
        Add("--out", s.OutDirectory.Trim());
        if (s.FromRun)
        {
            Add("--run", s.RunDirectory.Trim());
            if (s.Weights == ValidationWeights.RunBest) a.Add("--best");
            else if (s.Weights == ValidationWeights.RunCheckpoint) Add("--checkpoint", s.Checkpoint.Trim());
        }
        if (s.Patch.Trim().Length > 0) Add("--patch", s.Patch.Trim());
        if (s.TextField.Trim().Length > 0) Add("--text-field", s.TextField.Trim());
        if (s.ClassField.Trim().Length > 0) Add("--class-field", s.ClassField.Trim());
        if (s.Classify.Enabled)
        {
            var c = s.Classify;
            Add("--classify", c.RulesFile.Trim());
            if (c.ResolvedServer is { } server) Add("--classify-server", server);
            if (c.Model.Trim().Length > 0) Add("--classify-model", c.Model.Trim());
            if (s.ClassByLabel) Add("--class-by", "label");
        }
        if (s.Baseline.Trim().Length > 0) Add("--baseline", s.Baseline.Trim());
        if (s.FailAbove is { } limit) Add("--fail-above", Num(limit));
        if (s.SeqLen is { } seqLen) Add("--seq-len", Int(seqLen));
        if (s.Batch is { } batch) Add("--batch", Int(batch));
        if (s.Eos) a.Add("--eos");
        if (s.Device is "cuda" or "cpu") Add("--device", s.Device);
        if (s.GpuMemory is { } gb) Add("--gpu-memory", Num(gb));
        if (s.Limit is { } rows) Add("--limit", Int(rows));
        a.AddRange(TrainingArguments.SplitArguments(s.ExtraArguments));
        return a;
    }

    /// <summary>The whole command line as text, for showing and copying.</summary>
    public static string CommandLine(IEnumerable<string> arguments) =>
        "amql-cli " + Command + " " + string.Join(' ', arguments.Select(a =>
            a.Length == 0 || a.Any(char.IsWhiteSpace) || a.Contains('"') ? "\"" + a.Replace("\"", "\\\"") + "\"" : a));

    /// <summary>What stops a validation from starting, in words for the person filling the form in (empty when it can
    /// start). The CLI checks again; this only saves a model load before the first complaint.</summary>
    public static List<string> Problems(ValidateSettings s)
    {
        var problems = new List<string>();
        string container = s.Container.Trim();
        if (!s.IsLocal)
        {
            // The container and the run are the server's, named; whether it has them is asked of it.
            problems.AddRange(RemoteValidation.WeightProblems(s));
        }
        else if (container.Length == 0)
        {
            problems.Add("Choose the model to validate.");
        }
        else if (!File.Exists(Path.Combine(container, "index.json")))
        {
            problems.Add($"{container} is not a container (it has no index.json).");
        }
        if (s.FromRun && s.IsLocal)
        {
            string run = s.RunDirectory.Trim();
            if (run.Length == 0)
            {
                problems.Add("Choose the training run whose weights are validated, or validate the model's own.");
            }
            else if (!Directory.Exists(run) || !TrainingRuns.IsRun(run))
            {
                problems.Add($"{run} is not a training run's folder.");
            }
            else if (s.Weights == ValidationWeights.RunBest && !Directory.Exists(Path.Combine(run, TrainingRuns.BestFolder)))
            {
                problems.Add($"{Path.GetFileName(run.TrimEnd('/', '\\'))} kept no best weights (it had no held-out file): choose its latest checkpoint instead.");
            }
            else if (s.Weights == ValidationWeights.RunCheckpoint)
            {
                string name = s.Checkpoint.Trim();
                if (name.Length == 0)
                {
                    problems.Add("Choose the checkpoint to validate.");
                }
                else if (!ValidationFolders.Checkpoints(run).Contains(name, StringComparer.OrdinalIgnoreCase))
                {
                    problems.Add($"The run has no checkpoint {name}.");
                }
            }
            else if (s.Weights == ValidationWeights.RunLatest && TrainingRuns.Describe(run, _ => false).CheckpointStep is null)
            {
                problems.Add($"{Path.GetFileName(run.TrimEnd('/', '\\'))} has no checkpoint yet.");
            }
        }
        if (s.DataList.Count == 0)
        {
            problems.Add("Add the files to validate.");
        }
        foreach (var file in s.DataList.Where(f => !Amql.Hf.Datasets.DataFiles.Exists(f)))
        {
            problems.Add($"The file to validate does not exist: {file}");
        }
        if (!s.IsLocal)
        {
            foreach (var file in s.DataList.Where(f => !Amql.Hf.Datasets.DataFiles.IsRemote(f) && RemoteValidation.Ext(f) is null))
            {
                problems.Add($"A server does not take {Path.GetFileName(file)} as a file to validate: it takes {string.Join(", ", RemoteValidation.Extensions)}.");
            }
        }
        if (s.Patch.Trim().Length > 0 && !s.IsLocal)
        {
            problems.Add("A server does not take a weight patch: validate one of its training runs instead, or clear the patch.");
        }
        else if (s.Patch.Trim().Length > 0 && !File.Exists(s.Patch.Trim()))
        {
            problems.Add($"The weight patch does not exist: {s.Patch.Trim()}");
        }
        if (s.Classify.Enabled)
        {
            string rules = s.Classify.RulesFile.Trim();
            if (rules.Length == 0)
            {
                problems.Add("Choose the rules file that classifies the rows (or switch classifying off).");
            }
            else if (!File.Exists(rules))
            {
                problems.Add($"The rules file does not exist: {rules}");
            }
            else
            {
                try
                {
                    _ = Amql.Classify.ClassifyRules.Load(rules);
                }
                catch (Exception e) when (e is Amql.Classify.ClassifyRulesException or IOException or UnauthorizedAccessException or
                                               InvalidOperationException or FormatException or JsonException)
                {
                    problems.Add($"The rules file {rules} does not load: {e.Message}");
                }
            }
            string server = s.Classify.Server.Trim();
            if (server.Length > 0 && s.Classify.ResolvedServer is null)
            {
                problems.Add($"The classifier's server '{server}' is not one Studio knows any more, nor an http:// or https:// address: choose it again.");
            }
        }
        string baseline = s.Baseline.Trim();
        if (s.IsLocal && baseline.Length > 0 && !File.Exists(baseline))
        {
            problems.Add($"The baseline report does not exist: {baseline}");
        }
        if (s.FailAbove is { } limit && !(limit > 0 && double.IsFinite(limit)))
        {
            problems.Add("Fail above is a loss in nats, more than 0 (empty for no limit).");
        }
        if (s.SeqLen is < 2)
        {
            problems.Add("The sequence length must be at least 2 tokens.");
        }
        if (s.Batch is < 1)
        {
            problems.Add("The batch must be at least 1.");
        }
        if (s.GpuMemory is { } gb && !(gb > 0 && double.IsFinite(gb)))
        {
            problems.Add("GPU memory is in GB, more than 0 (empty for amql-cli's own).");
        }
        if (s.Limit is < 1)
        {
            problems.Add("Rows at most must be at least 1 (empty for every row).");
        }
        if (s.Device is not ("auto" or "cuda" or "cpu"))
        {
            problems.Add("The device is auto, cuda or cpu.");
        }
        string output = s.OutDirectory.Trim();
        if (output.Length == 0)
        {
            problems.Add("Give the validation a folder.");
        }
        else if (!s.IsLocal && !RemoteValidation.IsRunName(RemoteValidation.RunName(output)))
        {
            problems.Add($"A validation on a server is named after its folder, with letters, digits, '.', '_' and '-' only (64 at most): '{RemoteValidation.RunName(output)}' is not.");
        }
        else if (ValidationFolders.IsValidation(output))
        {
            problems.Add($"{output} already holds a validation: open it from the list, or give this one another folder.");
        }
        return problems;
    }
}

// ── the report ──────────────────────────────────────────────────────────────

/// <summary>One group of a report: all rows, one class, or one file (the table in docs/corpus-validation.md).</summary>
public sealed record ValidationGroupView
{
    public string Name { get; init; } = "";
    public long Rows { get; init; }
    public long Tokens { get; init; }
    public long Bytes { get; init; }

    /// <summary>Mean nats per token over the group's tokens.</summary>
    public double Loss { get; init; } = double.NaN;

    public double? BitsPerByte { get; init; }
    public double? Perplexity { get; init; }
    public double? RowLossMedian { get; init; }
    public double? RowLossP90 { get; init; }

    /// <summary>Rows above the fail-above limit; null when no limit was given.</summary>
    public long? Failing { get; init; }

    /// <summary>Loss minus the same group's in the baseline; null without one (or a group the baseline did not have).</summary>
    public double? Change { get; init; }

    internal static ValidationGroupView Parse(JsonElement o, string? name = null) => new()
    {
        Name = name ?? ValidationJson.Text(o, "name") ?? "",
        Rows = ValidationJson.Long(o, "rows") ?? 0,
        Tokens = ValidationJson.Long(o, "tokens") ?? 0,
        Bytes = ValidationJson.Long(o, "bytes") ?? 0,
        Loss = ValidationJson.Number(o, "loss") ?? double.NaN,
        BitsPerByte = ValidationJson.Number(o, "bitsPerByte"),
        Perplexity = ValidationJson.Number(o, "perplexity"),
        RowLossMedian = ValidationJson.Number(o, "rowLossMedian"),
        RowLossP90 = ValidationJson.Number(o, "rowLossP90"),
        Failing = ValidationJson.Long(o, "failing"),
        Change = ValidationJson.Number(o, "change"),
    };
}

/// <summary>A validation's report: the <c>validate</c> log line, or report.json (the same object without <c>kind</c>).</summary>
public sealed class ValidationReportView
{
    /// <summary>The name of the group of every row.</summary>
    public const string AllName = "All";

    /// <summary>The training step validated; null for a validation on its own.</summary>
    public int? Step { get; init; }

    public double Seconds { get; init; }

    /// <summary>Rows scored.</summary>
    public long Rows { get; init; }

    /// <summary>Rows that could not be scored (a completion longer than one sequence).</summary>
    public long Unusable { get; init; }

    /// <summary>Rows the rules dropped, or that failed to classify; not scored.</summary>
    public long Unclassified { get; init; }

    public ValidationGroupView All { get; init; } = new() { Name = AllName };
    public IReadOnlyList<ValidationGroupView> Classes { get; init; } = [];
    public IReadOnlyList<ValidationGroupView> Files { get; init; } = [];
    public double? FailAbove { get; init; }

    /// <summary>What <c>change</c> is measured against: "step 0", or a baseline report's path.</summary>
    public string? Baseline { get; init; }

    /// <summary>A report read from a parsed object, or null when it is not one (it has no <c>all</c> group).</summary>
    public static ValidationReportView? Parse(JsonElement o)
    {
        if (o.ValueKind != JsonValueKind.Object || !o.TryGetProperty("all", out var all) || all.ValueKind != JsonValueKind.Object)
        {
            return null;
        }
        static List<ValidationGroupView> Groups(JsonElement o, string name) =>
            o.TryGetProperty(name, out var list) && list.ValueKind == JsonValueKind.Array
                ? list.EnumerateArray().Where(g => g.ValueKind == JsonValueKind.Object).Select(g => ValidationGroupView.Parse(g)).ToList()
                : [];
        return new ValidationReportView
        {
            Step = ValidationJson.Long(o, "step") is { } step ? (int)step : null,
            Seconds = ValidationJson.Number(o, "seconds") ?? 0,
            Rows = ValidationJson.Long(o, "rows") ?? ValidationJson.Long(all, "rows") ?? 0,
            Unusable = ValidationJson.Long(o, "unusable") ?? 0,
            Unclassified = ValidationJson.Long(o, "unclassified") ?? 0,
            All = ValidationGroupView.Parse(all, AllName),
            Classes = Groups(o, "classes"),
            Files = Groups(o, "files"),
            FailAbove = ValidationJson.Number(o, "failAbove"),
            Baseline = ValidationJson.Text(o, "baseline"),
        };
    }

    /// <summary>A report from JSON text, or null when it is not one.</summary>
    public static ValidationReportView? Parse(string json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json);
            return Parse(doc.RootElement);
        }
        catch (JsonException)
        {
            return null;
        }
    }

    /// <summary>A report file (report.json, or a run's validation/step-NNNNNNN.json), or null when it is missing or damaged.</summary>
    public static ValidationReportView? Load(string path)
    {
        try
        {
            return File.Exists(path) ? Parse(File.ReadAllText(path)) : null;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>The classes (<paramref name="files"/> false) or the files, with All first.</summary>
    public IEnumerable<ValidationGroupView> Groups(bool files) => new[] { All }.Concat(files ? Files : Classes);

    /// <summary>The group of this name ("All", a class or a file), or null.</summary>
    public ValidationGroupView? Group(string name, bool files) =>
        name == AllName ? All : (files ? Files : Classes).FirstOrDefault(g => g.Name == name);
}

/// <summary>One row of the Validation table: a group's numbers now, beside where they started.</summary>
public sealed record ValidationTableRow(string Name, long Rows, double? FirstLoss, double Loss, double? Change, double? BitsPerByte, long? Failing)
{
    /// <summary>A loss as the tables write it: "2.113", "–" for none.</summary>
    public static string Loss3(double? loss) => loss is { } l ? TrainingRuns.Loss(l) : "–";

    /// <summary>A change with its sign: "-0.212", "+0.034", "–" for none.</summary>
    public static string Signed(double? change) =>
        change is not { } c ? "–" : !double.IsFinite(c) ? "not finite" : (c > 0 ? "+" : "") + c.ToString("0.000", CultureInfo.InvariantCulture);
}

/// <summary>Tables and series from a run's validations, oldest first, or from one report.</summary>
public static class ValidationTable
{
    /// <summary>
    /// One row per group (All, then the classes, or the files) of the latest report. "Loss at step 0" is the same
    /// group's loss in the first report; with one report it is the baseline's (loss minus change). The change is the
    /// report's own, else the latest loss minus the first.
    /// </summary>
    public static List<ValidationTableRow> Rows(IReadOnlyList<ValidationReportView> reports, bool files)
    {
        var rows = new List<ValidationTableRow>();
        if (reports.Count == 0)
        {
            return rows;
        }
        var first = reports[0];
        var latest = reports[^1];
        foreach (var g in latest.Groups(files))
        {
            double? start = reports.Count > 1
                ? first.Group(g.Name, files)?.Loss
                : g.Change is { } c ? g.Loss - c : null;
            double? change = g.Change ?? (reports.Count > 1 && start is { } s ? g.Loss - s : null);
            rows.Add(new ValidationTableRow(g.Name, g.Rows, start, g.Loss, change, g.BitsPerByte, g.Failing));
        }
        return rows;
    }

    /// <summary>Each group's loss over the steps, All first: one series per class (or file).</summary>
    public static List<(string Name, List<(int Step, double Loss)> Points)> Series(IReadOnlyList<ValidationReportView> reports, bool files)
    {
        var names = new List<string> { ValidationReportView.AllName };
        foreach (var r in reports)
        {
            foreach (var g in files ? r.Files : r.Classes)
            {
                if (!names.Contains(g.Name))
                {
                    names.Add(g.Name);
                }
            }
        }
        return names.Select(name => (name, reports
                .Select(r => (Report: r, Group: r.Group(name, files)))
                .Where(x => x.Group is not null && double.IsFinite(x.Group.Loss))
                .Select(x => (x.Report.Step ?? 0, x.Group!.Loss))
                .ToList()))
            .ToList();
    }
}

/// <summary>One line of rows.jsonl: a row's own scores.</summary>
public sealed record ValidationRowView(string Id, string File, long Ordinal, string? Class, long Tokens, double Loss, double? BitsPerByte, bool? Failing)
{
    /// <summary>The start of the row's text, when the report keeps one.</summary>
    public string? Preview { get; init; }

    public static ValidationRowView? Parse(string line)
    {
        if (string.IsNullOrWhiteSpace(line))
        {
            return null;
        }
        try
        {
            using var doc = JsonDocument.Parse(line);
            var o = doc.RootElement;
            if (o.ValueKind != JsonValueKind.Object)
            {
                return null;
            }
            return new ValidationRowView(
                ValidationJson.Text(o, "id") ?? ValidationJson.Long(o, "id")?.ToString(CultureInfo.InvariantCulture) ?? "",
                ValidationJson.Text(o, "file") ?? "",
                ValidationJson.Long(o, "ordinal") ?? 0,
                ValidationJson.Text(o, "class"),
                ValidationJson.Long(o, "tokens") ?? 0,
                ValidationJson.Number(o, "loss") ?? double.NaN,
                ValidationJson.Number(o, "bitsPerByte"),
                o.TryGetProperty("failing", out var f) && f.ValueKind is JsonValueKind.True or JsonValueKind.False ? f.GetBoolean() : null)
            {
                Preview = ValidationJson.Text(o, "preview"),
            };
        }
        catch (JsonException)
        {
            return null;
        }
    }

    /// <summary>
    /// The <paramref name="count"/> rows with the highest mean loss in a rows.jsonl file, highest first; a loss that is not
    /// finite counts as the highest. Rows with no tokens scored are left out. Read line by line, so a large file costs
    /// only the rows kept. Empty when the file is missing.
    /// </summary>
    public static List<ValidationRowView> Worst(string path, int count = 50)
    {
        var heap = new PriorityQueue<ValidationRowView, double>();
        try
        {
            if (!System.IO.File.Exists(path))
            {
                return [];
            }
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var reader = new StreamReader(stream);
            while (reader.ReadLine() is { } line)
            {
                if (Parse(line) is not { Tokens: > 0 } row)
                {
                    continue;
                }
                double key = double.IsFinite(row.Loss) ? row.Loss : double.PositiveInfinity;
                if (heap.Count < count)
                {
                    heap.Enqueue(row, key);
                }
                else if (heap.TryPeek(out _, out double lowest) && key > lowest)
                {
                    heap.DequeueEnqueue(row, key);
                }
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // what was read is shown
        }
        var rows = new List<ValidationRowView>(heap.Count);
        while (heap.TryDequeue(out var row, out _))
        {
            rows.Add(row);
        }
        rows.Reverse();
        return rows;
    }
}

// ── the log of a validation on its own ──────────────────────────────────────

/// <summary>One line of <c>validate.log.jsonl</c>. Fields a kind does not carry are null.</summary>
public sealed record ValidationLogEvent(string Kind)
{
    /// <summary>On a <c>progress</c> line: rows scored so far, of how many, tokens scored and seconds since the start.</summary>
    public long? Rows { get; init; }

    public long? Of { get; init; }
    public long? Tokens { get; init; }
    public double? Seconds { get; init; }

    /// <summary>On a <c>stopped</c> line: why.</summary>
    public string? Reason { get; init; }

    /// <summary>A note or error message, when the line has one.</summary>
    public string? Message { get; init; }

    /// <summary>On a <c>start</c> line, when it says: the container and the device.</summary>
    public string? Container { get; init; }

    public string? Device { get; init; }

    /// <summary>On a <c>validate</c> line: the report.</summary>
    public ValidationReportView? Report { get; init; }

    public DateTime? Time { get; init; }
}

/// <summary>Reads the lines of <c>validate.log.jsonl</c>.</summary>
public static class ValidationLog
{
    public const string FileName = "validate.log.jsonl";

    /// <summary>A line as an event, or null when it is empty, cut short or not a log line.</summary>
    public static ValidationLogEvent? Parse(string line)
    {
        if (string.IsNullOrWhiteSpace(line))
        {
            return null;
        }
        try
        {
            using var doc = JsonDocument.Parse(line);
            var o = doc.RootElement;
            if (o.ValueKind != JsonValueKind.Object || ValidationJson.Text(o, "kind") is not { } kind)
            {
                return null;
            }
            return new ValidationLogEvent(kind)
            {
                Rows = kind == "validate" ? null : ValidationJson.Long(o, "rows"),
                Of = ValidationJson.Long(o, "of"),
                Tokens = kind == "validate" ? null : ValidationJson.Long(o, "tokens"),
                Seconds = ValidationJson.Number(o, "seconds"),
                Reason = ValidationJson.Text(o, "reason"),
                Message = ValidationJson.Text(o, "message") ?? ValidationJson.Text(o, "note") ?? ValidationJson.Text(o, "error"),
                Container = ValidationJson.Text(o, "container"),
                Device = ValidationJson.Text(o, "device"),
                Report = kind == "validate" ? ValidationReportView.Parse(o) : null,
                Time = ValidationJson.Text(o, "time") is { } t && DateTime.TryParse(t, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var at) ? at : null,
            };
        }
        catch (JsonException)
        {
            return null;
        }
    }

    /// <summary>The events of the complete lines a reader has not returned yet.</summary>
    public static List<ValidationLogEvent> ReadNew(TrainLogReader reader) =>
        reader.ReadNewLines().Select(Parse).Where(e => e is not null).Select(e => e!).ToList();
}

/// <summary>How a validation's log says it ended.</summary>
public enum ValidationEnd
{
    /// <summary>No ending yet: it is going, or was cut off.</summary>
    None,
    Finished,
    Stopped,
}

/// <summary>The numbers a validation on its own shows, built up from its log events in order.</summary>
public sealed class ValidationProgress
{
    public bool Started { get; private set; }
    public string? Container { get; private set; }
    public string? Device { get; private set; }
    public long RowsDone { get; private set; }

    /// <summary>Rows in the set; 0 until a progress line says.</summary>
    public long RowsOf { get; private set; }

    public long Tokens { get; private set; }
    public double Seconds { get; private set; }
    public ValidationReportView? Report { get; private set; }
    public ValidationEnd End { get; private set; }
    public string? EndReason { get; private set; }
    public DateTime? StartTime { get; private set; }
    public List<string> Notes { get; } = new();

    public double Fraction => End == ValidationEnd.Finished ? 1 : RowsOf <= 0 ? 0 : Math.Clamp(RowsDone / (double)RowsOf, 0, 1);

    /// <summary>Tokens scored a second, over the whole validation so far.</summary>
    public double? TokensPerSecond => Seconds > 0 && Tokens > 0 ? Tokens / Seconds : null;

    /// <summary>The time left at the pace so far, or null before it can be told.</summary>
    public TimeSpan? Remaining =>
        End == ValidationEnd.None && Seconds > 0 && RowsDone > 0 && RowsOf > RowsDone
            ? TimeSpan.FromSeconds(Seconds * (RowsOf - RowsDone) / RowsDone)
            : null;

    public void Apply(ValidationLogEvent e)
    {
        switch (e.Kind)
        {
            case "start":
                Started = true;
                StartTime ??= e.Time;
                Container = e.Container ?? Container;
                Device = e.Device ?? Device;
                RowsOf = e.Of ?? e.Rows ?? RowsOf;
                break;
            case "progress":
                Started = true;
                RowsDone = e.Rows ?? RowsDone;
                RowsOf = e.Of ?? RowsOf;
                Tokens = e.Tokens ?? Tokens;
                Seconds = e.Seconds ?? Seconds;
                break;
            case "validate":
                Started = true;
                Report = e.Report ?? Report;
                if (Report is { } r)
                {
                    RowsDone = Math.Max(RowsDone, r.Rows);
                    Tokens = Math.Max(Tokens, r.All.Tokens);
                    Seconds = r.Seconds > 0 ? r.Seconds : Seconds;
                }
                break;
            case "finished":
                End = ValidationEnd.Finished;
                break;
            case "stopped":
                End = ValidationEnd.Stopped;
                EndReason = e.Reason ?? e.Message;
                break;
            default:
                if (e.Message is { Length: > 0 } message)
                {
                    Notes.Add(message);
                }
                break;
        }
    }

    public void Apply(IEnumerable<ValidationLogEvent> events)
    {
        foreach (var e in events)
        {
            Apply(e);
        }
    }

    /// <summary>The progress a log file holds (empty when there is none).</summary>
    public static ValidationProgress FromLog(string path)
    {
        var p = new ValidationProgress();
        p.Apply(ValidationLog.ReadNew(new TrainLogReader(path)));
        return p;
    }

    /// <summary>"1,200 of 5,000 rows · 183,004 tokens · 4.2 s".</summary>
    public string Summary =>
        $"{RowsDone:N0}{(RowsOf > 0 ? $" of {RowsOf:N0}" : "")} rows · {Tokens:N0} tokens · {TrainingRuns.Duration(TimeSpan.FromSeconds(Seconds))}" +
        (TokensPerSecond is { } speed && End == ValidationEnd.None ? $" · {speed:N0} tok/s" : "");
}

// ── folders ─────────────────────────────────────────────────────────────────

/// <summary>What a validation folder is, as far as its files say.</summary>
public enum ValidationState
{
    NotStarted,
    Running,
    Finished,
    Stopped,

    /// <summary>The log stops without an ending and nothing is writing it.</summary>
    Interrupted,
}

/// <summary>A validation folder read from disk.</summary>
public sealed class ValidationInfo
{
    public required string Directory { get; init; }
    public string Name => Path.GetFileName(Directory.TrimEnd('/', '\\'));
    public ValidationState State { get; init; }
    public ValidationReportView? Report { get; init; }
    public string? Container { get; init; }
    public DateTime? Started { get; init; }
    public string? EndReason { get; init; }

    /// <summary>The server it runs on, for a validation run there; null for one run on this computer.</summary>
    public RemoteValidationLink? Remote { get; init; }

    /// <summary>report.json, when it is there.</summary>
    public string ReportPath => Path.Combine(Directory, ValidationFolders.ReportFile);

    public bool HasReport => File.Exists(ReportPath);

    /// <summary>One line for a list: "Finished · 1,200 rows · loss 2.113 · 41 failing".</summary>
    public string Summary
    {
        get
        {
            string head = State switch
            {
                ValidationState.Running when Remote is not null => $"On {Remote.ServerName ?? Remote.Server}, not known to have ended",
                ValidationState.Running => "Running",
                ValidationState.Finished => "Finished",
                ValidationState.Stopped => "Stopped" + (EndReason is { Length: > 0 } why ? $" ({why})" : ""),
                ValidationState.Interrupted => "Interrupted",
                _ => "Did not start",
            };
            if (Report is { } r)
            {
                head += $" · {r.Rows:N0} rows · loss {TrainingRuns.Loss(r.All.Loss)}" +
                        (r.All.BitsPerByte is { } bpb ? $" · {bpb.ToString("0.000", CultureInfo.InvariantCulture)} bits/byte" : "") +
                        (r.All.Failing is { } failing ? $" · {failing:N0} failing" : "") +
                        (r.All.Change is { } change ? $" · change {ValidationTableRow.Signed(change)}" : "");
            }
            return head + (Container is { Length: > 0 } c ? $" · {RemoteTraining.ContainerName(c)}" : "") +
                   (Remote is not null && State != ValidationState.Running ? $" · on {Remote.ServerName ?? Remote.Server}" : "");
        }
    }
}

/// <summary>Validation folders on disk: the files in one, listing them, naming new ones, a run's checkpoints.</summary>
public static class ValidationFolders
{
    public const string ReportFile = "report.json";
    public const string RowsFile = "rows.jsonl";
    public const string SetFile = "set.json";
    public const string StopFile = "STOP";

    /// <summary>In the folder of a validation that runs on a server: which server, and the run's name there.</summary>
    public const string RemoteFile = "remote.json";

    /// <summary>A training run's validation folder (<c>&lt;run&gt;/validation</c>).</summary>
    public const string RunFolder = "validation";

    /// <summary>True when the folder holds a validation (a log or a report).</summary>
    public static bool IsValidation(string directory) =>
        File.Exists(Path.Combine(directory, ValidationLog.FileName)) || File.Exists(Path.Combine(directory, ReportFile)) ||
        File.Exists(Path.Combine(directory, RemoteFile));

    /// <summary>Where validations go by default: beside the runs folder (<c>…/validations</c> next to <c>…/runs</c>).</summary>
    public static string BesideRuns(string runsFolder)
    {
        string full = Path.GetFullPath(runsFolder.TrimEnd('/', '\\'));
        return Path.Combine(Path.GetDirectoryName(full) ?? full, "validations");
    }

    /// <summary>A new folder for validating <paramref name="container"/>: <c>&lt;model&gt;-&lt;yyyyMMdd-HHmmss&gt;</c>, made free in <paramref name="folder"/>.</summary>
    public static string Suggest(string folder, string container, DateTime now)
    {
        string model = Path.GetFileName(container.Trim().TrimEnd('/', '\\'));
        var invalid = Path.GetInvalidFileNameChars();
        model = new string(model.Select(c => invalid.Contains(c) || char.IsWhiteSpace(c) ? '_' : c).ToArray()).Trim('.', '_');
        string stem = (model.Length > 0 ? model + "-" : "validation-") + now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture);
        return Path.Combine(folder, TrainingRuns.Free(folder, stem));
    }

    /// <summary>Asks a validation going in <paramref name="directory"/> to stop after its current batch.</summary>
    public static void RequestStop(string directory) =>
        File.WriteAllText(Path.Combine(directory, StopFile), $"stop asked for at {DateTime.Now:O}{Environment.NewLine}");

    /// <summary>The validations directly inside <paramref name="folder"/>, newest first.</summary>
    public static List<ValidationInfo> List(string folder, Func<string, bool>? isBeingWritten = null)
    {
        var list = new List<ValidationInfo>();
        try
        {
            if (!Directory.Exists(folder))
            {
                return list;
            }
            foreach (var dir in Directory.EnumerateDirectories(folder))
            {
                if (IsValidation(dir))
                {
                    list.Add(Describe(dir, isBeingWritten));
                }
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // an unreadable folder lists what was read before it
        }
        return list.OrderByDescending(v => v.Started ?? DateTime.MinValue).ThenByDescending(v => v.Name, StringComparer.OrdinalIgnoreCase).ToList();
    }

    /// <summary>Reads one validation folder. Never throws: a missing or damaged file leaves its facts out.</summary>
    public static ValidationInfo Describe(string directory, Func<string, bool>? isBeingWritten = null)
    {
        string log = Path.Combine(directory, ValidationLog.FileName);
        var progress = ValidationProgress.FromLog(log);
        var report = ValidationReportView.Load(Path.Combine(directory, ReportFile)) ?? progress.Report;
        var remote = RemoteValidation.ReadLink(directory);
        // A validation on a server is going until its mirrored log says it ended (Follow asks the server).
        bool writing = remote is not null
            ? progress.End == ValidationEnd.None && report is null
            : (isBeingWritten ?? TrainingRuns.IsBeingWritten)(log);
        var state = writing ? ValidationState.Running
            : progress.End == ValidationEnd.Finished ? ValidationState.Finished
            : progress.End == ValidationEnd.Stopped ? ValidationState.Stopped
            : report is not null ? ValidationState.Finished
            : progress.Started ? ValidationState.Interrupted
            : ValidationState.NotStarted;
        DateTime? started = progress.StartTime;
        if (started is null)
        {
            try
            {
                started = Directory.GetCreationTime(directory);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
        }
        return new ValidationInfo
        {
            Directory = directory,
            State = state,
            Report = report,
            Container = progress.Container,
            Started = started,
            EndReason = progress.EndReason,
            Remote = remote,
        };
    }

    /// <summary>A training run's checkpoints (<c>checkpoints/step-NNNNNNN</c>, complete ones only), oldest first.</summary>
    public static List<string> Checkpoints(string runDirectory)
    {
        try
        {
            string root = Path.Combine(runDirectory, "checkpoints");
            if (!Directory.Exists(root))
            {
                return [];
            }
            return Directory.EnumerateDirectories(root)
                .Select(d => Path.GetFileName(d))
                .Where(n => n.StartsWith("step-", StringComparison.Ordinal) && n.Length > 5 && n[5..].All(char.IsAsciiDigit))
                .OrderBy(n => n, StringComparer.Ordinal)
                .ToList();
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return [];
        }
    }

    /// <summary>The reports a training run's validations wrote (<c>validation/step-NNNNNNN.json</c>), oldest first.</summary>
    public static List<ValidationReportView> RunReports(string runDirectory)
    {
        try
        {
            string root = Path.Combine(runDirectory, RunFolder);
            if (!Directory.Exists(root))
            {
                return [];
            }
            return Directory.EnumerateFiles(root, "step-*.json")
                .Where(f => !f.EndsWith(".rows.jsonl", StringComparison.OrdinalIgnoreCase))
                .OrderBy(f => f, StringComparer.Ordinal)
                .Select(ValidationReportView.Load)
                .Where(r => r is not null)
                .Select(r => r!)
                .ToList();
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return [];
        }
    }

    /// <summary>The rows file of a training run's validation at <paramref name="step"/>.</summary>
    public static string RunRowsFile(string runDirectory, int step) =>
        Path.Combine(runDirectory, RunFolder, $"step-{step:D7}.rows.jsonl");
}

/// <summary>Reading numbers and text out of the log objects; a loss that is not finite is written as a string.</summary>
internal static class ValidationJson
{
    public static double? Number(JsonElement o, string name) =>
        !o.TryGetProperty(name, out var v) ? null
        : v.ValueKind == JsonValueKind.Number ? v.GetDouble()
        : v.ValueKind == JsonValueKind.String && double.TryParse(v.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out var d) ? d
        : null;

    public static long? Long(JsonElement o, string name) =>
        o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetDouble(out var d) ? (long)d : null;

    public static string? Text(JsonElement o, string name) =>
        o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
}
