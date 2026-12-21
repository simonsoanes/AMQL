using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Classify;

namespace Amql.Gui.Classify;

// What the Classify page is to AMQL Studio, without any UI and without anything else from the app: the page's
// saved settings and the snapshot its history keeps, the amql-cli arguments of each thing it does, what
// `classify preview --json` prints, the two starting points for new rules, the files "Train on this" hands the
// Train page, and the server choices as plain data. Both front ends use it; the tests compile this file on its own.

/// <summary>What the Classify page remembers between sessions (in settings.json, as <c>classify</c>).</summary>
public sealed class ClassifyPageSettings
{
    /// <summary>The plain data files to classify, in order (a run reads them as one stream).</summary>
    public List<string> DataFiles { get; set; } = new();

    /// <summary>The rules file the working copy was opened from or last saved to; empty for rules never saved.</summary>
    public string RulesFile { get; set; } = string.Empty;

    /// <summary>The working copy of the rules (the rules file's JSON), so an edit not yet saved survives a restart;
    /// null when there is none and the rules file is read instead.</summary>
    public string? RulesJson { get; set; }

    /// <summary>The classifier's server: a choice's id (<see cref="ClassifierServerList.LocalId"/>, a remote server's
    /// id, <see cref="ClassifierServerList.UrlId"/>) or empty for none chosen.</summary>
    public string Server { get; set; } = string.Empty;

    /// <summary>The address typed when <see cref="Server"/> is <see cref="ClassifierServerList.UrlId"/>.</summary>
    public string ServerUrl { get; set; } = string.Empty;

    /// <summary>The model on the server that classifies or decides.</summary>
    public string Model { get; set; } = string.Empty;

    /// <summary>The folder runs are listed from and new runs go into; empty for the default.</summary>
    public string RunsFolder { get; set; } = string.Empty;

    /// <summary>The new run's name: its folder inside <see cref="RunsFolder"/>.</summary>
    public string RunName { get; set; } = string.Empty;

    /// <summary>False once the run name has been typed by hand, so choosing rules or data no longer renames it.</summary>
    public bool AutoName { get; set; } = true;

    /// <summary>--batch for this run, over the rules; null for the rules' own.</summary>
    public int? Batch { get; set; }

    /// <summary>--concurrency for this run, over the rules; null for the rules' own.</summary>
    public int? Concurrency { get; set; }

    /// <summary>--block-rows for this run, over the rules; null for the rules' own.</summary>
    public long? BlockRows { get; set; }

    /// <summary>--block-mb for this run, over the rules; null for the rules' own.</summary>
    public double? BlockMegabytes { get; set; }

    /// <summary>--limit: pause after this many rows read; null for no limit.</summary>
    public long? Limit { get; set; }

    /// <summary>Rows the preview classifies.</summary>
    public int PreviewRows { get; set; } = ClassifyArguments.DefaultPreviewRows;

    /// <summary>Rules files opened or saved, newest first (at most <see cref="MaxRecent"/>).</summary>
    public List<string> RecentRules { get; set; } = new();

    public const int MaxRecent = 10;

    /// <summary>Puts a rules file at the top of <see cref="RecentRules"/>.</summary>
    public void AddRecent(string path)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            return;
        }
        string full = Path.GetFullPath(path);
        RecentRules.RemoveAll(p => string.Equals(p, full, StringComparison.OrdinalIgnoreCase));
        RecentRules.Insert(0, full);
        if (RecentRules.Count > MaxRecent)
        {
            RecentRules.RemoveRange(MaxRecent, RecentRules.Count - MaxRecent);
        }
    }

    /// <summary>The data files named, trimmed, empty entries left out.</summary>
    public List<string> DataList => DataFiles.Select(d => d.Trim()).Where(d => d.Length > 0).ToList();

    public ClassifyPageSettings Clone()
    {
        var copy = (ClassifyPageSettings)MemberwiseClone();
        copy.DataFiles = new List<string>(DataFiles);
        copy.RecentRules = new List<string>(RecentRules);
        return copy;
    }
}

/// <summary>
/// One entry of the Classify page's history: the whole configuration, the rules' content included, so stepping
/// back restores the rules as they were and not only their path. The recent-files list is not part of it.
/// </summary>
public sealed class ClassifySnapshot
{
    public List<string> DataFiles { get; set; } = new();
    public string RulesFile { get; set; } = string.Empty;
    public string? RulesJson { get; set; }
    public string Server { get; set; } = string.Empty;
    public string ServerUrl { get; set; } = string.Empty;
    public string Model { get; set; } = string.Empty;
    public string RunsFolder { get; set; } = string.Empty;
    public string RunName { get; set; } = string.Empty;
    public int? Batch { get; set; }
    public int? Concurrency { get; set; }
    public long? BlockRows { get; set; }
    public double? BlockMegabytes { get; set; }
    public long? Limit { get; set; }
    public int PreviewRows { get; set; } = ClassifyArguments.DefaultPreviewRows;

    public static ClassifySnapshot From(ClassifyPageSettings s) => new()
    {
        DataFiles = new List<string>(s.DataFiles),
        RulesFile = s.RulesFile,
        RulesJson = s.RulesJson,
        Server = s.Server,
        ServerUrl = s.ServerUrl,
        Model = s.Model,
        RunsFolder = s.RunsFolder,
        RunName = s.RunName,
        Batch = s.Batch,
        Concurrency = s.Concurrency,
        BlockRows = s.BlockRows,
        BlockMegabytes = s.BlockMegabytes,
        Limit = s.Limit,
        PreviewRows = s.PreviewRows,
    };

    /// <summary>Puts this configuration into the page's settings (the recent files stay as they are). The run name is
    /// then the snapshot's, typed by hand as far as renaming goes.</summary>
    public void ApplyTo(ClassifyPageSettings s)
    {
        s.DataFiles = new List<string>(DataFiles);
        s.RulesFile = RulesFile;
        s.RulesJson = RulesJson;
        s.Server = Server;
        s.ServerUrl = ServerUrl;
        s.Model = Model;
        s.RunsFolder = RunsFolder;
        s.RunName = RunName;
        s.AutoName = RunName.Length == 0;
        s.Batch = Batch;
        s.Concurrency = Concurrency;
        s.BlockRows = BlockRows;
        s.BlockMegabytes = BlockMegabytes;
        s.Limit = Limit;
        s.PreviewRows = PreviewRows;
    }
}

/// <summary>Everything one <c>amql-cli classify run</c> is started with. Null overrides are left to the rules.</summary>
public sealed record ClassifyRunRequest
{
    public required string Rules { get; init; }
    public required IReadOnlyList<string> Data { get; init; }
    public required string Out { get; init; }
    public bool Resume { get; init; }
    public bool Force { get; init; }
    public long? Limit { get; init; }
    public string? Server { get; init; }
    public string? Model { get; init; }
    public int? Batch { get; init; }
    public int? Concurrency { get; init; }
    public long? BlockRows { get; init; }
    public double? BlockMegabytes { get; init; }
}

/// <summary>The amql-cli arguments of each thing the Classify page does (after the command name <c>classify</c>).
/// The API key is never among them: it goes to the process in <see cref="ApiKeyVariable"/>.</summary>
public static class ClassifyArguments
{
    public const string Command = "classify";

    /// <summary>The environment variable amql-cli reads the classifier's API key from.</summary>
    public const string ApiKeyVariable = "AMQL_CLASSIFY_API_KEY";

    /// <summary><c>classify preview</c>'s own number of rows.</summary>
    public const int DefaultPreviewRows = 20;

    /// <summary><c>classify detect</c>'s own number of sample rows.</summary>
    public const int DefaultDetectRows = 50;

    private static string Num(double v) => v.ToString("0.############", CultureInfo.InvariantCulture);

    private static string Num(long v) => v.ToString(CultureInfo.InvariantCulture);

    /// <summary><c>run --rules … --data … --out …</c> and whatever the request overrides.</summary>
    public static List<string> Run(ClassifyRunRequest r)
    {
        var a = new List<string> { "run", "--rules", r.Rules.Trim() };
        var data = r.Data.Select(d => d.Trim()).Where(d => d.Length > 0).ToList();
        foreach (var file in data.Count == 0 ? new List<string> { "" } : data)
        {
            a.Add("--data");
            a.Add(file);
        }
        a.Add("--out");
        a.Add(r.Out.Trim());
        if (r.Resume) a.Add("--resume");
        if (r.Force) a.Add("--force");
        if (r.Limit is { } limit) { a.Add("--limit"); a.Add(Num(limit)); }
        if (!string.IsNullOrWhiteSpace(r.Server)) { a.Add("--server"); a.Add(r.Server.Trim()); }
        if (!string.IsNullOrWhiteSpace(r.Model)) { a.Add("--model"); a.Add(r.Model.Trim()); }
        if (r.Batch is { } batch) { a.Add("--batch"); a.Add(Num(batch)); }
        if (r.Concurrency is { } concurrency) { a.Add("--concurrency"); a.Add(Num(concurrency)); }
        if (r.BlockRows is { } rows) { a.Add("--block-rows"); a.Add(Num(rows)); }
        if (r.BlockMegabytes is { } mb) { a.Add("--block-mb"); a.Add(Num(mb)); }
        return a;
    }

    /// <summary><c>preview --rules … --data … [--rows n] --json</c>: the first rows of one file, decided, nothing written.</summary>
    public static List<string> Preview(string rules, string data, int rows = DefaultPreviewRows)
    {
        var a = new List<string> { "preview", "--rules", rules.Trim(), "--data", data.Trim() };
        if (rows != DefaultPreviewRows)
        {
            a.Add("--rows");
            a.Add(Num(rows));
        }
        a.Add("--json");
        return a;
    }

    /// <summary><c>detect &lt;file&gt; [--rows n] --json</c>.</summary>
    public static List<string> Detect(string file, int rows = DefaultDetectRows)
    {
        var a = new List<string> { "detect", file.Trim() };
        if (rows != DefaultDetectRows)
        {
            a.Add("--rows");
            a.Add(Num(rows));
        }
        a.Add("--json");
        return a;
    }

    /// <summary><c>models --server &lt;url&gt; --json</c>.</summary>
    public static List<string> Models(string server) => new() { "models", "--server", server.Trim(), "--json" };

    /// <summary>The environment a command runs with: the key in <see cref="ApiKeyVariable"/>, or nothing.</summary>
    public static IReadOnlyDictionary<string, string>? Environment(string? apiKey) =>
        string.IsNullOrEmpty(apiKey) ? null : new Dictionary<string, string> { [ApiKeyVariable] = apiKey };

    /// <summary>The whole command line as text, for showing and copying (the key is never on it).</summary>
    public static string CommandLine(IEnumerable<string> arguments) =>
        "amql-cli " + Command + " " + string.Join(' ', arguments.Select(a =>
            a.Length == 0 || a.Any(char.IsWhiteSpace) || a.Contains('"') ? "\"" + a.Replace("\"", "\\\"") + "\"" : a));
}

/// <summary>One row of <c>classify preview --json</c>: what the rules make of it.</summary>
public sealed record ClassifyPreviewRow
{
    /// <summary>The row's number in the file, from 1 (or as the CLI counts it).</summary>
    public long Row { get; init; }
    public string? Label { get; init; }
    public double? Confidence { get; init; }

    /// <summary>The rule that decided it (its name, or "rule 3"), "otherwise", or the stage.</summary>
    public string? Rule { get; init; }

    /// <summary>before, duplicate, rules, otherwise or failed.</summary>
    public string? Stage { get; init; }

    /// <summary>For a duplicate, what it repeats in words: "same as row 12", "like row 12 (0.93)"; else null.</summary>
    public string? Duplicate { get; init; }

    /// <summary>The output it goes to; null when it is dropped or failed.</summary>
    public string? Output { get; init; }
    public bool Failed { get; init; }
    public string? Error { get; init; }

    /// <summary>The record that would be written, field by field.</summary>
    public IReadOnlyList<KeyValuePair<string, string?>> Record { get; init; } = [];

    /// <summary>Where it goes, in words: an output, "dropped", or "failed: why".</summary>
    public string Where => Failed ? "failed" + (Error is { Length: > 0 } e ? ": " + e : "") : Output ?? "dropped";

    /// <summary>The record as one line: <c>field=value · field=value</c>.</summary>
    public string RecordText => string.Join(" · ", Record.Select(p => $"{p.Key}={p.Value}"));
}

/// <summary>Reads what <c>amql-cli classify preview --json</c> printed.</summary>
public static class ClassifyPreview
{
    /// <summary>
    /// The rows in <paramref name="output"/>: the JSON the command printed (an array of rows, or an object with
    /// <c>rows</c>), found among its lines. Each row is read by these names, whichever are there:
    /// <c>row</c>/<c>ordinal</c>/<c>index</c>; <c>label</c>; <c>confidence</c>; <c>rule</c>/<c>ruleName</c>/<c>matched</c>
    /// (text, or an object with <c>name</c>, <c>stage</c>, <c>output</c>); <c>stage</c>; <c>output</c>;
    /// <c>failed</c>; <c>error</c>; <c>record</c> (an object, or a list of {name, value}); and a <c>decision</c>
    /// object holding label and confidence. Null when no JSON is found.
    /// </summary>
    public static List<ClassifyPreviewRow>? Parse(string output)
    {
        var node = FindJson(output);
        JsonArray? rows = node switch
        {
            JsonArray a => a,
            JsonObject o when o["rows"] is JsonArray a => a,
            JsonObject o when o["results"] is JsonArray a => a,
            _ => null,
        };
        if (rows is null)
        {
            return null;
        }
        var list = new List<ClassifyPreviewRow>();
        long n = 0;
        foreach (var item in rows)
        {
            n++;
            if (item is not JsonObject r)
            {
                continue;
            }
            var decision = r["decision"] as JsonObject;
            string? label = Text(r["label"]) ?? Text(decision?["label"]);
            double? confidence = Number(r["confidence"]) ?? Number(decision?["confidence"]);
            string? rule = null, stage = Text(r["stage"]), output1 = null;
            bool outputGiven = false;
            switch (r["rule"] ?? r["ruleName"] ?? r["matched"] ?? r["match"])
            {
                case JsonObject m:
                    rule = Text(m["name"]) ?? Text(m["ruleName"]) ?? Text(m["rule"]);
                    stage ??= Text(m["stage"]);
                    if (m.ContainsKey("output"))
                    {
                        output1 = Text(m["output"]);
                        outputGiven = true;
                    }
                    if (m["record"] is { } mr && !r.ContainsKey("record"))
                    {
                        r = (JsonObject)r.DeepClone();
                        r["record"] = mr.DeepClone();
                    }
                    break;
                case JsonValue v:
                    rule = Text(v);
                    break;
            }
            if (r.ContainsKey("output"))
            {
                output1 = Text(r["output"]);
                outputGiven = true;
            }
            string? error = Text(r["error"]) ?? Text(decision?["error"]) ?? Text(r["readError"]);
            // amql-cli marks a row that could not be decided by sending it to the "failed" output.
            bool failed = r["failed"] is JsonValue fv && fv.TryGetValue(out bool f) ? f
                : string.Equals(stage, "failed", StringComparison.OrdinalIgnoreCase)
                  || string.Equals(output1, ClassifyRules.FailedOutput, StringComparison.Ordinal)
                  || (error is { Length: > 0 } && !outputGiven);
            string? duplicate = r["duplicate"] is JsonObject dup ? DuplicateText(dup) : null;
            list.Add(new ClassifyPreviewRow
            {
                Row = (long?)Number(r["row"]) ?? (long?)Number(r["ordinal"]) ?? (long?)Number(r["index"]) ?? n,
                Label = label,
                Confidence = confidence,
                Rule = duplicate ?? rule ?? stage,
                Stage = stage,
                Output = failed ? null : output1,
                Failed = failed,
                Error = error,
                Duplicate = duplicate,
                Record = Record(r["record"]),
            });
        }
        return list;
    }

    /// <summary>The CLI's <c>duplicate</c> object ({kind, input, row, similarity}) in words.</summary>
    private static string DuplicateText(JsonObject d)
    {
        string where = $"row {(long?)Number(d["row"]) ?? 0}" + ((long?)Number(d["input"]) is > 0 and var input ? $" of input {input + 1}" : "");
        return Text(d["kind"]) == "fuzzy"
            ? $"like {where} ({(Number(d["similarity"]) ?? 0).ToString("0.00", CultureInfo.InvariantCulture)})"
            : $"same as {where}";
    }

    private static JsonNode? FindJson(string output)
    {
        string text = output.Trim();
        if (TryParse(text) is { } whole)
        {
            return whole;
        }
        // Other lines around it: the JSON starts at the first line that opens an array or an object.
        var lines = text.Split('\n');
        for (int i = 0; i < lines.Length; i++)
        {
            string line = lines[i].TrimStart();
            if (line.StartsWith('[') || line.StartsWith('{'))
            {
                if (TryParse(string.Join('\n', lines[i..])) is { } rest)
                {
                    return rest;
                }
                if (TryParse(line) is { } one && (one is JsonArray || one is JsonObject o && (o["rows"] is JsonArray || o["results"] is JsonArray)))
                {
                    return one;
                }
            }
        }
        return null;
    }

    private static JsonNode? TryParse(string text)
    {
        try
        {
            return JsonNode.Parse(text);
        }
        catch (JsonException)
        {
            return null;
        }
    }

    private static string? Text(JsonNode? node) => node switch
    {
        null => null,
        JsonValue v when v.TryGetValue(out string? s) => s,
        JsonValue v => v.ToJsonString(),
        _ => node.ToJsonString(),
    };

    private static double? Number(JsonNode? node) => node is JsonValue v
        ? v.TryGetValue(out double d) ? d
        : v.TryGetValue(out string? s) && double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out double p) ? p
        : null
        : null;

    private static IReadOnlyList<KeyValuePair<string, string?>> Record(JsonNode? node)
    {
        var list = new List<KeyValuePair<string, string?>>();
        switch (node)
        {
            case JsonObject o:
                foreach (var (k, v) in o)
                {
                    list.Add(new(k, Text(v)));
                }
                break;
            case JsonArray a:
                foreach (var item in a)
                {
                    if (item is JsonObject p && Text(p["name"] ?? p["key"] ?? p["field"]) is { } name)
                    {
                        list.Add(new(name, Text(p["value"])));
                    }
                }
                break;
        }
        return list;
    }
}

/// <summary>The two starting points offered for new rules, made from generic parts only.</summary>
public static class ClassifyStarters
{
    /// <summary>The classifier's text for these columns: the one column, or each on its own line.</summary>
    public static string TextTemplate(IReadOnlyList<string> columns) =>
        columns.Count == 0 ? "{text}" : string.Join("\n", columns.Select(c => "{" + c + "}"));

    /// <summary>A folder name for an output from a label: lower case, anything a folder cannot hold made a dash.</summary>
    public static string OutputName(string label, int index)
    {
        var sb = new StringBuilder();
        foreach (char ch in label.Trim().ToLowerInvariant())
        {
            sb.Append(char.IsLetterOrDigit(ch) || ch is '-' or '_' or '.' ? ch : '-');
        }
        string name = sb.ToString().Trim('-', '.');
        return name.Length == 0 || !ClassifyRules.IsOutputName(name) ? $"label-{index + 1}" : name;
    }

    private static ClassifyRules Base(string name, IReadOnlyList<string> columns, string server, string? model) => new()
    {
        Name = name,
        Input = new InputSpec { Columns = columns.ToList() },
        Classifier = new ClassifierSpec { Kind = "classify", Server = server, Model = string.IsNullOrWhiteSpace(model) ? null : model, Text = TextTemplate(columns) },
    };

    /// <summary>
    /// "Sort by label": one rule and one JSONL output for each label typed (every column, then label and confidence),
    /// and the rows whose label is none of them into <c>other</c>. Nothing is marked for training.
    /// </summary>
    public static ClassifyRules SortByLabel(IReadOnlyList<string> columns, IEnumerable<string> labels, string server, string? model)
    {
        var rules = Base("sort by label", columns, server, model);
        var used = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { "other" };
        int i = 0;
        foreach (var label in labels.Select(l => l.Trim()).Where(l => l.Length > 0).Distinct(StringComparer.OrdinalIgnoreCase))
        {
            string output = OutputName(label, i);
            while (!used.Add(output))
            {
                output += "-" + (i + 1);
            }
            rules.Rules.Add(new RuleSpec
            {
                Name = label,
                When = new ConditionGroup { Conditions = { new Condition { Field = "label", Op = "equals", Value = JsonValue.Create(label) } } },
                Then = new RuleOutcome { Output = output },
            });
            rules.Outputs[output] = new OutputSpec { Format = "jsonl" };
            i++;
        }
        rules.Otherwise = new RuleOutcome { Output = "other" };
        rules.Outputs["other"] = new OutputSpec { Format = "jsonl" };
        return rules;
    }

    /// <summary>
    /// "Keep or drop": the rows the classifier gives at least <paramref name="threshold"/> confidence (and, when
    /// <paramref name="label"/> is given, that label) go to <c>keep</c>, marked for training with the classifier's
    /// text as their <c>text</c>; the rest are dropped.
    /// </summary>
    public static ClassifyRules KeepOrDrop(IReadOnlyList<string> columns, string server, string? model, double threshold, string? label = null)
    {
        var rules = Base("keep or drop", columns, server, model);
        var when = new ConditionGroup();
        if (!string.IsNullOrWhiteSpace(label))
        {
            when.Conditions.Add(new Condition { Field = "label", Op = "equals", Value = JsonValue.Create(label.Trim()) });
        }
        when.Conditions.Add(new Condition { Field = "confidence", Op = ">=", Value = JsonValue.Create(threshold) });
        rules.Rules.Add(new RuleSpec { Name = "keep", When = when, Then = new RuleOutcome { Output = "keep" } });
        rules.Otherwise = new RuleOutcome { Output = null };
        var record = new OrderedDictionary<string, string>(StringComparer.Ordinal) { ["text"] = TextTemplate(columns) };
        rules.Outputs["keep"] = new OutputSpec { Format = "jsonl", Record = record, Train = true };
        return rules;
    }
}

/// <summary>"Train on this": an output's blocks, as data files for the Train page.</summary>
public static class ClassifyTrainOn
{
    /// <summary>The outputs a run's rules mark for training (the rules it ran with, in its folder), in order.</summary>
    public static List<string> TrainOutputs(string runDirectory)
    {
        try
        {
            string path = Path.Combine(runDirectory, ClassifyRuns.RulesFile);
            return File.Exists(path) ? ClassifyRules.Load(path).Outputs.Where(o => o.Value.Train).Select(o => o.Key).ToList() : new List<string>();
        }
        catch (Exception e) when (e is ClassifyRulesException or IOException or UnauthorizedAccessException or JsonException)
        {
            return new List<string>();
        }
    }

    /// <summary>The closed blocks of <paramref name="output"/> that are on disk, in the order they were written.</summary>
    public static List<string> Files(ClassifyRunInfo run, string output) =>
        run.BlockPaths(output).Where(File.Exists).ToList();

    /// <summary>Makes <paramref name="files"/> the training data of <paramref name="form"/> (the list is replaced), and
    /// <paramref name="heldOut"/>, when given, its held-out file.</summary>
    public static void Into(Training.TrainingSettings form, IReadOnlyList<string> files, string? heldOut = null)
    {
        form.DataFiles = files.ToList();
        if (heldOut is not null)
        {
            form.EvalFile = heldOut;
        }
    }

    /// <summary>
    /// The held-out file "Train on this" fills in for an output with a held-out twin: the twin's one closed block. With
    /// several blocks the Train page's one held-out file cannot take them all, so none is chosen and
    /// <c>Note</c> says what to do; with none, both are null and the held-out file is left as it was.
    /// </summary>
    public static (string? File, string? Note) HeldOut(ClassifyRunInfo run, string output)
    {
        string twin = OutputSpec.HeldOutName(output);
        var blocks = Files(run, twin);
        return blocks.Count switch
        {
            0 => (null, null),
            1 => (blocks[0], $"The held-out file becomes {twin}'s block, so the Train page measures the loss on rows the run does not train on."),
            _ => (null, $"{twin} has {blocks.Count} blocks and the Train page takes one held-out file, so the held-out file is left as it was: " +
                        "join the blocks into one file (they are JSON lines) and choose it there, or make the run's blocks larger."),
        };
    }
}

/// <summary>A server the classifier can be on, as data.</summary>
/// <param name="Key">The API key, read only when the server is resolved (never shown, never logged).</param>
public sealed record KnownServer(string Id, string Label, string Url, Func<string?> Key);

/// <summary>The classifier's server choices, from what Studio knows; the app's <c>ClassifierServers</c> fills these in.</summary>
public static class ClassifierServerList
{
    /// <summary>This computer's server.</summary>
    public const string LocalId = "local";

    /// <summary>An address typed in.</summary>
    public const string UrlId = "url";

    /// <summary>
    /// This computer's server first when it runs (or when <paramref name="keep"/> chooses it), each remote server, and
    /// last "a URL". Labels name the address.
    /// </summary>
    public static List<(string Id, string Label)> Choices(KnownServer local, bool localRunning, IEnumerable<KnownServer> remotes, string? keep = null)
    {
        var list = new List<(string, string)>();
        if (localRunning)
        {
            list.Add((LocalId, $"This computer's server  ·  {local.Url}"));
        }
        else if (keep == LocalId)
        {
            list.Add((LocalId, "This computer's server (not running)"));
        }
        foreach (var r in remotes)
        {
            list.Add((r.Id, $"{r.Label}  ·  {r.Url}"));
        }
        list.Add((UrlId, "Another server, by its address"));
        return list;
    }

    /// <summary>
    /// The address and key of a choice: this computer's server, a remote server by id, or anything starting
    /// http:// or https:// taken as an address with no key. Null for <see cref="UrlId"/> (its address is typed
    /// separately), an unknown id or nothing.
    /// </summary>
    public static (string Url, string? ApiKey)? Resolve(string? idOrUrl, KnownServer local, IEnumerable<KnownServer> remotes)
    {
        string choice = idOrUrl?.Trim() ?? "";
        if (choice.Length == 0 || choice == UrlId)
        {
            return null;
        }
        if (choice.StartsWith("http://", StringComparison.OrdinalIgnoreCase) || choice.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
        {
            return (choice.TrimEnd('/'), null);
        }
        if (choice == LocalId)
        {
            return (local.Url, Blank(local.Key()));
        }
        return remotes.FirstOrDefault(r => r.Id == choice) is { } remote ? (remote.Url, Blank(remote.Key())) : null;
    }

    /// <summary>The choice whose address is <paramref name="url"/> (this computer's first), or null.</summary>
    public static string? IdOf(string url, KnownServer local, IEnumerable<KnownServer> remotes)
    {
        static string Norm(string u) => u.Trim().TrimEnd('/');
        if (url.Trim().Length == 0)
        {
            return null;
        }
        if (string.Equals(Norm(local.Url), Norm(url), StringComparison.OrdinalIgnoreCase))
        {
            return LocalId;
        }
        return remotes.FirstOrDefault(r => string.Equals(Norm(r.Url), Norm(url), StringComparison.OrdinalIgnoreCase))?.Id;
    }

    private static string? Blank(string? key) => string.IsNullOrEmpty(key) ? null : key;
}

/// <summary>Rules, data and runs in words, for both front ends.</summary>
public static class ClassifyText
{
    private static string Num(double v) => v.ToString("0.###", CultureInfo.InvariantCulture);

    /// <summary>"CSV, comma-separated, with a header · 12.3 MB · 4 columns: question (text, 100%), …".</summary>
    public static string Detection(DetectedData d)
    {
        var parts = new List<string>();
        string format = d.Format.ToUpperInvariant();
        if (d.Format is "csv" or "tsv")
        {
            format += ", " + Delimiter(d.Delimiter) + ", " + (d.Header ? "with a header" : "no header");
        }
        else if (d.Format == "json" && d.RecordPath is { Length: > 0 } path)
        {
            format += ", records at " + path;
        }
        if (d.Compressed)
        {
            format += ", gzip";
        }
        parts.Add(format);
        parts.Add(Bytes(d.FileBytes));
        parts.Add($"{d.Columns.Count} column{(d.Columns.Count == 1 ? "" : "s")}: " +
                  string.Join(", ", d.Columns.Select(c => $"{c.Name} ({c.Kind}, {c.FillRate * 100:0}%)")));
        if (d.Truncated)
        {
            parts.Add($"described from the first {Bytes(DataFormat.DetectBytes)}");
        }
        return string.Join(" · ", parts);
    }

    public static string Delimiter(char? c) => c switch
    {
        ',' => "comma-separated",
        '\t' => "tab-separated",
        ';' => "semicolon-separated",
        '|' => "pipe-separated",
        null => "delimited",
        { } other => $"separated by '{other}'",
    };

    public static string Bytes(long bytes) => bytes switch
    {
        >= 1L << 30 => $"{bytes / (double)(1L << 30):0.0} GB",
        >= 1L << 20 => $"{bytes / (double)(1L << 20):0.0} MB",
        >= 1L << 10 => $"{bytes / 1024.0:0.0} KB",
        _ => $"{bytes} bytes",
    };

    /// <summary>A condition as a phrase: <c>label equals refusal</c>, <c>confidence &gt;= 0.8</c>, <c>answer empty</c>.</summary>
    public static string Condition(Condition c) =>
        c.Op is "empty" or "not-empty" ? $"{c.Field} is {(c.Op == "empty" ? "empty" : "not empty")}"
        : $"{c.Field} {c.Op} {Value(c.Value)}";

    public static string Value(JsonNode? value) => value switch
    {
        null => "(nothing)",
        JsonValue v when v.TryGetValue(out string? s) => s,
        _ => value.ToJsonString(),
    };

    /// <summary>A rule as one line: <c>refusal: label equals refusal and confidence &gt;= 0.8 → refusals (sets kind)</c>.</summary>
    public static string Rule(RuleSpec rule, int index)
    {
        string name = string.IsNullOrWhiteSpace(rule.Name) ? $"rule {index + 1}" : rule.Name!;
        string when = rule.When is not { Conditions.Count: > 0 } w ? "always"
            : string.Join(w.Any ? " or " : " and ", w.Conditions.Select(Condition));
        return $"{name}: {when} → {Outcome(rule.Then)}";
    }

    public static string Outcome(RuleOutcome then) =>
        (then.Output is { Length: > 0 } o ? o : "drop the row") +
        (then.Set is { Count: > 0 } set ? $" (sets {string.Join(", ", set.Keys)})" : "");

    /// <summary>The classifier's input in a line.</summary>
    public static string Input(ClassifierSpec c) => c.IsDecisions
        ? "decisions: state " + (c.StateColumns is { } cols ? "of the columns " + string.Join(", ", cols) : Quote(c.State)) +
          $"; {c.Questions?.Count ?? 0} question{(c.Questions?.Count == 1 ? "" : "s")}" +
          (c.AnswerQuestion is { } a ? $"; the label is the answer to {a}" : "")
        : c.Premise is not null || c.Hypothesis is not null
            ? $"classify a pair: premise {Quote(c.Premise)}, hypothesis {Quote(c.Hypothesis)}"
            : $"classify the text {Quote(c.Text)}";

    private static string Quote(string? template) => template is null ? "(none)" : "\"" + template.Replace("\n", "\\n") + "\"";

    /// <summary>The rules in a few lines: the classifier, each rule, the outputs (which train), the block size.</summary>
    public static List<string> Summary(ClassifyRules rules)
    {
        var lines = new List<string>
        {
            rules.Classifier.IsNone
                ? "Classifier: none (no server, no model, no request): the rules sort on the columns alone"
                : $"Classifier: {rules.Classifier.Model ?? "(no model)"} on {(rules.Classifier.Server.Length > 0 ? rules.Classifier.Server : "(no server)")}; {Input(rules.Classifier)}",
        };
        for (int i = 0; i < rules.Before.Count; i++)
        {
            lines.Add("Before: " + Rule(rules.Before[i], i));
        }
        for (int i = 0; i < rules.Rules.Count; i++)
        {
            lines.Add("Rule: " + Rule(rules.Rules[i], i));
        }
        lines.Add("Otherwise: " + Outcome(rules.Otherwise));
        foreach (var (name, o) in rules.Outputs)
        {
            lines.Add($"Output {name}: {o.Format}, " +
                      (o.Record is { } r ? $"fields {string.Join(", ", r.Keys)}" : "every column, then label and confidence") +
                      (o.Train ? "; trains" : "") + Shares(name, o));
        }
        lines.Add(Dedupe(rules.Dedupe));
        lines.Add($"Blocks of {rules.Block.Rows:N0} rows or {Num(rules.Block.Megabytes)} MB");
        return lines;
    }

    /// <summary>An output's share, limit and held-out rows as a phrase: <c>; keeps 0.1; at most 50,000; holds out 0.02 by question</c>.</summary>
    public static string Shares(string name, OutputSpec o) =>
        (o.Sample is { } s ? $"; keeps {Num(s)} of its rows" : "") +
        (o.Limit is { } l ? $"; at most {l.ToString("N0", CultureInfo.InvariantCulture)} rows" : "") +
        (o.HeldOut is { } h ? $"; holds out {Num(h.Share)} into {OutputSpec.HeldOutName(name)}{(h.By.Count > 0 ? " by " + string.Join(", ", h.By) : "")}" : "");

    /// <summary>The duplicates settings in a line: <c>Duplicates: exact and fuzzy (0.9, word 3-shingles) on question, answer; case, whitespace, unicode; to duplicates; 512 MB</c>.</summary>
    public static string Dedupe(DedupeSpec? d)
    {
        if (d is null)
        {
            return "Duplicates: not looked for";
        }
        string kind = d.Exact && d.Fuzzy.Enabled ? "exact and fuzzy" : d.Fuzzy.Enabled ? "fuzzy only" : "exact";
        if (d.Fuzzy.Enabled)
        {
            kind += $" ({Num(d.Fuzzy.Threshold)}, {(d.Fuzzy.Shingle == "chars" ? "character" : "word")} {d.Fuzzy.Size}-shingles)";
        }
        string on = d.Template is { } t ? "the text " + Quote(t) : d.Fields.Count > 0 ? string.Join(", ", d.Fields) : "every column";
        var n = d.Normalise;
        var boxes = new List<string>();
        if (n.Case) boxes.Add("case");
        if (n.Whitespace) boxes.Add("whitespace");
        if (n.Punctuation) boxes.Add("punctuation");
        if (n.Unicode) boxes.Add("unicode");
        string ignoring = boxes.Count == 0 ? "compared as written" : "ignoring " + string.Join(", ", boxes);
        string to = d.Output is { Length: > 0 } o ? "written to " + o : "dropped";
        return $"Duplicates: {kind} on {on}; {ignoring}; {to}; {d.MemoryMegabytes:N0} MB";
    }

    /// <summary>The duplicates a run has found, to follow its other counts: <c> · 120 exact and 34 fuzzy duplicates</c>, or nothing when the run does not look for them.</summary>
    public static string Duplicates(ClassifyProgress p) =>
        p.Dedupe ? $" · {p.ExactDuplicates:N0} exact and {p.FuzzyDuplicates:N0} fuzzy duplicates" : "";

    /// <summary>A run's state and counts in a line, for the list of runs.</summary>
    public static string Run(ClassifyRunInfo run)
    {
        string state = run.State switch
        {
            ClassifyRunState.Running => "running",
            ClassifyRunState.Paused => "paused",
            ClassifyRunState.Finished => run.EndedEarly is null ? "finished" : "finished early (every output full)",
            ClassifyRunState.Stopped => "stopped" + (run.Reason is { Length: > 0 } r ? $" ({r})" : ""),
            ClassifyRunState.Interrupted => "interrupted",
            _ => "not started",
        };
        var c = run.Counts;
        string counts = $"{c.Read:N0} read, {c.Decided:N0} decided, {c.Dropped:N0} dropped, {c.Failed:N0} failed";
        if (c.ExactDuplicates + c.FuzzyDuplicates > 0 || run.Dedupe is { Length: > 0 })
        {
            counts += $", {c.ExactDuplicates:N0} exact and {c.FuzzyDuplicates:N0} fuzzy duplicates";
        }
        string outputs = c.Outputs.Count == 0 ? "" : " · " + string.Join(", ", c.Outputs.Select(o => $"{o.Key} {o.Value:N0}"));
        return $"{state} · {counts}{outputs}";
    }

    /// <summary>A time span as "3 h 20 min", "12 min", "40 s".</summary>
    public static string Duration(TimeSpan t) =>
        t.TotalHours >= 1 ? $"{(int)t.TotalHours} h {t.Minutes} min"
        : t.TotalMinutes >= 1 ? $"{(int)t.TotalMinutes} min"
        : $"{Math.Max(0, (int)t.TotalSeconds)} s";
}
