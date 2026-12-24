using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Classify;
using Amql.Hf;
using Amql.Hf.Datasets;
using Amql.Inference;
using Amql.Merge;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Cli;

// Corpus validation (docs/corpus-validation.md): `amql-cli validate`, and the frozen set `train --validate` scores
// every few steps (Program.Train.cs calls ValidationForTraining).

internal static partial class Program
{
    /// <summary>Where a validation set's rows come from and how they are classed.</summary>
    private sealed class ValidationInput
    {
        public required List<string> Files { get; init; }
        public string? TextField { get; init; }
        public string? ClassField { get; init; }
        public string? RulesPath { get; init; }
        public string? ClassifyServer { get; init; }
        public string? ClassifyModel { get; init; }
        public string? ClassifyApiKey { get; init; }

        /// <summary><c>--classify-hosts</c>: the only hosts the classifier may be reached at (a server's run passes its
        /// <c>--judge-hosts</c>); every connection is checked on the address it connects to. Null: any.</summary>
        public Amql.Persona.JudgeHosts? Hosts { get; init; }

        public bool ClassByLabel { get; init; }
        public int SeqLen { get; init; }
        public int? Eos { get; init; }

        public JsonObject Record() => new()
        {
            ["files"] = new JsonArray(Files.Select(f => (JsonNode)f).ToArray()),
            ["textField"] = TextField,
            ["classField"] = ClassField,
            ["classify"] = RulesPath is null ? null : Path.GetFullPath(RulesPath),
            ["classifyServer"] = ClassifyServer,
            ["classifyModel"] = ClassifyModel,
            ["classBy"] = ClassByLabel ? "label" : RulesPath is null ? null : "output",
        };
    }

    private const int ValidationPreviewChars = 160;

    /// <summary>
    /// Reads, classes and tokenises the rows of <paramref name="v"/> into a set; the caller saves it into
    /// <paramref name="folder"/> (a classifier's outputs are written there as it goes).
    /// A row is a JSON record or a CSV/TSV line (<c>text</c>, or <c>prompt</c> and <c>completion</c>), or a whole
    /// plain-text file; it is tokenised as a line of <c>train --data</c> is (<see cref="TrainExample"/>).
    /// </summary>
    private static ValidationSet BuildValidationSet(ValidationInput v, HfTokenizer tokenizer, string folder, Action<string> note)
    {
        var set = new ValidationSet { Files = ValidationFileNames(v.Files), SeqLen = v.SeqLen };
        var byteLengths = new Dictionary<int, int>();
        int notes = 0;
        void Note(string message)
        {
            if (notes++ < 20)
            {
                note(message + (notes == 20 ? " (further such rows are counted, not noted)" : ""));
            }
        }
        void Add(int file, long ordinal, string? cls, JsonObject record)
        {
            var sequences = new List<TrainSequence>();
            int cut = 0;
            var problem = TrainExample(record, tokenizer.EncodeToIds, v.SeqLen, v.Eos, sequences, ref cut, out int completion);
            sequences.RemoveAll(s => s.Tokens.Length < 2 || s.TargetCount == 0);
            string? why = problem switch
            {
                TrainExampleProblem.NoFields => $"it has no \"{v.TextField ?? "text"}\", nor \"prompt\" and \"completion\"",
                TrainExampleProblem.EmptyCompletion => "its completion is empty",
                TrainExampleProblem.LongCompletion => $"its completion alone is {completion} tokens, longer than --seq-len {v.SeqLen}",
                _ => sequences.Count == 0 ? "it gives no token to score" : null,
            };
            if (why is not null)
            {
                set.Unusable++;
                Note($"row {ordinal + 1} of {set.Files[file]} is not scored: {why}");
                return;
            }
            long bytes = 0;
            foreach (var s in sequences)
            {
                for (int i = 1; i < s.Tokens.Length; i++)
                {
                    if (!s.Learn[i]) continue;
                    int id = s.Tokens[i];
                    if (!byteLengths.TryGetValue(id, out int n))
                    {
                        n = tokenizer.DecodeBytes([id], skipSpecialTokens: false).Length;
                        byteLengths[id] = n;
                    }
                    bytes += n;
                }
            }
            string scored = (string?)record["text"] ?? (string?)record["completion"] ?? "";
            set.Rows.Add(new ValidationRow(set.Rows.Count, file, ordinal, cls is { Length: > 0 } ? cls : null, sequences, bytes)
            {
                Preview = Preview(scored),
            });
        }

        if (v.RulesPath is not null)
        {
            ClassifyValidationRows(v, set, folder, Add);
        }
        else
        {
            set.ClassSource = v.ClassField is { } cf ? "field:" + cf : null;
            bool sawClass = false;
            for (int f = 0; f < v.Files.Count; f++)
            {
                foreach (var (ordinal, fields) in ValidationRecords(v.Files[f]))
                {
                    string? cls = ValidationField(fields, v.ClassField) ?? (v.ClassField is null ? ValidationField(fields, "class") ?? ValidationField(fields, "label") : null);
                    sawClass |= cls is not null;
                    Add(f, ordinal, cls, ValidationExample(fields, v.TextField));
                }
            }
            if (v.ClassField is null && sawClass)
            {
                set.ClassSource = "field:class/label";
            }
        }
        return set;
    }

    /// <summary>Each input's name in the reports: its file name, or the path as given when two inputs share one.</summary>
    private static List<string> ValidationFileNames(IReadOnlyList<string> files)
    {
        var names = files.Select(DataFiles.Name).ToList();
        var shared = names.GroupBy(n => n, StringComparer.OrdinalIgnoreCase).Where(g => g.Count() > 1).Select(g => g.Key).ToHashSet(StringComparer.OrdinalIgnoreCase);
        var result = files.Select((f, i) => shared.Contains(names[i]) ? f : names[i]).ToList();
        // Still the same (the same file twice): numbered.
        for (int i = 0; i < result.Count; i++)
        {
            int n = result.Take(i).Count(r => string.Equals(r, result[i], StringComparison.OrdinalIgnoreCase));
            if (n > 0) result[i] += $" ({n + 1})";
        }
        return result;
    }

    /// <summary>The first characters of a row's text, never ending inside a surrogate pair.</summary>
    private static string Preview(string text)
    {
        if (text.Length <= ValidationPreviewChars)
        {
            return text;
        }
        int n = char.IsHighSurrogate(text[ValidationPreviewChars - 1]) ? ValidationPreviewChars - 1 : ValidationPreviewChars;
        return text[..n];
    }

    /// <summary>A file's rows as their fields: JSON lines or Parquet records, CSV/TSV lines, or one row of plain text.</summary>
    private static IEnumerable<(long Ordinal, JsonObject Fields)> ValidationRecords(string path)
    {
        string name = DataFiles.Name(path);
        string bare = name.EndsWith(".gz", StringComparison.OrdinalIgnoreCase) ? name[..^3] : name;
        if (DataFiles.IsRecords(path))
        {
            long line = -1;
            foreach (string raw in DataFiles.Records(path))
            {
                line++;
                if (raw.Trim().Length == 0)
                {
                    continue;
                }
                JsonObject o;
                try
                {
                    o = JsonNode.Parse(raw) as JsonObject ?? throw new InvalidOperationException("the line is not an object");
                }
                catch (Exception e) when (e is JsonException or InvalidOperationException)
                {
                    throw new CliException($"{path}:{line + 1}: not a JSON object ({e.Message})");
                }
                yield return (line, o);
            }
        }
        else if (bare.EndsWith(".csv", StringComparison.OrdinalIgnoreCase) || bare.EndsWith(".tsv", StringComparison.OrdinalIgnoreCase))
        {
            using var reader = RowReader.Open(path);
            foreach (var row in reader)
            {
                if (row.Error is { } error)
                {
                    throw new CliException($"{path}: row {row.Ordinal + 1}: {error}");
                }
                var o = new JsonObject();
                foreach (var (k, val) in row.Pairs())
                {
                    o[k] = val;
                }
                yield return (row.Ordinal, o);
            }
        }
        else
        {
            yield return (0, new JsonObject { ["text"] = DataFiles.ReadAllText(path) });
        }
    }

    /// <summary>A field as text: a string as it is, a number or boolean as written; null when absent, null or empty.</summary>
    private static string? ValidationField(JsonObject o, string? name)
    {
        if (name is null || o[name] is not JsonValue value)
        {
            return null;
        }
        string text = value.TryGetValue(out string? s) ? s : value.ToJsonString();
        return text.Length == 0 ? null : text;
    }

    /// <summary>The row as <see cref="TrainExample"/> reads it: <c>{"text"}</c> (from <paramref name="textField"/> when
    /// named) or <c>{"prompt", "completion"}</c>.</summary>
    private static JsonObject ValidationExample(JsonObject fields, string? textField)
    {
        string field = textField ?? "text";
        if (ValidationField(fields, field) is { } text)
        {
            return new JsonObject { ["text"] = text };
        }
        if (fields["prompt"] is JsonValue && fields["completion"] is JsonValue)
        {
            return new JsonObject { ["prompt"] = ValidationField(fields, "prompt") ?? "", ["completion"] = ValidationField(fields, "completion") ?? "" };
        }
        return new JsonObject();
    }

    /// <summary>
    /// <c>--classify</c>: the rows sorted by the rules' classifier once, as <c>classify run</c> does (its outputs kept in
    /// <c>&lt;folder&gt;/classified</c>). The class is the output, or with <c>--class-by label</c> the label; the text is
    /// the output's record, or the row's own when the record has none. Dropped and failed rows are not scored.
    /// </summary>
    private static void ClassifyValidationRows(ValidationInput v, ValidationSet set, string folder, Action<int, long, string?, JsonObject> add)
    {
        ClassifyRules rules;
        try
        {
            rules = ClassifyRules.Load(v.RulesPath!);
        }
        catch (Exception e) when (e is ClassifyRulesException or IOException or UnauthorizedAccessException or JsonException)
        {
            throw new CliException($"--classify {v.RulesPath}: {e.Message}");
        }
        if (v.ClassifyServer is not null) rules.Classifier.Server = v.ClassifyServer;
        if (v.ClassifyModel is not null) rules.Classifier.Model = v.ClassifyModel;
        var inputs = v.Files.Select(DataFiles.Full).ToList();
        var problems = ClassifyPipeline.Problems(rules, inputs);
        if (problems.Count > 0)
        {
            throw new CliException($"the rules {v.RulesPath} cannot classify this data:" + Environment.NewLine +
                                   string.Join(Environment.NewLine, problems.Select(p => "  - " + p)));
        }
        set.ClassSource = $"classify:{rules.Name ?? Path.GetFileName(v.RulesPath!)}" + (v.ClassByLabel ? " (label)" : "");
        string classified = Path.Combine(folder, "classified");
        using var http = v.Hosts is { } hosts && s_classifyHandler is null
            ? new HttpClient(hosts.Handler()) { Timeout = Timeout.InfiniteTimeSpan }
            : ClassifyHttp();
        var pipeline = new ClassifyPipeline(rules, inputs, classified, http, v.ClassifyApiKey, new ClassifyRunOptions());
        try
        {
            foreach (var row in pipeline.RunRoutedAsync().ToBlockingEnumerable())
            {
                if (row.Failed || row.Output is null)
                {
                    set.Unclassified++;
                    continue;
                }
                var record = new JsonObject();
                foreach (var (k, val) in row.Match.Record)
                {
                    record[k] = val;
                }
                var example = ValidationExample(record, v.TextField);
                if (example.Count == 0)
                {
                    var own = new JsonObject();
                    foreach (var (k, val) in row.Row.Pairs())
                    {
                        own[k] = val;
                    }
                    example = ValidationExample(own, v.TextField);
                }
                add(row.Input, row.Row.Ordinal, v.ClassByLabel ? row.Decision?.Label : row.Output, example);
            }
        }
        catch (ClassifyException e)
        {
            throw new CliException($"classifying the validation rows stopped: {e.Message}");
        }
        if (pipeline.Result is { State: not ClassifyRunState.Finished } result)
        {
            throw new CliException($"classifying the validation rows did not finish ({result.State}): {result.Reason ?? result.Error}");
        }
    }

    /// <summary>The validation input of a command line: <paramref name="prefix"/> is "" for <c>validate</c>
    /// (<c>--data</c>, <c>--class-field</c>, …) and "validate-" for <c>train</c> (<c>--validate</c>,
    /// <c>--validate-class-field</c>, …).</summary>
    private static ValidationInput ValidationInputFrom(string[] args, string filesOption, string prefix, int seqLen, int? eos)
    {
        var files = ExpandData(RepeatedValues(args, filesOption));
        foreach (string f in files.Where(f => !DataFiles.IsRemote(f) && !File.Exists(f)))
        {
            throw new CliException($"{filesOption} {f}: no such file");
        }
        string? classBy = OptionValue(args, $"--{prefix}class-by");
        if (classBy is not null and not "output" and not "label")
        {
            throw new CliException($"--{prefix}class-by {classBy}: output or label");
        }
        string? rules = OptionValue(args, $"--{prefix}classify");
        if (classBy is not null && rules is null)
        {
            throw new CliException($"--{prefix}class-by needs --{prefix}classify: without a classifier the class is a field of the row");
        }
        return new ValidationInput
        {
            Files = files,
            TextField = OptionValue(args, $"--{prefix}text-field"),
            ClassField = OptionValue(args, $"--{prefix}class-field"),
            RulesPath = rules,
            ClassifyServer = OptionValue(args, $"--{prefix}classify-server"),
            ClassifyModel = OptionValue(args, $"--{prefix}classify-model"),
            ClassifyApiKey = ClassifyApiKey(args, $"--{prefix}classify-api-key"),
            Hosts = ClassifyHosts(args),
            ClassByLabel = classBy == "label",
            SeqLen = seqLen,
            Eos = eos,
        };
    }

    private static Amql.Persona.JudgeHosts? ClassifyHosts(string[] args)
    {
        if (OptionValue(args, "--classify-hosts") is not { } list)
        {
            return null;
        }
        try
        {
            return Amql.Persona.JudgeHosts.Parse(list);
        }
        catch (FormatException e)
        {
            throw new CliException("--classify-hosts: " + e.Message);
        }
    }

    private static double? PositiveOption(string[] args, string name)
    {
        if (OptionValue(args, name) is not { } raw)
        {
            return null;
        }
        return double.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && v > 0 && double.IsFinite(v) ? v
            : throw new CliException($"{name} {raw}: a positive number");
    }

    private static int? WholeOption(string[] args, string name, int min)
    {
        if (OptionValue(args, name) is not { } raw)
        {
            return null;
        }
        return int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) && v >= min ? v
            : throw new CliException($"{name} {raw}: a whole number, at least {min}");
    }

    /// <summary>The options of <c>train --validate</c> other than the files: refused without it.</summary>
    private static readonly string[] ValidateOptions =
    [
        "--validate-every", "--validate-class-field", "--validate-text-field", "--validate-classify", "--validate-class-by",
        "--validate-classify-server", "--validate-classify-model", "--validate-classify-api-key", "--validate-fail-above", "--validate-limit",
    ];

    /// <summary>
    /// <c>train --validate</c>: the run's validation, its set frozen into <c>&lt;run&gt;/validation</c> when the run
    /// starts (read back on a resume, with the options <c>run.json</c> recorded). Null when the run has none. Called
    /// before the model is built, so a bad option costs nothing and the model is sized for the set's sequences too.
    /// </summary>
    private static ValidationRun? ValidationForTraining(string[] args, string outDir, bool resume, TrainOptions o, HfTokenizer tokenizer, int? eos,
        Action<string> note)
    {
        string folder = Path.Combine(outDir, ValidationRun.Folder);
        string runPath = Path.Combine(outDir, "run.json");
        var saved = resume && File.Exists(runPath) ? JsonNode.Parse(File.ReadAllText(runPath))?["validate"] as JsonObject : null;
        bool given = HasOption(args, "--validate");
        if (!given && saved is null)
        {
            foreach (string option in ValidateOptions.Where(option => HasOption(args, option)))
            {
                throw new CliException($"{option} needs --validate <file>: the files to validate");
            }
            if (resume && ValidationSet.Exists(folder))
            {
                throw new CliException($"{folder} holds a validation set but run.json records none: the run's record was changed");
            }
            return null;
        }
        if (resume && saved is null)
        {
            throw new CliException("--validate cannot be added to a run that started without it: start a new run instead");
        }
        if (resume && given)
        {
            // The original command again is fine; other files are not (the set is frozen).
            var files = ExpandData(RepeatedValues(args, "--validate")).Select(DataFiles.Full).ToList();
            var was = saved!["files"]!.AsArray().Select(n => n!.GetValue<string>()).ToList();
            if (!files.SequenceEqual(was, StringComparer.OrdinalIgnoreCase))
            {
                throw new CliException("--validate cannot change on a resume: the run's validation set is frozen in " + folder);
            }
        }
        int? limit = WholeOption(args, "--validate-limit", 1) ?? (int?)saved?["limit"];
        if (saved is not null && limit != (int?)saved["limit"])
        {
            throw new CliException("--validate-limit cannot change on a resume: every validation is compared with step 0's, over the same rows");
        }
        int every = WholeOption(args, "--validate-every", 0) ?? (int?)saved?["every"] ?? o.EvalEvery;
        double? failAbove = PositiveOption(args, "--validate-fail-above") ?? (double?)saved?["failAbove"];
        ValidationSet set;
        if (resume)
        {
            if (!ValidationSet.Exists(folder))
            {
                throw new CliException($"the run validates, but its set is missing from {folder}");
            }
            set = ValidationSet.Load(folder);
            if (every != (int?)saved!["every"] || failAbove != (double?)saved["failAbove"])
            {
                // Kept, so a later resume goes on with them.
                var run = JsonNode.Parse(File.ReadAllText(runPath))!.AsObject();
                run["validate"]!["every"] = every;
                run["validate"]!["failAbove"] = failAbove;
                File.WriteAllText(runPath, run.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            }
        }
        else
        {
            // A new start (no checkpoint): what an earlier start left is replaced. Built aside and moved in whole, so a
            // start that fails while building leaves nothing in the way.
            var input = ValidationInputFrom(args, "--validate", "validate-", o.SeqLen, eos);
            string partial = folder + ".partial";
            if (Directory.Exists(partial)) Directory.Delete(partial, recursive: true);
            if (Directory.Exists(folder)) Directory.Delete(folder, recursive: true);
            var sw = Stopwatch.StartNew();
            try
            {
                set = BuildValidationSet(input, tokenizer, partial, note);
                if (set.Rows.Count == 0)
                {
                    throw new CliException($"--validate: no row could be scored ({set.Unusable} unusable, {set.Unclassified} not classified)");
                }
                set.Save(partial);
            }
            catch
            {
                if (Directory.Exists(partial)) Directory.Delete(partial, recursive: true);
                throw;
            }
            Directory.Move(partial, folder);
            var record = input.Record();
            record["files"] = new JsonArray(input.Files.Select(f => (JsonNode)DataFiles.Full(f)).ToArray());
            record["every"] = every;
            record["failAbove"] = failAbove;
            record["limit"] = limit;
            var run = JsonNode.Parse(File.ReadAllText(runPath))!.AsObject();
            run["validate"] = record;
            File.WriteAllText(runPath, run.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine($"validate:  {ValidationSetSummary(set)} ({sw.Elapsed.TotalSeconds:F1} s), every {(every > 0 ? every + " steps" : "start and end")}");
        }
        return new ValidationRun
        {
            Set = set,
            Directory = folder,
            Every = every,
            Batch = o.Batch,
            SeqLen = o.SeqLen,
            FailAbove = failAbove,
            Limit = limit,
        };
    }

    private static string ValidationSetSummary(ValidationSet set)
    {
        var classes = set.Classes().ToList();
        return $"{set.Rows.Count:N0} rows, {set.Rows.Sum(r => (long)r.Tokens):N0} tokens, {set.Files.Count} file{(set.Files.Count == 1 ? "" : "s")}" +
               (classes.Count > 0 ? $", {classes.Count} class{(classes.Count == 1 ? "" : "es")}" : ", no classes") +
               (set.Unusable > 0 ? $", {set.Unusable:N0} unusable" : "") +
               (set.Unclassified > 0 ? $", {set.Unclassified:N0} not classified" : "");
    }

    /// <summary>The console line of a <c>validate</c> log line in training.</summary>
    private static string ValidateLine(JsonObject node)
    {
        var all = node["all"]!.AsObject();
        string change = all["change"] is JsonValue c && (double)c != 0 ? $" ({(double)c:+0.0000;-0.0000})" : "";
        int classes = node["classes"]!.AsArray().Count;
        return $"  validate step {(int?)node["step"]}: loss {(double?)all["loss"]:F4}{change}, {(double?)all["bitsPerByte"]:F4} bits/byte over " +
               $"{(int?)all["rows"]:N0} rows" + (classes > 0 ? $", {classes} classes" : "") +
               (all["failing"] is JsonValue f ? $", {(int)f:N0} failing" : "") + $" ({(double?)node["seconds"]:F1} s)";
    }

    // ── validate ─────────────────────────────────────────────────────────

    private static int Validate(string[] args)
    {
        string containerDir = Arg(args, 0) is { } first && !first.StartsWith("--", StringComparison.Ordinal) ? first
            : throw new CliException("validate requires a container: amql-cli validate <container> --data <file> [--data <file> …] (docs/corpus-validation.md)");
        if (!Directory.Exists(containerDir))
        {
            throw new CliException($"{containerDir}: no such container");
        }
        string outDir = OptionValue(args, "--out") ??
                        Path.Combine("validations", $"{Path.GetFileName(Path.GetFullPath(containerDir).TrimEnd('\\', '/'))}-{DateTime.Now:yyyyMMdd-HHmmss}");
        int seqLen = WholeOption(args, "--seq-len", 2) ?? 512;
        int batch = WholeOption(args, "--batch", 1) ?? 4;
        int? limit = WholeOption(args, "--limit", 1);
        double? failAbove = PositiveOption(args, "--fail-above");
        string tokenizerDir = ResolveTokenizerDir(containerDir, args);
        var tokenizer = Tokenizer(tokenizerDir);
        int? eos = HasOption(args, "--eos") ? EosToken(tokenizerDir) : null;
        ValidationReport? baseline = null;
        if (OptionValue(args, "--baseline") is { } basePath)
        {
            try
            {
                baseline = ValidationReport.Load(Directory.Exists(basePath) ? Path.Combine(basePath, "report.json") : basePath);
            }
            catch (Exception e) when (e is IOException or JsonException or UnauthorizedAccessException or InvalidOperationException)
            {
                throw new CliException($"--baseline {basePath}: {e.Message}");
            }
        }

        Directory.CreateDirectory(outDir);
        File.Delete(Path.Combine(outDir, "STOP"));
        string logPath = Path.Combine(outDir, "validate.log.jsonl");
        using var logWriter = new StreamWriter(logPath, append: true, new UTF8Encoding(false)) { AutoFlush = true };
        void Log(string kind, JsonObject node)
        {
            node["kind"] = kind;
            node["time"] = DateTime.UtcNow.ToString("o");
            logWriter.WriteLine(node.ToJsonString());
        }

        try
        {
            // The set: built and frozen here, or read back when the folder already holds one and no --data is given.
            ValidationSet set;
            bool given = HasOption(args, "--data");
            if (ValidationSet.Exists(outDir) && !given)
            {
                set = ValidationSet.Load(outDir);
                if (set.SeqLen != seqLen && OptionValue(args, "--seq-len") is not null)
                {
                    throw new CliException($"{outDir} holds a set cut to --seq-len {set.SeqLen}: give that, or validate into another --out");
                }
                seqLen = set.SeqLen;
                Console.WriteLine($"set:      {ValidationSetSummary(set)} (read back from {outDir})");
            }
            else if (ValidationSet.Exists(outDir))
            {
                throw new CliException($"{outDir} already holds a validation set: leave out --data to score it again, or choose another --out");
            }
            else if (!given)
            {
                throw new CliException("validate needs --data <file> (repeatable): the corpus to score");
            }
            else
            {
                var input = ValidationInputFrom(args, "--data", "", seqLen, eos);
                var sw0 = Stopwatch.StartNew();
                // A classification an earlier attempt here left unfinished is started again.
                string classified = Path.Combine(outDir, "classified");
                if (Directory.Exists(classified)) Directory.Delete(classified, recursive: true);
                set = BuildValidationSet(input, tokenizer, outDir, m =>
                {
                    Console.WriteLine("  note: " + m);
                    Log("note", new JsonObject { ["message"] = m });
                });
                if (set.Rows.Count == 0)
                {
                    throw new CliException($"no row could be scored ({set.Unusable} unusable, {set.Unclassified} not classified)");
                }
                set.Save(outDir);
                var record = input.Record();
                record["container"] = Path.GetFullPath(containerDir);
                File.WriteAllText(Path.Combine(outDir, "validate.json"), record.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
                Console.WriteLine($"set:      {ValidationSetSummary(set)} ({sw0.Elapsed.TotalSeconds:F1} s)");
            }
            if (set.Rows.Count == 0)
            {
                throw new CliException($"no row could be scored ({set.Unusable} unusable, {set.Unclassified} not classified)");
            }

            // The weights: the container's, a patch, or a training run's checkpoint exported as a patch.
            using var container = Vindex3Container.Open(containerDir);
            using var store = container.CreateOperandStore();
            string? patchPath = OptionValue(args, "--patch");
            string? weights = null;
            if (OptionValue(args, "--run") is { } runDir)
            {
                if (patchPath is not null)
                {
                    throw new CliException("--run and --patch: one source of weights");
                }
                string ckpt = CheckpointOf(runDir, args);
                patchPath = Path.Combine(outDir, "weights.patch.safetensors");
                int tensors = Trainer.ExportPatch(ckpt, store, patchPath, container.Index.Model);
                weights = Path.GetFullPath(ckpt);
                Console.WriteLine($"weights:  {ckpt} ({tensors} tensors)");
                // A run that started from a patch holds only the weights it trained: the others keep the start patch's
                // deltas, as they did in the run.
                string runFile = Path.Combine(runDir, "run.json");
                if (File.Exists(runFile) && JsonNode.Parse(File.ReadAllText(runFile))?["startPatch"] is JsonValue sp && sp.GetValue<string>() is { Length: > 0 } start)
                {
                    if (!File.Exists(start))
                    {
                        throw new CliException($"--run {runDir} started from the patch {start}, which is gone: its untrained weights cannot be put back");
                    }
                    var merged = WeightPatch.Retrained(WeightPatch.Load(start), WeightPatch.Load(patchPath), under: null)!;
                    WeightPatch.Save(patchPath, merged.Entries, merged.Model);
                    Console.WriteLine($"          and the run's start patch {start} under the weights it did not train");
                }
            }
            else if (HasOption(args, "--best") || OptionValue(args, "--checkpoint") is not null)
            {
                throw new CliException("--best and --checkpoint choose the weights of a training run: give --run <run folder>");
            }
            var startPatch = patchPath is not null ? WeightPatch.Load(patchPath) : null;
            weights ??= patchPath is not null ? Path.GetFullPath(patchPath) : Path.GetFullPath(containerDir);

            var backend = TrainDevice(args);
            var plan = Planner.Plan(container, OptionValue(args, "--component") ?? "target", store);
            // Nothing trained: every weight frozen, the forward pass alone.
            using var model = new TrainableModel(plan, store, backend, TrainSelection.From([], ["."]), seqLen, startPatch);
            int total = limit is { } l ? Math.Min(l, set.Rows.Count) : set.Rows.Count;
            Console.WriteLine($"device:   {backend.Describe()}");
            Log("start", new JsonObject
            {
                ["container"] = Path.GetFullPath(containerDir),
                ["weights"] = weights,
                ["device"] = backend.Describe(),
                ["rows"] = total,
                ["tokens"] = set.Rows.Take(total).Sum(r => (long)r.Tokens),
                ["seqLen"] = seqLen,
                ["batch"] = batch,
            });
            var sw = Stopwatch.StartNew();
            var lastProgress = Stopwatch.StartNew();
            string stopFile = Path.Combine(outDir, "STOP");
            bool stopped = false;
            var report = CorpusValidator.Score(model, set, new ValidationScoreOptions
            {
                Batch = batch,
                SeqLen = seqLen,
                FailAbove = failAbove,
                Limit = limit,
                Baseline = baseline,
                BaselineName = OptionValue(args, "--baseline") is { } b ? Path.GetFullPath(b) : null,
                Progress = (done, of, tokens) =>
                {
                    if (lastProgress.Elapsed.TotalSeconds >= 2 || done == of)
                    {
                        lastProgress.Restart();
                        Log("progress", new JsonObject { ["rows"] = done, ["of"] = of, ["tokens"] = tokens, ["seconds"] = Math.Round(sw.Elapsed.TotalSeconds, 2) });
                        Console.WriteLine($"  {done,8:N0} / {of:N0} rows  {tokens / Math.Max(1e-9, sw.Elapsed.TotalSeconds),8:N0} tok/s");
                    }
                },
                Stop = () => stopped = File.Exists(stopFile),
            });
            report.Save(Path.Combine(outDir, "report.json"));
            report.SaveRows(Path.Combine(outDir, "rows.jsonl"), set.Files);
            Log("validate", report.ToJson());
            PrintValidation(report);
            if (stopped)
            {
                Log("stopped", new JsonObject { ["reason"] = "STOP file", ["rows"] = report.All.Rows });
                Console.WriteLine($"stopped after {report.All.Rows:N0} of {total:N0} rows (STOP file); the report covers those");
            }
            else
            {
                Log("finished", new JsonObject { ["rows"] = report.All.Rows, ["seconds"] = Math.Round(sw.Elapsed.TotalSeconds, 2) });
            }
            Console.WriteLine($"report:   {Path.Combine(outDir, "report.json")}");
            return report.All.Rows > 0 ? 0 : 1;
        }
        catch (Exception e) when (e is CliException or InvalidDataException or UnsupportedOperatorException or IOException)
        {
            Log("stopped", new JsonObject { ["reason"] = e.Message });
            throw;
        }
    }

    private static void PrintValidation(ValidationReport r)
    {
        static string Row(ValidationGroup g, int width) =>
            $"  {Clip(g.Name, width).PadRight(width)} {g.Rows,8:N0} {g.Tokens,11:N0} {g.Loss,9:F4} " +
            $"{(g.BitsPerByte is { } b ? b.ToString("F4", CultureInfo.InvariantCulture) : "–"),9} " +
            $"{(g.Change is { } c ? c.ToString("+0.0000;-0.0000;0.0000", CultureInfo.InvariantCulture) : ""),9}" +
            (g.Failing is { } f ? $" {f,8:N0}" : "");
        static string Clip(string s, int n) => s.Length <= n ? s : s[..(n - 1)] + "…";
        int width = Math.Clamp(r.Classes.Concat(r.Files).Select(g => g.Name.Length).DefaultIfEmpty(5).Max(), 5, 40);
        string header = $"  {"".PadRight(width)} {"rows",8} {"tokens",11} {"loss",9} {"bits/byte",9} {"change",9}" + (r.FailAbove is not null ? $" {"failing",8}" : "");
        Console.WriteLine();
        Console.WriteLine(header);
        Console.WriteLine(Row(r.All, width));
        if (r.Classes.Count > 0)
        {
            Console.WriteLine("  classes");
            foreach (var g in r.Classes) Console.WriteLine(Row(g, width));
        }
        if (r.Files.Count > 1)
        {
            Console.WriteLine("  files");
            foreach (var g in r.Files) Console.WriteLine(Row(g, width));
        }
        if (r.Unusable > 0 || r.Unclassified > 0)
        {
            Console.WriteLine($"  not scored: {r.Unusable:N0} unusable, {r.Unclassified:N0} not classified");
        }
        Console.WriteLine();
    }
}
