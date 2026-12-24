using System.Globalization;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Classify;
using Amql.Hf.Datasets;

namespace Amql.Cli;

// ── classify detect | models | preview | run: plain data sorted by a model a server serves (docs/classify.md) ──

internal static partial class Program
{
    private static readonly string[] ClassifyDataCommands = ["detect", "models", "preview", "run", "report"];

    /// <summary>The tests' stand-in for the network (a stub server); null in use.</summary>
    private static HttpMessageHandler? s_classifyHandler;

    /// <summary><c>classify &lt;sub&gt;</c> where the word is one of the data commands, not a container directory of
    /// that name (<c>classify &lt;container&gt;</c> runs a classifier in this process).</summary>
    private static bool IsClassifyDataCommand(string[] args) =>
        args.Length > 1 && ClassifyDataCommands.Contains(args[1]) && !File.Exists(Path.Combine(args[1], "index.json"));

    /// <summary>A client for the classifier's server: no overall timeout (each request has its own).</summary>
    private static HttpClient ClassifyHttp() => s_classifyHandler is { } stub
        ? new HttpClient(stub, disposeHandler: false) { Timeout = Timeout.InfiniteTimeSpan }
        : new HttpClient { Timeout = Timeout.InfiniteTimeSpan };

    /// <summary>The server's API key: the option, else <c>AMQL_CLASSIFY_API_KEY</c>. Never printed, never written.</summary>
    private static string? ClassifyApiKey(string[] args, string option = "--api-key") =>
        OptionValue(args, option) is { Length: > 0 } given ? given
            : Environment.GetEnvironmentVariable("AMQL_CLASSIFY_API_KEY") is { Length: > 0 } env ? env : null;

    private static readonly JsonSerializerOptions ClassifyJson = new()
    {
        WriteIndented = true,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    private static int ClassifyData(string[] args) => ClassifyData(args, Console.Out);

    /// <summary>The data commands, writing to <paramref name="output"/>.</summary>
    private static int ClassifyData(string[] args, TextWriter output) => Arg(args, 0) switch
    {
        "detect" => ClassifyDetect(args[1..], output),
        "models" => ClassifyModels(args[1..], output),
        "preview" => ClassifyPreview(args[1..], output),
        "run" => ClassifyRun(args[1..], output),
        "report" => ClassifyReportCommand(args[1..], output),
        _ => throw new CliException("classify detect | models | preview | run | report, or classify <classifier-container> …"),
    };

    private static int PositiveOption(string[] args, string name, int fallback)
    {
        if (OptionValue(args, name) is not { } raw)
        {
            return fallback;
        }
        return int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) && v >= 1 ? v
            : throw new CliException($"{name} {raw}: a whole number, at least 1");
    }

    // ── detect ───────────────────────────────────────────────────────────

    private static int ClassifyDetect(string[] args, TextWriter w)
    {
        string path = FirstPositional(args, "--rows") ?? throw new CliException("classify detect needs a data file: amql-cli classify detect <file | hf://datasets/owner/name>");
        if (!DataFiles.Exists(path))
        {
            throw new CliException($"{path}: no such file");
        }
        int rows = PositiveOption(args, "--rows", 50);
        DetectedData found;
        try
        {
            found = DataFormat.Detect(path, rows);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or FormatException or InvalidDataException
                                      or NotSupportedException or HttpRequestException)
        {
            throw new CliException($"{path} cannot be read: {e.Message}");
        }
        if (HasOption(args, "--json"))
        {
            w.WriteLine(found.ToJson().ToJsonString(ClassifyJson));
            return ExitOk;
        }
        w.WriteLine($"file:      {found.Path} ({FormatBytes(found.FileBytes)}{(found.Compressed ? ", gzip" : "")})");
        string layout = found.Format switch
        {
            "csv" or "tsv" => $", delimiter {DelimiterName(found.Delimiter)}, {(found.Header ? "a header row" : "no header row")}",
            "json" => found.RecordPath is { } rp ? $", records at {rp}" : ", the top-level array",
            _ => "",
        };
        w.WriteLine($"format:    {found.Format}{layout}");
        w.WriteLine($"sampled:   {found.Sample.Count} rows{(found.Truncated ? found.Format == "parquet" ? " (the file holds more)" : " (detection read the first megabyte only)" : "")}");
        w.WriteLine($"columns:   {found.Columns.Count}");
        int width = Math.Max(6, found.Columns.Select(c => c.Name.Length).DefaultIfEmpty(0).Max());
        w.WriteLine($"  {"name".PadRight(width)}  kind     filled");
        foreach (var c in found.Columns)
        {
            w.WriteLine($"  {c.Name.PadRight(width)}  {c.Kind,-7}  {c.FillRate.ToString("P1", CultureInfo.InvariantCulture),7}");
        }
        int shown = Math.Min(5, found.Sample.Count);
        if (shown > 0)
        {
            w.WriteLine($"first {shown} rows:");
            foreach (var row in found.Sample.Take(shown))
            {
                w.WriteLine("  " + Clip(RowJson(row).ToJsonString(new JsonSerializerOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping }), 160));
            }
        }
        return ExitOk;
    }

    private static string DelimiterName(char? d) => d switch
    {
        '\t' => "tab",
        ',' => "comma",
        ';' => "semicolon",
        '|' => "pipe",
        null => "none",
        { } c => $"'{c}'",
    };

    private static string Clip(string s, int max) => s.Length <= max ? s : s[..(max - 1)] + "…";

    private static JsonObject RowJson(Row row)
    {
        var o = new JsonObject();
        foreach (var (k, v) in row.Pairs())
        {
            o[k] = v;
        }
        return o;
    }

    // ── models ───────────────────────────────────────────────────────────

    private static int ClassifyModels(string[] args, TextWriter w)
    {
        string server = OptionValue(args, "--server") ?? throw new CliException("classify models needs --server <url>");
        IReadOnlyList<ServerModel> models;
        using (var http = ClassifyHttp())
        {
            try
            {
                using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(30));
                models = ClassifierClient.ListModelsAsync(http, server, ClassifyApiKey(args), timeout.Token).GetAwaiter().GetResult();
            }
            catch (Exception e) when (e is HttpRequestException or OperationCanceledException or UriFormatException or ArgumentException)
            {
                throw new CliException($"cannot list the models of {ClassifierClient.BaseUrl(server)}: " +
                                       (e is OperationCanceledException ? "no reply within 30 s" : e.Message));
            }
        }
        var usable = models.Where(m => m.CanClassify || m.CanDecide).ToList();
        if (HasOption(args, "--json"))
        {
            w.WriteLine(new JsonObject
            {
                ["server"] = ClassifierClient.BaseUrl(server),
                ["models"] = new JsonArray(usable.Select(m => (JsonNode?)new JsonObject
                {
                    ["id"] = m.Id,
                    ["state"] = m.State,
                    ["kinds"] = new JsonArray(Kinds(m).Select(k => (JsonNode?)k).ToArray()),
                    ["capabilities"] = new JsonArray(m.Capabilities.Select(c => (JsonNode?)c).ToArray()),
                }).ToArray()),
            }.ToJsonString(ClassifyJson));
            return ExitOk;
        }
        w.WriteLine($"server:  {ClassifierClient.BaseUrl(server)}");
        if (usable.Count == 0)
        {
            w.WriteLine($"no model there can classify or decide ({models.Count} listed)");
            return ExitOk;
        }
        int width = Math.Max(5, usable.Max(m => m.Id.Length));
        w.WriteLine($"  {"model".PadRight(width)}  {"state",-10}  kind (classifier.kind in the rules)");
        foreach (var m in usable)
        {
            w.WriteLine($"  {m.Id.PadRight(width)}  {m.State ?? "",-10}  {string.Join(", ", Kinds(m))}");
        }
        return ExitOk;
    }

    /// <summary>The rules' <c>classifier.kind</c> values a model serves.</summary>
    private static IEnumerable<string> Kinds(ServerModel m)
    {
        if (m.CanClassify) yield return "classify";
        if (m.CanDecide) yield return "decisions";
    }

    // ── preview ──────────────────────────────────────────────────────────

    /// <summary>The rules from <c>--rules</c>, with the command's overrides of the classifier and the blocks.</summary>
    private static ClassifyRules ClassifyRulesFrom(string[] args)
    {
        string path = OptionValue(args, "--rules") ?? throw new CliException("give the rules with --rules <file" + ClassifyRules.Extension + ">");
        ClassifyRules rules;
        try
        {
            rules = ClassifyRules.Load(path);
        }
        catch (ClassifyRulesException e)
        {
            throw new CliException(e.Message);
        }
        if (OptionValue(args, "--server") is { } server) rules.Classifier.Server = server;
        if (OptionValue(args, "--model") is { } model) rules.Classifier.Model = model;
        if (HasOption(args, "--batch")) rules.Classifier.Batch = PositiveOption(args, "--batch", rules.Classifier.Batch);
        if (HasOption(args, "--concurrency")) rules.Classifier.Concurrency = PositiveOption(args, "--concurrency", rules.Classifier.Concurrency);
        if (HasOption(args, "--block-rows")) rules.Block.Rows = PositiveOption(args, "--block-rows", 1);
        if (OptionValue(args, "--block-mb") is { } mb)
        {
            rules.Block.Megabytes = double.TryParse(mb, NumberStyles.Float, CultureInfo.InvariantCulture, out double m) && m > 0 ? m
                : throw new CliException($"--block-mb {mb}: a number of megabytes above 0");
        }
        if (HasOption(args, "--no-dedupe"))
        {
            // Off for this command; dedupe is in the rules' hash, so a resume must say the same (or --force).
            rules.Dedupe = null;
        }
        return rules;
    }

    /// <summary>Every problem of the rules against the data, printed; a usage error when there is any.</summary>
    private static void RefuseProblems(ClassifyRules rules, IReadOnlyList<string> data)
    {
        var problems = ClassifyPipeline.Problems(rules, data);
        if (problems.Count > 0)
        {
            throw new CliException("the rules cannot run on this data:" + Environment.NewLine +
                                   string.Join(Environment.NewLine, problems.Select(p => "  - " + p)));
        }
    }

    private static int ClassifyPreview(string[] args, TextWriter w)
    {
        var rules = ClassifyRulesFrom(args);
        string data = OptionValue(args, "--data") ?? throw new CliException("classify preview needs --data <file>");
        int rows = PositiveOption(args, "--rows", 20);
        RefuseProblems(rules, [data]);
        List<RoutedRow> routed;
        using (var http = ClassifyHttp())
        {
            var client = new ClassifierClient(http, rules.Classifier, ClassifyApiKey(args));
            routed = ClassifyPipeline.PreviewAsync(rules, data, rows, client).GetAwaiter().GetResult();
        }
        if (HasOption(args, "--json"))
        {
            w.WriteLine(PreviewJson(rules, data, routed).ToJsonString(ClassifyJson));
            return ExitOk;
        }
        w.WriteLine($"rules:   {rules.Name ?? "(unnamed)"} ({rules.Hash()[..12]}), {DescribeClassifier(rules)}");
        w.WriteLine($"data:    {DataFiles.Full(data)}, the first {routed.Count} rows");
        w.WriteLine($"  {"row",5}  {"label",-16} {"conf.",6}  {"rule",-20} {"output",-14} record");
        foreach (var r in routed)
        {
            string label = r.Decision is { Failed: true } ? "(failed)" : r.Decision?.Label ?? "-";
            string conf = r.Decision?.Confidence is { } c ? c.ToString("0.000", CultureInfo.InvariantCulture) : "";
            string rule = r.Match.Stage switch
            {
                RuleStage.Before => "before: " + r.Match.RuleName,
                RuleStage.Otherwise => "otherwise",
                RuleStage.Failed => "failed",
                RuleStage.Duplicate when r.Match.Duplicate is { } d =>
                    $"{(d.Kind == DedupeKind.Exact ? "same as" : "like")} row {d.Ordinal + 1}{(d.Kind == DedupeKind.Fuzzy ? $" ({d.Similarity:0.00})" : "")}",
                _ => r.Match.RuleName,
            };
            string output = r.Failed ? ClassifyRules.FailedOutput : r.Match.Fate switch
            {
                OutputFate.Unsampled => $"(not kept: {r.Match.Intended})",
                OutputFate.OverLimit => $"(over limit: {r.Match.Intended})",
                _ => r.Output ?? "(dropped)",
            };
            string record = r.Output is null && !r.Failed ? "" : Clip(RecordJson(r.Match.Record).ToJsonString(new JsonSerializerOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping }), 100);
            w.WriteLine($"  {r.Row.Ordinal + 1,5}  {Clip(label, 16),-16} {conf,6}  {Clip(rule, 20),-20} {Clip(output, 14),-14} {record}");
            if (r.Decision?.Error is { } error)
            {
                w.WriteLine($"         {error}");
            }
            else if (r.Row.Error is { } readError)
            {
                w.WriteLine($"         {readError}");
            }
        }
        return ExitOk;
    }

    private static JsonObject RecordJson(IReadOnlyList<KeyValuePair<string, string?>> record)
    {
        var o = new JsonObject();
        foreach (var (k, v) in record)
        {
            o[k] = v;
        }
        return o;
    }

    /// <summary>What <c>classify preview --json</c> prints (docs/classify.md, part B).</summary>
    private static JsonObject PreviewJson(ClassifyRules rules, string data, List<RoutedRow> routed)
    {
        var counts = new ClassifyCounts();
        foreach (var r in routed)
        {
            counts.Add(r);
        }
        return new JsonObject
        {
            ["rules"] = rules.Name,
            ["rulesHash"] = rules.Hash(),
            ["data"] = DataFiles.Full(data),
            ["rows"] = new JsonArray(routed.Select(r => (JsonNode?)new JsonObject
            {
                ["row"] = r.Row.Ordinal + 1,
                ["columns"] = RowJson(r.Row),
                ["readError"] = r.Row.Error,
                ["decision"] = r.Decision is not { } d ? null : new JsonObject
                {
                    ["label"] = d.Label,
                    ["confidence"] = d.Confidence,
                    ["scores"] = d.Scores.Count == 0 ? null : new JsonObject(d.Scores.Select(s => KeyValuePair.Create(s.Key, (JsonNode?)s.Value))),
                    ["answers"] = d.Answers.Count == 0 ? null : new JsonObject(d.Answers.Select(a => KeyValuePair.Create(a.Key, (JsonNode?)new JsonObject
                    {
                        ["type"] = a.Value.Type,
                        ["label"] = a.Value.Label,
                        ["confidence"] = a.Value.Confidence,
                        ["value"] = a.Value.Value,
                    }))),
                    ["error"] = d.Error,
                },
                ["stage"] = r.Match.Stage.ToString().ToLowerInvariant(),
                ["duplicate"] = r.Match.Duplicate is not { } dup ? null : new JsonObject
                {
                    ["kind"] = dup.Kind == DedupeKind.Exact ? "exact" : "fuzzy",
                    ["input"] = dup.Input,
                    ["row"] = dup.Ordinal + 1,
                    ["similarity"] = Math.Round(dup.Similarity, 4),
                },
                ["rule"] = r.Match.Stage is RuleStage.Before or RuleStage.Rules ? r.Match.RuleName : null,
                ["ruleIndex"] = r.Match.Stage is RuleStage.Before or RuleStage.Rules ? r.Match.RuleIndex : null,
                ["output"] = r.Failed ? ClassifyRules.FailedOutput : r.Output,
                ["fate"] = r.Match.Fate switch
                {
                    OutputFate.HeldOut => "heldOut",
                    OutputFate.Unsampled => "unsampled",
                    OutputFate.OverLimit => "overLimit",
                    _ => "written",
                },
                ["intended"] = r.Match.Intended,
                ["train"] = r.Train,
                ["record"] = r.Output is null && !r.Failed ? null : RecordJson(r.Match.Record),
            }).ToArray()),
            ["counts"] = counts.ToJson(),
        };
    }

    // ── run ──────────────────────────────────────────────────────────────

    private static int ClassifyRun(string[] args, TextWriter w)
    {
        var rules = ClassifyRulesFrom(args);
        // Repeated, not comma-separated: a path may hold a comma.
        var data = args.SkipLast(1).Select((a, i) => (a, i)).Where(p => p.a == "--data").Select(p => args[p.i + 1]).ToList();
        if (data.Count == 0)
        {
            throw new CliException("classify run needs --data <file> (repeat it for several files, read in that order)");
        }
        string folder = OptionValue(args, "--out") ?? throw new CliException("classify run needs --out <folder> (the outputs, the manifest and the log go there)");
        long? limit = null;
        if (OptionValue(args, "--limit") is { } l)
        {
            limit = long.TryParse(l, NumberStyles.Integer, CultureInfo.InvariantCulture, out long n) && n >= 1 ? n
                : throw new CliException($"--limit {l}: a number of rows, at least 1");
        }
        bool resume = HasOption(args, "--resume");
        var problems = rules.Validate();
        problems.AddRange(ClassifyPipeline.Problems(rules, data).Where(p => !problems.Contains(p)));
        if (problems.Count > 0)
        {
            throw new CliException("the rules cannot run on this data:" + Environment.NewLine +
                                   string.Join(Environment.NewLine, problems.Select(p => "  - " + p)));
        }

        using var http = ClassifyHttp();
        ClassifyPipeline pipeline;
        try
        {
            // A dataset's files are streamed from the Hub as the run reads them; nothing is saved but the output.
            if (data.Any(DataFiles.IsRemote))
            {
                DataFiles.Expand(data, note: n => w.WriteLine($"dataset:   {n}"));
            }
            pipeline = new ClassifyPipeline(rules, data, folder, http, ClassifyApiKey(args), new ClassifyRunOptions
            {
                Resume = resume,
                Force = HasOption(args, "--force"),
                Limit = limit,
            });
        }
        catch (Exception e) when (e is ClassifyException or HfDatasetException)
        {
            throw new CliException(e.Message);
        }
        w.WriteLine($"rules:     {rules.Name ?? "(unnamed)"} ({rules.Hash()[..12]}), {DescribeClassifier(rules)}" +
                    (rules.Classifier.IsNone ? "" : $", {rules.Classifier.RowsPerRequest} rows a request, {rules.Classifier.Concurrency} at once"));
        w.WriteLine($"data:      {string.Join(", ", data.Select(DataFiles.Full))}");
        if (rules.Dedupe is { } dedupe)
        {
            w.WriteLine($"dedupe:    {DescribeDedupe(dedupe)}");
        }
        w.WriteLine($"out:       {pipeline.Folder}{(resume ? " (resumed)" : "")}");
        pipeline.Progress += e =>
        {
            lock (w)
            {
                switch (e.Kind)
                {
                    case "progress":
                        w.WriteLine(ProgressLine(e));
                        break;
                    case "block":
                        w.WriteLine($"block     {e.File} ({e.Rows:N0} rows, {FormatBytes(e.Bytes ?? 0)})");
                        break;
                    case "error":
                        w.WriteLine($"{(e.Fatal == true ? "error   " : "failed  ")}  {e.Message}");
                        break;
                }
            }
        };

        using var cancel = new CancellationTokenSource();
        int presses = 0;
        ConsoleCancelEventHandler onCancel = (_, e) =>
        {
            e.Cancel = true;
            if (Interlocked.Increment(ref presses) == 1)
            {
                pipeline.RequestPause();
                lock (w)
                {
                    w.WriteLine("\npausing: what is in flight is decided and written, then the run is committed; Ctrl+C again stops at once");
                }
            }
            else
            {
                cancel.Cancel();
            }
        };
        Console.CancelKeyPress += onCancel;
        ClassifyResult result;
        try
        {
            result = pipeline.RunAsync(cancel.Token).GetAwaiter().GetResult();
        }
        catch (ClassifyException e)
        {
            throw new CliException(e.Message);
        }
        finally
        {
            Console.CancelKeyPress -= onCancel;
        }

        var c = result.Counts;
        w.WriteLine();
        w.WriteLine($"{result.State.ToString().ToLowerInvariant()}: {result.Reason}");
        w.WriteLine($"rows:      {c.Read:N0} read, {c.Decided:N0} decided by the classifier, {c.Skipped:N0} by before-rules, {c.Dropped:N0} dropped, {c.Failed:N0} failed");
        if (rules.Dedupe is { } d)
        {
            w.WriteLine($"duplicates: {c.ExactDuplicates:N0} exact, {c.FuzzyDuplicates:N0} fuzzy ({(d.Output is { } o ? "written to " + o : "dropped")}; no request made for them)");
        }
        foreach (var (output, rows) in c.Outputs)
        {
            int blocks = result.Blocks.Count(b => b.Output == output);
            string what = rules.Outputs.TryGetValue(output, out var spec) && spec.Train ? " (trains)"
                : output.EndsWith(OutputSpec.HeldOutSuffix, StringComparison.Ordinal) && rules.Outputs.TryGetValue(output[..^OutputSpec.HeldOutSuffix.Length], out var of) && of.HeldOut is not null
                    ? $" (held out of {output[..^OutputSpec.HeldOutSuffix.Length]})"
                    : "";
            w.WriteLine($"  {output,-16} {rows,12:N0} rows in {blocks} block(s){what}");
        }
        foreach (var (output, n) in c.Unsampled)
        {
            w.WriteLine($"  {output,-16} {n,12:N0} rows not kept by its sample of {rules.Outputs.GetValueOrDefault(output)?.Sample?.ToString("0.####", CultureInfo.InvariantCulture) ?? "?"}");
        }
        foreach (var (output, n) in c.OverLimit)
        {
            w.WriteLine($"  {output,-16} {n,12:N0} rows over its limit of {rules.Outputs.GetValueOrDefault(output)?.Limit?.ToString("N0", CultureInfo.InvariantCulture) ?? "?"}");
        }
        if (c.Labels.Count > 0)
        {
            w.WriteLine($"labels:    {string.Join(", ", c.Labels.Select(x => $"{x.Key} {x.Value:N0}"))}");
        }
        w.WriteLine($"time:      {TimeSpan.FromSeconds(result.Seconds):hh\\:mm\\:ss}");
        w.WriteLine($"report:    {Path.Combine(result.Folder, ClassifyReport.FileName)} (amql-cli classify report {(result.Folder.Contains(' ') ? $"\"{result.Folder}\"" : result.Folder)})");
        switch (result.State)
        {
            case ClassifyRunState.Finished:
                return ExitOk;
            case ClassifyRunState.Paused:
                w.WriteLine("To continue:");
                w.WriteLine($"  amql-cli classify run {ResumeArgs(args)} --resume");
                return ExitOk;
            default:
                if (result.Error is { } error)
                {
                    w.WriteLine($"error:     {error}");
                }
                w.WriteLine("Committed; to continue:");
                w.WriteLine($"  amql-cli classify run {ResumeArgs(args)} --resume");
                return ExitNegativeResult;
        }
    }

    /// <summary>The command's own arguments again, for the resume line: without --resume, --limit and --api-key (the
    /// key is never printed).</summary>
    private static string ResumeArgs(string[] args)
    {
        var kept = new List<string>();
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] is "--resume" or "--force")
            {
                continue;
            }
            if (args[i] is "--limit" or "--api-key")
            {
                i++;
                continue;
            }
            kept.Add(args[i].Contains(' ') ? $"\"{args[i]}\"" : args[i]);
        }
        return string.Join(" ", kept);
    }

    private static string ProgressLine(ClassifyLogEvent e)
    {
        string share = e.BytesTotal is > 0 && e.BytesRead is { } read ? $" ({(double)read / e.BytesTotal.Value:P1} of the data)" : "";
        string outputs = e.Outputs is { Count: > 0 } o ? "  " + string.Join("  ", o.Select(x => $"{x.Key} {x.Value:N0}")) : "";
        string duplicates = e.ExactDuplicates is not null || e.FuzzyDuplicates is not null
            ? $"  duplicates {e.ExactDuplicates ?? 0:N0} exact {e.FuzzyDuplicates ?? 0:N0} fuzzy"
            : "";
        return $"rows {e.Read ?? 0,12:N0}{share}  {e.RowsPerSecond ?? 0,8:N0}/s{outputs}  dropped {e.Dropped ?? 0:N0}  failed {e.Failed ?? 0:N0}{duplicates}  in flight {e.InFlight ?? 0:N0}";
    }

    /// <summary>Who decides the rows, in words: the kind, model and server, or that no classifier is asked.</summary>
    internal static string DescribeClassifier(ClassifyRules rules) => rules.Classifier.IsNone
        ? "no classifier (kind none): the rules see the columns only, and no request is made"
        : $"{rules.Classifier.Kind} with {rules.Classifier.Model ?? "the server's model"} at {ClassifierClient.BaseUrl(rules.Classifier.Server)}";

    // ── report ───────────────────────────────────────────────────────────

    private static int ClassifyReportCommand(string[] args, TextWriter w)
    {
        string folder = FirstPositional(args) ?? throw new CliException("classify report needs a run folder: amql-cli classify report <folder> [--json]");
        if (!Directory.Exists(folder))
        {
            throw new CliException($"{folder}: no such folder");
        }
        var report = ClassifyReport.Of(folder)
            ?? throw new CliException($"{folder} holds no classification run (it has no {ClassifyManifest.FileName})");
        if (HasOption(args, "--json"))
        {
            w.WriteLine(report.ToJsonText());
            return ExitOk;
        }
        foreach (var line in report.Describe())
        {
            w.WriteLine(line);
        }
        return ExitOk;
    }

    /// <summary>The rules' dedupe settings in a line.</summary>
    internal static string DescribeDedupe(DedupeSpec d)
    {
        string on = d.Template is not null ? $"the text \"{d.Template}\"" : d.Fields.Count > 0 ? string.Join(", ", d.Fields) : "every column";
        string how = d.Kind switch
        {
            "exact+fuzzy" => $"exact, and fuzzy at {d.Fuzzy.Threshold.ToString("0.##", CultureInfo.InvariantCulture)} ({d.Fuzzy.Size} {d.Fuzzy.Shingle})",
            "fuzzy" => $"fuzzy at {d.Fuzzy.Threshold.ToString("0.##", CultureInfo.InvariantCulture)} ({d.Fuzzy.Size} {d.Fuzzy.Shingle})",
            _ => d.Kind,
        };
        return $"{how} on {on}; duplicates {(d.Output is { } o ? "to " + o : "dropped")}; {d.MemoryMegabytes:N0} MB";
    }
}
