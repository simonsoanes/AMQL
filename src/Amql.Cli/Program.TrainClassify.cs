using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf.Datasets;
using Amql.Classify;
using Amql.Train;

namespace Amql.Cli;

// ── train --classify: plain data classified by another model as the run trains (docs/classify.md, "In flight") ──

internal static partial class Program
{
    /// <summary>The setup of a <c>train --classify</c> run: the rules (with this command's overrides), the plain data
    /// files, where the classification goes, and what <c>run.json</c> records of it.</summary>
    private sealed class ClassifyTraining
    {
        public required string RulesPath { get; init; }
        public required ClassifyRules Rules { get; init; }
        public required List<string> Inputs { get; init; }
        public required string Folder { get; init; }
        public required long Ahead { get; init; }
        public string? ServerOverride { get; init; }
        public string? ModelOverride { get; init; }
        public int? BatchOverride { get; init; }
        public int? ConcurrencyOverride { get; init; }
        public string? ApiKey { get; init; }
        public bool Resume { get; init; }
        public bool Force { get; init; }

        public string Hash => Rules.Hash();

        /// <summary>The data hash of a classified run: the rules' hash with each input's size and last write time, not
        /// the content of files that may be far larger than memory.</summary>
        public string DataHash(int seqLen)
        {
            var text = new StringBuilder(Hash);
            foreach (var input in Inputs)
            {
                if (DataFiles.IsRemote(input))
                {
                    // A dataset's file is pinned to a commit: its id and size stand for its bytes.
                    text.Append('\n').Append(input).Append(' ').Append(DataFiles.Length(input).ToString(CultureInfo.InvariantCulture));
                    continue;
                }
                var info = new FileInfo(input);
                text.Append('\n').Append(info.Length.ToString(CultureInfo.InvariantCulture))
                    .Append(' ').Append(info.LastWriteTimeUtc.Ticks.ToString(CultureInfo.InvariantCulture));
            }
            return "classify-" + Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text.ToString())))[..16] + "-" + seqLen;
        }

        public string Summary =>
            (Rules.Classifier.IsNone
                ? $"{Inputs.Count} file(s) of plain data sorted on their columns as the run trains (no classifier) with the rules {(Rules.Name is { Length: > 0 } none ? $"'{none}' " : "")}"
                : $"{Inputs.Count} file(s) of plain data classified as the run trains, by {Rules.Classifier.Model ?? "the server's model"} at " +
                  $"{ClassifierClient.BaseUrl(Rules.Classifier.Server)} with the rules {(Rules.Name is { Length: > 0 } n ? $"'{n}' " : "")}") +
            $"({Hash[..12]}); rows routed to {string.Join(", ", Rules.Outputs.Where(x => x.Value.Train).Select(x => x.Key))} are trained on, " +
            $"in arrival order first; read-ahead {Ahead:N0} sequences";

        /// <summary>What <c>run.json</c> records: the rules file's path and hash, the overrides and the read-ahead (never
        /// the key).</summary>
        public JsonObject RunRecord() => new()
        {
            ["rules"] = Path.GetFullPath(RulesPath),
            ["rulesHash"] = Hash,
            ["server"] = ServerOverride,
            ["model"] = ModelOverride,
            ["batch"] = BatchOverride,
            ["concurrency"] = ConcurrencyOverride,
            ["ahead"] = Ahead,
        };
    }

    private const string ClassifyFolderName = "classified";

    /// <summary>
    /// The <c>--classify</c> setup of a run, or null for a run without it. A new run takes <c>--classify &lt;rules&gt;</c>
    /// and its options; a resumed one takes what <c>run.json</c> recorded, with <c>--classify-server</c> and
    /// <c>--classify-ahead</c> free to change. Refuses, each in a sentence, what cannot go with it, and lists every
    /// problem of the rules against the data before anything is loaded or asked.
    /// </summary>
    private static ClassifyTraining? ClassifyTrainingFrom(string[] args, string outDir, bool resume, List<string> dataPaths, TrainOptions o)
    {
        string[] own = ["--classify-server", "--classify-model", "--classify-ahead", "--classify-batch", "--classify-concurrency", "--classify-api-key"];
        JsonObject? saved = null;
        if (resume && File.Exists(Path.Combine(outDir, "run.json")))
        {
            saved = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "run.json")))?["classify"] as JsonObject;
        }
        string? rulesPath = OptionValue(args, "--classify") ?? saved?["rules"]?.GetValue<string>();
        if (rulesPath is null)
        {
            foreach (var name in own.Where(n => HasOption(args, n)))
            {
                throw new CliException($"{name} is for classifying plain data as the run trains: give the rules with --classify <rules file>");
            }
            return null;
        }
        if (resume && saved is null)
        {
            throw new CliException("--classify cannot be added to a run that started without it: start a new run instead");
        }
        if (OptionValue(args, "--epochs") is not null)
        {
            throw new CliException("--epochs cannot be used with --classify: how many rows the rules keep for training is not known until " +
                                   "the classifier has seen them all, so give the run's length as --steps <n>");
        }
        if (!resume && o.Steps <= 0)
        {
            throw new CliException("--classify needs --steps <n>: the run's length cannot be counted in epochs of data that is still being classified");
        }
        if (o.Teacher is not null)
        {
            throw new CliException("--classify cannot be combined with --teacher: on-policy distillation trains on the student's own " +
                                   "continuations of prompts, while --classify trains on the rows of data the classifier keeps");
        }
        if (TensorParallelRequested(args))
        {
            throw new CliException("--classify trains on one node: the classification and its sequence store run inside this process, and " +
                                   "--tp / --tp-local would spread the training across nodes that do not see them");
        }
        if (HasOption(args, "--data-mix"))
        {
            throw new CliException("--data-mix does not apply with --classify: the data files are classified as one stream, in the order given");
        }
        string folder = Path.Combine(outDir, ClassifyFolderName);
        if (!resume && Directory.Exists(folder) && Directory.EnumerateFileSystemEntries(folder).Any())
        {
            throw new CliException($"{folder} holds classified data from an earlier start of this run that never reached a checkpoint: " +
                                   "delete that folder, or choose another --out");
        }

        ClassifyRules rules;
        try
        {
            rules = ClassifyRules.Load(rulesPath);
        }
        catch (Exception e) when (e is ClassifyRulesException or IOException or UnauthorizedAccessException or JsonException)
        {
            throw new CliException($"--classify {rulesPath}: {e.Message}");
        }
        string? server = OptionValue(args, "--classify-server") ?? saved?["server"]?.GetValue<string>();
        string? model = OptionValue(args, "--classify-model") ?? saved?["model"]?.GetValue<string>();
        if (server is not null) rules.Classifier.Server = server;
        if (model is not null) rules.Classifier.Model = model;
        int? Whole(string option, string key, int max)
        {
            if (OptionValue(args, option) is not { } raw)
            {
                return saved?[key]?.GetValue<int>();
            }
            return int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) && v >= 1 && v <= max ? v
                : throw new CliException($"{option} {raw}: a whole number from 1 to {max}");
        }
        int? batch = Whole("--classify-batch", "batch", 1024);
        int? concurrency = Whole("--classify-concurrency", "concurrency", 64);
        if (batch is { } b) rules.Classifier.Batch = b;
        if (concurrency is { } c) rules.Classifier.Concurrency = c;
        long ahead = OptionValue(args, "--classify-ahead") is { } a
            ? long.TryParse(a, NumberStyles.Integer, CultureInfo.InvariantCulture, out long n) && n >= 1 ? n
                : throw new CliException($"--classify-ahead {a}: a number of sequences, at least 1")
            : saved?["ahead"]?.GetValue<long>() ?? 4096;

        var problems = new List<string>();
        if (!rules.Outputs.Any(x => x.Value.Train))
        {
            problems.Add("No output of the rules is marked \"train\": true, so nothing would be trained on.");
        }
        if (rules.Outputs.Keys.Any(k => string.Equals(k, SequenceStore.FolderName, StringComparison.OrdinalIgnoreCase)))
        {
            problems.Add($"An output is called \"{SequenceStore.FolderName}\", the name of the training sequences' folder in a classified run: rename it.");
        }
        problems.AddRange(ClassifyPipeline.Problems(rules, dataPaths));
        if (problems.Count > 0)
        {
            throw new CliException($"the rules {rulesPath} cannot classify this data:" + Environment.NewLine +
                                   string.Join(Environment.NewLine, problems.Select(p => "  - " + p)));
        }
        return new ClassifyTraining
        {
            RulesPath = rulesPath,
            Rules = rules,
            Inputs = dataPaths.Select(DataFiles.Full).ToList(),
            Folder = folder,
            Ahead = ahead,
            ServerOverride = server,
            ModelOverride = model,
            BatchOverride = batch,
            ConcurrencyOverride = concurrency,
            ApiKey = ClassifyApiKey(args, "--classify-api-key"),
            Resume = resume,
            Force = HasOption(args, "--force"),
        };
    }

    /// <summary>Adds the <c>classify</c> record to a new run's <c>run.json</c>.</summary>
    private static void RecordClassifyRun(string outDir, ClassifyTraining classify)
    {
        string path = Path.Combine(outDir, "run.json");
        var run = JsonNode.Parse(File.ReadAllText(path))!.AsObject();
        run["classify"] = classify.RunRecord();
        File.WriteAllText(path, run.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }

    /// <summary>
    /// A classified row's record as training sequences, exactly as <see cref="ReadTrainSequences"/> takes a JSONL line
    /// (<see cref="TrainExample"/>: <c>--eos</c>, windows of long text, a long prompt cut at its start); null, or why
    /// the row gives none (its completion is empty or longer than a sequence: counted and skipped, not fatal). A
    /// sequence of fewer than two tokens has nothing to learn and is left out.
    /// </summary>
    private static Func<JsonObject, List<TrainSequence>, string?> ClassifyTokeniser(Func<string, IReadOnlyList<int>> encode, int seqLen, int? eos) =>
        (record, into) =>
        {
            int cut = 0;
            var problem = TrainExample(record, encode, seqLen, eos, into, ref cut, out int completion);
            into.RemoveAll(s => s.Tokens.Length < 2);
            return problem switch
            {
                TrainExampleProblem.NoFields => "its record has no \"text\", nor \"prompt\" and \"completion\"",
                TrainExampleProblem.EmptyCompletion => "its completion is empty",
                TrainExampleProblem.LongCompletion => $"its completion alone is {completion} tokens, longer than --seq-len {seqLen}",
                _ => into.Count == 0 ? "it gives no token to learn" : null,
            };
        };

    /// <summary>Starts classifying for a run: <c>classify</c> lines and notes into the log, the trainer paused when
    /// the classifier stops.</summary>
    private static ClassifiedStream OpenClassified(ClassifyTraining c, Func<string, IReadOnlyList<int>> encode, int seqLen, int? eos,
        Action<string, object> log, PauseControl pause, Func<int> step)
    {
        var stream = new ClassifiedStream(c.Rules, c.Inputs, c.Folder, ClassifyHttp(), c.ApiKey, ClassifyTokeniser(encode, seqLen, eos),
            new ClassifiedStreamOptions { Ahead = c.Ahead, Resume = c.Resume, Force = c.Force })
        {
            Report = r => log("classify", r),
            Note = m => log("classify-note", new { message = m }),
            OnStopped = why => pause.Request(why),
            Step = step,
        };
        Console.WriteLine($"classify:  {(stream.Store.Finished ? $"every row was classified before: {stream.Store.Count:N0} sequences" : stream.HasRun ? $"resuming after {stream.Store.RowsSeen:N0} rows ({stream.Store.Count:N0} sequences)" : "starting")}; " +
                          $"into {c.Folder}");
        stream.Start();
        return stream;
    }

    /// <summary>The log function made safe to call from the classifier's threads as well as the trainer's.</summary>
    private static Action<string, object> LockedLog(Action<string, object> log)
    {
        var gate = new object();
        return (kind, payload) =>
        {
            lock (gate)
            {
                log(kind, payload);
            }
        };
    }

    /// <summary>After a classified run's session: classification stopped for the session, its totals printed. A
    /// run paused because the classifier stopped exits 1 with the reason and the resume command; one with nothing to
    /// train on exits 1. Null: carry on as any run does.</summary>
    private static int? ClassifyTrainEnd(ClassifiedStream stream, TrainState final, string containerDir, string outDir)
    {
        stream.Stop();
        var s = stream.Store;
        Console.WriteLine($"classified: {s.RowsSeen:N0} rows, {s.Kept:N0} kept for training ({s.Count:N0} sequences), {s.Dropped:N0} dropped, " +
                          $"{s.Failed:N0} failed{(s.Other > 0 ? $", {s.Other:N0} to other outputs" : "")}{(s.Unusable > 0 ? $", {s.Unusable:N0} unusable" : "")}" +
                          (s.ExactDuplicates + s.FuzzyDuplicates > 0 ? $", {s.ExactDuplicates:N0} exact and {s.FuzzyDuplicates:N0} fuzzy duplicates" : "") + "; " +
                          (s.Finished ? "every row is classified" : "classification resumes where it stopped"));
        if (s.Finished && s.Count == 0)
        {
            Console.Error.WriteLine("error: the rules kept no row that gives a training sequence: there is nothing to train on");
            return ExitNegativeResult;
        }
        if (!final.Finished && stream.Stopped is { } why)
        {
            Console.WriteLine();
            Console.WriteLine($"paused at step {final.Step} of {final.Options.Steps}: {why}. Once the classifier's server is back, continue with:");
            Console.WriteLine($"  amql-cli train {containerDir} --out {outDir} --resume");
            return ExitNegativeResult;
        }
        return null;
    }

    private static void PrintClassify(ClassifyTrainRecord r) =>
        Console.WriteLine($"classify {r.Step,5}  {r.RowsRead:N0} rows  {r.Kept:N0} kept ({r.Sequences:N0} seqs)  {r.Dropped:N0} dropped  {r.Failed:N0} failed" +
                          (r.Unusable > 0 ? $"  {r.Unusable:N0} unusable" : "") +
                          (r.ExactDuplicates is not null || r.FuzzyDuplicates is not null ? $"  duplicates {r.ExactDuplicates ?? 0:N0} exact {r.FuzzyDuplicates ?? 0:N0} fuzzy" : "") +
                          $"  {r.RowsPerSecond:N0} rows/s  waited {r.WaitedSeconds:F1} s" + (r.Finished ? "  (every row read)" : ""));
}
