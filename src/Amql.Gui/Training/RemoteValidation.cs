using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Gui.Services;

namespace Amql.Gui.Training;

// Corpus validation on a remote server (docs/corpus-validation.md, "On a remote server") as Studio does it, without UI:
// what is sent (each file with the extension the server reads it by, each dataset by name), the start body (the
// allow-listed options only, no path and no key in the arguments), the folder here that mirrors the run (remote.json,
// validate.log.jsonl appended from the server's, report.json, rows.jsonl and set.json fetched), so everything that reads
// a validation folder works on it unchanged. And the validate block of a remote training run's start. The tests compile it.

/// <summary>The run a validation folder mirrors: the server's id (RemoteServers) and the run's name there.</summary>
public sealed record RemoteValidationLink(string Server, string Run)
{
    /// <summary>The server's name when it started, for the list when the server is no longer known.</summary>
    public string? ServerName { get; init; }

    /// <summary>It streams a Hugging Face dataset on the server.</summary>
    public bool Datasets { get; init; }
}

/// <summary>One input of a remote validation, at its place in the report: a file sent with the extension the server reads
/// it by, or a dataset named (<see cref="Ext"/> null).</summary>
public sealed record ValidationUpload(int Index, string Source, bool Dataset, string? Ext);

public static class RemoteValidation
{
    /// <summary>The extensions a server takes for a file (<c>ext=</c>).</summary>
    public static readonly IReadOnlyList<string> Extensions = ["jsonl", "jsonl.gz", "json", "ndjson", "parquet", "csv", "csv.gz", "tsv", "tsv.gz", "txt"];

    /// <summary>The options a server passes on (<c>arguments</c>); anything else is refused.</summary>
    public static readonly IReadOnlySet<string> Options = new HashSet<string>(StringComparer.Ordinal)
    {
        "--text-field", "--class-field", "--class-by", "--classify-model", "--fail-above", "--seq-len", "--batch", "--eos",
        "--device", "--gpu-memory", "--limit", "--threads",
    };

    /// <summary>
    /// The <c>ext</c> a file is sent with, from its name: the extension the CLI reads it by here. Anything with no such
    /// extension is <c>txt</c> (one row, as here); a <c>.gz</c> of anything but JSON lines, CSV or TSV is not taken (null).
    /// </summary>
    public static string? Ext(string file)
    {
        string name = Path.GetFileName(file.Trim()).ToLowerInvariant();
        bool Ends(string e) => name.EndsWith(e, StringComparison.Ordinal);
        if (Ends(".jsonl.gz") || Ends(".ndjson.gz")) return "jsonl.gz";
        if (Ends(".csv.gz")) return "csv.gz";
        if (Ends(".tsv.gz")) return "tsv.gz";
        if (Ends(".gz")) return null;
        return Path.GetExtension(name).TrimStart('.') switch
        {
            "jsonl" => "jsonl",
            "ndjson" => "ndjson",
            "json" => "json",
            "parquet" => "parquet",
            "csv" => "csv",
            "tsv" => "tsv",
            _ => "txt",
        };
    }

    /// <summary>What is sent, in report order: a dataset by name, a file with its <see cref="Ext"/>.</summary>
    public static List<ValidationUpload> Uploads(IReadOnlyList<string> inputs) =>
        inputs.Select((f, i) => Amql.Hf.Datasets.DataFiles.IsRemote(f)
            ? new ValidationUpload(i, f.Trim(), true, null)
            : new ValidationUpload(i, f, false, Ext(f))).ToList();

    /// <summary>The run's name on the server: the folder's name here.</summary>
    public static string RunName(string outDirectory) => Path.GetFileName(outDirectory.Trim().TrimEnd('/', '\\'));

    /// <summary>A name a server takes for a run: [A-Za-z0-9._-]{1,64}, not "..".</summary>
    public static bool IsRunName(string name) => TrainingArguments.IsRemoteRunName(name);

    /// <summary><c>weights</c> of the start body: latest, best or the checkpoint's name; null for the container's own.</summary>
    public static string? Weights(ValidateSettings s) => s.Weights switch
    {
        ValidationWeights.RunLatest => "latest",
        ValidationWeights.RunBest => "best",
        ValidationWeights.RunCheckpoint => s.Checkpoint.Trim(),
        _ => null,
    };

    /// <summary>
    /// The <c>arguments</c> of the start: the options of <see cref="ValidationArguments.Start"/> a server takes, in its
    /// order, then the extra arguments (which <see cref="WeightProblems"/> has checked). The container, the files, the
    /// folder, the run, the rules, the baseline and the classifier's server are the server's or the body's, never here.
    /// </summary>
    public static List<string> Arguments(ValidateSettings s)
    {
        var a = new List<string>();
        void Add(string flag, string value) => a.AddRange([flag, value]);
        if (s.TextField.Trim().Length > 0) Add("--text-field", s.TextField.Trim());
        if (s.ClassField.Trim().Length > 0) Add("--class-field", s.ClassField.Trim());
        if (s.Classify.Enabled)
        {
            if (s.Classify.Model.Trim().Length > 0) Add("--classify-model", s.Classify.Model.Trim());
            if (s.ClassByLabel) Add("--class-by", "label");
        }
        if (s.FailAbove is { } limit) Add("--fail-above", TrainingArguments.Number(limit));
        if (s.SeqLen is { } seqLen) Add("--seq-len", seqLen.ToString(CultureInfo.InvariantCulture));
        if (s.Batch is { } batch) Add("--batch", batch.ToString(CultureInfo.InvariantCulture));
        if (s.Eos) a.Add("--eos");
        if (s.Device is "cuda" or "cpu") Add("--device", s.Device);
        if (s.GpuMemory is { } gb) Add("--gpu-memory", TrainingArguments.Number(gb));
        if (s.Limit is { } rows) Add("--limit", rows.ToString(CultureInfo.InvariantCulture));
        a.AddRange(TrainingArguments.SplitArguments(s.ExtraArguments));
        return a;
    }

    /// <summary>
    /// The start body: <c>container</c>, <c>run</c> and <c>weights</c>, <c>baseline</c>, <c>arguments</c>, and the
    /// classifier's server and key and the Hugging Face token when they apply. <paramref name="classifyKey"/> goes only
    /// with rules; <paramref name="hfToken"/> only when a dataset is streamed.
    /// </summary>
    public static JsonObject StartBody(ValidateSettings s, string? classifyKey, string? hfToken)
    {
        var body = new JsonObject();
        if (s.RemoteContainer.Trim() is { Length: > 0 } container)
        {
            body["container"] = container;
        }
        if (s.FromRun)
        {
            body["run"] = s.RemoteRun.Trim();
            body["weights"] = Weights(s);
        }
        if (s.RemoteBaseline.Trim() is { Length: > 0 } baseline)
        {
            body["baseline"] = baseline;
        }
        body["arguments"] = new JsonArray(Arguments(s).Select(a => (JsonNode?)a).ToArray());
        if (s.Classify.Enabled)
        {
            if (s.Classify.ResolvedServer is { } server) body["classifyServer"] = server;
            if (classifyKey is { Length: > 0 }) body["classifyKey"] = classifyKey;
        }
        if (hfToken is { Length: > 0 } && s.DataList.Any(Amql.Hf.Datasets.DataFiles.IsRemote))
        {
            body["hfToken"] = hfToken;
        }
        return body;
    }

    /// <summary>What stops a validation from starting on a server beyond the checks it shares with one here: the weights
    /// named on the server, the run's name, and options the server does not take.</summary>
    public static List<string> WeightProblems(ValidateSettings s)
    {
        var problems = new List<string>();
        if (!s.FromRun && s.RemoteContainer.Trim().Length == 0)
        {
            problems.Add("Choose the model of the server's store to validate.");
        }
        if (s.FromRun)
        {
            string run = s.RemoteRun.Trim();
            if (run.Length == 0)
            {
                problems.Add("Choose the server's training run whose weights are validated, or validate a model's own.");
            }
            else if (!IsRunName(run))
            {
                problems.Add($"'{run}' is not a name of a run on a server.");
            }
            if (s.Weights == ValidationWeights.RunCheckpoint && !Regex.IsMatch(s.Checkpoint.Trim(), "^step-[0-9]{7}$"))
            {
                problems.Add("Choose the checkpoint to validate (step-NNNNNNN).");
            }
        }
        if (s.RemoteContainer.Trim() is { Length: > 0 } container && !IsRunName(container))
        {
            problems.Add($"'{container}' is not a name of a container in a server's store.");
        }
        if (s.RemoteBaseline.Trim() is { Length: > 0 } baseline && !IsRunName(baseline))
        {
            problems.Add($"The baseline '{baseline}' is not a name of a validation on the server.");
        }
        var extra = TrainingArguments.SplitArguments(s.ExtraArguments);
        foreach (var option in extra.Where(a => a.StartsWith("--", StringComparison.Ordinal)))
        {
            if (!Options.Contains(option))
            {
                problems.Add($"Extra arguments: a server does not take {option} (it takes {string.Join(" ", Options)}).");
            }
        }
        foreach (var value in extra.Where(a => !a.StartsWith("--", StringComparison.Ordinal) && (a.Contains('/') || a.Contains('\\'))))
        {
            problems.Add($"Extra arguments: a server takes no path ({value}).");
        }
        return problems;
    }

    /// <summary>The command as the server runs it, for showing: its paths are the server's.</summary>
    public static string CommandLine(string serverLabel, ValidateSettings s)
    {
        var a = new List<string> { s.RemoteContainer.Trim() is { Length: > 0 } c ? c : "<the run's container>" };
        foreach (var _ in s.DataList.DefaultIfEmpty(""))
        {
            a.AddRange(["--data", "<sent>"]);
        }
        a.AddRange(["--out", "<on the server>"]);
        if (s.FromRun)
        {
            a.AddRange(["--run", s.RemoteRun.Trim() is { Length: > 0 } run ? run : "<run>"]);
            if (s.Weights == ValidationWeights.RunBest) a.Add("--best");
            else if (s.Weights == ValidationWeights.RunCheckpoint) a.AddRange(["--checkpoint", s.Checkpoint.Trim()]);
        }
        if (s.Classify.Enabled)
        {
            a.AddRange(["--classify", "<sent>"]);
            if (s.Classify.ResolvedServer is { } server) a.AddRange(["--classify-server", server]);
        }
        if (s.RemoteBaseline.Trim() is { Length: > 0 } baseline)
        {
            a.AddRange(["--baseline", $"<{baseline}'s report>"]);
        }
        a.AddRange(Arguments(s));
        return $"On {serverLabel}: " + ValidationArguments.CommandLine(a);
    }

    // ── a remote training run's validation ──────────────────────────────────

    /// <summary>The <c>validate</c> block of a remote training run's start: the validation classifier's server and key,
    /// with rules only; null when there is nothing to send.</summary>
    public static JsonObject? TrainingBlock(ValidationTrainingSettings v, string? classifyKey)
    {
        if (!v.Enabled || !v.Classifies)
        {
            return null;
        }
        var o = new JsonObject();
        if (v.ResolvedClassifyServer is { } server) o["classifyServer"] = server;
        if (classifyKey is { Length: > 0 }) o["classifyKey"] = classifyKey;
        return o.Count > 0 ? o : null;
    }

    // ── the mirror ──────────────────────────────────────────────────────────

    /// <summary>The run a folder mirrors, or null for a validation here (or a damaged file).</summary>
    public static RemoteValidationLink? ReadLink(string directory)
    {
        try
        {
            string path = Path.Combine(directory, ValidationFolders.RemoteFile);
            if (!File.Exists(path) || JsonNode.Parse(File.ReadAllText(path)) is not JsonObject o)
            {
                return null;
            }
            string? Text(string name) => o[name] is JsonValue v && v.TryGetValue(out string? t) ? t : null;
            return Text("server") is { Length: > 0 } server && Text("run") is { Length: > 0 } run
                ? new RemoteValidationLink(server, run)
                {
                    ServerName = Text("serverName"),
                    Datasets = o["datasets"] is JsonValue d && d.TryGetValue(out bool b) && b,
                }
                : null;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException)
        {
            return null;
        }
    }

    /// <summary>Writes <c>remote.json</c>: <c>{ server, run }</c>, with the server's name beside.</summary>
    public static void WriteLink(string directory, RemoteValidationLink link)
    {
        Directory.CreateDirectory(directory);
        var o = new JsonObject { ["server"] = link.Server, ["run"] = link.Run };
        if (link.ServerName is { } name) o["serverName"] = name;
        if (link.Datasets) o["datasets"] = true;
        File.WriteAllText(Path.Combine(directory, ValidationFolders.RemoteFile), o.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }

    /// <summary>Appends to the folder's <c>validate.log.jsonl</c> what the server's holds beyond it (<c>/log?from=&lt;local length&gt;</c>).</summary>
    public static Task<ApiResult<long>> AppendLogAsync(ServerClient client, string run, string directory, CancellationToken cancel = default) =>
        RemoteTraining.AppendAsync((from, c) => client.GetValidationLogAsync(run, from, c), directory, Path.Combine(directory, ValidationLog.FileName), cancel);

    /// <summary>
    /// The log, then the result files the server lists (report.json, rows.jsonl, set.json) into the folder: the JSON
    /// files again each time, rows.jsonl continued by <c>Range</c> unless it is here at its size. Answers the files fetched.
    /// </summary>
    public static async Task<ApiResult<int>> FetchResultsAsync(ServerClient client, string run, string directory, Action<string>? say = null,
        CancellationToken cancel = default)
    {
        var appended = await AppendLogAsync(client, run, directory, cancel);
        if (!appended.Ok)
        {
            return appended.Map(_ => 0);
        }
        var listing = await client.GetValidationFilesAsync(run, cancel);
        if (!listing.Ok)
        {
            return listing.Map(_ => 0);
        }
        string root = Path.GetFullPath(directory);
        int fetched = 0;
        foreach (var f in listing.Value!.Where(f => !string.Equals(f.Path, ValidationLog.FileName, StringComparison.OrdinalIgnoreCase)))
        {
            string target = Path.GetFullPath(Path.Combine(root, f.Path.Replace('/', Path.DirectorySeparatorChar)));
            if (!target.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
            {
                return new ApiResult<int>(fetched, 0, $"the server listed a file outside the validation: {f.Path}", null, false);
            }
            bool small = f.Path.EndsWith(".json", StringComparison.OrdinalIgnoreCase);
            if (!small && File.Exists(target) && new FileInfo(target).Length == f.Bytes)
            {
                continue;
            }
            string part = target + ".part";
            if (small || (File.Exists(part) && new FileInfo(part).Length > f.Bytes))
            {
                File.Delete(part);
            }
            say?.Invoke($"Fetching {f.Path} ({f.Bytes:N0} bytes)…");
            var got = await client.DownloadValidationFileAsync(run, f.Path, part, cancel);
            if (!got.Ok)
            {
                return got.Map(_ => fetched) with { Error = $"{f.Path}: {got.Error}" };
            }
            File.Move(part, target, overwrite: true);
            fetched++;
        }
        return new ApiResult<int>(fetched, 200, null, null, false);
    }

    /// <summary>The checkpoints a remote training run lists in its files (<c>checkpoints/step-NNNNNNN/…</c>), oldest first.</summary>
    public static List<string> Checkpoints(IEnumerable<RemoteRunFile> files) =>
        files.Select(f => f.Path.Replace('\\', '/').Split('/'))
            .Where(p => p.Length >= 2 && p[0] == "checkpoints" && Regex.IsMatch(p[1], "^step-[0-9]{7}$"))
            .Select(p => p[1])
            .Distinct(StringComparer.Ordinal)
            .OrderBy(n => n, StringComparer.Ordinal)
            .ToList();
}
