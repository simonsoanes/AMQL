using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Train;

/// <summary>How a <see cref="ValidationSet"/> is scored.</summary>
public sealed class ValidationScoreOptions
{
    /// <summary>Sequences a forward pass.</summary>
    public int Batch { get; init; } = 4;

    /// <summary>The longest sequence a pass holds (the set's windows are cut to it already).</summary>
    public int SeqLen { get; init; } = 512;

    /// <summary>A row whose mean loss (nats a token) is above this is failing; null counts none.</summary>
    public double? FailAbove { get; init; }

    /// <summary>Only the first rows of the set; null for all.</summary>
    public int? Limit { get; init; }

    /// <summary>Each group's loss is compared with the same group of this report (<see cref="ValidationGroup.Change"/>).</summary>
    public ValidationReport? Baseline { get; init; }

    /// <summary>The baseline's name in the report: "step 0", or a report's path.</summary>
    public string? BaselineName { get; init; }

    /// <summary>Told (rows done, rows to do, tokens done) after each pass.</summary>
    public Action<int, int, long>? Progress { get; init; }

    /// <summary>Asked before each pass: true ends the scoring there, and the report covers the rows done.</summary>
    public Func<bool>? Stop { get; init; }
}

/// <summary>One row's score.</summary>
public sealed record ValidationRowScore(ValidationRow Row, double Nll, int Tokens)
{
    /// <summary>Mean nats a token.</summary>
    public double Loss => Tokens == 0 ? double.NaN : Nll / Tokens;

    public double? BitsPerByte => Row.Bytes > 0 && Tokens > 0 ? Nll / Row.Bytes / Math.Log(2) : null;
}

/// <summary>The scores of a group of rows: all of them, a class or a file.</summary>
public sealed class ValidationGroup
{
    public string Name { get; init; } = "";
    public int Rows { get; init; }
    public long Tokens { get; init; }
    public long Bytes { get; init; }

    /// <summary>Mean nats a token over the group's tokens.</summary>
    public double Loss { get; init; }

    public double? BitsPerByte { get; init; }
    public double Perplexity => Math.Exp(Loss);
    public double RowLossMedian { get; init; }
    public double RowLossP90 { get; init; }

    /// <summary>Rows above <see cref="ValidationScoreOptions.FailAbove"/>; null when no limit was given.</summary>
    public int? Failing { get; init; }

    /// <summary><see cref="Loss"/> minus the baseline's same group; null without one, or when it has no such group.</summary>
    public double? Change { get; set; }

    public static ValidationGroup Of(string name, IReadOnlyList<ValidationRowScore> rows, double? failAbove)
    {
        double nll = rows.Sum(r => r.Nll);
        long tokens = rows.Sum(r => (long)r.Tokens);
        long bytes = rows.Sum(r => r.Row.Bytes);
        var losses = rows.Where(r => r.Tokens > 0).Select(r => r.Loss).OrderBy(l => l).ToArray();
        return new ValidationGroup
        {
            Name = name,
            Rows = rows.Count,
            Tokens = tokens,
            Bytes = bytes,
            Loss = tokens == 0 ? double.NaN : nll / tokens,
            BitsPerByte = bytes > 0 && tokens > 0 ? nll / bytes / Math.Log(2) : null,
            RowLossMedian = Quantile(losses, 0.5),
            RowLossP90 = Quantile(losses, 0.9),
            Failing = failAbove is { } limit ? rows.Count(r => r.Tokens > 0 && r.Loss > limit) : null,
        };
    }

    /// <summary>The q-quantile of sorted values by linear interpolation; NaN for none.</summary>
    public static double Quantile(double[] sorted, double q)
    {
        if (sorted.Length == 0)
        {
            return double.NaN;
        }
        double at = q * (sorted.Length - 1);
        int lo = (int)Math.Floor(at);
        int hi = Math.Min(sorted.Length - 1, lo + 1);
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (at - lo);
    }

    public JsonObject ToJson() => new()
    {
        ["name"] = Name,
        ["rows"] = Rows,
        ["tokens"] = Tokens,
        ["bytes"] = Bytes,
        ["loss"] = Round(Loss),
        ["bitsPerByte"] = BitsPerByte is { } b ? Round(b) : null,
        ["perplexity"] = Round(Perplexity),
        ["rowLossMedian"] = Round(RowLossMedian),
        ["rowLossP90"] = Round(RowLossP90),
        ["failing"] = Failing,
        ["change"] = Change is { } c ? Round(c) : null,
    };

    public static ValidationGroup FromJson(JsonObject o) => new()
    {
        Name = (string?)o["name"] ?? "",
        Rows = (int?)o["rows"] ?? 0,
        Tokens = (long?)o["tokens"] ?? 0,
        Bytes = (long?)o["bytes"] ?? 0,
        Loss = Number(o["loss"]),
        BitsPerByte = o["bitsPerByte"] is JsonValue v ? Number(v) : null,
        RowLossMedian = Number(o["rowLossMedian"]),
        RowLossP90 = Number(o["rowLossP90"]),
        Failing = (int?)o["failing"],
        Change = o["change"] is JsonValue c ? Number(c) : null,
    };

    /// <summary>Six decimals; a value that is not finite is written as null (JSON has no NaN).</summary>
    internal static JsonNode? Round(double v) => double.IsFinite(v) ? JsonValue.Create(Math.Round(v, 6)) : null;

    private static double Number(JsonNode? n) => n is JsonValue v && v.TryGetValue(out double d) ? d : double.NaN;
}

/// <summary>A validation's result: every group, and each row's score (<see cref="RowScores"/>, not in the JSON).</summary>
public sealed class ValidationReport
{
    /// <summary>The training step the weights are from; null for a model validated on its own.</summary>
    public int? Step { get; init; }

    public double Seconds { get; init; }

    /// <summary>False when <see cref="ValidationScoreOptions.Stop"/> ended it before every row.</summary>
    public bool Complete { get; init; } = true;

    public long Unusable { get; init; }
    public long Unclassified { get; init; }
    public double? FailAbove { get; init; }
    public string? Baseline { get; init; }
    public ValidationGroup All { get; init; } = new();
    public List<ValidationGroup> Classes { get; init; } = new();
    public List<ValidationGroup> Files { get; init; } = new();
    public List<ValidationRowScore> RowScores { get; init; } = new();

    public JsonObject ToJson()
    {
        var o = new JsonObject();
        if (Step is { } step) o["step"] = step;
        o["seconds"] = Math.Round(Seconds, 3);
        o["complete"] = Complete;
        o["rows"] = All.Rows;
        o["unusable"] = Unusable;
        o["unclassified"] = Unclassified;
        o["all"] = All.ToJson();
        o["classes"] = new JsonArray(Classes.Select(g => (JsonNode)g.ToJson()).ToArray());
        o["files"] = new JsonArray(Files.Select(g => (JsonNode)g.ToJson()).ToArray());
        o["failAbove"] = FailAbove;
        o["baseline"] = Baseline;
        return o;
    }

    public static ValidationReport FromJson(JsonObject o) => new()
    {
        Step = (int?)o["step"],
        Seconds = (double?)o["seconds"] ?? 0,
        Complete = (bool?)o["complete"] ?? true,
        Unusable = (long?)o["unusable"] ?? 0,
        Unclassified = (long?)o["unclassified"] ?? 0,
        FailAbove = (double?)o["failAbove"],
        Baseline = (string?)o["baseline"],
        All = o["all"] is JsonObject all ? ValidationGroup.FromJson(all) : new(),
        Classes = (o["classes"] as JsonArray)?.Select(n => ValidationGroup.FromJson(n!.AsObject())).ToList() ?? new(),
        Files = (o["files"] as JsonArray)?.Select(n => ValidationGroup.FromJson(n!.AsObject())).ToList() ?? new(),
    };

    public static ValidationReport Load(string path) => FromJson(JsonNode.Parse(File.ReadAllText(path))!.AsObject());

    public void Save(string path) =>
        Write(path, w => w.Write(ToJson().ToJsonString(new JsonSerializerOptions { WriteIndented = true })));

    /// <summary><c>rows.jsonl</c>: one line a scored row, in set order.</summary>
    public void SaveRows(string path, IReadOnlyList<string> files) => Write(path, w =>
    {
        foreach (var r in RowScores)
        {
            var o = new JsonObject
            {
                ["id"] = r.Row.Id,
                ["file"] = files[r.Row.File],
                ["ordinal"] = r.Row.Ordinal,
                ["class"] = r.Row.Class,
                ["tokens"] = r.Tokens,
                ["loss"] = ValidationGroup.Round(r.Loss),
                ["bitsPerByte"] = r.BitsPerByte is { } b ? ValidationGroup.Round(b) : null,
                ["failing"] = FailAbove is { } limit ? r.Tokens > 0 && r.Loss > limit : null,
                ["preview"] = r.Row.Preview,
            };
            w.WriteLine(o.ToJsonString());
        }
    });

    private static void Write(string path, Action<StreamWriter> write)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        using (var w = new StreamWriter(path + ".partial", false, new UTF8Encoding(false)))
        {
            write(w);
        }
        File.Move(path + ".partial", path, overwrite: true);
    }
}

/// <summary>
/// Scores a <see cref="ValidationSet"/> with the training model's forward pass, no gradients: each row's summed
/// −log π of its learned tokens, then the groups. The pass is the one <see cref="Trainer.Evaluate"/> uses.
/// </summary>
public static class CorpusValidator
{
    /// <summary>The scorer: −log π of each learned target of a batch, in the order of their positions.</summary>
    public delegate float[] TargetNll(TokenBatch batch);

    public static ValidationReport Score(TrainableModel model, ValidationSet set, ValidationScoreOptions options, int? step = null) =>
        Score(b => Negate(model.TargetLogprobs(b)), set, options, step);

    public static ValidationReport Score(TargetNll nll, ValidationSet set, ValidationScoreOptions options, int? step = null)
    {
        var sw = Stopwatch.StartNew();
        var rows = options.Limit is { } limit ? set.Rows.Take(Math.Max(0, limit)).ToList() : set.Rows;
        // Every sequence of every row, longest first so a pass pads little; each knows its row.
        var work = new List<(int Row, TrainSequence Sequence)>();
        for (int r = 0; r < rows.Count; r++)
        {
            foreach (var s in rows[r].Sequences)
            {
                if (s.Tokens.Length - 1 > options.SeqLen)
                {
                    throw new ArgumentException($"row {rows[r].Id}: a sequence of {s.Tokens.Length} tokens is longer than the sequence length {options.SeqLen} + 1");
                }
                work.Add((r, s));
            }
        }
        work.Sort((a, b) => b.Sequence.Tokens.Length != a.Sequence.Tokens.Length
            ? b.Sequence.Tokens.Length.CompareTo(a.Sequence.Tokens.Length)
            : a.Row.CompareTo(b.Row));
        var rowNll = new double[rows.Count];
        var rowTokens = new int[rows.Count];
        var remaining = new int[rows.Count];
        foreach (var (r, _) in work) remaining[r]++;
        int rowsDone = rows.Count(r => r.Sequences.Count == 0);
        var done = new bool[rows.Count];
        for (int r = 0; r < rows.Count; r++) done[r] = rows[r].Sequences.Count == 0;
        long tokensDone = 0;
        bool complete = true;
        int batch = Math.Max(1, options.Batch);
        for (int i = 0; i < work.Count; i += batch)
        {
            if (options.Stop?.Invoke() == true)
            {
                complete = false;
                break;
            }
            int n = Math.Min(batch, work.Count - i);
            var seqs = work.GetRange(i, n);
            var tb = Trainer.BatchOf(seqs.Select(w => w.Sequence).ToList(), Enumerable.Range(0, n), options.SeqLen);
            var values = nll(tb);
            // The targets come in position order: sequence 0's learned positions, then sequence 1's, …
            int at = 0;
            for (int b = 0; b < n; b++)
            {
                int count = 0;
                double sum = 0;
                for (int t = 0; t < tb.Seq; t++)
                {
                    if (tb.Targets[b * tb.Seq + t] >= 0)
                    {
                        sum += values[at++];
                        count++;
                    }
                }
                int r = seqs[b].Row;
                rowNll[r] += sum;
                rowTokens[r] += count;
                tokensDone += count;
                if (--remaining[r] == 0)
                {
                    done[r] = true;
                    rowsDone++;
                }
            }
            if (at != values.Length)
            {
                throw new InvalidOperationException($"the scorer gave {values.Length} values for {at} targets");
            }
            options.Progress?.Invoke(rowsDone, rows.Count, tokensDone);
        }
        var scores = new List<ValidationRowScore>();
        for (int r = 0; r < rows.Count; r++)
        {
            if (done[r])
            {
                scores.Add(new ValidationRowScore(rows[r], rowNll[r], rowTokens[r]));
            }
        }
        var report = new ValidationReport
        {
            Step = step,
            Seconds = sw.Elapsed.TotalSeconds,
            Complete = complete,
            Unusable = set.Unusable,
            Unclassified = set.Unclassified,
            FailAbove = options.FailAbove,
            Baseline = options.Baseline is null ? null : options.BaselineName ?? "baseline",
            All = ValidationGroup.Of("all", scores, options.FailAbove),
            Classes = scores.Where(s => s.Row.Class is not null).GroupBy(s => s.Row.Class!, StringComparer.Ordinal)
                .OrderBy(g => g.Key, StringComparer.Ordinal).Select(g => ValidationGroup.Of(g.Key, g.ToList(), options.FailAbove)).ToList(),
            Files = scores.GroupBy(s => s.Row.File).OrderBy(g => g.Key)
                .Select(g => ValidationGroup.Of(set.Files[g.Key], g.ToList(), options.FailAbove)).ToList(),
            RowScores = scores,
        };
        if (options.Baseline is { } baseline)
        {
            Compare(report, baseline);
        }
        return report;
    }

    /// <summary>Sets each group's <see cref="ValidationGroup.Change"/> against the baseline's group of the same name.</summary>
    public static void Compare(ValidationReport report, ValidationReport baseline)
    {
        static void One(ValidationGroup g, ValidationGroup? b) =>
            g.Change = b is not null && double.IsFinite(b.Loss) && double.IsFinite(g.Loss) ? g.Loss - b.Loss : null;
        One(report.All, baseline.All);
        foreach (var g in report.Classes) One(g, baseline.Classes.FirstOrDefault(b => b.Name == g.Name));
        foreach (var g in report.Files) One(g, baseline.Files.FirstOrDefault(b => b.Name == g.Name));
    }

    private static float[] Negate(float[] logprobs)
    {
        var nll = new float[logprobs.Length];
        for (int i = 0; i < nll.Length; i++) nll[i] = -logprobs[i];
        return nll;
    }
}
