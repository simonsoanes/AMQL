using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Train;

// Corpus validation (docs/corpus-validation.md): the rows of a corpus, tokenised and frozen, scored by
// CorpusValidator on their own (amql-cli validate) or every few steps of a training run (train --validate).

/// <summary>
/// One row of a validation corpus: where it came from, its class (null: none), and its sequences. A long text is
/// several windows; a prompt and completion is one sequence that learns the completion only.
/// </summary>
public sealed record ValidationRow(int Id, int File, long Ordinal, string? Class, IReadOnlyList<TrainSequence> Sequences, long Bytes)
{
    /// <summary>The first characters of the row's scored text, to show beside its score.</summary>
    public string? Preview { get; init; }

    /// <summary>Tokens scored: every learned position of every sequence.</summary>
    public int Tokens => Sequences.Sum(s => s.TargetCount);
}

/// <summary>
/// The rows a validation scores, frozen once into a folder (<c>set.jsonl</c> and <c>set.json</c>) so that every
/// validation of a run scores the same rows, a classifier is asked once, and a resume reads the same set.
/// </summary>
public sealed class ValidationSet
{
    public const string RowsFile = "set.jsonl";
    public const string SummaryFile = "set.json";

    /// <summary>The input files, by the names the rows' <see cref="ValidationRow.File"/> index.</summary>
    public List<string> Files { get; init; } = new();

    public List<ValidationRow> Rows { get; init; } = new();

    /// <summary>Rows read but not scored: no text, an empty completion, or a completion longer than a sequence.</summary>
    public long Unusable { get; set; }

    /// <summary>Rows a classifier dropped or failed on (<c>--classify</c>): not scored.</summary>
    public long Unclassified { get; set; }

    /// <summary>Where the classes came from: <c>field:&lt;name&gt;</c>, <c>classify:&lt;rules name&gt;</c>, or null.</summary>
    public string? ClassSource { get; set; }

    /// <summary>The sequence length the rows were cut to.</summary>
    public int SeqLen { get; set; }

    public static bool Exists(string folder) => File.Exists(Path.Combine(folder, RowsFile)) && File.Exists(Path.Combine(folder, SummaryFile));

    /// <summary>Writes the set into <paramref name="folder"/>: the rows first, then the summary, which marks it complete.</summary>
    public void Save(string folder)
    {
        Directory.CreateDirectory(folder);
        string rowsPath = Path.Combine(folder, RowsFile);
        using (var w = new StreamWriter(rowsPath + ".partial", false, new UTF8Encoding(false)))
        {
            foreach (var r in Rows)
            {
                var seqs = new JsonArray();
                foreach (var s in r.Sequences)
                {
                    int from = LearnFrom(s);
                    seqs.Add(new JsonObject { ["tokens"] = new JsonArray(s.Tokens.Select(t => (JsonNode)t).ToArray()), ["learnFrom"] = from, ["chat"] = s.Chat });
                }
                var o = new JsonObject
                {
                    ["id"] = r.Id,
                    ["file"] = r.File,
                    ["ordinal"] = r.Ordinal,
                    ["class"] = r.Class,
                    ["bytes"] = r.Bytes,
                    ["preview"] = r.Preview,
                    ["sequences"] = seqs,
                };
                w.WriteLine(o.ToJsonString());
            }
        }
        File.Move(rowsPath + ".partial", rowsPath, overwrite: true);
        var summary = new JsonObject
        {
            ["files"] = new JsonArray(Files.Select(f => (JsonNode)f).ToArray()),
            ["rows"] = Rows.Count,
            ["tokens"] = Rows.Sum(r => (long)r.Tokens),
            ["unusable"] = Unusable,
            ["unclassified"] = Unclassified,
            ["classSource"] = ClassSource,
            ["seqLen"] = SeqLen,
            ["classes"] = new JsonObject(Classes().Select(c => KeyValuePair.Create(c.Name, (JsonNode?)c.Rows))),
        };
        File.WriteAllText(Path.Combine(folder, SummaryFile), summary.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }

    public static ValidationSet Load(string folder)
    {
        var summary = JsonNode.Parse(File.ReadAllText(Path.Combine(folder, SummaryFile)))!.AsObject();
        var set = new ValidationSet
        {
            Files = summary["files"]!.AsArray().Select(n => n!.GetValue<string>()).ToList(),
            Unusable = (long?)summary["unusable"] ?? 0,
            Unclassified = (long?)summary["unclassified"] ?? 0,
            ClassSource = (string?)summary["classSource"],
            SeqLen = (int?)summary["seqLen"] ?? 0,
        };
        int line = 0;
        foreach (string raw in File.ReadLines(Path.Combine(folder, RowsFile)))
        {
            line++;
            if (raw.Length == 0)
            {
                continue;
            }
            var o = JsonNode.Parse(raw)!.AsObject();
            var seqs = new List<TrainSequence>();
            foreach (var sn in o["sequences"]!.AsArray())
            {
                var tokens = sn!["tokens"]!.AsArray().Select(t => t!.GetValue<int>()).ToArray();
                int from = (int)sn["learnFrom"]!;
                seqs.Add(new TrainSequence(tokens, tokens.Select((_, i) => i >= from).ToArray()) { Chat = (bool?)sn["chat"] ?? false });
            }
            set.Rows.Add(new ValidationRow((int)o["id"]!, (int)o["file"]!, (long)o["ordinal"]!, (string?)o["class"], seqs, (long)o["bytes"]!)
            {
                Preview = (string?)o["preview"],
            });
        }
        int expected = (int)summary["rows"]!;
        if (set.Rows.Count != expected)
        {
            throw new InvalidDataException($"{Path.Combine(folder, RowsFile)}: {set.Rows.Count} rows where {SummaryFile} says {expected}");
        }
        return set;
    }

    /// <summary>The classes and their row counts, by name.</summary>
    public IEnumerable<(string Name, int Rows)> Classes() =>
        Rows.Where(r => r.Class is not null).GroupBy(r => r.Class!, StringComparer.Ordinal).OrderBy(g => g.Key, StringComparer.Ordinal)
            .Select(g => (g.Key, g.Count()));

    /// <summary>The index from which a sequence learns every token. Validation sequences learn a suffix (a whole text,
    /// or the completion after its prompt); anything else is refused rather than stored wrong.</summary>
    private static int LearnFrom(TrainSequence s)
    {
        int from = s.Learn.Length;
        while (from > 0 && s.Learn[from - 1])
        {
            from--;
        }
        for (int i = 0; i < from; i++)
        {
            if (s.Learn[i])
            {
                throw new ArgumentException("a validation sequence learns a suffix of its tokens");
            }
        }
        return from;
    }
}
