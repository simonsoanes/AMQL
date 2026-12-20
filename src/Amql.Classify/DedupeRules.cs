using System.Globalization;
using System.Text.Json.Nodes;

namespace Amql.Classify;

/// <summary>
/// How rows that repeat earlier rows are found (<c>dedupe</c> in the rules; null or absent: not looked for). Rows are
/// compared on <see cref="Fields"/> (or the text <see cref="Template"/> makes of them; neither: every column), after
/// <see cref="Normalise"/>. <see cref="Exact"/> finds rows whose compared text is the same; <see cref="Fuzzy"/> rows
/// whose word or character shingles overlap by at least a threshold. The first row of a group is kept; the others go
/// to <see cref="Output"/> or are dropped. See docs/classify.md, part E.
/// </summary>
public sealed class DedupeSpec
{
    /// <summary>The columns compared, in order. Empty, with no <see cref="Template"/>: every column of the row.</summary>
    public List<string> Fields { get; set; } = new();

    /// <summary>A template that makes the compared text from the columns, instead of <see cref="Fields"/>.</summary>
    public string? Template { get; set; }

    public DedupeNormalise Normalise { get; set; } = new();

    /// <summary>Find rows whose compared text is the same as an earlier row's (after normalising).</summary>
    public bool Exact { get; set; } = true;

    public DedupeFuzzy Fuzzy { get; set; } = new();

    /// <summary>The output duplicates are written to, with <c>duplicateOf</c>, <c>duplicateKind</c> and
    /// <c>similarity</c>; null drops them (they are counted).</summary>
    public string? Output { get; set; }

    /// <summary>Memory for the filter and the tables kept in memory; beyond it the tables go to files.</summary>
    public long MemoryMegabytes { get; set; } = 512;

    /// <summary><c>exact</c>, <c>fuzzy</c>, <c>exact+fuzzy</c>, or <c>none</c> when neither is on.</summary>
    public string Kind => Exact && Fuzzy.Enabled ? "exact+fuzzy" : Fuzzy.Enabled ? "fuzzy" : Exact ? "exact" : "none";

    public long MemoryBytes => Math.Max(1, MemoryMegabytes) * 1024 * 1024;

    /// <summary>The fields a duplicate's record may use besides the columns.</summary>
    public static readonly IReadOnlyList<string> RecordFields = ["duplicateOf", "duplicateKind", "similarity"];

    public DedupeSpec Clone() => new()
    {
        Fields = Fields.ToList(),
        Template = Template,
        Normalise = new DedupeNormalise
        {
            Case = Normalise.Case, Whitespace = Normalise.Whitespace, Punctuation = Normalise.Punctuation, Unicode = Normalise.Unicode,
        },
        Exact = Exact,
        Fuzzy = new DedupeFuzzy { Enabled = Fuzzy.Enabled, Threshold = Fuzzy.Threshold, Shingle = Fuzzy.Shingle, Size = Fuzzy.Size },
        Output = Output,
        MemoryMegabytes = MemoryMegabytes,
    };
}

/// <summary>What is done to the compared text before it is compared: lower case, runs of white space as one space
/// (and none at the ends), punctuation removed, Unicode compatibility forms folded (NFKC).</summary>
public sealed class DedupeNormalise
{
    public bool Case { get; set; } = true;
    public bool Whitespace { get; set; } = true;
    public bool Punctuation { get; set; }
    public bool Unicode { get; set; } = true;
}

/// <summary>Near-duplicates: rows whose sets of shingles (runs of <see cref="Size"/> words, or characters) have a
/// Jaccard similarity of at least <see cref="Threshold"/>, as estimated by MinHash.</summary>
public sealed class DedupeFuzzy
{
    public bool Enabled { get; set; }
    public double Threshold { get; set; } = 0.9;

    /// <summary><c>words</c> or <c>chars</c>.</summary>
    public string Shingle { get; set; } = "words";

    public int Size { get; set; } = 3;
}

public sealed partial class ClassifyRules
{
    /// <summary>How duplicate rows are found; null: they are not looked for.</summary>
    public DedupeSpec? Dedupe { get; set; }

    private static DedupeSpec? ReadDedupe(JsonObject o)
    {
        if (o["dedupe"] is null)
        {
            return null;
        }
        if (o["dedupe"] is not JsonObject d)
        {
            throw new ClassifyRulesException("dedupe must be an object, or null for no deduplication.");
        }
        var spec = new DedupeSpec
        {
            Exact = Bool(d, "exact", "dedupe.exact") ?? true,
            Output = Str(d, "output", "dedupe.output") is { Length: > 0 } output ? output : null,
            MemoryMegabytes = Long(d, "memoryMegabytes", "dedupe.memoryMegabytes") ?? 512,
        };
        switch (d["fields"])
        {
            case null:
                break;
            case JsonArray:
                spec.Fields = Strings(d, "fields", "dedupe.fields") ?? new List<string>();
                break;
            case JsonValue v when v.TryGetValue(out string? template):
                spec.Template = template;
                break;
            default:
                throw new ClassifyRulesException("dedupe.fields must be a list of column names, or a template (text).");
        }
        if (Obj(d, "normalise", "dedupe.normalise") is { } n)
        {
            spec.Normalise = new DedupeNormalise
            {
                Case = Bool(n, "case", "dedupe.normalise.case") ?? true,
                Whitespace = Bool(n, "whitespace", "dedupe.normalise.whitespace") ?? true,
                Punctuation = Bool(n, "punctuation", "dedupe.normalise.punctuation") ?? false,
                Unicode = Bool(n, "unicode", "dedupe.normalise.unicode") ?? true,
            };
        }
        switch (d["fuzzy"])
        {
            case null:
                break;
            case JsonValue v when v.TryGetValue(out bool on):
                spec.Fuzzy.Enabled = on;
                break;
            case JsonObject f:
                spec.Fuzzy = new DedupeFuzzy
                {
                    Enabled = Bool(f, "enabled", "dedupe.fuzzy.enabled") ?? true,
                    Threshold = Double(f, "threshold", "dedupe.fuzzy.threshold") ?? 0.9,
                    Shingle = Str(f, "shingle", "dedupe.fuzzy.shingle") ?? "words",
                    Size = (int)(Long(f, "size", "dedupe.fuzzy.size") ?? 3),
                };
                break;
            default:
                throw new ClassifyRulesException("dedupe.fuzzy must be an object with enabled, threshold, shingle and size.");
        }
        return spec;
    }

    private static JsonObject DedupeJson(DedupeSpec d) => new()
    {
        ["fields"] = d.Template is not null ? d.Template : new JsonArray(d.Fields.Select(x => (JsonNode?)x).ToArray()),
        ["normalise"] = new JsonObject
        {
            ["case"] = d.Normalise.Case,
            ["whitespace"] = d.Normalise.Whitespace,
            ["punctuation"] = d.Normalise.Punctuation,
            ["unicode"] = d.Normalise.Unicode,
        },
        ["exact"] = d.Exact,
        ["fuzzy"] = new JsonObject
        {
            ["enabled"] = d.Fuzzy.Enabled,
            ["threshold"] = d.Fuzzy.Threshold,
            ["shingle"] = d.Fuzzy.Shingle,
            ["size"] = d.Fuzzy.Size,
        },
        ["output"] = d.Output,
        ["memoryMegabytes"] = d.MemoryMegabytes,
    };

    /// <summary>The problems of <see cref="Dedupe"/>, each a sentence; nothing when it is off.</summary>
    private void ValidateDedupe(HashSet<string>? known, string columnList, string outputList, List<string> problems)
    {
        if (Dedupe is not { } d)
        {
            return;
        }
        if (!d.Exact && !d.Fuzzy.Enabled)
        {
            problems.Add("Duplicates are looked for with neither exact nor fuzzy matching on: switch one on, or stop looking for duplicates.");
        }
        if (d.Template is not null && d.Fields.Count > 0)
        {
            problems.Add("Compare duplicates on a list of columns or on a template, not both.");
        }
        if (d.Template is not null)
        {
            if (!Template.TryParse(d.Template, out var t, out string? error))
            {
                problems.Add($"The text compared for duplicates is not a valid template: {error}.");
            }
            else
            {
                foreach (var f in t!.Fields)
                {
                    if (RuleEngine.IsDecisionField(f))
                    {
                        problems.Add($"The text compared for duplicates uses {{{f}}}, but duplicates are found before the classifier is asked, so it can use columns only.");
                    }
                    else if (known is not null && !known.Contains(RuleEngine.ColumnName(f)))
                    {
                        problems.Add($"The text compared for duplicates uses {{{f}}}, which is not a column of the data (the columns are {columnList}).");
                    }
                }
            }
        }
        foreach (var column in d.Fields)
        {
            if (string.IsNullOrWhiteSpace(column))
            {
                problems.Add("A column compared for duplicates has no name.");
            }
            else if (known is not null && !known.Contains(RuleEngine.ColumnName(column)))
            {
                problems.Add($"Duplicates are compared on the column {column}, which is not a column of the data (the columns are {columnList}).");
            }
        }
        if (d.Fuzzy.Enabled)
        {
            if (!(d.Fuzzy.Threshold >= 0.5 && d.Fuzzy.Threshold <= 1))
            {
                problems.Add($"The fuzzy threshold must be between 0.5 and 1 (it is {d.Fuzzy.Threshold.ToString(CultureInfo.InvariantCulture)}).");
            }
            if (d.Fuzzy.Shingle is not ("words" or "chars"))
            {
                problems.Add($"Fuzzy shingles must be words or chars (it is \"{d.Fuzzy.Shingle}\").");
            }
            if (d.Fuzzy.Size is < 1 or > 16)
            {
                problems.Add($"A fuzzy shingle must be 1 to 16 {(d.Fuzzy.Shingle == "chars" ? "characters" : "words")} long (it is {d.Fuzzy.Size}).");
            }
        }
        if (d.Output is { } output)
        {
            if (!Outputs.TryGetValue(output, out var spec))
            {
                problems.Add($"Duplicates are sent to the output \"{output}\", which is not one of the outputs ({outputList}).");
            }
            else if (spec.Train)
            {
                problems.Add($"Duplicates are sent to the output \"{output}\", which is marked for training: a run would learn from the rows it sets out to leave out. Choose an output that does not train, or drop duplicates.");
            }
        }
        if (Outputs.Keys.Any(k => string.Equals(k, Deduper.FolderName, StringComparison.OrdinalIgnoreCase)))
        {
            problems.Add($"No output may be called \"{Deduper.FolderName}\" while duplicates are looked for: that folder of a run holds what the run has seen.");
        }
        if (d.MemoryMegabytes is < 1 or > 1_048_576)
        {
            problems.Add($"The memory for finding duplicates must be between 1 and 1,048,576 megabytes (it is {d.MemoryMegabytes}).");
        }
    }
}
