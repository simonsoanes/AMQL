using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Classify;

/// <summary>Which list a matched rule came from.</summary>
public enum RuleStage
{
    /// <summary>A before-rule decided the row; no request was made for it.</summary>
    Before,

    /// <summary>A rule matched the decision.</summary>
    Rules,

    /// <summary>No rule matched: <c>otherwise</c> decided.</summary>
    Otherwise,

    /// <summary>The row could not be read or decided; it goes to <c>failed/</c>.</summary>
    Failed,

    /// <summary>The row repeats an earlier row (see <see cref="RuleMatch.Duplicate"/>); no request was made for it.</summary>
    Duplicate,
}

/// <summary>
/// What the rules made of a row: the rule that matched (<see cref="RuleName"/>, <see cref="RuleIndex"/> in its list,
/// -1 for otherwise), the output it goes to (null: dropped; <c>failed</c> for a row that failed) and the record that
/// is written there, field by field in order.
/// </summary>
public sealed record RuleMatch(RuleStage Stage, int RuleIndex, string RuleName, string? Output,
    IReadOnlyList<KeyValuePair<string, string?>> Record)
{
    /// <summary>For <see cref="RuleStage.Duplicate"/>: which earlier row this one repeats, and how.</summary>
    public DedupeResult? Duplicate { get; init; }

    /// <summary>What the output's sample, limit and held-out split made of a row the rules sent to an output
    /// (<see cref="OutputGate"/>); <see cref="OutputFate.Written"/> for every other row.</summary>
    public OutputFate Fate { get; init; }

    /// <summary>The output the rules chose, when <see cref="Fate"/> sent the row elsewhere (its held-out twin) or
    /// nowhere (not sampled, over the limit); null otherwise.</summary>
    public string? Intended { get; init; }
}

/// <summary>What an output's own settings did with a row the rules sent to it.</summary>
public enum OutputFate
{
    /// <summary>Written where the rules sent it (also every row no output setting touched).</summary>
    Written,

    /// <summary>Written to the output's held-out twin (<see cref="OutputSpec.HeldOut"/>).</summary>
    HeldOut,

    /// <summary>Dropped: not among the share the output keeps (<see cref="OutputSpec.Sample"/>).</summary>
    Unsampled,

    /// <summary>Dropped: the output already holds its limit (<see cref="OutputSpec.Limit"/>).</summary>
    OverLimit,
}

/// <summary>A row after the rules: where it was read, its decision (null when a before-rule decided it or it could not
/// be read), and what the rules made of it. <see cref="Train"/> when its output is marked for training.</summary>
public sealed record RoutedRow(int Input, Row Row, Decision? Decision, RuleMatch Match, bool Train)
{
    public string? Output => Match.Output;
    public bool Dropped => Match.Output is null;
    public bool Failed => Match.Stage == RuleStage.Failed;

    /// <summary>A record field's value, or null.</summary>
    public string? Field(string name)
    {
        foreach (var (k, v) in Match.Record)
        {
            if (k == name)
            {
                return v;
            }
        }
        return null;
    }
}

/// <summary>
/// The rules made ready to run: templates parsed and patterns compiled once. Given a row (and its decision), says
/// which rule matches, where the row goes and what is written for it. Thread-safe once built.
/// <para>Fields: <c>label</c>, <c>confidence</c>, <c>score:&lt;label&gt;</c> and <c>answer:&lt;question&gt;</c> are the
/// decision's; <c>column:&lt;name&gt;</c> is always the column (for a column called <c>label</c>, say); any other name
/// is a column, or a value a rule's <c>set</c> gave. Text comparison ignores case; a numeric operator on a value that
/// is not a number is false; <c>equals</c> compares as numbers when both sides are numbers; <c>empty</c> is a missing,
/// null or blank value.</para>
/// </summary>
public sealed class RuleEngine
{
    private readonly ClassifyRules _rules;
    private readonly List<CompiledRule> _before;
    private readonly List<CompiledRule> _main;
    private readonly CompiledOutcome _otherwise;
    private readonly Dictionary<string, (OutputSpec Spec, List<(string Field, Template Template)>? Record)> _outputs;

    /// <summary>Builds the engine; throws <see cref="ClassifyRulesException"/> when a template or pattern is not valid
    /// (<see cref="ClassifyRules.Validate"/> says the same in full).</summary>
    public RuleEngine(ClassifyRules rules)
    {
        _rules = rules;
        _before = rules.Before.Select((r, i) => Compile(r, i, true)).ToList();
        _main = rules.Rules.Select((r, i) => Compile(r, i, false)).ToList();
        _otherwise = CompileOutcome(rules.Otherwise, "otherwise");
        _outputs = new Dictionary<string, (OutputSpec, List<(string, Template)>?)>(StringComparer.Ordinal);
        foreach (var (name, spec) in rules.Outputs)
        {
            _outputs[name] = (spec, spec.Record?.Select(kv => (kv.Key, Parse(kv.Value, $"output {name}'s field {kv.Key}"))).ToList());
        }
    }

    public ClassifyRules Rules => _rules;

    /// <summary>True for <c>label</c>, <c>confidence</c>, <c>score:…</c> and <c>answer:…</c>.</summary>
    public static bool IsDecisionField(string field) =>
        field is "label" or "confidence" ||
        field.StartsWith("score:", StringComparison.Ordinal) ||
        field.StartsWith("answer:", StringComparison.Ordinal);

    /// <summary>The column a field names: <c>column:x</c> is <c>x</c>; any other field is its own name.</summary>
    public static string ColumnName(string field) =>
        field.StartsWith("column:", StringComparison.Ordinal) ? field["column:".Length..] : field;

    /// <summary>The prefixes of the fields that count a column's characters, words or lines.</summary>
    public static readonly IReadOnlyList<string> Measures = ["chars", "words", "lines"];

    /// <summary>For <c>chars:x</c>, <c>words:x</c> and <c>lines:x</c>: what is counted and in which column; else null.</summary>
    public static (string Kind, string Column)? MeasureOf(string field)
    {
        foreach (var kind in Measures)
        {
            if (field.Length > kind.Length && field[kind.Length] == ':' && field.StartsWith(kind, StringComparison.Ordinal))
            {
                return (kind, ColumnName(field[(kind.Length + 1)..].Trim()));
            }
        }
        return null;
    }

    /// <summary>The column a field reads, whether it is the column's value or a count of it.</summary>
    public static string ColumnOf(string field) => MeasureOf(field)?.Column ?? ColumnName(field);

    /// <summary>
    /// A count of a value: <c>chars</c> its characters (Unicode scalar values, so an emoji is one), <c>words</c> its
    /// runs of characters between white space, <c>lines</c> its lines (a line break ends a line; a last line without
    /// one counts; CR LF is one break). A missing or empty value is 0 of each.
    /// </summary>
    public static long Measure(string kind, string? value)
    {
        if (string.IsNullOrEmpty(value))
        {
            return 0;
        }
        switch (kind)
        {
            case "chars":
            {
                long n = 0;
                foreach (var _ in value.EnumerateRunes())
                {
                    n++;
                }
                return n;
            }
            case "words":
            {
                long n = 0;
                bool inWord = false;
                foreach (char ch in value)
                {
                    bool space = char.IsWhiteSpace(ch);
                    if (!space && !inWord)
                    {
                        n++;
                    }
                    inWord = !space;
                }
                return n;
            }
            default:
            {
                long n = 0;
                for (int i = 0; i < value.Length; i++)
                {
                    if (value[i] == '\n' || (value[i] == '\r' && (i + 1 >= value.Length || value[i + 1] != '\n')))
                    {
                        n++;
                    }
                }
                char last = value[^1];
                return last is '\n' or '\r' ? n : n + 1;
            }
        }
    }

    /// <summary>Whether an output is marked for training.</summary>
    public bool Trains(string? output) => output is not null && _outputs.TryGetValue(output, out var o) && o.Spec.Train;

    /// <summary>The first before-rule that matches the row, or null when the row needs the classifier.</summary>
    public RuleMatch? Before(Row row)
    {
        if (row.Error is not null)
        {
            return Failure(row, row.Error);
        }
        for (int i = 0; i < _before.Count; i++)
        {
            var rule = _before[i];
            if (rule.Matches(row, null, null))
            {
                return Apply(RuleStage.Before, i, rule.Name, rule.Outcome, row, null);
            }
        }
        return null;
    }

    /// <summary>For rules that ask no classifier (<c>kind: none</c>): the rule that matches the row's columns (or
    /// otherwise), and what is written for it. Decision fields are empty; <c>label</c> and <c>confidence</c> in a record
    /// of every column are the input's own, if it has them.</summary>
    public RuleMatch DecideWithoutClassifier(Row row)
    {
        for (int i = 0; i < _main.Count; i++)
        {
            var rule = _main[i];
            if (rule.Matches(row, null, null))
            {
                return Apply(RuleStage.Rules, i, rule.Name, rule.Outcome, row, null);
            }
        }
        return Apply(RuleStage.Otherwise, -1, "otherwise", _otherwise, row, null);
    }

    /// <summary>The rule that matches the decided row (or otherwise), and what is written for it. A failed decision
    /// gives the failure.</summary>
    public RuleMatch Decide(Row row, Decision decision)
    {
        if (decision.Failed)
        {
            return Failure(row, decision.Error!);
        }
        for (int i = 0; i < _main.Count; i++)
        {
            var rule = _main[i];
            if (rule.Matches(row, decision, null))
            {
                return Apply(RuleStage.Rules, i, rule.Name, rule.Outcome, row, decision);
            }
        }
        return Apply(RuleStage.Otherwise, -1, "otherwise", _otherwise, row, decision);
    }

    /// <summary>
    /// What is made of a row that repeats an earlier one: it goes to <paramref name="output"/> (null: dropped) with the
    /// values <c>duplicateOf</c> (the kept row as <c>input:ordinal</c>, both from 0), <c>duplicateKind</c>
    /// (<c>exact</c> or <c>fuzzy</c>) and <c>similarity</c> set on it, written through the output's record as a
    /// rule's <c>set</c> values are (with no record: every column, then those three, then label and confidence).
    /// </summary>
    public RuleMatch Duplicate(Row row, DedupeResult duplicate, string? output)
    {
        if (output is null || !_outputs.TryGetValue(output, out var spec))
        {
            return new RuleMatch(RuleStage.Duplicate, -1, "duplicate", null, []) { Duplicate = duplicate };
        }
        var set = new Dictionary<string, string?>(StringComparer.Ordinal)
        {
            ["duplicateOf"] = string.Create(CultureInfo.InvariantCulture, $"{duplicate.Input}:{duplicate.Ordinal}"),
            ["duplicateKind"] = duplicate.Kind == DedupeKind.Exact ? "exact" : "fuzzy",
            ["similarity"] = Math.Round(duplicate.Similarity, 4).ToString("0.####", CultureInfo.InvariantCulture),
        };
        var record = spec.Record is null
            ? Everything(row, set, null)
            : spec.Record.Select(f => new KeyValuePair<string, string?>(f.Field, f.Template.Render(x => Value(x, row, null, set)))).ToList();
        return new RuleMatch(RuleStage.Duplicate, -1, "duplicate", output, record) { Duplicate = duplicate };
    }

    /// <summary>The record written to <c>failed/</c>: every input column, then <c>error</c>.</summary>
    public static RuleMatch Failure(Row row, string error)
    {
        var record = row.Pairs().Where(p => p.Key != "error").ToList();
        record.Add(new KeyValuePair<string, string?>("error", error));
        return new RuleMatch(RuleStage.Failed, -1, "failed", ClassifyRules.FailedOutput, record);
    }

    private RuleMatch Apply(RuleStage stage, int index, string name, CompiledOutcome outcome, Row row, Decision? decision)
    {
        // The values the rule sets, then the record of its output over them.
        Dictionary<string, string?>? set = null;
        if (outcome.Set is { Count: > 0 })
        {
            set = new Dictionary<string, string?>(StringComparer.Ordinal);
            foreach (var (column, template) in outcome.Set)
            {
                set[column] = template.Render(f => Value(f, row, decision, null));
            }
        }
        if (outcome.Output is null || !_outputs.TryGetValue(outcome.Output, out var output))
        {
            return new RuleMatch(stage, index, name, outcome.Output is { Length: > 0 } o ? o : null, Everything(row, set, decision));
        }
        var record = output.Record is null
            ? Everything(row, set, decision)
            : output.Record.Select(f => new KeyValuePair<string, string?>(f.Field, f.Template.Render(x => Value(x, row, decision, set)))).ToList();
        return new RuleMatch(stage, index, name, outcome.Output, record);
    }

    /// <summary>Every input column (with the set values replacing or after them), then label and confidence.</summary>
    private static List<KeyValuePair<string, string?>> Everything(Row row, Dictionary<string, string?>? set, Decision? decision)
    {
        var record = new List<KeyValuePair<string, string?>>(row.Columns.Count + 2 + (set?.Count ?? 0));
        var written = new HashSet<string>(StringComparer.Ordinal);
        foreach (var (k, v) in row.Pairs())
        {
            if (k is "label" or "confidence" || !written.Add(k))
            {
                continue;
            }
            record.Add(new KeyValuePair<string, string?>(k, set is not null && set.TryGetValue(k, out var sv) ? sv : v));
        }
        if (set is not null)
        {
            foreach (var (k, v) in set)
            {
                if (k is not ("label" or "confidence") && written.Add(k))
                {
                    record.Add(new KeyValuePair<string, string?>(k, v));
                }
            }
        }
        // A row a before-rule decided keeps the input's own label and confidence, if it has them.
        record.Add(new KeyValuePair<string, string?>("label",
            set is not null && set.TryGetValue("label", out var l) ? l
            : decision is null ? row["label"]
            : decision.Label));
        record.Add(new KeyValuePair<string, string?>("confidence",
            set is not null && set.TryGetValue("confidence", out var c) ? c
            : decision is null ? row["confidence"]
            : decision.Confidence is { } conf ? Decision.Format(conf) : null));
        return record;
    }

    /// <summary>A field's value: the decision's for a decision field, else a set value, else the column.</summary>
    private static string? Value(string field, Row row, Decision? decision, Dictionary<string, string?>? set)
    {
        if (IsDecisionField(field))
        {
            return decision?.Field(field);
        }
        if (MeasureOf(field) is { } measure)
        {
            // The counted field as written (column:label stays the column, not the decision's label).
            string inner = field[(measure.Kind.Length + 1)..].Trim();
            return Measure(measure.Kind, Value(inner, row, decision, set)).ToString(CultureInfo.InvariantCulture);
        }
        string column = ColumnName(field);
        if (set is not null && !field.StartsWith("column:", StringComparison.Ordinal) && set.TryGetValue(column, out var v))
        {
            return v;
        }
        return row[column];
    }

    // ── compiling ────────────────────────────────────────────────────────

    private sealed record CompiledOutcome(string? Output, List<(string Column, Template Template)>? Set);

    private sealed class CompiledRule
    {
        public required string Name { get; init; }
        public required bool Any { get; init; }
        public required List<Func<Row, Decision?, Dictionary<string, string?>?, bool>> Tests { get; init; }
        public required CompiledOutcome Outcome { get; init; }

        public bool Matches(Row row, Decision? decision, Dictionary<string, string?>? set)
        {
            if (Tests.Count == 0)
            {
                return true;
            }
            if (Any)
            {
                foreach (var t in Tests)
                {
                    if (t(row, decision, set))
                    {
                        return true;
                    }
                }
                return false;
            }
            foreach (var t in Tests)
            {
                if (!t(row, decision, set))
                {
                    return false;
                }
            }
            return true;
        }
    }

    private static CompiledRule Compile(RuleSpec rule, int index, bool before)
    {
        string name = !string.IsNullOrWhiteSpace(rule.Name) ? rule.Name! : $"{(before ? "before-rule" : "rule")} {index + 1}";
        return new CompiledRule
        {
            Name = name,
            Any = rule.When?.Any ?? false,
            Tests = (rule.When?.Conditions ?? []).Select(c => CompileCondition(c, name)).ToList(),
            Outcome = CompileOutcome(rule.Then, name),
        };
    }

    private static CompiledOutcome CompileOutcome(RuleOutcome outcome, string where) =>
        new(string.IsNullOrEmpty(outcome.Output) ? null : outcome.Output,
            outcome.Set?.Select(kv => (kv.Key, Parse(kv.Value, $"{where}'s value for {kv.Key}"))).ToList());

    private static Template Parse(string text, string where) =>
        Template.TryParse(text, out var t, out string? error) ? t! : throw new ClassifyRulesException($"The {where} is not a valid template: {error}.");

    private static Func<Row, Decision?, Dictionary<string, string?>?, bool> CompileCondition(Condition c, string rule)
    {
        string field = c.Field.Trim();
        Func<Row, Decision?, Dictionary<string, string?>?, string?> get = (row, decision, set) => Value(field, row, decision, set);
        string? text = Text(c.Value);
        double? number = Number(c.Value);
        switch (c.Op)
        {
            case "equals":
                return (r, d, s) => Equal(get(r, d, s), text, number);
            case "not-equals":
                return (r, d, s) => !Equal(get(r, d, s), text, number);
            case "in":
            {
                var options = (c.Value as JsonArray ?? [])
                    .Select(n => (Text: Text(n), Number: Number(n))).ToList();
                return (r, d, s) =>
                {
                    string? v = get(r, d, s);
                    return options.Any(o => Equal(v, o.Text, o.Number));
                };
            }
            case "contains":
                return (r, d, s) => get(r, d, s) is { } v && text is not null && v.Contains(text, StringComparison.OrdinalIgnoreCase);
            case "matches" or "not-matches":
            {
                bool want = c.Op == "matches";
                Regex regex;
                try
                {
                    regex = new Regex(text ?? "", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant, TimeSpan.FromSeconds(1));
                }
                catch (ArgumentException e)
                {
                    throw new ClassifyRulesException($"The pattern of {rule} for {field} is not a valid regular expression: {e.Message}", e);
                }
                return (r, d, s) =>
                {
                    try
                    {
                        // A missing value matches nothing, so it is "not-matches".
                        return (get(r, d, s) is { } v && regex.IsMatch(v)) == want;
                    }
                    catch (RegexMatchTimeoutException)
                    {
                        return false;   // undecided: neither matches nor not-matches holds
                    }
                };
            }
            case "empty":
                return (r, d, s) => string.IsNullOrWhiteSpace(get(r, d, s));
            case "not-empty":
                return (r, d, s) => !string.IsNullOrWhiteSpace(get(r, d, s));
            case ">" or ">=" or "<" or "<=":
            {
                string op = c.Op;
                return (r, d, s) =>
                {
                    if (number is not { } limit || ParseNumber(get(r, d, s)) is not { } v)
                    {
                        return false;
                    }
                    return op switch
                    {
                        ">" => v > limit,
                        ">=" => v >= limit,
                        "<" => v < limit,
                        _ => v <= limit,
                    };
                };
            }
            default:
                throw new ClassifyRulesException($"{rule} uses the operator \"{c.Op}\"; it must be one of {string.Join(", ", Condition.Operators)}.");
        }
    }

    private static bool Equal(string? value, string? text, double? number)
    {
        if (value is null)
        {
            return text is null || text.Length == 0;
        }
        if (number is { } n && ParseNumber(value) is { } v)
        {
            return v == n;
        }
        return text is not null && string.Equals(value.Trim(), text.Trim(), StringComparison.OrdinalIgnoreCase);
    }

    internal static double? ParseNumber(string? s) =>
        s is not null && double.TryParse(s.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double d) && double.IsFinite(d) ? d : null;

    /// <summary>A condition's value as text (a number or boolean as its JSON text).</summary>
    internal static string? Text(JsonNode? n) => n switch
    {
        null => null,
        JsonValue v when v.TryGetValue(out string? s) => s,
        JsonValue v => v.ToJsonString(),
        _ => n.ToJsonString(),
    };

    /// <summary>A condition's value as a number (a JSON number, or text that is one).</summary>
    internal static double? Number(JsonNode? n) => n is JsonValue v
        ? v.GetValueKind() == JsonValueKind.Number ? ParseNumber(v.ToJsonString()) : ParseNumber(Text(v))
        : null;
}
