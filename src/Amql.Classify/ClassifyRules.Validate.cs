using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Classify;

public sealed partial class ClassifyRules
{
    private static readonly string[] Formats = ["auto", "csv", "tsv", "jsonl", "json", "parquet"];
    private static readonly string[] QuestionTypes = ["choice", "noul", "score"];

    /// <summary>The name of the folder that holds the rows the classifier could not decide; no output may take it.</summary>
    public const string FailedOutput = "failed";

    /// <summary>
    /// Every problem with the rules, each a sentence a person filling in a form can act on; empty when the rules
    /// can run. <paramref name="columns"/> are the data's columns (null: <see cref="InputSpec.Columns"/>); when
    /// neither is known, columns are not checked.
    /// </summary>
    public List<string> Validate(IReadOnlyCollection<string>? columns = null)
    {
        var problems = new List<string>();
        var known = columns is { Count: > 0 } ? columns.ToHashSet(StringComparer.Ordinal)
            : Input.Columns.Count > 0 ? Input.Columns.ToHashSet(StringComparer.Ordinal)
            : null;
        string columnList = known is null ? "" : string.Join(", ", known.Order(StringComparer.Ordinal));
        var c = Classifier;

        if (Version != 1)
        {
            problems.Add($"This rules file is version {Version}; this program reads version 1.");
        }

        // input
        if (!Formats.Contains(RowReader.Normalise(Input.Format)))
        {
            problems.Add($"The input format must be auto, csv, tsv, jsonl, json or parquet (it is \"{Input.Format}\").");
        }
        if (!string.IsNullOrEmpty(Input.Delimiter) && Input.DelimiterChar is null)
        {
            problems.Add($"The delimiter must be one character, or \\t for a tab (it is \"{Input.Delimiter}\").");
        }

        // classifier
        bool decisions = c.IsDecisions;
        bool none = c.IsNone;
        if (!decisions && !none && !string.Equals(c.Kind, "classify", StringComparison.OrdinalIgnoreCase))
        {
            problems.Add($"The classifier kind must be classify, decisions or none (it is \"{c.Kind}\").");
        }
        if (none)
        {
            // No server, no model, no request: nothing of the classifier's is checked.
        }
        else if (string.IsNullOrWhiteSpace(c.Server))
        {
            problems.Add("Choose the server that runs the classifier (its address, such as http://localhost:8000).");
        }
        else if (!Uri.TryCreate(c.Server.Trim(), UriKind.Absolute, out var uri) || uri.Scheme is not ("http" or "https"))
        {
            problems.Add($"The server address \"{c.Server}\" is not an http:// or https:// address.");
        }

        void ColumnTemplate(string? text, string where)
        {
            if (text is null)
            {
                return;
            }
            if (!Template.TryParse(text, out var t, out string? error))
            {
                problems.Add($"The {where} is not a valid template: {error}.");
                return;
            }
            foreach (var field in t!.Fields)
            {
                string column = RuleEngine.ColumnName(field);
                if (known is not null && !known.Contains(column))
                {
                    problems.Add($"The {where} uses {{{field}}}, which is not a column of the data (the columns are {columnList}).");
                }
            }
        }

        var questions = new List<string>();
        if (none)
        {
        }
        else if (decisions)
        {
            if (c.StateColumns is { } stateColumns)
            {
                if (stateColumns.Count == 0)
                {
                    problems.Add("The decision state's list of columns is empty: choose the columns that make up the state.");
                }
                foreach (var col in stateColumns)
                {
                    if (known is not null && !known.Contains(col))
                    {
                        problems.Add($"The decision state uses the column {col}, which is not a column of the data (the columns are {columnList}).");
                    }
                }
            }
            else if (string.IsNullOrWhiteSpace(c.State))
            {
                problems.Add("Give the decision model's state: a template, or the columns that make it up.");
            }
            else
            {
                ColumnTemplate(c.State, "decision state");
            }
            if (c.Questions is not { Count: > 0 })
            {
                problems.Add("Give the decision model's questions (at least one).");
            }
            else
            {
                foreach (var (id, node) in c.Questions)
                {
                    questions.Add(id);
                    CheckQuestion(id, node, problems);
                }
                if (string.IsNullOrWhiteSpace(c.Answer) && questions.Count > 1)
                {
                    problems.Add($"Say which question's answer is the row's label (answer): one of {string.Join(", ", questions)}.");
                }
                else if (!string.IsNullOrWhiteSpace(c.Answer) && !questions.Contains(c.Answer))
                {
                    problems.Add($"The answer \"{c.Answer}\" is not one of the questions ({string.Join(", ", questions)}).");
                }
            }
        }
        else
        {
            bool text = !string.IsNullOrEmpty(c.Text);
            bool pair = !string.IsNullOrEmpty(c.Premise) || !string.IsNullOrEmpty(c.Hypothesis);
            if (!text && !pair)
            {
                problems.Add("Give the classifier's input: a text template, or a premise and a hypothesis.");
            }
            else if (text && pair)
            {
                problems.Add("Give either a text template or a premise and a hypothesis, not both.");
            }
            else if (pair && (string.IsNullOrEmpty(c.Premise) || string.IsNullOrEmpty(c.Hypothesis)))
            {
                problems.Add("A premise needs a hypothesis, and a hypothesis a premise.");
            }
            ColumnTemplate(c.Text, "classifier's text");
            ColumnTemplate(c.Premise, "classifier's premise");
            ColumnTemplate(c.Hypothesis, "classifier's hypothesis");
        }
        if (none)
        {
        }
        else if (c.Batch is < 1 or > 1024)
        {
            problems.Add($"Rows a request (batch) must be between 1 and 1024 (it is {c.Batch}).");
        }
        if (!none && c.Concurrency is < 1 or > 64)
        {
            problems.Add($"Requests in flight (concurrency) must be between 1 and 64 (it is {c.Concurrency}).");
        }
        if (!none && !(c.TimeoutSeconds > 0))
        {
            problems.Add("The request timeout must be more than 0 seconds.");
        }
        if (!none && c.Retries is < 0 or > 20)
        {
            problems.Add($"Retries must be between 0 and 20 (it is {c.Retries}).");
        }

        // outputs
        string outputList = Outputs.Count == 0 ? "there are none" : string.Join(", ", Outputs.Keys);
        var setNames = Before.Concat(Rules).Select(r => r.Then).Append(Otherwise)
            .SelectMany(o => o.Set?.Keys ?? Enumerable.Empty<string>()).ToHashSet(StringComparer.Ordinal);
        foreach (var (name, spec) in Outputs)
        {
            if (!IsOutputName(name))
            {
                problems.Add($"The output name \"{name}\" cannot be used: it must be a plain folder name, and not \"{FailedOutput}\", which holds the rows the classifier could not decide.");
            }
            if (spec.Format is not ("jsonl" or "csv"))
            {
                problems.Add($"The output \"{name}\" has the format \"{spec.Format}\"; it must be jsonl or csv.");
            }
            if (spec.Record is { Count: 0 })
            {
                problems.Add($"The output \"{name}\" has an empty record: give its fields, or leave the record out to write every column.");
            }
            if (spec.Train && !(spec.Record is { } r && (r.ContainsKey("text") || (r.ContainsKey("prompt") && r.ContainsKey("completion")))))
            {
                problems.Add($"The output \"{name}\" is marked for training, so its record must give text, or prompt and completion.");
            }
            foreach (var (field, template) in spec.Record ?? new OrderedDictionary<string, string>())
            {
                RecordTemplate(template, $"output \"{name}\"'s field {field}", known, columnList,
                    Dedupe?.Output == name ? setNames.Concat(DedupeSpec.RecordFields).ToHashSet(StringComparer.Ordinal) : setNames,
                    decisions, questions, problems, none);
            }
            ValidateShares(name, spec, known, columnList, problems);
        }

        // rules
        void CheckRules(List<RuleSpec> rules, bool before)
        {
            for (int i = 0; i < rules.Count; i++)
            {
                var rule = rules[i];
                string label = RuleLabel(rule, i, before);
                foreach (var cond in rule.When?.Conditions ?? [])
                {
                    CheckCondition(cond, label, before, decisions, questions, known, columnList, problems, none);
                }
                CheckOutcome(rule.Then, label, before, known, columnList, setNames, decisions, questions, Outputs, outputList, problems, none);
            }
        }
        CheckRules(Before, before: true);
        CheckRules(Rules, before: false);
        CheckOutcome(Otherwise, "Otherwise", false, known, columnList, setNames, decisions, questions, Outputs, outputList, problems, none);
        ValidateDedupe(known, columnList, outputList, problems);

        if (Block.Rows < 1)
        {
            problems.Add("A block must hold at least one row.");
        }
        if (!(Block.Megabytes > 0))
        {
            problems.Add("A block's size in megabytes must be more than 0.");
        }
        return problems;
    }

    /// <summary>True when the name can be an output's folder.</summary>
    public static bool IsOutputName(string name) =>
        name.Length > 0 && name.Trim() == name && name != "." && name != ".." &&
        !string.Equals(name, FailedOutput, StringComparison.OrdinalIgnoreCase) &&
        name.IndexOfAny(Path.GetInvalidFileNameChars()) < 0 && name.IndexOfAny(['/', '\\', ':', '*', '?', '"', '<', '>', '|']) < 0;

    /// <summary>How a rule is named in a message: <c>The rule "refusal"</c>, or <c>Rule 3</c> when it has no name.</summary>
    internal static string RuleLabel(RuleSpec rule, int index, bool before) =>
        !string.IsNullOrWhiteSpace(rule.Name)
            ? $"The {(before ? "before-rule" : "rule")} \"{rule.Name}\""
            : $"{(before ? "Before-rule" : "Rule")} {index + 1}";

    private static void CheckQuestion(string id, JsonNode? node, List<string> problems)
    {
        if (node is not JsonObject q)
        {
            problems.Add($"The question \"{id}\" must be an object with a type and instructions.");
            return;
        }
        string? type = q["type"] is JsonValue tv && tv.TryGetValue(out string? t) ? t : null;
        if (type is null || !QuestionTypes.Contains(type))
        {
            problems.Add($"The question \"{id}\" has the type \"{type}\"; it must be choice, noul or score.");
            return;
        }
        if (q["instructions"] is null)
        {
            problems.Add($"The question \"{id}\" needs instructions.");
        }
        if (type == "choice" && q["criteria"] is not JsonObject { Count: > 0 })
        {
            problems.Add($"The question \"{id}\" is a choice and needs its options in criteria (an object of option: description).");
        }
        if (type == "score" && q["criteria"] is not JsonArray { Count: > 0 })
        {
            problems.Add($"The question \"{id}\" is a score and needs its levels in criteria (a list).");
        }
    }

    private static void CheckCondition(Condition cond, string rule, bool before, bool decisions, List<string> questions,
        HashSet<string>? known, string columnList, List<string> problems, bool none = false)
    {
        string field = cond.Field?.Trim() ?? "";
        if (field.Length == 0)
        {
            problems.Add($"{rule} has a condition with no field.");
            return;
        }
        if (RuleEngine.IsDecisionField(field))
        {
            if (before)
            {
                problems.Add($"{rule} tests {field}, but before-rules run before the classifier is asked, so they can test columns only.");
            }
            else if (none)
            {
                problems.Add($"{rule} tests {field}, but no classifier is asked (its kind is none), so the rules can test columns only.");
            }
            else if (field.StartsWith("score:", StringComparison.Ordinal) && decisions)
            {
                problems.Add($"{rule} tests {field}, but a decision model gives answers, not scores (use answer:<question>).");
            }
            else if (field.StartsWith("answer:", StringComparison.Ordinal))
            {
                string q = field["answer:".Length..];
                if (!decisions)
                {
                    problems.Add($"{rule} tests {field}, but a classifier gives scores, not answers (use label or score:<label>).");
                }
                else if (!questions.Contains(q))
                {
                    problems.Add($"{rule} tests {field}, which is not one of the questions ({string.Join(", ", questions)}).");
                }
            }
        }
        else if (RuleEngine.MeasureOf(field) is { } measure && measure.Column.Length == 0)
        {
            problems.Add($"{rule} tests {field} with no column: write {measure.Kind}:<column>, such as {measure.Kind}:answer.");
        }
        else if (known is not null && !known.Contains(RuleEngine.ColumnOf(field)))
        {
            problems.Add($"{rule} tests the column {RuleEngine.ColumnOf(field)}, which is not a column of the data (the columns are {columnList}).");
        }

        string op = cond.Op ?? "";
        if (!Condition.Operators.Contains(op))
        {
            problems.Add($"{rule} uses the operator \"{op}\" on {field}; it must be one of {string.Join(", ", Condition.Operators)}.");
            return;
        }
        if (RuleEngine.MeasureOf(field) is { } counted && op is not ("equals" or "not-equals" or "in" or ">" or ">=" or "<" or "<="))
        {
            problems.Add($"{rule} tests {field} with {op}, but {field} is a number (the {MeasureWords(counted.Kind)} in {counted.Column}): use equals, not-equals, in, >, >=, < or <=.");
            return;
        }
        if (op is "empty" or "not-empty")
        {
            return;
        }
        if (cond.Value is null)
        {
            problems.Add($"{rule}'s condition {field} {op} needs a value.");
            return;
        }
        switch (op)
        {
            case "in" when cond.Value is not JsonArray:
                problems.Add($"{rule}'s condition {field} in needs a list of values.");
                break;
            case "in":
                break;
            case ">" or ">=" or "<" or "<=" when RuleEngine.Number(cond.Value) is null:
                problems.Add($"{rule}'s condition {field} {op} needs a number (it is {cond.Value.ToJsonString()}).");
                break;
            case "matches" or "not-matches":
                try
                {
                    _ = new Regex(RuleEngine.Text(cond.Value) ?? "", RegexOptions.CultureInvariant);
                }
                catch (ArgumentException e)
                {
                    problems.Add($"{rule}'s pattern for {field} is not a valid regular expression: {e.Message}");
                }
                break;
            default:
                if (cond.Value is JsonArray or JsonObject)
                {
                    problems.Add($"{rule}'s condition {field} {op} needs one value, not a list.");
                }
                break;
        }
    }

    private static void CheckOutcome(RuleOutcome then, string rule, bool before, HashSet<string>? known, string columnList,
        HashSet<string> setNames, bool decisions, List<string> questions, OrderedDictionary<string, OutputSpec> outputs, string outputList, List<string> problems,
        bool none = false)
    {
        if (then.Output is { } output && !string.IsNullOrEmpty(output) && !outputs.ContainsKey(output))
        {
            problems.Add($"{rule} sends rows to the output \"{output}\", which is not one of the outputs ({outputList}).");
        }
        foreach (var (column, template) in then.Set ?? new OrderedDictionary<string, string>())
        {
            string where = $"value {rule.ToLowerInvariant()} sets for {column}";
            if (before)
            {
                // Before-rules know no decision: their templates take columns only.
                if (!Template.TryParse(template, out var t, out string? error))
                {
                    problems.Add($"The {where} is not a valid template: {error}.");
                    continue;
                }
                foreach (var f in t!.Fields)
                {
                    if (RuleEngine.IsDecisionField(f))
                    {
                        problems.Add($"The {where} uses {{{f}}}, but before-rules run before the classifier is asked.");
                    }
                    else if (known is not null && !known.Contains(RuleEngine.ColumnOf(f)))
                    {
                        problems.Add($"The {where} uses {{{f}}}, which is not a column of the data (the columns are {columnList}).");
                    }
                }
            }
            else
            {
                RecordTemplate(template, where, known, columnList, null, decisions, questions, problems, none);
            }
        }
    }

    private static void RecordTemplate(string template, string where, HashSet<string>? known, string columnList,
        HashSet<string>? setNames, bool decisions, List<string> questions, List<string> problems, bool none = false)
    {
        if (!Template.TryParse(template, out var t, out string? error))
        {
            problems.Add($"The {where} is not a valid template: {error}.");
            return;
        }
        foreach (var f in t!.Fields)
        {
            if (RuleEngine.IsDecisionField(f))
            {
                if (none)
                {
                    problems.Add($"The {where} uses {{{f}}}, but no classifier is asked (its kind is none), so there is no decision to write.");
                }
                else if (f.StartsWith("score:", StringComparison.Ordinal) && decisions)
                {
                    problems.Add($"The {where} uses {{{f}}}, but a decision model gives answers, not scores.");
                }
                else if (f.StartsWith("answer:", StringComparison.Ordinal) && (!decisions || !questions.Contains(f["answer:".Length..])))
                {
                    problems.Add(decisions
                        ? $"The {where} uses {{{f}}}, which is not one of the questions ({string.Join(", ", questions)})."
                        : $"The {where} uses {{{f}}}, but a classifier gives scores, not answers.");
                }
                continue;
            }
            string column = RuleEngine.ColumnOf(f);
            if (known is not null && !known.Contains(column) && !(setNames?.Contains(column) ?? false))
            {
                problems.Add($"The {where} uses {{{f}}}, which is not a column of the data (the columns are {columnList}) or one a rule sets.");
            }
        }
    }

    /// <summary>The problems of an output's <c>sample</c>, <c>limit</c> and <c>heldOut</c>, each a sentence.</summary>
    private void ValidateShares(string name, OutputSpec spec, HashSet<string>? known, string columnList, List<string> problems)
    {
        if (spec.Sample is { } sample && !(sample > 0 && sample <= 1))
        {
            problems.Add($"The output \"{name}\" keeps a share of {Invariant(sample)} of its rows (sample); it must be more than 0 and at most 1 (0.1 keeps one row in ten).");
        }
        if (spec.Limit is { } limit && limit < 1)
        {
            problems.Add($"The output \"{name}\" has a limit of {limit} rows; it must be at least 1 (leave it out for no limit).");
        }
        if (spec.HeldOut is not { } held)
        {
            return;
        }
        if (!(held.Share > 0 && held.Share < 1))
        {
            problems.Add($"The output \"{name}\" holds out a share of {Invariant(held.Share)} of its rows; it must be more than 0 and less than 1 (0.02 holds out one row in fifty).");
        }
        string twin = OutputSpec.HeldOutName(name);
        if (Outputs.Keys.Any(k => string.Equals(k, twin, StringComparison.OrdinalIgnoreCase)))
        {
            problems.Add($"The output \"{name}\" holds rows out into \"{twin}\", which is also the name of another output: rename one of them.");
        }
        foreach (var column in held.By)
        {
            if (string.IsNullOrWhiteSpace(column))
            {
                problems.Add($"A column that decides which rows of the output \"{name}\" are held out has no name.");
            }
            else if (RuleEngine.IsDecisionField(column))
            {
                problems.Add($"The rows of the output \"{name}\" are held out by {column}, but the split is by columns of the data only.");
            }
            else if (known is not null && !known.Contains(RuleEngine.ColumnName(column)))
            {
                problems.Add($"The rows of the output \"{name}\" are held out by the column {column}, which is not a column of the data (the columns are {columnList}).");
            }
        }
    }

    private static string MeasureWords(string kind) => kind switch
    {
        "chars" => "number of characters",
        "words" => "number of words",
        _ => "number of lines",
    };

    internal static string Invariant(double d) => d.ToString("R", CultureInfo.InvariantCulture);

    internal static JsonValueKind KindOf(JsonNode? n) => n?.GetValueKind() ?? JsonValueKind.Null;
}
