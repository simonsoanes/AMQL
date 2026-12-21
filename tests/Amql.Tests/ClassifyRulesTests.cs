using System.Text.Json.Nodes;
using Amql.Classify;

namespace Amql.Tests;

/// <summary>The rules file: reading, writing, checking, templates and the rule engine (docs/classify.md, "Rules file").</summary>
public sealed class ClassifyRulesTests
{
    /// <summary>The example of docs/classify.md.</summary>
    internal const string Example = """
        {
          "version": 1,
          "name": "refusals",
          "input": { "format": "auto", "delimiter": null, "header": null, "recordPath": null,
                     "columns": ["question", "answer"] },
          "classifier": {
            "kind": "classify",
            "server": "http://10.0.0.2:8000",
            "model": "jev-1",
            "text": "{question}\n{answer}",
            "premise": null, "hypothesis": null,
            "state": null, "questions": null, "answer": null,
            "batch": 32, "concurrency": 4, "timeoutSeconds": 120, "retries": 5
          },
          "before": [
            { "name": "empty answers", "when": { "all": [ { "field": "answer", "op": "empty" } ] }, "then": { "output": null } }
          ],
          "rules": [
            { "name": "refusal", "when": { "all": [ { "field": "label", "op": "equals", "value": "refusal" },
                                                    { "field": "confidence", "op": ">=", "value": 0.8 } ] },
              "then": { "output": "refusals", "set": { "kind": "refusal" } } }
          ],
          "otherwise": { "output": "unsorted" },
          "outputs": {
            "refusals": { "format": "jsonl", "record": { "prompt": "{question}", "completion": "{answer}" }, "train": true },
            "unsorted": { "format": "csv", "record": null }
          },
          "block": { "rows": 100000, "megabytes": 256 }
        }
        """;

    [Fact]
    public void Example_LoadsAndIsValid()
    {
        var r = ClassifyRules.Parse(Example);
        Assert.Equal("refusals", r.Name);
        Assert.Equal("{question}\n{answer}", r.Classifier.Text);
        Assert.Equal(["empty answers"], r.Before.Select(b => b.Name));
        Assert.Equal(2, r.Rules[0].When!.Conditions.Count);
        Assert.Equal(["refusals", "unsorted"], r.Outputs.Keys);
        Assert.True(r.Outputs["refusals"].Train);
        Assert.Null(r.Outputs["unsorted"].Record);
        Assert.Equal("unsorted", r.Otherwise.Output);
        Assert.Empty(r.Validate());
    }

    [Fact]
    public void SaveAndLoad_RoundTrip_InAStableOrder()
    {
        using var dir = new TempDir();
        var r = ClassifyRules.Parse(Example);
        r.Classifier.Kind = "decisions";
        r.Classifier.Text = null;
        r.Classifier.StateColumns = ["question", "answer"];
        r.Classifier.Questions = JsonNode.Parse("""{"ok":{"type":"noul","instructions":"Is it a refusal?"}}""")!.AsObject();
        r.Rules[0].When!.Conditions.Add(new Condition { Field = "answer:ok", Op = "in", Value = new JsonArray("true", "yes") });
        r.Input.Delimiter = "\t";
        string path = Path.Combine(dir.Path, "r" + ClassifyRules.Extension);
        r.Save(path);
        string first = File.ReadAllText(path);
        var back = ClassifyRules.Load(path);
        back.Save(path);
        Assert.Equal(first, File.ReadAllText(path));
        Assert.Equal(r.Hash(), back.Hash());
        Assert.Equal('\t', back.Input.DelimiterChar);
        Assert.Equal(["question", "answer"], back.Classifier.StateColumns!);
        Assert.Contains("\"version\": 1", first);
        Assert.True(first.IndexOf("\"input\"", StringComparison.Ordinal) < first.IndexOf("\"classifier\"", StringComparison.Ordinal));
        Assert.True(first.IndexOf("\"outputs\"", StringComparison.Ordinal) < first.IndexOf("\"block\"", StringComparison.Ordinal));
        Assert.Contains("{question}", first);       // templates are written as they are, not escaped
    }

    [Fact]
    public void Hash_IgnoresHowARunGoes_NotWhatItWrites()
    {
        var a = ClassifyRules.Parse(Example);
        var b = a.Clone();
        b.Name = "other";
        b.Classifier.Server = "http://elsewhere:1";
        b.Classifier.Batch = 8;
        b.Classifier.Concurrency = 16;
        b.Classifier.Retries = 1;
        b.Classifier.TimeoutSeconds = 5;
        b.Block.Rows = 10;
        Assert.Equal(a.Hash(), b.Hash());
        b.Rules[0].When!.Conditions[1].Value = 0.9;
        Assert.NotEqual(a.Hash(), b.Hash());
        var c = a.Clone();
        c.Classifier.Model = "jev-2";
        Assert.NotEqual(a.Hash(), c.Hash());
    }

    [Fact]
    public void Load_SaysWhatIsWrong()
    {
        Assert.Contains("not valid JSON", Assert.Throws<ClassifyRulesException>(() => ClassifyRules.Parse("{")).Message);
        Assert.Contains("classifier.batch must be a whole number",
            Assert.Throws<ClassifyRulesException>(() => ClassifyRules.Parse("""{"classifier":{"batch":1.5}}""")).Message);
        Assert.Contains("rules[1].when", Assert.Throws<ClassifyRulesException>(() => ClassifyRules.Parse("""{"rules":[{"when":[1]}]}""")).Message);
        Assert.Contains("outputs.x.record.a must be a template",
            Assert.Throws<ClassifyRulesException>(() => ClassifyRules.Parse("""{"outputs":{"x":{"record":{"a":1}}}}""")).Message);
    }

    public static TheoryData<string, string> Problems => new()
    {
        { """r.Version = 2;""", "version 2" },
        { """r.Input.Format = "xml";""", "input format must be" },
        { """r.Input.Delimiter = ";;";""", "delimiter must be one character" },
        { """r.Classifier.Kind = "guess";""", "classifier kind must be classify, decisions or none" },
        { """r.Classifier.Server = "";""", "Choose the server" },
        { """r.Classifier.Server = "ftp://x";""", "is not an http:// or https:// address" },
        { """r.Classifier.Text = null;""", "Give the classifier's input" },
        { """r.Classifier.Premise = "{question}";""", "not both" },
        { """r.Classifier.Text = null; r.Classifier.Premise = "{question}";""", "A premise needs a hypothesis" },
        { """r.Classifier.Text = "{nope}";""", "classifier's text uses {nope}, which is not a column" },
        { """r.Classifier.Text = "{question";""", "classifier's text is not a valid template" },
        { """decisions; r.Classifier.State = null;""", "Give the decision model's state" },
        { """decisions; r.Classifier.StateColumns = [];""", "list of columns is empty" },
        { """decisions; r.Classifier.StateColumns = ["zz"];""", "decision state uses the column zz" },
        { """decisions; r.Classifier.Questions = null;""", "Give the decision model's questions" },
        { """decisions; r.Classifier.Questions!["bad"] = 1;""", "The question \"bad\" must be an object" },
        { """decisions; r.Classifier.Questions!["bad"] = new JsonObject { ["type"] = "guess", ["instructions"] = "x" };""", "it must be choice, noul or score" },
        { """decisions; r.Classifier.Questions!["bad"] = new JsonObject { ["type"] = "noul" };""", "needs instructions" },
        { """decisions; r.Classifier.Questions!["bad"] = new JsonObject { ["type"] = "choice", ["instructions"] = "x" };""", "needs its options in criteria" },
        { """decisions; r.Classifier.Questions!["bad"] = new JsonObject { ["type"] = "score", ["instructions"] = "x" };""", "needs its levels in criteria" },
        { """decisions; r.Classifier.Questions!["two"] = new JsonObject { ["type"] = "noul", ["instructions"] = "x" }; r.Classifier.Answer = null;""", "Say which question's answer" },
        { """decisions; r.Classifier.Answer = "other";""", "The answer \"other\" is not one of the questions" },
        { """r.Classifier.Batch = 0;""", "between 1 and 1024" },
        { """r.Classifier.Concurrency = 100;""", "between 1 and 64" },
        { """r.Classifier.TimeoutSeconds = 0;""", "timeout must be more than 0" },
        { """r.Classifier.Retries = -1;""", "Retries must be between 0 and 20" },
        { """r.Outputs["failed"] = new OutputSpec();""", "cannot be used" },
        { """r.Outputs["a/b"] = new OutputSpec();""", "cannot be used" },
        { """r.Outputs["unsorted"].Format = "xml";""", "must be jsonl or csv" },
        { """r.Outputs["unsorted"].Record = new();""", "has an empty record" },
        { """r.Outputs["refusals"].Record!.Remove("completion");""", "marked for training, so its record must give text" },
        { """r.Outputs["refusals"].Record!["x"] = "{missing}";""", "uses {missing}, which is not a column of the data" },
        { """r.Outputs["refusals"].Record!["x"] = "{answer:q}";""", "a classifier gives scores, not answers" },
        { """r.Rules[0].When!.Conditions.Add(new Condition { Field = "", Op = "equals", Value = "x" });""", "has a condition with no field" },
        { """r.Before[0].When!.Conditions.Add(new Condition { Field = "label", Op = "equals", Value = "x" });""", "before-rules run before the classifier is asked, so they can test columns only" },
        { """decisions; r.Rules[0].When!.Conditions.Add(new Condition { Field = "score:a", Op = ">", Value = 1 });""", "a decision model gives answers, not scores" },
        { """r.Rules[0].When!.Conditions.Add(new Condition { Field = "answer:q", Op = "equals", Value = "x" });""", "a classifier gives scores, not answers" },
        { """decisions; r.Rules[0].When!.Conditions.Add(new Condition { Field = "answer:zz", Op = "equals", Value = "x" });""", "answer:zz, which is not one of the questions" },
        { """r.Rules[0].When!.Conditions.Add(new Condition { Field = "nope", Op = "equals", Value = "x" });""", "tests the column nope, which is not a column" },
        { """r.Rules[0].When!.Conditions.Add(new Condition { Field = "answer", Op = "like", Value = "x" });""", "uses the operator \"like\"" },
        { """r.Rules[0].When!.Conditions.Add(new Condition { Field = "answer", Op = "contains" });""", "needs a value" },
        { """r.Rules[0].When!.Conditions.Add(new Condition { Field = "answer", Op = "in", Value = "x" });""", "needs a list of values" },
        { """r.Rules[0].When!.Conditions.Add(new Condition { Field = "confidence", Op = "<", Value = "high" });""", "needs a number" },
        { """r.Rules[0].When!.Conditions.Add(new Condition { Field = "answer", Op = "matches", Value = "([a-" });""", "not a valid regular expression" },
        { """r.Rules[0].When!.Conditions.Add(new Condition { Field = "answer", Op = "equals", Value = new JsonArray(1) });""", "needs one value, not a list" },
        { """r.Rules[0].Then.Output = "elsewhere";""", "sends rows to the output \"elsewhere\", which is not one of the outputs" },
        { """r.Otherwise.Output = "elsewhere";""", "Otherwise sends rows to the output \"elsewhere\"" },
        { """r.Before[0].Then.Set = new() { ["x"] = "{label}" };""", "but before-rules run before the classifier is asked" },
        { """r.Before[0].Then.Set = new() { ["x"] = "{gone}" };""", "uses {gone}, which is not a column of the data" },
        { """r.Rules[0].Then.Set!["x"] = "}";""", "is not a valid template" },
        { """r.Block.Rows = 0;""", "at least one row" },
        { """r.Block.Megabytes = 0;""", "megabytes must be more than 0" },
    };

    /// <summary>Each mutation of the example is reported with words that say what to fix.</summary>
    [Theory]
    [MemberData(nameof(Problems))]
    public void Validate_ReportsEachProblem(string change, string expected)
    {
        var r = ClassifyRules.Parse(Example);
        Mutate(r, change);
        var problems = r.Validate();
        Assert.True(problems.Any(p => p.Contains(expected, StringComparison.Ordinal)),
            $"expected a problem containing \"{expected}\" after {change}; got:\n" + string.Join("\n", problems));
    }

    // ── dedupe ──────────────────────────────────────────────────────────────

    private const string DedupeBlock = """
        "dedupe": {
          "fields": ["question", "answer"],
          "normalise": { "case": true, "whitespace": true, "punctuation": true, "unicode": true },
          "exact": true,
          "fuzzy": { "enabled": true, "threshold": 0.85, "shingle": "chars", "size": 5 },
          "output": "unsorted",
          "memoryMegabytes": 256
        },
        """;

    internal static ClassifyRules WithDedupe() => ClassifyRules.Parse(Example.Replace("\"block\":", DedupeBlock + "\"block\":", StringComparison.Ordinal));

    [Fact]
    public void Dedupe_RoundTrips_AndRulesWithoutItAreWrittenAsBefore()
    {
        using var dir = new TempDir();
        var r = WithDedupe();
        var d = r.Dedupe!;
        Assert.Equal(["question", "answer"], d.Fields);
        Assert.True(d.Normalise.Punctuation);
        Assert.Equal((true, 0.85, "chars", 5), (d.Fuzzy.Enabled, d.Fuzzy.Threshold, d.Fuzzy.Shingle, d.Fuzzy.Size));
        Assert.Equal(("unsorted", 256L, "exact+fuzzy"), (d.Output, d.MemoryMegabytes, d.Kind));
        Assert.Empty(r.Validate(["question", "answer"]));

        string path = Path.Combine(dir.Path, "d" + ClassifyRules.Extension);
        r.Save(path);
        string first = File.ReadAllText(path);
        var back = ClassifyRules.Load(path);
        back.Save(path);
        Assert.Equal(first, File.ReadAllText(path));
        Assert.True(first.IndexOf("\"dedupe\"", StringComparison.Ordinal) < first.IndexOf("\"block\"", StringComparison.Ordinal));
        Assert.Equal(r.Hash(), back.Hash());
        Assert.Equal(r.Hash(), r.Clone().Hash());

        // Short forms: a template instead of fields, and fuzzy as true.
        var t = ClassifyRules.Parse("""{"dedupe":{"fields":"{question} {answer}","fuzzy":true}}""").Dedupe!;
        Assert.Equal("{question} {answer}", t.Template);
        Assert.Empty(t.Fields);
        Assert.True(t.Fuzzy.Enabled);
        Assert.Equal(0.9, t.Fuzzy.Threshold);
        Assert.Contains("must be", Assert.Throws<ClassifyRulesException>(() => ClassifyRules.Parse("""{"dedupe":{"exact":"yes"}}""")).Message);

        // Rules that do not look for duplicates have no dedupe block, so their text and hash are what they were.
        var plain = ClassifyRules.Parse(Example);
        Assert.Null(plain.Dedupe);
        Assert.DoesNotContain("dedupe", plain.ToJson().ToJsonString());
        Assert.Equal(ClassifyRules.Parse(plain.ToJson().ToJsonString()).Hash(), plain.Hash());
    }

    [Fact]
    public void Dedupe_IsPartOfTheHash_ButItsMemoryIsNot()
    {
        var a = WithDedupe();
        var b = a.Clone();
        b.Dedupe!.MemoryMegabytes = 4096;
        Assert.Equal(a.Hash(), b.Hash());
        Assert.NotEqual(a.Hash(), ClassifyRules.Parse(Example).Hash());
        foreach (Action<DedupeSpec> change in new Action<DedupeSpec>[]
        {
            d => d.Fields = ["answer"],
            d => d.Normalise.Case = false,
            d => d.Exact = false,
            d => d.Fuzzy.Enabled = false,
            d => d.Fuzzy.Threshold = 0.9,
            d => d.Fuzzy.Size = 4,
            d => d.Output = null,
        })
        {
            var c = a.Clone();
            change(c.Dedupe!);
            Assert.NotEqual(a.Hash(), c.Hash());
        }
    }

    public static TheoryData<string, string> DedupeProblems => new()
    {
        { "neither", "neither exact nor fuzzy matching on" },
        { "both forms", "a list of columns or on a template, not both" },
        { "bad template", "is not a valid template" },
        { "label in template", "so it can use columns only" },
        { "unknown in template", "uses {zz}, which is not a column of the data (the columns are answer, question)" },
        { "empty column", "A column compared for duplicates has no name" },
        { "unknown column", "Duplicates are compared on the column zz, which is not a column of the data (the columns are answer, question)" },
        { "threshold", "The fuzzy threshold must be between 0.5 and 1 (it is 0.3)" },
        { "shingle", "Fuzzy shingles must be words or chars (it is \"lines\")" },
        { "size", "A fuzzy shingle must be 1 to 16 characters long (it is 0)" },
        { "no output", "Duplicates are sent to the output \"elsewhere\", which is not one of the outputs" },
        { "train output", "which is marked for training" },
        { "dedupe output", "No output may be called \"dedupe\"" },
        { "memory", "between 1 and 1,048,576 megabytes (it is 0)" },
        { "record field", "uses {duplicateOf}, which is not a column of the data" },
    };

    [Theory]
    [MemberData(nameof(DedupeProblems))]
    public void Dedupe_ValidateReportsEachProblem(string change, string expected)
    {
        var r = WithDedupe();
        var d = r.Dedupe!;
        switch (change)
        {
            case "neither": d.Exact = false; d.Fuzzy.Enabled = false; break;
            case "both forms": d.Template = "{question}"; break;
            case "bad template": d.Fields = []; d.Template = "{question"; break;
            case "label in template": d.Fields = []; d.Template = "{label}"; break;
            case "unknown in template": d.Fields = []; d.Template = "{zz}"; break;
            case "empty column": d.Fields = ["question", ""]; break;
            case "unknown column": d.Fields = ["zz"]; break;
            case "threshold": d.Fuzzy.Threshold = 0.3; break;
            case "shingle": d.Fuzzy.Shingle = "lines"; break;
            case "size": d.Fuzzy.Size = 0; break;
            case "no output": d.Output = "elsewhere"; break;
            case "train output": d.Output = "refusals"; break;
            case "dedupe output": r.Outputs["dedupe"] = new OutputSpec(); break;
            case "memory": d.MemoryMegabytes = 0; break;
            case "record field": d.Output = null; r.Outputs["unsorted"].Record = new() { ["of"] = "{duplicateOf}" }; break;
        }
        var problems = r.Validate(["question", "answer"]);
        Assert.True(problems.Any(p => p.Contains(expected, StringComparison.Ordinal)),
            $"expected a problem containing \"{expected}\" after {change}; got:\n" + string.Join("\n", problems));
    }

    [Fact]
    public void Dedupe_OutputsRecordMayUseTheDuplicateFields()
    {
        var r = WithDedupe();
        r.Outputs["unsorted"].Record = new() { ["q"] = "{question}", ["of"] = "{duplicateOf}", ["kind"] = "{duplicateKind}", ["sim"] = "{similarity}" };
        r.Otherwise.Output = null;
        Assert.Empty(r.Validate(["question", "answer"]));
    }

    /// <summary>The mutations above, applied by hand (one switch arm each, keyed by the text).</summary>
    private static void Mutate(ClassifyRules r, string change)
    {
        if (change.StartsWith("decisions; ", StringComparison.Ordinal))
        {
            r.Classifier.Kind = "decisions";
            r.Classifier.Text = null;
            r.Classifier.State = "{question}";
            r.Classifier.Questions = new JsonObject { ["q"] = new JsonObject { ["type"] = "noul", ["instructions"] = "Is it a refusal?" } };
            r.Classifier.Answer = "q";
            change = change["decisions; ".Length..];
        }
        var c = r.Classifier;
        switch (change)
        {
            case "r.Version = 2;": r.Version = 2; break;
            case """r.Input.Format = "xml";""": r.Input.Format = "xml"; break;
            case """r.Input.Delimiter = ";;";""": r.Input.Delimiter = ";;"; break;
            case """r.Classifier.Kind = "guess";""": c.Kind = "guess"; break;
            case """r.Classifier.Server = "";""": c.Server = ""; break;
            case """r.Classifier.Server = "ftp://x";""": c.Server = "ftp://x"; break;
            case "r.Classifier.Text = null;": c.Text = null; break;
            case """r.Classifier.Premise = "{question}";""": c.Premise = "{question}"; break;
            case """r.Classifier.Text = null; r.Classifier.Premise = "{question}";""": c.Text = null; c.Premise = "{question}"; break;
            case """r.Classifier.Text = "{nope}";""": c.Text = "{nope}"; break;
            case """r.Classifier.Text = "{question";""": c.Text = "{question"; break;
            case "r.Classifier.State = null;": c.State = null; break;
            case "r.Classifier.StateColumns = [];": c.StateColumns = []; break;
            case """r.Classifier.StateColumns = ["zz"];""": c.StateColumns = ["zz"]; break;
            case "r.Classifier.Questions = null;": c.Questions = null; break;
            case """r.Classifier.Questions!["bad"] = 1;""": c.Questions!["bad"] = 1; break;
            case """r.Classifier.Questions!["bad"] = new JsonObject { ["type"] = "guess", ["instructions"] = "x" };""":
                c.Questions!["bad"] = new JsonObject { ["type"] = "guess", ["instructions"] = "x" }; break;
            case """r.Classifier.Questions!["bad"] = new JsonObject { ["type"] = "noul" };""":
                c.Questions!["bad"] = new JsonObject { ["type"] = "noul" }; break;
            case """r.Classifier.Questions!["bad"] = new JsonObject { ["type"] = "choice", ["instructions"] = "x" };""":
                c.Questions!["bad"] = new JsonObject { ["type"] = "choice", ["instructions"] = "x" }; break;
            case """r.Classifier.Questions!["bad"] = new JsonObject { ["type"] = "score", ["instructions"] = "x" };""":
                c.Questions!["bad"] = new JsonObject { ["type"] = "score", ["instructions"] = "x" }; break;
            case """r.Classifier.Questions!["two"] = new JsonObject { ["type"] = "noul", ["instructions"] = "x" }; r.Classifier.Answer = null;""":
                c.Questions!["two"] = new JsonObject { ["type"] = "noul", ["instructions"] = "x" }; c.Answer = null; break;
            case """r.Classifier.Answer = "other";""": c.Answer = "other"; break;
            case "r.Classifier.Batch = 0;": c.Batch = 0; break;
            case "r.Classifier.Concurrency = 100;": c.Concurrency = 100; break;
            case "r.Classifier.TimeoutSeconds = 0;": c.TimeoutSeconds = 0; break;
            case "r.Classifier.Retries = -1;": c.Retries = -1; break;
            case """r.Outputs["failed"] = new OutputSpec();""": r.Outputs["failed"] = new OutputSpec(); break;
            case """r.Outputs["a/b"] = new OutputSpec();""": r.Outputs["a/b"] = new OutputSpec(); break;
            case """r.Outputs["unsorted"].Format = "xml";""": r.Outputs["unsorted"].Format = "xml"; break;
            case """r.Outputs["unsorted"].Record = new();""": r.Outputs["unsorted"].Record = new(); break;
            case """r.Outputs["refusals"].Record!.Remove("completion");""": r.Outputs["refusals"].Record!.Remove("completion"); break;
            case """r.Outputs["refusals"].Record!["x"] = "{missing}";""": r.Outputs["refusals"].Record!["x"] = "{missing}"; break;
            case """r.Outputs["refusals"].Record!["x"] = "{answer:q}";""": r.Outputs["refusals"].Record!["x"] = "{answer:q}"; break;
            case """r.Rules[0].Then.Output = "elsewhere";""": r.Rules[0].Then.Output = "elsewhere"; break;
            case """r.Otherwise.Output = "elsewhere";""": r.Otherwise.Output = "elsewhere"; break;
            case """r.Before[0].Then.Set = new() { ["x"] = "{label}" };""": r.Before[0].Then.Set = new() { ["x"] = "{label}" }; break;
            case """r.Before[0].Then.Set = new() { ["x"] = "{gone}" };""": r.Before[0].Then.Set = new() { ["x"] = "{gone}" }; break;
            case """r.Rules[0].Then.Set!["x"] = "}";""": r.Rules[0].Then.Set!["x"] = "}"; break;
            case "r.Block.Rows = 0;": r.Block.Rows = 0; break;
            case "r.Block.Megabytes = 0;": r.Block.Megabytes = 0; break;
            default:
                // A condition added to a rule: "r.<list>[0].When!.Conditions.Add(new Condition { Field = …, Op = …, Value = … });"
                var list = change.StartsWith("r.Before", StringComparison.Ordinal) ? r.Before : r.Rules;
                list[0].When!.Conditions.Add(ConditionOf(change));
                break;
        }
    }

    private static Condition ConditionOf(string change)
    {
        string Part(string name)
        {
            int i = change.IndexOf(name + " = ", StringComparison.Ordinal);
            if (i < 0)
            {
                return "";
            }
            i += name.Length + 3;
            int comma = name == "Value" ? -1 : change.IndexOf(',', i);
            int brace = change.IndexOf(" }", i, StringComparison.Ordinal);
            int end = comma >= 0 && comma < brace ? comma : brace;
            return change[i..end].Trim();
        }
        string field = Part("Field").Trim('"');
        string op = Part("Op").Trim('"');
        string value = Part("Value");
        JsonNode? v = value switch
        {
            "" => null,
            "new JsonArray(1)" => new JsonArray(1),
            _ when value.StartsWith('"') => JsonValue.Create(value.Trim('"')),
            _ => JsonValue.Create(double.Parse(value, System.Globalization.CultureInfo.InvariantCulture)),
        };
        return new Condition { Field = field, Op = op, Value = v };
    }

    [Fact]
    public void Templates_FieldsAndEscapedBraces()
    {
        var t = Template.Parse("{{literal}} {a} and { b }}}");
        Assert.Equal(["a", "b"], t.Fields);
        Assert.Equal("{literal} 1 and 2}", t.Render(f => f == "a" ? "1" : f == "b" ? "2" : null));
        Assert.Equal("x  y", Template.Parse("x {gone} y").Render(_ => null));
        Assert.False(Template.TryParse("a } b", out _, out string? e1));
        Assert.Contains("closes nothing", e1);
        Assert.False(Template.TryParse("{a", out _, out string? e2));
        Assert.Contains("is not closed", e2);
        Assert.False(Template.TryParse("{}", out _, out string? e3));
        Assert.Contains("name no column", e3);
        Assert.False(Template.TryParse("{a{b}", out _, out _));
    }

    private static RuleEngine EngineFor(string field, string op, JsonNode? value)
    {
        var r = new ClassifyRules
        {
            Classifier = new ClassifierSpec { Server = "http://x", Text = "{t}" },
            Rules = [new RuleSpec { Name = "hit", When = new ConditionGroup { Conditions = [new Condition { Field = field, Op = op, Value = value }] }, Then = new RuleOutcome { Output = "yes" } }],
            Otherwise = new RuleOutcome { Output = null },
            Outputs = new() { ["yes"] = new OutputSpec() },
        };
        return new RuleEngine(r);
    }

    private static readonly Decision Refusal = new()
    {
        Label = "Refusal",
        Confidence = 0.85,
        Scores = new Dictionary<string, double> { ["refusal"] = 0.85, ["answer"] = 0.15 },
    };

    public static TheoryData<string, string, string?, bool> Operators => new()
    {
        { "label", "equals", "\"refusal\"", true },            // case is ignored
        { "label", "equals", "\"answer\"", false },
        { "label", "not-equals", "\"answer\"", true },
        { "label", "in", "[\"x\", \"REFUSAL\"]", true },
        { "label", "in", "[\"x\", \"y\"]", false },
        { "t", "contains", "\"WORLD\"", true },
        { "t", "contains", "\"moon\"", false },
        { "t", "matches", "\"^hello\\\\s+w\"", true },
        { "t", "matches", "\"^world\"", false },
        { "blank", "empty", null, true },
        { "missing", "empty", null, true },
        { "t", "empty", null, false },
        { "t", "not-empty", null, true },
        { "blank", "not-empty", null, false },
        { "confidence", ">", "0.8", true },
        { "confidence", ">", "0.85", false },
        { "confidence", ">=", "0.85", true },
        { "confidence", "<", "0.9", true },
        { "confidence", "<=", "0.84", false },
        { "score:answer", "<", "0.2", true },
        { "n", ">", "\"9\"", true },                            // a number given as text
        { "n", "equals", "10.0", true },                       // numbers compare as numbers
        { "t", ">", "1", false },                              // not a number: false
        { "column:label", "equals", "\"own\"", true },         // the column, not the decision
    };

    [Theory]
    [MemberData(nameof(Operators))]
    public void Conditions_EveryOperator(string field, string op, string? value, bool expected)
    {
        var engine = EngineFor(field, op, value is null ? null : JsonNode.Parse(value));
        var row = new Row(["t", "blank", "n", "label"], ["hello world", "  ", "10", "own"]);
        var match = engine.Decide(row, Refusal);
        Assert.Equal(expected ? "yes" : null, match.Output);
        Assert.Equal(expected ? RuleStage.Rules : RuleStage.Otherwise, match.Stage);
    }

    [Fact]
    public void AnyAndAll_EmptyWhen_AndBeforeRules()
    {
        var r = ClassifyRules.Parse(Example);
        r.Rules.Insert(0, new RuleSpec
        {
            Name = "either",
            When = new ConditionGroup { Any = true, Conditions = [new Condition { Field = "question", Op = "contains", Value = "zzz" }, new Condition { Field = "answer", Op = "contains", Value = "yes" }] },
            Then = new RuleOutcome { Output = "unsorted", Set = new() { ["question"] = "Q: {question}", ["extra"] = "{label}/{confidence}" } },
        });
        var engine = new RuleEngine(r);

        var empty = engine.Before(new Row(["question", "answer"], ["q", " "]));
        Assert.NotNull(empty);
        Assert.Equal(RuleStage.Before, empty!.Stage);
        Assert.Null(empty.Output);
        Assert.Equal("empty answers", empty.RuleName);
        Assert.Null(engine.Before(new Row(["question", "answer"], ["q", "a"])));

        var either = engine.Decide(new Row(["question", "answer"], ["q", "oh yes"]), Refusal);
        Assert.Equal("either", either.RuleName);
        // Every column with the set values in place, the new one after them, then label and confidence.
        Assert.Equal(["question", "answer", "extra", "label", "confidence"], either.Record.Select(k => k.Key));
        Assert.Equal("Q: q", either.Record[0].Value);
        Assert.Equal("Refusal/0.85", either.Record[2].Value);

        var refusal = engine.Decide(new Row(["question", "answer"], ["why", "no"]), Refusal);
        Assert.Equal("refusal", refusal.RuleName);
        Assert.Equal(["prompt", "completion"], refusal.Record.Select(k => k.Key));
        Assert.Equal("why", refusal.Record[0].Value);
        Assert.True(engine.Trains(refusal.Output));

        var low = engine.Decide(new Row(["question", "answer"], ["why", "no"]), new Decision { Label = "refusal", Confidence = 0.5 });
        Assert.Equal(RuleStage.Otherwise, low.Stage);
        Assert.Equal("unsorted", low.Output);

        var failed = engine.Decide(new Row(["question", "answer"], ["why", "no"]), Decision.Fail("boom"));
        Assert.Equal(RuleStage.Failed, failed.Stage);
        Assert.Equal(ClassifyRules.FailedOutput, failed.Output);
        Assert.Equal("boom", failed.Record[^1].Value);

        var noWhen = EngineFor("t", "equals", "x");
        Assert.NotNull(noWhen);
    }
}
