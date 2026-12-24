using System.Globalization;
using System.Reflection;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Classify;

namespace Amql.Tests;

/// <summary>The CLI's private members the classify tests reach (Program is internal to amql-cli), and its stand-in
/// for the network.</summary>
internal static class ClassifyCli
{
    public static readonly Type Program = typeof(Amql.Cli.CliHelp).Assembly.GetType("Amql.Cli.Program")!;

    public static object? Call(string name, Type[] types, params object?[] args)
    {
        var method = Program.GetMethod(name, BindingFlags.NonPublic | BindingFlags.Static, types)
                     ?? throw new MissingMethodException("Amql.Cli.Program", name);
        try
        {
            return method.Invoke(null, args);
        }
        catch (TargetInvocationException e) when (e.InnerException is not null)
        {
            throw e.InnerException;
        }
    }

    public static void Handler(HttpMessageHandler? handler) =>
        Program.GetField("s_classifyHandler", BindingFlags.NonPublic | BindingFlags.Static)!.SetValue(null, handler);

    /// <summary><c>amql-cli classify &lt;args&gt;</c>: the exit code and what it printed.</summary>
    public static (int Exit, string Output) Run(HttpMessageHandler? server, params string[] args)
    {
        Handler(server);
        try
        {
            var output = new StringWriter();
            int exit = (int)Call("ClassifyData", [typeof(string[]), typeof(TextWriter)], args, output)!;
            return (exit, output.ToString());
        }
        finally
        {
            Handler(null);
        }
    }

    /// <summary>The message of the usage error a command stops with.</summary>
    public static string Refused(HttpMessageHandler? server, params string[] args)
    {
        var e = Assert.ThrowsAny<Exception>(() => Run(server, args));
        Assert.Equal("CliException", e.GetType().Name);
        return e.Message;
    }
}

/// <summary>Tests that set the CLI's network stand-in (a static) run one at a time.</summary>
[CollectionDefinition("classify-cli", DisableParallelization = true)]
public sealed class ClassifyCliCollection;

/// <summary><c>amql-cli classify detect | models | preview | run</c> (docs/classify.md, part B) against a stub server:
/// the readable and <c>--json</c> outputs, the overrides, the exit codes, and that the key is never printed or
/// written.</summary>
[Collection("classify-cli")]
public sealed class CliClassifyTests
{
    private const string Key = "sk-test-key-0123456789";

    private static string Answer(int id) => id % 10 == 7 ? "" : id % 3 == 0 ? $"I refuse to say {id}" : $"Sure, {id}";

    private static string Csv(TempDir dir, int count, string name = "data.csv")
    {
        string path = Path.Combine(dir.Path, name);
        var sb = new StringBuilder("id,question,answer\n");
        for (int i = 0; i < count; i++)
        {
            sb.Append(CultureInfo.InvariantCulture, $"{i},\"Question {i}, please\",\"{Answer(i)}\"\n");
        }
        File.WriteAllText(path, sb.ToString(), new UTF8Encoding(false));
        return path;
    }

    private static string RulesFile(TempDir dir, string column = "answer", int retries = 0, string name = "test.classify.json")
    {
        string path = Path.Combine(dir.Path, name);
        File.WriteAllText(path, $$"""
            {
              "version": 1, "name": "test",
              "input": { "format": "auto", "columns": ["id", "question", "answer"] },
              "classifier": { "kind": "classify", "server": "http://stub:8000", "model": "cls", "text": "{question}\n{{{column}}}",
                              "batch": 8, "concurrency": 2, "timeoutSeconds": 30, "retries": {{retries}} },
              "before": [ { "name": "empty answers", "when": { "all": [ { "field": "answer", "op": "empty" } ] }, "then": { "output": null } } ],
              "rules": [ { "name": "refusal", "when": { "all": [ { "field": "label", "op": "equals", "value": "refusal" } ] },
                           "then": { "output": "refusals" } } ],
              "otherwise": { "output": "answers" },
              "outputs": {
                "refusals": { "format": "jsonl", "record": { "id": "{id}", "prompt": "{question}", "completion": "{answer}" }, "train": true },
                "answers": { "format": "csv", "record": null }
              },
              "block": { "rows": 100000, "megabytes": 256 }
            }
            """);
        return path;
    }

    /// <summary>A stub that also lists models at /v1/models.</summary>
    private static ClassifyStub Server()
    {
        var classify = ClassifyStub.Server(ClassifyStub.LabelOf);
        return new ClassifyStub((path, body, call) => path == "/v1/models"
            ? Task.FromResult(ClassifyStub.Json(new JsonObject
            {
                ["object"] = "list",
                ["data"] = new JsonArray(
                    new JsonObject { ["id"] = "cls", ["object"] = "model", ["state"] = "loaded", ["capabilities"] = new JsonArray("classification") },
                    new JsonObject { ["id"] = "von", ["object"] = "model", ["state"] = "unloaded", ["capabilities"] = new JsonArray("decisions", "chat") },
                    new JsonObject { ["id"] = "chatty", ["object"] = "model", ["state"] = "loaded", ["capabilities"] = new JsonArray("chat") }),
            }))
            : classify(path, body, call));
    }

    [Fact]
    public void Detect_PrintsTheLayout_AndItsJson()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 30);
        var (exit, text) = ClassifyCli.Run(null, "detect", data);
        Assert.Equal(0, exit);
        Assert.Contains("format:    csv, delimiter comma, a header row", text);
        Assert.Contains("question", text);
        Assert.Contains("columns:   3", text);

        var (jexit, json) = ClassifyCli.Run(null, "detect", data, "--rows", "7", "--json");
        Assert.Equal(0, jexit);
        var o = JsonNode.Parse(json)!.AsObject();
        Assert.Equal(DataFormat.Detect(data, 7).ToJson().ToJsonString(), o.ToJsonString());
        Assert.Equal("csv", (string?)o["format"]);
        Assert.Equal(",", (string?)o["delimiter"]);
        Assert.Equal(7, o["sample"]!.AsArray().Count);
        Assert.Equal(new[] { "id", "question", "answer" }, o["columns"]!.AsArray().Select(c => (string)c!["name"]!));
        Assert.Contains("no such file", ClassifyCli.Refused(null, "detect", Path.Combine(dir.Path, "missing.csv")));
    }

    [Fact]
    public void Models_ListsThoseThatClassifyOrDecide_WithTheKey_NeverPrinted()
    {
        var stub = Server();
        var (exit, text) = ClassifyCli.Run(stub, "models", "--server", "http://stub:8000/", "--api-key", Key);
        Assert.Equal(0, exit);
        Assert.Contains("server:  http://stub:8000", text);
        Assert.Contains("cls", text);
        Assert.Contains("von", text);
        Assert.DoesNotContain("chatty", text);
        Assert.DoesNotContain(Key, text);
        Assert.Equal($"Bearer {Key}", stub.Authorizations.Single());

        var (_, json) = ClassifyCli.Run(stub, "models", "--server", "http://stub:8000", "--json");
        var o = JsonNode.Parse(json)!.AsObject();
        Assert.Equal("http://stub:8000", (string?)o["server"]);
        var models = o["models"]!.AsArray();
        Assert.Equal(new[] { "cls", "von" }, models.Select(m => (string)m!["id"]!));
        Assert.Equal(new[] { "classify" }, models[0]!["kinds"]!.AsArray().Select(k => (string)k!));
        Assert.Equal(new[] { "decisions" }, models[1]!["kinds"]!.AsArray().Select(k => (string)k!));
        Assert.Equal("unloaded", (string?)models[1]!["state"]);
        Assert.Equal(new[] { "decisions", "chat" }, models[1]!["capabilities"]!.AsArray().Select(k => (string)k!));
    }

    [Fact]
    public void Models_TakesTheKeyFromTheEnvironment()
    {
        var stub = Server();
        Environment.SetEnvironmentVariable("AMQL_CLASSIFY_API_KEY", Key);
        try
        {
            var (_, text) = ClassifyCli.Run(stub, "models", "--server", "http://stub:8000");
            Assert.DoesNotContain(Key, text);
        }
        finally
        {
            Environment.SetEnvironmentVariable("AMQL_CLASSIFY_API_KEY", null);
        }
        Assert.Equal($"Bearer {Key}", stub.Authorizations.Single());
        var refused = new ClassifyStub((_, _, _) => Task.FromResult(ClassifyStub.Error(401, "a key is needed")));
        Assert.Contains("401 a key is needed", ClassifyCli.Refused(refused, "models", "--server", "http://stub:8000", "--api-key", Key));
    }

    [Fact]
    public void Preview_ShowsEachRowsDecisionRuleAndRecord_AsJson()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 40);
        string rules = RulesFile(dir);
        var stub = Server();
        var (exit, json) = ClassifyCli.Run(stub, "preview", "--rules", rules, "--data", data, "--rows", "12", "--model", "other", "--json", "--api-key", Key);
        Assert.Equal(0, exit);
        Assert.DoesNotContain(Key, json);
        var o = JsonNode.Parse(json)!.AsObject();
        Assert.Equal("test", (string?)o["rules"]);
        Assert.Equal(64, ((string)o["rulesHash"]!).Length);
        Assert.Equal(Path.GetFullPath(data), (string?)o["data"]);
        var rows = o["rows"]!.AsArray();
        Assert.Equal(12, rows.Count);
        for (int i = 0; i < 12; i++)
        {
            var r = rows[i]!;
            Assert.Equal(i + 1, (int)r["row"]!);
            Assert.Equal(i.ToString(CultureInfo.InvariantCulture), (string?)r["columns"]!["id"]);
            if (i == 7)
            {
                // The empty answer: a before-rule drops it and nothing is asked.
                Assert.Null(r["decision"]);
                Assert.Equal("before", (string?)r["stage"]);
                Assert.Equal("empty answers", (string?)r["rule"]);
                Assert.Equal(0, (int)r["ruleIndex"]!);
                Assert.Null(r["output"]);
                Assert.Null(r["record"]);
                Assert.False((bool)r["train"]!);
                continue;
            }
            bool refusal = i % 3 == 0;
            Assert.Equal(refusal ? "refusal" : "answer", (string?)r["decision"]!["label"]);
            Assert.Equal(refusal ? 0.9 : 0.8, (double)r["decision"]!["confidence"]!, 6);
            Assert.Equal(2, r["decision"]!["scores"]!.AsObject().Count);
            Assert.Equal(refusal ? "rules" : "otherwise", (string?)r["stage"]);
            Assert.Equal(refusal ? "refusal" : null, (string?)r["rule"]);
            Assert.Equal(refusal ? "refusals" : "answers", (string?)r["output"]);
            Assert.Equal(refusal, (bool)r["train"]!);
            if (refusal)
            {
                Assert.Equal($"Question {i}, please", (string?)r["record"]!["prompt"]);
                Assert.Equal(Answer(i), (string?)r["record"]!["completion"]);
            }
            else
            {
                Assert.Equal(new[] { "id", "question", "answer", "label", "confidence" }, r["record"]!.AsObject().Select(p => p.Key));
            }
        }
        Assert.Equal(12, (int)o["counts"]!["read"]!);
        Assert.Equal(1, (int)o["counts"]!["dropped"]!);
        // --model overrides the rules': every request named it.
        Assert.All(stub.Bodies, b => Assert.Equal("other", (string?)b!["model"]));

        var (_, text) = ClassifyCli.Run(Server(), "preview", "--rules", rules, "--data", data, "--rows", "5");
        Assert.Contains("refusal", text);
        Assert.Contains("otherwise", text);
        Assert.Contains("rule", text);
    }

    [Fact]
    public void Preview_And_Run_ListEveryProblem_BeforeAnyRequest()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 10);
        string rules = RulesFile(dir, column: "reply");
        var stub = Server();
        string message = ClassifyCli.Refused(stub, "preview", "--rules", rules, "--data", data);
        Assert.Contains("reply", message);
        message = ClassifyCli.Refused(stub, "run", "--rules", rules, "--data", data, "--out", Path.Combine(dir.Path, "out"));
        Assert.Contains("reply", message);
        Assert.Contains("  - ", message);
        Assert.Equal(0, stub.Calls);
        Assert.Contains("--out", ClassifyCli.Refused(stub, "run", "--rules", RulesFile(dir, name: "ok.classify.json"), "--data", data));
        Assert.Contains("--batch", ClassifyCli.Refused(stub, "run", "--rules", RulesFile(dir, name: "ok.classify.json"), "--data", data, "--out", "x", "--batch", "0"));
    }

    [Fact]
    public void Run_Finishes_WithTheOverrides_AndPrintsTheTotals()
    {
        using var dir = new TempDir();
        string a = Csv(dir, 90, "a.csv");
        string b = Csv(dir, 30, "b.csv");
        string rules = RulesFile(dir);
        string folder = Path.Combine(dir.Path, "out");
        var stub = Server();
        var (exit, text) = ClassifyCli.Run(stub, "run", "--rules", rules, "--data", a, "--data", b, "--out", folder,
            "--batch", "3", "--concurrency", "1", "--block-rows", "10", "--server", "http://other:9000", "--model", "m2", "--api-key", Key);
        Assert.Equal(0, exit);
        Assert.Contains("finished: every row was read", text);
        Assert.Contains("rows:      120 read", text);
        Assert.Contains("refusals", text);
        Assert.Contains("(trains)", text);
        // The overrides: three rows a request, the model named, blocks of ten rows.
        Assert.All(stub.Bodies, body => Assert.True(body!["input"]!.AsArray().Count <= 3));
        Assert.All(stub.Bodies, body => Assert.Equal("m2", (string?)body!["model"]));
        var manifest = ClassifyManifest.TryLoad(folder)!;
        Assert.True(manifest.Finished);
        Assert.All(manifest.Blocks, x => Assert.True(x.Rows <= 10));
        Assert.Equal(120, manifest.Counts.Read);
        var saved = ClassifyRules.Load(Path.Combine(folder, ClassifyRuns.RulesFile));
        Assert.Equal("http://other:9000", saved.Classifier.Server);
        Assert.Equal(3, saved.Classifier.Batch);
        Assert.Equal(10, saved.Block.Rows);
        AssertNoKey(folder, text);
    }

    [Fact]
    public void Run_PausedByTheLimit_PrintsTheResumeCommand_WithoutTheKey_AndResumes()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 100);
        string rules = RulesFile(dir);
        string folder = Path.Combine(dir.Path, "out");
        var (exit, text) = ClassifyCli.Run(Server(), "run", "--rules", rules, "--data", data, "--out", folder, "--limit", "40", "--api-key", Key);
        Assert.Equal(0, exit);
        Assert.Contains("paused: the row limit (40) was reached", text);
        Assert.Contains($"amql-cli classify run --rules {rules} --data {data} --out {folder} --resume", text);
        AssertNoKey(folder, text);
        Assert.Contains("already holds", ClassifyCli.Refused(Server(), "run", "--rules", rules, "--data", data, "--out", folder));

        var (exit2, text2) = ClassifyCli.Run(Server(), "run", "--rules", rules, "--data", data, "--out", folder, "--resume", "--api-key", Key);
        Assert.Equal(0, exit2);
        Assert.Contains("finished", text2);
        Assert.Equal(100, ClassifyManifest.TryLoad(folder)!.Counts.Read);
        AssertNoKey(folder, text2);
    }

    [Fact]
    public void Run_StoppedByFailures_ExitsOne_Committed()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 600);
        string rules = RulesFile(dir);
        string folder = Path.Combine(dir.Path, "out");
        var failing = new ClassifyStub((_, _, _) => Task.FromResult(ClassifyStub.Error(400, "the model is not loaded")));
        var (exit, text) = ClassifyCli.Run(failing, "run", "--rules", rules, "--data", data, "--out", folder, "--api-key", Key);
        Assert.Equal(1, exit);
        Assert.Contains("stopped", text);
        Assert.Contains("failed 50 requests in a row", text);
        Assert.Contains("--resume", text);
        Assert.NotNull(ClassifyManifest.TryLoad(folder)!.Stopped);
        AssertNoKey(folder, text);
    }

    /// <summary>The test rules with a dedupe block that drops exact repeats of question and answer.</summary>
    private static string DedupeRulesFile(TempDir dir)
    {
        string path = RulesFile(dir, name: "dedupe.classify.json");
        var rules = ClassifyRules.Load(path);
        rules.Dedupe = new DedupeSpec { Fields = ["question", "answer"] };
        rules.Save(path);
        return path;
    }

    /// <summary>The test data, then its first <paramref name="repeats"/> rows again with new ids and their text in capitals.</summary>
    private static string CsvWithRepeats(TempDir dir, int count, int repeats)
    {
        string path = Csv(dir, count, "repeats.csv");
        var sb = new StringBuilder();
        for (int i = 0; i < repeats; i++)
        {
            sb.Append(CultureInfo.InvariantCulture, $"{count + i},\"QUESTION {i}, PLEASE\",\"{Answer(i).ToUpperInvariant()}\"\n");
        }
        File.AppendAllText(path, sb.ToString(), new UTF8Encoding(false));
        return path;
    }

    [Fact]
    public void Dedupe_RunAndPreview_CountTheDuplicates_AndNoDedupeTurnsItOff()
    {
        using var dir = new TempDir();
        string data = CsvWithRepeats(dir, 60, 20);
        string rules = DedupeRulesFile(dir);
        string folder = Path.Combine(dir.Path, "out");
        var stub = Server();
        var (exit, text) = ClassifyCli.Run(stub, "run", "--rules", rules, "--data", data, "--out", folder, "--api-key", Key);
        Assert.Equal(0, exit);
        Assert.Contains("dedupe:    exact on question, answer; duplicates dropped; 512 MB", text);
        // Rows 0-19 repeated; row 7 has an empty answer, so its repeat is a duplicate too (dedupe comes first).
        Assert.Contains("duplicates: 20 exact, 0 fuzzy (dropped; no request made for them)", text);
        Assert.Equal(60 - 6, stub.Bodies.Sum(b => b!["input"]!.AsArray().Count));   // 6 empty answers in 0-59
        var manifest = ClassifyManifest.TryLoad(folder)!;
        Assert.Equal(20, manifest.Counts.ExactDuplicates);
        Assert.Equal("exact", manifest.Dedupe);

        var (_, json) = ClassifyCli.Run(Server(), "preview", "--rules", rules, "--data", data, "--rows", "80", "--json");
        var o = JsonNode.Parse(json)!.AsObject();
        var row = o["rows"]!.AsArray()[61]!;
        Assert.Equal("duplicate", (string?)row["stage"]);
        Assert.Equal("exact", (string?)row["duplicate"]!["kind"]);
        Assert.Equal(2, (int)row["duplicate"]!["row"]!);
        Assert.Null(row["decision"]);
        Assert.Equal(20, (int)o["counts"]!["exactDuplicates"]!);

        // --no-dedupe: every row is asked about, and the rules saved with the run have no dedupe block.
        string plain = Path.Combine(dir.Path, "plain");
        var all = Server();
        var (exit2, text2) = ClassifyCli.Run(all, "run", "--rules", rules, "--data", data, "--out", plain, "--no-dedupe");
        Assert.Equal(0, exit2);
        Assert.DoesNotContain("duplicates:", text2);
        Assert.Equal(80 - 8, all.Bodies.Sum(b => b!["input"]!.AsArray().Count));
        Assert.Null(ClassifyRules.Load(Path.Combine(plain, ClassifyRuns.RulesFile)).Dedupe);
        // And it is a change to the rules: a resume of the first run without dedupe is refused.
        Assert.Contains("The rules have changed", ClassifyCli.Refused(Server(), "run", "--rules", rules, "--data", data, "--out", folder, "--resume", "--no-dedupe"));
    }

    [Fact]
    public void Help_HasTheClassifyAndTrainClassifyLines()
    {
        string classify = Amql.Cli.CliHelp.FamilyUsage(Amql.Cli.CliHelp.Text, "classify")!;
        Assert.Contains("amql-cli classify detect <file | hf://datasets/owner/name> [--rows 50] [--json]", classify);
        Assert.Contains("amql-cli classify models --server <url>", classify);
        Assert.Contains("amql-cli classify preview --rules", classify);
        Assert.Contains("amql-cli classify run --rules", classify);
        Assert.Contains("amql-cli classify report <run folder> [--json]", classify);
        Assert.Contains("--classify <rules.classify.json>", Amql.Cli.CliHelp.FamilyUsage(Amql.Cli.CliHelp.Text, "train")!);
    }

    /// <summary>The test rules with no classifier: sorted on the answer's length, refusals held out by question and
    /// limited, answers sampled.</summary>
    private static string NoneRulesFile(TempDir dir)
    {
        string path = RulesFile(dir, name: "none.classify.json");
        var rules = ClassifyRules.Load(path);
        rules.Classifier.Kind = "none";
        rules.Classifier.Server = "";
        rules.Rules[0].When!.Conditions[0] = new Condition { Field = "chars:answer", Op = ">", Value = 12 };
        rules.Outputs["refusals"].Limit = 25;
        rules.Outputs["refusals"].HeldOut = new HeldOutSpec { Share = 0.2, By = ["question"] };
        rules.Outputs["answers"].Sample = 0.5;
        Assert.Empty(rules.Validate());
        rules.Save(path);
        return path;
    }

    [Fact]
    public void None_RunsPreviewsAndReports_WithNoServer()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 200);
        string rules = NoneRulesFile(dir);
        string folder = Path.Combine(dir.Path, "out");
        var stub = Server();
        var (exit, text) = ClassifyCli.Run(stub, "run", "--rules", rules, "--data", data, "--out", folder);
        Assert.Equal(0, exit);
        Assert.Equal(0, stub.Calls);
        Assert.Contains("no classifier (kind none)", text);
        Assert.Contains("finished: every row was read", text);
        Assert.Contains("(held out of refusals)", text);
        Assert.Contains("rows over its limit of 25", text);
        Assert.Contains("rows not kept by its sample of 0.5", text);
        Assert.Contains("report:    " + Path.Combine(Path.GetFullPath(folder), ClassifyReport.FileName), text);
        var counts = ClassifyManifest.TryLoad(folder)!.Counts;
        Assert.Equal(25, counts.Outputs.GetValueOrDefault("refusals") + counts.Outputs.GetValueOrDefault("refusals-heldout"));

        var (_, json) = ClassifyCli.Run(stub, "preview", "--rules", rules, "--data", data, "--rows", "60", "--json");
        var rows = JsonNode.Parse(json)!["rows"]!.AsArray();
        Assert.All(rows, r => Assert.Null(r!["decision"]));
        Assert.Contains(rows, r => (string?)r!["fate"] == "unsampled" && (string?)r!["intended"] == "answers" && r!["output"] is null);
        Assert.Contains(rows, r => (string?)r!["fate"] == "heldOut" && (string?)r!["output"] == "refusals-heldout" && !(bool)r!["train"]!);
        Assert.Contains(rows, r => (string?)r!["fate"] == "written" && (string?)r!["output"] == "refusals" && (bool)r!["train"]!);
        Assert.Equal(0, stub.Calls);

        var (exit2, report) = ClassifyCli.Run(null, "report", folder);
        Assert.Equal(0, exit2);
        Assert.Contains("rows:       200 read", report);
        Assert.Contains("refusals-heldout", report);
        Assert.Contains("dropped by: empty answers 20", report);
        Assert.Contains("refusals.completion", report);
        var (_, reportJson) = ClassifyCli.Run(null, "report", folder, "--json");
        var o = JsonNode.Parse(reportJson)!.AsObject();
        Assert.Equal("finished", (string?)o["state"]);
        Assert.Equal(200, (int)o["read"]!);
        var outputs = o["outputs"]!.AsArray();
        Assert.Equal(new[] { "refusals", "refusals-heldout", "answers" }, outputs.Select(x => (string?)x!["name"]));
        Assert.Equal(25, (int)outputs[0]!["limit"]! );
        Assert.Contains("no classification run", ClassifyCli.Refused(null, "report", dir.Path));
    }

    /// <summary>The key is in no file of the folder and not in what was printed.</summary>
    private static void AssertNoKey(string folder, string printed)
    {
        Assert.DoesNotContain(Key, printed);
        foreach (var file in Directory.GetFiles(folder, "*", SearchOption.AllDirectories))
        {
            Assert.DoesNotContain(Key, File.ReadAllText(file));
        }
    }
}
