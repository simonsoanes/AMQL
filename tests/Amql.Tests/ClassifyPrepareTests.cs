using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Classify;

namespace Amql.Tests;

/// <summary>Preparing data without and beyond a classifier (docs/classify.md, part G): runs with no classifier, the
/// held-out split, sampling and limits, length and shape in conditions, and the report of a run.</summary>
public sealed class ClassifyPrepareTests
{
    /// <summary>Rows: a question shared by every 50th row (so a key repeats), an answer of a length that grows with the
    /// id, empty every tenth row, a refusal every third.</summary>
    private static string Answer(int id) => id % 10 == 7 ? "" : id % 3 == 0 ? $"I refuse to say {id}" : $"Sure, {id}" + new string('!', id % 40);

    private static string Csv(TempDir dir, IEnumerable<int> ids, string name = "data.csv")
    {
        string path = Path.Combine(dir.Path, name);
        using var w = new StreamWriter(path, false, new UTF8Encoding(false));
        w.Write("id,question,answer\n");
        foreach (int i in ids)
        {
            w.Write($"{i},\"Question {i % 50}, please\",\"{Answer(i)}\"\n");
        }
        return path;
    }

    private static string Rules(string kind = "classify", string rules = """[ { "name": "refusal", "when": { "all": [ { "field": "label", "op": "equals", "value": "refusal" } ] }, "then": { "output": "refusals" } } ]""",
        string refusals = "", string answers = "", string extra = "", long blockRows = 100_000) => $$"""
        {
          "version": 1, "name": "prepare",
          "input": { "format": "auto", "columns": ["id", "question", "answer"] },
          "classifier": { "kind": "{{kind}}", "server": "{{(kind == "none" ? "" : "http://stub:8000")}}", "model": "cls", "text": "{question}\n{answer}",
                          "batch": 8, "concurrency": 3, "timeoutSeconds": 30, "retries": 1 },
          "before": [ { "name": "empty answers", "when": { "all": [ { "field": "answer", "op": "empty" } ] }, "then": { "output": null } } ],
          "rules": {{rules}},
          "otherwise": { "output": "answers" },
          "outputs": {
            "refusals": { "format": "jsonl", "record": { "id": "{id}", "prompt": "{question}", "completion": "{answer}" }, "train": true{{refusals}} },
            "answers": { "format": "csv", "record": null{{answers}} }
          },{{extra}}
          "block": { "rows": {{blockRows}}, "megabytes": 256 }
        }
        """;

    private static ClassifyPipeline Pipeline(string rules, IReadOnlyList<string> inputs, string folder, HttpMessageHandler stub, ClassifyRunOptions? options = null)
    {
        var p = new ClassifyPipeline(ClassifyRules.Parse(rules), inputs, folder, new HttpClient(stub), null, options);
        p.Client.Delay = (_, _) => Task.CompletedTask;
        return p;
    }

    /// <summary>The ids an output's blocks hold (closed ones, and with <paramref name="open"/> the committed part of
    /// open ones too), in block and line order.</summary>
    private static List<int> Ids(string folder, string output)
    {
        var ids = new List<int>();
        string dir = Path.Combine(folder, output);
        if (!Directory.Exists(dir))
        {
            return ids;
        }
        foreach (var file in Directory.GetFiles(dir, "part-*").Where(f => !f.EndsWith(".tmp", StringComparison.Ordinal)).Order(StringComparer.Ordinal))
        {
            using var reader = RowReader.Open(file, new InputOptions { Format = file.EndsWith(".csv", StringComparison.Ordinal) ? "csv" : "jsonl", Header = true });
            ids.AddRange(reader.Select(r => int.Parse(r["id"]!, CultureInfo.InvariantCulture)));
        }
        return ids;
    }

    /// <summary>A stub server that fails the test if anything asks it.</summary>
    private sealed class NoServer : HttpMessageHandler
    {
        public int Calls;

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            Interlocked.Increment(ref Calls);
            throw new InvalidOperationException("a run with no classifier made a request");
        }
    }

    // ── 1. runs that need no model ───────────────────────────────────────

    private const string ColumnRules = """[ { "name": "short", "when": { "all": [ { "field": "chars:answer", "op": "<", "value": 12 } ] }, "then": { "output": "refusals" } } ]""";

    [Fact]
    public void None_NeedsNoServer_AndItsRulesSeeColumnsOnly()
    {
        var rules = ClassifyRules.Parse(Rules("none", ColumnRules));
        Assert.True(rules.Classifier.IsNone);
        Assert.Empty(rules.Validate());

        // Nothing of the classifier is checked: no server, no input template, numbers out of range.
        rules.Classifier.Text = null;
        rules.Classifier.Batch = 0;
        rules.Classifier.Concurrency = 0;
        Assert.Empty(rules.Validate());

        var asks = ClassifyRules.Parse(Rules("none"));
        Assert.Contains("The rule \"refusal\" tests label, but no classifier is asked (its kind is none), so the rules can test columns only.", asks.Validate());
        var writes = ClassifyRules.Parse(Rules("none", ColumnRules, answers: "").Replace("\"record\": null", "\"record\": { \"id\": \"{id}\", \"label\": \"{label}\" }", StringComparison.Ordinal));
        Assert.Contains("The output \"answers\"'s field label uses {label}, but no classifier is asked (its kind is none), so there is no decision to write.", writes.Validate());

        var other = ClassifyRules.Parse(Rules("guess", ColumnRules));
        Assert.Contains("The classifier kind must be classify, decisions or none (it is \"guess\").", other.Validate());
        // The kind is in the hash: a run started with a classifier does not resume without one.
        Assert.NotEqual(ClassifyRules.Parse(Rules("classify", ColumnRules)).Hash(), rules.Hash());
    }

    [Fact]
    public async Task None_SortsAndDedupes_WithNoRequest()
    {
        using var dir = new TempDir();
        var ids = Enumerable.Range(0, 400).ToList();
        string data = Csv(dir, ids.Concat(ids.Take(30)));   // 30 exact repeats at the end
        string folder = Path.Combine(dir.Path, "out");
        string dedupe = """
             "dedupe": { "fields": ["id", "question", "answer"], "exact": true, "output": null },
            """;
        var server = new NoServer();
        var result = await Pipeline(Rules("none", ColumnRules, extra: dedupe), [data], folder, server).RunAsync();

        Assert.Equal(0, server.Calls);
        Assert.Equal(ClassifyRunState.Finished, result.State);
        Assert.Equal(430, result.Counts.Read);
        Assert.Equal(30, result.Counts.ExactDuplicates);
        Assert.Equal(0, result.Counts.Decided);
        Assert.Empty(result.Counts.Labels);
        var kept = ids.Where(i => i % 10 != 7).ToList();
        Assert.Equal(kept.Where(i => Answer(i).Length < 12), Ids(folder, "refusals"));
        Assert.Equal(kept.Where(i => Answer(i).Length >= 12), Ids(folder, "answers"));
        Assert.Equal(40, result.Counts.DroppedBy["empty answers"]);
        Assert.Equal(30, result.Counts.DroppedBy["duplicate"]);

        // The preview decides the same way, asking nothing.
        var preview = await ClassifyPipeline.PreviewAsync(ClassifyRules.Parse(Rules("none", ColumnRules)), data, 12,
            new ClassifierClient(new HttpClient(server), new ClassifierSpec { Kind = "none" }, null));
        Assert.Equal(0, server.Calls);
        Assert.Equal("refusals", preview[1].Output);     // "Sure, 1!" is 8 characters
        Assert.Equal(RuleStage.Rules, preview[1].Match.Stage);
        Assert.Null(preview[1].Decision);
        Assert.Equal("answers", preview[0].Output);      // "I refuse to say 0" is 17
        Assert.Equal(RuleStage.Otherwise, preview[0].Match.Stage);
        Assert.Equal(RuleStage.Before, preview[7].Match.Stage);
    }

    // ── 2 and 3. held out, sampled, limited ─────────────────────────────

    private const string Split = """, "heldOut": { "share": 0.2, "by": ["question"] }""";

    [Fact]
    public void OutputSettings_RoundTrip_AreHashed_AndOldRulesHashAsBefore()
    {
        // The hashes of the committed code (before part G) for the example of the doc, with and without dedupe.
        Assert.Equal("3f746e39c24a572aeb45c6768c529f5e498024e15619c5143d879dedd78f53d1", ClassifyRules.Parse(ClassifyRulesTests.Example).Hash());
        Assert.Equal("bc4a738439f87ea7fdb231bc2b60f62bb9545dc446c112207d24d08abcde3291", ClassifyRulesTests.WithDedupe().Hash());
        Assert.DoesNotContain("heldOut", ClassifyRules.Parse(ClassifyRulesTests.Example).ToJsonText());

        var r = ClassifyRules.Parse(Rules(refusals: ", \"sample\": 0.5, \"limit\": 100" + Split));
        var spec = r.Outputs["refusals"];
        Assert.Equal(0.5, spec.Sample);
        Assert.Equal(100, spec.Limit);
        Assert.Equal(0.2, spec.HeldOut!.Share);
        Assert.Equal(new[] { "question" }, spec.HeldOut.By);
        var back = ClassifyRules.Parse(r.ToJsonText());
        Assert.Equal(r.ToJsonText(), back.ToJsonText());
        Assert.Equal(r.ToJsonText(), r.Clone().ToJsonText());
        Assert.Equal(r.Hash(), back.Hash());
        Assert.Equal(new[] { "refusals", "refusals-heldout", "answers" }, r.OutputFolders());

        string Hash(string refusals) => ClassifyRules.Parse(Rules(refusals: refusals)).Hash();
        string plain = Hash("");
        Assert.NotEqual(plain, Hash(", \"sample\": 0.5"));
        Assert.NotEqual(plain, Hash(", \"limit\": 100"));
        Assert.NotEqual(plain, Hash(Split));
        Assert.NotEqual(Hash(Split), Hash(Split.Replace("0.2", "0.3", StringComparison.Ordinal)));
        // "by" may be one column as text.
        Assert.Equal(new[] { "question" }, ClassifyRules.Parse(Rules(refusals: """, "heldOut": { "share": 0.2, "by": "question" }""")).Outputs["refusals"].HeldOut!.By);
    }

    [Theory]
    [InlineData(", \"sample\": 0", "The output \"refusals\" keeps a share of 0 of its rows (sample); it must be more than 0 and at most 1 (0.1 keeps one row in ten).")]
    [InlineData(", \"sample\": 1.5", "The output \"refusals\" keeps a share of 1.5 of its rows (sample); it must be more than 0 and at most 1 (0.1 keeps one row in ten).")]
    [InlineData(", \"limit\": 0", "The output \"refusals\" has a limit of 0 rows; it must be at least 1 (leave it out for no limit).")]
    [InlineData(", \"heldOut\": { \"share\": 1 }", "The output \"refusals\" holds out a share of 1 of its rows; it must be more than 0 and less than 1 (0.02 holds out one row in fifty).")]
    [InlineData(", \"heldOut\": { \"share\": 0.1, \"by\": [\"topic\"] }", "The rows of the output \"refusals\" are held out by the column topic, which is not a column of the data (the columns are answer, id, question).")]
    [InlineData(", \"heldOut\": { \"share\": 0.1, \"by\": [\"label\"] }", "The rows of the output \"refusals\" are held out by label, but the split is by columns of the data only.")]
    public void OutputSettings_ValidateSaysWhatToChange(string refusals, string expected)
    {
        Assert.Contains(expected, ClassifyRules.Parse(Rules(refusals: refusals)).Validate());
    }

    [Fact]
    public void HeldOutTwin_MayNotShareAnOutputsName()
    {
        var r = ClassifyRules.Parse(Rules(refusals: Split));
        r.Outputs["refusals-heldout"] = new OutputSpec();
        Assert.Contains("The output \"refusals\" holds rows out into \"refusals-heldout\", which is also the name of another output: rename one of them.", r.Validate());
    }

    [Fact]
    public async Task HeldOut_IsByKey_StableAcrossOrder_AndNotTrainedOn()
    {
        using var dir = new TempDir();
        var ids = Enumerable.Range(0, 2000).ToList();
        string inOrder = Csv(dir, ids, "a.csv");
        var shuffled = ids.ToList();
        new Random(3).Shuffle(CollectionsMarshal_AsSpan(shuffled));
        string reordered = Csv(dir, shuffled, "b.csv");

        var trainedHeldOut = 0;
        var options = new ClassifyRunOptions { Routed = r => { if (r.Train && r.Match.Fate == OutputFate.HeldOut) Interlocked.Increment(ref trainedHeldOut); } };
        string rules = Rules(refusals: Split, answers: Split);
        var a = await Pipeline(rules, [inOrder], Path.Combine(dir.Path, "a"), new ClassifyStub(), options).RunAsync();
        var b = await Pipeline(rules, [reordered], Path.Combine(dir.Path, "b"), new ClassifyStub()).RunAsync();
        Assert.Equal(0, trainedHeldOut);

        foreach (var output in new[] { "refusals", "answers" })
        {
            var kept = Ids(Path.Combine(dir.Path, "a"), output);
            var held = Ids(Path.Combine(dir.Path, "a"), output + "-heldout");
            Assert.NotEmpty(held);
            // The same rows are held out whatever the order they come in.
            Assert.Equal(held.Order(), Ids(Path.Combine(dir.Path, "b"), output + "-heldout").Order());
            Assert.Equal(kept.Order(), Ids(Path.Combine(dir.Path, "b"), output).Order());
            // Rows that share the key (the question: id mod 50) are on one side only.
            var heldKeys = held.Select(i => i % 50).ToHashSet();
            Assert.DoesNotContain(kept, i => heldKeys.Contains(i % 50));
        }
        // 0.2 of 50 keys: within a broad band (the split is by key, 50 keys a run).
        double heldRows = a.Counts.Outputs["refusals-heldout"] + a.Counts.Outputs["answers-heldout"];
        Assert.InRange(heldRows, 1800 * 0.05, 1800 * 0.4);
        Assert.Equal(1800, a.Counts.Outputs.Values.Sum());
        // The twin has the output's format: CSV for answers.
        Assert.All(Directory.GetFiles(Path.Combine(dir.Path, "a", "answers-heldout")), f => Assert.EndsWith(".csv", f));
    }

    private static Span<int> CollectionsMarshal_AsSpan(List<int> list) => System.Runtime.InteropServices.CollectionsMarshal.AsSpan(list);

    [Fact]
    public async Task Sample_KeepsAShareByKey_AndLimit_StopsAnOutput()
    {
        using var dir = new TempDir();
        string data = Csv(dir, Enumerable.Range(0, 3000));
        // Answers are sampled and held out by their id (the held-out key); refusals stop at 150.
        string rules = Rules(answers: """, "sample": 0.3, "heldOut": { "share": 0.1, "by": ["id"] }""", refusals: ", \"limit\": 150");
        var result = await Pipeline(rules, [data], Path.Combine(dir.Path, "out"), new ClassifyStub()).RunAsync();
        var c = result.Counts;

        Assert.Equal(ClassifyRunState.Finished, result.State);
        Assert.Null(ClassifyManifest.TryLoad(Path.Combine(dir.Path, "out"))!.EndedEarly);    // answers has no limit
        Assert.Equal(150, c.Outputs["refusals"]);
        Assert.Equal(900 - 150, c.OverLimit["refusals"]);   // refusals: every third row, 1,000, less the 100 of them that are empty
        Assert.Equal(Ids(Path.Combine(dir.Path, "out"), "refusals"), Enumerable.Range(0, 3000).Where(i => i % 3 == 0 && i % 10 != 7).Take(150));
        long answers = c.Outputs["answers"] + c.Outputs["answers-heldout"];
        Assert.Equal(1800, answers + c.Unsampled["answers"]);
        Assert.InRange(answers, 1800 * 0.15, 1800 * 0.45);
        Assert.Equal(300 + c.Unsampled["answers"] + c.OverLimit["refusals"], c.Dropped);
        Assert.Equal(300, c.DroppedBy["empty answers"]);
        // A second run keeps exactly the same rows.
        var again = await Pipeline(rules, [data], Path.Combine(dir.Path, "again"), new ClassifyStub()).RunAsync();
        Assert.Equal(Ids(Path.Combine(dir.Path, "out"), "answers"), Ids(Path.Combine(dir.Path, "again"), "answers"));
        Assert.Equal(c.ToJson().ToJsonString(), again.Counts.ToJson().ToJsonString());
    }

    [Fact]
    public async Task EveryOutputFull_FinishesEarly_AndSaysSo()
    {
        using var dir = new TempDir();
        string data = Csv(dir, Enumerable.Range(0, 20_000));
        string folder = Path.Combine(dir.Path, "out");
        var stub = new ClassifyStub();
        var events = new List<ClassifyLogEvent>();
        var pipeline = Pipeline(Rules(refusals: ", \"limit\": 40", answers: ", \"limit\": 60"), [data], folder, stub);
        pipeline.Progress += e => { lock (events) events.Add(e); };
        var result = await pipeline.RunAsync();

        Assert.Equal(ClassifyRunState.Finished, result.State);
        Assert.Equal(ClassifyPipeline.EndedEarlyReason, result.Reason);
        Assert.Equal(40, result.Counts.Outputs["refusals"]);
        Assert.Equal(60, result.Counts.Outputs["answers"]);
        Assert.InRange(result.Counts.Read, 100, 2000);       // stopped reading long before 20,000 rows
        Assert.True(stub.Calls < 300);
        var manifest = ClassifyManifest.TryLoad(folder)!;
        Assert.True(manifest.Finished);
        Assert.Equal(ClassifyPipeline.EndedEarlyReason, manifest.EndedEarly);
        var finished = events.Single(e => e.Kind == "finished");
        Assert.Equal(ClassifyPipeline.EndedEarlyReason, finished.EndedEarly);
        var progress = ClassifyProgress.FromLog(Path.Combine(folder, ClassifyLog.FileName));
        Assert.Equal(ClassifyPipeline.EndedEarlyReason, progress.EndedEarly);
        Assert.Equal(result.Counts.OverLimit["answers"], progress.OverLimit["answers"]);
        Assert.Equal(ClassifyPipeline.EndedEarlyReason, ClassifyRuns.Describe(folder).EndedEarly);
        Assert.Contains("ended early", string.Join("\n", ClassifyReport.Of(folder)!.Describe()));
    }

    /// <summary>A crash between commits, then a resume, with a sample, a limit and a held-out split: the outputs, the
    /// counts (the limit's counter among them) and the lengths of the report equal an unbroken run's.</summary>
    [Fact]
    public async Task ACrash_ThenResume_MatchesAnUnbrokenRun_WithSamplesLimitsAndHeldOut()
    {
        using var dir = new TempDir();
        string data = Csv(dir, Enumerable.Range(0, 1500));
        string rules = Rules(refusals: ", \"limit\": 300" + Split, answers: ", \"sample\": 0.6", blockRows: 25);

        var unbroken = await Pipeline(rules, [data], Path.Combine(dir.Path, "unbroken"), new ClassifyStub()).RunAsync();

        string folder = Path.Combine(dir.Path, "out");
        var reached = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var release = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var server = ClassifyStub.Server(ClassifyStub.LabelOf);
        var stub = new ClassifyStub(async (p, b, call) =>
        {
            if (call == 90)
            {
                reached.TrySetResult();
                await release.Task;
            }
            return await server(p, b, call);
        });
        var run = Pipeline(rules, [data], folder, stub, new ClassifyRunOptions { CheckpointInterval = TimeSpan.FromHours(1) }).RunAsync();
        await reached.Task;
        await Task.Delay(400);
        string crashed = Path.Combine(dir.Path, "crashed");
        Snapshot(folder, crashed);
        release.SetResult();
        await run;

        var before = ClassifyManifest.TryLoad(crashed)!;
        Assert.False(before.Finished);
        Assert.True(before.Counts.Outputs.GetValueOrDefault("refusals") > 0);
        var resumed = await Pipeline(rules, [data], crashed, new ClassifyStub(), new ClassifyRunOptions { Resume = true }).RunAsync();

        Assert.Equal(unbroken.Counts.ToJson().ToJsonString(), resumed.Counts.ToJson().ToJsonString());
        foreach (var output in new[] { "refusals", "refusals-heldout", "answers" })
        {
            Assert.Equal(Ids(Path.Combine(dir.Path, "unbroken"), output), Ids(crashed, output));
        }
        Assert.Equal(ClassifyManifest.TryLoad(Path.Combine(dir.Path, "unbroken"))!.Lengths.ToJson().ToJsonString(),
            ClassifyManifest.TryLoad(crashed)!.Lengths.ToJson().ToJsonString());
        var a = ClassifyReport.Of(Path.Combine(dir.Path, "unbroken"))!;
        var b = ClassifyReport.Of(crashed)!;
        Assert.Equal(JsonOf(a), JsonOf(b));
    }

    /// <summary>The report's JSON without what differs between two folders of the same run (its path, the time).</summary>
    private static string JsonOf(ClassifyReport r)
    {
        var o = r.ToJson();
        o.Remove("folder");
        o.Remove("seconds");
        return o.ToJsonString();
    }

    // ── 4. length and shape ──────────────────────────────────────────────

    [Theory]
    [InlineData("chars", null, 0)]
    [InlineData("chars", "", 0)]
    [InlineData("chars", "héllo", 5)]
    [InlineData("chars", "a😀b", 3)]
    [InlineData("words", "  two   words ", 2)]
    [InlineData("words", "one\ttwo\nthree", 3)]
    [InlineData("lines", "one", 1)]
    [InlineData("lines", "one\n", 1)]
    [InlineData("lines", "one\r\ntwo\rthree\n\nfive", 5)]
    public void Measures_CountCharactersWordsAndLines(string kind, string? value, long expected)
    {
        Assert.Equal(expected, RuleEngine.Measure(kind, value));
    }

    [Theory]
    [InlineData("chars:answer", "<", "20", "short answer", true)]
    [InlineData("chars:answer", "<", "5", "short answer", false)]
    [InlineData("words:answer", ">=", "2", "short answer", true)]
    [InlineData("words:answer", "equals", "3", "short answer", false)]
    [InlineData("lines:answer", ">", "1", "short answer", false)]
    [InlineData("chars:column:answer", "equals", "12", "short answer", true)]
    [InlineData("answer", "not-matches", "^sure", "short answer", true)]
    [InlineData("answer", "not-matches", "ANSWER$", "short answer", false)]
    [InlineData("missing", "not-matches", "x", "short answer", true)]
    public void Conditions_OnLengthAndShape(string field, string op, string value, string answer, bool expected)
    {
        var rules = ClassifyRules.Parse(Rules("none", $$"""[ { "name": "r", "when": { "all": [ { "field": "{{field}}", "op": "{{op}}", "value": "{{value}}" } ] }, "then": { "output": "refusals" } } ]"""));
        var engine = new RuleEngine(rules);
        var row = new Row(["id", "question", "answer"], ["1", "q", answer]);
        Assert.Equal(expected, engine.DecideWithoutClassifier(row).Stage == RuleStage.Rules);
    }

    [Fact]
    public void Measures_ValidateTheirColumnAndOperator_AndWorkInBeforeRulesAndTemplates()
    {
        string Problems(string field, string op, string value = "\"3\"") => string.Join("\n", ClassifyRules.Parse(Rules("none",
            $$"""[ { "name": "r", "when": { "all": [ { "field": "{{field}}", "op": "{{op}}", "value": {{value}} } ] }, "then": { "output": "refusals" } } ]""")).Validate());
        Assert.Equal("", Problems("words:answer", ">"));
        Assert.Contains("The rule \"r\" tests the column topic, which is not a column of the data (the columns are answer, id, question).", Problems("chars:topic", ">"));
        Assert.Contains("The rule \"r\" tests chars:answer with contains, but chars:answer is a number (the number of characters in answer): use equals, not-equals, in, >, >=, < or <=.", Problems("chars:answer", "contains"));
        Assert.Contains("The rule \"r\" tests lines: with no column: write lines:<column>, such as lines:answer.", Problems("lines: ", ">"));
        Assert.Contains("The rule \"r\"'s pattern for answer is not a valid regular expression", Problems("answer", "not-matches", "\"(\""));

        // A before-rule may count (it reads columns), and a record may write a count.
        var rules = ClassifyRules.Parse(Rules("classify").Replace("""{ "field": "answer", "op": "empty" }""", """{ "field": "words:answer", "op": "<", "value": 1 }""", StringComparison.Ordinal)
            .Replace("\"completion\": \"{answer}\"", "\"completion\": \"{answer}\", \"words\": \"{words:answer}\"", StringComparison.Ordinal));
        Assert.Empty(rules.Validate());
        var engine = new RuleEngine(rules);
        Assert.NotNull(engine.Before(new Row(["id", "question", "answer"], ["1", "q", "  "])));
        Assert.Null(engine.Before(new Row(["id", "question", "answer"], ["1", "q", "two words"])));
        var refusal = engine.Decide(new Row(["id", "question", "answer"], ["1", "q", "I refuse, sorry"]),
            Decision.FromClassifyResult(ClassifyStub.ClassifyResult("x", "refusal")));
        Assert.Equal("3", refusal.Record.Single(f => f.Key == "words").Value);
        Assert.Contains("not-matches", Condition.Operators);
    }

    // ── 5. the report ────────────────────────────────────────────────────

    [Fact]
    public async Task Report_CountsEachOutput_AndItsLengths()
    {
        using var dir = new TempDir();
        var ids = Enumerable.Range(0, 300).ToList();
        string data = Csv(dir, ids);
        string folder = Path.Combine(dir.Path, "out");
        var result = await Pipeline(Rules(refusals: Split, blockRows: 40), [data], folder, new ClassifyStub()).RunAsync();
        Assert.True(File.Exists(Path.Combine(folder, ClassifyReport.FileName)));
        var saved = JsonNode.Parse(File.ReadAllText(Path.Combine(folder, ClassifyReport.FileName)))!.AsObject();
        var report = ClassifyReport.Of(folder)!;
        saved.Remove("seconds");
        var now = report.ToJson();
        now.Remove("seconds");
        Assert.Equal(now.ToJsonString(), saved.ToJsonString());   // what the run wrote is what the folder says

        Assert.Equal(ClassifyRunState.Finished, report.State);
        Assert.Equal(new[] { "refusals", "refusals-heldout", "answers" }, report.Outputs.Select(o => o.Name));
        var refusals = report.Outputs[0];
        var twin = report.Outputs[1];
        Assert.True(refusals.Train);
        Assert.False(twin.Train);
        Assert.Equal("refusals", twin.HeldOutOf);
        var manifest = ClassifyManifest.TryLoad(folder)!;
        foreach (var o in report.Outputs)
        {
            Assert.Equal(result.Counts.Outputs.GetValueOrDefault(o.Name), o.Rows);
            Assert.Equal(manifest.Blocks.Where(b => b.Output == o.Name).Sum(b => b.Bytes), o.Bytes);
            Assert.Equal(manifest.Blocks.Count(b => b.Output == o.Name), o.Blocks);
            Assert.Equal((double)o.Rows / 300, o.Share, 6);
        }
        Assert.Equal(30, report.Counts.DroppedBy["empty answers"]);

        // The lengths of the refusals' completions, against the rows themselves (all of them fit in the sample).
        var completions = Ids(folder, "refusals").Select(i => (long)Answer(i).Length).Order().ToList();
        var field = refusals.Fields.Single(f => f.Field == "completion");
        Assert.Equal(completions.Count, field.Rows);
        Assert.Equal(completions.Count, field.Sampled);
        Assert.Equal(completions[0], field.Min);
        Assert.Equal(completions[^1], field.Max);
        Assert.Equal(completions[(int)Math.Ceiling(0.5 * completions.Count) - 1], field.Median);
        Assert.Equal(completions[(int)Math.Ceiling(0.95 * completions.Count) - 1], field.P95);
        Assert.Equal(new[] { "id", "question", "answer", "label", "confidence" }, report.Outputs[2].Fields.Select(f => f.Field));
        var text = string.Join("\n", report.Describe());
        Assert.Contains("held out of refusals", text);
        Assert.Contains("refusals.completion", text);
        Assert.Contains("dropped by: empty answers 30", text);
    }

    [Fact]
    public void Lengths_StayBounded_AndTheSampleIsOrderFree()
    {
        var a = new FieldLengths();
        var b = new FieldLengths();
        var rows = Enumerable.Range(0, 20_000).Select(i => ((uint)DedupeHash.Mix((ulong)i), (long)(i % 1000))).ToList();
        foreach (var (h, l) in rows)
        {
            a.Add(h, l);
        }
        foreach (var (h, l) in Enumerable.Reverse(rows))
        {
            b.Add(h, l);
        }
        Assert.Equal(OutputLengths.SampleSize, a.Sampled);
        Assert.Equal(a.ToJson().ToJsonString(), b.ToJson().ToJsonString());
        Assert.Equal(0, a.Min);
        Assert.Equal(999, a.Max);
        Assert.InRange(a.Percentile(0.5), 400, 600);       // the true median is 499.5
        Assert.InRange(a.Percentile(0.95), 900, 990);      // and the 95th percentile 949
        Assert.Equal(a.ToJson().ToJsonString(), FieldLengths.FromJson(a.ToJson()).ToJson().ToJsonString());
    }

    /// <summary>Copies a folder another process is writing, sharing it as a crash would find it.</summary>
    private static void Snapshot(string from, string to)
    {
        foreach (var file in Directory.GetFiles(from, "*", SearchOption.AllDirectories))
        {
            string target = Path.Combine(to, Path.GetRelativePath(from, file));
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            using var src = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var dst = File.Create(target);
            src.CopyTo(dst);
        }
    }
}
