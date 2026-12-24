using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Classify;
using Amql.Hf;
using Amql.Train;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Corpus validation (docs/corpus-validation.md): the scorer against a stand-in model whose every −log π is known, the
/// frozen set's round trip, <c>amql-cli validate</c> on the tiny fixture (classes from a field, from rules, files of
/// three kinds, a rescore of a frozen set, a baseline), and <c>train --validate</c>: when it scores, that step 0 is
/// <c>--eval</c>'s number on the same data, and a resume that keeps the set and its step-0 baseline.
/// </summary>
[Collection("classify-cli")]
public sealed class CorpusValidationTests
{
    private readonly ITestOutputHelper _output;

    public CorpusValidationTests(ITestOutputHelper output) => _output = output;

    private static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny");

    // ── the scorer ─────────────────────────────────────────────────────────

    /// <summary>A stand-in for the model: −log π(target) = target id / 100, so a row's sum is known.</summary>
    private static float[] KnownNll(TokenBatch b)
    {
        var nll = new List<float>();
        foreach (int t in b.Targets)
        {
            if (t >= 0) nll.Add(t / 100f);
        }
        return nll.ToArray();
    }

    private static TrainSequence Text(params int[] tokens) => new(tokens, tokens.Select(_ => true).ToArray());

    private static TrainSequence Completion(int[] prompt, int[] completion) =>
        new([.. prompt, .. completion], prompt.Select(_ => false).Concat(completion.Select(_ => true)).ToArray());

    private static ValidationSet KnownSet() => new()
    {
        Files = ["a.jsonl", "b.csv"],
        SeqLen = 8,
        Unusable = 2,
        Rows =
        [
            new ValidationRow(0, 0, 0, "x", [Text(1, 10, 20, 30)], 12),
            new ValidationRow(1, 0, 1, "y", [Completion([5, 6, 7], [100, 200])], 4),
            // A long text in two windows: both count for the row.
            new ValidationRow(2, 1, 0, "x", [Text(1, 2, 3, 4, 5, 6, 7, 8, 9), Text(9, 50)], 20),
            new ValidationRow(3, 1, 1, null, [Text(3, 300)], 2),
        ],
    };

    [Fact]
    public void The_Scores_Are_Each_Rows_Own_And_Sum_By_Class_And_File()
    {
        var set = KnownSet();
        var one = CorpusValidator.Score(KnownNll, set, new ValidationScoreOptions { Batch = 1, SeqLen = 8, FailAbove = 1.0 });
        var three = CorpusValidator.Score(KnownNll, set, new ValidationScoreOptions { Batch = 3, SeqLen = 8, FailAbove = 1.0 });
        // Row sums: targets after the first token that are learned.
        double[] nll = [(10 + 20 + 30) / 100.0, (100 + 200) / 100.0, (2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 50) / 100.0, 300 / 100.0];
        int[] tokens = [3, 2, 9, 1];
        foreach (var report in new[] { one, three })
        {
            Assert.Equal(4, report.RowScores.Count);
            for (int i = 0; i < 4; i++)
            {
                Assert.Equal(nll[i], report.RowScores[i].Nll, 5);
                Assert.Equal(tokens[i], report.RowScores[i].Tokens);
            }
            Assert.Equal(nll.Sum() / tokens.Sum(), report.All.Loss, 5);
            Assert.Equal(15, report.All.Tokens);
            Assert.Equal(38, report.All.Bytes);
            Assert.Equal(nll.Sum() / 38 / Math.Log(2), report.All.BitsPerByte!.Value, 5);
            // Rows 1 (1.5) and 3 (3.0) are over 1.0 a token.
            Assert.Equal(2, report.All.Failing);
            Assert.Equal(["x", "y"], report.Classes.Select(c => c.Name));
            Assert.Equal((nll[0] + nll[2]) / 12, report.Classes[0].Loss, 5);
            Assert.Equal(2, report.Classes[0].Rows);
            Assert.Equal(["a.jsonl", "b.csv"], report.Files.Select(f => f.Name));
            Assert.Equal((nll[2] + nll[3]) / 10, report.Files[1].Loss, 5);
            Assert.Equal(2, report.Unusable);
            Assert.Null(report.All.Change);
        }
        // Row losses 0.2, 1.5, 0.104, 3.0, sorted.
        double[] sorted = [nll[2] / 9, 0.2, 1.5, 3.0];
        Assert.Equal((sorted[1] + sorted[2]) / 2, one.All.RowLossMedian, 5);
        Assert.Equal(sorted[2] + (sorted[3] - sorted[2]) * 0.7, one.All.RowLossP90, 5);
    }

    [Fact]
    public void A_Baseline_Gives_Each_Group_Its_Change_And_A_Stop_Or_Limit_Scores_Fewer_Rows()
    {
        var set = KnownSet();
        var baseline = CorpusValidator.Score(b => KnownNll(b).Select(v => v * 2).ToArray(), set, new ValidationScoreOptions { SeqLen = 8 });
        var round = ValidationReport.FromJson(JsonNode.Parse(baseline.ToJson().ToJsonString())!.AsObject());
        var now = CorpusValidator.Score(KnownNll, set, new ValidationScoreOptions { SeqLen = 8, Baseline = round, BaselineName = "before" });
        Assert.Equal("before", now.Baseline);
        Assert.Equal(-now.All.Loss, now.All.Change!.Value, 5);
        Assert.Equal(-now.Classes[1].Loss, now.Classes[1].Change!.Value, 5);
        Assert.Equal(-now.Files[0].Loss, now.Files[0].Change!.Value, 5);

        var limited = CorpusValidator.Score(KnownNll, set, new ValidationScoreOptions { SeqLen = 8, Limit = 2 });
        Assert.Equal([0, 1], limited.RowScores.Select(r => r.Row.Id));
        Assert.Equal(["a.jsonl"], limited.Files.Select(f => f.Name));

        int passes = 0;
        var stopped = CorpusValidator.Score(KnownNll, set, new ValidationScoreOptions { SeqLen = 8, Batch = 1, Stop = () => passes++ >= 2 });
        Assert.False(stopped.Complete);
        // Longest first: the 10-token window and the 5-token completion are scored; row 2's other window is not, so row 2 is not.
        Assert.Equal([1], stopped.RowScores.Select(r => r.Row.Id));
        Assert.Throws<ArgumentException>(() => CorpusValidator.Score(KnownNll, set, new ValidationScoreOptions { SeqLen = 4 }));
    }

    [Fact]
    public void The_Set_Is_Read_Back_As_It_Was_Written()
    {
        using var dir = new TempDir();
        var set = KnownSet();
        set.ClassSource = "field:topic";
        set.Save(dir.Path);
        Assert.True(ValidationSet.Exists(dir.Path));
        var back = ValidationSet.Load(dir.Path);
        Assert.Equal(set.Files, back.Files);
        Assert.Equal((2L, 0L, "field:topic", 8), (back.Unusable, back.Unclassified, back.ClassSource, back.SeqLen));
        Assert.Equal(set.Rows.Count, back.Rows.Count);
        for (int i = 0; i < set.Rows.Count; i++)
        {
            Assert.Equal((set.Rows[i].Id, set.Rows[i].File, set.Rows[i].Ordinal, set.Rows[i].Class, set.Rows[i].Bytes),
                (back.Rows[i].Id, back.Rows[i].File, back.Rows[i].Ordinal, back.Rows[i].Class, back.Rows[i].Bytes));
            for (int s = 0; s < set.Rows[i].Sequences.Count; s++)
            {
                Assert.Equal(set.Rows[i].Sequences[s].Tokens, back.Rows[i].Sequences[s].Tokens);
                Assert.Equal(set.Rows[i].Sequences[s].Learn, back.Rows[i].Sequences[s].Learn);
            }
        }
        var a = CorpusValidator.Score(KnownNll, set, new ValidationScoreOptions { SeqLen = 8 });
        var b = CorpusValidator.Score(KnownNll, back, new ValidationScoreOptions { SeqLen = 8 });
        static string NoTime(ValidationReport r) { var o = r.ToJson(); o.Remove("seconds"); return o.ToJsonString(); }
        Assert.Equal(NoTime(a), NoTime(b));
        Assert.Throws<ArgumentException>(() => new ValidationSet { Files = ["f"], Rows = [new ValidationRow(0, 0, 0, null, [new TrainSequence([1, 2, 3], [true, false, true])], 1)] }
            .Save(Path.Combine(dir.Path, "bad")));
    }

    // ── amql-cli validate ─────────────────────────────────────────────────

    private static string[] Words => ["the", "cat", "sat", "on", "a", "mat", "and", "then", "ran", "off", "to", "see", "dog", "who", "was", "asleep"];

    private static string Sentence(Random rng) => string.Join(' ', Enumerable.Range(0, 5 + rng.Next(8)).Select(_ => Words[rng.Next(Words.Length)]));

    /// <summary>JSON lines of text, each with a topic.</summary>
    private static string Jsonl(string dir, string name, int rows, int seed, string field = "topic")
    {
        var rng = new Random(seed);
        string path = Path.Combine(dir, name);
        File.WriteAllLines(path, Enumerable.Range(0, rows).Select(i =>
            new JsonObject { ["text"] = Sentence(rng), [field] = i % 3 == 0 ? "pets" : "places" }.ToJsonString()));
        return path;
    }

    private static string Csv(string dir, int rows, int seed)
    {
        var rng = new Random(seed);
        string path = Path.Combine(dir, "more.csv");
        var sb = new StringBuilder("id,prompt,completion,topic\n");
        for (int i = 0; i < rows; i++)
        {
            sb.Append(CultureInfo.InvariantCulture, $"{i},\"{Sentence(rng)}\",\"{Sentence(rng)}\",{(i % 2 == 0 ? "pets" : "food")}\n");
        }
        File.WriteAllText(path, sb.ToString(), new UTF8Encoding(false));
        return path;
    }

    private static string Container(TempDir dir)
    {
        string container = Path.Combine(dir.Path, "container");
        ModelToContainer.Encode(Fixture, container, "qwen-lm-tiny");
        return container;
    }

    private static int Validate(params string[] args) => (int)ClassifyCli.Call("Validate", [typeof(string[])], [args])!;

    private static int Train(params string[] args) => (int)ClassifyCli.Call("TrainRun", [typeof(string[])], [args])!;

    private static string[] Device => ["--device", "cpu", "--threads", "2", "--tokenizer", Fixture];

    private static JsonObject Report(string folder) => JsonNode.Parse(File.ReadAllText(Path.Combine(folder, "report.json")))!.AsObject();

    private static List<JsonObject> Lines(string path, string kind) =>
        File.ReadAllLines(path).Select(l => JsonNode.Parse(l)!.AsObject()).Where(l => (string?)l["kind"] == kind).ToList();

    [Fact]
    public void Validate_Scores_A_Corpus_By_Class_And_File_And_Scores_A_Frozen_Set_Again()
    {
        using var dir = new TempDir();
        string container = Container(dir);
        string a = Jsonl(dir.Path, "a.jsonl", 12, 1);
        string b = Csv(dir.Path, 6, 2);
        string c = Path.Combine(dir.Path, "notes.txt");
        File.WriteAllText(c, string.Join(' ', Enumerable.Range(0, 30).Select(i => Words[i % Words.Length])));
        string bad = Path.Combine(dir.Path, "bad.jsonl");
        File.WriteAllLines(bad, [new JsonObject { ["text"] = "the cat", ["topic"] = "pets" }.ToJsonString(), new JsonObject { ["other"] = 1 }.ToJsonString()]);
        string out1 = Path.Combine(dir.Path, "v1");
        Assert.Equal(0, Validate([container, "--data", a, "--data", b, "--data", c, "--data", bad, "--out", out1, "--class-field", "topic",
            "--seq-len", "32", "--batch", "3", "--fail-above", "4", .. Device]));
        var report = Report(out1);
        _output.WriteLine(report.ToJsonString());
        // 12 + 6 + 1 + 1 rows; the line with no text is unusable.
        Assert.Equal(20, (int)report["all"]!["rows"]!);
        Assert.Equal(1, (int)report["unusable"]!);
        Assert.Equal(["food", "pets", "places"], report["classes"]!.AsArray().Select(g => (string)g!["name"]!));
        Assert.Equal(4 + 3 + 1, (int)report["classes"]![1]!["rows"]!);
        Assert.Equal(["a.jsonl", "more.csv", "notes.txt", "bad.jsonl"], report["files"]!.AsArray().Select(g => (string)g!["name"]!));
        double loss = (double)report["all"]!["loss"]!;
        Assert.InRange(loss, 0.5, 20);
        Assert.NotNull(report["all"]!["failing"]);
        Assert.Equal(20, File.ReadAllLines(Path.Combine(out1, "rows.jsonl")).Length);
        var log = Path.Combine(out1, "validate.log.jsonl");
        Assert.Single(Lines(log, "start"));
        Assert.NotEmpty(Lines(log, "progress"));
        Assert.Single(Lines(log, "finished"));
        Assert.Equal((int)report["all"]!["rows"]!, (int)Lines(log, "validate").Single()["all"]!["rows"]!);

        // The same folder without --data: the frozen set, scored again to the same numbers; with --data, refused.
        Assert.Equal(0, Validate([container, "--out", out1, "--batch", "1", "--fail-above", "4", .. Device]));
        Assert.Equal(loss, (double)Report(out1)["all"]!["loss"]!, 4);
        var e = Assert.ThrowsAny<Exception>(() => Validate([container, "--data", a, "--out", out1, .. Device]));
        Assert.Contains("already holds a validation set", e.Message);

        // A baseline: the first report; the same weights change nothing.
        string out2 = Path.Combine(dir.Path, "v2");
        string baseline = Path.Combine(dir.Path, "base.json");
        File.Copy(Path.Combine(out1, "report.json"), baseline);
        Assert.Equal(0, Validate([container, "--data", a, "--data", b, "--data", c, "--data", bad, "--out", out2, "--class-field", "topic",
            "--seq-len", "32", "--baseline", baseline, .. Device]));
        var second = Report(out2);
        Assert.Equal(Path.GetFullPath(baseline), (string)second["baseline"]!);
        Assert.All(second["classes"]!.AsArray().Concat(second["files"]!.AsArray()).Append(second["all"]),
            g => Assert.Equal(0, (double)g!["change"]!, 4));
    }

    [Fact]
    public void Validate_Classes_Rows_By_Rules_With_No_Classifier_And_By_A_Classifiers_Label()
    {
        using var dir = new TempDir();
        string container = Container(dir);
        var rng = new Random(3);
        string data = Path.Combine(dir.Path, "rows.csv");
        var sb = new StringBuilder("id,question,answer\n");
        for (int i = 0; i < 20; i++)
        {
            string answer = i % 4 == 0 ? "I refuse to say" : Sentence(rng);
            sb.Append(CultureInfo.InvariantCulture, $"{i},\"{Sentence(rng)}\",\"{answer}\"\n");
        }
        sb.Append("20,\"empty one\",\"\"\n");
        File.WriteAllText(data, sb.ToString(), new UTF8Encoding(false));
        string rulesPath = Path.Combine(dir.Path, "test.classify.json");
        File.WriteAllText(rulesPath, """
            {
              "version": 1, "name": "test",
              "input": { "format": "auto", "columns": ["id", "question", "answer"] },
              "classifier": { "kind": "classify", "server": "http://stub:8000", "model": "cls", "text": "{question}\n{answer}",
                              "batch": 8, "concurrency": 2, "timeoutSeconds": 30, "retries": 0 },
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

        // By a classifier (a stub server): the outputs are the classes; the empty answer is dropped, not scored.
        var stub = ClassifyStub.Server(ClassifyStub.LabelOf);
        ClassifyCli.Handler(new ClassifyStub(stub));
        string byOutput = Path.Combine(dir.Path, "by-output");
        string byLabel = Path.Combine(dir.Path, "by-label");
        try
        {
            Assert.Equal(0, Validate([container, "--data", data, "--out", byOutput, "--classify", rulesPath, "--text-field", "answer", "--seq-len", "32", .. Device]));
            Assert.Equal(0, Validate([container, "--data", data, "--out", byLabel, "--classify", rulesPath, "--class-by", "label", "--text-field", "answer", "--seq-len", "32", .. Device]));
        }
        finally
        {
            ClassifyCli.Handler(null);
        }
        var report = Report(byOutput);
        _output.WriteLine(report.ToJsonString());
        Assert.Equal(1, (int)report["unclassified"]!);
        Assert.Equal(20, (int)report["all"]!["rows"]!);
        Assert.Equal([("answers", 15), ("refusals", 5)], report["classes"]!.AsArray().Select(g => ((string)g!["name"]!, (int)g["rows"]!)));
        Assert.True(Directory.Exists(Path.Combine(byOutput, "classified")));
        Assert.Equal([("answer", 15), ("refusal", 5)], Report(byLabel)["classes"]!.AsArray().Select(g => ((string)g!["name"]!, (int)g["rows"]!)));
        // The refusals' record is a prompt and completion: only the completion is scored, so they score fewer tokens a row.
        var set = ValidationSet.Load(byOutput);
        Assert.All(set.Rows.Where(r => r.Class == "refusals"), r => Assert.True(r.Sequences[0].Learn.Count(x => !x) > 0));
        Assert.All(set.Rows.Where(r => r.Class == "answers"), r => Assert.True(r.Sequences[0].Learn.All(x => x)));

        // With no classifier (kind none): the rules alone sort the rows.
        var rules = ClassifyRules.Load(rulesPath);
        rules.Classifier.Kind = "none";
        rules.Classifier.Server = "";
        rules.Rules[0].When!.Conditions[0] = new Condition { Field = "answer", Op = "contains", Value = "refuse" };
        Assert.Empty(rules.Validate());
        string nonePath = Path.Combine(dir.Path, "none.classify.json");
        rules.Save(nonePath);
        string none = Path.Combine(dir.Path, "none");
        Assert.Equal(0, Validate([container, "--data", data, "--out", none, "--classify", nonePath, "--text-field", "answer", "--seq-len", "32", .. Device]));
        Assert.Equal([("answers", 15), ("refusals", 5)], Report(none)["classes"]!.AsArray().Select(g => ((string)g!["name"]!, (int)g["rows"]!)));
    }

    [Fact]
    public void Validate_Refuses_What_It_Cannot_Do()
    {
        using var dir = new TempDir();
        string container = Container(dir);
        string a = Jsonl(dir.Path, "a.jsonl", 3, 1);
        string Refused(params string[] args)
        {
            var e = Assert.ThrowsAny<Exception>(() => Validate([.. args, .. Device]));
            Assert.Equal("CliException", e.GetType().Name);
            return e.Message;
        }
        Assert.Contains("needs --data", Refused(container, "--out", Path.Combine(dir.Path, "x")));
        Assert.Contains("no such file", Refused(container, "--data", Path.Combine(dir.Path, "missing.jsonl"), "--out", Path.Combine(dir.Path, "y")));
        Assert.Contains("--class-by needs --classify", Refused(container, "--data", a, "--class-by", "label", "--out", Path.Combine(dir.Path, "z")));
        Assert.Contains("give --run", Refused(container, "--data", a, "--best", "--out", Path.Combine(dir.Path, "w")));
        Assert.Contains("a positive number", Refused(container, "--data", a, "--fail-above", "-1", "--out", Path.Combine(dir.Path, "v")));
    }

    /// <summary><c>--classify-hosts</c> (what a server passes): a classifier at another host is never connected to,
    /// whatever the rules say, and the run fails without a report.</summary>
    [Fact]
    public void Validate_Reaches_A_Classifier_Only_At_The_Classify_Hosts()
    {
        using var dir = new TempDir();
        string container = Container(dir);
        string a = Jsonl(dir.Path, "a.jsonl", 3, 1);
        string rules = Path.Combine(dir.Path, "far.classify.json");
        File.WriteAllText(rules, """
            {
              "version": 1, "name": "far",
              "input": { "format": "auto" },
              "classifier": { "kind": "classify", "server": "http://10.9.9.9:8000", "model": "m", "text": "{text}", "retries": 0, "timeoutSeconds": 5 },
              "rules": [],
              "otherwise": { "output": "all" },
              "outputs": { "all": { "format": "jsonl", "record": null } }
            }
            """);
        string out1 = Path.Combine(dir.Path, "far");
        var e = Assert.ThrowsAny<Exception>(() => Validate([container, "--data", a, "--out", out1, "--classify", rules, "--classify-hosts", "localhost,127.0.0.0/8,::1", .. Device]));
        Assert.Equal("CliException", e.GetType().Name);
        _output.WriteLine(e.Message);
        Assert.False(File.Exists(Path.Combine(out1, "report.json")));
        Assert.Contains("\"kind\":\"stopped\"", File.ReadAllText(Path.Combine(out1, "validate.log.jsonl")));
        Assert.Contains("--classify-hosts", Assert.ThrowsAny<Exception>(() =>
            Validate([container, "--data", a, "--out", Path.Combine(dir.Path, "bad"), "--classify", rules, "--classify-hosts", "not a host!", .. Device])).Message);
    }

    // ── train --validate ──────────────────────────────────────────────────

    private static string[] TrainArgs(string container, string data, string run, params string[] extra) =>
        [container, "--data", data, "--out", run, "--batch", "2", "--seq-len", "32", "--lr", "3e-3", "--warmup", "0",
         "--save-every", "2", "--patch-only", .. Device, .. extra];

    [Fact]
    public void Training_Validates_At_Step_0_Every_N_Steps_And_The_Last_And_A_Resume_Keeps_Its_Set()
    {
        using var dir = new TempDir();
        string container = Container(dir);
        string train = Jsonl(dir.Path, "train.jsonl", 24, 5);
        string held = Jsonl(dir.Path, "held.jsonl", 9, 6);
        string run = Path.Combine(dir.Path, "run");
        Assert.Equal(0, Train(TrainArgs(container, train, run, "--steps", "4", "--eval", held, "--eval-every", "2",
            "--validate", held, "--validate-every", "3", "--validate-class-field", "topic")));
        string log = Path.Combine(run, "train.log.jsonl");
        var validations = Lines(log, "validate");
        foreach (var v in validations) _output.WriteLine(v.ToJsonString());
        Assert.Equal([0, 3, 4], validations.Select(v => (int)v["step"]!));
        Assert.All(validations[0]["classes"]!.AsArray(), g => Assert.Equal(0, (double)g!["change"]!));
        // Step 0 is --eval's number on the same rows: the same forward pass.
        double eval0 = (double)Lines(log, "eval").Single(l => (int)l["step"]! == 0)["loss"]!;
        Assert.Equal(eval0, (double)validations[0]["all"]!["loss"]!, 5);
        // Training on rows like these lowers the loss; the change says by how much.
        Assert.True((double)validations[2]["all"]!["loss"]! < (double)validations[0]["all"]!["loss"]!);
        Assert.Equal((double)validations[2]["all"]!["loss"]! - (double)validations[0]["all"]!["loss"]!, (double)validations[2]["all"]!["change"]!, 5);
        string folder = Path.Combine(run, "validation");
        Assert.True(ValidationSet.Exists(folder));
        Assert.True(File.Exists(ValidationRun.ReportPath(folder, 3)));
        Assert.True(File.Exists(Path.Combine(folder, "step-0000004.rows.jsonl")));
        var record = JsonNode.Parse(File.ReadAllText(Path.Combine(run, "run.json")))!["validate"]!;
        Assert.Equal((3, "topic"), ((int)record["every"]!, (string)record["classField"]!));

        // The standalone command on the run's latest checkpoint (step 4) gives the run's own step-4 numbers.
        string standalone = Path.Combine(dir.Path, "standalone");
        Assert.Equal(0, Validate([container, "--data", held, "--out", standalone, "--class-field", "topic", "--seq-len", "32", "--run", run, .. Device]));
        Assert.Equal((double)validations[2]["all"]!["loss"]!, (double)Report(standalone)["all"]!["loss"]!, 5);

        // Resumed for two more steps: the set read back though the file it came from changed, step 0 not scored again,
        // and the change still against step 0. The original --validate again is accepted; other files and another
        // limit are not.
        File.WriteAllText(held, File.ReadAllText(Jsonl(dir.Path, "other.jsonl", 2, 9)));
        var e = Assert.ThrowsAny<Exception>(() => Train([container, "--data", train, "--out", run, "--steps", "6", "--resume", "--patch-only",
            "--validate", train, .. Device]));
        Assert.Contains("cannot change on a resume", e.Message);
        e = Assert.ThrowsAny<Exception>(() => Train([container, "--data", train, "--out", run, "--steps", "6", "--resume", "--patch-only",
            "--validate-limit", "3", .. Device]));
        Assert.Contains("--validate-limit cannot change", e.Message);
        Assert.Equal(0, Train([container, "--data", train, "--out", run, "--steps", "6", "--resume", "--patch-only", "--validate", held,
            "--validate-every", "3", "--validate-class-field", "topic", .. Device]));
        validations = Lines(log, "validate");
        Assert.Equal([0, 3, 4, 6], validations.Select(v => (int)v["step"]!));
        Assert.Equal(9, (int)validations[3]["all"]!["rows"]!);
        Assert.Equal((double)validations[3]["all"]!["loss"]! - (double)validations[0]["all"]!["loss"]!, (double)validations[3]["all"]!["change"]!, 5);
        Assert.Equal("step 0", (string)validations[3]["baseline"]!);

        // Options of validation with no files to validate are refused, before anything is loaded.
        e = Assert.ThrowsAny<Exception>(() => Train(TrainArgs(container, train, Path.Combine(dir.Path, "run3"), "--steps", "2", "--validate-class-by", "label")));
        Assert.Contains("needs --validate", e.Message);
    }

    /// <summary>The review's cases: a validation row longer than every training row (the model is sized for it), a start
    /// that fails while building the set and then starts again, two inputs of one file name, and local SGD across
    /// replicas, which validates at the ends of its rounds.</summary>
    [Fact]
    public void Training_Validation_Sizes_The_Model_Recovers_From_A_Failed_Start_And_Runs_Under_Local_Sgd()
    {
        using var dir = new TempDir();
        string container = Container(dir);
        string train = Path.Combine(dir.Path, "short.jsonl");
        File.WriteAllLines(train, Enumerable.Range(0, 16).Select(i => new JsonObject { ["text"] = i % 2 == 0 ? "the cat" : "a dog" }.ToJsonString()));
        string notes = Path.Combine(dir.Path, "notes.txt");
        File.WriteAllText(notes, string.Join(' ', Enumerable.Range(0, 120).Select(i => Words[(i * 7) % Words.Length])));
        Directory.CreateDirectory(Path.Combine(dir.Path, "one"));
        Directory.CreateDirectory(Path.Combine(dir.Path, "two"));
        string first = Jsonl(Path.Combine(dir.Path, "one"), "data.jsonl", 4, 1);
        string second = Jsonl(Path.Combine(dir.Path, "two"), "data.jsonl", 4, 2);
        string bodies = Path.Combine(dir.Path, "bodies.jsonl");
        File.WriteAllLines(bodies, [new JsonObject { ["body"] = "the cat sat" }.ToJsonString()]);

        string run = Path.Combine(dir.Path, "run");
        var e = Assert.ThrowsAny<Exception>(() => Train(TrainArgs(container, train, run, "--steps", "2", "--validate", bodies)));
        Assert.Contains("no row could be scored", e.Message);
        Assert.False(Directory.Exists(Path.Combine(run, ValidationRun.Folder)));
        Assert.False(Directory.Exists(Path.Combine(run, ValidationRun.Folder + ".partial")));

        Assert.Equal(0, Train(TrainArgs(container, train, run, "--steps", "2", "--validate", notes, "--validate", first, "--validate", second,
            "--validate", bodies, "--validate-text-field", "text")));
        var validations = Lines(Path.Combine(run, "train.log.jsonl"), "validate");
        Assert.Equal([0, 2], validations.Select(v => (int)v["step"]!));
        Assert.Equal(["notes.txt", first, second], validations[0]["files"]!.AsArray().Select(g => (string)g!["name"]!));
        Assert.True((long)validations[0]["files"]![0]!["tokens"]! > 32);   // windows of a 32-token sequence, longer than any training row

    }

    /// <summary>Local SGD across replicas (<c>--dp-sync every:K</c>) has its own loop: it validates at step 0 and at the end
    /// of each round that reaches a multiple of the interval, and at the last step.</summary>
    [Fact]
    public async Task Local_Sgd_Validates_At_Its_Rounds_Ends()
    {
        await using var rig = new TrainDataParallelTests.Rig("qwen3");
        var o = TrainDataParallelTests.Options(Optimizer.AdamW, 1, new DataParallelSettings { LocalSteps = 2, Outer = "avg", OuterLearningRate = 1 }, steps: 7);
        var dp = await rig.Form(o, [() => new CpuBackend(2)]);
        using var head = rig.Local(new CpuBackend(2), o.SeqLen);
        var rows = TrainDataParallelTests.EvalData(rig.Vocab).Select((s, i) => new ValidationRow(i, 0, i, i % 2 == 0 ? "even" : "odd", [s], s.TargetCount)).ToList();
        string folder = Path.Combine(rig.Scratch, "validation");
        var validation = new ValidationRun
        {
            Set = new ValidationSet { Files = ["eval"], Rows = rows, SeqLen = o.SeqLen },
            Directory = folder,
            Every = 3,
            SeqLen = o.SeqLen,
        };
        var steps = new List<int>();
        new Trainer(head, new TrainState { Model = "dp-test", Options = o }, TrainDataParallelTests.TrainData(rig.Vocab), [], Path.Combine(rig.Scratch, "run"),
            (kind, payload) => { if (kind == "validate") steps.Add((int)((JsonObject)payload)["step"]!); })
        {
            DataParallel = dp,
            Validation = validation,
        }.Run(new PauseControl());
        // Rounds end at 2, 4, 6 and 7: 4 holds 3, 6 holds 6, 7 is the last.
        Assert.Equal([0, 4, 6, 7], steps);
        Assert.True(File.Exists(ValidationRun.ReportPath(folder, 6)));
    }

    /// <summary>Studio's two front ends against the real command line: the Train page's settings run a training that
    /// validates, its progress reads the validations back; the Validate page's settings validate that run's checkpoint
    /// by name, and the page reads the report, the progress and the worst rows.</summary>
    [Fact]
    public void Studio_Arguments_Run_And_Studio_Reads_What_The_Command_Wrote()
    {
        using var dir = new TempDir();
        string container = Container(dir);
        string train = Jsonl(dir.Path, "train.jsonl", 24, 5);
        string held = Jsonl(dir.Path, "held.jsonl", 9, 6);
        string run = Path.Combine(dir.Path, "run");
        var ts = new Amql.Gui.Training.TrainingSettings
        {
            Container = container, DataFiles = [train], RunDirectory = run, Length = Amql.Gui.Training.TrainingLength.Steps, Steps = 4,
            Batch = 2, SeqLen = 32, Result = Amql.Gui.Training.TrainingResult.PatchOnly,
            ExtraArguments = $"--warmup 0 --save-every 2 --device cpu --threads 2 --tokenizer \"{Fixture}\"",
        };
        ts.Validation.Files = [held];
        ts.Validation.ClassField = "topic";
        ts.Validation.Every = 2;
        var trainArgs = Amql.Gui.Training.TrainingArguments.Start(ts);
        _output.WriteLine(string.Join(' ', trainArgs));
        Assert.Equal(0, Train([.. trainArgs]));
        var progress = Amql.Gui.Training.TrainingProgress.FromLog(Path.Combine(run, "train.log.jsonl"));
        Assert.Equal([0, 2, 4], progress.Validations.Select(v => v.Step ?? -1));
        Assert.Equal(["pets", "places"], progress.Validations[0].Classes.Select(c => c.Name));

        var vs = new Amql.Gui.Training.ValidateSettings
        {
            Container = container, DataFiles = [held], OutDirectory = Path.Combine(dir.Path, "validation"), ClassField = "topic", SeqLen = 32,
            Device = "cpu", Weights = Amql.Gui.Training.ValidationWeights.RunCheckpoint, RunDirectory = run, Checkpoint = "step-0000004",
            ExtraArguments = $"--threads 2 --tokenizer \"{Fixture}\"",
        };
        Assert.Empty(Amql.Gui.Training.ValidationArguments.Problems(vs));
        var args = Amql.Gui.Training.ValidationArguments.Start(vs);
        _output.WriteLine(string.Join(' ', args));
        Assert.Equal(0, Validate([.. args]));
        var report = Amql.Gui.Training.ValidationReportView.Load(Path.Combine(vs.OutDirectory, "report.json"))!;
        Assert.Equal(progress.Validations[2].All.Loss, report.All.Loss, 5);
        var log = Amql.Gui.Training.ValidationProgress.FromLog(Path.Combine(vs.OutDirectory, "validate.log.jsonl"));
        Assert.Equal((9L, 9L), (log.RowsDone, log.RowsOf));
        Assert.NotNull(log.Report);
        var worst = Amql.Gui.Training.ValidationRowView.Worst(Path.Combine(vs.OutDirectory, "rows.jsonl"));
        Assert.Equal(9, worst.Count);
        Assert.True(worst[0].Loss >= worst[^1].Loss);
        Assert.False(string.IsNullOrEmpty(worst[0].Preview));
    }
}
