using System.Text.Json;
using System.Text.Json.Serialization;
using Amql.Gui.Training;

namespace Amql.Tests;

/// <summary>
/// The Train page's "Classify plain data during training with another model" without its UI
/// (src/Amql.Gui/Training/TrainingModel.cs and TrainingHistory.cs, compiled into this project): the arguments its
/// settings become, every problem it reports, the classify log line, the settings JSON old and new, the description
/// of plain data and of rules, and the Train page's history of configurations.
/// </summary>
public sealed class StudioTrainingClassifyTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-studio-classify-" + Guid.NewGuid().ToString("N"));

    public StudioTrainingClassifyTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (IOException)
        {
        }
    }

    private string File_(string name, string text)
    {
        string path = Path.Combine(_dir, name);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, text);
        return path;
    }

    private const string RulesJson = """
        {
          "version": 1,
          "name": "keep questions",
          "input": { "format": "auto" },
          "classifier": { "kind": "classify", "server": "http://127.0.0.1:9", "model": "file-model", "text": "{question}\n{answer}" },
          "rules": [ { "name": "bad", "when": { "all": [ { "field": "label", "op": "equals", "value": "bad" } ] }, "then": { "output": null } } ],
          "otherwise": { "output": "keep" },
          "outputs": {
            "keep": { "format": "jsonl", "record": { "prompt": "{question}", "completion": "{answer}" }, "train": true },
            "all": { "format": "csv", "record": null }
          }
        }
        """;

    private string Rules(string text = RulesJson, string name = "r.classify.json") => File_(name, text);

    private string Data() => File_("plain.jsonl", "{\"question\":\"q1\",\"answer\":\"a1\"}\n{\"question\":\"q2\",\"answer\":\"a2\"}\n");

    /// <summary>A run on this computer that classifies plain data, with nothing wrong.</summary>
    private TrainingSettings Valid()
    {
        string container = Path.Combine(_dir, "model-a");
        Directory.CreateDirectory(container);
        File.WriteAllText(Path.Combine(container, "index.json"), "{}");
        return new TrainingSettings
        {
            Container = container,
            DataFile = Data(),
            RunDirectory = Path.Combine(_dir, "runs", "one"),
            Length = TrainingLength.Steps,
            Steps = 100,
            Classify = new ClassifyTrainingSettings { Enabled = true, Server = "http://10.0.0.2:8000", Model = "jev-1", RulesFile = Rules() },
        };
    }

    private static List<string> Problems(TrainingSettings s) => TrainingArguments.Problems(s);

    private static void HasProblem(TrainingSettings s, string words)
    {
        var problems = Problems(s);
        Assert.True(problems.Any(p => p.Contains(words, StringComparison.Ordinal)),
            $"expected a problem with \"{words}\", got:{Environment.NewLine}{string.Join(Environment.NewLine, problems)}");
    }

    // ── arguments ───────────────────────────────────────────────────────────

    [Fact]
    public void Start_ClassifyAtDefaults_NamesRulesServerAndModelOnly()
    {
        var s = new TrainingSettings
        {
            Container = "c", DataFile = "d.csv", RunDirectory = "runs/x", Length = TrainingLength.Steps, Steps = 50,
            Classify = new ClassifyTrainingSettings { Enabled = true, Server = "http://h:1", Model = "m", RulesFile = "r.classify.json" },
        };
        Assert.Equal(new[]
        {
            "c", "--data", "d.csv", "--out", "runs/x", "--steps", "50",
            "--classify", "r.classify.json", "--classify-server", "http://h:1", "--classify-model", "m",
        }, TrainingArguments.Start(s));
    }

    [Fact]
    public void Start_ClassifyAwayFromDefaults_AddsReadAhead_AndTheOverrides()
    {
        var s = new TrainingSettings
        {
            Container = "c", DataFile = "d.csv", RunDirectory = "runs/x", Length = TrainingLength.Steps,
            Classify = new ClassifyTrainingSettings
            {
                Enabled = true, Server = " http://h:1 ", Model = " m ", RulesFile = " r.classify.json ", ReadAhead = 100, Batch = 8, Concurrency = 2,
            },
        };
        var a = TrainingArguments.Start(s);
        int i = a.IndexOf("--classify-ahead");
        Assert.True(i > 0);
        Assert.Equal("100", a[i + 1]);
        Assert.Equal("r.classify.json", a[a.IndexOf("--classify") + 1]);
        Assert.Equal("http://h:1", a[a.IndexOf("--classify-server") + 1]);
        Assert.Equal("m", a[a.IndexOf("--classify-model") + 1]);
        Assert.True(TrainingArguments.ClassifyOverridesPassed);
        Assert.Equal("8", a[a.IndexOf("--classify-batch") + 1]);
        Assert.Equal("2", a[a.IndexOf("--classify-concurrency") + 1]);
        Assert.DoesNotContain("--batch", a);
        Assert.DoesNotContain("--concurrency", a);
    }

    [Fact]
    public void Start_ServerId_TakesTheResolvedAddress_AndWithoutOneLeavesTheServerOut()
    {
        var s = new TrainingSettings
        {
            Container = "c", DataFile = "d.csv", RunDirectory = "r", Length = TrainingLength.Steps,
            Classify = new ClassifyTrainingSettings { Enabled = true, Server = "local", Model = "m", RulesFile = "x.classify.json" },
        };
        Assert.DoesNotContain("--classify-server", TrainingArguments.Start(s));
        s.Classify.ServerUrl = "http://127.0.0.1:8080";
        var a = TrainingArguments.Start(s);
        Assert.Equal("http://127.0.0.1:8080", a[a.IndexOf("--classify-server") + 1]);
        Assert.DoesNotContain("local", a);
    }

    [Fact]
    public void Start_ClassifyOff_AddsNothing_HoweverItIsFilledIn()
    {
        var s = new TrainingSettings
        {
            Container = "c", DataFile = "d.jsonl", RunDirectory = "r",
            Classify = new ClassifyTrainingSettings { Enabled = false, Server = "http://h:1", Model = "m", RulesFile = "x", ReadAhead = 5, Batch = 3 },
        };
        Assert.Equal(new[] { "c", "--data", "d.jsonl", "--out", "r", "--epochs", "3" }, TrainingArguments.Start(s));
    }

    [Fact]
    public void Start_Classify_NeverMixesTheFiles()
    {
        var s = new TrainingSettings
        {
            Container = "c", DataFiles = ["a.csv", "b.csv"], RunDirectory = "r", Length = TrainingLength.Steps, MixData = true,
            Classify = new ClassifyTrainingSettings { Enabled = true, Server = "http://h:1", Model = "m", RulesFile = "x.classify.json" },
        };
        Assert.DoesNotContain("--data-mix", TrainingArguments.Start(s));
        s.Classify.Enabled = false;
        Assert.Contains("--data-mix", TrainingArguments.Start(s));
    }

    [Fact]
    public void ApiKey_NeverReachesTheCommandLine()
    {
        var s = Valid();
        string line = TrainingArguments.CommandLine(TrainingArguments.Start(s));
        Assert.DoesNotContain("api-key", line, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("AMQL_CLASSIFY_API_KEY", line, StringComparison.Ordinal);
    }

    // ── problems ────────────────────────────────────────────────────────────

    [Fact]
    public void Problems_ValidClassifiedRun_HasNone()
    {
        Assert.Empty(Problems(Valid()));
    }

    [Fact]
    public void Problems_ServerAndModelChosenHere_OverrideTheRulesFiles()
    {
        // The rules file names no server or model: what the card chooses is what is checked.
        var s = Valid();
        s.Classify.RulesFile = Rules(RulesJson.Replace("\"server\": \"http://127.0.0.1:9\", \"model\": \"file-model\",", ""), "bare.classify.json");
        Assert.Empty(Problems(s));
    }

    [Fact]
    public void Problems_NoRulesFile()
    {
        var s = Valid();
        s.Classify.RulesFile = "";
        HasProblem(s, "Choose the rules file");
    }

    [Fact]
    public void Problems_RulesFileMissing()
    {
        var s = Valid();
        s.Classify.RulesFile = Path.Combine(_dir, "nope.classify.json");
        HasProblem(s, "The rules file does not exist");
    }

    [Fact]
    public void Problems_RulesFileDamaged()
    {
        var s = Valid();
        s.Classify.RulesFile = Rules("{ not json", "bad.classify.json");
        HasProblem(s, "does not load");
    }

    [Fact]
    public void Problems_RulesThatDoNotFitTheData_ArePassedThrough()
    {
        var s = Valid();
        s.Classify.RulesFile = Rules(RulesJson.Replace("{question}\\n{answer}", "{missing}"), "cols.classify.json");
        var problems = Problems(s);
        Assert.Contains(problems, p => p.Contains("missing", StringComparison.Ordinal));
    }

    [Fact]
    public void Problems_NoOutputTrains()
    {
        var s = Valid();
        s.Classify.RulesFile = Rules(RulesJson.Replace("\"train\": true", "\"train\": false"), "notrain.classify.json");
        HasProblem(s, "mark no output for training");
    }

    [Fact]
    public void Problems_NoServer()
    {
        var s = Valid();
        s.Classify.Server = "";
        HasProblem(s, "Choose the server");
    }

    [Fact]
    public void Problems_ServerIdNotResolved()
    {
        var s = Valid();
        s.Classify.Server = "a-server-removed-since";
        HasProblem(s, "is not one Studio knows");
        s.Classify.ServerUrl = "http://10.0.0.3:8000";
        Assert.Empty(Problems(s));
    }

    [Fact]
    public void Problems_RulesThatAskNoClassifier_NeedNoServerNorModel_AndSayWhatTheyDo()
    {
        var s = Valid();
        string none = RulesJson
            .Replace("{ \"kind\": \"classify\", \"server\": \"http://127.0.0.1:9\", \"model\": \"file-model\", \"text\": \"{question}\\n{answer}\" }", "{ \"kind\": \"none\" }")
            .Replace("{ \"field\": \"label\", \"op\": \"equals\", \"value\": \"bad\" }", "{ \"field\": \"chars:answer\", \"op\": \">\", \"value\": 100 }")
            .Replace("\"train\": true }", "\"train\": true, \"heldOut\": { \"share\": 0.1 } }");
        Assert.Contains("\"none\"", none);
        s.Classify.RulesFile = Rules(none, "none.classify.json");
        s.Classify.Server = "";
        s.Classify.Model = "";
        Assert.Empty(Problems(s));

        string described = TrainingData.DescribeRules(Amql.Classify.ClassifyRules.Load(s.Classify.RulesFile));
        Assert.Contains("No classifier (kind none): no server or model is used", described);
        Assert.Contains("A share of 0.1 is held out into keep-heldout, never trained on.", described);

        // The same rules asking a classifier still need both.
        s.Classify.RulesFile = Rules();
        HasProblem(s, "Choose the server");
        HasProblem(s, "Choose the model that classifies");
    }

    [Fact]
    public void Problems_NoModel()
    {
        var s = Valid();
        s.Classify.Model = " ";
        HasProblem(s, "Choose the model that classifies");
    }

    [Fact]
    public void Problems_Epochs_SaysWhy()
    {
        var s = Valid();
        s.Length = TrainingLength.Epochs;
        HasProblem(s, "not known until the classifier has seen them all");
    }

    [Fact]
    public void Problems_WithATeacher()
    {
        var s = Valid();
        s.Teacher = Path.Combine(_dir, "model-a");
        HasProblem(s, "cannot be combined");
    }

    [Fact]
    public void Problems_OnARemoteServer()
    {
        var s = Valid();
        s.Target = "some-server";
        HasProblem(s, "for runs on this computer for now");
    }

    [Fact]
    public void Problems_WithDevices()
    {
        var s = Valid();
        s.TpLocal = "0,1";
        HasProblem(s, "trains on one device: leave Devices empty");
    }

    [Fact]
    public void Problems_ReadAheadBatchAndConcurrencyOutOfRange()
    {
        var s = Valid();
        s.Classify.ReadAhead = 0;
        s.Classify.Batch = 0;
        s.Classify.Concurrency = 65;
        HasProblem(s, "Read-ahead must be at least 1 row.");
        HasProblem(s, "Rows a request is 1 to 1024");
        HasProblem(s, "Requests at once is 1 to 64");
        s.Classify.ReadAhead = 1;
        s.Classify.Batch = 1024;
        s.Classify.Concurrency = 1;
        Assert.Empty(Problems(s));
    }

    [Fact]
    public void Problems_ClassifyOff_ChecksNothingOfIt()
    {
        var s = Valid();
        s.Classify = new ClassifyTrainingSettings { Enabled = false, RulesFile = "nope" };
        s.Length = TrainingLength.Epochs;
        Assert.Empty(Problems(s));
    }

    // ── the log ─────────────────────────────────────────────────────────────

    [Fact]
    public void ClassifyLine_IsParsed_AndShownByProgress()
    {
        var e = TrainLog.Parse("""{"kind":"classify","step":12,"rowsRead":5000,"kept":3100,"dropped":1800,"failed":100,"rowsPerSecond":412.5,"waitedSeconds":7.25,"finished":false,"time":"2026-12-20T14:00:00Z"}""");
        Assert.NotNull(e);
        Assert.Equal("classify", e!.Kind);
        Assert.Equal(12, e.Step);
        Assert.Equal(5000, e.RowsRead);
        Assert.Equal(3100, e.Kept);
        Assert.Equal(1800, e.Dropped);
        Assert.Equal(100, e.Failed);
        Assert.Equal(412.5, e.RowsPerSecond);
        Assert.Equal(7.25, e.WaitedSeconds);
        Assert.False(e.Finished);

        var p = new TrainingProgress();
        Assert.False(p.Classifying);
        Assert.Equal("", p.ClassifySummary);
        p.Apply(new TrainLogEvent("start", 0) { Steps = 100 });
        p.Apply(e);
        Assert.True(p.Classifying);
        Assert.Equal(5000, p.ClassifyRowsRead);
        Assert.Equal(3100, p.ClassifyKept);
        Assert.Equal(1800, p.ClassifyDropped);
        Assert.Equal(100, p.ClassifyFailed);
        Assert.Equal(412.5, p.ClassifyRowsPerSecond);
        Assert.Equal(7.25, p.ClassifyWaitedSeconds);
        Assert.False(p.ClassifyFinished);
        Assert.Equal(0, p.Step);       // a classify line does not move the step
        Assert.Contains("5,000 rows read", p.ClassifySummary);
        Assert.Contains("3,100 kept for training", p.ClassifySummary);
        Assert.Contains("412 rows a second", p.ClassifySummary);
        Assert.Contains("the trainer waited 7 s for data", p.ClassifySummary);

        // The last line wins; a field a line leaves out keeps the earlier value.
        p.Apply(TrainLog.Parse("""{"kind":"classify","step":40,"rowsRead":9000,"kept":6000,"finished":true}""")!);
        Assert.Equal(9000, p.ClassifyRowsRead);
        Assert.Equal(6000, p.ClassifyKept);
        Assert.Equal(1800, p.ClassifyDropped);
        Assert.True(p.ClassifyFinished);
        Assert.Contains("(all of them)", p.ClassifySummary);
        Assert.DoesNotContain("rows a second", p.ClassifySummary);

        // What the trainer writes besides: rows kept that gave no sequence, and notes.
        p.Apply(TrainLog.Parse("""{"kind":"classify","step":41,"unusable":3,"sequences":5997}""")!);
        Assert.Equal(3, p.ClassifyUnusable);
        Assert.Contains("3 kept but unusable", p.ClassifySummary);
        Assert.Null(p.ClassifyExactDuplicates);
        Assert.Equal("", p.ClassifyDuplicates);

        // Rules that look for duplicates carry their counts (null when they do not); they are among the rows dropped.
        var dup = TrainLog.Parse("""{"kind":"classify","step":42,"rowsRead":9500,"dropped":2100,"exactDuplicates":250,"fuzzyDuplicates":40}""")!;
        Assert.Equal(250, dup.ExactDuplicates);
        Assert.Equal(40, dup.FuzzyDuplicates);
        Assert.Null(TrainLog.Parse("""{"kind":"classify","step":42,"exactDuplicates":null}""")!.ExactDuplicates);
        p.Apply(dup);
        Assert.Equal(250, p.ClassifyExactDuplicates);
        Assert.Contains("2,100 dropped (250 exact and 40 fuzzy duplicates)", p.ClassifySummary);
        p.Apply(TrainLog.Parse("""{"kind":"classify-note","step":41,"message":"the classifier answered again"}""")!);
        Assert.Equal("Classifier: the classifier answered again", p.Notes[^1]);
    }

    [Fact]
    public void ClassifyLines_InALogFile_ReachProgress()
    {
        string log = File_("run/" + TrainLog.FileName,
            """{"kind":"start","step":0,"steps":10}""" + "\n" +
            """{"kind":"classify","step":0,"rowsRead":10,"kept":4,"dropped":5,"failed":1,"rowsPerSecond":2,"waitedSeconds":0,"finished":false}""" + "\n" +
            """{"kind":"step","step":1,"loss":2.5,"seconds":1,"tokens":100}""" + "\n");
        var p = TrainingProgress.FromLog(log);
        Assert.True(p.Classifying);
        Assert.Equal(4, p.ClassifyKept);
        Assert.Equal(1, p.Step);
    }

    // ── settings JSON ───────────────────────────────────────────────────────

    private static readonly JsonSerializerOptions AppJson = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true,
    };

    [Fact]
    public void Settings_RoundTrip_WithClassify()
    {
        var s = Valid();
        s.Classify.ReadAhead = 77;
        s.Classify.Batch = 16;
        s.Classify.ServerUrl = "http://not-saved:1";
        string json = JsonSerializer.Serialize(s, AppJson);
        Assert.DoesNotContain("not-saved", json);
        var back = JsonSerializer.Deserialize<TrainingSettings>(json, AppJson)!;
        Assert.True(back.Classify.Enabled);
        Assert.Equal(s.Classify.Server, back.Classify.Server);
        Assert.Equal("jev-1", back.Classify.Model);
        Assert.Equal(s.Classify.RulesFile, back.Classify.RulesFile);
        Assert.Equal(77, back.Classify.ReadAhead);
        Assert.Equal(16, back.Classify.Batch);
        Assert.Null(back.Classify.Concurrency);
        Assert.Null(back.Classify.ServerUrl);
        s.Classify.ServerUrl = null;
        Assert.Equal(TrainingArguments.Start(s), TrainingArguments.Start(back));
    }

    [Fact]
    public void Settings_SavedBeforeClassify_StillLoad_WithItOff()
    {
        const string old = """{ "container": "c", "dataFiles": ["d.jsonl"], "runDirectory": "r", "length": 0, "epochs": 2 }""";
        var s = JsonSerializer.Deserialize<TrainingSettings>(old, AppJson)!;
        Assert.NotNull(s.Classify);
        Assert.False(s.Classifying);
        Assert.Equal(ClassifyTrainingSettings.DefaultReadAhead, s.Classify.ReadAhead);
        Assert.Equal(new[] { "c", "--data", "d.jsonl", "--out", "r", "--epochs", "2" }, TrainingArguments.Start(s));

        var nulled = JsonSerializer.Deserialize<TrainingSettings>("""{ "container": "c", "classify": null }""", AppJson)!;
        Assert.NotNull(nulled.Classify);
        Assert.False(nulled.Classifying);
    }

    [Fact]
    public void Clone_CopiesClassify_Deeply()
    {
        var s = Valid();
        var copy = s.Clone();
        Assert.NotSame(s.Classify, copy.Classify);
        copy.Classify.Model = "other";
        copy.Classify.Enabled = false;
        Assert.Equal("jev-1", s.Classify.Model);
        Assert.True(s.Classify.Enabled);
    }

    // ── describing plain data and rules ─────────────────────────────────────

    [Fact]
    public void DescribePlain_SaysFormatColumnsAndRows()
    {
        string text = TrainingData.DescribePlain(Data());
        Assert.StartsWith("JSON lines: 2 columns (question, answer), 2 rows sampled", text);
        string csv = File_("t.csv", "id,score,flag\n1,0.5,true\n2,0.7,false\n3,0.1,true\n");
        string described = TrainingData.DescribePlain(csv);
        Assert.Contains("CSV", described);
        Assert.Contains("with a header", described);
        Assert.Contains("3 columns (id, score, flag)", described);
        Assert.Equal("The file does not exist.", TrainingData.DescribePlain(Path.Combine(_dir, "none.csv")));
    }

    [Fact]
    public void PlainColumns_AreTheUnionInOrder()
    {
        string a = Data();
        string b = File_("b.jsonl", "{\"answer\":\"x\",\"source\":\"y\"}\n");
        Assert.Equal(new[] { "question", "answer", "source" }, TrainingData.PlainColumns(new[] { a, b, Path.Combine(_dir, "missing.csv") }));
    }

    [Fact]
    public void DescribeRules_NamesInputOutputsAndRules()
    {
        string text = TrainingData.DescribeRules(Amql.Classify.ClassifyRules.Load(Rules()));
        Assert.Contains("Classify: each row is shown as \"{question}\\n{answer}\".", text);
        Assert.Contains("Output keep: jsonl, fields prompt, completion, trained on.", text);
        Assert.Contains("Output all: csv, every column, then label and confidence, kept, not trained on.", text);
        Assert.Contains("0 rules before the classifier, 1 rule on its decision; the rest go to keep.", text);
    }

    // ── the history of configurations ───────────────────────────────────────

    [Fact]
    public void History_RecordsARunStart_WithItsNameAndRules()
    {
        var h = new TrainingHistory(Path.Combine(_dir, TrainingHistory.FileName));
        var s = Valid();
        Assert.True(h.RecordStart(s, autoName: false));
        var entry = h.Entries.Current!;
        Assert.Equal("started run one", entry.What);
        Assert.Equal(RulesJson, entry.Value.RulesText);
        Assert.Equal(s.Classify.RulesFile, entry.Value.Settings.Classify.RulesFile);
        Assert.False(entry.Value.AutoName);
        // The same configuration again is not a second entry.
        Assert.False(h.RecordStart(s, autoName: false));
        Assert.Equal(1, h.Entries.Count);
    }

    [Fact]
    public void History_NoRulesText_WhenClassifyIsOff()
    {
        var h = new TrainingHistory(Path.Combine(_dir, TrainingHistory.FileName));
        var s = Valid();
        s.Classify.Enabled = false;
        h.RecordStart(s, autoName: true);
        Assert.Null(h.Entries.Current!.Value.RulesText);
    }

    [Fact]
    public void History_Edited_OnlyWhenTheFormDiffersFromTheEntryShown()
    {
        var h = new TrainingHistory(Path.Combine(_dir, TrainingHistory.FileName));
        var s = Valid();
        Assert.True(h.RecordEdited(s, autoName: true));         // nothing kept yet: the form is
        Assert.False(h.RecordEdited(s, autoName: true));
        // An automatic run name moving on is not an edit.
        s.RunDirectory = Path.Combine(_dir, "runs", "one-2");
        Assert.False(h.RecordEdited(s, autoName: true));
        // A typed one is.
        Assert.True(h.RecordEdited(s, autoName: false));
        s.LearningRate = 3e-5;
        Assert.True(h.RecordEdited(s, autoName: false));
        Assert.Equal(3, h.Entries.Count);
        Assert.All(h.Entries.Entries, e => Assert.Equal("edited", e.What));
    }

    [Fact]
    public void History_RulesChangedOnDisk_IsAnEdit()
    {
        var h = new TrainingHistory(Path.Combine(_dir, TrainingHistory.FileName));
        var s = Valid();
        h.RecordStart(s, autoName: false);
        File.WriteAllText(s.Classify.RulesFile, RulesJson.Replace("keep questions", "renamed"));
        Assert.True(h.RecordEdited(s, autoName: false));
        Assert.Contains("renamed", h.Entries.Current!.Value.RulesText);
        Assert.Contains("keep questions", h.Entries.Entries[0].Value.RulesText);
    }

    [Fact]
    public void History_Step_KeepsAnEditFirst_AndStepsFromTheEntryItWasMadeFrom()
    {
        var h = new TrainingHistory(Path.Combine(_dir, TrainingHistory.FileName));
        var s = Valid();
        for (int i = 1; i <= 3; i++)
        {
            s.Steps = i * 100;
            h.RecordStart(s, autoName: false);
        }
        // Back to the first, unchanged: stepping records nothing.
        Assert.Equal(200, h.Step(s, false, later: false)!.Value.Settings.Steps);
        var first = h.Step(h.Entries.Current!.Value.Settings, false, later: false)!;
        Assert.Equal(100, first.Value.Settings.Steps);
        Assert.Equal(3, h.Entries.Count);
        Assert.Equal(0, h.Entries.Index);

        // Edited where it was loaded: Later keeps the edit as a new newest entry and goes to the one after the first.
        var edited = first.Value.Settings;
        edited.Steps = 999;
        var next = h.Step(edited, false, later: true)!;
        Assert.Equal(4, h.Entries.Count);
        Assert.Equal(999, h.Entries.Entries[3].Value.Settings.Steps);
        Assert.Equal(100, h.Entries.Entries[0].Value.Settings.Steps);     // the old entry is never rewritten
        Assert.Equal(200, next.Value.Settings.Steps);
        Assert.Equal(1, h.Entries.Index);

        // Edited again, Earlier: kept, then the entry it was made from is loaded.
        var again = next.Value.Settings;
        again.Steps = 555;
        var back = h.Step(again, false, later: false)!;
        Assert.Equal(5, h.Entries.Count);
        Assert.Equal(200, back.Value.Settings.Steps);
        Assert.Equal(1, h.Entries.Index);
    }

    [Fact]
    public void History_Step_AtCapacity_StepsFromTheEntryItWasMadeFrom()
    {
        var h = new TrainingHistory(Path.Combine(_dir, "small-" + TrainingHistory.FileName), capacity: 3);
        var s = Valid();
        foreach (int steps in new[] { 100, 200, 300 })
        {
            s.Steps = steps;
            h.RecordStart(s, autoName: false);
        }
        h.Entries.MoveTo(1);                                                   // showing 200
        // Edited and stepped back: the edit is kept, 100 is dropped by the capacity, and the form loads 200.
        var edited = h.Entries.Current!.Value.Settings;
        edited.Steps = 999;
        var back = h.Step(edited, false, later: false)!;
        Assert.Equal(3, h.Entries.Count);
        Assert.Equal(200, back.Value.Settings.Steps);
        Assert.Equal(0, h.Entries.Index);
    }
}
