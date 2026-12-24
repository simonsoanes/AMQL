using Amql.Gui.Training;

namespace Amql.Tests;

/// <summary>
/// AMQL Studio's corpus validation without its UI (src/Amql.Gui/Training/ValidationModel.cs, compiled into this
/// project): the Train page's --validate options and their round trip, the Validate page's amql-cli validate
/// arguments, the validate and progress log lines, report.json, rows.jsonl and the folder of validations.
/// </summary>
public sealed class ValidationModelTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-studio-validate-" + Guid.NewGuid().ToString("N"));

    public ValidationModelTests() => Directory.CreateDirectory(_dir);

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

    private string Container()
    {
        string c = Path.Combine(_dir, "model-a");
        Directory.CreateDirectory(c);
        File.WriteAllText(Path.Combine(c, "index.json"), "{}");
        return c;
    }

    private const string ValidateLine =
        """{"kind":"validate","step":100,"seconds":4.2,"rows":1200,"unusable":2,"unclassified":3""" +
        ""","all":{"rows":1200,"tokens":183004,"bytes":731200,"loss":2.113,"bitsPerByte":0.763,"perplexity":8.27,"rowLossMedian":2.05,"rowLossP90":2.9,"failing":41,"change":-0.212}""" +
        ""","classes":[{"name":"billing","rows":400,"tokens":60000,"bytes":240000,"loss":1.9,"bitsPerByte":0.7,"perplexity":6.69,"rowLossMedian":1.8,"rowLossP90":2.5,"failing":10,"change":-0.3}""" +
        """,{"name":"refunds","rows":800,"tokens":123004,"bytes":491200,"loss":2.2,"bitsPerByte":0.8,"perplexity":9.0,"rowLossMedian":2.1,"rowLossP90":3.0,"failing":31,"change":-0.1}]""" +
        ""","files":[{"name":"a.jsonl","rows":1200,"tokens":183004,"bytes":731200,"loss":2.113,"bitsPerByte":0.763,"perplexity":8.27,"rowLossMedian":2.05,"rowLossP90":2.9,"failing":41,"change":-0.212}]""" +
        ""","failAbove":3.0,"baseline":"step 0"}""";

    // ── train --validate ────────────────────────────────────────────────────

    [Fact]
    public void Train_WithoutFiles_AddsNothing()
    {
        var s = new TrainingSettings { Container = "c", DataFile = "d.jsonl", RunDirectory = "runs/x" };
        s.Validation.ClassField = "topic";
        Assert.Empty(ValidationArguments.Train(s));
        Assert.DoesNotContain(TrainingArguments.Start(s), a => a.StartsWith("--validate", StringComparison.Ordinal));
    }

    [Fact]
    public void Train_WithFiles_GivesEachOptionSet()
    {
        var s = new TrainingSettings { Container = "c", DataFile = "d.jsonl", RunDirectory = "runs/x" };
        s.Validation = new ValidationTrainingSettings
        {
            Files = ["corpus/a.jsonl", " ", "corpus/b.csv"],
            Every = 100, ClassField = "topic", ClassifyRules = "rules/t.classify.json", FailAbove = 3, Limit = 5000,
        };
        Assert.Equal(new[]
        {
            "--validate", "corpus/a.jsonl", "--validate", "corpus/b.csv", "--validate-every", "100", "--validate-class-field", "topic",
            "--validate-classify", "rules/t.classify.json", "--validate-fail-above", "3", "--validate-limit", "5000",
        }, ValidationArguments.Train(s));
        var start = TrainingArguments.Start(s);
        Assert.Equal(2, start.Count(a => a == "--validate"));
    }

    [Fact]
    public void Train_OnARemoteServer_SendsTheFilesAndKeepsTheOptions()
    {
        var s = new TrainingSettings { Container = "c", DataFile = "d.jsonl", RunDirectory = "runs/x", Target = "server-1" };
        s.Validation.Files = [File_("corpus/a.jsonl", "{\"text\":\"x\"}\n")];
        s.Validation.Every = 10;
        s.Validation.ClassifyRules = File_("rules/t.classify.json", "{}");
        s.Validation.ClassifyServer = "http://10.0.0.5:8080";
        s.Validation.ClassifyModel = "jev-1";
        // The files, the rules and the classifier's server are sent or go in the body; the rest are allowed options.
        Assert.Equal(new[] { "--validate-every", "10", "--validate-classify-model", "jev-1" },
            TrainingArguments.RemoteArguments(s).Where(a => a.StartsWith("--validate", StringComparison.Ordinal) || a is "10" or "jev-1"));
        Assert.DoesNotContain(TrainingArguments.RemoteArguments(s), a => a.Contains('/') || a.Contains('\\'));
        Assert.Empty(ValidationArguments.TrainProblems(s));
    }

    [Fact]
    public void Train_ArgumentsRoundTrip()
    {
        var s = new TrainingSettings { Container = "c", DataFile = "d.jsonl", RunDirectory = "runs/x", Length = TrainingLength.Steps, Steps = 400 };
        s.Validation = new ValidationTrainingSettings
        {
            Files = ["corpus/a.jsonl", "corpus/b.csv"], Every = 50, ClassField = "topic", ClassifyRules = "r.classify.json", FailAbove = 2.5, Limit = 100,
        };
        var back = TrainingArguments.Parse(TrainingArguments.Start(s));
        Assert.Equal(s.Validation.Files, back.Validation.Files);
        Assert.Equal(50, back.Validation.Every);
        Assert.Equal("topic", back.Validation.ClassField);
        Assert.Equal("r.classify.json", back.Validation.ClassifyRules);
        Assert.Equal(2.5, back.Validation.FailAbove);
        Assert.Equal(100, back.Validation.Limit);
        Assert.Equal("", back.ExtraArguments);
        Assert.Equal(TrainingArguments.Start(s), TrainingArguments.Start(back));
    }

    [Fact]
    public void Train_SettingsCloneAndSerialiseWithTheirValidation()
    {
        var s = new TrainingSettings();
        s.Validation.Files = ["a.jsonl"];
        s.Validation.FailAbove = 3;
        var copy = s.Clone();
        copy.Validation.Files.Add("b.jsonl");
        Assert.Single(s.Validation.Files);

        var json = System.Text.Json.JsonSerializer.Serialize(s);
        var back = System.Text.Json.JsonSerializer.Deserialize<TrainingSettings>(json)!;
        Assert.Equal(["a.jsonl"], back.Validation.Files);
        Assert.Equal(3, back.Validation.FailAbove);
        // Settings saved before validation existed load with it off.
        var old = System.Text.Json.JsonSerializer.Deserialize<TrainingSettings>("""{"Container":"c"}""")!;
        Assert.False(old.Validation.Enabled);
    }

    [Fact]
    public void Train_HistoryKeepsTheValidation()
    {
        var history = new TrainingHistory(Path.Combine(_dir, "history.json"));
        var s = new TrainingSettings { Container = "c", RunDirectory = "runs/x" };
        s.Validation.Files = ["a.jsonl"];
        history.RecordStart(s, autoName: false);
        s.Validation.Files = ["b.jsonl"];
        Assert.True(history.RecordEdited(s, autoName: false));
        var reloaded = new TrainingHistory(Path.Combine(_dir, "history.json"));
        Assert.Equal(["b.jsonl"], reloaded.Entries.Current!.Value.Settings.Validation.Files);
    }

    [Fact]
    public void Train_ProblemsNameAMissingFileAndBadNumbers()
    {
        var s = new TrainingSettings { Container = "c", DataFile = "d.jsonl", RunDirectory = "runs/x" };
        s.Validation.Files = [Path.Combine(_dir, "missing.jsonl")];
        s.Validation.Every = 0;
        s.Validation.FailAbove = -1;
        var problems = ValidationArguments.TrainProblems(s);
        Assert.Contains(problems, p => p.Contains("missing.jsonl", StringComparison.Ordinal));
        Assert.Contains(problems, p => p.StartsWith("Validate every", StringComparison.Ordinal));
        Assert.Contains(problems, p => p.StartsWith("Fail above", StringComparison.Ordinal));
        Assert.Contains(TrainingArguments.Problems(s), p => p.Contains("missing.jsonl", StringComparison.Ordinal));
    }

    // ── validate on its own ─────────────────────────────────────────────────

    [Fact]
    public void Standalone_WithDefaults_NamesOnlyWhatWasChosen()
    {
        var s = new ValidateSettings { Container = "c", DataFiles = ["a.jsonl", "b.csv"], OutDirectory = "validations/x" };
        Assert.Equal(new[] { "c", "--data", "a.jsonl", "--data", "b.csv", "--out", "validations/x" }, ValidationArguments.Start(s));
        Assert.Equal("amql-cli validate c --data a.jsonl --data b.csv --out validations/x", ValidationArguments.CommandLine(ValidationArguments.Start(s)));
    }

    [Fact]
    public void Standalone_EveryOption()
    {
        var s = new ValidateSettings
        {
            Container = "c", DataFiles = ["a.jsonl"], OutDirectory = "out", Weights = ValidationWeights.RunCheckpoint, RunDirectory = "runs/docs",
            Checkpoint = "step-0000200", Patch = "p.safetensors", TextField = "body", ClassField = "topic", ClassByLabel = true,
            Baseline = "validations/base/report.json", FailAbove = 3, SeqLen = 1024, Batch = 4, Eos = true, Device = "cuda", GpuMemory = 12,
            Limit = 10000, ExtraArguments = "--seed 7",
        };
        s.Classify.Enabled = true;
        s.Classify.RulesFile = "rules/t.classify.json";
        s.Classify.Server = "http://host:8080";
        s.Classify.Model = "jev-1";
        Assert.Equal(new[]
        {
            "c", "--data", "a.jsonl", "--out", "out", "--run", "runs/docs", "--checkpoint", "step-0000200", "--patch", "p.safetensors",
            "--text-field", "body", "--class-field", "topic", "--classify", "rules/t.classify.json", "--classify-server", "http://host:8080",
            "--classify-model", "jev-1", "--class-by", "label", "--baseline", "validations/base/report.json", "--fail-above", "3",
            "--seq-len", "1024", "--batch", "4", "--eos", "--device", "cuda", "--gpu-memory", "12", "--limit", "10000", "--seed", "7",
        }, ValidationArguments.Start(s));
    }

    [Fact]
    public void Standalone_RunWeights()
    {
        var s = new ValidateSettings { Container = "c", DataFiles = ["a"], OutDirectory = "o", Weights = ValidationWeights.RunBest, RunDirectory = "r" };
        Assert.Equal(new[] { "c", "--data", "a", "--out", "o", "--run", "r", "--best" }, ValidationArguments.Start(s));
        s.Weights = ValidationWeights.RunLatest;
        Assert.Equal(new[] { "c", "--data", "a", "--out", "o", "--run", "r" }, ValidationArguments.Start(s));
        s.Weights = ValidationWeights.Model;
        Assert.DoesNotContain("--run", ValidationArguments.Start(s));
    }

    [Fact]
    public void Standalone_ClassifierWithoutServer_UsesTheRulesFilesOwn()
    {
        var s = new ValidateSettings { Container = "c", DataFiles = ["a"], OutDirectory = "o" };
        s.Classify.Enabled = true;
        s.Classify.RulesFile = "r.classify.json";
        var a = ValidationArguments.Start(s);
        Assert.Contains("--classify", a);
        Assert.DoesNotContain("--classify-server", a);
        Assert.DoesNotContain("--classify-model", a);
    }

    [Fact]
    public void Standalone_Problems()
    {
        var s = new ValidateSettings { OutDirectory = "" };
        var problems = ValidationArguments.Problems(s);
        Assert.Contains("Choose the model to validate.", problems);
        Assert.Contains("Add the files to validate.", problems);
        Assert.Contains("Give the validation a folder.", problems);

        string data = File_("a.jsonl", "{\"text\":\"hello\"}\n");
        var ok = new ValidateSettings { Container = Container(), DataFiles = [data], OutDirectory = Path.Combine(_dir, "v", "one") };
        Assert.Empty(ValidationArguments.Problems(ok));

        File_("v/one/report.json", ValidateLine.Replace("\"kind\":\"validate\",", ""));
        Assert.Contains(ValidationArguments.Problems(ok), p => p.Contains("already holds a validation", StringComparison.Ordinal));

        var run = new ValidateSettings
        {
            Container = ok.Container, DataFiles = [data], OutDirectory = Path.Combine(_dir, "v", "two"),
            Weights = ValidationWeights.RunCheckpoint, RunDirectory = Path.Combine(_dir, "runs", "r"), Checkpoint = "step-0000009",
            FailAbove = 0, SeqLen = 1, Batch = 0,
        };
        File_("runs/r/run.json", "{}");
        Directory.CreateDirectory(Path.Combine(_dir, "runs", "r", "checkpoints", "step-0000005"));
        problems = ValidationArguments.Problems(run);
        Assert.Contains(problems, p => p.Contains("no checkpoint step-0000009", StringComparison.Ordinal));
        Assert.Contains(problems, p => p.StartsWith("Fail above", StringComparison.Ordinal));
        Assert.Contains(problems, p => p.StartsWith("The sequence length", StringComparison.Ordinal));
        Assert.Contains(problems, p => p.StartsWith("The batch", StringComparison.Ordinal));
        run.Checkpoint = "step-0000005";
        run.FailAbove = 3;
        run.SeqLen = null;
        run.Batch = null;
        Assert.Empty(ValidationArguments.Problems(run));
    }

    [Fact]
    public void Standalone_SettingsRoundTripThroughJson()
    {
        var s = new ValidateSettings { Container = "c", DataFiles = ["a"], Weights = ValidationWeights.RunBest, FailAbove = 2, GpuMemory = 8 };
        s.Classify.Enabled = true;
        s.Classify.RulesFile = "r";
        var back = System.Text.Json.JsonSerializer.Deserialize<ValidatePageSettings>(
            System.Text.Json.JsonSerializer.Serialize(new ValidatePageSettings { Form = s }))!.Form;
        Assert.Equal(ValidationArguments.Start(s), ValidationArguments.Start(back));
    }

    // ── log lines and reports ───────────────────────────────────────────────

    [Fact]
    public void ValidateLine_IsReadIntoAReport()
    {
        var r = ValidationReportView.Parse(ValidateLine)!;
        Assert.Equal(100, r.Step);
        Assert.Equal(1200, r.Rows);
        Assert.Equal(2, r.Unusable);
        Assert.Equal(3, r.Unclassified);
        Assert.Equal(2.113, r.All.Loss);
        Assert.Equal(0.763, r.All.BitsPerByte);
        Assert.Equal(41, r.All.Failing);
        Assert.Equal(-0.212, r.All.Change);
        Assert.Equal(["billing", "refunds"], r.Classes.Select(c => c.Name));
        Assert.Equal(31, r.Classes[1].Failing);
        Assert.Equal("a.jsonl", Assert.Single(r.Files).Name);
        Assert.Equal(3.0, r.FailAbove);
        Assert.Equal("step 0", r.Baseline);
        Assert.Null(ValidationReportView.Parse("""{"kind":"validate"}"""));
        Assert.Null(ValidationReportView.Parse("{not json"));
    }

    [Fact]
    public void ValidateLine_InTheTrainLog_IsKeptPerStep()
    {
        var p = new TrainingProgress();
        p.Apply(TrainLog.Parse("""{"kind":"start","step":0,"steps":200}""")!);
        p.Apply(TrainLog.Parse(ValidateLine.Replace("\"step\":100", "\"step\":0").Replace("\"change\":-0.212", "\"change\":0"))!);
        p.Apply(TrainLog.Parse(ValidateLine)!);
        p.Apply(TrainLog.Parse(ValidateLine.Replace("\"step\":100", "\"step\":200"))!);
        Assert.Equal([0, 100, 200], p.Validations.Select(v => v.Step ?? -1));
        // A resume from step 100 drops what came after it; step 0 is not scored again.
        p.Apply(TrainLog.Parse("""{"kind":"start","step":100,"steps":200}""")!);
        Assert.Equal([0, 100], p.Validations.Select(v => v.Step ?? -1));

        var rows = ValidationTable.Rows(p.Validations, files: false);
        Assert.Equal(["All", "billing", "refunds"], rows.Select(r => r.Name));
        Assert.Equal(2.113, rows[0].FirstLoss);     // step 0 had the same numbers here
        Assert.Equal(-0.212, rows[0].Change);       // the report's own change
        var series = ValidationTable.Series(p.Validations, files: false);
        Assert.Equal(["All", "billing", "refunds"], series.Select(s => s.Name));
        Assert.Equal([0, 100], series[1].Points.Select(x => x.Step));
    }

    [Fact]
    public void Table_FromOneReport_TakesTheBaselineFromTheChange()
    {
        var r = ValidationReportView.Parse(ValidateLine)!;
        var rows = ValidationTable.Rows([r], files: false);
        Assert.Equal(2.113 + 0.212, rows[0].FirstLoss!.Value, 9);
        Assert.Equal("-0.212", ValidationTableRow.Signed(rows[0].Change));
        Assert.Equal("+0.034", ValidationTableRow.Signed(0.034));
        Assert.Equal("–", ValidationTableRow.Signed(null));
    }

    [Fact]
    public void ProgressLines_AreFollowed()
    {
        var p = new ValidationProgress();
        foreach (var line in new[]
                 {
                     """{"kind":"start","container":"containers/m","time":"2026-12-24T10:00:00Z"}""",
                     """{"kind":"progress","rows":300,"of":1200,"tokens":45000,"seconds":2.0}""",
                     """{"kind":"progress","rows":600,"of":1200,"tokens":90000,"seconds":4.0}""",
                 })
        {
            p.Apply(ValidationLog.Parse(line)!);
        }
        Assert.True(p.Started);
        Assert.Equal("containers/m", p.Container);
        Assert.Equal(600, p.RowsDone);
        Assert.Equal(1200, p.RowsOf);
        Assert.Equal(0.5, p.Fraction);
        Assert.Equal(22500, p.TokensPerSecond);
        Assert.Equal(TimeSpan.FromSeconds(4), p.Remaining);
        p.Apply(ValidationLog.Parse(ValidateLine.Replace(",\"step\":100", ""))!);
        p.Apply(ValidationLog.Parse("""{"kind":"finished"}""")!);
        Assert.Equal(ValidationEnd.Finished, p.End);
        Assert.Equal(1, p.Fraction);
        Assert.Null(p.Report!.Step);
        Assert.Null(p.Remaining);

        var stopped = new ValidationProgress();
        stopped.Apply(ValidationLog.Parse("""{"kind":"stopped","reason":"STOP file"}""")!);
        Assert.Equal(ValidationEnd.Stopped, stopped.End);
        Assert.Equal("STOP file", stopped.EndReason);
        Assert.Null(ValidationLog.Parse("{\"kind\":"));
        Assert.Null(ValidationLog.Parse(""));
    }

    [Fact]
    public void Folder_IsReadAndListed()
    {
        string folder = Path.Combine(_dir, "validations");
        string one = Path.Combine(folder, "m-20261224-100000");
        File_("validations/m-20261224-100000/" + ValidationLog.FileName,
            """{"kind":"start","container":"containers/m","time":"2026-12-24T10:00:00Z"}""" + "\n" +
            """{"kind":"progress","rows":1200,"of":1200,"tokens":183004,"seconds":4.2}""" + "\n" +
            ValidateLine.Replace(",\"step\":100", "") + "\n" + """{"kind":"finished"}""" + "\n");
        File_("validations/m-20261224-100000/report.json", ValidateLine.Replace("\"kind\":\"validate\",", "").Replace(",\"step\":100", ""));
        File_("validations/m-20261224-110000/" + ValidationLog.FileName, """{"kind":"start","time":"2026-12-24T11:00:00Z"}""" + "\n");
        Directory.CreateDirectory(Path.Combine(folder, "not-one"));

        var list = ValidationFolders.List(folder, _ => false);
        Assert.Equal(["m-20261224-110000", "m-20261224-100000"], list.Select(v => v.Name));
        Assert.Equal(ValidationState.Interrupted, list[0].State);
        Assert.Equal(ValidationState.Finished, list[1].State);
        Assert.True(list[1].HasReport);
        Assert.Equal(1200, list[1].Report!.Rows);
        Assert.Contains("loss 2.113", list[1].Summary, StringComparison.Ordinal);
        Assert.Equal(ValidationState.Running, ValidationFolders.Describe(one, _ => true).State);

        string suggested = ValidationFolders.Suggest(folder, "containers/m", new DateTime(2026, 12, 24, 10, 0, 0));
        Assert.Equal(Path.Combine(folder, "m-20261224-100000-2"), suggested);
        Assert.Equal(Path.Combine(Path.GetFullPath(_dir), "validations"), ValidationFolders.BesideRuns(Path.Combine(_dir, "runs")));

        ValidationFolders.RequestStop(one);
        Assert.True(File.Exists(Path.Combine(one, ValidationFolders.StopFile)));
    }

    [Fact]
    public void RowsFile_GivesTheWorstRows()
    {
        var lines = Enumerable.Range(0, 120).Select(i =>
            $$"""{"id":"r{{i}}","file":"a.jsonl","ordinal":{{i}},"class":"{{(i % 2 == 0 ? "billing" : "refunds")}}","tokens":{{(i == 7 ? 0 : 10)}},"loss":{{(i * 0.01).ToString(System.Globalization.CultureInfo.InvariantCulture)}},"bitsPerByte":0.5,"failing":false}""")
            .Append("""{"id":"nan","file":"b.csv","ordinal":3,"class":null,"tokens":5,"loss":"NaN","bitsPerByte":null,"failing":null}""")
            .Append("not json");
        string path = File_("rows.jsonl", string.Join("\n", lines) + "\n");
        var worst = ValidationRowView.Worst(path, 5);
        Assert.Equal(["nan", "r119", "r118", "r117", "r116"], worst.Select(r => r.Id));
        Assert.Null(worst[0].Class);
        Assert.Equal("b.csv", worst[0].File);
        Assert.Empty(ValidationRowView.Worst(Path.Combine(_dir, "none.jsonl")));
        // A row with no tokens scored is left out.
        Assert.DoesNotContain(ValidationRowView.Worst(path, 200), r => r.Id == "r7");
    }

    [Fact]
    public void RunFolder_ChecksAndReports()
    {
        string run = Path.Combine(_dir, "runs", "r");
        Directory.CreateDirectory(Path.Combine(run, "checkpoints", "step-0000200"));
        Directory.CreateDirectory(Path.Combine(run, "checkpoints", "step-0000100"));
        Directory.CreateDirectory(Path.Combine(run, "checkpoints", "step-0000300.partial"));
        Assert.Equal(["step-0000100", "step-0000200"], ValidationFolders.Checkpoints(run));

        File_("runs/r/validation/step-0000000.json", ValidateLine.Replace("\"kind\":\"validate\",", "").Replace("\"step\":100", "\"step\":0"));
        File_("runs/r/validation/step-0000100.json", ValidateLine.Replace("\"kind\":\"validate\",", ""));
        File_("runs/r/validation/step-0000100.rows.jsonl", "");
        Assert.Equal([0, 100], ValidationFolders.RunReports(run).Select(r => r.Step ?? -1));
        Assert.Equal(Path.Combine(run, "validation", "step-0000100.rows.jsonl"), ValidationFolders.RunRowsFile(run, 100));
    }
}
