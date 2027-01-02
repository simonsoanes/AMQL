using System.Text.Json;
using Amql.Gui.Training;
using Amql.Train;

namespace Amql.Tests;

/// <summary>
/// AMQL Studio's Train page without its UI (src/Amql.Gui/Training/TrainingModel.cs,
/// compiled into this project): the amql-cli arguments its settings become, the
/// trainer's log lines, the numbers a run shows, and the state read from a run folder.
/// </summary>
public sealed class StudioTrainingTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-studio-train-" + Guid.NewGuid().ToString("N"));

    public StudioTrainingTests() => Directory.CreateDirectory(_dir);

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

    private string Container()
    {
        string c = Path.Combine(_dir, "model-a");
        Directory.CreateDirectory(c);
        File.WriteAllText(Path.Combine(c, "index.json"), "{}");
        return c;
    }

    private string File_(string name, string text)
    {
        string path = Path.Combine(_dir, name);
        File.WriteAllText(path, text);
        return path;
    }

    private TrainingSettings Valid() => new()
    {
        Container = Container(),
        DataFile = File_("train.jsonl", "{\"text\":\"a\"}\n"),
        RunDirectory = Path.Combine(_dir, "runs", "one"),
    };

    // ── arguments ───────────────────────────────────────────────────────────

    [Fact]
    public void Start_WithDefaults_NamesOnlyWhatWasChosen()
    {
        var s = new TrainingSettings { Container = "c", DataFile = "d.jsonl", RunDirectory = "runs/x" };
        Assert.Equal(new[] { "c", "--data", "d.jsonl", "--out", "runs/x", "--epochs", "3" }, TrainingArguments.Start(s));
    }

    [Fact]
    public void Defaults_AreTheTrainersOwn()
    {
        var s = new TrainingSettings();
        var o = new TrainOptions();
        Assert.Equal(o.LearningRate, s.LearningRate);
        Assert.Equal(o.MinLearningRate, s.MinLearningRate);
        Assert.Equal(o.WarmupSteps, s.Warmup);
        Assert.Equal(o.Schedule.ToString().ToLowerInvariant(), s.Schedule);
        Assert.Equal(o.WeightDecay, s.WeightDecay);
        Assert.Equal(o.ClipNorm, s.Clip);
        Assert.Equal(o.Batch, s.Batch);
        Assert.Equal(o.Accumulate, s.Accumulate);
        Assert.Equal(o.SeqLen, s.SeqLen);
        Assert.Equal(o.Seed, s.Seed);
        Assert.Equal(o.SaveEvery, s.SaveEvery);
        Assert.Equal(o.SaveMinutes, s.SaveMinutes);
        Assert.Equal(o.Keep, s.Keep);
        Assert.Equal(o.EvalEvery, s.EvalEvery);
        Assert.Equal(o.Tf32, s.Tf32);
        Assert.Equal(o.Recompute, !s.NoRecompute);
    }

    [Fact]
    public void Start_WithEverythingChanged_WritesEveryFlag()
    {
        var s = new TrainingSettings
        {
            Container = "c", DataFile = "d.txt", EvalFile = "e.txt", RunDirectory = "out dir",
            Length = TrainingLength.Steps, Steps = 60, LearningRate = 3e-5, SeqLen = 256, Batch = 4, Accumulate = 2, Eos = true,
            Scope = TrainingScope.Custom, TrainOnly = "attn, mlp", Freeze = "norm",
            Device = "cuda", Warmup = 5, Schedule = "linear", MinLearningRate = 0, WeightDecay = 0.01, Clip = 0.5,
            EvalEvery = 20, SaveEvery = 10, SaveMinutes = 5, Keep = 3, Seed = 7, Tf32 = true, NoRecompute = true, Threads = 8,
            MaxMinutes = 90, StartPatch = "p.safetensors", ExtraArguments = "--beta2 0.99 --tokenizer \"my tok\"",
        };
        Assert.Equal(new[]
        {
            "c", "--data", "d.txt", "--out", "out dir", "--eval", "e.txt", "--steps", "60", "--lr", "3e-5", "--seq-len", "256",
            "--batch", "4", "--accumulate", "2", "--eos", "--train-only", "attn", "--train-only", "mlp", "--freeze", "norm",
            "--device", "cuda", "--warmup", "5", "--schedule", "linear", "--min-lr", "0", "--weight-decay", "0.01", "--clip", "0.5",
            "--eval-every", "20", "--save-every", "10", "--save-minutes", "5", "--keep", "3", "--seed", "7",
            "--tf32", "--no-recompute", "--threads", "8", "--max-minutes", "90", "--patch", "p.safetensors",
            "--beta2", "0.99", "--tokenizer", "my tok",
        }, TrainingArguments.Start(s));
        Assert.Contains("--out \"out dir\"", TrainingArguments.CommandLine(TrainingArguments.Start(s)));
    }

    [Fact]
    public void Start_AllButEmbedding_FreezesTheEmbedding_AndIgnoresCustomPatterns()
    {
        var s = new TrainingSettings { Container = "c", DataFile = "d", RunDirectory = "o", Scope = TrainingScope.AllButEmbedding, TrainOnly = "x" };
        var args = TrainingArguments.Start(s);
        Assert.Equal("embedding", args[args.IndexOf("--freeze") + 1]);
        Assert.DoesNotContain("--train-only", args);
    }

    [Theory]
    [InlineData(1e-5, "1e-5")]
    [InlineData(2.5e-6, "2.5e-6")]
    [InlineData(0.0003, "0.0003")]
    [InlineData(0.5, "0.5")]
    [InlineData(3, "3")]
    [InlineData(0, "0")]
    public void Number_IsWhatTheCliParses(double value, string text)
    {
        Assert.Equal(text, TrainingArguments.Number(value));
        Assert.Equal(value, double.Parse(text, System.Globalization.CultureInfo.InvariantCulture));
    }

    [Fact]
    public void Resume_Check_Export()
    {
        Assert.Equal(new[] { "c", "--out", "runs/x", "--resume" }, TrainingArguments.Resume("c", "runs/x"));
        Assert.Equal(new[] { "check", "c" }, TrainingArguments.Check("c"));
        Assert.Equal(new[] { "check", "c", "--device", "cpu" }, TrainingArguments.Check("c", "cpu"));
        Assert.Equal(new[] { "export", "runs/x", "--best", "--bake", "new" }, TrainingArguments.Export("runs/x", best: true, "new"));
        Assert.Equal(new[] { "export", "runs/x" }, TrainingArguments.Export("runs/x", best: false, null));
    }

    [Fact]
    public void Result_UpdatesTheModelByDefault_OrBakesANewOne_OrKeepsThePatch()
    {
        var s = new TrainingSettings { Container = Container(), DataFile = File_("d.txt", "hello"), RunDirectory = Path.Combine(_dir, "runs", "r") };
        Assert.Equal(TrainingResult.UpdateModel, s.Result);
        // Into the model trained is the CLI's default: nothing on the command line.
        var start = TrainingArguments.Start(s);
        Assert.DoesNotContain("--bake", start);
        Assert.DoesNotContain("--patch-only", start);
        Assert.DoesNotContain("--in-place", start);

        s.Result = TrainingResult.PatchOnly;
        Assert.Contains("--patch-only", TrainingArguments.Start(s));

        s.Result = TrainingResult.NewModel;
        Assert.Contains(TrainingArguments.Problems(s), p => p.Contains("Give the new model a folder"));
        s.NewModel = s.Container;
        Assert.Contains(TrainingArguments.Problems(s), p => p.Contains("is the model being trained"));
        string fresh = Path.Combine(_dir, "model-b");
        s.NewModel = fresh;
        Assert.Empty(TrainingArguments.Problems(s));
        start = TrainingArguments.Start(s);
        Assert.Equal(fresh, start[start.IndexOf("--bake") + 1]);

        // A server is given none of them: it keeps the patch, and Studio asks it for the rest at the end.
        Assert.DoesNotContain("--bake", TrainingArguments.RemoteArguments(s));
        Assert.DoesNotContain(fresh, TrainingArguments.RemoteArguments(s));
        s.Result = TrainingResult.PatchOnly;
        Assert.DoesNotContain("--patch-only", TrainingArguments.RemoteArguments(s));

        Assert.Equal(new[] { "export", "runs/x", "--best", "--in-place" }, TrainingArguments.ExportInPlace("runs/x", best: true));
    }

    [Fact]
    public void Result_OnAServer_IsAStoreName_AndTheLinkKeepsIt()
    {
        var s = new TrainingSettings { Container = Container(), DataFile = File_("d.txt", "hello"), RunDirectory = Path.Combine(_dir, "runs", "r"), Target = "srv" };
        s.Result = TrainingResult.NewModel;
        s.NewModel = "a/b";
        Assert.Contains(TrainingArguments.Problems(s), p => p.Contains("letters, digits"));
        s.NewModel = "model-trained";
        Assert.DoesNotContain(TrainingArguments.Problems(s), p => p.Contains("new model"));

        string run = Path.Combine(_dir, "mirror");
        TrainingRuns.WriteRemote(run, new RemoteRunLink("srv", "r") { Container = "qwen", Result = TrainingResult.NewModel, NewModel = "model-trained" });
        var back = TrainingRuns.ReadRemote(run)!;
        Assert.Equal(TrainingResult.NewModel, back.Result);
        Assert.Equal("model-trained", back.NewModel);
        // A link written before there was a choice updates the model, as a run here does.
        File.WriteAllText(Path.Combine(run, TrainingRuns.RemoteFile), """{ "server": "srv", "run": "r" }""");
        Assert.Equal(TrainingResult.UpdateModel, TrainingRuns.ReadRemote(run)!.Result);
    }

    [Fact]
    public void SplitArguments_KeepsQuotedStretchesWhole()
    {
        Assert.Equal(new[] { "--a", "b c", "", "--d" }, TrainingArguments.SplitArguments("  --a \"b c\"  \"\" --d "));
        Assert.Empty(TrainingArguments.SplitArguments("   "));
    }

    [Fact]
    public void Problems_NoneForACompleteForm()
    {
        Assert.Empty(TrainingArguments.Problems(Valid()));
    }

    [Fact]
    public void Problems_NameWhatIsMissingOrWrong()
    {
        var empty = TrainingArguments.Problems(new TrainingSettings());
        Assert.Contains(empty, p => p.Contains("model"));
        Assert.Contains(empty, p => p.Contains("training data"));
        Assert.Contains(empty, p => p.Contains("folder"));

        var s = Valid();
        s.Container = _dir;                                  // no index.json
        s.EvalFile = Path.Combine(_dir, "missing.jsonl");
        s.Length = TrainingLength.Steps;
        s.Steps = 0;
        s.LearningRate = 0;
        s.Batch = 0;
        s.Scope = TrainingScope.Custom;
        s.TrainOnly = "ok, (unclosed";
        var problems = TrainingArguments.Problems(s);
        Assert.Contains(problems, p => p.Contains("not a container"));
        Assert.Contains(problems, p => p.Contains("held-out file does not exist"));
        Assert.Contains(problems, p => p.Contains("Steps"));
        Assert.Contains(problems, p => p.Contains("learning rate"));
        Assert.Contains(problems, p => p.Contains("Batch"));
        Assert.Contains(problems, p => p.Contains("(unclosed") && p.Contains("regular expression"));

        var custom = Valid();
        custom.Scope = TrainingScope.Custom;
        Assert.Contains(TrainingArguments.Problems(custom), p => p.Contains("custom"));
    }

    [Fact]
    public void ChosenExperts_AreOneOption_ReadBack_AndNeedOne()
    {
        var s = Valid();
        s.Scope = TrainingScope.Experts;
        s.TrainExperts = "python:4, 12:3";
        var args = TrainingArguments.Start(s);
        int at = args.IndexOf("--train-experts");
        Assert.True(at >= 0);
        Assert.Equal("python:4,12:3", args[at + 1]);
        Assert.DoesNotContain("--train-only", args);
        var back = TrainingArguments.Parse(args);
        Assert.Equal(TrainingScope.Experts, back.Scope);
        Assert.Equal("python:4, 12:3", back.TrainExperts);
        Assert.Contains("--train-experts", TrainingArguments.RemoteArguments(s));
        s.TrainExpertRoutes = true;
        Assert.Contains("--train-expert-routes", TrainingArguments.Start(s));
        Assert.True(TrainingArguments.Parse(TrainingArguments.Start(s)).TrainExpertRoutes);

        s.TrainExperts = " , ";
        Assert.Contains(TrainingArguments.Problems(s), p => p.Contains("chosen experts"));
    }

    [Fact]
    public void PromptAndPrefixTuning_AreTheTuneOptions_ReadBack_AndKeepEveryWeightFixed()
    {
        var s = Valid();
        s.Tune = TrainingTune.Prefix;
        s.VirtualTokens = 8;
        s.VirtualInit = "Answer briefly.";
        s.Result = TrainingResult.NewModel;   // a prompt or prefix run ends with an adapter: no --bake
        s.NewModel = "";
        var args = TrainingArguments.Start(s);
        Assert.Equal("prefix", args[args.IndexOf("--tune") + 1]);
        Assert.Equal("8", args[args.IndexOf("--virtual-tokens") + 1]);
        Assert.Equal("Answer briefly.", args[args.IndexOf("--virtual-init") + 1]);
        Assert.DoesNotContain("--bake", args);
        Assert.Empty(TrainingArguments.Problems(s));
        var back = TrainingArguments.Parse(args);
        Assert.Equal((TrainingTune.Prefix, 8, "Answer briefly."), (back.Tune, back.VirtualTokens, back.VirtualInit));
        Assert.All(new[] { "--tune", "--virtual-tokens", "--virtual-init" }, o =>
        {
            Assert.Contains(o, TrainingArguments.RemoteOptions);
            Assert.Contains(o, Amql.Server.TrainingRoutes.AllowedOptions);
        });
        Assert.Contains("--tune", TrainingArguments.RemoteArguments(s));

        s.VirtualTokens = TrainingSettings.DefaultVirtualTokens;
        Assert.DoesNotContain("--virtual-tokens", TrainingArguments.Start(s));   // the CLI's own default
        s.Scope = TrainingScope.Experts;
        s.TrainExperts = "3:1";
        Assert.Contains(TrainingArguments.Problems(s), p => p.Contains("every weight fixed"));
        Assert.DoesNotContain("--train-experts", TrainingArguments.Start(s));
        s.Tune = TrainingTune.Full;
        Assert.DoesNotContain("--tune", TrainingArguments.Start(s));
    }

    [Fact]
    public void Problems_ARunFolderWithACheckpointIsTaken()
    {
        var s = Valid();
        Directory.CreateDirectory(s.RunDirectory);
        File.WriteAllText(Path.Combine(s.RunDirectory, Trainer.LatestFile), "{}");
        Assert.Contains(TrainingArguments.Problems(s), p => p.Contains("already holds a run"));
    }

    // ── on-policy distillation ──────────────────────────────────────────────

    [Fact]
    public void Teacher_DefaultsAreTheTrainersOwn_AndOffAddsNothing()
    {
        var s = new TrainingSettings();
        var o = new OnPolicyOptions();
        Assert.Equal((o.Samples, o.MaxNewTokens, o.SyncEvery), (s.Samples, s.MaxNew, s.SyncEvery));
        Assert.False(s.OnPolicy);

        // Without a teacher the on-policy settings are not written, even when changed, and --eos still is.
        var plain = new TrainingSettings { Container = "c", DataFile = "d.jsonl", RunDirectory = "o", Samples = 8, MaxNew = 64, SyncEvery = 3, Eos = true };
        var args = TrainingArguments.Start(plain);
        foreach (var flag in new[] { "--teacher", "--samples", "--max-new", "--sync-every" })
        {
            Assert.DoesNotContain(flag, args);
        }
        Assert.Contains("--eos", args);
    }

    [Fact]
    public void Start_WithATeacher_NamesItAndOnlyChangedOptions_AndLeavesEosOut()
    {
        var s = new TrainingSettings { Container = "c", DataFile = "p.jsonl", RunDirectory = "o", Teacher = " big model ", Eos = true };
        Assert.Equal(new[] { "c", "--data", "p.jsonl", "--out", "o", "--epochs", "3", "--teacher", "big model" }, TrainingArguments.Start(s));

        s.Samples = 8;
        s.MaxNew = 128;
        s.SyncEvery = 2;
        var args = TrainingArguments.Start(s);
        Assert.Equal(new[] { "--teacher", "big model", "--samples", "8", "--max-new", "128", "--sync-every", "2" },
            args.Skip(args.IndexOf("--teacher")).Take(8));
        Assert.DoesNotContain("--eos", args);

        var copy = s.Clone();
        Assert.Equal((s.Teacher, 8, 128, 2), (copy.Teacher, copy.Samples, copy.MaxNew, copy.SyncEvery));
    }

    [Fact]
    public void Problems_WithATeacher()
    {
        var s = Valid();
        string teacher = Path.Combine(_dir, "teacher");
        Directory.CreateDirectory(teacher);
        File.WriteAllText(Path.Combine(teacher, "index.json"), "{}");
        s.Teacher = teacher;
        Assert.Empty(TrainingArguments.Problems(s));

        s.Teacher = _dir;                                    // no index.json
        Assert.Contains(TrainingArguments.Problems(s), p => p.Contains("teacher") && p.Contains("not a container"));
        s.Teacher = teacher;

        s.Samples = 0;
        s.MaxNew = 0;
        s.SyncEvery = 0;
        var problems = TrainingArguments.Problems(s);
        Assert.Contains(problems, p => p.Contains("Continuations per prompt"));
        Assert.Contains(problems, p => p.Contains("New tokens"));
        Assert.Contains(problems, p => p.Contains("Sync every"));

        s.Samples = s.SyncEvery = 1;
        s.MaxNew = s.SeqLen;
        Assert.Contains(TrainingArguments.Problems(s), p => p.Contains("fewer than the sequence length"));
        s.MaxNew = s.SeqLen - 1;
        Assert.Empty(TrainingArguments.Problems(s));

        s.TpLocal = "0,1";
        Assert.Contains(TrainingArguments.Problems(s), p => p.Contains("one device"));
        s.TpLocal = "";

        // A server's training route takes no teacher yet; nothing on-policy reaches its arguments.
        s.Target = "srv";
        Assert.Contains(TrainingArguments.Problems(s), p => p.Contains("a server does not take a teacher"));
        Assert.DoesNotContain("--teacher", TrainingArguments.RemoteOptions);

        // None of it is checked without a teacher.
        var plain = Valid();
        plain.Samples = 0;
        plain.MaxNew = 10_000;
        plain.TpLocal = "0,1";
        Assert.Empty(TrainingArguments.Problems(plain));
    }

    [Fact]
    public void DescribeData_AsPrompts()
    {
        string prompts = File_("prompts.jsonl", "{\"prompt\":\"a\"}\n{\"prompt\":\"b\",\"completion\":\"ignored\"}\n");
        Assert.StartsWith("2 prompts", TrainingData.Describe(prompts, prompts: true));
        Assert.Contains("no \"prompt\"", TrainingData.Describe(File_("texts.jsonl", "{\"text\":\"a\"}\n"), prompts: true));
        Assert.Contains("not a .jsonl", TrainingData.Describe(File_("plain.txt", "hello"), prompts: true));
        // Without a teacher a prompt alone is not an example.
        Assert.Contains("neither", TrainingData.Describe(File_("alone.jsonl", "{\"prompt\":\"a\"}\n")));
    }

    [Fact]
    public void Progress_ShowsTheLatestRollout()
    {
        var p = Replay(Start(0, 4),
            Line("rollout", new RolloutRecord(1, 8, 900, 0.42, 112.5, 0.75, 3.0, 1.0, 0.5)),
            Step(1, 0.41),
            Line("rollout", new RolloutRecord(2, 8, 800, 0.30, 100, 0.875, 3.0, 1.0, 0)));
        var e = TrainLog.Parse(Line("rollout", new RolloutRecord(1, 8, 900, 0.42, 112.5, 0.75, 3.0, 1.0, 0.5)))!;
        Assert.Equal(("rollout", 1, 0.42, 112.5, 0.75), (e.Kind, e.Step, e.ReverseKl!.Value, e.MeanLength!.Value, e.Stopped!.Value));
        Assert.Equal((0.30, 100.0, 0.875), (p.ReverseKl!.Value, p.RolloutMeanLength!.Value, p.RolloutStopped!.Value));
        Assert.Equal(1, p.Step);                                         // a rollout is not a step
        Assert.Equal(new[] { (1, 0.41) }, p.LossPoints);

        Assert.Null(Replay(Start(0, 4), Step(1, 2.0)).ReverseKl);
    }

    // ── log lines ───────────────────────────────────────────────────────────

    /// <summary>A line as amql-cli train writes it (Program.Train.cs, Log): the payload in camelCase, then kind and time.</summary>
    private static string Line(string kind, object payload)
    {
        var options = new JsonSerializerOptions
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
            NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals,
        };
        var node = JsonSerializer.SerializeToNode(payload, options)!.AsObject();
        node["kind"] = kind;
        node["time"] = new DateTime(2026, 12, 1, 10, 0, 0, DateTimeKind.Utc).ToString("o");
        return node.ToJsonString();
    }

    private static string Start(int step, int steps, int evalSequences = 2) => Line("start", new
    {
        device = "CPU, 4 threads", step, steps, parameters = 1000L, trained = 900L, sequences = 12, evalSequences,
    });

    private static string Step(int step, double loss, double? eval = null, double seconds = 2, int tokens = 100) =>
        Line("step", new StepRecord(step, loss, 1e-5, 0.7, seconds, tokens, eval));

    private static string End(string kind, int step, string reason) => Line(kind, new { step, reason, checkpoint = $"checkpoints/step-{step}" });

    [Fact]
    public void Parse_ReadsTheTrainersOwnStepRecord()
    {
        var e = TrainLog.Parse(Step(7, 2.5, eval: 3.25, seconds: 1.5, tokens: 4096))!;
        Assert.Equal("step", e.Kind);
        Assert.Equal(7, e.Step);
        Assert.Equal(2.5, e.Loss);
        Assert.Equal(1e-5, e.Lr);
        Assert.Equal(0.7, e.GradNorm);
        Assert.Equal(1.5, e.Seconds);
        Assert.Equal(4096, e.Tokens);
        Assert.Equal(3.25, e.Eval);
        Assert.Equal(new DateTime(2026, 12, 1, 10, 0, 0, DateTimeKind.Utc), e.Time!.Value.ToUniversalTime());

        Assert.Null(TrainLog.Parse(Step(8, 2.4))!.Eval);
    }

    [Fact]
    public void Parse_ReadsEveryKind()
    {
        var start = TrainLog.Parse(Start(0, 60))!;
        Assert.Equal(("start", 0, 60, "CPU, 4 threads", 1000L, 900L, 12, 2),
            (start.Kind, start.Step, start.Steps!.Value, start.Device, start.Parameters!.Value, start.Trained!.Value, start.Sequences!.Value, start.EvalSequences!.Value));

        var eval = TrainLog.Parse(Line("eval", new { step = 0, loss = 3.735 }))!;
        Assert.Equal(("eval", 0, 3.735), (eval.Kind, eval.Step, eval.Loss!.Value));

        var checkpoint = TrainLog.Parse(Line("checkpoint", new { step = 20, path = "runs/x/checkpoints/step-20", seconds = 7.5 }))!;
        Assert.Equal(("checkpoint", 20, "runs/x/checkpoints/step-20", 7.5), (checkpoint.Kind, checkpoint.Step, checkpoint.Path, checkpoint.Seconds!.Value));

        var paused = TrainLog.Parse(End("paused", 27, "PAUSE file"))!;
        Assert.Equal(("paused", 27, "PAUSE file", "checkpoints/step-27"), (paused.Kind, paused.Step, paused.Reason, paused.Checkpoint));

        var skip = TrainLog.Parse(Line("skip", new { step = 3, reason = "non-finite loss" }))!;
        Assert.Equal(("skip", 3, "non-finite loss"), (skip.Kind, skip.Step, skip.Reason));

        var pause = TrainLog.Parse(Line("pause", new { step = 4, note = "dropped a partial step" }))!;
        Assert.Equal(("pause", "dropped a partial step"), (pause.Kind, pause.Note));
    }

    [Fact]
    public void Parse_ALossThatIsNotFinite_AndLinesThatAreNotLogLines()
    {
        var e = TrainLog.Parse(Step(1, double.NaN))!;        // written as "NaN"
        Assert.True(double.IsNaN(e.Loss!.Value));

        Assert.Null(TrainLog.Parse(""));
        Assert.Null(TrainLog.Parse("   "));
        Assert.Null(TrainLog.Parse("{\"step\":1,\"loss\":2.0"));        // cut short
        Assert.Null(TrainLog.Parse("{\"step\":1}"));                     // no kind
        Assert.Null(TrainLog.Parse("[1,2]"));
        Assert.Null(TrainLog.Parse("step 1/60 loss 3.8"));
    }

    [Fact]
    public void Reader_ReturnsOnlyCompleteLines_AndOnlyOnce()
    {
        string path = Path.Combine(_dir, TrainLog.FileName);
        var reader = new TrainLogReader(path);
        Assert.Empty(reader.ReadNew());                                  // no file yet

        File.AppendAllText(path, Start(0, 3) + "\n" + Step(1, 3.0)[..20]);
        Assert.Equal(new[] { "start" }, reader.ReadNew().Select(e => e.Kind));
        Assert.Empty(reader.ReadNew());                                  // the half line waits

        File.AppendAllText(path, Step(1, 3.0)[20..] + "\r\n" + Step(2, 2.5) + "\n");
        Assert.Equal(new[] { 1, 2 }, reader.ReadNew().Select(e => e.Step));
        Assert.Empty(reader.ReadNew());

        File.WriteAllText(path, Start(0, 9) + "\n");                     // replaced by a shorter log
        Assert.Equal(9, Assert.Single(reader.ReadNew()).Steps);
    }

    [Fact]
    public void Reader_ReadsWhileTheTrainerHoldsTheLogOpen()
    {
        string path = Path.Combine(_dir, TrainLog.FileName);
        using var writer = new StreamWriter(path, append: true) { AutoFlush = true };     // as the CLI opens it
        writer.WriteLine(Start(0, 3));
        var reader = new TrainLogReader(path);
        Assert.Single(reader.ReadNew());
        writer.WriteLine(Step(1, 3.0));
        Assert.Equal(1, Assert.Single(reader.ReadNew()).Step);
        Assert.True(TrainingRuns.IsBeingWritten(path));
        writer.Dispose();
        Assert.False(TrainingRuns.IsBeingWritten(path));
        Assert.False(TrainingRuns.IsBeingWritten(Path.Combine(_dir, "absent.jsonl")));
    }

    // ── progress ────────────────────────────────────────────────────────────

    private static TrainingProgress Replay(params string[] lines)
    {
        var p = new TrainingProgress();
        p.Apply(lines.Select(l => TrainLog.Parse(l)!));
        return p;
    }

    /// <summary>--persona-gate: an evaluation the trainer ruled out of best/ (its persona-gate line comes first) is
    /// never Studio's best either; with every evaluation gated out there is no best (not "best at step 0").</summary>
    [Fact]
    public void Progress_Best_Honours_The_Persona_Gate()
    {
        var p = Replay(
            Start(0, 4),
            Line("persona-gate", new { step = 0, eval = 3.7, note = "the base is not eligible as best" }),
            Line("eval", new { step = 0, loss = 3.7 }),
            Line("persona-gate", new { step = 2, eval = 3.0, note = "not eligible" }),
            Step(2, 3.1, eval: 3.0, seconds: 1, tokens: 10));
        Assert.Null(p.BestEvalLoss);
        Assert.Null(p.BestEvalStep);
        p.Apply(new[] { TrainLog.Parse(Step(4, 3.2, eval: 3.4, seconds: 1, tokens: 10))! });
        Assert.Equal((3.4, 4), (p.BestEvalLoss!.Value, p.BestEvalStep!.Value));
        // A resume from step 1 forgets the later gate.
        p.Apply(new[] { TrainLog.Parse(Start(1, 4))! });
        Assert.Null(p.BestEvalLoss);
        p.Apply(new[] { TrainLog.Parse(Step(2, 3.1, eval: 3.0, seconds: 1, tokens: 10))! });
        Assert.Equal((3.0, 2), (p.BestEvalLoss!.Value, p.BestEvalStep!.Value));
    }

    [Fact]
    public void Progress_FollowsARun()
    {
        var p = Replay(
            Start(0, 4),
            Line("eval", new { step = 0, loss = 3.7 }),
            Step(1, 3.8, seconds: 2, tokens: 100),
            Step(2, 3.0, eval: 3.2, seconds: 4, tokens: 200),
            Line("checkpoint", new { step = 2, path = "x", seconds = 1.0 }));

        Assert.True(p.Started);
        Assert.Equal(TrainingEnd.None, p.End);
        Assert.Equal((2, 4, 0.5), (p.Step, p.TotalSteps, p.Fraction));
        Assert.Equal(3.0, p.Loss);
        Assert.Equal(3.2, p.EvalLoss);
        Assert.Equal((3.2, 2), (p.BestEvalLoss!.Value, p.BestEvalStep!.Value));
        Assert.Equal(new[] { (1, 3.8), (2, 3.0) }, p.LossPoints);
        Assert.Equal(new[] { (0, 3.7), (2, 3.2) }, p.EvalPoints);
        Assert.Equal(2, Assert.Single(p.Checkpoints).Step);
        Assert.Equal(3.0, p.SecondsPerStep);                             // (2 + 4) / 2
        Assert.Equal(50.0, p.TokensPerSecond);                           // 300 tokens in 6 s
        Assert.Equal(TimeSpan.FromSeconds(6), p.Remaining);              // 2 steps left at 3 s
        Assert.Equal("CPU, 4 threads", p.Device);
        Assert.Equal((1000L, 900L, 12, 2), (p.Parameters, p.Trained, p.Sequences, p.EvalSequences));
    }

    [Fact]
    public void Progress_Paused_ThenResumed_ThenFinished()
    {
        var p = Replay(Start(0, 4), Step(1, 3.8), Step(2, 3.0), End("paused", 2, "PAUSE file"));
        Assert.Equal((TrainingEnd.Paused, "PAUSE file", 2), (p.End, p.EndReason, p.Step));
        Assert.Null(p.Remaining);

        p.Apply(TrainLog.Parse(Start(2, 4))!);
        Assert.Equal(TrainingEnd.None, p.End);
        Assert.Equal(2, p.LossPoints.Count);
        Assert.Null(p.SecondsPerStep);                                   // the pace is this session's

        p.Apply(new[] { TrainLog.Parse(Step(3, 2.5))!, TrainLog.Parse(Step(4, 2.2, eval: 2.9))!, TrainLog.Parse(End("finished", 4, "finished"))! });
        Assert.Equal((TrainingEnd.Finished, 4, 1.0), (p.End, p.Step, p.Fraction));
        Assert.Equal(new[] { 1, 2, 3, 4 }, p.LossPoints.Select(x => x.Step));
        Assert.Null(p.Remaining);
    }

    [Fact]
    public void Progress_AResumeDropsTheStepsAfterItsCheckpoint()
    {
        // Killed at step 5 with the last checkpoint at step 3: the resume runs 4 and 5 again.
        var p = Replay(
            Start(0, 6), Step(1, 3.8), Step(2, 3.5), Step(3, 3.2, eval: 3.4),
            Line("checkpoint", new { step = 3, path = "x", seconds = 1.0 }),
            Step(4, 9.0, eval: 1.0), Step(5, 9.5),
            Start(3, 6), Step(4, 3.0));
        Assert.Equal(new[] { (1, 3.8), (2, 3.5), (3, 3.2), (4, 3.0) }, p.LossPoints);
        Assert.Equal(new[] { (3, 3.4) }, p.EvalPoints);
        Assert.Equal((3.4, 3), (p.BestEvalLoss!.Value, p.BestEvalStep!.Value));
        Assert.Equal(4, p.Step);
    }

    [Fact]
    public void Progress_NotesSkippedStepsAndDroppedPartialSteps()
    {
        var p = Replay(Start(0, 4), Line("skip", new { step = 1, reason = "non-finite loss or gradient" }),
            Line("pause", new { step = 2, note = "dropped a partial step (1 of 2 micro-batches)" }));
        Assert.Equal(1, p.Step);
        Assert.Equal(2, p.Notes.Count);
        Assert.Contains("non-finite", p.Notes[0]);
        Assert.Contains("dropped", p.Notes[1]);
        Assert.Empty(p.LossPoints);
    }

    // ── run folders ─────────────────────────────────────────────────────────

    /// <summary>A run folder as the CLI leaves it: run.json, the log, and (with a checkpoint step) latest.json and its folder.</summary>
    private string Run(string name, string[] log, int? checkpoint = null, bool best = false, string started = "2026-12-01T09:00:00.0000000Z",
        string? state = null)
    {
        string run = Path.Combine(_dir, "runs", name);
        Directory.CreateDirectory(run);
        File.WriteAllText(Path.Combine(run, "run.json"), JsonSerializer.Serialize(new
        {
            container = Path.Combine(_dir, "model-a"), model = "some/model", data = Path.Combine(_dir, "train.jsonl"),
            eval = (string?)null, eos = false, started,
        }));
        if (log.Length > 0)
        {
            File.WriteAllText(Path.Combine(run, TrainLog.FileName), string.Join("\n", log) + "\n");
        }
        if (checkpoint is { } step)
        {
            string relative = Path.Combine(Trainer.CheckpointDir, $"step-{step}");
            Directory.CreateDirectory(Path.Combine(run, relative));
            File.WriteAllText(Path.Combine(run, Trainer.LatestFile), JsonSerializer.Serialize(new { checkpoint = relative, step }));
            if (state is not null)
            {
                File.WriteAllText(Path.Combine(run, relative, Trainer.StateFile), state);
            }
        }
        if (best)
        {
            Directory.CreateDirectory(Path.Combine(run, "best"));
        }
        return run;
    }

    [Fact]
    public void Describe_Finished()
    {
        var info = TrainingRuns.Describe(Run("done", new[]
        {
            Start(0, 2), Line("eval", new { step = 0, loss = 3.7 }), Step(1, 3.8), Step(2, 3.0, eval: 3.1), End("finished", 2, "finished"),
        }, checkpoint: 2, best: true));
        Assert.Equal(TrainingRunState.Finished, info.State);
        Assert.Equal(("done", 2, 2, 2), (info.Name, info.Step, info.TotalSteps, info.CheckpointStep!.Value));
        Assert.False(info.CanResume);
        Assert.True(info.CanExport);
        Assert.True(info.HasBest);
        Assert.Equal("some/model", info.Model);
        Assert.Equal(Path.Combine(_dir, "model-a"), info.Container);
        Assert.Equal(new DateTime(2026, 12, 1, 9, 0, 0, DateTimeKind.Utc), info.Started!.Value.ToUniversalTime());
        Assert.Equal("Finished · 2 steps · loss 3.000 · best held-out 3.100 at step 2", info.Summary);
    }

    [Fact]
    public void Describe_Paused()
    {
        var info = TrainingRuns.Describe(Run("paused", new[] { Start(0, 60, 0), Step(1, 3.8), Step(27, 2.713), End("paused", 27, "PAUSE file") }, checkpoint: 27));
        Assert.Equal(TrainingRunState.Paused, info.State);
        Assert.True(info.CanResume);
        Assert.True(info.CanExport);
        Assert.False(info.HasBest);
        Assert.Equal("Paused at step 27 of 60 · loss 2.713", info.Summary);
    }

    [Fact]
    public void Describe_Interrupted_WithAndWithoutACheckpoint()
    {
        var saved = TrainingRuns.Describe(Run("cut", new[] { Start(0, 60, 0), Step(50, 2.5), Step(57, 2.4) }, checkpoint: 50));
        Assert.Equal(TrainingRunState.Interrupted, saved.State);
        Assert.True(saved.CanResume);
        Assert.Equal("Interrupted at step 57 of 60 · last saved at step 50 · loss 2.400", saved.Summary);

        var lost = TrainingRuns.Describe(Run("early", new[] { Start(0, 60, 0), Step(3, 3.5) }));
        Assert.Equal(TrainingRunState.Interrupted, lost.State);
        Assert.False(lost.CanResume);
        Assert.False(lost.CanExport);
        Assert.Contains("before the first checkpoint", lost.Summary);
    }

    [Fact]
    public void Describe_ACheckpointWhoseFolderIsGoneIsNotACheckpoint()
    {
        string run = Run("gone", new[] { Start(0, 60, 0), Step(5, 3.5) }, checkpoint: 5);
        Directory.Delete(Path.Combine(run, Trainer.CheckpointDir, "step-5"));
        var info = TrainingRuns.Describe(run);
        Assert.Null(info.CheckpointStep);
        Assert.False(info.CanResume);
    }

    [Fact]
    public void Describe_Running_WhileTheLogIsHeldOpen()
    {
        string run = Run("live", new[] { Start(0, 60, 0), Step(12, 3.1) }, checkpoint: 10);
        Assert.Equal(TrainingRunState.Running, TrainingRuns.Describe(run, _ => true).State);

        using (var writer = new StreamWriter(Path.Combine(run, TrainLog.FileName), append: true))
        {
            var info = TrainingRuns.Describe(run);
            Assert.Equal(TrainingRunState.Running, info.State);
            Assert.False(info.CanResume);
            Assert.False(info.CanExport);
            Assert.Equal("Running · step 12 of 60 · loss 3.100", info.Summary);
        }
        Assert.Equal(TrainingRunState.Interrupted, TrainingRuns.Describe(run).State);
    }

    [Fact]
    public void Describe_NotStarted_AndAFolderThatIsNotARun()
    {
        var info = TrainingRuns.Describe(Run("empty", Array.Empty<string>()));
        Assert.Equal(TrainingRunState.NotStarted, info.State);
        Assert.Equal("Did not start", info.Summary);

        string plain = Path.Combine(_dir, "runs", "notes");
        Directory.CreateDirectory(plain);
        Assert.False(TrainingRuns.IsRun(plain));
        Assert.Equal(TrainingRunState.NotStarted, TrainingRuns.Describe(plain).State);
        Assert.Equal(TrainingRunState.NotStarted, TrainingRuns.Describe(Path.Combine(_dir, "nowhere")).State);
    }

    [Fact]
    public void Describe_WithoutALog_ReadsTheCheckpointsState()
    {
        // state.json as the trainer writes it.
        string StateOf(bool finished, string? stopped) => JsonSerializer.Serialize(new TrainState
        {
            Step = 40, Finished = finished, StoppedBecause = stopped, LastLoss = 2.75, Options = new TrainOptions { Steps = 60 },
        }, new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase });

        var paused = TrainingRuns.Describe(Run("nolog-paused", Array.Empty<string>(), checkpoint: 40, state: StateOf(false, "Ctrl+C")));
        Assert.Equal((TrainingRunState.Paused, 40, 60), (paused.State, paused.Step, paused.TotalSteps));
        Assert.Equal(2.75, paused.Loss);
        Assert.True(paused.CanResume);

        var finished = TrainingRuns.Describe(Run("nolog-done", Array.Empty<string>(), checkpoint: 40, state: StateOf(true, "finished")));
        Assert.Equal(TrainingRunState.Finished, finished.State);

        var cut = TrainingRuns.Describe(Run("nolog-cut", Array.Empty<string>(), checkpoint: 40, state: StateOf(false, null)));
        Assert.Equal(TrainingRunState.Interrupted, cut.State);
        Assert.True(cut.CanResume);
    }

    [Fact]
    public void Describe_SurvivesDamagedFiles()
    {
        string run = Run("damaged", new[] { "not json", Start(0, 5, 0), "{\"kind\":\"step\",\"step\":", Step(1, 3.0) }, checkpoint: 1);
        File.WriteAllText(Path.Combine(run, "run.json"), "{ nope");
        File.WriteAllText(Path.Combine(run, Trainer.LatestFile), "also nope");
        var info = TrainingRuns.Describe(run);
        Assert.Equal(TrainingRunState.Interrupted, info.State);
        Assert.Equal(1, info.Step);
        Assert.Null(info.Container);
        Assert.Null(info.CheckpointStep);
    }

    [Fact]
    public void List_FindsRunsNewestFirst_AndSkipsOtherFolders()
    {
        Run("old", new[] { Start(0, 2, 0), End("finished", 2, "finished") }, checkpoint: 2, started: "2026-11-01T09:00:00.0000000Z");
        Run("new", new[] { Start(0, 2, 0), End("paused", 1, "Ctrl+C") }, checkpoint: 1, started: "2026-12-01T09:00:00.0000000Z");
        Directory.CreateDirectory(Path.Combine(_dir, "runs", "not-a-run"));
        var runs = TrainingRuns.List(Path.Combine(_dir, "runs"));
        Assert.Equal(new[] { "new", "old" }, runs.Select(r => r.Name));
        Assert.Equal(new[] { TrainingRunState.Paused, TrainingRunState.Finished }, runs.Select(r => r.State));
        Assert.Empty(TrainingRuns.List(Path.Combine(_dir, "no-such-folder")));
    }

    [Fact]
    public void SuggestName_IsTheModelAndTheData_AndNotAFolderThatExists()
    {
        string runs = Path.Combine(_dir, "runs");
        Assert.Equal("model-a-my_docs", TrainingRuns.SuggestName(runs, Path.Combine(_dir, "model-a") + Path.DirectorySeparatorChar, "/data/my docs.jsonl"));
        Directory.CreateDirectory(Path.Combine(runs, "model-a-my_docs"));
        Assert.Equal("model-a-my_docs-2", TrainingRuns.SuggestName(runs, Path.Combine(_dir, "model-a"), "/data/my docs.jsonl"));
        Directory.CreateDirectory(Path.Combine(runs, "model-a-my_docs-2"));
        Assert.Equal("model-a-my_docs-3", TrainingRuns.SuggestName(runs, Path.Combine(_dir, "model-a"), "/data/my docs.jsonl"));
        Assert.Equal("model-a", TrainingRuns.SuggestName(runs, "model-a", ""));
        Assert.Equal("run", TrainingRuns.SuggestName(runs, "", ""));
    }

    [Fact]
    public void RequestPause_WritesTheFileTheTrainerLooksFor()
    {
        string run = Run("pausing", new[] { Start(0, 5, 0) });
        TrainingRuns.RequestPause(run);
        Assert.True(File.Exists(Path.Combine(run, "PAUSE")));
        Assert.Equal(0, new FileInfo(Path.Combine(run, "PAUSE")).Length);
        Assert.Equal(Trainer.LatestFile, TrainingRuns.LatestFile);
    }

    // ── data files ──────────────────────────────────────────────────────────

    [Fact]
    public void DescribeData_CountsExamplesAndNamesTheKind()
    {
        Assert.StartsWith("3 examples of prompt and completion",
            TrainingData.Describe(File_("pairs.jsonl", "{\"prompt\":\"a\",\"completion\":\"b\"}\n\n{\"prompt\":\"c\",\"completion\":\"d\"}\n{\"prompt\":\"e\",\"completion\":\"f\"}")));
        Assert.StartsWith("1 example of text", TrainingData.Describe(File_("text.jsonl", "{\"text\":\"hello\"}\n")));
        Assert.StartsWith("Plain text", TrainingData.Describe(File_("notes.md", "# notes\n")));
        Assert.Contains("not JSON", TrainingData.Describe(File_("bad.jsonl", "hello\n")));
        Assert.Contains("neither", TrainingData.Describe(File_("other.jsonl", "{\"input\":\"a\"}\n")));
        Assert.Contains("empty", TrainingData.Describe(File_("empty.jsonl", "\n\n")));
        Assert.Contains("does not exist", TrainingData.Describe(Path.Combine(_dir, "absent.jsonl")));
    }

    [Theory]
    [InlineData(45, "45 s")]
    [InlineData(600, "10 min")]
    [InlineData(3 * 3600 + 5 * 60, "3 h 05 min")]
    public void Duration_ReadsAsTimeLeft(int seconds, string text)
    {
        Assert.Equal(text, TrainingRuns.Duration(TimeSpan.FromSeconds(seconds)));
    }
}
