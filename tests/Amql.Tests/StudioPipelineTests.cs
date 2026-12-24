using System.Text.Json;
using Amql.Gui.Pipeline;
using Amql.Gui.Tokenizing;
using Amql.Gui.Training;
using Amql.Train;

namespace Amql.Tests;

/// <summary>
/// AMQL Studio's Pipeline page without its UI (src/Amql.Gui/Pipeline, compiled into this project): the pipeline
/// document and its folder, which stage is next, what one stage gives the next, and how a stage's run folder reads.
/// </summary>
public sealed class StudioPipelineTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-studio-pipeline-" + Guid.NewGuid().ToString("N"));

    public StudioPipelineTests() => Directory.CreateDirectory(_dir);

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

    private PipelineDocument NewPipeline(string name = "My model")
    {
        var doc = PipelineDocument.Template(name);
        doc.Folder = PipelineStore.NewFolder(_dir, name);
        return doc;
    }

    private static readonly DateTime Now = new(2026, 12, 24, 15, 30, 0);

    // ── the document ────────────────────────────────────────────────────────

    [Fact]
    public void Template_LinksEachStageToTheOneItFollows()
    {
        var doc = NewPipeline();
        Assert.Equal(new[] { PipelineStageKind.Tokenizer, PipelineStageKind.Classify, PipelineStageKind.Validate, PipelineStageKind.Train,
            PipelineStageKind.Train, PipelineStageKind.Validate }, doc.Stages.Select(s => s.Kind));
        Assert.Equal(doc.Stages.Count, doc.Stages.Select(s => s.Id).Distinct().Count());
        var (tokenizer, classify, pre, fine) = (doc.Stages[0], doc.Stages[1], doc.Stages[3], doc.Stages[4]);
        Assert.Equal((tokenizer.Id, classify.Id), (pre.ModelFrom, pre.DataFrom));
        Assert.Equal(pre.Id, fine.ModelFrom);
        Assert.False(doc.Stages[2].Enabled);
        // Each stage holds its page's settings, and only those; a page's run names are the pipeline's to choose.
        Assert.All(doc.Stages, s => Assert.Equal(1, new object?[] { s.Train, s.Tokenizer, s.Classify, s.Validate }.Count(o => o is not null)));
        Assert.False(pre.Train!.AutoName);
    }

    [Fact]
    public void SaveAndLoad_KeepsSettingsRunsAndResults()
    {
        var doc = NewPipeline();
        var pre = doc.Stages[3];
        pre.Train!.Form.LearningRate = 3e-4;
        pre.Train.Form.Target = "server-1";
        var run = PipelinePlan.Started(pre, Path.Combine(doc.Folder, "x"), Now, server: "DGX");
        run.Stats.Add(new("Loss", "2.713"));
        run.OutputModel = "/models/out";
        doc.RunAll = true;
        doc.Orchestrator = PipelineOrchestrators.Remote("server-1");
        PipelineStore.Save(doc);

        var back = PipelineStore.Load(doc.Folder);
        Assert.Equal(doc.Folder, back.Folder);
        Assert.True(back.RunAll);
        Assert.Equal("server-1", PipelineOrchestrators.RemoteId(back.Orchestrator));
        var stage = back.Stages[3];
        Assert.Equal(3e-4, stage.Train!.Form.LearningRate);
        Assert.Equal("server-1", stage.Train.Form.Target);
        Assert.Equal(PipelineStageStatus.Running, stage.Status);
        Assert.Equal(("DGX", "/models/out"), (stage.Latest!.Server, stage.Latest.OutputModel));
        Assert.Equal(new PipelineStat("Loss", "2.713"), stage.Latest.Stats.Single());
        // Enums are written as words, so the file reads by hand.
        Assert.Contains("\"kind\": \"train\"", File.ReadAllText(Path.Combine(doc.Folder, PipelineStore.FileName)));
        Assert.Empty(Directory.GetFiles(doc.Folder, "*.tmp"));
    }

    [Fact]
    public void Load_RefusesANewerFileAndMendsDuplicateIds()
    {
        string folder = Path.Combine(_dir, "hand");
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, PipelineStore.FileName), """{ "version": 99, "stages": [] }""");
        Assert.Throws<InvalidDataException>(() => PipelineStore.Load(folder));

        File.WriteAllText(Path.Combine(folder, PipelineStore.FileName),
            """{ "name": "h", "stages": [ { "id": "a", "kind": "train" }, { "id": "a", "kind": "classify" } ] }""");
        var doc = PipelineStore.Load(folder);
        Assert.NotEqual(doc.Stages[0].Id, doc.Stages[1].Id);
        Assert.NotNull(doc.Stages[0].Train);
        Assert.NotNull(doc.Stages[1].Classify);

        File.WriteAllText(Path.Combine(folder, PipelineStore.FileName), "{ not json");
        Assert.Throws<InvalidDataException>(() => PipelineStore.Load(folder));
    }

    [Fact]
    public void List_NewestFirst_LeavesOutDamagedOnes()
    {
        var a = NewPipeline("a");
        PipelineStore.Save(a);
        var b = NewPipeline("b");
        PipelineStore.Save(b);
        b.Description = "later";
        Thread.Sleep(20);
        PipelineStore.Save(b);
        string broken = Path.Combine(_dir, "broken");
        Directory.CreateDirectory(broken);
        File.WriteAllText(Path.Combine(broken, PipelineStore.FileName), "nope");
        Assert.Equal(new[] { "b", "a" }, PipelineStore.List(_dir).Select(d => d.Name));
        Assert.NotEqual(a.Folder, NewPipeline("a").Folder);     // a new pipeline of the same name gets a folder of its own
    }

    [Fact]
    public void CopyWithoutRuns_KeepsTheStagesNotTheirRuns()
    {
        var doc = NewPipeline();
        PipelinePlan.Started(doc.Stages[0], Path.Combine(doc.Folder, "r"), Now);
        doc.RunAll = true;
        var copy = PipelineStore.CopyWithoutRuns(doc, "copy", Path.Combine(_dir, "copy"));
        Assert.Equal(doc.Stages.Select(s => (s.Id, s.Kind, s.ModelFrom, s.DataFrom)), copy.Stages.Select(s => (s.Id, s.Kind, s.ModelFrom, s.DataFrom)));
        Assert.All(copy.Stages, s => Assert.Empty(s.Runs));
        Assert.False(copy.RunAll);
        Assert.Single(doc.Stages[0].Runs);
    }

    [Fact]
    public void RemoveAndMove_DropReferencesThatNoLongerPointBack()
    {
        var doc = NewPipeline();
        var (tokenizer, pre, fine) = (doc.Stages[0], doc.Stages[3], doc.Stages[4]);
        Assert.True(doc.Move(fine, -1));                    // fine-tune before pre-train: its model can no longer come from it
        Assert.Equal("", fine.ModelFrom);
        Assert.Equal(tokenizer.Id, pre.ModelFrom);
        Assert.False(doc.Move(doc.Stages[0], -1));
        doc.Remove(tokenizer);
        Assert.Equal("", pre.ModelFrom);
        Assert.Contains(fine, PipelinePlan.ModelSources(doc, pre));
        Assert.DoesNotContain(doc.Stages[0], PipelinePlan.ModelSources(doc, pre));     // a classify stage leaves no model
    }

    // ── what is next, and what flows between stages ─────────────────────────

    [Fact]
    public void Next_IsTheFirstStageOnAndNotDone()
    {
        var doc = NewPipeline();
        Assert.Same(doc.Stages[0], PipelinePlan.Next(doc));
        PipelinePlan.Started(doc.Stages[0], Path.Combine(doc.Folder, "t"), Now).Status = PipelineStageStatus.Completed;
        PipelinePlan.Started(doc.Stages[1], Path.Combine(doc.Folder, "c"), Now).Status = PipelineStageStatus.Paused;
        Assert.Same(doc.Stages[1], PipelinePlan.Next(doc));
        doc.Stages[1].Latest!.Status = PipelineStageStatus.Completed;
        Assert.Same(doc.Stages[3], PipelinePlan.Next(doc));       // the scoring stage is off
        foreach (var s in doc.Stages.Skip(3))
        {
            PipelinePlan.Started(s, Path.Combine(doc.Folder, s.Id), Now).Status = PipelineStageStatus.Completed;
        }
        Assert.Null(PipelinePlan.Next(doc));
    }

    [Fact]
    public void Inputs_ComeFromTheStagesTheyNameOnceDone()
    {
        var doc = NewPipeline();
        var (tokenizer, classify, pre) = (doc.Stages[0], doc.Stages[1], doc.Stages[3]);
        pre.Train!.Form.Container = "/models/own";
        Assert.Equal(2, PipelinePlan.Blockers(doc, pre).Count);
        PipelinePlan.ApplyInputs(doc, pre);
        Assert.Equal("/models/own", pre.Train.Form.Container);     // nothing ready: the form keeps its own

        var t = PipelinePlan.Started(tokenizer, Path.Combine(doc.Folder, "t"), Now);
        t.Status = PipelineStageStatus.Completed;
        Assert.Contains(PipelinePlan.Blockers(doc, pre), p => p.Contains("left no model"));
        t.OutputModel = "/models/fresh";
        var c = PipelinePlan.Started(classify, Path.Combine(doc.Folder, "c"), Now);
        c.Status = PipelineStageStatus.Completed;
        c.OutputData = ["/runs/c/keep-0001.jsonl", "/runs/c/keep-0002.jsonl"];
        Assert.Empty(PipelinePlan.Blockers(doc, pre));
        PipelinePlan.ApplyInputs(doc, pre);
        Assert.Equal("/models/fresh", pre.Train.Form.Container);
        Assert.Equal(c.OutputData, pre.Train.Form.DataFiles);

        pre.ModelFrom = "gone";
        Assert.Contains(PipelinePlan.Blockers(doc, pre), p => p.Contains("no longer in the pipeline"));
    }

    [Fact]
    public void PrepareRun_PutsEachRunInTheStagesFolder_NeverOverAnEarlierOne()
    {
        var doc = NewPipeline();
        var pre = doc.Stages[3];
        string first = PipelinePlan.PrepareRun(doc, pre, Now);
        Assert.Equal(Path.Combine(PipelineStore.StageFolder(doc, pre), $"train-{pre.Id}-20261224-153000"), first);
        Assert.Equal(first, pre.Train!.Form.RunDirectory);
        Assert.Equal(PipelineStore.StageFolder(doc, pre), pre.Train.RunsFolder);
        Assert.Equal(first, PipelinePlan.PrepareRun(doc, pre, Now));        // still free: the same
        Directory.CreateDirectory(first);
        string second = PipelinePlan.PrepareRun(doc, pre, Now);
        Assert.NotEqual(first, second);
        Assert.Equal(PipelineStore.StageFolder(doc, pre), Path.GetDirectoryName(second));

        // A run folder typed elsewhere is brought back into the stage's folder.
        pre.Train.Form.RunDirectory = Path.Combine(_dir, "elsewhere", "mine");
        Assert.Equal(PipelineStore.StageFolder(doc, pre), Path.GetDirectoryName(PipelinePlan.PrepareRun(doc, pre, Now)));

        var classify = doc.Stages[1];
        string c = PipelinePlan.PrepareRun(doc, classify, Now);
        Assert.Equal((PipelineStore.StageFolder(doc, classify), Path.GetFileName(c)), (classify.Classify!.RunsFolder, classify.Classify.RunName));
        Assert.Equal(c, PipelinePlan.FormRunDirectory(classify));
        Assert.Same(classify, PipelinePlan.StageOf(doc, c));
    }

    [Fact]
    public void Started_SameFolderIsAResumeNotANewRun()
    {
        var stage = NewPipeline().Stages[3];
        var run = PipelinePlan.Started(stage, Path.Combine(_dir, "r1"), Now);
        run.Status = PipelineStageStatus.Paused;
        run.Message = "paused";
        Assert.Same(run, PipelinePlan.Started(stage, Path.Combine(_dir, "r1") + Path.DirectorySeparatorChar, Now.AddHours(1)));
        Assert.Equal((PipelineStageStatus.Running, (string?)null, Now), (run.Status, run.Message, run.Started));
        PipelinePlan.Started(stage, Path.Combine(_dir, "r2"), Now);
        Assert.Equal(2, stage.Runs.Count);
    }

    [Fact]
    public void Apply_SetsTheEndOnce()
    {
        var run = new PipelineStageRun();
        PipelinePlan.Apply(run, new PipelineReading(PipelineStageStatus.Completed, "done", [new("Loss", "1")]) { OutputModel = "/m" }, Now);
        PipelinePlan.Apply(run, new PipelineReading(PipelineStageStatus.Completed, "done", []), Now.AddHours(1));
        Assert.Equal((Now, "/m"), (run.Ended!.Value, run.OutputModel));
        PipelinePlan.Apply(run, new PipelineReading(PipelineStageStatus.Running, "again", []), Now);
        Assert.Null(run.Ended);
    }

    // ── reading run folders ─────────────────────────────────────────────────

    private static string Line(string kind, object payload)
    {
        var node = JsonSerializer.SerializeToNode(payload, new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase })!.AsObject();
        node["kind"] = kind;
        node["time"] = new DateTime(2026, 12, 1, 10, 0, 0, DateTimeKind.Utc).ToString("o");
        return node.ToJsonString();
    }

    private string TrainRun(string name, bool finished, int? checkpoint)
    {
        string run = Path.Combine(_dir, "runs", name);
        Directory.CreateDirectory(run);
        File.WriteAllText(Path.Combine(run, "run.json"), JsonSerializer.Serialize(new { container = Path.Combine(_dir, "model-a"), data = "d.jsonl" }));
        var log = new List<string>
        {
            Line("start", new { device = "CPU", step = 0, steps = 2, parameters = 10L, trained = 10L, sequences = 2, evalSequences = 0 }),
            Line("step", new StepRecord(1, 3.5, 1e-5, 0.7, 1, 100, null)),
            Line("step", new StepRecord(2, 2.5, 1e-5, 0.7, 1, 100, null)),
        };
        if (finished)
        {
            log.Add(Line("finished", new { step = 2, reason = "finished", checkpoint = "checkpoints/step-2" }));
        }
        File.WriteAllText(Path.Combine(run, TrainLog.FileName), string.Join("\n", log) + "\n");
        if (checkpoint is { } step)
        {
            string relative = Path.Combine(Trainer.CheckpointDir, $"step-{step}");
            Directory.CreateDirectory(Path.Combine(run, relative));
            File.WriteAllText(Path.Combine(run, Trainer.LatestFile), JsonSerializer.Serialize(new { checkpoint = relative, step }));
        }
        return run;
    }

    [Fact]
    public void Train_FinishedRunLeavesTheModelItsResultNames()
    {
        var doc = NewPipeline();
        var pre = doc.Stages[3];
        string run = TrainRun("done", finished: true, checkpoint: 2);
        var reading = PipelineReadings.Read(pre, run, _ => false);
        Assert.Equal(PipelineStageStatus.Completed, reading.Status);
        Assert.Equal(Path.Combine(_dir, "model-a"), reading.OutputModel);           // updated in place: the model trained
        Assert.Contains(reading.Stats, s => s == new PipelineStat("Steps", "2 of 2"));
        Assert.Contains(reading.Stats, s => s == new PipelineStat("Loss", "2.500"));

        pre.Train!.Form.Result = TrainingResult.NewModel;
        pre.Train.Form.NewModel = "/models/new";
        Assert.Equal("/models/new", PipelineReadings.Read(pre, run, _ => false).OutputModel);
        pre.Train.Form.Result = TrainingResult.PatchOnly;
        Assert.Null(PipelineReadings.Read(pre, run, _ => false).OutputModel);
    }

    [Fact]
    public void Train_InterruptedRunIsPausedWithACheckpointFailedWithout()
    {
        var pre = NewPipeline().Stages[3];
        var paused = PipelineReadings.Read(pre, TrainRun("cut", finished: false, checkpoint: 1), _ => false);
        Assert.Equal(PipelineStageStatus.Paused, paused.Status);
        Assert.Null(paused.OutputModel);
        var failed = PipelineReadings.Read(pre, TrainRun("lost", finished: false, checkpoint: null), _ => false);
        Assert.Equal(PipelineStageStatus.Failed, failed.Status);
        Assert.Contains("Run the stage again", failed.Message);
        Assert.Equal(PipelineStageStatus.Running, PipelineReadings.Read(pre, TrainRun("going", finished: false, checkpoint: 1), _ => true).Status);
        Assert.Equal(PipelineStageStatus.NotStarted, PipelineReadings.Read(pre, Path.Combine(_dir, "none"), _ => false).Status);
    }

    [Fact]
    public void Train_RemoteMirrorThatStoppedBeingFollowedStillReadsAsRunning()
    {
        var pre = NewPipeline().Stages[3];
        string run = TrainRun("remote", finished: false, checkpoint: null);
        File.WriteAllText(Path.Combine(run, TrainingRuns.RemoteFile), """{ "server": "s1", "run": "remote", "serverName": "DGX-01" }""");
        var reading = PipelineReadings.Read(pre, run, _ => false);
        Assert.Equal(PipelineStageStatus.Running, reading.Status);
        Assert.Contains("DGX-01", reading.Message);
    }

    [Fact]
    public void Tokenizer_NewTokenizerIsDoneOnlyOnceItIsInTheModel()
    {
        var stage = NewPipeline().Stages[0];
        stage.Tokenizer!.Form.Container = "/models/base";
        var finished = new TokenizerRunInfo { Directory = "/r", State = TokenizerRunState.Finished, Vocab = 32000, BytesPerToken = 4.2 };
        var reading = PipelineReadings.Tokenizer(finished, stage);
        Assert.Equal(PipelineStageStatus.Paused, reading.Status);
        Assert.Contains("not yet in base", reading.Message);
        Assert.Null(reading.OutputModel);

        PipelinePlan.Started(stage, "/r", Now).Applied = true;
        reading = PipelineReadings.Tokenizer(finished, stage);
        Assert.Equal((PipelineStageStatus.Completed, "/models/base"), (reading.Status, reading.OutputModel));
        Assert.Contains(reading.Stats, s => s == new PipelineStat("Tokens", 32000.ToString("N0")));

        stage.ApplyTokenizer = false;
        stage.Latest!.Applied = false;
        Assert.Equal(PipelineStageStatus.Completed, PipelineReadings.Tokenizer(finished, stage).Status);

        // An adjustment written to a new container leaves that container.
        stage.Tokenizer.Form.Mode = TokenizerMode.Adjust;
        stage.Tokenizer.Form.Output = TokenizerOutput.NewModel;
        stage.Tokenizer.Form.NewModel = "/models/grown";
        Assert.Equal("/models/grown", PipelineReadings.Tokenizer(finished, stage).OutputModel);
        Assert.Equal(PipelineStageStatus.Failed,
            PipelineReadings.Tokenizer(new TokenizerRunInfo { Directory = "/r", State = TokenizerRunState.Failed, Error = "x" }, stage).Status);
    }

    [Fact]
    public void Validate_StoppedWithAReportCountsAsDone()
    {
        var report = ValidationReportView.Parse(JsonDocument.Parse("""{ "rows": 10, "all": { "rows": 10, "loss": 2.25 } }""").RootElement);
        Assert.NotNull(report);
        var done = PipelineReadings.Validate(new ValidationInfo { Directory = "/v", State = ValidationState.Stopped, Report = report });
        Assert.Equal(PipelineStageStatus.Completed, done.Status);
        Assert.Contains(done.Stats, s => s == new PipelineStat("Loss", "2.250"));
        Assert.Equal(PipelineStageStatus.Failed, PipelineReadings.Validate(new ValidationInfo { Directory = "/v", State = ValidationState.Interrupted }).Status);
    }

    [Fact]
    public void Orchestrators_AreNamedAndTold()
    {
        Assert.False(PipelineOrchestrators.IsServer(PipelineOrchestrators.Studio));
        Assert.True(PipelineOrchestrators.IsServer(PipelineOrchestrators.LocalServer));
        Assert.True(PipelineOrchestrators.IsServer(PipelineOrchestrators.Remote("a")));
        Assert.Equal("DGX-01", PipelineText.Orchestrator(PipelineOrchestrators.Remote("a"), id => id == "a" ? "DGX-01" : null));
        Assert.Equal("AMQL Studio", PipelineText.Orchestrator(PipelineOrchestrators.Studio, _ => null));
        var pre = NewPipeline().Stages[3];
        Assert.Equal("This computer", pre.RunsOn(_ => "x"));
        pre.Train!.Form.Target = "a";
        Assert.Equal("DGX-01", pre.RunsOn(id => id == "a" ? "DGX-01" : null));
    }

    // ── a pipeline handed to a server ───────────────────────────────────────

    /// <summary>The template with its training stages on remote server "a", orchestrated from the local server.</summary>
    private PipelineDocument HandedPipeline()
    {
        var doc = NewPipeline();
        doc.Orchestrator = PipelineOrchestrators.LocalServer;
        foreach (var s in doc.Stages.Where(s => s.Kind == PipelineStageKind.Train))
        {
            s.Train!.Form.Target = "a";
            s.Train.Form.Container = @"C:\models\base";
        }
        return doc;
    }

    [Fact]
    public void HandsOver_OnlyRemoteTrainingStagesOfAServerPipeline()
    {
        var doc = HandedPipeline();
        var (tokenizer, pre) = (doc.Stages[0], doc.Stages[3]);
        Assert.True(PipelinePlan.HandsOver(doc, pre));
        Assert.False(PipelinePlan.HandsOver(doc, tokenizer));
        pre.Train!.Form.TrainLoaded = true;
        Assert.False(PipelinePlan.HandsOver(doc, pre));         // over a loaded model: Studio runs it
        pre.Train.Form.TrainLoaded = false;
        pre.Train.Form.Target = "";
        Assert.False(PipelinePlan.HandsOver(doc, pre));         // on this computer
        pre.Train.Form.Target = "a";
        doc.Orchestrator = PipelineOrchestrators.Studio;
        Assert.False(PipelinePlan.HandsOver(doc, pre));
    }

    [Fact]
    public void HandOverSeries_TakesTheTrainingStagesInARow_StopsAtOneStudioRuns()
    {
        var doc = HandedPipeline();
        var (pre, fine, check) = (doc.Stages[3], doc.Stages[4], doc.Stages[5]);
        Assert.Equal([pre], PipelinePlan.HandOverSeries(doc, pre, runAll: false));
        Assert.Equal([pre, fine], PipelinePlan.HandOverSeries(doc, pre, runAll: true));     // the validate stage after runs from Studio
        // A stage taking its model from one that keeps only its patch ends the series before it.
        pre.Train!.Form.Result = TrainingResult.PatchOnly;
        Assert.Equal([pre], PipelinePlan.HandOverSeries(doc, pre, runAll: true));
        pre.Train.Form.Result = TrainingResult.NewModel;
        pre.Train.Form.NewModel = "base-pre";
        Assert.Equal("base-pre", PipelinePlan.PlannedModel(pre));
        // What an earlier stage of the series will leave counts as there; a stage not handed over still must be done.
        Assert.Empty(PipelinePlan.Blockers(doc, fine, [pre]));
        Assert.NotEmpty(PipelinePlan.Blockers(doc, fine));
        Assert.NotEmpty(PipelinePlan.Blockers(doc, check, [pre, fine]));
        _ = check;
    }

    [Fact]
    public void ServerStep_ReadsAsTheStagesRun()
    {
        var run = new PipelineStageRun { OutputModel = "base-pre", Stats = [new("Loss", "2.1")] };
        PipelineReading Read(string state, string? model = null) =>
            PipelinePlan.ServerStep(new Amql.Gui.Services.ServerPipelineStep("stage-4", "r", state, null, null, null, model, 30, 100), run, "DGX-01");
        Assert.Equal(PipelineStageStatus.NotStarted, Read("waiting").Status);
        Assert.Contains("DGX-01", Read("waiting").Message);
        Assert.Equal(PipelineStageStatus.Running, Read("running").Status);
        Assert.Equal(PipelineStageStatus.Running, Read("baking").Status);
        Assert.Equal(PipelineStageStatus.Paused, Read("paused").Status);
        Assert.Equal(PipelineStageStatus.Failed, Read("interrupted").Status);
        var done = Read("done", "base-pre@2");
        Assert.Equal(PipelineStageStatus.Completed, done.Status);
        Assert.Equal("base-pre@2", done.OutputModel);
        Assert.Equal("base-pre", Read("done").OutputModel);                 // as planned when the server names none
        Assert.Equal(["Steps", "Loss"], Read("running").Stats.Select(s => s.Name));
        Assert.Equal(PipelineStageStatus.NotStarted, Read("").Status);
    }

    [Fact]
    public void ServerPipelineName_IsOneAServerTakes()
    {
        var doc = NewPipeline("Chat model: v2 / test");
        string name = PipelinePlan.ServerPipelineName(doc, Now);
        Assert.Equal("chat-model--v2---test-20261224-153000", name);
        Assert.True(name.Length <= 64 && name.All(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '_' or '.'));
        doc.Name = new string('x', 200);
        Assert.True(PipelinePlan.ServerPipelineName(doc, Now).Length <= 64);
    }

    [Fact]
    public void Settle_AHandedOverRunIsDoneOnlyOnceItsServerPutItInTheStore()
    {
        var finished = new PipelineReading(PipelineStageStatus.Completed, "Finished", []) { OutputModel = "base" };
        var handed = new PipelineStageRun { Orchestrated = "DGX-01", Status = PipelineStageStatus.Running };
        var settled = PipelinePlan.Settle(handed, finished);
        Assert.Equal(PipelineStageStatus.Failed, settled.Status);
        Assert.Null(settled.OutputModel);
        Assert.Contains("DGX-01", settled.Message);
        handed.Baked = true;
        Assert.Equal(PipelineStageStatus.Completed, PipelinePlan.Settle(handed, finished).Status);
        // A Studio run is as its folder says.
        Assert.Equal(PipelineStageStatus.Completed, PipelinePlan.Settle(new PipelineStageRun(), finished).Status);
    }

    [Fact]
    public void Settle_ACompletedStageKeepsItWhenItsFolderCannotBeRead()
    {
        var done = new PipelineStageRun { Status = PipelineStageStatus.Completed, Summary = "Finished", OutputModel = "m", Stats = [new("Loss", "2.0")] };
        var unread = new PipelineReading(PipelineStageStatus.NotStarted, "", []);
        var settled = PipelinePlan.Settle(done, unread);
        Assert.Equal(PipelineStageStatus.Completed, settled.Status);
        Assert.Equal("m", settled.OutputModel);
        Assert.NotNull(settled.Message);
    }

    [Fact]
    public void RunNames_DifferBetweenStagesPreparedInTheSameSecond()
    {
        var doc = NewPipeline();
        var (pre, fine) = (doc.Stages[3], doc.Stages[4]);
        Assert.NotEqual(Path.GetFileName(PipelinePlan.PrepareRun(doc, pre, Now)), Path.GetFileName(PipelinePlan.PrepareRun(doc, fine, Now)));
    }
}
