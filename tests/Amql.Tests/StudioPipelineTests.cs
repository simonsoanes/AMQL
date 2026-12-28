using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Gui.Pipeline;
using Amql.Gui.Services;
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
    // ── the drafter stage ───────────────────────────────────────────────────

    private PipelineDocument DrafterPipeline(out PipelineStage pre, out PipelineStage drafter)
    {
        var doc = new PipelineDocument { Name = "Drafters" };
        doc.Folder = PipelineStore.NewFolder(_dir, "Drafters");
        pre = doc.Add(PipelineStageKind.Train, "Pre-train");
        drafter = doc.Add(PipelineStageKind.Drafter);
        drafter.ModelFrom = pre.Id;
        return doc;
    }

    /// <summary>A run's status as the server writes it (snake_case), parsed so its numbers read as the server's do.</summary>
    private static JsonObject Info(string state, string? figures = null, string? promotion = null) => JsonNode.Parse($$"""
        {"name":"r","state":"{{state}}","model":"m","tokens_budget":5000000,"tokens_seen":1250000,"anchors_trained":4096,"step":80,
         "progress":0.25,"held_out":{"tokens":1000000,"anchors":4000,"step":70,"loss":2.3456,"kept_a_block":0.412,
           "rows_kept":[0.9,0.7],"rows_given_previous":[0.9,0.78],"seconds":12.5},
         "note":"Known: 87.6% ...","folder":"/train/.drafter-runs/r",
         "speed":{"trainer_anchors_per_second":310.5,"making_tokens_per_second":2200.25,"note":"apart"},
         "memory":{"train_gb":7.5}
         {{(figures is null ? "" : $",\"measure\":{{\"passed\":{(figures.Contains("\"pass\":false") ? "false" : "true")},\"figures\":[{figures}]}}")}}
         {{(promotion is null ? "" : ",\"promotion\":" + promotion)}}}
        """)!.AsObject();

    private const string FailingAgreement =
        """{"name":"agreement","value":0.876,"bar":0.97,"pass":false,"detail":"0.876 under 0.97"},{"name":"row-1 margins","value":0.4,"bar":null,"pass":null,"detail":"shown"}""";

    private const string PassingAgreement = """{"name":"agreement","value":0.98,"bar":0.97,"pass":true,"detail":"ok"}""";

    [Fact]
    public void Drafter_SaveAndLoad_KeepsItsSettingsNeverTheToken_PromoteOffByDefault()
    {
        var doc = DrafterPipeline(out _, out var stage);
        Assert.Equal("Drafter", PipelineText.KindTitle(PipelineStageKind.Drafter));
        Assert.Equal("Drafter page", PipelineText.KindPage(PipelineStageKind.Drafter));
        Assert.NotNull(stage.Drafter);
        Assert.False(stage.PromoteDrafter);
        Assert.Equal(DrafterSettings.DefaultDataset, stage.Drafter!.Form.Dataset);
        var f = stage.Drafter.Form;
        f.Target = "server-1";
        f.Model = "chat-35b";
        f.Tokens = 2_000_000;
        f.Start = "current";
        f.Weighting = "dpace";
        f.LearningRate = 1e-4;
        f.HeldOut = "prompts.txt";
        f.HfToken = "hf_secret_value";
        stage.PromoteDrafter = true;
        PipelineStore.Save(doc);
        Assert.DoesNotContain("hf_secret_value", File.ReadAllText(Path.Combine(doc.Folder, PipelineStore.FileName)));

        var back = PipelineStore.Load(doc.Folder).Stages[1];
        Assert.Equal(PipelineStageKind.Drafter, back.Kind);
        var b = back.Drafter!.Form;
        Assert.Equal(("server-1", "chat-35b", 2_000_000L, "current", "dpace", 1e-4, "prompts.txt"), (b.Target, b.Model, b.Tokens, b.Start, b.Weighting, b.LearningRate, b.HeldOut));
        Assert.Null(b.HfToken);
        Assert.True(back.PromoteDrafter);
        Assert.Equal("server-1", back.Target);
        Assert.Equal("chat-35b", back.FormModel);

        // A pipeline saved before the setting existed reads it as off.
        string old = System.Text.RegularExpressions.Regex.Replace(File.ReadAllText(Path.Combine(doc.Folder, PipelineStore.FileName)), "\"promoteDrafter\": (true|false),", "");
        Assert.DoesNotContain("promoteDrafter", old);
        Assert.False(PipelineStore.Parse(old, doc.Folder).Stages[1].PromoteDrafter);
        // A stage written by hand with no settings gets them.
        var bare = PipelineStore.Parse("""{"stages":[{"id":"d","kind":"drafter"}]}""", doc.Folder).Stages[0];
        Assert.Equal(DrafterSettings.DefaultDataset, bare.Drafter!.Form.Dataset);
    }

    [Fact]
    public void Drafter_Plan_TakesTheModelOfTheStageBeforeNotItsData_AndRunsInTheStagesFolder()
    {
        var doc = DrafterPipeline(out var pre, out var drafter);
        Assert.True(PipelinePlan.TakesModel(PipelineStageKind.Drafter));
        Assert.False(PipelinePlan.TakesData(PipelineStageKind.Drafter));
        Assert.Equal([pre], PipelinePlan.ModelSources(doc, drafter));
        Assert.Contains(PipelinePlan.Blockers(doc, drafter), b => b.Contains("Pre-train"));
        drafter.DataFrom = "nonsense";
        Assert.DoesNotContain(PipelinePlan.Blockers(doc, drafter), b => b.Contains("data"));     // a drafter takes no data from a stage
        var run = PipelinePlan.Started(pre, Path.Combine(doc.Folder, "pre-run"), Now);
        run.Status = PipelineStageStatus.Completed;
        run.OutputModel = @"D:\models\chat-pre";
        Assert.Empty(PipelinePlan.Blockers(doc, drafter));
        PipelinePlan.ApplyInputs(doc, drafter);
        Assert.Equal("chat-pre", drafter.Drafter!.Form.Model);       // the id the server serves it as
        string dir = PipelinePlan.PrepareRun(doc, drafter, Now);
        Assert.Equal(PipelineStore.StageFolder(doc, drafter), Path.GetDirectoryName(dir));
        Assert.Equal(dir, PipelinePlan.FormRunDirectory(drafter));
        string name = DrafterRuns.RunName(dir);
        Assert.True(name.Length <= 64 && name.All(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '_' or '.'));
        // Handed over only in a pipeline a server orchestrates.
        Assert.False(PipelinePlan.HandsOver(doc, drafter));
        doc.Orchestrator = PipelineOrchestrators.LocalServer;
        Assert.True(PipelinePlan.HandsOver(doc, drafter));
    }

    [Fact]
    public void Drafter_Request_IsWhatTheServerTakes_DefaultDatasetLeftToIt_NoPromote_TokenOnlyWhenGiven()
    {
        var f = new DrafterSettings { Model = "m", Tokens = 1_000_000, Layers = 4 };
        var body = f.RequestBody();
        Assert.Null(body["data"]);                   // the server's default, with its refusal and multilingual parts skipped
        Assert.Null(body["promote"]);                // a run never promotes itself
        Assert.Null(body["hfToken"]);
        Assert.Equal("mtp", (string?)body["start"]);
        // The server's own parser takes it (unknown fields would be refused).
        string root = Path.Combine(_dir, "train-root");
        Directory.CreateDirectory(root);
        var parsed = Amql.Server.DrafterRequest.Parse(JsonDocument.Parse(body.ToJsonString()).RootElement, root);
        Assert.Equal(("m", 4, 1_000_000L), (parsed.Model, parsed.Layers, parsed.Options.Tokens));
        Assert.Equal(Amql.Cli.DrafterJob.DefaultSkips, parsed.Options.Skips);

        f.Dataset = "hf://datasets/owner/other";
        f.HfToken = "hf_x";
        body = f.RequestBody();
        Assert.Equal("hf://datasets/owner/other", (string?)body["data"]![0]);
        Assert.Equal("hf_x", (string?)body["hfToken"]);
        Assert.Equal("hf://datasets/owner/other", Amql.Server.DrafterRequest.Parse(JsonDocument.Parse(body.ToJsonString()).RootElement, root).Options.Data.Single());

        f.UseDataset = false;
        Assert.Contains(f.Problems(), p => p.Contains("file"));
        f.DataFiles = ["chat.jsonl"];
        Assert.Empty(f.Problems());
        Assert.Equal("chat.jsonl", (string?)f.RequestBody()["data"]![0]);
        Assert.NotEmpty(new DrafterSettings().Problems());          // no model
    }

    [Fact]
    public void Drafter_HandedOverStep_IsKindDrafter_PromotesOnlyWhenTheStageAsks()
    {
        var doc = DrafterPipeline(out _, out var stage);
        stage.Drafter!.Form.Model = "m";
        var request = stage.Drafter.Form.RequestBody();
        var off = DrafterFlow.Step(stage.Id, stage.Title, "http://dgx-01:8080/", "key-1", "drafter-run", request, stage.PromoteDrafter);
        Assert.Equal(("drafter", "none", "http://dgx-01:8080", "key-1"), ((string?)off["kind"], (string?)off["result"], (string?)off["url"], (string?)off["key"]));
        Assert.Null(off["start"]!["promote"]);
        stage.PromoteDrafter = true;
        var on = DrafterFlow.Step(stage.Id + "-again", stage.Title, "http://dgx-01:8080", null, "drafter-run", stage.Drafter.Form.RequestBody(), stage.PromoteDrafter);
        Assert.Equal("promote", (string?)on["result"]);
        Assert.Null(on["key"]);
        // The server's pipeline takes both.
        var steps = Amql.Server.PipelineSequence.ParseSteps(JsonDocument.Parse(new JsonObject { ["steps"] = new JsonArray(off, on) }.ToJsonString()).RootElement);
        Assert.Equal(["none", "promote"], steps.Select(s => s.Result));
        Assert.All(steps, s => Assert.Equal("drafter", s.Kind));
        _ = doc;
    }

    [Fact]
    public void Drafter_Flow_MeasuresWhenFinished_PromotesOnlyWhenAskedAndPassed()
    {
        foreach (var going in new[] { "new", "starting", "preparing", "held-out", "running", "pausing", "measuring" })
        {
            Assert.Equal(DrafterAction.Wait, DrafterFlow.Next(going, true, true));
        }
        Assert.Equal(DrafterAction.Measure, DrafterFlow.Next("finished", true, false));
        Assert.Equal(DrafterAction.Done, DrafterFlow.Next("finished", false, false));
        Assert.Equal(DrafterAction.Done, DrafterFlow.Next("measured", true, false));       // passed, but not asked to promote
        Assert.Equal(DrafterAction.Promote, DrafterFlow.Next("measured", true, true));
        Assert.Equal(DrafterAction.Done, DrafterFlow.Next("rejected", true, true));        // the gate refused it: done, not failed
        Assert.Equal(DrafterAction.Done, DrafterFlow.Next("promoted", true, true));
        Assert.Equal(DrafterAction.Paused, DrafterFlow.Next("paused", true, true));
        Assert.Equal(DrafterAction.Paused, DrafterFlow.Next("interrupted", true, true));
        Assert.Equal(DrafterAction.Stopped, DrafterFlow.Next("stopped", true, true));
        Assert.Equal(DrafterAction.Failed, DrafterFlow.Next("failed", true, true));
    }

    /// <summary>A server that answers a run's states in turn, and records what it was asked.</summary>
    private sealed class FakeDrafterServer(params JsonObject[] states) : IDrafterServer
    {
        private int _at;
        public List<string> Calls { get; } = new();
        public ApiResult<JsonObject>? PromoteAnswer { get; set; }

        private static ApiResult<JsonObject> Ok(JsonObject o) => new(o, 200, null, null, false);

        public Task<ApiResult<JsonObject>> StartDrafterRunAsync(string run, JsonObject request, CancellationToken cancel = default)
        {
            Calls.Add("start " + run);
            return Task.FromResult(Ok(states[0]));
        }

        public Task<ApiResult<JsonObject>> GetDrafterRunAsync(string run, CancellationToken cancel = default)
        {
            Calls.Add("get");
            return Task.FromResult(Ok((JsonObject)states[Math.Min(_at++, states.Length - 1)].DeepClone()));
        }

        public Task<ApiResult<JsonObject>> MeasureDrafterRunAsync(string run, CancellationToken cancel = default)
        {
            Calls.Add("measure");
            return Task.FromResult(Ok(Info("measuring")));
        }

        public Task<ApiResult<JsonObject>> PromoteDrafterRunAsync(string run, CancellationToken cancel = default)
        {
            Calls.Add("promote");
            return Task.FromResult(PromoteAnswer ?? Ok(JsonNode.Parse("""{"promoted":true,"container":"chat","from_version":3,"to_version":4,"peers":"not offered: this changes this node only"}""")!.AsObject()));
        }
    }

    private static async Task<List<DrafterAction>> Drive(FakeDrafterServer server, DrafterRunRecord record, int looks)
    {
        var actions = new List<DrafterAction>();
        for (int i = 0; i < looks; i++)
        {
            actions.Add(await DrafterDriver.LookAsync(server, record));
        }
        return actions;
    }

    [Fact]
    public async Task Drafter_Driver_MeasuresThenStops_WhenNotAskedToPromote()
    {
        var server = new FakeDrafterServer(Info("running"), Info("finished"), Info("measuring"), Info("measured", PassingAgreement));
        var record = new DrafterRunRecord { Run = "r", PromoteIfGatePasses = false };
        var actions = await Drive(server, record, 4);
        Assert.Equal([DrafterAction.Wait, DrafterAction.Measure, DrafterAction.Wait, DrafterAction.Done], actions);
        Assert.DoesNotContain("promote", server.Calls);
        Assert.Equal(1, server.Calls.Count(c => c == "measure"));
        var reading = PipelineReadings.Drafter(record);
        Assert.Equal(PipelineStageStatus.Completed, reading.Status);
        Assert.Contains("/train/.drafter-runs/r", reading.Message);         // where the drafter is
        Assert.Contains("separate, explicit step", reading.Message);
    }

    [Fact]
    public async Task Drafter_Driver_PromotesAfterAPassingMeasure_WhenAsked()
    {
        var server = new FakeDrafterServer(Info("finished"), Info("measured", PassingAgreement));
        var record = new DrafterRunRecord { Run = "r", PromoteIfGatePasses = true };
        Assert.Equal([DrafterAction.Measure, DrafterAction.Promote], await Drive(server, record, 2));
        Assert.Equal(1, server.Calls.Count(c => c == "promote"));
        var info = record.Status!;
        Assert.Equal("promoted", info.State);
        Assert.True(info.Promotion!.Promoted);
        Assert.Contains("this node only", DrafterFlow.Describe(info.Promotion));
        var reading = PipelineReadings.Drafter(record);
        Assert.Equal(PipelineStageStatus.Completed, reading.Status);
        Assert.StartsWith("Promoted", reading.Summary);
        Assert.DoesNotContain("separate, explicit step", reading.Message ?? "");
    }

    [Fact]
    public async Task Drafter_Driver_AGateRefusalIsDone_NamesTheFailingFigures_NeverPromotes()
    {
        var server = new FakeDrafterServer(Info("finished"), Info("rejected", FailingAgreement));
        var record = new DrafterRunRecord { Run = "r", PromoteIfGatePasses = true };
        Assert.Equal([DrafterAction.Measure, DrafterAction.Done], await Drive(server, record, 2));
        Assert.DoesNotContain("promote", server.Calls);
        var reading = PipelineReadings.Drafter(record);
        Assert.Equal(PipelineStageStatus.Completed, reading.Status);
        Assert.Contains("agreement (0.876 under 0.97)", reading.Message);
        Assert.DoesNotContain("row-1", reading.Message);                     // a figure with no bar is not a failure
        Assert.Contains(reading.Stats, s => s.Name == "Gate" && s.Value.Contains("agreement"));
        var measure = record.Status!.Measure!;
        Assert.False(measure.Passed);
        Assert.Equal((0.876, 0.97), (measure.Figures[0].ValueNumber, measure.Figures[0].BarNumber));
        Assert.Null(measure.Figures[1].Pass);
    }

    [Fact]
    public async Task Drafter_Driver_APromotionRefusedIsAskedOnce_AndARolledBackReloadIsSaid()
    {
        var rolledBack = Info("measured", PassingAgreement, """{"promoted":false,"rolled_back":true,"error":"reload failed: out of memory"}""");
        var server = new FakeDrafterServer(Info("measured", PassingAgreement), rolledBack)
        {
            PromoteAnswer = new ApiResult<JsonObject>(null, 422, "the reload failed; rolled back", "promotion_rolled_back", false),
        };
        var record = new DrafterRunRecord { Run = "r", PromoteIfGatePasses = true };
        Assert.Equal([DrafterAction.Promote, DrafterAction.Done], await Drive(server, record, 2));
        Assert.Equal(1, server.Calls.Count(c => c == "promote"));
        Assert.False(record.PromoteIfGatePasses);
        var reading = PipelineReadings.Drafter(record);
        Assert.Equal(PipelineStageStatus.Completed, reading.Status);
        Assert.Contains("rolled back", reading.Message);
        Assert.Contains("not promoted", reading.Message);
    }

    [Fact]
    public async Task Drafter_Driver_AHandedOverRunIsOnlyRead()
    {
        var server = new FakeDrafterServer(Info("finished"), Info("measured", PassingAgreement));
        var record = new DrafterRunRecord { Run = "r", PromoteIfGatePasses = true, Orchestrated = "DGX-01" };
        Assert.Equal([DrafterAction.Wait, DrafterAction.Wait], await Drive(server, record, 2));
        Assert.DoesNotContain("measure", server.Calls);
        Assert.DoesNotContain("promote", server.Calls);
        // Its server measures and promotes it: what is left is not Studio's to wait for.
        Assert.Equal(PipelineStageStatus.Completed, PipelineReadings.Drafter(record).Status);
    }

    [Fact]
    public void Drafter_RunFolder_KeepsWhatWasSeen_ReadsAsTheStagesRun()
    {
        string dir = Path.Combine(_dir, "drafter-run");
        var record = new DrafterRunRecord { Run = "drafter-run", ServerLabel = "DGX-01", Model = "m", Started = Now, Info = Info("running") };
        DrafterRuns.Write(dir, record);
        Assert.True(DrafterRuns.IsRun(dir));
        var stage = new PipelineStage { Kind = PipelineStageKind.Drafter };
        stage.EnsureSettings();
        var reading = PipelineReadings.Read(stage, dir);
        Assert.Equal(PipelineStageStatus.Running, reading.Status);
        Assert.Equal("1,250,000 of 5,000,000", reading.Stats.Single(s => s.Name == "Tokens").Value);
        Assert.Equal("2.3456", reading.Stats.Single(s => s.Name == "Held-out loss").Value);
        Assert.Equal("41.2%", reading.Stats.Single(s => s.Name == "Drafts kept a block").Value);
        var info = DrafterRuns.Read(dir)!.Status!;
        Assert.Equal([0.9, 0.78], info.HeldOut!.RowsGivenPrevious);
        Assert.Equal((310.5, 2200.25), (info.TrainerAnchorsPerSecond, info.MakingTokensPerSecond));
        Assert.Equal(("train_gb", "7.5"), info.Memory.Single());
        Assert.StartsWith("Known", info.Note);
        Assert.Equal(PipelineStageStatus.NotStarted, PipelineReadings.Read(stage, Path.Combine(_dir, "none")).Status);
        record.Info = Info("failed");
        record.Info["message"] = "out of memory";
        DrafterRuns.Write(dir, record);
        reading = PipelineReadings.Read(stage, dir);
        Assert.Equal(PipelineStageStatus.Failed, reading.Status);
        Assert.Contains("out of memory", reading.Message);
        record.Info = Info("paused");
        DrafterRuns.Write(dir, record);
        Assert.Equal(PipelineStageStatus.Paused, PipelineReadings.Read(stage, dir).Status);
    }

    [Fact]
    public void Drafter_ServerStep_ReadsAsTheStagesRun()
    {
        var run = new PipelineStageRun { Server = "DGX-01" };
        PipelineReading Read(string state, JsonObject? info = null, string? message = null) => PipelinePlan.ServerStep(
            new ServerPipelineStep("stage-2", "r", state, message, null, null, null, 0, 0, "drafter", info), run, "this computer's server");
        Assert.Equal(PipelineStageStatus.NotStarted, Read("waiting").Status);
        Assert.Equal(PipelineStageStatus.Running, Read("running", Info("running")).Status);
        Assert.Equal(PipelineStageStatus.Running, Read("measuring").Status);
        Assert.Equal(PipelineStageStatus.Running, Read("promoting").Status);
        var refused = Read("done", Info("rejected", FailingAgreement), "Measured: the gate refused r: agreement (0.876 under 0.97). Nothing served changed.");
        Assert.Equal(PipelineStageStatus.Completed, refused.Status);
        Assert.Contains("agreement", refused.Message);
        Assert.Contains("/train/.drafter-runs/r", refused.Message);
        Assert.Null(refused.OutputModel);                                    // a drafter stage leaves no model for later stages
        Assert.Contains(refused.Stats, s => s.Name == "Tokens");
        var promoted = Read("done", Info("measured", PassingAgreement, """{"promoted":true,"container":"chat","from_version":1,"to_version":2}"""));
        Assert.StartsWith("Promoted", promoted.Summary);
        Assert.DoesNotContain("separate, explicit step", promoted.Message ?? "");
        // A step the server gave no kind is a training step, as before.
        var step = PipelineJson.Pipeline(JsonNode.Parse("""{"name":"p","state":"running","steps":[{"id":"a","run":"r","state":"running"},{"id":"b","run":"d","state":"running","kind":"drafter","drafter":{"state":"running"}}]}""")!.AsObject()).Steps;
        Assert.Equal(["training", "drafter"], step.Select(s => s.Kind));
        Assert.Equal("running", (string?)step[1].Drafter!["state"]);
    }

    [Fact]
    public void Drafter_PromoteWarning_SaysTheReloadTheConversationsAndThisNodeOnly()
    {
        string text = DrafterFlow.PromoteWarning("r", "chat", "DGX-01");
        Assert.Contains("reloads", text);
        Assert.Contains("wait", text);
        Assert.Contains("conversations are not carried over", text);
        Assert.Contains("Only this node changes", text);
    }
}
