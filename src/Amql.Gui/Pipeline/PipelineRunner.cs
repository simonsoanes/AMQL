using System.IO;
using Amql.Classify;
using Amql.Gui.Classify;
using Amql.Gui.Services;
using Amql.Gui.Tokenizing;
using Amql.Gui.Training;

namespace Amql.Gui.Pipeline;

/// <summary>
/// The pipeline open in Studio, and Studio as its orchestrator: it starts a stage's run through the session of the
/// stage's page (the same sessions the pages use: <see cref="TrainingSession"/>, <see cref="TokenizerTools.Session"/>,
/// <see cref="ClassifySession"/>, <see cref="ValidationSession"/>), follows every session so a run in a stage's folder
/// is the stage's run (whether the runner or the stage's page started it), keeps each stage's state and results in
/// pipeline.json, and with Run all on starts the next stage when one completes.
///
/// <para>Everything here is on the UI thread; <see cref="Changed"/> is raised on it.</para>
/// </summary>
public sealed partial class PipelineRunner
{
    public static PipelineRunner Instance { get; } = new();

    private bool _hooked;
    private bool _advancing;

    /// <summary>The pipeline on the Pipeline page; null when none is open.</summary>
    public PipelineDocument? Pipeline { get; private set; }

    /// <summary>What the runner last could not do, or why Run all stopped, in words; null when nothing.</summary>
    public string? Message { get; private set; }

    /// <summary>The pipeline, a stage's state or <see cref="Message"/> changed.</summary>
    public event Action? Changed;

    private static TrainingSession Training => TrainingSession.Instance;
    private static TokenizerSession Tokenizer => TokenizerTools.Session;
    private static ClassifySession Classify => ClassifySession.Instance;
    private static ValidationSession Validation => ValidationSession.Instance;
    private static DrafterSession Drafter => DrafterSession.Instance;

    /// <summary>Whether Studio drives this pipeline (rather than a server it was handed to).</summary>
    public bool StudioOrchestrates => Pipeline is { } p && !PipelineOrchestrators.IsServer(p.Orchestrator);

    private void Hook()
    {
        if (_hooked)
        {
            return;
        }
        _hooked = true;
        Training.Changed += () => OnSession(PipelineStageKind.Train);
        Tokenizer.Changed += () => OnSession(PipelineStageKind.Tokenizer);
        Classify.Changed += () => OnSession(PipelineStageKind.Classify);
        Validation.Changed += () => OnSession(PipelineStageKind.Validate);
        Drafter.Changed += () => OnSession(PipelineStageKind.Drafter);
        LoopAdapterSession.Changed += () => OnSession(PipelineStageKind.LoopAdapter);
    }

    private void Raise() => Changed?.Invoke();

    private void Say(string? message)
    {
        Message = message;
        Raise();
    }

    // ── opening and saving ──────────────────────────────────────────────────

    /// <summary>Opens a pipeline folder: its stages are read again from their run folders, and a stage still running
    /// (left going when Studio closed) is followed again.</summary>
    public void Open(string folder)
    {
        var doc = PipelineStore.Load(folder);
        Show(doc);
    }

    /// <summary>Makes a pipeline the open one (a new one is saved first).</summary>
    public void Show(PipelineDocument doc)
    {
        Hook();
        Pipeline = doc;
        Message = null;
        if (!PipelineStore.IsPipeline(doc.Folder))
        {
            PipelineStore.Save(doc);
        }
        var page = AppSettings.Current.Pipeline;
        page.Open = doc.Folder;
        page.AddRecent(doc.Folder);
        AppSettings.Current.Save();
        Refresh();
        FollowRunning();
        FollowServer();
        Raise();
        if (doc.RunAll)
        {
            Advance();
        }
    }

    public void Close()
    {
        Save();
        Pipeline = null;
        Message = null;
        AppSettings.Current.Pipeline.Open = null;
        AppSettings.Current.Save();
        Raise();
    }

    /// <summary>Writes pipeline.json. A failure to save is said, not thrown: the run goes on either way.</summary>
    public void Save()
    {
        if (Pipeline is not { } doc)
        {
            return;
        }
        try
        {
            PipelineStore.Save(doc);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Message = $"The pipeline could not be saved in {doc.Folder}: {e.Message}";
        }
    }

    /// <summary>The binding a stage's page is given: its settings are the stage's, saved with the pipeline.</summary>
    public StageBinding Bind(PipelineStage stage) => new() { Pipeline = Pipeline!, Stage = stage, Save = Save };

    /// <summary>Gets a stage's form ready to be shown or run: what earlier stages left goes into it, and its run folder
    /// is a new one in the stage's folder.</summary>
    public void Prepare(PipelineStage stage)
    {
        if (Pipeline is not { } doc)
        {
            return;
        }
        PipelinePlan.ApplyInputs(doc, stage);
        PipelinePlan.PrepareRun(doc, stage, DateTime.Now);
        Save();
    }

    // ── reading the stages ──────────────────────────────────────────────────

    /// <summary>Reads every stage's latest run from its folder (a run a session is showing is read when it changes).</summary>
    public void Refresh()
    {
        if (Pipeline is not { } doc)
        {
            return;
        }
        bool advance = false;
        foreach (var stage in doc.Stages)
        {
            // A run in the pipeline a server has: its state comes from that server, not from the folder here.
            if (stage.Latest is { } run && !IsOnScreen(stage, run.Directory) && !(run.Orchestrated is not null && doc.ServerPipeline is not null))
            {
                bool was = stage.Completed;
                PipelinePlan.Apply(run, PipelinePlan.Settle(run, Remembered(stage, run, PipelineReadings.Read(stage, run.Directory)), stage.Kind), DateTime.Now);
                advance |= !was && stage.Completed;
            }
        }
        Save();
        Raise();
        if (advance)
        {
            Advance();      // a stage finished out of sight (a tokenizer put into its model from its page, say)
        }
    }

    /// <summary>A remote run's mirror cannot tell a run still going from one that stopped (nor, for a run a server's
    /// pipeline ran with Studio closed, that it ran at all): what was last seen stands until it is followed again,
    /// unless the mirror shows it ended.</summary>
    private static PipelineReading Remembered(PipelineStage stage, PipelineStageRun run, PipelineReading reading) =>
        run.Server is not null && reading.Status is PipelineStageStatus.Running or PipelineStageStatus.NotStarted
        && run.Status is PipelineStageStatus.Paused or PipelineStageStatus.Failed or PipelineStageStatus.Completed
            ? reading with { Status = run.Status, Message = run.Message }
            : reading;

    private static bool IsOnScreen(PipelineStage stage, string directory) => SessionDirectory(stage.Kind) is { } d && PipelinePlan.SameFolder(d, directory);

    private static string? SessionDirectory(PipelineStageKind kind) => kind switch
    {
        PipelineStageKind.Train => Training.RunDirectory,
        PipelineStageKind.Tokenizer => Tokenizer.RunDirectory,
        PipelineStageKind.Classify => Classify.RunDirectory,
        PipelineStageKind.Drafter => Drafter.Directory,
        PipelineStageKind.LoopAdapter => LoopAdapterSession.RunDirectory,
        _ => Validation.Directory,
    };

    /// <summary>The remote server the session's run is on; null for this computer (and for the kinds that run only here).</summary>
    private static string? RemoteServerName(PipelineStageKind kind) => kind switch
    {
        PipelineStageKind.Train => Training.RemoteServerName,
        PipelineStageKind.Validate => Validation.RemoteServerName,
        PipelineStageKind.Drafter => Drafter.ServerName,
        _ => null,
    };

    private static bool SessionActive(PipelineStageKind kind) => kind switch
    {
        PipelineStageKind.Train => Training.IsActive,
        PipelineStageKind.Tokenizer => Tokenizer.IsActive,
        PipelineStageKind.Classify => Classify.IsActive,
        PipelineStageKind.Drafter => Drafter.IsActive,
        PipelineStageKind.LoopAdapter => LoopAdapterSession.IsActive,
        _ => Validation.IsActive,
    };

    /// <summary>A stage whose last run reads as still going, and whose session is free, is followed again (it was left
    /// going when Studio closed, or it trains on a server).</summary>
    private void FollowRunning()
    {
        foreach (var stage in Pipeline!.Stages)
        {
            if (stage.Latest is not { Status: PipelineStageStatus.Running } run || SessionActive(stage.Kind) || IsOnScreen(stage, run.Directory)
                || !Directory.Exists(run.Directory))
            {
                continue;
            }
            try
            {
                switch (stage.Kind)
                {
                    case PipelineStageKind.Train:
                        Training.Attach(run.Directory);
                        break;
                    case PipelineStageKind.Tokenizer:
                        Tokenizer.Attach(run.Directory, stage.Tokenizer!.Find(run.Directory));
                        break;
                    case PipelineStageKind.Classify:
                        Classify.Attach(run.Directory);
                        break;
                    case PipelineStageKind.Drafter:
                        if (run.Orchestrated is null)
                        {
                            Drafter.Show(run.Directory);        // a run the pipeline's server has is followed through it
                        }
                        break;
                    case PipelineStageKind.LoopAdapter:
                        break;      // read from its folder (loop_training.json): a process left going is not followed again
                    default:
                        Validation.Show(run.Directory);
                        break;
                }
            }
            catch (Exception e) when (e is InvalidOperationException or IOException or UnauthorizedAccessException)
            {
                run.Message = "It could not be followed again: " + e.Message;
            }
        }
    }

    /// <summary>A session changed: when the run it shows is in one of the stages' folders, the stage takes its state.</summary>
    private void OnSession(PipelineStageKind kind)
    {
        if (Pipeline is not { } doc || SessionDirectory(kind) is not { } dir || PipelinePlan.StageOf(doc, dir) is not { } stage || stage.Kind != kind)
        {
            return;
        }
        bool active = SessionActive(kind);
        if (kind is PipelineStageKind.Train or PipelineStageKind.Drafter && (_handingOver
            || doc.ServerPipeline is not null && !active && stage.Latest is { Orchestrated: not null } handed && PipelinePlan.SameFolder(handed.Directory, dir)))
        {
            return;     // a run the pipeline's server has: how it ended comes from that server (FollowServer)
        }
        var before = stage.Status;
        // A run started from the stage's page (or the runner) is recorded the first time it is seen going.
        if (stage.Runs.All(r => !PipelinePlan.SameFolder(r.Directory, dir)))
        {
            if (!active)
            {
                return;     // an old run of the stage's folder only being shown
            }
            PipelinePlan.Started(stage, dir, DateTime.Now, RemoteServerName(kind));
        }
        var run = stage.Runs.Last(r => PipelinePlan.SameFolder(r.Directory, dir));
        if (run.Status == PipelineStageStatus.Completed && !(kind == PipelineStageKind.Train && !active && Training.BakeProblem is not null))
        {
            // A completed run shown again (Show on the page re-follows a remote run, which may then fail to answer)
            // stays completed: it is not run again. Only its result failing to go into the store undoes it.
            return;
        }
        if (kind == PipelineStageKind.Train && run.Orchestrated is not null && TrainingRuns.ReadRemote(dir) is { Orchestrated: null })
        {
            run.Orchestrated = null;        // resumed from Studio: Studio puts its result into the store now
        }
        var reading = PipelineReadings.Read(stage, dir);
        reading = PipelinePlan.Settle(run, Session(kind, stage, reading));
        if (kind == PipelineStageKind.Train && reading.Status == PipelineStageStatus.Completed && Training.BakeProblem is { } bake)
        {
            reading = reading with { Status = PipelineStageStatus.Failed, OutputModel = null, Message = $"It finished, but its result did not go into the store: {bake}" };
        }
        PipelinePlan.Apply(run, reading, DateTime.Now);
        if (RemoteServerName(kind) is { } server)
        {
            run.Server = server;
        }
        Save();
        Raise();
        if (before != PipelineStageStatus.Completed && stage.Completed
            || before != PipelineStageStatus.Paused && stage.Status == PipelineStageStatus.Paused && NeedsApply(stage))
        {
            Advance();      // done, or a tokenizer made that Run all puts into its model next
        }
        else if (before == PipelineStageStatus.Running && stage.Status is PipelineStageStatus.Failed && doc.RunAll)
        {
            StopRunAll($"Run all stopped: {stage.Title} failed. {run.Message}".Trim());
        }
    }

    /// <summary>The session's own state, which knows more than the folder while it shows the run (a failure's words,
    /// a remote run's state).</summary>
    private static PipelineReading Session(PipelineStageKind kind, PipelineStage stage, PipelineReading disk)
    {
        PipelineStageStatus? status = null;
        string? message = null;
        switch (kind)
        {
            case PipelineStageKind.Train:
                status = Training.State switch
                {
                    TrainingState.Starting or TrainingState.Running or TrainingState.Pausing => PipelineStageStatus.Running,
                    TrainingState.Paused => PipelineStageStatus.Paused,
                    TrainingState.Finished => PipelineStageStatus.Completed,
                    TrainingState.Failed or TrainingState.Stopped => Training.CanResume ? PipelineStageStatus.Paused : PipelineStageStatus.Failed,
                    _ => null,
                };
                message = Training.Message;
                if (status == PipelineStageStatus.Completed && disk.OutputModel is null && stage.Train is { } t)
                {
                    disk = disk with { OutputModel = PipelineReadings.TrainModel(TrainingRuns.Describe(Training.RunDirectory!), t.Form) };
                }
                break;
            case PipelineStageKind.Tokenizer:
                status = Tokenizer.State switch
                {
                    TokenizerSessionState.Starting or TokenizerSessionState.Running or TokenizerSessionState.Stopping => PipelineStageStatus.Running,
                    TokenizerSessionState.Paused => PipelineStageStatus.Paused,
                    TokenizerSessionState.Failed => PipelineStageStatus.Failed,
                    _ => null,      // finished or stopped: the folder says whether it is done and in its model
                };
                message = Tokenizer.State == TokenizerSessionState.Failed ? Tokenizer.Message : null;
                break;
            case PipelineStageKind.Classify:
                status = Classify.State switch
                {
                    ClassifyState.Starting or ClassifyState.Running or ClassifyState.Pausing => PipelineStageStatus.Running,
                    ClassifyState.Paused or ClassifyState.Stopped => PipelineStageStatus.Paused,
                    ClassifyState.Failed => Classify.CanResume ? PipelineStageStatus.Paused : PipelineStageStatus.Failed,
                    _ => null,
                };
                message = Classify.State is ClassifyState.Failed or ClassifyState.Stopped ? Classify.Message : null;
                break;
            case PipelineStageKind.LoopAdapter:
                status = LoopAdapterSession.State switch
                {
                    LoopAdapterState.Running => PipelineStageStatus.Running,
                    LoopAdapterState.Paused => PipelineStageStatus.Paused,
                    LoopAdapterState.Aborted or LoopAdapterState.Failed => PipelineStageStatus.Failed,
                    _ => null,      // finished: the folder says so, with the adapter it wrote
                };
                message = LoopAdapterSession.Message;
                break;
            case PipelineStageKind.Drafter:
                // The folder holds what the session last saw: its reading is the run's state. Only the session's own
                // trouble (a folder it could not write, a loop that stopped) is added.
                message = Drafter.Message;
                break;
            default:
                status = Validation.State switch
                {
                    ValidationSessionState.Starting or ValidationSessionState.Running or ValidationSessionState.Stopping => PipelineStageStatus.Running,
                    ValidationSessionState.Failed => PipelineStageStatus.Failed,
                    _ => null,
                };
                message = Validation.State == ValidationSessionState.Failed ? Validation.Message : null;
                break;
        }
        return status is { } s && s != disk.Status ? disk with { Status = s, Message = message ?? disk.Message } : message is not null ? disk with { Message = message } : disk;
    }

    // ── running ─────────────────────────────────────────────────────────────

    /// <summary>The stage running now (at most one at a time per pipeline), or null.</summary>
    public PipelineStage? Running => Pipeline?.Stages.FirstOrDefault(s => s.Status == PipelineStageStatus.Running);

    /// <summary>Run all: each stage that is on runs in turn from the first one not done, here or where its form says.</summary>
    public async Task RunAllAsync()
    {
        if (Pipeline is not { } doc)
        {
            return;
        }
        doc.RunAll = true;
        Save();
        Say(null);
        if (Running is null)
        {
            if (PipelinePlan.Next(doc) is not { } next)
            {
                StopRunAll("Every stage that is on has completed.");
                return;
            }
            await ContinueAsync(next);
        }
    }

    /// <summary>Run all off: the stage running carries on, and nothing starts after it.</summary>
    public void StopRunAll(string? why = null)
    {
        if (Pipeline is { } doc)
        {
            doc.RunAll = false;
            Save();
            if (doc.ServerPipeline is not null)
            {
                _ = PauseServerAsync();     // the stage going there carries on; no more are started
            }
        }
        Say(why);
    }

    /// <summary>With Run all on, the next stage starts once nothing is running (a tokenizer that is made is put into its
    /// model first). A stage left paused by hand waits for Continue.</summary>
    private void Advance()
    {
        // A series handed to a server goes on there; once it ends, the stages after it go on from here.
        if (Pipeline is not { RunAll: true } doc || doc.ServerPipeline is not null || _advancing)
        {
            return;
        }
        // After the session's own last event: a finished run may still be fetching its results or saving its model.
        _advancing = true;
        _ = Task.Delay(TimeSpan.FromSeconds(1.5)).ContinueWith(_ => UiThread.Run(async () =>
        {
            _advancing = false;
            if (Pipeline != doc || !doc.RunAll || Running is not null)
            {
                return;
            }
            if (Training.Fetching || Training.Baking)
            {
                // A finished remote run is still fetching its results or going into its server's store: the next stage
                // (which may train what it made) waits for it, then goes on.
                Say($"Run all waits for {Training.RemoteServerName ?? "the server"} to take the finished run's result…");
                Advance();
                return;
            }
            if (Message is { } waiting && waiting.StartsWith("Run all waits for", StringComparison.Ordinal))
            {
                Say(null);
            }
            if (PipelinePlan.Next(doc) is { Kind: PipelineStageKind.Train } after && after.Status == PipelineStageStatus.NotStarted
                && PipelinePlan.Blockers(doc, after).Count > 0)
            {
                // e.g. the stage it takes its model from failed to put it into the store
                StopRunAll($"Run all stopped: {string.Join(" ", PipelinePlan.Blockers(doc, after))}");
                return;
            }
            if (PipelinePlan.Next(doc) is not { } next)
            {
                StopRunAll("Run all finished: every stage that is on has completed.");
                return;
            }
            if (next.Status == PipelineStageStatus.NotStarted || NeedsApply(next))
            {
                await ContinueAsync(next);
            }
            else
            {
                StopRunAll($"Run all is waiting: {next.Title} is {PipelineText.Status(next.Status).ToLowerInvariant()}. Continue it, or run it again.");
            }
        }));
    }

    private static bool NeedsApply(PipelineStage stage) =>
        stage.Kind == PipelineStageKind.Tokenizer && stage.Latest is { Applied: false } run && stage.Status == PipelineStageStatus.Paused
        && TokenizerRuns.Describe(run.Directory).State == TokenizerRunState.Finished;

    /// <summary>
    /// Continues a stage from where it is: a paused or interrupted run resumes, a made tokenizer goes into its model,
    /// anything else starts afresh. Returns the problem when it cannot (also in <see cref="Message"/>), else null.
    /// </summary>
    public async Task<string?> ContinueAsync(PipelineStage stage)
    {
        if (Pipeline is { ServerPipeline: not null } doc)
        {
            return Fail(stage, $"Stages are handed to {OrchestratorName(doc)}: wait for them to end, or stop them there first.");
        }
        if (NeedsApply(stage))
        {
            return await ApplyTokenizerAsync(stage);
        }
        if (stage.Latest is { Status: PipelineStageStatus.Paused } run && Directory.Exists(run.Directory))
        {
            return Fail(stage, Try(() => Resume(stage, run.Directory)));
        }
        return await StartAsync(stage);
    }

    /// <summary>Starts the stage's run afresh, in a new folder of the stage's.</summary>
    public async Task<string?> StartAsync(PipelineStage stage)
    {
        if (Pipeline is not { } doc)
        {
            return null;
        }
        if (Running is { } going && going != stage)
        {
            return Fail(stage, $"{going.Title} is running: one stage runs at a time.");
        }
        if (doc.ServerPipeline is not null)
        {
            return Fail(stage, $"Stages are handed to {OrchestratorName(doc)}: wait for them to end, or stop them there first.");
        }
        if (PipelinePlan.HandsOver(doc, stage))
        {
            return await HandOverAsync(stage);
        }
        var blockers = PipelinePlan.Blockers(doc, stage);
        if (blockers.Count > 0)
        {
            return Fail(stage, string.Join(Environment.NewLine, blockers));
        }
        if (stage.Kind == PipelineStageKind.LoopAdapter && LoopAdapterCommand.Refusal(stage.LoopAdapter!.Form) is { } refused)
        {
            return Fail(stage, refused);    // before Prepare: no run folder is made for a run that cannot start
        }
        if (SessionActive(stage.Kind))
        {
            return Fail(stage, $"The {PipelineText.KindPage(stage.Kind)} has a run going (outside this pipeline, or another one's). Let it finish, pause it or stop it first.");
        }
        Prepare(stage);
        string? problem = stage.Kind switch
        {
            PipelineStageKind.Train => await StartTrainAsync(stage),
            PipelineStageKind.Tokenizer => Try(() =>
            {
                stage.Tokenizer!.Remember(stage.Tokenizer.Form);
                Tokenizer.Start(stage.Tokenizer.Form.Clone());
            }),
            PipelineStageKind.Classify => Try(() => StartClassify(stage)),
            PipelineStageKind.Drafter => await Drafter.StartAsync(stage.Drafter!.Form.Clone(), stage.Drafter.Form.RunDirectory, stage.PromoteDrafter),
            PipelineStageKind.LoopAdapter => Try(() => LoopAdapterSession.Start(LoopAdapterCommand.Arguments(stage.LoopAdapter!.Form), stage.LoopAdapter.Form.RunDirectory)),
            _ => Try(() => Validation.Start(stage.Validate!.Form.Clone())),
        };
        if (problem is null)
        {
            PipelinePlan.Started(stage, PipelinePlan.FormRunDirectory(stage), DateTime.Now,
                stage.Target.Length > 0 ? RemoteServers.Find(stage.Target)?.Label ?? stage.Target
                : stage.Kind == PipelineStageKind.Drafter ? "This computer's server" : null);
            Save();
            Say(null);
        }
        return Fail(stage, problem);
    }

    private string? Fail(PipelineStage stage, string? problem)
    {
        if (problem is null)
        {
            return null;
        }
        string text = $"{stage.Title} could not start: {problem}";
        if (Pipeline is { RunAll: true })
        {
            StopRunAll("Run all stopped. " + text);
        }
        else
        {
            Say(text);
        }
        return problem;
    }

    private static string? Try(Action action)
    {
        try
        {
            action();
            return null;
        }
        catch (Exception e) when (e is InvalidOperationException or IOException or UnauthorizedAccessException or ArgumentException)
        {
            return e.Message;
        }
    }

    private static void Resume(PipelineStage stage, string directory)
    {
        switch (stage.Kind)
        {
            case PipelineStageKind.Train:
                // Resumed from here, a run a server's pipeline started is Studio's again: Studio bakes it when it finishes.
                if (TrainingRuns.ReadRemote(directory) is { Orchestrated: not null } link)
                {
                    TrainingRuns.WriteRemote(directory, link with { Orchestrated = null });
                }
                if (stage.Latest is { } last && PipelinePlan.SameFolder(last.Directory, directory))
                {
                    last.Orchestrated = null;
                }
                Training.Resume(directory);
                break;
            case PipelineStageKind.Tokenizer:
                if (Tokenizer.State == TokenizerSessionState.Paused && PipelinePlan.SameFolder(Tokenizer.RunDirectory ?? "", directory))
                {
                    Tokenizer.SetPaused(false);     // paused through control.json: the process is still there
                }
                else
                {
                    Tokenizer.Resume(directory, stage.Tokenizer!.Find(directory));
                }
                break;
            case PipelineStageKind.Classify:
                Classify.Resume(directory, ClassifyTools.ServerOfRun(directory).Key);
                break;
            case PipelineStageKind.LoopAdapter:
                LoopAdapterSession.Start(LoopAdapterCommand.Resume(stage.LoopAdapter!.Form, directory), directory);
                break;
            case PipelineStageKind.Drafter:
                Drafter.Show(directory);
                _ = ResumeDrafterAsync(stage);
                break;
            default:
                throw new InvalidOperationException("A validation does not resume: run the stage again.");
        }
    }

    /// <summary>A paused or interrupted drafter run resumes on its server (with the token given on its page, if any).</summary>
    private static async Task ResumeDrafterAsync(PipelineStage stage)
    {
        if (await Drafter.ResumeAsync(stage.Drafter?.Form.HfToken) is { } problem && stage.Latest is { } run)
        {
            run.Message = problem;
            Instance.Save();
            Instance.Raise();
        }
    }

    /// <summary>The Train page's start: here, or on the server its form names once that server's store holds the model.</summary>
    private static async Task<string?> StartTrainAsync(PipelineStage stage)
    {
        var form = stage.Train!.Form;
        TrainingSession.ResolveClassifier(form);
        bool onServer = !form.IsLocal && ModelOnServer(stage);
        var problems = TrainingArguments.Problems(form, onServer);
        if (problems.Count > 0)
        {
            return string.Join(Environment.NewLine, problems.Distinct());
        }
        if (form.IsLocal)
        {
            return Try(() => Training.Start(form.Clone()));
        }
        var remote = TrainingArguments.RemoteProblems(form);
        if (remote.Count > 0)
        {
            return string.Join(Environment.NewLine, remote.Distinct());
        }
        if (RemoteServers.Find(form.Target) is not { } server)
        {
            return "the server chosen under Run on is no longer in the list of remote servers.";
        }
        string name = Path.GetFileName(form.Container.TrimEnd('/', '\\'));
        var store = await server.Client.GetStoreAsync();
        if (!store.Ok)
        {
            return $"{server.Label} did not list its model store: {store.Error}";
        }
        if (!store.Value!.Containers.Any(c => string.Equals(c.Name, name, StringComparison.Ordinal)))
        {
            return $"{name} is not in {server.Label}'s model store, and the run trains from there. Send it from the stage's page (Send model…), then continue.";
        }
        return Try(() => Training.StartRemote(form.Clone(), onServer));
    }

    /// <summary>The stage's model comes from an earlier training stage that ran on the same server: it is in that
    /// server's store, not on this computer.</summary>
    private static bool ModelOnServer(PipelineStage stage) =>
        PipelineRunner.Instance.Pipeline?.Find(stage.ModelFrom) is { Kind: PipelineStageKind.Train, Train: { } source, Latest: { Server: not null } }
        && string.Equals(source.Form.Target.Trim(), stage.Train!.Form.Target.Trim(), StringComparison.Ordinal);

    /// <summary>The Classify page's start: its working rules, given the chosen server and model, in the stage's run folder.</summary>
    private static void StartClassify(PipelineStage stage)
    {
        var s = stage.Classify!;
        var rules = ClassifyTools.LoadWorking(s);
        var server = ClassifierServers.Resolve(s.Server, s.ServerUrl);
        if (!rules.Classifier.IsNone)
        {
            if (server is null)
            {
                throw new InvalidOperationException("choose the classifier's server on the stage's page.");
            }
            rules.Classifier.Server = server.Value.Url;
            if (s.Model.Trim().Length > 0)
            {
                rules.Classifier.Model = s.Model.Trim();
            }
        }
        if (s.DataList.Count == 0)
        {
            throw new InvalidOperationException("add a data file on the stage's page.");
        }
        string dir = ClassifyTools.RunDirectoryOf(s);
        if (ClassifyRuns.IsRun(dir))
        {
            throw new InvalidOperationException($"{dir} already holds a run.");
        }
        string staging = Path.Combine(ClassifyTools.RunsFolderOf(s), "working" + ClassifyRules.Extension);
        var request = new ClassifyRunRequest
        {
            Rules = ClassifyTools.RulesFileFor(s, rules, staging),
            Data = s.DataList,
            Out = dir,
            Limit = s.Limit,
            Batch = s.Batch,
            Concurrency = s.Concurrency,
            BlockRows = s.BlockRows,
            BlockMegabytes = s.BlockMegabytes,
        };
        Classify.Start(request, server?.ApiKey);
    }

    /// <summary>Puts a made tokenizer into its model (the Tokenizer page's Put it in the model), which completes the stage.</summary>
    private async Task<string?> ApplyTokenizerAsync(PipelineStage stage)
    {
        var run = stage.Latest!;
        var form = stage.Tokenizer!.Form;
        var record = stage.Tokenizer.Find(run.Directory);
        string target = record?.Container is { Length: > 0 } c ? c : form.Container;
        var data = record?.DataFiles is { Count: > 0 } files ? files : form.DataList;
        Say($"Putting the tokenizer of {stage.Title} into {Path.GetFileName(target.TrimEnd('/', '\\'))}…");
        var (result, report) = await TokenizerCommands.ApplyFreshAsync(TokenizerTools.Host, target, run.Directory, form, data, dryRun: false);
        if (report is null)
        {
            run.Message = "amql-cli tokenizer apply refused: " + TokenizerCommands.Refusal(result);
            Save();
            return Fail(stage, run.Message);
        }
        run.Applied = true;
        run.Stats.RemoveAll(s => s.Name == "Put in the model");
        PipelinePlan.Apply(run, PipelineReadings.Read(stage, run.Directory), DateTime.Now);
        run.Stats.Add(new PipelineStat("Put in the model", report.Summary()));
        Save();
        Say(null);
        Advance();
        return null;
    }

    /// <summary>Pauses the stage running (a validation, which cannot pause, is stopped: it keeps the rows it scored).</summary>
    public string? Pause()
    {
        if (Running is not { } stage)
        {
            return null;
        }
        if (stage.Latest is not { } run || SessionDirectory(stage.Kind) is not { } shown || !PipelinePlan.SameFolder(shown, run.Directory)
            || !SessionActive(stage.Kind))
        {
            return stage.Latest?.Orchestrated is not null && Pipeline?.ServerPipeline is not null
                ? $"{stage.Title} runs in the pipeline on {OrchestratorName(Pipeline!)}: Stop run all to start no more after it, or pause it from its stage's Train page."
                : $"The {PipelineText.KindPage(stage.Kind)} is not showing {stage.Title}'s run: open the stage, then pause it there.";
        }
        if (stage.Kind == PipelineStageKind.Validate && Pipeline is { RunAll: true })
        {
            // A validation stopped keeps its rows and counts as done: Run all must not take that as the stage finished.
            StopRunAll($"Run all stopped: {stage.Title} was stopped, and keeps the rows it scored so far.");
        }
        return Try(() =>
        {
            switch (stage.Kind)
            {
                case PipelineStageKind.Train:
                    Training.Pause();
                    break;
                case PipelineStageKind.Tokenizer:
                    Tokenizer.SetPaused(true);
                    break;
                case PipelineStageKind.Classify:
                    Classify.Pause();
                    break;
                case PipelineStageKind.Drafter:
                    _ = Drafter.PauseAsync();
                    break;
                case PipelineStageKind.LoopAdapter:
                    LoopAdapterSession.Stop();
                    break;
                default:
                    Validation.Stop();
                    break;
            }
        });
    }
}
