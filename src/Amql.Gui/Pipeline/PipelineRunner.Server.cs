using System.IO;
using System.Text.Json.Nodes;
using Amql.Gui.Services;
using Amql.Gui.Training;

namespace Amql.Gui.Pipeline;

// A pipeline orchestrated from a server (this computer's or a remote one): the training stages that run on remote
// servers are handed over to it together, a series at a time (PipelinePlan.HandOverSeries). For each, Studio sends the
// data to the stage's server and writes its run folder here exactly as for a run it starts itself (TrainingSession,
// HandOverRemoteAsync), then gives the pipeline's server the steps: /amql/pipelines/{name} (src/Amql.Server/
// PipelineRoutes.cs). That server starts each run in turn, bakes and commits its result, and starts the next, with
// Studio closed. Studio, while open, follows it: the steps' states come into the stages, and a run that is going is
// shown on the Train page (followed there, it bakes nothing). Stages of other kinds run from Studio as before.
public sealed partial class PipelineRunner
{
    private static readonly TimeSpan ServerPoll = TimeSpan.FromSeconds(3);

    private CancellationTokenSource? _following;

    /// <summary>Where the pipeline handed to a server stands there, in words; null when nothing is handed over.</summary>
    public string? ServerState { get; private set; }

    /// <summary>The server the pipeline is orchestrated from, by name.</summary>
    public static string OrchestratorName(PipelineDocument doc) =>
        PipelineText.Orchestrator(doc.Orchestrator, id => RemoteServers.Find(id)?.Label);

    /// <summary>A client of the server orchestrating <paramref name="doc"/>; null with the reason when there is none.</summary>
    private static (ServerClient? Client, string? Problem) OrchestratorClient(PipelineDocument doc)
    {
        if (doc.Orchestrator == PipelineOrchestrators.LocalServer)
        {
            return (ServerClient.ForRunningServer(), null);
        }
        if (PipelineOrchestrators.RemoteId(doc.Orchestrator) is { } id)
        {
            return RemoteServers.Find(id) is { } server
                ? (server.Client, null)
                : (null, "the server the pipeline is orchestrated from is no longer in the list of remote servers: connect to it again, or choose another.");
        }
        return (null, "the pipeline is orchestrated from Studio.");
    }

    /// <summary>
    /// Hands <paramref name="first"/> (with Run all, the series from it) to the pipeline's server: each stage's data is
    /// sent to its server, then the steps go to the pipeline's server, which starts the first. Returns the problem, or null.
    /// </summary>
    private async Task<string?> HandOverAsync(PipelineStage first)
    {
        var doc = Pipeline!;
        var (orchestrator, problem) = OrchestratorClient(doc);
        if (orchestrator is null)
        {
            return Fail(first, problem);
        }
        if (first.Kind == PipelineStageKind.Train && Training.IsActive)
        {
            return Fail(first, "The Train page has a run going (outside this pipeline, or another one's). Let it finish, pause it or stop it first.");
        }
        string orchestratorName = OrchestratorName(doc);
        _handingOver = true;
        try
        {
            return await HandOverSeriesAsync(doc, first, orchestrator, orchestratorName);
        }
        finally
        {
            _handingOver = false;
        }
    }

    /// <summary>Training sessions' events are not the stages' while their data is being sent (the session ends after each).</summary>
    private bool _handingOver;

    private async Task<string?> HandOverSeriesAsync(PipelineDocument doc, PipelineStage first, ServerClient orchestrator, string orchestratorName)
    {
        var series = PipelinePlan.HandOverSeries(doc, first, doc.RunAll);
        var handed = new List<PipelineStage>();
        var steps = new JsonArray();
        foreach (var stage in series)
        {
            var blockers = PipelinePlan.Blockers(doc, stage, handed);
            if (blockers.Count > 0)
            {
                if (handed.Count == 0)
                {
                    return Fail(stage, string.Join(Environment.NewLine, blockers));
                }
                break;      // the series ends before it; it runs once the ones before it have
            }
            if (stage.Kind == PipelineStageKind.Drafter)
            {
                var (drafterStep, refused) = DrafterStep(stage, orchestratorName);
                if (drafterStep is null)
                {
                    if (handed.Count == 0)
                    {
                        return Fail(stage, refused);
                    }
                    break;
                }
                handed.Add(stage);
                steps.Add(drafterStep);
                Save();
                continue;
            }
            if (RemoteServers.Find(stage.Train!.Form.Target.Trim()) is not { } server)
            {
                if (handed.Count == 0)
                {
                    return Fail(stage, "the server chosen under Run on is no longer in the list of remote servers.");
                }
                break;
            }
            Prepare(stage);
            var form = stage.Train.Form;
            // Made by an earlier stage of this series on the same server, or by one already done there.
            bool onServer = handed.Any(h => h.Id == stage.ModelFrom && h.Train!.Form.Target.Trim() == form.Target.Trim()) || ModelOnServer(stage);
            Say($"Sending {stage.Title}'s data to {server.Label}…");
            JsonObject body;
            try
            {
                TrainingSession.ResolveClassifier(form);
                body = await Training.HandOverRemoteAsync(form.Clone(), orchestratorName, onServer);
            }
            catch (InvalidOperationException e)
            {
                ForgetHandedOver(handed, "Not handed over: " + e.Message);
                return Fail(stage, e.Message);
            }
            string dir = PipelinePlan.FormRunDirectory(stage);
            var run = PipelinePlan.Started(stage, dir, DateTime.Now, server.Label);
            run.Orchestrated = orchestratorName;
            run.Status = PipelineStageStatus.NotStarted;
            run.Summary = "Handed over";
            run.Message = $"Waits its turn in the pipeline on {orchestratorName}.";
            run.OutputModel = PipelinePlan.PlannedModel(stage);
            handed.Add(stage);
            var step = new JsonObject
            {
                ["id"] = stage.Id, ["title"] = stage.Title, ["url"] = server.Settings.Url.TrimEnd('/'), ["run"] = Path.GetFileName(dir),
                ["start"] = body,
                ["result"] = form.Result switch { TrainingResult.NewModel => "new", TrainingResult.PatchOnly => "none", _ => "update" },
                ["container"] = RemoteTraining.ContainerName(form.Container.Trim()),
            };
            if (server.Key is { Length: > 0 } key)
            {
                step["key"] = key;      // held in the pipeline server's memory only
            }
            if (form.Result == TrainingResult.NewModel)
            {
                step["as"] = form.NewModel.Trim();
            }
            steps.Add(step);
            Save();
        }
        string name = PipelinePlan.ServerPipelineName(doc, DateTime.Now);
        Say($"Handing {handed.Count} stage{(handed.Count == 1 ? "" : "s")} to {orchestratorName}…");
        var put = await orchestrator.PutPipelineAsync(name, steps);
        if (!put.Ok)
        {
            string why = put.RouteMissing
                ? $"{orchestratorName} does not run pipelines (it is older than this Studio): update it, or orchestrate from Studio."
                : $"{orchestratorName} did not take the pipeline: {put.Error}";
            ForgetHandedOver(handed, "Not handed over: " + why);
            return Fail(first, why);
        }
        doc.ServerPipeline = name;
        Save();
        Say(null);
        Apply(doc, put.Value!);
        FollowServer();
        return null;
    }

    /// <summary>
    /// A drafter stage as a step of the pipeline's server: its request as the start body (the Hugging Face token given on
    /// its page goes in, held in that server's memory only), promoted after a passing measure only when the stage asks
    /// for it. Its folder here records the run as handed over. No step, and the reason, when it cannot go.
    /// </summary>
    private (JsonObject? Step, string? Problem) DrafterStep(PipelineStage stage, string orchestratorName)
    {
        Prepare(stage);
        var form = stage.Drafter!.Form;
        string? problem = form.Problems() is { Count: > 0 } p ? string.Join(" ", p) : null;
        string url = "", label = "This computer's server";
        string? key = null;
        if (problem is null && form.IsLocal)
        {
            url = ServerController.Instance.BaseUrl;
            key = ServerController.Instance.ApiKey;
        }
        else if (problem is null && RemoteServers.Find(form.Target.Trim()) is { } server)
        {
            (url, key, label) = (server.Settings.Url, server.Key, server.Label);
        }
        else
        {
            problem ??= "the server chosen is no longer in the list of remote servers.";
        }
        if (problem is not null)
        {
            return (null, problem);
        }
        string dir = PipelinePlan.FormRunDirectory(stage);
        string run = DrafterRuns.RunName(dir);
        try
        {
            DrafterRuns.Write(dir, new DrafterRunRecord
            {
                Target = form.Target.Trim(), ServerLabel = label, Run = run, Model = form.Model.Trim(), Started = DateTime.Now,
                PromoteIfGatePasses = stage.PromoteDrafter, Orchestrated = orchestratorName,
            });
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return (null, $"its folder {dir} could not be written: {e.Message}");
        }
        var handed = PipelinePlan.Started(stage, dir, DateTime.Now, label);
        handed.Orchestrated = orchestratorName;
        handed.Status = PipelineStageStatus.NotStarted;
        handed.Summary = "Handed over";
        handed.Message = $"Waits its turn in the pipeline on {orchestratorName}.";
        return (DrafterFlow.Step(stage.Id, stage.Title, url, key, run, form.RequestBody(), stage.PromoteDrafter), null);
    }

    /// <summary>Stages whose data was sent but whose pipeline did not reach its server: their runs read as failed.</summary>
    private void ForgetHandedOver(IEnumerable<PipelineStage> stages, string message)
    {
        foreach (var stage in stages)
        {
            if (stage.Latest is { Orchestrated: not null } run)
            {
                run.Status = PipelineStageStatus.Failed;
                run.Ended = DateTime.Now;
                run.Message = message;
            }
        }
        Save();
    }

    /// <summary>Follows the pipeline handed to a server, while it is the open one: every few seconds its steps' states
    /// come into the stages. Ends when the server says it has ended.</summary>
    private void FollowServer()
    {
        _following?.Cancel();
        _following = null;
        if (Pipeline is not { ServerPipeline: { } name } doc)
        {
            ServerState = null;
            return;
        }
        var cancel = new CancellationTokenSource();
        _following = cancel;
        UiThread.Run(() => _ = FollowServerLoopAsync(doc, name, cancel));
    }

    private async Task FollowServerLoopAsync(PipelineDocument doc, string name, CancellationTokenSource cancel)
    {
        try
        {
            await FollowServerCoreAsync(doc, name, cancel);
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            ServerState = $"Following the pipeline on {OrchestratorName(doc)} stopped: {e.Message}. Open the pipeline again to follow it.";
            Raise();
        }
    }

    private async Task FollowServerCoreAsync(PipelineDocument doc, string name, CancellationTokenSource cancel)
    {
        bool lost = false;
        while (!cancel.IsCancellationRequested && Pipeline == doc && doc.ServerPipeline == name)
        {
            var (client, problem) = OrchestratorClient(doc);
            if (client is null)
            {
                ServerState = $"Handed over as {name}, but {problem}";
                Raise();
                return;
            }
            var got = await client.GetPipelineAsync(name, cancel.Token).ConfigureAwait(true);
            if (cancel.IsCancellationRequested || Pipeline != doc)
            {
                return;
            }
            if (got.Ok)
            {
                lost = false;
                if (!Apply(doc, got.Value!))
                {
                    return;
                }
            }
            else if (got.Status == 404 && !got.RouteMissing)
            {
                End(doc, $"{OrchestratorName(doc)} no longer has the pipeline {name}: the stages handed to it are as last seen.");
                return;
            }
            else if (!lost)
            {
                lost = true;
                ServerState = $"{OrchestratorName(doc)} does not answer ({got.Error}): the pipeline goes on there; this keeps asking.";
                Raise();
            }
            try
            {
                await Task.Delay(ServerPoll, cancel.Token).ConfigureAwait(true);
            }
            catch (OperationCanceledException)
            {
                return;
            }
        }
    }

    /// <summary>The server's view of the pipeline into the stages. Answers false once the pipeline has ended there.</summary>
    private bool Apply(PipelineDocument doc, ServerPipeline pipeline)
    {
        if (Pipeline != doc || doc.ServerPipeline != pipeline.Name)
        {
            return false;       // another pipeline is open now, or this one was handed over again
        }
        string orchestrator = OrchestratorName(doc);
        foreach (var step in pipeline.Steps)
        {
            if (doc.Find(step.Id) is not { Latest: { Orchestrated: not null } run } stage
                || !string.Equals(Path.GetFileName(run.Directory.TrimEnd('/', '\\')), step.Run, StringComparison.Ordinal))
            {
                continue;
            }
            // A run the Train page shows knows more of itself while it goes (its log); the server says when it is done.
            bool shown = IsOnScreen(stage, run.Directory) && Training.IsActive;
            var reading = PipelinePlan.ServerStep(step, run, orchestrator);
            run.Baked |= step.State == "done";
            if (stage.Kind == PipelineStageKind.Drafter)
            {
                KeepDrafterStatus(run.Directory, step);
                PipelinePlan.Apply(run, reading, DateTime.Now);
                continue;
            }
            if (!shown || reading.Status != PipelineStageStatus.Running)
            {
                PipelinePlan.Apply(run, reading, DateTime.Now);
            }
            if (step.State == "running" && !Training.IsActive && Directory.Exists(run.Directory))
            {
                try
                {
                    Training.Attach(run.Directory);      // its log and chart on the Train page; it bakes nothing
                }
                catch (InvalidOperationException e)
                {
                    run.Message = "It is not shown on the Train page: " + e.Message;
                }
            }
        }
        ServerState = pipeline.State switch
        {
            "running" => $"Handed to {orchestrator} as {pipeline.Name}: it runs the stages one after another, with Studio closed too.",
            "pausing" => $"{orchestrator} ends the pipeline once the stage going there finishes.",
            _ => pipeline.Message,
        };
        Save();
        Raise();
        if (pipeline.Going)
        {
            return true;
        }
        End(doc, pipeline.State switch
        {
            "finished" => null,
            _ => $"The pipeline on {orchestrator} ended {pipeline.State}: {pipeline.Message}".TrimEnd(' ', ':'),
        });
        if (pipeline.State == "finished" && doc.RunAll)
        {
            Advance();      // the stages after the series, from here (or handed over again)
        }
        else if (pipeline.State != "finished" && doc.RunAll)
        {
            StopRunAll(Message);
        }
        return false;
    }

    /// <summary>A drafter step's last status into its folder here, so its page shows it (and it reads so once the
    /// pipeline has ended there).</summary>
    private static void KeepDrafterStatus(string dir, ServerPipelineStep step)
    {
        if (step.Drafter is not { } info || DrafterRuns.Read(dir) is not { } record)
        {
            return;
        }
        record.Info = info;
        record.Problem = step.State is "failed" or "stopped" or "interrupted" ? step.Message : null;
        try
        {
            DrafterRuns.Write(dir, record);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
    }

    /// <summary>The pipeline is no longer handed over: the stages are Studio's again.</summary>
    private void End(PipelineDocument doc, string? message)
    {
        doc.ServerPipeline = null;
        ServerState = null;
        _following?.Cancel();
        _following = null;
        Save();
        Say(message);
    }

    /// <summary>Asks the pipeline's server to start no more stages (the one going carries on and is baked).</summary>
    public async Task<string?> PauseServerAsync()
    {
        if (Pipeline is not { ServerPipeline: { } name } doc)
        {
            return null;
        }
        var (client, problem) = OrchestratorClient(doc);
        if (client is null)
        {
            return problem;
        }
        var r = await client.PausePipelineAsync(name);
        if (!r.Ok)
        {
            return $"{OrchestratorName(doc)} did not take the pause: {r.Error}";
        }
        Apply(doc, r.Value!);
        return null;
    }

    /// <summary>Stops the pipeline on its server: the run going there is stopped (without saving), and no more start.</summary>
    public async Task<string?> StopServerAsync()
    {
        if (Pipeline is not { ServerPipeline: { } name } doc)
        {
            return null;
        }
        var (client, problem) = OrchestratorClient(doc);
        if (client is null)
        {
            return problem;
        }
        var r = await client.StopPipelineAsync(name);
        if (!r.Ok)
        {
            return $"{OrchestratorName(doc)} did not stop the pipeline: {r.Error}";
        }
        Apply(doc, r.Value!);
        return null;
    }
}
