using System.IO;
using System.Text.Json.Nodes;
using Amql.Gui.Commands;
using Amql.Gui.Services;

namespace Amql.Gui.Training;

// A run on a remote server (docs/remote-training.md): the server runs amql-cli train; this side uploads the data,
// starts, pauses, resumes and stops it through /amql/training, and mirrors it into the local run folder, so the
// numbers, the chart and the runs list come from the same train.log.jsonl as a run here. A run on this computer
// never comes through this file.
public sealed partial class TrainingSession
{
    private static readonly TimeSpan RemotePoll = TimeSpan.FromSeconds(1);

    private RemoteRunLink? _link;
    private RemoteServer? _server;
    private int? _remoteCheckpoint;

    /// <summary>The server has the run (its start was accepted, or it was found there): Stop goes to the server.</summary>
    private bool _remoteStarted;

    /// <summary>A finished remote run's result is being put into its server's store (a bake and commit, or the loaded
    /// model's weights saved): what comes after it (a pipeline's next stage) waits for it.</summary>
    public bool Baking { get; private set; }

    /// <summary>Why the finished run's result did not go into its server's store; null when it did, or was not asked to.</summary>
    public string? BakeProblem { get; private set; }

    /// <summary>
    /// Starts a new run on the remote server <see cref="TrainingSettings.Target"/> names: the data files are sent, the
    /// run is started from the server's store copy of the container (same folder name), and its folder here mirrors it.
    /// Throws <see cref="InvalidOperationException"/> with what to fix when it cannot start.
    /// </summary>
    public void StartRemote(TrainingSettings settings) => StartRemote(settings, null);

    /// <param name="containerOnServer">The container is in the server's store only (an earlier pipeline stage made it
    /// there): it is not looked for on this computer.</param>
    public void StartRemote(TrainingSettings settings, bool containerOnServer) =>
        StartRemote(settings, containerOnServer ? new RemoteHandover { Orchestrator = "", ContainerOnServer = true, StartsHere = true } : null);

    /// <summary>What a pipeline handed to a server asks of <see cref="StartRemote(TrainingSettings, RemoteHandover?)"/>:
    /// the data is sent and the run's folder here written as for any run on the server, but the run is not started:
    /// the body that starts it is given to <see cref="Body"/>, for the pipeline's server to send when its turn comes.</summary>
    public sealed class RemoteHandover
    {
        /// <summary>The server orchestrating the pipeline, by name (kept in remote.json: Studio following the run bakes nothing).</summary>
        public required string Orchestrator { get; init; }

        /// <summary>The container is made on the run's server by an earlier stage of the same series.</summary>
        public bool ContainerOnServer { get; init; }

        public TaskCompletionSource<JsonObject> Body { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        /// <summary>Not a hand-over: the run starts from here as usual; only the container check differs.</summary>
        public bool StartsHere { get; init; }
    }

    /// <summary>Sends a run's data to its server for a pipeline handed to a server (see <see cref="RemoteHandover"/>):
    /// answers the body that starts it. Throws <see cref="InvalidOperationException"/> when it cannot be sent.</summary>
    public async Task<JsonObject> HandOverRemoteAsync(TrainingSettings settings, string orchestrator, bool containerOnServer)
    {
        if (settings.TrainLoaded)
        {
            throw new InvalidOperationException("A stage that trains the model a server has loaded cannot be handed to a pipeline's server: run it from Studio.");
        }
        var handover = new RemoteHandover { Orchestrator = orchestrator, ContainerOnServer = containerOnServer };
        var ended = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        void OnChanged()
        {
            if (!IsActive)
            {
                ended.TrySetResult();
            }
        }
        StartRemote(settings, handover);
        Changed += OnChanged;
        try
        {
            if (await Task.WhenAny(handover.Body.Task, ended.Task) != handover.Body.Task)
            {
                // Ended without a body: sending the data failed or was stopped (its words are the session's message).
                await Task.Delay(50);
                if (!handover.Body.Task.IsCompleted)
                {
                    throw new InvalidOperationException(Message ?? "Sending the run's data to its server did not finish.");
                }
            }
            return await handover.Body.Task;
        }
        finally
        {
            Changed -= OnChanged;
        }
    }

    private void StartRemote(TrainingSettings settings, RemoteHandover? handover)
    {
        RequireIdle();
        var server = RemoteServers.Find(settings.Target.Trim())
                     ?? throw new InvalidOperationException("The server chosen under Run on is no longer in the list of remote servers. Choose where to train again.");
        string? validateKey = ValidationSession.ResolveTrainingClassifier(settings.Validation);
        var problems = TrainingArguments.Problems(settings, handover?.ContainerOnServer == true);
        problems.AddRange(TrainingArguments.RemoteProblems(settings));
        if (problems.Count > 0)
        {
            throw new InvalidOperationException(string.Join(Environment.NewLine, problems.Distinct()));
        }
        string run = Path.GetFullPath(settings.RunDirectory.Trim());
        string name = Path.GetFileName(run);
        string container = settings.Container.Trim();
        string containerName = RemoteTraining.ContainerName(container);
        var arguments = TrainingArguments.RemoteArguments(settings);
        var tp = TrainingArguments.RemoteTp(settings);
        var dp = TrainingArguments.RemoteDp(settings);
        var link = new RemoteRunLink(server.Settings.Id, name)
        {
            ServerName = server.Label, Container = containerName, Tp = tp, Dp = dp,
            // A prompt or prefix run ends with an adapter, never baked: it is kept in the run as a patch-only run's patch is.
            Result = settings.Virtual ? TrainingResult.PatchOnly : settings.Result,
            NewModel = settings.Result == TrainingResult.NewModel && !settings.Virtual ? settings.NewModel.Trim() : null,
            Datasets = settings.DataList.Append(settings.EvalFile.Trim()).Concat(settings.Validation.FileList).Any(Amql.Hf.Datasets.DataFiles.IsRemote),
            SaveTrained = settings.TrainLoaded && settings.Result == TrainingResult.UpdateModel && settings.SaveLoaded,
            Orchestrated = handover is { StartsHere: false } ? handover.Orchestrator : null,
        };
        bool trainLoaded = settings.TrainLoaded;
        string? askedModel = settings.LoadedModel.Trim() is { Length: > 0 } m ? m : null;
        // The token goes only with a run that streams a dataset, and only to a server set to receive it.
        string? hubToken = link.Datasets ? server.HubToken : null;
        TrainingRuns.WriteRemote(run, link);
        RecordStart(settings);

        int generation = Begin(run, container, owns: true);
        _server = server;
        _link = link;
        var reader = new TrainLogReader(Path.Combine(run, TrainLog.FileName));
        reader.ReadNew();
        CommandLine = RemoteCommandLine(server.Label, containerName, arguments, tp, dp, trainLoaded ? askedModel ?? "<the model loaded from it>" : null);
        State = TrainingState.Starting;
        var kill = _kill = new CancellationTokenSource();
        Raise();
        var data = settings.DataList;
        string eval = settings.EvalFile.Trim();
        var validation = settings.Validation.Enabled ? RemoteValidation.Uploads(settings.Validation.FileList) : [];
        string? validateRules = settings.Validation.Enabled && settings.Validation.Classifies ? settings.Validation.ClassifyRules.Trim() : null;
        var validateBlock = RemoteValidation.TrainingBlock(settings.Validation, validateKey);
        _ = Task.Run(async () =>
        {
            var client = server.Client;
            try
            {
                string? over = null;
                if (trainLoaded)
                {
                    // The model it serves from the container, trained in the server from the weights it serves.
                    var (model, problem) = await RemoteTraining.LoadedModelAsync(client, containerName, askedModel, server.Label, kill.Token);
                    if (model is null)
                    {
                        Fail(generation, problem!);
                        return;
                    }
                    over = model;
                    link = link with { Over = model };
                    TrainingRuns.WriteRemote(run, link);
                    UiThread.Run(() =>
                    {
                        if (Current(generation))
                        {
                            _link = link;
                            CommandLine = RemoteCommandLine(server.Label, containerName, arguments, tp, dp, model);
                            Raise();
                        }
                    });
                    Say(generation, $"Training {model}, loaded on {server.Label}, in the server: it serves meanwhile, and is given the result when the run finishes" +
                                    (link.Result == TrainingResult.UpdateModel ? "." : " only if it updates the model."));
                }
                for (int i = 0; i < data.Count; i++)
                {
                    if (Amql.Hf.Datasets.DataFiles.IsRemote(data[i]))
                    {
                        // The server streams a dataset from the Hub itself: its name goes, not its data.
                        Say(generation, $"Naming {data[i]} to {server.Label} (it streams the dataset from the Hub)…");
                        var named = await client.PutTrainingDatasetAsync(name, "data", data[i], kill.Token, index: i, hfToken: hubToken);
                        if (!named.Ok)
                        {
                            Fail(generation, $"{server.Label} cannot read the dataset {data[i]}: {named.Error}" + Hint(named));
                            return;
                        }
                        Say(generation, DatasetLine(named.Value!));
                        continue;
                    }
                    Say(generation, $"Sending {Path.GetFileName(data[i])} to {server.Label}…");
                    var sent = await client.PutTrainingDataAsync(name, "data", data[i], kill.Token, index: i);
                    if (!sent.Ok)
                    {
                        Fail(generation, $"{server.Label} did not take the training data {Path.GetFileName(data[i])}: {sent.Error}" + Hint(sent));
                        return;
                    }
                    Say(generation, $"{Path.GetFileName(data[i])}: {sent.Value!.Bytes:N0} bytes, SHA-256 {sent.Value.Sha256}");
                }
                if (eval.Length > 0 && Amql.Hf.Datasets.DataFiles.IsRemote(eval))
                {
                    var named = await client.PutTrainingDatasetAsync(name, "eval", eval, kill.Token, hfToken: hubToken);
                    if (!named.Ok)
                    {
                        Fail(generation, $"{server.Label} cannot read the held-out dataset {eval}: {named.Error}" + Hint(named));
                        return;
                    }
                    Say(generation, "held out: " + DatasetLine(named.Value!));
                }
                else if (eval.Length > 0)
                {
                    Say(generation, $"Sending {Path.GetFileName(eval)} to {server.Label}…");
                    var held = await client.PutTrainingDataAsync(name, "eval", eval, kill.Token);
                    if (!held.Ok)
                    {
                        Fail(generation, $"{server.Label} did not take the held-out data: {held.Error}" + Hint(held));
                        return;
                    }
                }
                // The files the run validates on, beside its data: a dataset named, a file sent; then their rules.
                foreach (var u in validation)
                {
                    if (u.Dataset)
                    {
                        Say(generation, $"Naming {u.Source} to {server.Label} to validate on (it streams the dataset from the Hub)…");
                        var named = await client.PutTrainingValidateDatasetAsync(name, u.Index, u.Source, hubToken, kill.Token);
                        if (!named.Ok)
                        {
                            Fail(generation, $"{server.Label} cannot read the validation dataset {u.Source}: {named.Error}" + Hint(named));
                            return;
                        }
                        Say(generation, "to validate: " + DatasetLine(named.Value!));
                        continue;
                    }
                    Say(generation, $"Sending {Path.GetFileName(u.Source)} to {server.Label} to validate on…");
                    var sent = await client.PutTrainingValidateDataAsync(name, u.Index, u.Source, u.Ext!, kill.Token);
                    if (!sent.Ok)
                    {
                        Fail(generation, $"{server.Label} did not take the validation file {Path.GetFileName(u.Source)}: {sent.Error}" + Hint(sent));
                        return;
                    }
                }
                if (validateRules is { Length: > 0 })
                {
                    Say(generation, $"Sending the validation rules {Path.GetFileName(validateRules)} to {server.Label}…");
                    var put = await client.PutTrainingValidateRulesAsync(name, validateRules, kill.Token);
                    if (!put.Ok)
                    {
                        Fail(generation, $"{server.Label} did not take the validation rules: {put.Error}" + Hint(put));
                        return;
                    }
                }
                bool persona = settings.Persona.Enabled;
                if (persona)
                {
                    // Every file the spec names goes up with the data, the spec rewritten to them; the server adds
                    // --persona for the spec when the start asks for it (docs/persona-vectors.md, section 5).
                    using var upload = Amql.Gui.Persona.PersonaCommands.Upload(settings.Persona.Spec.Trim());
                    if (upload.Problems.Count > 0)
                    {
                        Fail(generation, "The persona spec's files cannot be sent: " + string.Join("; ", upload.Problems));
                        return;
                    }
                    foreach (var (local, relative) in upload.Files)
                    {
                        Say(generation, $"Sending the persona's {relative} to {server.Label}…");
                        var put = await client.PutTrainingPersonaFileAsync(name, relative, local, kill.Token);
                        if (!put.Ok)
                        {
                            Fail(generation, $"{server.Label} did not take the persona file {relative}: {put.Error}" + Hint(put));
                            return;
                        }
                    }
                }
                if (handover is { StartsHere: false })
                {
                    // The pipeline's server starts it: the body goes to it (held in its memory only), and this ends here.
                    var body = ServerClient.StartTrainingBody(containerName, arguments, tp, persona, dp, hubToken,
                        over, link.Result == TrainingResult.UpdateModel ? "memory" : "none", validateBlock);
                    handover.Body.TrySetResult(body);
                    UiThread.Run(() =>
                    {
                        if (Current(generation))
                        {
                            _kill?.Dispose();
                            _kill = null;
                            State = TrainingState.Stopped;
                            Message = $"The data is on {server.Label}: the pipeline on {handover.Orchestrator} starts the run when its turn comes.";
                            Raise();
                        }
                    });
                    return;
                }
                var started = await client.StartTrainingAsync(name, containerName, arguments, tp, kill.Token, persona, dp, hubToken,
                    over, link.Result == TrainingResult.UpdateModel ? "memory" : "none", validateBlock);
                if (!started.Ok)
                {
                    Fail(generation, $"{server.Label} did not start the run: {started.Error}" + Hint(started));
                    return;
                }
                UiThread.Run(() =>
                {
                    if (Current(generation))
                    {
                        _remoteStarted = true;
                        Raise();
                    }
                });
                await FollowRemoteAsync(generation, client, link, run, reader, sawGoing: true, kill.Token);
            }
            catch (OperationCanceledException)
            {
                UiThread.Run(() =>
                {
                    if (Current(generation))
                    {
                        State = TrainingState.Stopped;
                        Message = $"Stopped before {server.Label} started the run: nothing of it is kept.";
                        Raise();
                    }
                });
            }
            catch (Exception e)
            {
                // Anything else (a file that cannot be read, a spec that does not load, a reply that does not parse)
                // fails the run rather than leaving it Starting with an unobserved exception.
                Fail(generation, $"Could not start the run on {server.Label}: {e.Message}");
            }
        });
    }

    /// <summary>Follows a remote run: from its server, its state, log and output (once, for a run that is not going).</summary>
    private void AttachRemote(string directory, RemoteRunLink link)
    {
        var server = FindServer(directory, link);
        var info = TrainingRuns.Describe(directory, _ => false);
        int generation = Begin(directory, info.Container ?? link.Container, owns: true);
        _server = server;
        _link = link;
        _remoteStarted = true;
        var reader = new TrainLogReader(Path.Combine(directory, TrainLog.FileName));
        Progress.Apply(reader.ReadNew());
        State = Progress.Started ? TrainingState.Running : TrainingState.Starting;
        var kill = _kill = new CancellationTokenSource();
        Raise();
        bool fetched = File.Exists(Path.Combine(directory, TrainingRuns.LatestFile));
        _ = Task.Run(() => FollowRemoteAsync(generation, server.Client, link, directory, reader, sawGoing: !fetched, kill.Token));
    }

    /// <summary>Continues a remote run from its latest checkpoint on its server, with the nodes it was started with.</summary>
    private void ResumeRemote(string directory, RemoteRunLink link)
    {
        var server = FindServer(directory, link);
        var info = TrainingRuns.Describe(directory, _ => false);
        int generation = Begin(directory, info.Container ?? link.Container, owns: true);
        _server = server;
        _link = link;
        var reader = new TrainLogReader(Path.Combine(directory, TrainLog.FileName));
        Progress.Apply(reader.ReadNew());
        CommandLine = $"On {server.Label}: amql-cli train {link.Container ?? "<container>"} --out {link.Run} --resume" + TpText(link.Tp) + DpText(link.Dp);
        State = TrainingState.Starting;
        var kill = _kill = new CancellationTokenSource();
        Raise();
        _ = Task.Run(async () =>
        {
            var client = server.Client;
            try
            {
                var resumed = await client.ResumeTrainingAsync(link.Run, link.Tp, kill.Token, link.Dp, link.Datasets ? server.HubToken : null);
                if (!resumed.Ok)
                {
                    Fail(generation, $"{server.Label} did not resume the run: {resumed.Error}" + Hint(resumed));
                    return;
                }
                UiThread.Run(() =>
                {
                    if (Current(generation))
                    {
                        _remoteStarted = true;
                        Raise();
                    }
                });
                await FollowRemoteAsync(generation, client, link, directory, reader, sawGoing: true, kill.Token);
            }
            catch (OperationCanceledException)
            {
            }
        });
    }

    private static RemoteServer FindServer(string directory, RemoteRunLink link) =>
        RemoteServers.Find(link.Server)
        ?? throw new InvalidOperationException(
            $"{Path.GetFileName(directory)} trains on {link.ServerName ?? link.Server}, which is no longer in the list of remote servers. " +
            "Connect to it again (Connect to remote server, with the same address), then follow the run.");

    private async Task FollowRemoteAsync(int generation, ServerClient client, RemoteRunLink link, string directory, TrainLogReader reader,
        bool sawGoing, CancellationToken cancel)
    {
        long next = 0;
        bool lost = false;
        while (Current(generation) && !cancel.IsCancellationRequested)
        {
            var info = await client.GetTrainingRunAsync(link.Run, cancel);
            // Read after the state, so a run that has ended has all of its log here when its end is shown.
            var appended = await RemoteTraining.AppendLogAsync(client, link.Run, directory, cancel);
            var events = reader.ReadNew();
            if (events.Count > 0)
            {
                UiThread.Run(() => OnEvents(generation, events));
            }
            var output = await client.GetTrainingOutputAsync(link.Run, next, cancel);
            if (output.Ok)
            {
                next = output.Value!.Next;
                foreach (var line in output.Value.Lines)
                {
                    UiThread.Run(() => OnLine(generation, line));
                }
            }
            if (!info.Ok)
            {
                if (info.Status == 404 && !info.RouteMissing)
                {
                    Fail(generation, $"{RemoteServerName} has no run named {link.Run}: {info.Error}");
                    return;
                }
                if (!lost)
                {
                    lost = true;
                    string why = info.Error + Hint(info);
                    UiThread.Run(() =>
                    {
                        if (Current(generation))
                        {
                            Message = $"{RemoteServerName} does not answer ({why}). The run goes on there; this keeps asking.";
                            Raise();
                        }
                    });
                }
            }
            else
            {
                var run = info.Value!;
                if (lost || !appended.Ok)
                {
                    lost = false;
                    UiThread.Run(() =>
                    {
                        if (Current(generation) && IsActive)
                        {
                            Message = null;
                            Raise();
                        }
                    });
                }
                if (run.Going)
                {
                    sawGoing = true;
                    UiThread.Run(() => OnRemoteState(generation, run));
                }
                else
                {
                    bool fetch = sawGoing && run.CheckpointStep is not null;
                    // A run seen to finish here ends as it was started to: the server bakes it into its store. A run over
                    // a loaded model has given it the weights (the server did): they are saved into its container when
                    // asked; a new model is baked as for any run.
                    bool finished = sawGoing && run.State == "finished";
                    // A run handed to a pipeline's server is baked by that server: here it is only shown.
                    bool bake = finished && link.Orchestrated is null
                                && (link.Over is null ? link.Result != TrainingResult.PatchOnly : link.Result == TrainingResult.NewModel);
                    bool applied = finished && link.Orchestrated is null && link.Over is not null && link.Result == TrainingResult.UpdateModel;
                    UiThread.Run(() =>
                    {
                        if (Current(generation))
                        {
                            _kill?.Dispose();
                            _kill = null;
                            Baking = bake || (applied && link.SaveTrained);     // before the end is raised: who waits on it sees it
                            BakeProblem = null;
                            OnRemoteEnd(run);
                            if (fetch)
                            {
                                _ = FetchResultsAsync();
                            }
                            if (bake)
                            {
                                _ = BakeRemoteAsync(generation, client, link);
                            }
                            if (applied)
                            {
                                _ = AppliedRemoteAsync(generation, client, link, run);
                            }
                        }
                    });
                    return;
                }
            }
            await Task.Delay(RemotePoll, cancel).ConfigureAwait(false);
        }
    }

    private void OnRemoteState(int generation, RemoteTrainingRun run)
    {
        if (!Current(generation))
        {
            return;
        }
        _remoteCheckpoint = run.CheckpointStep;
        var state = run.State switch
        {
            "pausing" => TrainingState.Pausing,
            _ when Progress.Started || run.Step > 0 => State == TrainingState.Pausing ? TrainingState.Pausing : TrainingState.Running,
            _ => TrainingState.Starting,
        };
        if (state != State)
        {
            State = state;
            Raise();
        }
    }

    private void OnRemoteEnd(RemoteTrainingRun run)
    {
        _remoteCheckpoint = run.CheckpointStep;
        string server = RemoteServerName ?? "the server";
        int step = Math.Max(Progress.Step, run.Step);
        int total = Math.Max(Progress.TotalSteps, run.TotalSteps);
        switch (run.State)
        {
            case "finished":
                State = TrainingState.Finished;
                Message = null;
                break;
            case "paused":
                State = TrainingState.Paused;
                Message = $"Paused at step {step} of {total} and saved on {server} ({Progress.EndReason ?? "pause asked for"}). Resume continues from exactly here.";
                break;
            case "new":
                State = TrainingState.Stopped;
                Message = $"{server} has this run's data but it was never started: start it again from the form.";
                break;
            case "stopped":
            case "interrupted":
                State = TrainingState.Stopped;
                string what = run.State == "stopped" || _stopRequested
                    ? "Stopped without saving"
                    : $"The run ended without finishing ({server} was stopped, or the process went away)";
                Message = run.CheckpointStep is { } saved
                    ? $"{what} at step {step}. The last checkpoint on {server} is step {saved}: Resume continues from there" +
                      (step > saved ? $", and the {step - saved} step{(step - saved == 1 ? "" : "s")} after it are run again." : ".")
                    : $"{what} at step {step}, before the first checkpoint was saved: nothing of this run is kept.";
                break;
            default:
                State = TrainingState.Failed;
                Message = (run.Message is { Length: > 0 } said ? $"The run failed on {server}: {said}" + Environment.NewLine : "") +
                          FailureMessage(run.ExitCode);
                break;
        }
        Raise();
    }

    private void PauseRemote()
    {
        if (_server is not { } server || _link is not { } link)
        {
            return;
        }
        State = TrainingState.Pausing;
        Raise();
        int generation = _generation;
        _ = Task.Run(async () =>
        {
            var r = await server.Client.PauseTrainingAsync(link.Run);
            if (!r.Ok)
            {
                UiThread.Run(() =>
                {
                    if (Current(generation))
                    {
                        if (State == TrainingState.Pausing)
                        {
                            State = TrainingState.Running;
                        }
                        Message = $"{server.Label} did not take the pause: {r.Error}{Hint(r)}";
                        Raise();
                    }
                });
            }
        });
    }

    private void StopRemote()
    {
        if (_server is not { } server || _link is not { } link)
        {
            return;
        }
        int generation = _generation;
        _ = Task.Run(async () =>
        {
            var r = await server.Client.StopTrainingAsync(link.Run);
            if (!r.Ok)
            {
                UiThread.Run(() =>
                {
                    if (Current(generation))
                    {
                        _stopRequested = false;
                        Message = $"{server.Label} did not stop the run: {r.Error}{Hint(r)}";
                        Raise();
                    }
                });
            }
        });
    }

    /// <summary>
    /// Downloads the remote run's results into its folder here (resumable), and points its run.json at the local
    /// container of the same name, so a model can be made from it on this computer. Says what it did in
    /// <see cref="FetchStatus"/>; answers false when it could not.
    /// </summary>
    /// <summary>The finished run's weights into the server's store as the run was started to ask: the trained
    /// container updated (staged and committed, so models served from it get them) or a new container.</summary>
    private async Task BakeRemoteAsync(int generation, ServerClient client, RemoteRunLink link)
    {
        string server = RemoteServerName ?? "the server";
        void Show(string text) => UiThread.Run(() =>
        {
            if (Current(generation))
            {
                Message = text;
                Raise();
            }
        });
        Show(link.Result == TrainingResult.NewModel
            ? $"Writing {link.NewModel} into {server}'s model store from the trained weights…"
            : $"Putting the trained weights into {link.Container} on {server}…");
        bool ok = false;
        string text = "The result was not put into the store.";
        try
        {
            (ok, text) = await Task.Run(() => RemoteTraining.BakeAsync(client, link, link.Result, best: false, server));
        }
        finally
        {
            Ended(generation, ok ? null : text);
        }
        Show(text);
    }

    /// <summary>The result's bake ended: <see cref="Baking"/> off, with what went wrong.</summary>
    private void Ended(int generation, string? problem) => UiThread.Run(() =>
    {
        if (Current(generation))
        {
            BakeProblem = problem;
            Baking = false;
            Raise();
        }
    });

    /// <summary>A finished run over a loaded model: says whether the model took the weights, and saves them into its
    /// container when the run was started to.</summary>
    private async Task AppliedRemoteAsync(int generation, ServerClient client, RemoteRunLink link, RemoteTrainingRun run)
    {
        string server = RemoteServerName ?? "the server";
        void Show(string text) => UiThread.Run(() =>
        {
            if (Current(generation))
            {
                Message = text;
                Raise();
            }
        });
        string applied = RemoteTraining.AppliedText(run, server);
        if (run.Applied is not { Applied: true } || !link.SaveTrained)
        {
            Show(applied + (run.Applied is { Applied: true } ? " They are not in its container: they last until a container update or a restart of the server." : ""));
            return;
        }
        Show(applied + $" Saving them into {link.Container}…");
        bool ok = false;
        string text = "The trained weights were not saved into the container.";
        try
        {
            (ok, text) = await Task.Run(() => RemoteTraining.SaveTrainedAsync(client, link, server));
        }
        finally
        {
            Ended(generation, ok ? null : text);
        }
        Show(text);
    }

    public async Task<bool> FetchResultsAsync()
    {
        if (_link is not { } link || RunDirectory is not { } directory || Fetching)
        {
            return false;
        }
        Fetching = true;
        FetchStatus = "Fetching the results…";
        Raise();
        int generation = _generation;
        var (ok, status) = await FetchAsync(directory, link, line => UiThread.Run(() =>
        {
            if (Current(generation))
            {
                FetchStatus = line;
                Raise();
            }
        }));
        UiThread.Run(() =>
        {
            Fetching = false;
            if (Current(generation))
            {
                FetchStatus = status;
                Raise();
            }
        });
        return ok;
    }

    /// <summary>Fetches a remote run's results into <paramref name="directory"/>; the runs list uses it for a run not on screen. Never throws.</summary>
    public static async Task<(bool Ok, string Status)> FetchAsync(string directory, RemoteRunLink link, Action<string>? say = null)
    {
        if (RemoteServers.Find(link.Server) is not { } server)
        {
            return (false, $"{link.ServerName ?? link.Server} is no longer in the list of remote servers: connect to it again to fetch the results.");
        }
        try
        {
            var r = await Task.Run(() => RemoteTraining.FetchResultsAsync(server.Client, link.Run, directory, LocalContainerNamed, say));
            if (!r.Ok)
            {
                return (false, $"The results could not be fetched from {server.Label}: {r.Error}{Hint(r)}");
            }
            var o = r.Value!;
            string files = o.Fetched == 0 ? "everything was here already" : $"{o.Fetched} file{(o.Fetched == 1 ? "" : "s")}, {o.Bytes / 1048576.0:N1} MB";
            string container = o.ContainerRewritten ? $" run.json now names {o.Container} on this computer."
                : o.Container is { } c && !Directory.Exists(c) ? $" There is no container named {RemoteTraining.ContainerName(c)} here, so a model cannot be made from it on this computer until there is."
                : "";
            return (true, $"Results fetched from {server.Label} ({files}).{container}");
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidOperationException)
        {
            return (false, $"The results could not be fetched from {server.Label}: {e.Message}");
        }
    }

    /// <summary>The container here with a store container's folder name: in the containers folder, the model folders,
    /// or beside the model the form has chosen.</summary>
    internal static string? LocalContainerNamed(string name)
    {
        var folders = new List<string> { CommandForms.ContainersFolder() };
        folders.AddRange(AppSettings.Current.ModelFolders);
        if (AppSettings.Current.Training.Form.Container is { Length: > 0 } chosen && Path.GetDirectoryName(chosen.TrimEnd('/', '\\')) is { } parent)
        {
            folders.Add(parent);
        }
        return RemoteTraining.LocalContainer(name, folders);
    }

    private void Say(int generation, string line) => UiThread.Run(() => OnLine(generation, line));

    private void Fail(int generation, string message) => UiThread.Run(() =>
    {
        if (Current(generation))
        {
            _kill?.Dispose();
            _kill = null;
            State = TrainingState.Failed;
            Message = message;
            Raise();
        }
    });

    /// <summary>What to do about a refusal the server's code names.</summary>
    private static string DatasetLine(StoredDataset d) =>
        $"{d.Dataset}: {d.Files} file(s), {Amql.Hf.HfDownloader.FormatBytes(d.Bytes)} at {d.Commit[..Math.Min(12, d.Commit.Length)]}, streamed by the server, not stored";

    private static string Hint<T>(ApiResult<T> r) => r.Code switch
    {
        "dataset_unreadable" => " For a gated or private dataset, turn on \"Send my Hugging Face token\" for the server (Remote server, Edit), with your token set on this computer, or set HF_TOKEN where the server runs.",
        _ when r.RouteMissing && typeof(T) == typeof(StoredDataset) => " The server's version cannot stream datasets: update it.",
        "no_training" => " The server was started with --no-train.",
        "training_busy" => " The server trains one run at a time: wait for its run, or pause it.",
        "run_exists" => " The server already holds a run of that name: give this one another name.",
        "no_checkpoint" => " The run has no checkpoint on the server to continue from.",
        "no_cluster_key" => " Cluster partners need the server's cluster key: set it on the server's page (Cluster).",
        "invalid_rules" => " The server could not load the validation rules.",
        "judge_not_allowed" => " The validation classifier's host is not one of the server's --judge-hosts: add it there, or choose another classifier.",
        _ when r.RouteMissing => " The server's version has no training routes: update it.",
        _ => "",
    };

    /// <summary>A remote run's command as the server will run it, for showing.</summary>
    internal static string RemoteCommandLine(string server, string container, IEnumerable<string> arguments, JsonObject? tp, JsonObject? dp = null,
        string? over = null) =>
        (over is null ? $"On {server}: " : $"On {server}, in the server over its loaded model {over}: ") + TrainingArguments.CommandLine(new[] { container, "--data", "<sent>", "--out", "<run>" }.Concat(arguments)) + TpText(tp) + DpText(dp);

    /// <summary>A <c>dp</c> block as the options the server turns it into.</summary>
    private static string DpText(JsonObject? dp)
    {
        if (dp is null)
        {
            return "";
        }
        string Join(string name) => string.Join(',', (dp[name] as JsonArray ?? []).Select(n => n?.ToString() ?? ""));
        string text = "";
        if (Join("local") is { Length: > 0 } local) text += " --dp-local " + local;
        if (Join("nodes") is { Length: > 0 } nodes) text += " --dp " + nodes;
        if (Join("capacities") is { Length: > 0 } capacities) text += " --dp-capacity " + capacities;
        foreach (var (name, option) in new[] { ("sync", "--dp-sync"), ("outer", "--dp-outer"), ("outerLr", "--dp-outer-lr"),
                                               ("outerMomentum", "--dp-outer-momentum"), ("wire", "--dp-wire") })
        {
            if (dp[name] is { } value) text += $" {option} {value}";
        }
        return text;
    }

    private static string TpText(JsonObject? tp)
    {
        if (tp is null)
        {
            return "";
        }
        string Join(string name) => string.Join(',', (tp[name] as JsonArray ?? []).Select(n => n?.ToString() ?? ""));
        string text = "";
        if (Join("local") is { Length: > 0 } local) text += " --tp-local " + local;
        if (Join("nodes") is { Length: > 0 } nodes) text += " --tp " + nodes;
        if (Join("capacities") is { Length: > 0 } capacities) text += " --tp-capacity " + capacities;
        return text;
    }
}
