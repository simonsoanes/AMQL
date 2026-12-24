using System.IO;
using Amql.Gui.Run;
using Amql.Gui.Services;

namespace Amql.Gui.Training;

// A validation on a remote server (docs/corpus-validation.md, "On a remote server"): the server runs amql-cli validate;
// this side sends the files (a dataset is named, never sent) and the rules, starts it through /amql/validation-runs,
// follows its log into the folder here and fetches its report and rows, so the page reads the same files as for a
// validation run here. A validation on this computer never comes through this file.
public sealed partial class ValidationSession
{
    private static readonly TimeSpan RemotePoll = TimeSpan.FromSeconds(1);

    private RemoteValidationLink? _link;
    private RemoteServer? _server;

    /// <summary>The server has the run (its start was accepted, or it was found there): Stop goes to the server.</summary>
    private bool _remoteStarted;

    /// <summary>The validation on screen runs on a remote server; null for one on this computer.</summary>
    public RemoteValidationLink? Remote => _link;

    /// <summary>The remote server's name, for the validation on screen; null for one on this computer.</summary>
    public string? RemoteServerName => _link is null ? null : _server?.Label ?? _link.ServerName ?? _link.Server;

    private void StartRemote(ValidateSettings settings)
    {
        var server = RemoteServers.Find(settings.Target.Trim())
                     ?? throw new InvalidOperationException("The server chosen under Run on is no longer in the list of remote servers. Choose where to validate again.");
        string? classifyKey = ResolveClassifier(settings);
        var problems = ValidationArguments.Problems(settings);
        if (problems.Count > 0)
        {
            throw new InvalidOperationException(string.Join(Environment.NewLine, problems));
        }
        string dir = Path.GetFullPath(settings.OutDirectory.Trim());
        string name = RemoteValidation.RunName(dir);
        var uploads = RemoteValidation.Uploads(settings.DataList);
        bool datasets = uploads.Any(u => u.Dataset);
        // The token goes only with a validation that streams a dataset, and only to a server set to receive it.
        string? hubToken = datasets ? server.HubToken : null;
        var link = new RemoteValidationLink(server.Settings.Id, name) { ServerName = server.Label, Datasets = datasets };
        RemoteValidation.WriteLink(dir, link);
        var body = RemoteValidation.StartBody(settings, classifyKey, hubToken);
        string? rules = settings.Classify.Enabled ? settings.Classify.RulesFile.Trim() : null;

        int generation = Begin(dir, owns: true);
        _link = link;
        _server = server;
        var reader = new TrainLogReader(Path.Combine(dir, ValidationLog.FileName));
        _ = reader.ReadNewLines();
        CommandLine = RemoteValidation.CommandLine(server.Label, settings);
        State = ValidationSessionState.Starting;
        var kill = _kill = new CancellationTokenSource();
        Raise();
        _ = Task.Run(async () =>
        {
            var client = server.Client;
            try
            {
                foreach (var u in uploads)
                {
                    if (u.Dataset)
                    {
                        Say(generation, $"Naming {u.Source} to {server.Label} (it streams the dataset from the Hub)…");
                        var named = await client.PutValidationDatasetAsync(name, u.Index, u.Source, hubToken, kill.Token);
                        if (!named.Ok)
                        {
                            Fail(generation, $"{server.Label} cannot read the dataset {u.Source}: {named.Error}" + Hint(named));
                            return;
                        }
                        var d = named.Value!;
                        Say(generation, $"{d.Dataset}: {d.Files} file(s), {Amql.Hf.HfDownloader.FormatBytes(d.Bytes)} at {d.Commit[..Math.Min(12, d.Commit.Length)]}, streamed by the server, not stored");
                        continue;
                    }
                    Say(generation, $"Sending {Path.GetFileName(u.Source)} to {server.Label} (place {u.Index}, as .{u.Ext})…");
                    var sent = await client.PutValidationDataAsync(name, u.Index, u.Source, u.Ext!, kill.Token);
                    if (!sent.Ok)
                    {
                        Fail(generation, $"{server.Label} did not take {Path.GetFileName(u.Source)}: {sent.Error}" + Hint(sent));
                        return;
                    }
                    Say(generation, $"{Path.GetFileName(u.Source)}: {sent.Value!.Bytes:N0} bytes, SHA-256 {sent.Value.Sha256}");
                }
                if (rules is { Length: > 0 })
                {
                    Say(generation, $"Sending the rules {Path.GetFileName(rules)} to {server.Label}…");
                    var put = await client.PutValidationRulesAsync(name, rules, kill.Token);
                    if (!put.Ok)
                    {
                        Fail(generation, $"{server.Label} did not take the rules: {put.Error}" + Hint(put));
                        return;
                    }
                }
                var started = await client.StartValidationAsync(name, body, kill.Token);
                if (!started.Ok)
                {
                    Fail(generation, $"{server.Label} did not start the validation: {started.Error}" + Hint(started));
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
                await FollowRemoteAsync(generation, client, name, dir, reader, kill.Token);
            }
            catch (OperationCanceledException)
            {
                UiThread.Run(() =>
                {
                    if (Current(generation))
                    {
                        State = ValidationSessionState.Stopped;
                        Message = $"Stopped before {server.Label} started the validation.";
                        Raise();
                    }
                });
            }
            catch (Exception e)
            {
                Fail(generation, $"Could not start the validation on {server.Label}: {e.Message}");
            }
        });
    }

    /// <summary>An earlier validation that ran on a server: what the folder holds, then the server is asked how it stands
    /// (followed while it goes, its results fetched once it has ended).</summary>
    private void ShowRemote(string directory, RemoteValidationLink link, ValidationInfo info)
    {
        int generation = Begin(directory, owns: false);
        _link = link;
        var reader = new TrainLogReader(Path.Combine(directory, ValidationLog.FileName));
        Progress.Apply(ValidationLog.ReadNew(reader));
        ApplyReportFile();
        if (RemoteServers.Find(link.Server) is not { } server)
        {
            State = Progress.End == ValidationEnd.Stopped ? ValidationSessionState.Stopped
                : Progress.Report is not null || Progress.End == ValidationEnd.Finished ? ValidationSessionState.Finished
                : ValidationSessionState.Idle;
            Message = $"This validation ran on {link.ServerName ?? link.Server}, which is no longer in the list of remote servers: " +
                      "connect to it again (Connect to remote server, with the same address) to follow it or fetch its results.";
            Raise();
            return;
        }
        _server = server;
        _remoteStarted = true;
        OwnsProcess = true;     // Stop goes to the server
        State = info.State == ValidationState.Running
            ? Progress.Started ? ValidationSessionState.Running : ValidationSessionState.Starting
            : ValidationSessionState.Starting;
        var kill = _kill = new CancellationTokenSource();
        Raise();
        _ = Task.Run(() => FollowRemoteAsync(generation, server.Client, link.Run, directory, reader, kill.Token));
    }

    private async Task FollowRemoteAsync(int generation, ServerClient client, string name, string directory, TrainLogReader reader, CancellationToken cancel)
    {
        long next = 0;
        bool lost = false;
        try
        {
            while (Current(generation) && !cancel.IsCancellationRequested)
            {
                var info = await client.GetValidationRunAsync(name, cancel);
                // Read after the state, so a run that has ended has all of its log here when its end is shown.
                await RemoteValidation.AppendLogAsync(client, name, directory, cancel);
                var events = ValidationLog.ReadNew(reader);
                if (events.Count > 0)
                {
                    UiThread.Run(() => OnEvents(generation, events));
                }
                var output = await client.GetValidationOutputAsync(name, next, cancel);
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
                        UiThread.Run(() =>
                        {
                            if (!Current(generation))
                            {
                                return;
                            }
                            _kill?.Dispose();
                            _kill = null;
                            ApplyReportFile();
                            // Removed from the server since: what was fetched here stands.
                            State = Progress.End == ValidationEnd.Stopped ? ValidationSessionState.Stopped
                                : Progress.Report is not null || Progress.End == ValidationEnd.Finished ? ValidationSessionState.Finished
                                : ValidationSessionState.Failed;
                            Message = $"{RemoteServerName} has no validation named {name} any more ({info.Error})" +
                                      (State == ValidationSessionState.Failed ? ": nothing of its report was fetched." : "; this folder keeps what was fetched.");
                            Raise();
                        });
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
                                Message = $"{RemoteServerName} does not answer ({why}). The validation goes on there; this keeps asking.";
                                Raise();
                            }
                        });
                    }
                }
                else
                {
                    var run = info.Value!;
                    if (lost)
                    {
                        lost = false;
                        UiThread.Run(() =>
                        {
                            if (Current(generation))
                            {
                                Message = null;
                                Raise();
                            }
                        });
                    }
                    if (run.Going)
                    {
                        UiThread.Run(() => OnRemoteState(generation, run));
                    }
                    else
                    {
                        UiThread.Run(() =>
                        {
                            if (Current(generation))
                            {
                                Message = "Fetching the report and rows…";
                                Raise();
                            }
                        });
                        var fetched = await RemoteValidation.FetchResultsAsync(client, name, directory, null, cancel);
                        var events2 = ValidationLog.ReadNew(reader);
                        UiThread.Run(() =>
                        {
                            if (Current(generation))
                            {
                                _kill?.Dispose();
                                _kill = null;
                                if (events2.Count > 0)
                                {
                                    Progress.Apply(events2);
                                }
                                OnRemoteEnd(run, fetched.Ok ? null : fetched.Error + Hint(fetched));
                            }
                        });
                        return;
                    }
                }
                await Task.Delay(RemotePoll, cancel).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException)
        {
        }
    }

    private void OnRemoteState(int generation, RemoteValidationRun run)
    {
        if (!Current(generation))
        {
            return;
        }
        var state = run.State == "stopping" ? ValidationSessionState.Stopping
            : State == ValidationSessionState.Stopping ? ValidationSessionState.Stopping
            : Progress.Started || run.RowsDone > 0 ? ValidationSessionState.Running
            : ValidationSessionState.Starting;
        if (state != State)
        {
            State = state;
            Raise();
        }
    }

    private void OnRemoteEnd(RemoteValidationRun run, string? fetchError)
    {
        ApplyReportFile();
        string server = RemoteServerName ?? "the server";
        string fetched = fetchError is null ? "" : Environment.NewLine + $"The results could not all be fetched from {server}: {fetchError}";
        switch (run.State)
        {
            case "finished":
                State = ValidationSessionState.Finished;
                Message = fetchError is null ? null : fetched.Trim();
                break;
            case "stopped":
                State = ValidationSessionState.Stopped;
                Message = "Stopped on " + server + (Progress.EndReason is { Length: > 0 } why ? $" ({why})" : "") +
                          (Progress.Report is not null ? ". The report covers the rows scored before the stop." : ".") + fetched;
                break;
            case "new":
                State = ValidationSessionState.Stopped;
                Message = $"{server} has this validation's files but it was never started: start it again from the form." + fetched;
                break;
            case "interrupted":
                State = ValidationSessionState.Failed;
                Message = $"The validation ended without finishing: {server} was stopped while it ran." + fetched;
                break;
            default:
                State = ValidationSessionState.Failed;
                var said = _output.TakeLast(20).ToList();
                Message = (run.Message is { Length: > 0 } m ? $"The validation failed on {server}: {m}" : $"amql-cli validate failed on {server}") +
                          (run.ExitCode is { } exit ? $" (exit code {exit})." : ".") +
                          (run.Message is null && said.Count > 0 ? Environment.NewLine + string.Join(Environment.NewLine, said) : "") + fetched;
                break;
        }
        Raise();
    }

    private void StopRemote()
    {
        if (_server is not { } server || _link is not { } link)
        {
            return;
        }
        if (!_remoteStarted)
        {
            // Still sending: nothing is scored yet, so nothing is lost by not starting it.
            try
            {
                _kill?.Cancel();
            }
            catch (ObjectDisposedException)
            {
            }
            return;
        }
        State = ValidationSessionState.Stopping;
        Raise();
        int generation = _generation;
        _ = Task.Run(async () =>
        {
            var r = await server.Client.StopValidationAsync(link.Run);
            if (!r.Ok)
            {
                UiThread.Run(() =>
                {
                    if (Current(generation))
                    {
                        if (State == ValidationSessionState.Stopping)
                        {
                            State = ValidationSessionState.Running;
                        }
                        Message = $"{server.Label} did not take the stop: {r.Error}{Hint(r)}";
                        Raise();
                    }
                });
            }
        });
    }

    private void Say(int generation, string line) => UiThread.Run(() => OnLine(generation, line));

    private void Fail(int generation, string message) => UiThread.Run(() =>
    {
        if (Current(generation))
        {
            _kill?.Dispose();
            _kill = null;
            State = ValidationSessionState.Failed;
            Message = message;
            Raise();
        }
    });

    /// <summary>What to do about a refusal the server's code names.</summary>
    private static string Hint<T>(ApiResult<T> r) => r.Code switch
    {
        "dataset_unreadable" => " For a gated or private dataset, turn on \"Send my Hugging Face token\" for the server (Remote server, Edit), with your token set on this computer, or set HF_TOKEN where the server runs.",
        "invalid_rules" => " The server could not load the rules file.",
        "judge_not_allowed" => " The classifier's host is not one of the server's --judge-hosts: add it there, or choose another classifier.",
        "invalid_argument" => " The server takes only some options (see docs/corpus-validation.md, \"On a remote server\").",
        "no_training" => " The server was started with --no-train.",
        "training_busy" => " The server runs one run of any kind at a time: wait for the one it has, or stop it.",
        "run_exists" => " The server already holds a validation of that name: give this one another folder.",
        _ when r.RouteMissing => " The server's version cannot run validations: update it.",
        _ => "",
    };
}
