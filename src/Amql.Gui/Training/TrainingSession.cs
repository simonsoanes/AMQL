using System.IO;
using Amql.Gui.Commands;
using Amql.Gui.Model;
using Amql.Gui.Run;
using Amql.Gui.Services;

namespace Amql.Gui.Training;

/// <summary>Where the run on screen stands.</summary>
public enum TrainingState
{
    /// <summary>No run is shown.</summary>
    Idle,

    /// <summary>amql-cli was started and is loading the model and reading the data; no step yet.</summary>
    Starting,
    Running,

    /// <summary>A pause was asked for; the trainer stops at the end of its step and saves.</summary>
    Pausing,
    Paused,
    Finished,

    /// <summary>amql-cli ended with an error; <see cref="TrainingSession.Message"/> has what it said.</summary>
    Failed,

    /// <summary>Stopped without saving, or the process training it went away.</summary>
    Stopped,
}

/// <summary>
/// The training run AMQL Studio is showing, for both front ends: it starts
/// <c>amql-cli train</c>, follows the run, and pauses, resumes or stops it.
///
/// <para>The numbers come from <c>&lt;run&gt;/train.log.jsonl</c>, which the
/// trainer appends to, not from the process's output. So a run started
/// elsewhere, or one still going after the app was closed and opened again,
/// can be followed the same way (<see cref="Attach"/>).</para>
///
/// <para>Everything here is called on the UI thread, and <see cref="Changed"/>
/// and <see cref="OutputLine"/> are raised on it (through <see cref="UiThread"/>).</para>
/// </summary>
public sealed partial class TrainingSession
{
    private const int MaxOutputLines = 600;
    private static readonly TimeSpan Poll = TimeSpan.FromMilliseconds(400);

    private readonly List<string> _output = new();
    private CancellationTokenSource? _kill;
    private int _generation;
    private bool _stopRequested;

    /// <summary>The one run the app shows; a second cannot start while it is going.</summary>
    public static TrainingSession Instance { get; } = new();

    public TrainingState State { get; private set; }

    public string? RunDirectory { get; private set; }

    /// <summary>The container the run trains.</summary>
    public string? Container { get; private set; }

    public TrainingProgress Progress { get; private set; } = new();

    /// <summary>What happened, in full, when the run failed, was stopped or was paused; otherwise null.</summary>
    public string? Message { get; private set; }

    /// <summary>True when this app started the process (so it can stop it). A run that is only followed can be paused but not stopped.</summary>
    public bool OwnsProcess { get; private set; }

    /// <summary>The command line of the process this session started last.</summary>
    public string? CommandLine { get; private set; }

    /// <summary>amql-cli's own output for the run this session started (the last 600 lines).</summary>
    public IReadOnlyList<string> Output => _output;

    public bool IsActive => State is TrainingState.Starting or TrainingState.Running or TrainingState.Pausing;

    /// <summary>A pause can be asked for once steps are being taken (the trainer clears an earlier request as it starts).</summary>
    public bool CanPause => State == TrainingState.Running;

    public bool CanStop => IsActive && OwnsProcess;

    /// <summary>The run on screen stopped short of its last step and has a checkpoint to continue from (on its server, for a remote run).</summary>
    public bool CanResume => !IsActive && RunDirectory is { } dir && State is TrainingState.Paused or TrainingState.Stopped or TrainingState.Failed
                             && (_link is not null ? _remoteCheckpoint is not null : TrainingRuns.Describe(dir, _ => false) is { CanResume: true });

    /// <summary>The run on screen trains on a remote server; null for a run on this computer.</summary>
    public RemoteRunLink? Remote => _link;

    /// <summary>The remote server's name, for the run on screen; null for a run on this computer.</summary>
    public string? RemoteServerName => _link is null ? null : _server?.Label ?? _link.ServerName ?? _link.Server;

    /// <summary>What the last fetch of a remote run's results did, or is doing; null before one.</summary>
    public string? FetchStatus { get; private set; }

    /// <summary>A fetch of the results is going.</summary>
    public bool Fetching { get; private set; }

    /// <summary>State, progress or message changed.</summary>
    public event Action? Changed;

    /// <summary>A line of amql-cli's output arrived.</summary>
    public event Action<string>? OutputLine;

    // ── starting ────────────────────────────────────────────────────────────

    /// <summary>Starts a new run. Throws <see cref="InvalidOperationException"/> with what to fix when it cannot start.</summary>
    public void Start(TrainingSettings settings)
    {
        RequireIdle();
        var problems = TrainingArguments.Problems(settings);
        if (problems.Count > 0)
        {
            throw new InvalidOperationException(string.Join(Environment.NewLine, problems));
        }
        string run = Path.GetFullPath(settings.RunDirectory.Trim());
        // A folder that held a run cut off before its first checkpoint keeps that log; this run's lines follow it.
        Launch(TrainingArguments.Start(settings), run, settings.Container.Trim(), replay: false);
    }

    /// <summary>Continues a paused or interrupted run from its latest checkpoint, with the options it was started with.</summary>
    public void Resume(string runDirectory)
    {
        RequireIdle();
        if (TrainingRuns.ReadRemote(runDirectory) is { } link)
        {
            ResumeRemote(Path.GetFullPath(runDirectory), link);
            return;
        }
        var info = TrainingRuns.Describe(runDirectory);
        if (info.State == TrainingRunState.Running)
        {
            throw new InvalidOperationException($"{info.Name} is being trained by another process. Follow it instead.");
        }
        if (info.CheckpointStep is null)
        {
            throw new InvalidOperationException($"{info.Name} has no checkpoint to continue from.");
        }
        if (string.IsNullOrEmpty(info.Container))
        {
            throw new InvalidOperationException($"{info.Name} does not say which model it trains (run.json is missing or damaged).");
        }
        Launch(TrainingArguments.Resume(info.Container, info.Directory), info.Directory, info.Container, replay: true);
    }

    /// <summary>Follows a run another process is training (one left going when the app last closed, or started in a terminal).</summary>
    public void Attach(string runDirectory)
    {
        RequireIdle();
        if (TrainingRuns.ReadRemote(runDirectory) is { } link)
        {
            AttachRemote(Path.GetFullPath(runDirectory), link);
            return;
        }
        var info = TrainingRuns.Describe(runDirectory);
        int generation = Begin(info.Directory, info.Container, owns: false);
        var reader = new TrainLogReader(Path.Combine(info.Directory, TrainLog.FileName));
        Progress.Apply(reader.ReadNew());
        State = Progress.Started ? TrainingState.Running : TrainingState.Starting;
        Raise();
        _ = Task.Run(() => FollowAttachedAsync(generation, reader));
    }

    /// <summary>Shows a run that is not going (finished, paused, interrupted): its numbers and curve, ready to resume or export.</summary>
    public void Show(string runDirectory)
    {
        RequireIdle();
        if (TrainingRuns.ReadRemote(runDirectory) is { } link)
        {
            AttachRemote(Path.GetFullPath(runDirectory), link);     // only its server knows how it stands
            return;
        }
        var info = TrainingRuns.Describe(runDirectory);
        if (info.State == TrainingRunState.Running)
        {
            Attach(runDirectory);
            return;
        }
        Begin(info.Directory, info.Container, owns: false);
        Progress = TrainingProgress.FromLog(Path.Combine(info.Directory, TrainLog.FileName));
        State = info.State switch
        {
            TrainingRunState.Finished => TrainingState.Finished,
            TrainingRunState.Paused => TrainingState.Paused,
            TrainingRunState.Interrupted => TrainingState.Stopped,
            _ => TrainingState.Idle,
        };
        Message = info.State is TrainingRunState.Interrupted or TrainingRunState.NotStarted ? info.Summary + "." : null;
        Raise();
    }

    private void RequireIdle()
    {
        if (IsActive)
        {
            throw new InvalidOperationException("A training run is already going. Pause or stop it first.");
        }
    }

    private int Begin(string runDirectory, string? container, bool owns)
    {
        int generation = Interlocked.Increment(ref _generation);
        RunDirectory = runDirectory;
        Container = container;
        OwnsProcess = owns;
        Progress = new TrainingProgress();
        Message = null;
        CommandLine = null;
        _output.Clear();
        _stopRequested = false;
        _link = null;
        _server = null;
        _remoteCheckpoint = null;
        _remoteStarted = false;
        FetchStatus = null;
        return generation;
    }

    private void Launch(List<string> arguments, string runDirectory, string container, bool replay)
    {
        int generation = Begin(runDirectory, container, owns: true);
        string logPath = Path.Combine(runDirectory, TrainLog.FileName);
        var reader = new TrainLogReader(logPath);
        var earlier = reader.ReadNew();      // moves the reader past what the file already holds
        if (replay)
        {
            Progress.Apply(earlier);
        }
        CommandLine = TrainingArguments.CommandLine(arguments);
        State = TrainingState.Starting;
        var kill = _kill = new CancellationTokenSource();
        ToolLocator.Refresh();      // pick up a build made since the app started
        // The global settings of a project (memory limits, GPU weight format) are for inference commands and are
        // not passed: the command line shown is the whole of what runs.
        var process = Task.Run(() => CliRunner.RunAsync(new CliSettings(), TrainingArguments.Command, arguments,
            line => UiThread.Run(() => OnLine(generation, line)), null, kill.Token, machineProgress: false));
        Raise();
        _ = Task.Run(() => FollowAsync(generation, reader, process, kill));
    }

    // ── following ───────────────────────────────────────────────────────────

    private bool Current(int generation) => Volatile.Read(ref _generation) == generation;

    private async Task FollowAsync(int generation, TrainLogReader reader, Task<int> process, CancellationTokenSource kill)
    {
        while (true)
        {
            bool exited = process.IsCompleted;      // looked at before the read, so the last lines are read after the exit
            var events = reader.ReadNew();
            if (events.Count > 0)
            {
                UiThread.Run(() => OnEvents(generation, events));
            }
            if (exited)
            {
                break;
            }
            await Task.Delay(Poll).ConfigureAwait(false);
        }
        int? exit = null;
        Exception? error = null;
        try
        {
            exit = await process.ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            // stopped from here
        }
        catch (Exception e)
        {
            error = e;
        }
        UiThread.Run(() =>
        {
            kill.Dispose();
            if (Current(generation))
            {
                _kill = null;
                OnExit(exit, error);
            }
        });
    }

    private async Task FollowAttachedAsync(int generation, TrainLogReader reader)
    {
        while (Current(generation))
        {
            bool writing = TrainingRuns.IsBeingWritten(reader.Path);
            var events = reader.ReadNew();
            if (events.Count > 0)
            {
                UiThread.Run(() => OnEvents(generation, events));
            }
            if (!writing)
            {
                UiThread.Run(() =>
                {
                    if (Current(generation))
                    {
                        OnWriterGone();
                    }
                });
                return;
            }
            await Task.Delay(Poll).ConfigureAwait(false);
        }
    }

    private void OnLine(int generation, string line)
    {
        if (!Current(generation))
        {
            return;
        }
        _output.Add(line);
        if (_output.Count > MaxOutputLines)
        {
            _output.RemoveRange(0, _output.Count - MaxOutputLines);
        }
        OutputLine?.Invoke(line);
    }

    private void OnEvents(int generation, List<TrainLogEvent> events)
    {
        if (!Current(generation))
        {
            return;
        }
        Progress.Apply(events);
        if (State == TrainingState.Starting && Progress.Started)
        {
            State = TrainingState.Running;
        }
        Raise();
    }

    private void OnExit(int? exit, Exception? error)
    {
        if (_stopRequested)
        {
            State = TrainingState.Stopped;
            Message = StoppedMessage("Stopped without saving");
        }
        else if (error is not null)
        {
            State = TrainingState.Failed;
            Message = error.Message;
        }
        else if (exit == CliExitCodes.Ok && EndFromFiles() is { } end and not TrainingEnd.None)
        {
            State = end == TrainingEnd.Finished ? TrainingState.Finished : TrainingState.Paused;
            Message = end == TrainingEnd.Paused
                ? $"Paused at step {Progress.Step} of {Progress.TotalSteps} and saved ({Progress.EndReason ?? "pause asked for"}). Resume continues from exactly here."
                : null;
        }
        else
        {
            State = TrainingState.Failed;
            Message = FailureMessage(exit);
        }
        Raise();
    }

    private void OnWriterGone()
    {
        switch (Progress.End)
        {
            case TrainingEnd.Finished:
                State = TrainingState.Finished;
                break;
            case TrainingEnd.Paused:
                State = TrainingState.Paused;
                Message = $"Paused at step {Progress.Step} of {Progress.TotalSteps} and saved ({Progress.EndReason ?? "pause asked for"}).";
                break;
            default:
                State = TrainingState.Stopped;
                Message = StoppedMessage("The process training this run ended without finishing (it was stopped, or it failed; " +
                                         "it was not started from this window, so what it printed was not captured)");
                break;
        }
        Raise();
    }

    /// <summary>How the run ended by its log, or by its latest checkpoint when the log does not say.</summary>
    private TrainingEnd EndFromFiles()
    {
        if (Progress.End != TrainingEnd.None || RunDirectory is null)
        {
            return Progress.End;
        }
        return TrainingRuns.Describe(RunDirectory, _ => false).State switch
        {
            TrainingRunState.Finished => TrainingEnd.Finished,
            TrainingRunState.Paused => TrainingEnd.Paused,
            _ => TrainingEnd.None,
        };
    }

    private string StoppedMessage(string what)
    {
        int? saved = RunDirectory is null ? null : TrainingRuns.Describe(RunDirectory, _ => false).CheckpointStep;
        return saved is { } step
            ? $"{what} at step {Progress.Step}. The last checkpoint is step {step}: Resume continues from there" +
              (Progress.Step > step ? $", and the {Progress.Step - step} step{(Progress.Step - step == 1 ? "" : "s")} after it are run again." : ".")
            : $"{what} at step {Progress.Step}, before the first checkpoint was saved: nothing of this run is kept.";
    }

    /// <summary>Everything amql-cli said on its error stream, or failing that the end of its output: never a bare "failed".</summary>
    private string FailureMessage(int? exit)
    {
        const string stderr = "[stderr] ";
        var errors = _output.Where(l => l.StartsWith(stderr, StringComparison.Ordinal)).Select(l => l[stderr.Length..]).ToList();
        var said = errors.Count > 0 ? errors : _output.TakeLast(20).ToList();
        string head = $"amql-cli train ended with exit code {exit?.ToString() ?? "?"}" + (Progress.Started ? $" at step {Progress.Step}." : " before the first step.");
        return said.Count == 0
            ? head + " It printed nothing."
            : head + Environment.NewLine + string.Join(Environment.NewLine, said);
    }

    // ── pause and stop ──────────────────────────────────────────────────────

    /// <summary>Asks the trainer to stop at the end of its step and save a checkpoint (it then exits, and <see cref="State"/> becomes Paused).</summary>
    public void Pause()
    {
        if (!CanPause || RunDirectory is null)
        {
            return;
        }
        if (_link is not null)
        {
            PauseRemote();
            return;
        }
        TrainingRuns.RequestPause(RunDirectory);
        State = TrainingState.Pausing;
        Raise();
    }

    /// <summary>
    /// Stops the process at once, without saving. What is lost is at most the steps
    /// since the last checkpoint (<see cref="StepsSinceCheckpoint"/>); the front end asks first.
    /// </summary>
    public void Stop()
    {
        if (!CanStop)
        {
            return;
        }
        _stopRequested = true;
        if (_link is not null && _remoteStarted)
        {
            StopRemote();
            return;
        }
        try
        {
            _kill?.Cancel();
        }
        catch (ObjectDisposedException)
        {
            // it ended on its own a moment ago
        }
    }

    /// <summary>
    /// For when the app closes with a run going: asks for a pause and does not wait (the
    /// trainer saves at the end of its step and exits by itself). A run still loading
    /// has done no step and would clear the request as it starts, so it is stopped instead.
    /// </summary>
    public void PauseOnExit()
    {
        if (_link is not null)
        {
            return;     // its server trains it, with or without this app
        }
        if (State == TrainingState.Running)
        {
            Pause();
        }
        else if (State == TrainingState.Starting)
        {
            Stop();
        }
    }

    /// <summary>Steps done since the last checkpoint: what stopping now would lose.</summary>
    public int StepsSinceCheckpoint => Math.Max(0, Progress.Step - (Progress.Checkpoints.Count > 0 ? Progress.Checkpoints[^1].Step : StartStep));

    private const int StartStep = 0;

    /// <summary>The question to put before <see cref="Stop"/>.</summary>
    public string StopQuestion()
    {
        int lost = StepsSinceCheckpoint;
        return "Stop the run now, without saving?" + Environment.NewLine + Environment.NewLine +
               (Progress.Checkpoints.Count > 0
                   ? $"The last checkpoint is step {Progress.Checkpoints[^1].Step}. The {lost} step{(lost == 1 ? "" : "s")} since then will be lost; Resume continues from the checkpoint."
                   : $"No checkpoint has been saved in this session yet, so the {lost} step{(lost == 1 ? "" : "s")} done since it started will be lost.") +
               Environment.NewLine + Environment.NewLine +
               "Pause instead stops at the end of the current step and saves, so nothing is lost.";
    }

    private void Raise() => Changed?.Invoke();

    /// <summary>The state in a few words, for a status line.</summary>
    public string Describe()
    {
        var p = Progress;
        string of = p.TotalSteps > 0 ? $"step {p.Step} of {p.TotalSteps}" : $"step {p.Step}";
        string on = _link is not null && _remoteStarted ? $" · on {RemoteServerName}" : "";
        return State switch
        {
            TrainingState.Starting when _link is not null && !_remoteStarted => $"Starting on {RemoteServerName}: sending the data…",
            TrainingState.Starting => "Starting: loading the model and reading the data…",
            TrainingState.Running => $"Training · {of}",
            TrainingState.Pausing => $"Pausing at the end of this step · {of}",
            TrainingState.Paused => $"Paused at {of}",
            TrainingState.Finished => $"Finished · {p.Step} steps",
            TrainingState.Failed => "Failed",
            TrainingState.Stopped => $"Stopped at {of}",
            _ => "No run yet",
        } + (State == TrainingState.Idle ? "" : on);
    }
}

/// <summary>What a short amql-cli command printed and how it ended.</summary>
public sealed record TrainingToolResult(int? ExitCode, IReadOnlyList<string> Lines)
{
    public bool Ok => ExitCode == CliExitCodes.Ok;

    /// <summary>Everything it printed, error lines included, in order.</summary>
    public string Text => string.Join(Environment.NewLine, Lines.Select(l => l.StartsWith("[stderr] ", StringComparison.Ordinal) ? l["[stderr] ".Length..] : l));
}

/// <summary>The Train page's other commands and its folders.</summary>
public static class TrainingTools
{
    /// <summary>Runs <c>amql-cli train …</c> to its end. <paramref name="onLine"/> is called on the UI thread. Never throws.</summary>
    public static async Task<TrainingToolResult> RunAsync(IReadOnlyList<string> arguments, Action<string>? onLine, CancellationToken cancel = default)
    {
        var lines = new List<string>();
        void Line(string line)
        {
            lock (lines)
            {
                lines.Add(line);
            }
            if (onLine is not null)
            {
                UiThread.Run(() => onLine(line));
            }
        }
        int? exit = null;
        try
        {
            exit = await Task.Run(() => CliRunner.RunAsync(new CliSettings(), TrainingArguments.Command, arguments, Line, null, cancel, machineProgress: false), CancellationToken.None);
        }
        catch (OperationCanceledException)
        {
            Line("cancelled");
        }
        catch (Exception e)
        {
            Line(e.Message);
        }
        lock (lines)
        {
            return new TrainingToolResult(exit, lines.ToList());
        }
    }

    /// <summary><c>train check</c>: says whether the model can be trained, with the CLI's own words.</summary>
    public static Task<TrainingToolResult> CheckAsync(string container, string device, Action<string>? onLine) =>
        RunAsync(TrainingArguments.Check(container, device), onLine);

    /// <summary>
    /// <c>train export &lt;run&gt; [--best] --bake &lt;dir&gt;</c>: a new container with the run's
    /// weights baked in (the best held-out ones when the run kept them, else the latest).
    /// On success the container is added to the model list.
    /// </summary>
    public static async Task<(TrainingToolResult Result, string Summary)> MakeModelAsync(TrainingRunInfo run, string newContainer, Action<string>? onLine)
    {
        var result = await RunAsync(TrainingArguments.Export(run.Directory, run.HasBest, newContainer), onLine);
        if (!result.Ok)
        {
            return (result, $"amql-cli train export ended with exit code {result.ExitCode?.ToString() ?? "?"}:" + Environment.NewLine + result.Text);
        }
        CommandForms.AnnounceContainer(newContainer);
        string from = run.HasBest
            ? $"the weights with the best held-out loss{(run.BestEvalStep is { } s ? $" (step {s})" : "")}"
            : $"the latest checkpoint (step {run.CheckpointStep})";
        return (result, $"The new model is in {Path.GetFullPath(newContainer)}, made from {from}. " +
                        "It is in the model list now: tick it on the Server page to serve it, or choose it here to train it further.");
    }

    /// <summary>
    /// The run's weights into the model it trained (the best held-out ones when the run kept them, else the latest):
    /// <c>train export &lt;run&gt; [--best] --in-place</c> for a run here, which keeps the weights it replaces in the run
    /// folder; for a run on a server, the server bakes them into its store's container and the update is committed, so
    /// models it serves from it get them.
    /// </summary>
    public static async Task<(bool Ok, string Summary)> UpdateModelAsync(TrainingRunInfo run, Action<string>? onLine)
    {
        string from = run.HasBest
            ? $"the weights with the best held-out loss{(run.BestEvalStep is { } s ? $" (step {s})" : "")}"
            : $"the latest checkpoint (step {run.CheckpointStep})";
        if (run.Remote is { } link)
        {
            var server = RemoteServers.Find(link.Server);
            if (server is null)
            {
                return (false, $"{link.ServerName ?? link.Server} is no longer in the list of remote servers.");
            }
            var (ok, text) = await RemoteTraining.BakeAsync(server.Client, link, TrainingResult.UpdateModel, run.HasBest, server.Label);
            return (ok, ok ? $"{text} Made from {from}." : text);
        }
        var result = await RunAsync(TrainingArguments.ExportInPlace(run.Directory, run.HasBest), onLine);
        if (!result.Ok)
        {
            return (false, $"amql-cli train export ended with exit code {result.ExitCode?.ToString() ?? "?"}:" + Environment.NewLine + result.Text);
        }
        return (true, $"{run.Container ?? "The model"} now holds {from}. The weights it replaced are kept in the run folder " +
                      "(amql-cli bake-patch <model> --restore <run>/patch-….originals.bin puts them back).");
    }

    /// <summary>Where runs go when the settings do not say: the repository's runs folder, or Documents/AMQL/runs.</summary>
    public static string DefaultRunsFolder() =>
        ToolLocator.RepoRoot is { } repo ? Path.Combine(repo, "runs")
        : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "AMQL", "runs");

    public static string RunsFolder => AppSettings.Current.Training.RunsFolder is { Length: > 0 } chosen ? chosen : DefaultRunsFolder();

    /// <summary>A folder for the model made from a run: the containers folder, under the run's name.</summary>
    public static string SuggestModelFolder(string runName)
    {
        string folder = CommandForms.ContainersFolder();
        return Path.Combine(folder, TrainingRuns.Free(folder, runName));
    }
}

/// <summary>What the Train page remembers between sessions (in settings.json).</summary>
public sealed class TrainingPageSettings
{
    /// <summary>The form as it was last left.</summary>
    public TrainingSettings Form { get; set; } = new();

    /// <summary>The folder runs are listed from and new runs go into; empty for the default.</summary>
    public string RunsFolder { get; set; } = string.Empty;

    /// <summary>False once the run name has been typed by hand, so choosing a model or file no longer renames it.</summary>
    public bool AutoName { get; set; } = true;
}
