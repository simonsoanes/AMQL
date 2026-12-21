using System.IO;
using Amql.Classify;

namespace Amql.Gui.Classify;

/// <summary>Where the classification run on screen stands.</summary>
public enum ClassifyState
{
    /// <summary>No run is shown.</summary>
    Idle,

    /// <summary>amql-cli was started and is checking the rules and the data; no row yet.</summary>
    Starting,
    Running,

    /// <summary>A pause was asked for; the run decides and writes what is in flight, closes its blocks and stops.</summary>
    Pausing,
    Paused,
    Finished,

    /// <summary>amql-cli ended with an error before or without a word in the log; <see cref="ClassifySession.Message"/> has what it said.</summary>
    Failed,

    /// <summary>Stopped from here, stopped on errors, or the process went away. It can be resumed.</summary>
    Stopped,
}

/// <summary>Starts amql-cli with these arguments (after <c>classify</c>) and this environment, passing each output line
/// (error lines start "[stderr] "), and returns its exit code. Cancelling kills it.</summary>
public delegate Task<int> ClassifyLauncher(IReadOnlyList<string> arguments, IReadOnlyDictionary<string, string>? environment,
    Action<string> onLine, CancellationToken cancel);

/// <summary>What a short amql-cli classify command printed and how it ended.</summary>
public sealed record ClassifyToolResult(int? ExitCode, IReadOnlyList<string> Lines)
{
    public bool Ok => ExitCode == 0;

    /// <summary>What it printed on its output (not its error stream), in order.</summary>
    public string Output => string.Join("\n", Lines.Where(l => !l.StartsWith("[stderr] ", StringComparison.Ordinal)));

    /// <summary>Everything it printed, error lines included, in order.</summary>
    public string Text => string.Join(Environment.NewLine, Lines.Select(l => l.StartsWith("[stderr] ", StringComparison.Ordinal) ? l["[stderr] ".Length..] : l));
}

/// <summary>
/// The classification run AMQL Studio is showing, for both front ends: it starts <c>amql-cli classify run</c>
/// (the API key in <see cref="ClassifyArguments.ApiKeyVariable"/>, never on the command line), follows the run
/// through <c>&lt;out&gt;/classify.log.jsonl</c>, and pauses (the PAUSE file), resumes or stops it. A run started
/// elsewhere, or still going after the app was closed, is followed the same way (<see cref="Attach"/>).
///
/// <para>No UI: the process and the UI thread come in through a <see cref="ClassifyLauncher"/> and a post action,
/// which the app fills in (ClassifySession.App.cs) and the tests give their own. <see cref="Changed"/> and
/// <see cref="OutputLine"/> are raised through the post action.</para>
/// </summary>
public sealed partial class ClassifySession
{
    private const int MaxOutputLines = 600;

    private readonly ClassifyLauncher? _launcher;
    private readonly Action<Action> _post;
    private readonly TimeSpan _poll;
    private readonly List<string> _output = new();
    private CancellationTokenSource? _kill;
    private int _generation;
    private bool _stopRequested;

    static partial void DefaultLauncher(ref ClassifyLauncher? launcher);

    static partial void DefaultPost(ref Action<Action>? post);

    /// <summary>A session over <paramref name="launcher"/> (default: amql-cli) that raises its events through
    /// <paramref name="post"/> (default: the app's UI thread), reading the log every <paramref name="poll"/>.</summary>
    public ClassifySession(ClassifyLauncher? launcher = null, Action<Action>? post = null, TimeSpan? poll = null)
    {
        if (launcher is null)
        {
            DefaultLauncher(ref launcher);
        }
        if (post is null)
        {
            DefaultPost(ref post);
        }
        _launcher = launcher;
        _post = post ?? (a => a());
        _poll = poll ?? TimeSpan.FromMilliseconds(400);
    }

    public ClassifyState State { get; private set; }

    public string? RunDirectory { get; private set; }

    public ClassifyProgress Progress { get; private set; } = new();

    /// <summary>What happened, in full, when the run failed, stopped or paused; otherwise null.</summary>
    public string? Message { get; private set; }

    /// <summary>True when this session started the process (so it can stop it).</summary>
    public bool OwnsProcess { get; private set; }

    /// <summary>The command line of the process this session started last (the key is never on it).</summary>
    public string? CommandLine { get; private set; }

    /// <summary>amql-cli's own output for the run this session started (the last 600 lines).</summary>
    public IReadOnlyList<string> Output => _output;

    public bool IsActive => State is ClassifyState.Starting or ClassifyState.Running or ClassifyState.Pausing;

    public bool CanPause => State is ClassifyState.Running && RunDirectory is not null;

    public bool CanStop => IsActive && OwnsProcess;

    /// <summary>The run on screen stopped short of its end and can be continued.</summary>
    public bool CanResume => !IsActive && RunDirectory is { } dir && State is ClassifyState.Paused or ClassifyState.Stopped or ClassifyState.Failed
                             && ClassifyRuns.Describe(dir, _ => false) is { State: not (ClassifyRunState.Finished or ClassifyRunState.NotStarted) };

    /// <summary>State, progress or message changed.</summary>
    public event Action? Changed;

    /// <summary>A line of amql-cli's output arrived.</summary>
    public event Action<string>? OutputLine;

    // ── starting ────────────────────────────────────────────────────────────

    /// <summary>Starts a run. <paramref name="apiKey"/> goes to amql-cli in its environment. Throws
    /// <see cref="InvalidOperationException"/> with what to fix when it cannot start.</summary>
    public void Start(ClassifyRunRequest request, string? apiKey)
    {
        RequireIdle();
        string run = Path.GetFullPath(request.Out.Trim());
        if (!request.Resume && File.Exists(ClassifyManifest.PathIn(run)))
        {
            throw new InvalidOperationException($"{run} already holds a run. Resume it from the list of runs, or give this run another name.");
        }
        Launch(ClassifyArguments.Run(request with { Out = run }), ClassifyArguments.Environment(apiKey), run, replay: request.Resume);
    }

    /// <summary>
    /// The request that continues a run: the rules it ran with (its own copy), its inputs as its manifest lists
    /// them, its folder and <c>--resume</c>; and the server and overrides given, when given.
    /// </summary>
    public static ClassifyRunRequest ResumeRequest(ClassifyRunInfo run, string? server = null, string? model = null, bool force = false,
        int? batch = null, int? concurrency = null)
    {
        string rules = Path.Combine(run.Directory, ClassifyRuns.RulesFile);
        if (!File.Exists(rules))
        {
            throw new InvalidOperationException($"{run.Name} has no copy of its rules ({ClassifyRuns.RulesFile}), so it cannot be resumed.");
        }
        if (run.Inputs.Count == 0)
        {
            throw new InvalidOperationException($"{run.Name} does not list its data files (its manifest is missing or damaged), so it cannot be resumed.");
        }
        return new ClassifyRunRequest
        {
            Rules = rules,
            Data = run.Inputs.Select(i => i.Path).ToList(),
            Out = run.Directory,
            Resume = true,
            Force = force,
            Server = server,
            Model = model,
            Batch = batch,
            Concurrency = concurrency,
        };
    }

    /// <summary>Continues a paused, stopped or interrupted run where its last commit left it.</summary>
    public void Resume(string runDirectory, string? apiKey, string? server = null, bool force = false)
    {
        RequireIdle();
        var info = ClassifyRuns.Describe(Path.GetFullPath(runDirectory));
        switch (info.State)
        {
            case ClassifyRunState.Running:
                throw new InvalidOperationException($"{info.Name} is being classified by another process. Follow it instead.");
            case ClassifyRunState.Finished:
                throw new InvalidOperationException($"{info.Name} has finished: there is nothing to resume.");
            case ClassifyRunState.NotStarted:
                throw new InvalidOperationException($"{info.Name} committed nothing yet: start it again instead.");
        }
        Start(ResumeRequest(info, server, force: force), apiKey);
    }

    /// <summary>Follows a run another process is writing (one left going when the app last closed, or started in a terminal).</summary>
    public void Attach(string runDirectory)
    {
        RequireIdle();
        string dir = Path.GetFullPath(runDirectory);
        int generation = Begin(dir, owns: false);
        var reader = new ClassifyLogReader(Path.Combine(dir, ClassifyLog.FileName));
        Progress.Apply(reader.ReadNew());
        State = Progress.Started ? ClassifyState.Running : ClassifyState.Starting;
        Raise();
        _ = Task.Run(() => FollowAttachedAsync(generation, reader));
    }

    /// <summary>Shows a run that is not going (finished, paused, stopped, interrupted): its numbers, ready to resume.</summary>
    public void Show(string runDirectory)
    {
        RequireIdle();
        string dir = Path.GetFullPath(runDirectory);
        var info = ClassifyRuns.Describe(dir);
        if (info.State == ClassifyRunState.Running)
        {
            Attach(dir);
            return;
        }
        Begin(dir, owns: false);
        Progress = ClassifyProgress.FromLog(Path.Combine(dir, ClassifyLog.FileName));
        State = info.State switch
        {
            ClassifyRunState.Finished => ClassifyState.Finished,
            ClassifyRunState.Paused => ClassifyState.Paused,
            ClassifyRunState.Stopped or ClassifyRunState.Interrupted => ClassifyState.Stopped,
            _ => ClassifyState.Idle,
        };
        Message = info.State switch
        {
            ClassifyRunState.Stopped => $"Stopped: {info.Reason ?? "stopped"}. Resume continues from the last commit.",
            ClassifyRunState.Interrupted => "The process classifying this run ended without a word (it was killed, or the computer stopped). Resume continues from the last commit.",
            _ => null,
        };
        Raise();
    }

    private void RequireIdle()
    {
        if (IsActive)
        {
            throw new InvalidOperationException("A classification run is already going. Pause or stop it first.");
        }
    }

    private int Begin(string runDirectory, bool owns)
    {
        int generation = Interlocked.Increment(ref _generation);
        RunDirectory = runDirectory;
        OwnsProcess = owns;
        Progress = new ClassifyProgress();
        Message = null;
        CommandLine = null;
        _output.Clear();
        _stopRequested = false;
        return generation;
    }

    private void Launch(List<string> arguments, IReadOnlyDictionary<string, string>? environment, string runDirectory, bool replay)
    {
        var launcher = _launcher ?? throw new InvalidOperationException("amql-cli cannot be started from here.");
        int generation = Begin(runDirectory, owns: true);
        var reader = new ClassifyLogReader(Path.Combine(runDirectory, ClassifyLog.FileName));
        var earlier = reader.ReadNew();      // moves the reader past what the file already holds
        if (replay)
        {
            Progress.Apply(earlier);
        }
        CommandLine = ClassifyArguments.CommandLine(arguments);
        State = ClassifyState.Starting;
        var kill = _kill = new CancellationTokenSource();
        var process = Task.Run(() => launcher(arguments, environment, line => _post(() => OnLine(generation, line)), kill.Token));
        Raise();
        _ = Task.Run(() => FollowAsync(generation, reader, process, kill));
    }

    // ── following ───────────────────────────────────────────────────────────

    private bool Current(int generation) => Volatile.Read(ref _generation) == generation;

    private async Task FollowAsync(int generation, ClassifyLogReader reader, Task<int> process, CancellationTokenSource kill)
    {
        while (true)
        {
            bool exited = process.IsCompleted;      // looked at before the read, so the last lines are read after the exit
            var events = reader.ReadNew();
            if (events.Count > 0)
            {
                _post(() => OnEvents(generation, events));
            }
            if (exited)
            {
                break;
            }
            await Task.Delay(_poll).ConfigureAwait(false);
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
        _post(() =>
        {
            kill.Dispose();
            if (Current(generation))
            {
                _kill = null;
                OnExit(exit, error);
            }
        });
    }

    private async Task FollowAttachedAsync(int generation, ClassifyLogReader reader)
    {
        while (Current(generation))
        {
            bool writing = ClassifyRuns.IsBeingWritten(reader.Path);
            var events = reader.ReadNew();
            if (events.Count > 0)
            {
                _post(() => OnEvents(generation, events));
            }
            if (!writing)
            {
                _post(() =>
                {
                    if (Current(generation))
                    {
                        OnWriterGone();
                    }
                });
                return;
            }
            await Task.Delay(_poll).ConfigureAwait(false);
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

    private void OnEvents(int generation, List<ClassifyLogEvent> events)
    {
        if (!Current(generation))
        {
            return;
        }
        Progress.Apply(events);
        if (State == ClassifyState.Starting && Progress.Started)
        {
            State = ClassifyState.Running;
        }
        Raise();
    }

    private void OnExit(int? exit, Exception? error)
    {
        if (_stopRequested)
        {
            State = ClassifyState.Stopped;
            Message = $"Stopped at {Progress.Read:N0} rows read. What was committed is kept (blocks are committed when they fill, at least every 30 seconds); " +
                      "Resume continues from the last commit and classifies the rows after it again.";
        }
        else if (error is not null)
        {
            State = ClassifyState.Failed;
            Message = error.Message;
        }
        else if (Progress.End == ClassifyEnd.Finished || (exit == 0 && EndFromFiles() == ClassifyRunState.Finished))
        {
            State = ClassifyState.Finished;
            Message = null;
        }
        else if (Progress.End == ClassifyEnd.Paused || (exit == 0 && EndFromFiles() == ClassifyRunState.Paused))
        {
            State = ClassifyState.Paused;
            Message = $"Paused at {Progress.Read:N0} rows read ({Progress.EndReason ?? "pause asked for"}). Every block is closed; Resume continues from exactly here.";
        }
        else if (Progress.End == ClassifyEnd.Stopped)
        {
            State = ClassifyState.Stopped;
            Message = $"Stopped: {Progress.EndReason ?? "on errors"}. Resume asks again for the rows that were not decided." +
                      (exit is { } code and not 0 ? Environment.NewLine + FailureMessage(code) : "");
        }
        else
        {
            State = ClassifyState.Failed;
            Message = FailureMessage(exit);
        }
        Raise();
    }

    private void OnWriterGone()
    {
        switch (Progress.End)
        {
            case ClassifyEnd.Finished:
                State = ClassifyState.Finished;
                break;
            case ClassifyEnd.Paused:
                State = ClassifyState.Paused;
                Message = $"Paused at {Progress.Read:N0} rows read ({Progress.EndReason ?? "pause asked for"}).";
                break;
            case ClassifyEnd.Stopped:
                State = ClassifyState.Stopped;
                Message = $"Stopped: {Progress.EndReason ?? "on errors"}.";
                break;
            default:
                State = ClassifyState.Stopped;
                Message = "The process classifying this run ended without finishing (it was stopped, or it failed; it was not started from here, so what it printed was not captured). " +
                          "Resume continues from the last commit.";
                break;
        }
        Raise();
    }

    private ClassifyRunState EndFromFiles() =>
        RunDirectory is null ? ClassifyRunState.NotStarted : ClassifyRuns.Describe(RunDirectory, _ => false).State;

    /// <summary>Everything amql-cli said on its error stream, or failing that the end of its output: never a bare "failed".</summary>
    private string FailureMessage(int? exit)
    {
        const string stderr = "[stderr] ";
        var errors = _output.Where(l => l.StartsWith(stderr, StringComparison.Ordinal)).Select(l => l[stderr.Length..]).ToList();
        var said = errors.Count > 0 ? errors : _output.TakeLast(20).ToList();
        string head = $"amql-cli classify run ended with exit code {exit?.ToString() ?? "?"}" +
                      (Progress.Started ? $" after {Progress.Read:N0} rows." : " before the first row.");
        return said.Count == 0 ? head + " It printed nothing." : head + Environment.NewLine + string.Join(Environment.NewLine, said);
    }

    // ── pause and stop ──────────────────────────────────────────────────────

    /// <summary>Asks the run to pause: it decides and writes what is in flight, closes every block and exits.</summary>
    public void Pause()
    {
        if (!CanPause || RunDirectory is null)
        {
            return;
        }
        ClassifyRuns.RequestPause(RunDirectory);
        State = ClassifyState.Pausing;
        Raise();
    }

    /// <summary>Stops the process at once. What was committed is kept; the rows after the last commit are classified
    /// again on resume. The front end asks first (<see cref="StopQuestion"/>).</summary>
    public void Stop()
    {
        if (!CanStop)
        {
            return;
        }
        _stopRequested = true;
        try
        {
            _kill?.Cancel();
        }
        catch (ObjectDisposedException)
        {
            // it ended on its own a moment ago
        }
    }

    /// <summary>For when the app closes with a run going: asks for a pause and does not wait.</summary>
    public void PauseOnExit()
    {
        if (State == ClassifyState.Running)
        {
            Pause();
        }
        else if (State == ClassifyState.Starting)
        {
            Stop();
        }
    }

    /// <summary>The question to put before <see cref="Stop"/>.</summary>
    public string StopQuestion() =>
        "Stop the run now?" + Environment.NewLine + Environment.NewLine +
        "What has been committed is kept (a block is committed when it fills, and everything at least every 30 seconds). " +
        "The rows after the last commit are not lost: Resume reads and classifies them again." + Environment.NewLine + Environment.NewLine +
        "Pause instead finishes the rows in flight, closes every block and stops cleanly.";

    // ── short commands ──────────────────────────────────────────────────────

    /// <summary>Runs <c>amql-cli classify …</c> to its end (a preview, a detection). Never throws.</summary>
    public async Task<ClassifyToolResult> RunToolAsync(IReadOnlyList<string> arguments, string? apiKey, CancellationToken cancel = default)
    {
        var lines = new List<string>();
        void Line(string line)
        {
            lock (lines)
            {
                lines.Add(line);
            }
        }
        int? exit = null;
        try
        {
            var launcher = _launcher ?? throw new InvalidOperationException("amql-cli cannot be started from here.");
            exit = await Task.Run(() => launcher(arguments, ClassifyArguments.Environment(apiKey), Line, cancel), CancellationToken.None);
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
            return new ClassifyToolResult(exit, lines.ToList());
        }
    }

    /// <summary><c>classify preview --json</c> of the first rows of one file: the rows, or null and what amql-cli said.</summary>
    public async Task<(List<ClassifyPreviewRow>? Rows, ClassifyToolResult Result)> PreviewAsync(string rules, string data, int rows, string? apiKey,
        CancellationToken cancel = default)
    {
        var result = await RunToolAsync(ClassifyArguments.Preview(rules, data, rows), apiKey, cancel);
        return (result.Ok ? ClassifyPreview.Parse(result.Output) : null, result);
    }

    private void Raise() => Changed?.Invoke();

    /// <summary>The state in a few words, for a status line.</summary>
    public string Describe()
    {
        var p = Progress;
        string read = $"{p.Read:N0} rows read, {p.Decided:N0} decided";
        return State switch
        {
            ClassifyState.Starting => "Starting: checking the rules and the data…",
            ClassifyState.Running => $"Classifying · {read}",
            ClassifyState.Pausing => $"Pausing: finishing the rows in flight · {read}",
            ClassifyState.Paused => $"Paused · {read}",
            ClassifyState.Finished => $"Finished · {read}",
            ClassifyState.Failed => "Failed",
            ClassifyState.Stopped => $"Stopped · {read}",
            _ => "No run yet",
        };
    }
}
