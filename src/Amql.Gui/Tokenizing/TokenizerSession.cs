using System.IO;

namespace Amql.Gui.Tokenizing;

/// <summary>
/// How a <see cref="TokenizerSession"/> reaches the world: running
/// <c>amql-cli tokenizer …</c> and getting back onto the UI thread. The app runs
/// the CLI it finds through CliRunner and posts to its dispatcher; the tests run
/// the amql-cli built beside them.
/// </summary>
public interface ITokenizerHost
{
    /// <summary>
    /// Runs <c>amql-cli tokenizer &lt;arguments&gt;</c> to its end and returns the exit code. Every line it prints goes to
    /// <paramref name="onLine"/> (from any thread), error lines with a <c>[stderr] </c> prefix. Cancelling kills it.
    /// </summary>
    Task<int> RunAsync(IReadOnlyList<string> arguments, Action<string> onLine, CancellationToken cancel);

    /// <summary>Runs <paramref name="action"/> on the UI thread: now when already on it, else queued there.</summary>
    void Run(Action action);
}

/// <summary>Where the run on screen stands.</summary>
public enum TokenizerSessionState
{
    /// <summary>No run is shown.</summary>
    Idle,

    /// <summary>amql-cli was started and is reading the data; nothing logged yet.</summary>
    Starting,
    Running,

    /// <summary>The run holds after a merge (a pause was asked for); it continues when asked.</summary>
    Paused,

    /// <summary>The run was asked to finish (here, or at the best size) and is writing its files.</summary>
    Stopping,
    Finished,

    /// <summary>amql-cli ended with an error; <see cref="TokenizerSession.Message"/> has what it said.</summary>
    Failed,

    /// <summary>Stopped at once from here, or the process writing it went away.</summary>
    Stopped,
}

/// <summary>
/// The tokenizer run AMQL Studio is showing, for both front ends: it starts
/// <c>amql-cli tokenizer generate</c> or <c>adapt</c>, follows the run from its
/// <c>tokenizer.log.jsonl</c> (so a run started in a terminal is followed the
/// same way, <see cref="Attach"/>), and steers it through <c>control.json</c>.
/// Everything is called on the UI thread, and <see cref="Changed"/> and
/// <see cref="OutputLine"/> are raised on it (through the host).
/// </summary>
public sealed class TokenizerSession
{
    private const int MaxOutputLines = 600;
    private static readonly TimeSpan Poll = TimeSpan.FromMilliseconds(300);

    private readonly ITokenizerHost _host;
    private readonly List<string> _output = new();
    private CancellationTokenSource? _kill;
    private int _generation;
    private bool _killRequested;

    public TokenizerSession(ITokenizerHost host) => _host = host;

    public ITokenizerHost Host => _host;

    public TokenizerSessionState State { get; private set; }

    public string? RunDirectory { get; private set; }

    /// <summary>What Studio knows of the run: its mode, model and data (null for a run it did not start).</summary>
    public TokenizerRunRecord? Record { get; private set; }

    public TokenizerProgress Progress { get; private set; } = new();

    /// <summary>The run's control file and the requests sent to it; null when no run is shown.</summary>
    public TokenizerControl? Control { get; private set; }

    /// <summary>What happened, in full, when the run failed or was stopped; otherwise null.</summary>
    public string? Message { get; private set; }

    /// <summary>True when this session started the process (so it can stop it at once).</summary>
    public bool OwnsProcess { get; private set; }

    /// <summary>The command line of the process this session started last.</summary>
    public string? CommandLine { get; private set; }

    /// <summary>The exit code of the process this session started, once it ended.</summary>
    public int? ExitCode { get; private set; }

    /// <summary>amql-cli's own output for the run this session started (the last 600 lines).</summary>
    public IReadOnlyList<string> Output => _output;

    public bool IsActive => State is TokenizerSessionState.Starting or TokenizerSessionState.Running or TokenizerSessionState.Paused or TokenizerSessionState.Stopping;

    /// <summary>Live adjustments can be sent: the run is going and has logged its start.</summary>
    public bool CanControl => IsActive && Control is not null && Progress.Started && Progress.End == TokenizerEnd.None;

    public bool CanKill => IsActive && OwnsProcess;

    /// <summary>State, progress or message changed.</summary>
    public event Action? Changed;

    /// <summary>A line of amql-cli's output arrived.</summary>
    public event Action<string>? OutputLine;

    // ── starting ────────────────────────────────────────────────────────────

    /// <summary>Starts a new run (generate or adapt, by the settings' mode). Throws <see cref="InvalidOperationException"/> with what to fix.</summary>
    public void Start(TokenizerSettings settings)
    {
        RequireIdle();
        var problems = TokenizerArguments.Problems(settings);
        if (problems.Count > 0)
        {
            throw new InvalidOperationException(string.Join(Environment.NewLine, problems));
        }
        string run = Path.GetFullPath(settings.RunDirectory.Trim());
        Launch(TokenizerArguments.Start(settings), run, TokenizerRunRecord.From(settings), replay: false);
    }

    /// <summary>Continues an interrupted run from its saved merges, with the data and model it was started with when known.</summary>
    public void Resume(string runDirectory, TokenizerRunRecord? record)
    {
        RequireIdle();
        var info = TokenizerRuns.Describe(runDirectory);
        if (info.State is TokenizerRunState.Running or TokenizerRunState.Paused)
        {
            throw new InvalidOperationException($"{info.Name} is being run by another process. Follow it instead.");
        }
        if (!info.CanResume)
        {
            throw new InvalidOperationException($"{info.Name} has nothing to resume from ({TokenizerRuns.MergesFile} is missing).");
        }
        if (record?.Mode == TokenizerMode.Adjust)
        {
            throw new InvalidOperationException($"{info.Name} adjusted a trained model's tokenizer. Start the adjustment again: an adjustment is not resumed.");
        }
        var data = record?.DataFiles is { Count: > 0 } files ? files : info.DataFiles.ToList();
        string? container = record?.Container is { Length: > 0 } c ? c : info.Container;
        var model = container is { Length: > 0 } ? null : TokenizerProgress.FromLog(Path.Combine(info.Directory, TokenizerLog.FileName)).Model;
        Launch(TokenizerArguments.Resume(info.Directory, container, data, model), info.Directory, record, replay: true);
    }

    /// <summary>Follows a run another process is writing (one left going when the app closed, or started in a terminal).</summary>
    public void Attach(string runDirectory, TokenizerRunRecord? record)
    {
        RequireIdle();
        string dir = Path.GetFullPath(runDirectory);
        int generation = Begin(dir, record, owns: false);
        var reader = new TokenizerLogReader(Path.Combine(dir, TokenizerLog.FileName));
        Progress.Apply(reader.ReadNew());
        Control!.SeenSeq(Progress.LastAnsweredSeq);
        State = Progress.Started ? (Progress.Paused ? TokenizerSessionState.Paused : TokenizerSessionState.Running) : TokenizerSessionState.Starting;
        Raise();
        _ = Task.Run(() => FollowAttachedAsync(generation, reader));
    }

    /// <summary>Shows a run that is not going: its curve and numbers, and what can follow it.</summary>
    public void Show(string runDirectory, TokenizerRunRecord? record)
    {
        RequireIdle();
        var info = TokenizerRuns.Describe(runDirectory);
        if (info.State is TokenizerRunState.Running or TokenizerRunState.Paused)
        {
            Attach(runDirectory, record);
            return;
        }
        Begin(Path.GetFullPath(runDirectory), record, owns: false);
        Progress = TokenizerProgress.FromLog(Path.Combine(RunDirectory!, TokenizerLog.FileName));
        State = info.State switch
        {
            TokenizerRunState.Finished => TokenizerSessionState.Finished,
            TokenizerRunState.Failed => TokenizerSessionState.Failed,
            TokenizerRunState.Interrupted => TokenizerSessionState.Stopped,
            _ => TokenizerSessionState.Idle,
        };
        Message = info.State switch
        {
            TokenizerRunState.Failed => Progress.Error,
            TokenizerRunState.Interrupted or TokenizerRunState.NotStarted => info.Summary + ".",
            _ => null,
        };
        Raise();
    }

    /// <summary>Clears the run on screen (not while one is going).</summary>
    public void Clear()
    {
        RequireIdle();
        Begin(null, null, owns: false);
        State = TokenizerSessionState.Idle;
        Raise();
    }

    private void RequireIdle()
    {
        if (IsActive)
        {
            throw new InvalidOperationException("A tokenizer run is already going. Stop it first.");
        }
    }

    private int Begin(string? runDirectory, TokenizerRunRecord? record, bool owns)
    {
        int generation = Interlocked.Increment(ref _generation);
        RunDirectory = runDirectory;
        Record = record;
        OwnsProcess = owns;
        Progress = new TokenizerProgress();
        Control = runDirectory is null ? null : new TokenizerControl(runDirectory);
        Message = null;
        CommandLine = null;
        ExitCode = null;
        _output.Clear();
        _killRequested = false;
        return generation;
    }

    private void Launch(List<string> arguments, string runDirectory, TokenizerRunRecord? record, bool replay)
    {
        int generation = Begin(runDirectory, record, owns: true);
        var reader = new TokenizerLogReader(Path.Combine(runDirectory, TokenizerLog.FileName));
        var earlier = reader.ReadNew();      // moves the reader past what the file already holds
        if (replay)
        {
            Progress.Apply(earlier);
            Control!.SeenSeq(Progress.LastAnsweredSeq);
        }
        CommandLine = TokenizerArguments.CommandLine(arguments);
        State = TokenizerSessionState.Starting;
        var kill = _kill = new CancellationTokenSource();
        var process = Task.Run(() => _host.RunAsync(arguments, line => _host.Run(() => OnLine(generation, line)), kill.Token));
        Raise();
        _ = Task.Run(() => FollowAsync(generation, reader, process, kill));
    }

    // ── following ───────────────────────────────────────────────────────────

    private bool Current(int generation) => Volatile.Read(ref _generation) == generation;

    private async Task FollowAsync(int generation, TokenizerLogReader reader, Task<int> process, CancellationTokenSource kill)
    {
        while (true)
        {
            bool exited = process.IsCompleted;      // looked at before the read, so the last lines are read after the exit
            var events = reader.ReadNew();
            _host.Run(() => OnEvents(generation, events));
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
        _host.Run(() =>
        {
            kill.Dispose();
            if (Current(generation))
            {
                _kill = null;
                OnExit(exit, error);
            }
        });
    }

    private async Task FollowAttachedAsync(int generation, TokenizerLogReader reader)
    {
        while (Current(generation))
        {
            var info = TokenizerRuns.Describe(Path.GetDirectoryName(reader.Path)!);
            bool going = info.State is TokenizerRunState.Running or TokenizerRunState.Paused;
            var events = reader.ReadNew();
            _host.Run(() => OnEvents(generation, events));
            if (!going)
            {
                _host.Run(() =>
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

    private void OnEvents(int generation, List<TokenizerEvent> events)
    {
        if (!Current(generation))
        {
            return;
        }
        Progress.Apply(events);
        bool changed = events.Count > 0;
        int answered = Control?.Entries.Count(e => e.Answer is not null) ?? 0;
        if (Control?.Tick(Progress) is not null || (Control?.Entries.Count(e => e.Answer is not null) ?? 0) != answered)
        {
            changed = true;
        }
        if (IsActive && Progress.Started)
        {
            var state = State == TokenizerSessionState.Stopping && Progress.End == TokenizerEnd.None ? TokenizerSessionState.Stopping
                : Progress.Paused ? TokenizerSessionState.Paused
                : TokenizerSessionState.Running;
            if (state != State)
            {
                State = state;
                changed = true;
            }
        }
        if (changed)
        {
            Raise();
        }
    }

    private void OnExit(int? exit, Exception? error)
    {
        ExitCode = exit;
        if (_killRequested)
        {
            State = TokenizerSessionState.Stopped;
            Message = $"Stopped at once at {Progress.Latest?.Vocab ?? 0:N0} tokens. " +
                      (File.Exists(Path.Combine(RunDirectory ?? "", TokenizerRuns.MergesFile))
                          ? "The merges so far are saved: Resume continues from them."
                          : "Nothing of this run was saved.");
        }
        else if (error is not null)
        {
            State = TokenizerSessionState.Failed;
            Message = error.Message;
        }
        else if (Progress.End == TokenizerEnd.Failed)
        {
            State = TokenizerSessionState.Failed;
            Message = Progress.Error + FailureTail(exit);
        }
        else if (exit == 0)
        {
            State = TokenizerSessionState.Finished;
            Message = Progress.End == TokenizerEnd.Finished ? null : "amql-cli ended without writing its done line; the files it wrote are in the run folder.";
        }
        else
        {
            State = TokenizerSessionState.Failed;
            Message = $"amql-cli tokenizer ended with exit code {exit?.ToString() ?? "?"}" +
                      (Progress.Started ? $" at {Progress.Latest?.Vocab ?? 0:N0} tokens." : " before it started.") + FailureTail(exit);
        }
        Raise();
    }

    private void OnWriterGone()
    {
        switch (Progress.End)
        {
            case TokenizerEnd.Finished:
                State = TokenizerSessionState.Finished;
                break;
            case TokenizerEnd.Failed:
                State = TokenizerSessionState.Failed;
                Message = Progress.Error;
                break;
            default:
                State = TokenizerSessionState.Stopped;
                Message = "The process writing this run ended without finishing (it was stopped, or it failed; it was not started from here, " +
                          "so what it printed was not captured).";
                break;
        }
        Raise();
    }

    /// <summary>Everything amql-cli said on its error stream, or failing that the end of its output.</summary>
    private string FailureTail(int? exit)
    {
        const string stderr = "[stderr] ";
        var errors = _output.Where(l => l.StartsWith(stderr, StringComparison.Ordinal)).Select(l => l[stderr.Length..]).ToList();
        var said = errors.Count > 0 ? errors : _output.TakeLast(20).ToList();
        return said.Count == 0 ? "" : Environment.NewLine + string.Join(Environment.NewLine, said);
    }

    // ── steering ────────────────────────────────────────────────────────────

    /// <summary>
    /// Sends a live adjustment through control.json. Returns the request written, or null when it waits behind an
    /// unanswered one (it is written when that is answered). Throws when no run can take it.
    /// </summary>
    public TokenizerControlEntry? Send(TokenizerControlRequest request)
    {
        if (!CanControl || Control is null)
        {
            throw new InvalidOperationException("No tokenizer run is going to take the change.");
        }
        var entry = Control.Send(request, Progress.LastAnsweredSeq);
        if (request.Stop is not null)
        {
            State = TokenizerSessionState.Stopping;
        }
        Raise();
        return entry;
    }

    /// <summary>Pauses (holds after the current merge) or continues.</summary>
    public TokenizerControlEntry? SetPaused(bool pause) => Send(new TokenizerControlRequest { Pause = pause });

    /// <summary>Ends the process at once, without writing the tokenizer (the merges so far stay in state/ for a resume).</summary>
    public void Kill()
    {
        if (!CanKill)
        {
            return;
        }
        _killRequested = true;
        try
        {
            _kill?.Cancel();
        }
        catch (ObjectDisposedException)
        {
            // it ended on its own a moment ago
        }
    }

    private void Raise() => Changed?.Invoke();

    /// <summary>The state in a few words, for a status line.</summary>
    public string Describe()
    {
        var p = Progress;
        string size = p.Latest is { } point ? $"{point.Vocab:N0} tokens" : "";
        bool adjusting = Record?.Mode == TokenizerMode.Adjust;
        string stage = p.StageLevel is { } level ? $" · stage {(p.StageIndex ?? 0) + 1}, {level}" : "";
        return State switch
        {
            TokenizerSessionState.Starting => "Starting: reading the data…",
            TokenizerSessionState.Running when p.End == TokenizerEnd.Finished && adjusting => "Putting the new tokenizer in the model and re-mapping its embedding…",
            TokenizerSessionState.Running when p.End == TokenizerEnd.Finished => "Writing the tokenizer…",
            TokenizerSessionState.Running => (adjusting ? "Adjusting" : "Generating") + (size.Length > 0 ? " · " + size : "") + stage,
            TokenizerSessionState.Paused => "Paused" + (size.Length > 0 ? " at " + size : ""),
            TokenizerSessionState.Stopping => "Finishing as asked" + (size.Length > 0 ? " · " + size : ""),
            TokenizerSessionState.Finished => "Finished" + (p.Done is { } done ? $" · {done.Vocab ?? p.Latest?.Vocab:N0} tokens ({TokenizerFormat.Stopped(done.StoppedBecause)})" : ""),
            TokenizerSessionState.Failed => "Failed",
            TokenizerSessionState.Stopped => "Stopped" + (size.Length > 0 ? " at " + size : ""),
            _ => "No run yet",
        };
    }
}

/// <summary>What a short <c>amql-cli tokenizer …</c> command printed and how it ended.</summary>
public sealed record TokenizerToolResult(int? ExitCode, IReadOnlyList<string> Lines)
{
    public bool Ok => ExitCode == 0;

    /// <summary>Everything it printed, error lines included, in order.</summary>
    public string Text => string.Join(Environment.NewLine, Lines.Select(l => l.StartsWith("[stderr] ", StringComparison.Ordinal) ? l["[stderr] ".Length..] : l));

    /// <summary>Only what it printed on its output stream (the JSON of <c>--json</c>).</summary>
    public string StandardOutput => string.Join("\n", Lines.Where(l => !l.StartsWith("[stderr] ", StringComparison.Ordinal)));
}

/// <summary>The page's short commands: estimate, apply, undo.</summary>
public static class TokenizerCommands
{
    /// <summary>Runs <c>amql-cli tokenizer …</c> to its end. Never throws.</summary>
    public static async Task<TokenizerToolResult> RunAsync(ITokenizerHost host, IReadOnlyList<string> arguments, Action<string>? onLine = null, CancellationToken cancel = default)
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
                host.Run(() => onLine(line));
            }
        }
        int? exit = null;
        try
        {
            exit = await Task.Run(() => host.RunAsync(arguments, Line, cancel), CancellationToken.None);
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
            return new TokenizerToolResult(exit, lines.ToList());
        }
    }

    /// <summary><c>tokenizer estimate … --json</c>: the curve before a run. The estimate is null when it failed or printed no curve.</summary>
    public static async Task<(TokenizerToolResult Result, TokenizerEstimate? Estimate)> EstimateAsync(ITokenizerHost host, TokenizerSettings settings, CancellationToken cancel = default)
    {
        var result = await RunAsync(host, TokenizerArguments.Estimate(settings), null, cancel);
        var estimate = result.Ok ? TokenizerEstimate.Parse(result.StandardOutput) : null;
        if (estimate is not null)
        {
            estimate.MaxEmbeddingShare = settings.MaxEmbeddingShare;    // the limit it was estimated with (the JSON does not repeat it)
        }
        return (result, estimate);
    }

    /// <summary>
    /// <c>tokenizer apply &lt;container&gt; --tokenizer &lt;run&gt; --in-place [--fresh] … --json</c> (or with --dry-run, Check
    /// first): the report it printed, read; null when it refused (the result's text says why).
    /// </summary>
    public static async Task<(TokenizerToolResult Result, TokenizerChangeReport? Report)> ApplyAsync(ITokenizerHost host, IReadOnlyList<string> arguments,
        Action<string>? onLine = null)
    {
        var result = await RunAsync(host, arguments, onLine);
        return (result, result.Ok ? TokenizerChangeReport.Parse(result.StandardOutput) : null);
    }

    /// <summary>A new tokenizer into a model not trained yet: <c>apply &lt;container&gt; --tokenizer &lt;run&gt; --in-place --fresh --data … --json</c>.</summary>
    public static Task<(TokenizerToolResult Result, TokenizerChangeReport? Report)> ApplyFreshAsync(ITokenizerHost host, string container, string runDirectory,
        TokenizerSettings? settings, IReadOnlyList<string> data, bool dryRun = false, Action<string>? onLine = null) =>
        ApplyAsync(host, TokenizerArguments.Apply(container, runDirectory, fresh: true, settings, data, dryRun), onLine);

    /// <summary><c>tokenizer apply &lt;container&gt; --restore [&lt;undo-name&gt;] [--force]</c>.</summary>
    public static Task<TokenizerToolResult> RestoreAsync(ITokenizerHost host, string container, Action<string>? onLine = null, string? undoName = null, bool force = false) =>
        RunAsync(host, TokenizerArguments.Restore(container, undoName, force), onLine);

    /// <summary>The restore was refused only because the model was written to since the change: --force would put it back.</summary>
    public static bool RestoreNeedsForce(TokenizerToolResult result) => !result.Ok && result.Text.Contains("--force", StringComparison.Ordinal);

    /// <summary>What amql-cli said when it refused: its error lines without the usage hint, else everything it printed.</summary>
    public static string Refusal(TokenizerToolResult result)
    {
        var lines = result.Text.Split('\n').Select(l => l.TrimEnd('\r'))
            .Where(l => l.Length > 0 && !l.StartsWith("run 'amql-cli help'", StringComparison.Ordinal))
            .Select(l => l.StartsWith("Error: ", StringComparison.Ordinal) ? l["Error: ".Length..] : l).ToList();
        return string.Join(Environment.NewLine, lines);
    }
}
