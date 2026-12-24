using System.IO;
using Amql.Gui.Model;
using Amql.Gui.Run;
using Amql.Gui.Services;

namespace Amql.Gui.Training;

/// <summary>Where the validation on screen stands.</summary>
public enum ValidationSessionState
{
    Idle,

    /// <summary>amql-cli was started and is loading the model and freezing the set; no progress line yet.</summary>
    Starting,
    Running,

    /// <summary>A stop was asked for (the STOP file); it ends after the current batch.</summary>
    Stopping,
    Finished,
    Stopped,
    Failed,
}

/// <summary>
/// The validation the Validate page shows, for both front ends: it starts <c>amql-cli validate</c> as
/// <see cref="TrainingSession"/> starts <c>train</c>, follows <c>validate.log.jsonl</c>, and stops it with a STOP file.
/// Everything is called on the UI thread, and <see cref="Changed"/> and <see cref="OutputLine"/> are raised on it.
/// </summary>
public sealed partial class ValidationSession
{
    private const int MaxOutputLines = 600;
    private static readonly TimeSpan Poll = TimeSpan.FromMilliseconds(400);

    private readonly List<string> _output = new();
    private CancellationTokenSource? _kill;
    private int _generation;

    /// <summary>The one validation the app shows; a second cannot start while it is going.</summary>
    public static ValidationSession Instance { get; } = new();

    public ValidationSessionState State { get; private set; }

    public string? Directory { get; private set; }

    public ValidationProgress Progress { get; private set; } = new();

    /// <summary>The report: the validate line, or report.json once it is written.</summary>
    public ValidationReportView? Report => Progress.Report;

    /// <summary>What happened, in full, when it failed or was stopped; otherwise null.</summary>
    public string? Message { get; private set; }

    /// <summary>The command line of the process this session started last.</summary>
    public string? CommandLine { get; private set; }

    public IReadOnlyList<string> Output => _output;

    public bool IsActive => State is ValidationSessionState.Starting or ValidationSessionState.Running or ValidationSessionState.Stopping;

    /// <summary>True when this app started the process.</summary>
    public bool OwnsProcess { get; private set; }

    public event Action? Changed;

    public event Action<string>? OutputLine;

    /// <summary>Starts a validation, here or on the server <see cref="ValidateSettings.Target"/> names. Throws
    /// <see cref="InvalidOperationException"/> with what to fix when it cannot start.</summary>
    public void Start(ValidateSettings settings)
    {
        if (IsActive)
        {
            throw new InvalidOperationException("A validation is already going. Stop it first.");
        }
        if (!settings.IsLocal)
        {
            StartRemote(settings);
            return;
        }
        string? apiKey = ResolveClassifier(settings);
        var problems = ValidationArguments.Problems(settings);
        if (problems.Count > 0)
        {
            throw new InvalidOperationException(string.Join(Environment.NewLine, problems));
        }
        string dir = Path.GetFullPath(settings.OutDirectory.Trim());
        System.IO.Directory.CreateDirectory(dir);
        TryDelete(Path.Combine(dir, ValidationFolders.StopFile));
        var arguments = ValidationArguments.Start(settings);
        int generation = Begin(dir, owns: true);
        var reader = new TrainLogReader(Path.Combine(dir, ValidationLog.FileName));
        _ = reader.ReadNewLines();      // past anything the folder already holds
        CommandLine = ValidationArguments.CommandLine(arguments);
        State = ValidationSessionState.Starting;
        var kill = _kill = new CancellationTokenSource();
        ToolLocator.Refresh();
        var environment = apiKey is { Length: > 0 } key
            ? new Dictionary<string, string> { [TrainingSession.ClassifyApiKeyVariable] = key }
            : null;
        var process = Task.Run(() => CliRunner.RunAsync(new CliSettings(), ValidationArguments.Command, arguments,
            line => UiThread.Run(() => OnLine(generation, line)), null, kill.Token, machineProgress: false, environment));
        Raise();
        _ = Task.Run(() => FollowAsync(generation, reader, process, kill));
    }

    /// <summary>Shows an earlier validation: its numbers and report. A validation another process is writing is followed.</summary>
    public void Show(string directory)
    {
        if (IsActive)
        {
            throw new InvalidOperationException("A validation is going. Stop it first, or wait for it to finish.");
        }
        var info = ValidationFolders.Describe(directory);
        if (info.Remote is { } link)
        {
            ShowRemote(Path.GetFullPath(directory), link, info);
            return;
        }
        int generation = Begin(Path.GetFullPath(directory), owns: false);
        var reader = new TrainLogReader(Path.Combine(Directory!, ValidationLog.FileName));
        Progress.Apply(ValidationLog.ReadNew(reader));
        ApplyReportFile();
        if (info.State == ValidationState.Running)
        {
            State = Progress.Started ? ValidationSessionState.Running : ValidationSessionState.Starting;
            Raise();
            _ = Task.Run(() => FollowAttachedAsync(generation, reader));
            return;
        }
        State = info.State switch
        {
            ValidationState.Finished => ValidationSessionState.Finished,
            ValidationState.Stopped => ValidationSessionState.Stopped,
            ValidationState.Interrupted => ValidationSessionState.Failed,
            _ => ValidationSessionState.Idle,
        };
        Message = info.State switch
        {
            ValidationState.Stopped => "Stopped" + (info.EndReason is { Length: > 0 } why ? $": {why}." : "."),
            ValidationState.Interrupted => "The log stops without an ending: the process was stopped or failed.",
            _ => null,
        };
        Raise();
    }

    /// <summary>Asks the validation to stop after its current batch (a STOP file in its folder).</summary>
    public void Stop()
    {
        if (!IsActive || Directory is null)
        {
            return;
        }
        if (_link is not null)
        {
            StopRemote();
            return;
        }
        if (!Progress.Started && OwnsProcess)
        {
            // Still loading: nothing is scored yet, so nothing is lost by ending the process now.
            try
            {
                _kill?.Cancel();
            }
            catch (ObjectDisposedException)
            {
            }
            return;
        }
        ValidationFolders.RequestStop(Directory);
        State = ValidationSessionState.Stopping;
        Raise();
    }

    /// <summary>For when the app closes with a validation going: asks it to stop, and does not wait.</summary>
    public void StopOnExit()
    {
        if (IsActive && OwnsProcess && Directory is not null && _link is null)      // one on a server goes on there
        {
            try
            {
                ValidationFolders.RequestStop(Directory);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
        }
    }

    /// <summary>The state in a few words, for a status line.</summary>
    public string Describe()
    {
        var p = Progress;
        return State switch
        {
            ValidationSessionState.Starting when _link is not null => $"Starting on {RemoteServerName}: sending the files, then loading the model…",
            ValidationSessionState.Starting => "Starting: loading the model and reading the files…",
            ValidationSessionState.Running => "Validating · " + p.Summary,
            ValidationSessionState.Stopping => "Stopping after this batch · " + p.Summary,
            ValidationSessionState.Finished => "Finished · " + p.Summary,
            ValidationSessionState.Stopped => "Stopped · " + p.Summary,
            ValidationSessionState.Failed => "Failed",
            _ => "No validation yet",
        };
    }

    /// <summary>
    /// Fills in the classifier server's address when the settings name one Studio knows (by its id), and returns its API
    /// key, which reaches amql-cli in an environment variable, never on the command line. With no server chosen, the
    /// rules file's own server is used, and Studio's key for it goes with it.
    /// </summary>
    public static string? ResolveClassifier(ValidateSettings settings)
    {
        var c = settings.Classify;
        c.ServerUrl = null;
        return c.Enabled ? Resolve(c.Server, c.RulesFile, url => c.ServerUrl = url) : null;
    }

    /// <summary>
    /// The Train page's Validation card as <see cref="ResolveClassifier"/> does it: fills in the classifier server's
    /// address when the card names one Studio knows, and returns the key that goes with it (or with the rules file's own
    /// server), which reaches amql-cli in an environment variable or a server in the start body, never a command line.
    /// </summary>
    public static string? ResolveTrainingClassifier(ValidationTrainingSettings v)
    {
        v.ClassifyServerUrl = null;
        if (!v.Enabled || !v.Classifies)
        {
            return null;
        }
        return Resolve(v.ClassifyServer, v.ClassifyRules, url => v.ClassifyServerUrl = url);
    }

    private static string? Resolve(string server, string rulesFile, Action<string> setUrl)
    {
        if (server.Trim().Length == 0)
        {
            try
            {
                string rules = rulesFile.Trim();
                string? own = rules.Length > 0 && File.Exists(rules) ? Amql.Classify.ClassifyRules.Load(rules).Classifier.Server : null;
                return string.IsNullOrWhiteSpace(own) ? null : Amql.Gui.Classify.ClassifierServers.KeyFor(own.Trim());
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or System.Text.Json.JsonException or
                                           InvalidOperationException or FormatException or Amql.Classify.ClassifyRulesException)
            {
                return null;        // Problems says what is wrong with the file
            }
        }
        if (Amql.Gui.Classify.ClassifierServers.Resolve(server.Trim()) is { } resolved)
        {
            setUrl(resolved.Url);
            string? key = resolved.ApiKey is { Length: > 0 } k ? k : Amql.Gui.Classify.ClassifierServers.KeyFor(resolved.Url);
            return string.IsNullOrEmpty(key) ? null : key;
        }
        return null;
    }

    /// <summary>Where validations go: the Validate page's folder, or beside the training runs folder.</summary>
    public static string Folder =>
        AppSettings.Current.Validate.Folder is { Length: > 0 } chosen ? chosen : ValidationFolders.BesideRuns(TrainingTools.RunsFolder);

    // ── following ───────────────────────────────────────────────────────────

    private int Begin(string directory, bool owns)
    {
        int generation = Interlocked.Increment(ref _generation);
        Directory = directory;
        OwnsProcess = owns;
        _link = null;
        _server = null;
        _remoteStarted = false;
        Progress = new ValidationProgress();
        Message = null;
        CommandLine = null;
        _output.Clear();
        return generation;
    }

    private bool Current(int generation) => Volatile.Read(ref _generation) == generation;

    private async Task FollowAsync(int generation, TrainLogReader reader, Task<int> process, CancellationTokenSource kill)
    {
        while (true)
        {
            bool exited = process.IsCompleted;      // looked at before the read, so the last lines are read after the exit
            var events = ValidationLog.ReadNew(reader);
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
        bool cancelled = false;
        try
        {
            exit = await process.ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            cancelled = true;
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
                OnExit(exit, error, cancelled);
            }
        });
    }

    private async Task FollowAttachedAsync(int generation, TrainLogReader reader)
    {
        while (Current(generation))
        {
            bool writing = TrainingRuns.IsBeingWritten(reader.Path);
            var events = ValidationLog.ReadNew(reader);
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
                        ApplyReportFile();
                        State = Progress.End switch
                        {
                            ValidationEnd.Finished => ValidationSessionState.Finished,
                            ValidationEnd.Stopped => ValidationSessionState.Stopped,
                            _ => Progress.Report is not null ? ValidationSessionState.Finished : ValidationSessionState.Failed,
                        };
                        if (State == ValidationSessionState.Failed)
                        {
                            Message = "The process validating this ended without finishing (it was not started from this window, so what it printed was not captured).";
                        }
                        Raise();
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

    private void OnEvents(int generation, List<ValidationLogEvent> events)
    {
        if (!Current(generation))
        {
            return;
        }
        Progress.Apply(events);
        if (State == ValidationSessionState.Starting && Progress.Started)
        {
            State = ValidationSessionState.Running;
        }
        Raise();
    }

    private void OnExit(int? exit, Exception? error, bool cancelled)
    {
        ApplyReportFile();
        if (cancelled)
        {
            State = ValidationSessionState.Stopped;
            Message = "Stopped while loading, before any row was scored.";
        }
        else if (error is not null)
        {
            State = ValidationSessionState.Failed;
            Message = error.Message;
        }
        else if (Progress.End == ValidationEnd.Stopped)
        {
            State = ValidationSessionState.Stopped;
            Message = "Stopped" + (Progress.EndReason is { Length: > 0 } why ? $" ({why})" : "") +
                      (Progress.Report is not null ? ". The report covers the rows scored before the stop." : ".");
        }
        else if (exit == CliExitCodes.Ok)
        {
            State = ValidationSessionState.Finished;
        }
        else
        {
            State = ValidationSessionState.Failed;
            const string stderr = "[stderr] ";
            var errors = _output.Where(l => l.StartsWith(stderr, StringComparison.Ordinal)).Select(l => l[stderr.Length..]).ToList();
            var said = errors.Count > 0 ? errors : _output.TakeLast(20).ToList();
            string head = $"amql-cli validate ended with exit code {exit?.ToString() ?? "?"}" +
                          (exit == 1 && Progress.Started ? ": nothing could be scored." : ".");
            Message = said.Count == 0 ? head + " It printed nothing." : head + Environment.NewLine + string.Join(Environment.NewLine, said);
        }
        Raise();
    }

    /// <summary>report.json in place of the validate line, when it is there (the same object).</summary>
    private void ApplyReportFile()
    {
        if (Directory is not null && Progress.Report is null &&
            ValidationReportView.Load(Path.Combine(Directory, ValidationFolders.ReportFile)) is { } report)
        {
            Progress.Apply(new ValidationLogEvent("validate") { Report = report });
        }
    }

    private static void TryDelete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
    }

    private void Raise() => Changed?.Invoke();
}
