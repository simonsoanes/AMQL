using System.IO;
using System.Windows;
using Amql.Gui.Model;
using Amql.Gui.Run;

namespace Amql.Gui.Training;

/// <summary>Where the loop adapter run this Studio started stands.</summary>
public enum LoopAdapterState
{
    Idle,
    Running,
    Finished,

    /// <summary>The abort rule stopped it (exit 3): the bridge is in the run folder, no adapter was written.</summary>
    Aborted,

    /// <summary>Paused at its time limit (exit 4), or stopped here: <c>--resume</c> continues from its last checkpoint.</summary>
    Paused,
    Failed,
}

/// <summary>
/// The pipeline's "Train loop adapter" stage: one <c>amql-cli train-loop</c> process at a time, run through
/// <see cref="CliRunner"/>. How far it got is read from its folder (<c>loop_training.json</c>); this adds only what the
/// folder cannot say: that the process is going, and how it ended. <see cref="Changed"/> is raised on the UI thread.
/// </summary>
public static class LoopAdapterSession
{
    private static CancellationTokenSource? _cancel;
    private static readonly List<string> s_lines = new();

    public static LoopAdapterState State { get; private set; }
    public static string? RunDirectory { get; private set; }
    public static string? Message { get; private set; }
    public static bool IsActive => State == LoopAdapterState.Running;

    /// <summary>amql-cli's own output for the run (the last 600 lines).</summary>
    public static IReadOnlyList<string> Lines
    {
        get
        {
            lock (s_lines)
            {
                return s_lines.ToList();
            }
        }
    }

    public static event Action? Changed;

    /// <summary>Starts <c>amql-cli train-loop &lt;arguments&gt;</c> for the run in <paramref name="runDirectory"/>.</summary>
    public static void Start(IReadOnlyList<string> arguments, string runDirectory)
    {
        if (IsActive)
        {
            throw new InvalidOperationException("A loop adapter run is going: let it finish or stop it first.");
        }
        Directory.CreateDirectory(runDirectory);
        lock (s_lines)
        {
            s_lines.Clear();
        }
        var cancel = new CancellationTokenSource();
        _cancel = cancel;
        RunDirectory = runDirectory;
        Message = null;
        State = LoopAdapterState.Running;
        Raise();
        _ = Task.Run(async () =>
        {
            int? exit = null;
            string? problem = null;
            try
            {
                exit = await CliRunner.RunAsync(new CliSettings(), LoopAdapterCommand.Command, arguments, Line, null, cancel.Token, machineProgress: false);
            }
            catch (OperationCanceledException)
            {
            }
            catch (Exception e)
            {
                problem = e.Message;
            }
            OnUi(() =>
            {
                _cancel = null;
                (State, Message) = exit switch
                {
                    0 => (LoopAdapterState.Finished, null),
                    3 => (LoopAdapterState.Aborted, "The abort rule stopped it: the gain at 2 passes was under the bar (the run folder's log says by how much)."),
                    4 => (LoopAdapterState.Paused, "Paused at the time limit: resume continues it."),
                    null when problem is null => (LoopAdapterState.Paused, "Stopped: resume continues from its last held-out check."),
                    _ => (LoopAdapterState.Failed, problem ?? $"amql-cli train-loop ended with exit code {exit}: {LastError()}"),
                };
                Raise();
            });
        });
    }

    /// <summary>Stops the process; the run continues from its last checkpoint (written at every held-out check).</summary>
    public static void Stop()
    {
        if (!IsActive)
        {
            throw new InvalidOperationException("No loop adapter run is going.");
        }
        _cancel?.Cancel();
    }

    private static void Line(string line)
    {
        lock (s_lines)
        {
            s_lines.Add(line);
            if (s_lines.Count > 600)
            {
                s_lines.RemoveRange(0, s_lines.Count - 600);
            }
        }
    }

    private static string LastError()
    {
        var lines = Lines;
        var errors = lines.Where(l => l.StartsWith("[stderr] ", StringComparison.Ordinal)).Select(l => l["[stderr] ".Length..])
            .Where(l => l.Length > 0 && !l.StartsWith("run 'amql-cli help'", StringComparison.Ordinal)).ToList();
        return string.Join(Environment.NewLine, errors.Count > 0 ? errors.TakeLast(5) : lines.TakeLast(5));
    }

    private static void OnUi(Action action)
    {
        if (Application.Current?.Dispatcher is { } d && !d.CheckAccess())
        {
            d.Invoke(action);
        }
        else
        {
            action();
        }
    }

    private static void Raise() => Changed?.Invoke();
}
