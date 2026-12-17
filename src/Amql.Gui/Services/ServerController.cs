using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Net.Http;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

public enum ServerState
{
    Stopped,
    Starting,
    Running,
    Stopping,
    Failed,

    /// <summary>A server this app did not start answers on the port: it can be watched, and stopped
    /// when it runs on this machine and says which process it is (<see cref="ServerController.ExternalProcessId"/>).</summary>
    External,
}

/// <summary>
/// Starts and stops amql-server for the app. The models and settings of a
/// <see cref="ServerProfile"/> become a --config file and flags; the server's
/// own output is read only to follow its start-up (which model is loading,
/// when it listens) and kept in a short buffer for diagnosing a failure. What
/// the server is doing once it runs comes from its /amql/status endpoint.
/// Properties change on the UI thread.
/// </summary>
public sealed class ServerController : INotifyPropertyChanged
{
    private const int MaxConsoleLines = 600;

    public static ServerController Instance { get; } = new();

    private readonly LinkedList<string> _console = new();
    private Process? _process;
    private bool _stopping;
    private ServerState _state = ServerState.Stopped;
    private string _detail = "Not running";
    private string? _loadingModel;
    private int _modelsLoaded, _modelsTotal;
    private int? _externalPid;
    private DateTime _externalStartTime;

    private ServerController()
    {
    }

    public event PropertyChangedEventHandler? PropertyChanged;

    /// <summary>A new line of server output arrived (UI thread).</summary>
    public event Action<string>? ConsoleLine;

    public ServerState State
    {
        get => _state;
        private set
        {
            if (Set(ref _state, value))
            {
                OnPropertyChanged(nameof(IsRunning));
                OnPropertyChanged(nameof(IsBusy));
                OnPropertyChanged(nameof(CanStart));
                OnPropertyChanged(nameof(CanStop));
            }
        }
    }

    /// <summary>One line saying what the server is doing, for a status pill.</summary>
    public string Detail { get => _detail; private set => Set(ref _detail, value); }

    public string? LoadingModel { get => _loadingModel; private set => Set(ref _loadingModel, value); }

    public int ModelsLoaded { get => _modelsLoaded; private set => Set(ref _modelsLoaded, value); }

    public int ModelsTotal { get => _modelsTotal; private set => Set(ref _modelsTotal, value); }

    public bool IsRunning => State is ServerState.Running or ServerState.External;

    public bool IsBusy => State is ServerState.Starting or ServerState.Stopping;

    public bool CanStart => State is ServerState.Stopped or ServerState.Failed;

    public bool CanStop => State is ServerState.Running or ServerState.Starting
                           || (State == ServerState.External && ExternalProcessId is not null);

    /// <summary>The process of a server started outside the app, when it runs on this machine: what
    /// <see cref="StopAsync"/> ends. Null for a server elsewhere, or one too old to say its pid.</summary>
    public int? ExternalProcessId
    {
        get => _externalPid;
        private set
        {
            if (Set(ref _externalPid, value))
            {
                OnPropertyChanged(nameof(CanStop));
            }
        }
    }

    /// <summary>The URL clients reach the running server at.</summary>
    public string BaseUrl { get; private set; } = AppSettings.Current.Server.BaseUrl;

    public string ApiKey { get; private set; } = AppSettings.Current.Server.ApiKey;

    public int? ProcessId => _process is { HasExited: false } p ? p.Id : null;

    public DateTime? StartedAt { get; private set; }

    /// <summary>The command line of the last start, for the Advanced view.</summary>
    public string LastCommandLine { get; private set; } = string.Empty;

    public IReadOnlyList<string> ConsoleSnapshot()
    {
        lock (_console)
        {
            return _console.ToList();
        }
    }

    /// <summary>Looks for a server already answering on the profile's port (one started
    /// outside the app, or left running) and adopts it for watching.</summary>
    public async Task DetectExternalAsync(ServerProfile profile)
    {
        if (State != ServerState.Stopped)
        {
            return;
        }
        if (await ServerClient.IsHealthyAsync(profile.BaseUrl, profile.ApiKey))
        {
            BaseUrl = profile.BaseUrl;
            ApiKey = profile.ApiKey;
            var local = await LocalServerProcessAsync(profile);
            _externalStartTime = local?.StartTime ?? default;
            ExternalProcessId = local?.Id;
            State = ServerState.External;
            Detail = ExternalProcessId is { } pid
                ? $"Running on port {profile.Port} (started outside AMQL Studio, process {pid})"
                : $"Running on port {profile.Port} (started outside AMQL Studio)";
        }
    }

    /// <summary>The process of the server answering at the profile's address, when it is on this machine:
    /// it names its host and pid at <c>/amql/system</c>, and the process must be running here as amql-server
    /// (or under dotnet, from a build).</summary>
    private static async Task<(int Id, DateTime StartTime)?> LocalServerProcessAsync(ServerProfile profile)
    {
        try
        {
            var system = await new ServerClient(profile.BaseUrl, profile.ApiKey).GetSystemAsync();
            if (!system.Ok || system.Value is not { ProcessId: { } pid } host
                || !string.Equals(host.Host, Environment.MachineName, StringComparison.OrdinalIgnoreCase))
            {
                return null;
            }
            using var process = Process.GetProcessById(pid);
            string name = process.ProcessName;
            if (!name.Equals(ToolLocator.Server, StringComparison.OrdinalIgnoreCase)
                && !name.Equals("Amql.Server", StringComparison.OrdinalIgnoreCase)
                && !name.Equals("dotnet", StringComparison.OrdinalIgnoreCase))
            {
                return null;
            }
            return (pid, process.StartTime);
        }
        catch (Exception e) when (e is ArgumentException or InvalidOperationException or Win32Exception or HttpRequestException)
        {
            return null;    // gone, not ours to see, or the server does not say
        }
    }

    /// <summary>Forgets an external server (it keeps running).</summary>
    public void Detach()
    {
        if (State == ServerState.External)
        {
            ExternalProcessId = null;
            State = ServerState.Stopped;
            Detail = "Not running";
        }
    }

    /// <summary>Ends a server this app did not start, by the process it reported when detected. The process
    /// must still be the one seen then (same start time), so a reused pid is never killed.</summary>
    private async Task StopExternalAsync()
    {
        if (ExternalProcessId is not { } pid)
        {
            return;
        }
        string detail = Detail;
        State = ServerState.Stopping;
        Detail = "Stopping…";
        try
        {
            Process? process;
            try
            {
                process = Process.GetProcessById(pid);
            }
            catch (ArgumentException)
            {
                process = null;     // already gone
            }
            if (process is not null)
            {
                using (process)
                {
                    if (process.StartTime != _externalStartTime)
                    {
                        throw new InvalidOperationException(
                            $"Process {pid} is no longer the server that was detected; nothing was stopped.");
                    }
                    if (!process.HasExited)
                    {
                        process.Kill(entireProcessTree: true);
                    }
                    await process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(10));
                }
            }
        }
        catch (Exception e) when (e is InvalidOperationException or TimeoutException or Win32Exception)
        {
            if (await ServerClient.IsHealthyAsync(BaseUrl, ApiKey))
            {
                State = ServerState.External;
                Detail = detail;
                throw new InvalidOperationException(e is Win32Exception
                    ? $"Could not stop process {pid}: {e.Message}. It may run as another user or as administrator."
                    : $"Could not stop process {pid}: {e.Message}", e);
            }
        }
        ExternalProcessId = null;
        State = ServerState.Stopped;
        Detail = "Stopped";
    }

    public async Task StartAsync(ServerProfile profile)
    {
        if (!CanStart)
        {
            return;
        }
        var models = profile.Models.Where(m => m.Enabled && Directory.Exists(m.Path)).ToList();
        if (models.Count == 0 && !profile.Cluster.AcceptJoins)
        {
            throw new InvalidOperationException("Choose at least one model to load (or accept cluster joins, under Clusters, to start with none).");
        }
        if (models.GroupBy(m => m.EffectiveId, StringComparer.Ordinal).FirstOrDefault(g => g.Count() > 1) is { } dup)
        {
            throw new InvalidOperationException($"Two models are both called '{dup.Key}'. Give one of them a different name.");
        }
        if (await ServerClient.IsHealthyAsync(profile.BaseUrl, profile.ApiKey))
        {
            throw new InvalidOperationException(
                $"Something is already answering on port {profile.Port}. Stop it, or choose another port under Advanced.");
        }

        var tool = ToolLocator.Require(ToolLocator.Server);
        // The cluster key goes in the environment, never on the command line (which the page shows and the OS lists).
        var (psi, commandLine) = ServerLaunch.StartInfo(tool.FileName, tool.PrefixArguments, tool.WorkingDirectory,
            models.Count > 0 ? ServerLaunch.WriteConfig(models, AppSettings.Folder) : null, profile, AppSettings.Folder);
        LastCommandLine = commandLine;

        lock (_console)
        {
            _console.Clear();
        }
        _stopping = false;
        BaseUrl = profile.BaseUrl;
        ApiKey = profile.ApiKey;
        ModelsTotal = models.Count;
        ModelsLoaded = 0;
        LoadingModel = null;
        State = ServerState.Starting;
        Detail = "Starting…";
        Append("> " + LastCommandLine);

        var process = new Process { StartInfo = psi, EnableRaisingEvents = true };
        process.OutputDataReceived += (_, e) => OnOutput(e.Data);
        process.ErrorDataReceived += (_, e) => OnOutput(e.Data);
        process.Exited += (_, _) => Dispatch(() => OnExited(process));
        try
        {
            process.Start();
        }
        catch (Exception e)
        {
            State = ServerState.Failed;
            Detail = $"Could not start: {e.Message}";
            throw;
        }
        _process = process;
        StartedAt = DateTime.Now;
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();
        OnPropertyChanged(nameof(ProcessId));
    }

    public async Task StopAsync()
    {
        if (State == ServerState.External)
        {
            await StopExternalAsync();
            return;
        }
        if (_process is not { } process || !CanStop)
        {
            return;
        }
        _stopping = true;
        State = ServerState.Stopping;
        Detail = "Stopping…";
        try
        {
            if (!process.HasExited)
            {
                process.Kill(entireProcessTree: true);
            }
            await process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(10));
        }
        catch (Exception e) when (e is InvalidOperationException or TimeoutException or Win32Exception)
        {
            // already gone, or will be shortly; Exited finishes the state change
        }
        if (State == ServerState.Stopping)
        {
            OnExited(process);
        }
    }

    /// <summary>Kills the server synchronously, for app shutdown.</summary>
    public void StopNow()
    {
        try
        {
            if (_process is { HasExited: false } p)
            {
                _stopping = true;
                p.Kill(entireProcessTree: true);
            }
        }
        catch (Exception e) when (e is InvalidOperationException or Win32Exception)
        {
            // exiting anyway
        }
    }

    private void OnExited(Process process)
    {
        if (!ReferenceEquals(process, _process))
        {
            return;
        }
        int? code = null;
        try
        {
            code = process.ExitCode;
        }
        catch (InvalidOperationException)
        {
            // no exit code available
        }
        _process = null;
        StartedAt = null;
        LoadingModel = null;
        OnPropertyChanged(nameof(ProcessId));
        if (_stopping)
        {
            State = ServerState.Stopped;
            Detail = "Stopped";
            return;
        }
        State = ServerState.Failed;
        Detail = LastError() is { } error
            ? $"Stopped unexpectedly: {error}"
            : $"Stopped unexpectedly (exit code {code})";
    }

    /// <summary>The most useful line of output for a failure: the last error-looking one.</summary>
    private string? LastError()
    {
        var lines = ConsoleSnapshot();
        return lines.LastOrDefault(l =>
                   l.Contains("error", StringComparison.OrdinalIgnoreCase) ||
                   l.Contains("exception", StringComparison.OrdinalIgnoreCase) ||
                   l.Contains("needs", StringComparison.OrdinalIgnoreCase) ||
                   l.Contains("cannot", StringComparison.OrdinalIgnoreCase) ||
                   l.Contains("unknown", StringComparison.OrdinalIgnoreCase))
               ?? lines.LastOrDefault(l => !l.StartsWith('>'));
    }

    private void OnOutput(string? line)
    {
        if (line is null)
        {
            return;
        }
        Dispatch(() =>
        {
            Append(line);
            // Start-up milestones (see src/Amql.Server/Program.cs).
            if (line.StartsWith("loading ", StringComparison.Ordinal) && line.Contains(" from ", StringComparison.Ordinal))
            {
                LoadingModel = line["loading ".Length..line.IndexOf(" from ", StringComparison.Ordinal)];
                Detail = $"Loading {LoadingModel} ({ModelsLoaded + 1} of {ModelsTotal})…";
            }
            else if (LoadingModel is { } id && line.TrimStart().StartsWith(id + ":", StringComparison.Ordinal) && State == ServerState.Starting
                     && !line.Contains("note:", StringComparison.Ordinal))
            {
                ModelsLoaded++;
            }
            else if (State == ServerState.Starting && line.StartsWith("  ", StringComparison.Ordinal) && line.TrimStart() is var t
                     && t.IndexOf(": ", StringComparison.Ordinal) is > 0 and var colon
                     && !t.StartsWith("note", StringComparison.Ordinal) && !t[..colon].Contains(' '))
            {
                // Before a model loads, its 4-bit copy may be built ("  id: quantising …").
                Detail = $"Preparing {t[..colon]}: {t[(colon + 2)..]}";
            }
            else if ((line.TrimStart().StartsWith("gpu:", StringComparison.Ordinal) || line.TrimStart().StartsWith("cuda:", StringComparison.Ordinal)) && State == ServerState.Starting)
            {
                Detail = "Preparing the GPU…";
            }
            else if (line.StartsWith("listening on ", StringComparison.Ordinal))
            {
                LoadingModel = null;
                ModelsLoaded = ModelsTotal;
                State = ServerState.Running;
                Detail = $"Running on port {new Uri(BaseUrl).Port}";
            }
        });
    }

    private void Append(string line)
    {
        lock (_console)
        {
            _console.AddLast(line);
            while (_console.Count > MaxConsoleLines)
            {
                _console.RemoveFirst();
            }
        }
        ConsoleLine?.Invoke(line);
    }

    private static void Dispatch(Action action) => UiThread.Run(action);

    private bool Set<T>(ref T field, T value, [CallerMemberName] string? name = null)
    {
        if (EqualityComparer<T>.Default.Equals(field, value))
        {
            return false;
        }
        field = value;
        OnPropertyChanged(name);
        return true;
    }

    private void OnPropertyChanged([CallerMemberName] string? name = null) =>
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));
}
