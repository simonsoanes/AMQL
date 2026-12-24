using System.IO;
using System.Net.Http;
using System.Net.Http.Headers;
using Amql.Gui.Classify;
using Amql.Gui.Model;
using Amql.Gui.Run;
using Amql.Gui.Services;
using Amql.Persona;

namespace Amql.Gui.Persona;

/// <summary>The Persona page's settings, kept in Studio's settings file: the form as last left.</summary>
public sealed class PersonaPageSettings
{
    /// <summary>The container looked at.</summary>
    public string Model { get; set; } = "";

    /// <summary>The spec file edited (empty for a new spec).</summary>
    public string SpecPath { get; set; } = "";

    public PersonaPageMode Mode { get; set; } = PersonaPageMode.Set;

    /// <summary>The profile shown (Measured, and the poles on Set).</summary>
    public string Profile { get; set; } = "";

    /// <summary>Compare's second profile.</summary>
    public string OtherProfile { get; set; } = "";

    /// <summary>Where profiles are written; empty for Studio's workspace's <c>profiles</c> folder.</summary>
    public string ProfilesFolder { get; set; } = "";

    /// <summary>The judge's server: a ClassifierServers id (this computer's, a remote one) or <c>url</c>.</summary>
    public string JudgeServer { get; set; } = "";

    /// <summary>The address typed when <see cref="JudgeServer"/> is <c>url</c>.</summary>
    public string JudgeUrl { get; set; } = "";

    /// <summary>The judge model; empty for the largest the server lists (section 9's default).</summary>
    public string JudgeModel { get; set; } = "";

    /// <summary>Where the actions run: empty for this computer, else a remote server's id.</summary>
    public string RunOn { get; set; } = "";

    /// <summary>Profile with <c>--quick</c>.</summary>
    public bool Quick { get; set; }

    /// <summary>The data file Flag scores.</summary>
    public string FlagData { get; set; } = "";

    /// <summary>Keep a server's run (its uploaded inputs and results) after its results are fetched; off: deleted.</summary>
    public bool KeepRemoteRuns { get; set; }

    public string ProfilesFolderOrDefault => ProfilesFolder.Trim().Length > 0 ? ProfilesFolder.Trim() : Path.Combine(ToolLocator.Workspace, "profiles");
}

/// <summary>What <see cref="PersonaSession.ListJudgeModelsAsync"/> found.</summary>
public sealed record JudgeModels(IReadOnlyList<ListedModel> Models, ListedModel? Largest, string Info);

/// <summary>
/// Runs the Persona page's commands for both front ends: here (amql-cli in a child process, the judge's key in its
/// environment) or on a connected server (the spec's folder uploaded, the action started on the server's container,
/// its output followed, its result fetched). One at a time. Computes nothing about the persona itself.
/// </summary>
public sealed class PersonaSession
{
    private static readonly HttpClient Http = new() { Timeout = TimeSpan.FromSeconds(15) };

    public static PersonaSession Instance { get; } = new();

    private readonly List<string> _output = new();
    private CancellationTokenSource? _cancel;

    public static PersonaPageSettings Saved => AppSettings.Current.Persona;

    /// <summary>The page's history, beside Studio's settings.</summary>
    public static PersonaHistory History { get; } = new(Path.Combine(AppSettings.Folder, PersonaHistory.FileName));

    public bool Running { get; private set; }

    /// <summary>What is running ("persona measure on qwen…"), or the last thing that ran.</summary>
    public string Status { get; private set; } = "Nothing run yet";

    public IReadOnlyList<string> Output
    {
        get
        {
            lock (_output)
            {
                return _output.ToList();
            }
        }
    }

    /// <summary>Raised on the UI thread when <see cref="Running"/> or <see cref="Status"/> changes.</summary>
    public event Action? Changed;

    /// <summary>Raised on the UI thread for each output line.</summary>
    public event Action<string>? OutputLine;

    /// <summary>The judge chosen on the page: its address and model, and the key Studio holds for that server (never
    /// shown, never on a command line). Null when no server is chosen.</summary>
    public static (JudgeChoice Choice, string? Key)? Judge(PersonaPageSettings s)
    {
        if (TrainingJudge(s.JudgeServer, s.JudgeUrl) is not { } server)
        {
            return null;
        }
        return (new JudgeChoice(server.Url, s.JudgeModel.Trim().Length > 0 ? s.JudgeModel.Trim() : null), server.ApiKey);
    }

    private static (string Url, string? ApiKey)? TrainingJudge(string id, string url) =>
        string.IsNullOrWhiteSpace(id) && string.IsNullOrWhiteSpace(url) ? null
        : ClassifierServers.Resolve(id, url) is { } r ? (r.Url, r.ApiKey is { Length: > 0 } ? r.ApiKey : ClassifierServers.KeyFor(r.Url)) : null;

    /// <summary>
    /// The chat models a judge's server lists, and the one the CLI takes when none is named: the largest by a reported
    /// parameter count, else a reported size, else the size in its id (ServerModels.Largest, the CLI's own rule). Never
    /// throws: a server that cannot be reached gives an empty list and says so.
    /// </summary>
    public static async Task<JudgeModels> ListJudgeModelsAsync(PersonaPageSettings s, CancellationToken cancel = default)
    {
        if (TrainingJudge(s.JudgeServer, s.JudgeUrl) is not { } server)
        {
            return new JudgeModels([], null, "Choose the judge's server (this computer's, a connected one, or an address) to list its models.");
        }
        try
        {
            using var request = new HttpRequestMessage(HttpMethod.Get, server.Url.TrimEnd('/') + "/v1/models");
            if (server.ApiKey is { Length: > 0 } key)
            {
                request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", key);
            }
            using var response = await Http.SendAsync(request, cancel).ConfigureAwait(false);
            string text = await response.Content.ReadAsStringAsync(cancel).ConfigureAwait(false);
            if (!response.IsSuccessStatusCode)
            {
                return new JudgeModels([], null, $"{server.Url} answered {(int)response.StatusCode}: type the model's name, or check the server and refresh.");
            }
            var models = ServerModels.Parse(text).Where(m => m.Chats).ToList();
            if (models.Count == 0)
            {
                return new JudgeModels([], null, $"{server.Url} serves no chat model. Load one there, then refresh.");
            }
            var (largest, reason) = ServerModels.Largest(models);
            return new JudgeModels(models, largest, $"With no model chosen, the CLI takes {largest.Id}: {reason}.");
        }
        catch (Exception e) when (e is HttpRequestException or TaskCanceledException or OperationCanceledException or InvalidOperationException or UriFormatException)
        {
            string why = e is TaskCanceledException or OperationCanceledException ? "it did not answer in 15 s" : e.Message;
            return new JudgeModels([], null, $"{server.Url} could not be reached ({why}). Type the model's name, or check the server and refresh.");
        }
    }

    /// <summary>Runs <c>amql-cli persona …</c> here. Returns the exit code (1 is an answer: a failing measure table).</summary>
    public async Task<int> RunLocalAsync(List<string> arguments, string? judgeKey, string what)
    {
        Begin(what, PersonaCommands.CommandLine(arguments));
        try
        {
            var env = judgeKey is { Length: > 0 } ? new Dictionary<string, string> { [PersonaCommands.JudgeKeyVariable] = judgeKey } : null;
            int exit = await Task.Run(() => CliRunner.RunAsync(new CliSettings(), PersonaCommands.Command, arguments, Line, null, _cancel!.Token,
                machineProgress: false, environment: env));
            End(exit is 0 or 1 ? $"{what}: done" + (exit == 1 ? " (the table has a failing row)" : "") : $"{what}: amql-cli exited with code {exit}");
            return exit;
        }
        catch (OperationCanceledException)
        {
            End($"{what}: stopped");
            return -1;
        }
        catch (Exception e) when (e is InvalidOperationException or IOException)
        {
            Line(e.Message);
            End($"{what}: could not run ({e.Message})");
            return -1;
        }
    }

    /// <summary>
    /// Runs one of <see cref="PersonaCommands.RemoteCommands"/> on <paramref name="server"/>: uploads every file the spec
    /// names, with the spec's paths rewritten to them (and <paramref name="data"/> for flag), starts the action on the
    /// store's container named like <paramref name="container"/>, follows its output, and fetches what it wrote: the
    /// action's output to where a local run writes it, everything else under <c>&lt;into&gt;/.remote/&lt;run&gt;/</c> with its
    /// tree kept (<see cref="PersonaCommands.LocalPlace"/>). Nothing else on this computer is touched. The server's run is
    /// deleted once fetched unless <paramref name="keepRun"/>. A judge on this computer is refused (a server elsewhere
    /// cannot reach it, and this computer's key is never sent). Returns the local files, or null when it did not finish.
    /// </summary>
    public async Task<List<string>?> RunRemoteAsync(RemoteServer server, List<string> localArguments, string container, string? specPath,
        string? data, JudgeChoice? judge, string? judgeKey, string into, string what, bool keepRun = false)
    {
        var (command, arguments) = PersonaCommands.Remote(localArguments);
        Begin(what + " on " + server.Label, $"POST /amql/persona-runs (persona {command} {string.Join(' ', arguments)})");
        if (judge is not null && (PersonaCommands.IsLoopback(judge.Server) || ClassifierServers.IdOf(judge.Server) == ClassifierServers.LocalId))
        {
            End($"{what}: the judge is on this computer ({judge.Server}), which {server.Label} cannot reach: choose a judge server it can (a connected server or an address)");
            return null;
        }
        var client = server.Client;
        string run = $"persona-{command}-{DateTime.Now:yyyyMMdd-HHmmss}";
        var token = _cancel!.Token;
        PersonaUpload? upload = null;
        string? hubToken = null;
        try
        {
            if (specPath is { Length: > 0 } && command != "profile")
            {
                upload = PersonaCommands.Upload(specPath);
                if (upload.Problems.Count > 0)
                {
                    foreach (var p in upload.Problems)
                    {
                        Line(p);
                    }
                    End($"{what}: the spec's files cannot be sent ({upload.Problems[0]})");
                    return null;
                }
                foreach (var (file, relative) in upload.Files)
                {
                    Line($"sending {relative}…");
                    var put = await client.PutPersonaInputAsync(run, relative, file, token);
                    if (!put.Ok)
                    {
                        End($"{what}: {server.Label} did not take {relative}: {put.Error}");
                        return null;
                    }
                }
            }
            if (command == "flag")
            {
                if (data is not { Length: > 0 } || !Amql.Hf.Datasets.DataFiles.Exists(data))
                {
                    End($"{what}: choose the data file to flag");
                    return null;
                }
                if (Amql.Hf.Datasets.DataFiles.IsRemote(data))
                {
                    // The server streams the dataset from the Hub itself: its name goes, not its rows.
                    hubToken = server.HubToken;
                    Line($"naming {data} to {server.Label} (it streams the dataset from the Hub{(hubToken is null ? "" : ", read with your Hugging Face token")})…");
                    var named = await client.PutPersonaDatasetAsync(run, data, hubToken, token);
                    if (!named.Ok)
                    {
                        End($"{what}: {server.Label} cannot read {data}: {named.Error}" + (named.Code == "dataset_unreadable"
                            ? " (for a gated or private dataset, turn on \"Send my Hugging Face token\" for the server, or set HF_TOKEN where it runs)" : ""));
                        return null;
                    }
                    Line($"{named.Value!.Dataset}: {named.Value.Files} file(s) at {named.Value.Commit[..Math.Min(12, named.Value.Commit.Length)]}, streamed by the server, not stored");
                }
                else
                {
                var put = await client.PutPersonaInputAsync(run, data.EndsWith(".gz", StringComparison.OrdinalIgnoreCase) ? "data.jsonl.gz" : "data.jsonl", data, token);
                if (!put.Ok)
                {
                    End($"{what}: {server.Label} did not take the data: {put.Error}");
                    return null;
                }
                }
            }
            else if (command == "profile")
            {
                // A profile needs no spec: the run's folder is made by an empty marker.
                string marker = Path.Combine(Path.GetTempPath(), "amql-persona-profile.txt");
                await File.WriteAllTextAsync(marker, "profile\n", token);
                await client.PutPersonaInputAsync(run, "profile.txt", marker, token);
            }
            string storeName = PersonaCommands.ModelName(container);
            var started = await client.StartPersonaRunAsync(run, command, storeName, arguments, judge?.Text, judgeKey, token, hubToken);
            if (!started.Ok)
            {
                End($"{what}: {server.Label} did not start it: {started.Error}");
                return null;
            }
            long from = 0;
            PersonaRemoteRun? info = started.Value;
            while (true)
            {
                var output = await client.GetPersonaOutputAsync(run, from, token);
                if (output.Ok && output.Value is { } o)
                {
                    foreach (var line in o.Lines)
                    {
                        Line(line);
                    }
                    from = o.Next;
                }
                var state = await client.GetPersonaRunAsync(run, token);
                if (state.Ok)
                {
                    info = state.Value;
                }
                if (info is { Going: false })
                {
                    break;
                }
                await Task.Delay(1000, token);
            }
            if (info?.State != "finished")
            {
                End($"{what} on {server.Label}: {info?.State ?? "unknown"}{(info?.Message is { } m ? " (" + m + ")" : "")}");
                return null;
            }
            var files = await client.GetPersonaFilesAsync(run, token);
            if (!files.Ok)
            {
                End($"{what}: {server.Label} did not list the results: {files.Error}");
                return null;
            }
            string runFolder = PersonaCommands.RemoteRunFolder(into, run);
            var local = new List<string>();
            bool all = true;
            foreach (var f in files.Value ?? [])
            {
                if (PersonaCommands.LocalPlace(localArguments, storeName, f.Path, runFolder) is not { } target)
                {
                    Line($"skipped {f.Path}: not a plain relative path");
                    all = false;
                    continue;
                }
                Directory.CreateDirectory(Path.GetDirectoryName(target)!);
                // Fetched beside its place first, so a failed fetch leaves what was there before.
                string partial = target + ".fetching";
                if (File.Exists(partial))
                {
                    File.Delete(partial);       // an earlier fetch's leftovers: never resumed into
                }
                var got = await client.DownloadPersonaFileAsync(run, f.Path, partial, token);
                if (got.Ok && File.Exists(partial))
                {
                    File.Move(partial, target, overwrite: true);
                    local.Add(target);
                    Line($"fetched {f.Path} → {target}");
                }
                else
                {
                    if (File.Exists(partial)) File.Delete(partial);
                    Line($"could not fetch {f.Path}: {got.Error}");
                    all = false;
                }
            }
            if (all && !keepRun)
            {
                var deleted = await client.DeletePersonaRunAsync(run, token);
                Line(deleted.Ok ? $"deleted the run {run} on {server.Label}" : $"could not delete the run {run} on {server.Label}: {deleted.Error}");
            }
            End(all ? $"{what} on {server.Label}: done" : $"{what} on {server.Label}: done, but not every result was fetched (the run {run} is kept there)");
            return local;
        }
        catch (OperationCanceledException)
        {
            _ = client.StopPersonaRunAsync(run);
            End($"{what}: stopped");
            return null;
        }
        catch (Exception e) when (e is IOException or PersonaSpecException or HttpRequestException or ArgumentException or UnauthorizedAccessException)
        {
            End($"{what}: {e.Message}");
            return null;
        }
        finally
        {
            upload?.Dispose();
        }
    }

    /// <summary>Stops what is running (the local process tree, or the server's run).</summary>
    public void Stop() => _cancel?.Cancel();

    private void Begin(string what, string commandLine)
    {
        if (Running)
        {
            throw new InvalidOperationException("a persona command is already running: wait for it, or stop it");
        }
        _cancel = new CancellationTokenSource();
        lock (_output)
        {
            _output.Clear();
        }
        Running = true;
        Status = what + "…";
        UiThread.Run(() => Changed?.Invoke());
        Line("> " + commandLine);
    }

    private void End(string status)
    {
        Running = false;
        Status = status;
        Line(status);
        UiThread.Run(() => Changed?.Invoke());
    }

    private void Line(string line)
    {
        lock (_output)
        {
            _output.Add(line);
            if (_output.Count > 5000)
            {
                _output.RemoveRange(0, _output.Count - 5000);
            }
        }
        UiThread.Run(() => OutputLine?.Invoke(line));
    }
}
