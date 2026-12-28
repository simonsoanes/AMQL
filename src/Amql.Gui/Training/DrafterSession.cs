using System.Globalization;
using System.IO;
using System.Text.Json.Nodes;
using Amql.Gui.Services;

namespace Amql.Gui.Training;

/// <summary>
/// The drafter run on the Drafter page: started on a server (this computer's own or a remote one), followed every few
/// seconds into its folder here (<see cref="DrafterRuns"/>), measured once its training has finished, and promoted only
/// when that was asked for and the gate passed. Pause, resume, stop, measure, promote, delete and roll back are the
/// page's buttons. One run is shown at a time; a pipeline's drafter stage runs through it too.
///
/// <para>Everything here is on the UI thread; <see cref="Changed"/> is raised on it.</para>
/// </summary>
public sealed class DrafterSession
{
    private static readonly TimeSpan Poll = TimeSpan.FromSeconds(3);

    public static DrafterSession Instance { get; } = new();

    private int _generation;

    /// <summary>The run's folder here; null when none is shown.</summary>
    public string? Directory { get; private set; }

    public DrafterRunRecord? Record { get; private set; }

    public DrafterRunInfo? Info => Record?.Status;

    /// <summary>What went wrong, in words; null when nothing.</summary>
    public string? Message { get; private set; }

    /// <summary>The run shown is being followed: it trains, is measured or is to be measured or promoted.</summary>
    public bool IsActive { get; private set; }

    /// <summary>The server the run shown is on, by name.</summary>
    public string? ServerName => Record?.ServerLabel;

    public event Action? Changed;

    private void Raise() => Changed?.Invoke();

    /// <summary>Where drafter runs started from the page on its own are kept: the chosen folder, else beside the training runs.</summary>
    public static string Folder =>
        AppSettings.Current.Drafter.Folder is { Length: > 0 } chosen ? chosen
        : Path.Combine(Path.GetDirectoryName(TrainingTools.RunsFolder.TrimEnd('/', '\\')) ?? TrainingTools.RunsFolder, "drafter-runs");

    /// <summary>A client of the server a run goes to (empty for this computer's own); null with the reason when there is none.</summary>
    public static (ServerClient? Client, string Label, string? Problem) ServerFor(string target)
    {
        if (target.Trim().Length == 0)
        {
            return ServerController.Instance.IsRunning
                ? (ServerClient.ForRunningServer(), "This computer's server", null)
                : (null, "This computer's server", "this computer's server is not running: start it on the Server page, with the model loaded.");
        }
        return RemoteServers.Find(target.Trim()) is { } server
            ? (server.Client, server.Label, null)
            : (null, "a remote server", "the server chosen is no longer in the list of remote servers.");
    }

    /// <summary>A new run folder for the page on its own, named after the model and the time.</summary>
    public static string NewDirectory(string folder, string model, DateTime now)
    {
        string stem = DrafterRuns.RunName("drafter-" + RemoteTraining.ContainerName(model.Trim()) + "-" + now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture));
        if (stem.Length > 64)
        {
            stem = stem[^64..].TrimStart('-', '.');
        }
        return Path.Combine(folder, TrainingRuns.Free(folder, stem));
    }

    /// <summary>
    /// Starts a run with the form's settings in <paramref name="directory"/> (its name is the run's name on the server),
    /// then follows it. It is measured once it has finished; it is promoted only with
    /// <paramref name="promoteIfGatePasses"/> (a pipeline stage that asks for it) and a passing gate. Returns the problem, or null.
    /// </summary>
    public async Task<string?> StartAsync(DrafterSettings form, string directory, bool promoteIfGatePasses)
    {
        if (IsActive)
        {
            return $"The Drafter page is following {Record?.Run}: let it end, or stop it first.";
        }
        if (form.Problems() is { Count: > 0 } problems)
        {
            return string.Join(Environment.NewLine, problems);
        }
        var (client, label, problem) = ServerFor(form.Target);
        if (client is null)
        {
            return problem;
        }
        if (DrafterRuns.IsRun(directory))
        {
            return $"{directory} already holds a drafter run.";
        }
        string run = DrafterRuns.RunName(directory);
        var started = await client.StartDrafterRunAsync(run, form.RequestBody());
        if (!started.Ok)
        {
            return started.RouteMissing ? $"{label} has no drafter runs (it is older than this Studio): update it."
                : $"{label} did not start the run: {started.Error}";
        }
        var record = new DrafterRunRecord
        {
            Target = form.Target.Trim(), ServerLabel = label, Run = run, Model = form.Model.Trim(), Started = DateTime.Now,
            MeasureWhenFinished = true, PromoteIfGatePasses = promoteIfGatePasses, Info = started.Value,
        };
        try
        {
            DrafterRuns.Write(directory, record);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return $"The run started on {label} as {run}, but its folder here could not be written: {e.Message}";
        }
        Follow(directory, record);
        return null;
    }

    /// <summary>Shows a run folder, and follows it again when it reads as still going (or with a step left to take).</summary>
    public void Show(string directory)
    {
        var record = DrafterRuns.Read(directory) ?? throw new InvalidOperationException($"{directory} holds no drafter run.");
        Follow(directory, record);
    }

    /// <summary>Lets go of the run shown (it carries on on its server).</summary>
    public void Close()
    {
        Interlocked.Increment(ref _generation);
        Directory = null;
        Record = null;
        Message = null;
        IsActive = false;
        Raise();
    }

    private void Follow(string directory, DrafterRunRecord record)
    {
        int generation = Interlocked.Increment(ref _generation);
        Directory = directory;
        Record = record;
        Message = null;
        IsActive = true;
        Raise();
        UiThread.Run(() => _ = FollowLoopAsync(generation, directory, record));
    }

    private async Task FollowLoopAsync(int generation, string directory, DrafterRunRecord record)
    {
        try
        {
            while (generation == _generation)
            {
                var (client, _, problem) = ServerFor(record.Target);
                DrafterAction action;
                if (client is null)
                {
                    record.Problem = "It cannot be followed: " + problem;
                    action = DrafterAction.Failed;
                }
                else
                {
                    action = await DrafterDriver.LookAsync(client, record).ConfigureAwait(true);
                }
                if (generation != _generation)
                {
                    return;
                }
                Save(directory, record);
                bool more = action is DrafterAction.Wait or DrafterAction.Measure or DrafterAction.Promote
                            || record.Status is { Going: true };
                if (!more)
                {
                    IsActive = false;
                    Raise();
                    return;
                }
                Raise();
                await Task.Delay(Poll).ConfigureAwait(true);
            }
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            if (generation == _generation)
            {
                IsActive = false;
                Message = "Following the run stopped: " + e.Message;
                Raise();
            }
        }
    }

    private void Save(string directory, DrafterRunRecord record)
    {
        try
        {
            DrafterRuns.Write(directory, record);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Message = $"Its folder here could not be written: {e.Message}";
        }
    }

    // ── the page's buttons ──────────────────────────────────────────────────

    private async Task<string?> Act(Func<ServerClient, string, Task<ApiResult<JsonObject>>> call, string what, bool follow = true)
    {
        if (Record is not { } record || Directory is not { } dir)
        {
            return "No drafter run is shown.";
        }
        var (client, label, problem) = ServerFor(record.Target);
        if (client is null)
        {
            return problem;
        }
        var r = await call(client, record.Run);
        if (!r.Ok)
        {
            return $"{label} did not {what}: {r.Error}";
        }
        if (r.Value is { Count: > 0 } info && info["state"] is not null)
        {
            record.Info = info;
        }
        record.Problem = null;
        Save(dir, record);
        if (follow)
        {
            Follow(dir, record);
        }
        else
        {
            Raise();
        }
        return null;
    }

    public Task<string?> PauseAsync() => Act((c, run) => c.PauseDrafterRunAsync(run), "pause the run");

    public Task<string?> ResumeAsync(string? hfToken) => Act((c, run) => c.ResumeDrafterRunAsync(run, hfToken), "resume the run");

    public Task<string?> StopAsync() => Act((c, run) => c.StopDrafterRunAsync(run), "stop the run");

    /// <summary>Asks for the run's measure now (it is also asked for by itself once the training finishes).</summary>
    public Task<string?> MeasureAsync() => Act((c, run) => c.MeasureDrafterRunAsync(run), "start the measure");

    /// <summary>Promotes the run's drafter: a new store version of the served container on this node only, and a reload
    /// of the model. The server refuses it unless the measure passed the gate.</summary>
    public async Task<string?> PromoteAsync()
    {
        if (Record is not { } record)
        {
            return "No drafter run is shown.";
        }
        string? problem = await Act(async (c, run) =>
        {
            var p = await c.PromoteDrafterRunAsync(run);
            if (p.Ok && record.Info is { } info)
            {
                info["promotion"] = p.Value!.DeepClone();
                info["state"] = "promoted";
                return new ApiResult<JsonObject>(info, p.Status, null, null, false);
            }
            return p;
        }, "promote the drafter", follow: false);
        if (problem is not null && Directory is { } dir)
        {
            // A reload that failed was rolled back (422 promotion_rolled_back): the run's status says so; read it again.
            Follow(dir, record);
        }
        return problem;
    }

    /// <summary>Deletes the run on its server (its folder here stays, with what was last seen).</summary>
    public async Task<string?> DeleteAsync()
    {
        if (Record is not { } record)
        {
            return "No drafter run is shown.";
        }
        var (client, label, problem) = ServerFor(record.Target);
        if (client is null)
        {
            return problem;
        }
        var r = await client.DeleteDrafterRunAsync(record.Run);
        if (!r.Ok)
        {
            return $"{label} did not delete the run: {r.Error}";
        }
        record.Problem = $"Deleted on {label}: what is shown is as it was last seen.";
        if (Directory is { } dir)
        {
            Save(dir, record);
        }
        Interlocked.Increment(ref _generation);
        IsActive = false;
        Raise();
        return null;
    }

    /// <summary>Rolls the model back to the store version a drafter promotion replaced. Answers the server's words, or the problem.</summary>
    public static async Task<(string? Done, string? Problem)> RollbackAsync(string target, string model)
    {
        var (client, label, problem) = ServerFor(target);
        if (client is null)
        {
            return (null, problem);
        }
        var r = await client.RollbackDrafterAsync(model.Trim());
        return r.Ok
            ? ($"{model} on {label} is back on version {DrafterRunInfo.Text(r.Value!["version"]) ?? "?"} of its container.", null)
            : (null, $"{label} did not roll back the drafter: {r.Error}");
    }
}
