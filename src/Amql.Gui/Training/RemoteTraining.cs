using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Gui.Services;

namespace Amql.Gui.Training;

// The local mirror of a run on a remote server (docs/remote-training.md, "Studio"): <runs>/<name>/ holds remote.json,
// the log appended from the server's, and, once fetched, the result files, so everything that reads a run folder
// (TrainLogReader, TrainingProgress, TrainingRuns, train export) works on it unchanged. No UI; the tests compile it.

/// <summary>What a fetch of a remote run's results did.</summary>
public sealed record FetchOutcome(int Files, int Fetched, long Bytes, bool ContainerRewritten, string? Container);

public static class RemoteTraining
{
    /// <summary>
    /// Appends to the mirror's <c>train.log.jsonl</c> what the server's log holds beyond it (<c>/log?from=&lt;local length&gt;</c>).
    /// A server log shorter than the mirror's (the run was started again under the same name) replaces it. Answers the
    /// bytes written.
    /// </summary>
    public static async Task<ApiResult<long>> AppendLogAsync(ServerClient client, string run, string directory, CancellationToken cancel = default)
    {
        string path = Path.Combine(directory, TrainLog.FileName);
        long have = File.Exists(path) ? new FileInfo(path).Length : 0;
        var piece = await client.GetTrainingLogAsync(run, have, cancel);
        if (!piece.Ok)
        {
            return piece.Map(_ => 0L);
        }
        var value = piece.Value!;
        if (value.Length < have)
        {
            piece = await client.GetTrainingLogAsync(run, 0, cancel);
            if (!piece.Ok)
            {
                return piece.Map(_ => 0L);
            }
            Directory.CreateDirectory(directory);
            await File.WriteAllBytesAsync(path, piece.Value!.Bytes, cancel);
            return new ApiResult<long>(piece.Value.Bytes.Length, piece.Status, null, null, false);
        }
        if (value.Bytes.Length == 0)
        {
            return new ApiResult<long>(0, piece.Status, null, null, false);
        }
        Directory.CreateDirectory(directory);
        await using (var file = new FileStream(path, FileMode.Append, FileAccess.Write, FileShare.ReadWrite | FileShare.Delete))
        {
            await file.WriteAsync(value.Bytes, cancel);
        }
        return new ApiResult<long>(value.Bytes.Length, piece.Status, null, null, false);
    }

    /// <summary>
    /// Downloads the run's result files into the mirror, each resumable by <c>Range</c> (a <c>.part</c> file beside
    /// it until it is whole), <c>latest.json</c> last so a half-fetched checkpoint is never the latest. A file that is
    /// already here at its size is kept (the small JSON files are fetched again: they change as the run goes). Then
    /// <c>run.json</c>'s container is pointed at the local container of the same name, when <paramref name="localContainer"/>
    /// finds one, so <c>train export … --bake</c> runs here.
    /// </summary>
    public static async Task<ApiResult<FetchOutcome>> FetchResultsAsync(ServerClient client, string run, string directory,
        Func<string, string?> localContainer, Action<string>? say = null, CancellationToken cancel = default)
    {
        var appended = await AppendLogAsync(client, run, directory, cancel);
        if (!appended.Ok)
        {
            return appended.Map(_ => (FetchOutcome)null!);
        }
        var listing = await client.GetTrainingFilesAsync(run, cancel);
        if (!listing.Ok)
        {
            return listing.Map(_ => (FetchOutcome)null!);
        }
        string root = Path.GetFullPath(directory);
        var files = listing.Value!
            .Where(f => !string.Equals(f.Path, TrainLog.FileName, StringComparison.OrdinalIgnoreCase))     // mirrored above
            .OrderBy(f => f.Path.EndsWith(".json", StringComparison.OrdinalIgnoreCase) ? 1 : 0)
            .ThenBy(f => string.Equals(f.Path, TrainingRuns.LatestFile, StringComparison.OrdinalIgnoreCase) ? 1 : 0)
            .ToList();
        int fetched = 0;
        long bytes = 0;
        foreach (var f in files)
        {
            string target = Path.GetFullPath(Path.Combine(root, f.Path.Replace('/', Path.DirectorySeparatorChar)));
            if (!target.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
            {
                return new ApiResult<FetchOutcome>(null, 0, $"the server listed a file outside the run: {f.Path}", null, false);
            }
            bool small = f.Path.EndsWith(".json", StringComparison.OrdinalIgnoreCase);
            if (!small && File.Exists(target) && new FileInfo(target).Length == f.Bytes)
            {
                continue;
            }
            string part = target + ".part";
            if (small || (File.Exists(part) && new FileInfo(part).Length > f.Bytes))
            {
                File.Delete(part);
            }
            say?.Invoke($"Fetching {f.Path} ({f.Bytes:N0} bytes)…");
            var got = await client.DownloadTrainingFileAsync(run, f.Path, part, cancel);
            if (!got.Ok)
            {
                return got.Map(_ => (FetchOutcome)null!) with { Error = $"{f.Path}: {got.Error}" };
            }
            if (got.Value != f.Bytes && !small)
            {
                return new ApiResult<FetchOutcome>(null, 0, $"{f.Path} arrived with {got.Value:N0} bytes, not the {f.Bytes:N0} the server listed", null, false);
            }
            File.Move(part, target, overwrite: true);
            fetched++;
            bytes += got.Value;
        }
        var (rewritten, container) = RewriteRunJson(directory, localContainer);
        return new ApiResult<FetchOutcome>(new FetchOutcome(files.Count, fetched, bytes, rewritten, container), 200, null, null, false);
    }

    /// <summary>
    /// Points <c>run.json</c>'s <c>container</c> (the server's path) at the local container with the same folder name,
    /// keeping the server's as <c>remoteContainer</c>. Answers whether it was rewritten, and the container it names.
    /// </summary>
    public static (bool Rewritten, string? Container) RewriteRunJson(string directory, Func<string, string?> localContainer)
    {
        string path = Path.Combine(directory, TrainingRuns.RunFile);
        JsonObject? run;
        try
        {
            run = File.Exists(path) ? JsonNode.Parse(File.ReadAllText(path)) as JsonObject : null;
        }
        catch (Exception e) when (e is IOException or JsonException)
        {
            return (false, null);
        }
        if (run?["container"] is not JsonValue v || !v.TryGetValue<string>(out var remote) || remote.Length == 0)
        {
            return (false, null);
        }
        string name = ContainerName(remote);
        if (localContainer(name) is not { Length: > 0 } local)
        {
            return (false, remote);
        }
        if (string.Equals(local, remote, StringComparison.Ordinal))
        {
            return (false, local);
        }
        run["remoteContainer"] ??= remote;
        run["container"] = local;
        File.WriteAllText(path, run.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        return (true, local);
    }

    /// <summary>
    /// A remote run's weights into its server's model store (<c>POST …/bake</c>): <see cref="TrainingResult.UpdateModel"/>
    /// stages an update of the container it trained and commits it as an update, so models served from it are given the
    /// new weights; <see cref="TrainingResult.NewModel"/> writes a new container named <see cref="RemoteRunLink.NewModel"/>.
    /// Answers whether it worked and what to tell the person. Never throws for the server's refusals.
    /// </summary>
    public static async Task<(bool Ok, string Text)> BakeAsync(ServerClient client, RemoteRunLink link, TrainingResult result, bool best,
        string serverLabel, CancellationToken cancel = default)
    {
        string? @as = result == TrainingResult.NewModel ? link.NewModel : null;
        if (result == TrainingResult.NewModel && string.IsNullOrWhiteSpace(@as))
        {
            return (false, "The new model has no name for the server's store.");
        }
        var baked = await client.BakeTrainingAsync(link.Run, link.Container, @as, best, cancel);
        if (!baked.Ok)
        {
            return (false, $"{serverLabel} did not bake the run: {baked.Error}");
        }
        var b = baked.Value!;
        if (!b.Staged)
        {
            return (true, $"{serverLabel} has a new model in its store, {b.Name}, made from the trained weights; {link.Container} is unchanged.");
        }
        var commit = await client.CommitUploadAsync(b.Name, b.Files, replace: true, cancel, update: true);
        if (!commit.Ok)
        {
            return (false, $"{serverLabel} wrote the trained weights as an update of {b.Name} but did not put it in place: {commit.Error}. " +
                           $"The update stays staged on the server (commit it, or delete it with DELETE /amql/containers/{b.Name}/upload).");
        }
        var c = commit.Value!;
        return (true, $"{b.Name} on {serverLabel} now holds the trained weights" +
                      (c.Reloaded.Count > 0 ? $"; {string.Join(", ", c.Reloaded)} serve them now." : "."));
    }

    /// <summary>A container path's folder name, whichever kind of separator the server's machine uses.</summary>
    public static string ContainerName(string path)
    {
        string trimmed = path.TrimEnd('/', '\\');
        int cut = trimmed.LastIndexOfAny(['/', '\\']);
        return cut < 0 ? trimmed : trimmed[(cut + 1)..];
    }

    /// <summary>The first <c>&lt;folder&gt;/&lt;name&gt;</c> that is a container (it has index.json), or null.</summary>
    public static string? LocalContainer(string name, IEnumerable<string> folders)
    {
        foreach (var folder in folders.Where(f => !string.IsNullOrWhiteSpace(f)).Distinct(StringComparer.OrdinalIgnoreCase))
        {
            string candidate = Path.Combine(folder, name);
            if (File.Exists(Path.Combine(candidate, "index.json")))
            {
                return Path.GetFullPath(candidate);
            }
        }
        return null;
    }
}
