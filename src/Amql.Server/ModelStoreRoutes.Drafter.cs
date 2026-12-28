using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

// ── a new version of a container made in the server (a drafter run's promotion), and going back from it ──
//
// The same steps as an update committed through the store's routes (docs/server.md, "Updating a container in place"):
// the new files go into a version beside the served one, every model served from the container is put on it (a
// reload; a failure puts every one back on its old files), and the version it came from is kept for a while, so a
// revert to it is one call.

internal static partial class ModelStoreRoutes
{
    /// <summary>A served model's store container: its name and the version it is served from. Null when the model's
    /// files are not a store container (a path outside the store).</summary>
    internal static (string Name, int Version, string Dir)? StoreVersionOf(ServerSettings settings, string servedPath)
    {
        if (settings.ModelStore is not { } store)
        {
            return null;
        }
        string full = Path.GetFullPath(servedPath).TrimEnd('/', '\\');
        if (!string.Equals(Path.GetDirectoryName(full), Path.GetFullPath(store).TrimEnd('/', '\\'), StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }
        string folder = Path.GetFileName(full);
        string name = folder.Split('@')[0];
        var version = Versions(store, name).FirstOrDefault(v => string.Equals(Path.GetFullPath(v.Dir).TrimEnd('/', '\\'), full, StringComparison.OrdinalIgnoreCase));
        return version.Dir is null ? null : (name, version.Version, version.Dir);
    }

    /// <summary>
    /// Makes the next version of <paramref name="name"/> with <paramref name="fill"/> (given the new, empty folder's
    /// path; it must leave a container there), then puts every model served from the container on it, as an update
    /// does, always by a reload (never the in-place weight swap). The version served before is kept until <paramref name="keepPrevious"/> from now. Refused (409) unless
    /// <paramref name="expected"/> is still the container's current version. Answers the new version's number and
    /// folder with what the update did.
    /// </summary>
    internal static async Task<JsonObject> AddVersionAsync(HttpContext ctx, ModelRegistry registry, ServerSettings settings, string name,
        string expected, Action<string> fill, IReadOnlyCollection<string> changed, TimeSpan keepPrevious)
    {
        string store = Store(settings);
        CheckName(name);
        var gate = Locks.GetOrAdd(name, _ => new SemaphoreSlim(1, 1));
        await gate.WaitAsync(ctx.RequestAborted);
        try
        {
            string current = CurrentDir(store, name);
            if (!string.Equals(Path.GetFullPath(current).TrimEnd('/', '\\'), Path.GetFullPath(expected).TrimEnd('/', '\\'), StringComparison.OrdinalIgnoreCase))
            {
                throw new ApiException(409, $"'{name}' has a newer version ({current}) than the one this was made from ({expected})",
                    code: "container_changed", param: "name");
            }
            current.NotMicromodel(name);
            var users = UsersOf(registry, store, name);
            string final = NextVersionDir(store, name);
            try
            {
                fill(final);
                if (!File.Exists(Path.Combine(final, "index.json")))
                {
                    throw new InvalidOperationException("the new version holds no container");
                }
                if (!File.Exists(Path.Combine(final, Amql.Vindex3.ModelSettings.FileName)))
                {
                    Amql.Vindex3.ModelSettings.Carry(current, final);
                }
                // The record of the files' hashes goes on for what is the same; what changed is hashed again when read.
                string record = Amql.Vindex3.ContainerHashes.PathIn(final);
                if (File.Exists(record))
                {
                    foreach (var path in changed)
                    {
                        Amql.Vindex3.ContainerHashes.Store(record, path, null);
                    }
                }
            }
            catch
            {
                if (Directory.Exists(final))
                {
                    Directory.Delete(final, recursive: true);
                }
                throw;
            }
            SetRetained(store, Path.GetFileName(current), DateTimeOffset.UtcNow + keepPrevious);
            var result = new JsonObject
            {
                ["name"] = name,
                ["previous_version"] = Versions(store, name).First(v => v.Dir == current || Path.GetFullPath(v.Dir) == Path.GetFullPath(current)).Version,
                ["path"] = final,
                ["version"] = Versions(store, name).First(v => Path.GetFullPath(v.Dir) == Path.GetFullPath(final)).Version,
            };
            if (users.Count > 0)
            {
                var applied = await ApplyAsync(ctx, registry, name, final, users, u => Dropped(u.Spec, [], final), () =>
                {
                    Directory.Delete(final, recursive: true);
                    return Task.CompletedTask;
                }, reloadOnly: true);
                result["reloaded"] = applied.Reloaded;
                result["swapped"] = applied.Swapped;
                result["outage_ms"] = Math.Round(applied.HeldMs, 1);
                result["model_states"] = applied.States;
                ModelAdapters.Adopt(final, replace: false);
            }
            Sweep(registry, store, name, keep: final);
            ServerApp.Log($"store: '{name}' version {result["version"]} made in the server at {final}" +
                          (users.Count > 0 ? $"; {string.Join(", ", users.Select(u => u.Id))} put on it" : ""));
            return result;
        }
        finally
        {
            gate.Release();
        }
    }

    /// <summary>Puts the models served from <paramref name="name"/> back on version <paramref name="n"/>, as a commit
    /// with <c>revert_to</c> does.</summary>
    internal static Task<IResult> RevertToAsync(HttpContext ctx, ModelRegistry registry, ServerSettings settings, string name, int n)
    {
        using var number = JsonDocument.Parse(n.ToString(System.Globalization.CultureInfo.InvariantCulture));
        using var body = JsonDocument.Parse("{}");
        CurrentDir(Store(settings), name).NotMicromodel(name);
        return RevertAsync(ctx, registry, Store(settings), name, update: true, number.RootElement.Clone(), [], body.RootElement.Clone(), reloadOnly: true);
    }
}
