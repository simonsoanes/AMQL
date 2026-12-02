namespace Amql.Inference.Distributed;

/// <summary>
/// A membership's folder for the pages of its saved marks (docs/tensor-parallel.md, "KV paging
/// across nodes"): one per membership (and one for a coordinator's own part) under a root, named
/// <c>{lineage}~{model}~{cluster}~n{node}</c>. It holds a <c>.live</c> file opened exclusively for
/// the membership's life, so a folder whose owner has gone (a crash, a restart) can be told from a
/// live one by anyone. Removed when the membership ends; a node removes stale folders of the same
/// lineage and model when it joins again, and every stale folder older than a day when it starts.
/// </summary>
internal sealed class TpPages : IDisposable
{
    private const string LiveFile = ".live";
    private readonly FileStream _live;

    private TpPages(string folder, FileStream live)
    {
        Folder = folder;
        _live = live;
    }

    public string Folder { get; }

    /// <summary>Where pages go when no root is given: a folder under the system's temp folder.</summary>
    public static string DefaultRoot => Path.Combine(Path.GetTempPath(), "amql-tp-pages");

    public static string Root(string? root) => Path.GetFullPath(string.IsNullOrEmpty(root) ? DefaultRoot : root);

    /// <summary>The start of the folder names of a lineage's memberships for a model.</summary>
    public static string Prefix(string? lineage, string? model) => $"{Safe(lineage)}~{Safe(model)}~";

    /// <summary>Creates the membership's folder and holds it live.</summary>
    public static TpPages Open(string? root, string? lineage, string? model, Guid cluster, int node)
    {
        string folder = Path.Combine(Root(root), $"{Prefix(lineage, model)}{cluster:N}~n{node}");
        Directory.CreateDirectory(folder);
        var live = new FileStream(Path.Combine(folder, LiveFile), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
        return new TpPages(folder, live);
    }

    /// <summary>Removes the folders of the lineage's earlier memberships for the model that nobody holds
    /// any more (a restarted coordinator's or node's); the number removed.</summary>
    public static int CleanStale(string? root, string? lineage, string? model, Action<string>? log)
    {
        string prefix = Prefix(lineage, model);
        return Remove(root, dir => Path.GetFileName(dir).StartsWith(prefix, StringComparison.Ordinal), "a stale membership's", log);
    }

    /// <summary>Removes every folder nobody holds that has not changed for <paramref name="age"/>.</summary>
    public static int Sweep(string? root, TimeSpan age, Action<string>? log)
    {
        var before = DateTime.UtcNow - age;
        return Remove(root, dir => Directory.GetLastWriteTimeUtc(dir) < before, $"an unused (over {age.TotalHours:F0} h)", log);
    }

    private static int Remove(string? root, Func<string, bool> which, string what, Action<string>? log)
    {
        string at;
        try
        {
            at = Root(root);
            if (!Directory.Exists(at))
            {
                return 0;
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException)
        {
            return 0;
        }
        int removed = 0;
        foreach (string dir in SafeDirectories(at))
        {
            try
            {
                if (!Path.GetFileName(dir).Contains('~') || !which(dir) || IsLive(dir))
                {
                    continue;
                }
                Directory.Delete(dir, recursive: true);
                removed++;
                log?.Invoke($"tp: removed {what} page folder {dir}");
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                // Held or going: left for the next time.
            }
        }
        return removed;
    }

    private static string[] SafeDirectories(string at)
    {
        try
        {
            return Directory.GetDirectories(at);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return [];
        }
    }

    /// <summary>Whether a membership holds the folder (its <c>.live</c> file is open).</summary>
    public static bool IsLive(string dir)
    {
        string file = Path.Combine(dir, LiveFile);
        if (!File.Exists(file))
        {
            return false;
        }
        try
        {
            using var probe = new FileStream(file, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
            return false;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return true;
        }
    }

    private static string Safe(string? text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return "-";
        }
        var chars = text.Select(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '_' or '.' ? c : '_').ToArray();
        return new string(chars, 0, Math.Min(chars.Length, 48));
    }

    /// <summary>Lets the folder go and removes it with every page in it.</summary>
    public void Dispose()
    {
        _live.Dispose();
        try
        {
            Directory.Delete(Folder, recursive: true);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Not live any more: the next join or start removes it.
        }
    }
}
