namespace Amql.Vindex3;

/// <summary>
/// What a server keeps inside a container's folder beside the model itself, and which of it goes where:
/// <list type="bullet">
/// <item><c>adapters/models/&lt;model id&gt;/</c>: the adapters given to one model over the API, and its dynamic
/// adapters. (The other folders of <c>adapters/</c>, which <c>index.json</c> lists, are built into the container and run
/// for every model served from it.) They go with the container when it is sent, backed up or published.</item>
/// <item><c>kv-cache/</c>: paged-out prompt state. It never leaves the machine, and neither does the text of requests
/// and replies that dynamic adapters may keep.</item>
/// <item><c>file-hashes.json</c> (<see cref="ContainerHashes"/>): the hashes of the files on this disk. It stays here too.</item>
/// </list>
/// A container made from another (folded, pruned, quantised, …) has other weights, so it takes neither.
/// </summary>
public static class ContainerState
{
    /// <summary>The folder of adapters given to the container's models over the API, one folder a model id.</summary>
    public static readonly string ModelAdaptersFolder = Path.Combine(Adapters, Models);

    /// <summary>The folder of paged-out prompt state.</summary>
    public const string KvCacheFolder = "kv-cache";

    /// <summary>The name in <c>adapters/</c> that no built-in adapter may have.</summary>
    public const string Models = "models";

    private const string Adapters = "adapters";
    private const string DynamicFolder = "dynamic-adapters";

    /// <summary>Whether a file's path in a container ('/' or '\' separated) is the model's own: not a server's state.</summary>
    public static bool IsModel(string relative)
    {
        var parts = Parts(relative);
        return !IsLocal(parts) && !IsAdded(parts);
    }

    /// <summary>Whether a file of a container goes with it to another machine: the model and its adapters, but not
    /// prompt state or file hashes, nor what dynamic adapters recorded of requests and replies, nor half-written files.</summary>
    public static bool Travels(string relative)
    {
        var parts = Parts(relative);
        if (IsLocal(parts))
        {
            return false;
        }
        if (!IsAdded(parts))
        {
            return true;
        }
        if (parts.Any(p => p.EndsWith(".unpacked", StringComparison.OrdinalIgnoreCase) || p.EndsWith(".partial", StringComparison.OrdinalIgnoreCase)) ||
            parts[^1].EndsWith(".tmp", StringComparison.OrdinalIgnoreCase) || parts[^1].EndsWith(".zip", StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }
        // adapters/models/<id>/dynamic-adapters/…: the registry and the versions' weights, not candidates, prompts or logs.
        return parts.Length < 5 || !Same(parts[3], DynamicFolder) ||
            !(Same(parts[4], "candidates") || Same(parts[4], "rejected-runs") || Same(parts[4], "counts") ||
              Same(parts[^1], "prefix.json") || parts[^1].EndsWith(".jsonl", StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>The files (full paths) of the model itself, for a container made from this one.</summary>
    public static IEnumerable<string> ModelFiles(string container) =>
        Directory.EnumerateFiles(container, "*", SearchOption.AllDirectories).Where(f => IsModel(Path.GetRelativePath(container, f)));

    /// <summary>
    /// The folder that keeps the adapters given to a container's models: <c>&lt;container&gt;/adapters/models</c>. The
    /// versions an update makes of a served container (<c>name@2</c>, …) share the one of the plain name, so an update
    /// neither moves nor loses them.
    /// </summary>
    public static string ModelAdaptersRoot(string container)
    {
        string full = Path.GetFullPath(container).TrimEnd('/', '\\');
        string name = Path.GetFileName(full);
        int at = name.LastIndexOf('@');
        if (at > 0 && int.TryParse(name.AsSpan(at + 1), out int version) && version > 1 && Path.GetDirectoryName(full) is { } parent)
        {
            full = Path.Combine(parent, name[..at]);
        }
        return Path.Combine(full, ModelAdaptersFolder);
    }

    private static bool IsAdded(string[] parts) => parts.Length > 2 && Same(parts[0], Adapters) && Same(parts[1], Models);

    /// <summary>What describes this machine only: saved prompt state, and the record of file hashes (or one half-written).</summary>
    private static bool IsLocal(string[] parts) => Same(parts[0], KvCacheFolder) ||
        (parts.Length == 1 && parts[0].StartsWith(ContainerHashes.FileName, StringComparison.OrdinalIgnoreCase));

    private static string[] Parts(string relative) => relative.Replace('\\', '/').Split('/');

    private static bool Same(string a, string b) => a.Equals(b, StringComparison.OrdinalIgnoreCase);
}
