using Amql.Gui.Services;

namespace Amql.Gui.Classify;

/// <summary>
/// The servers a classifier can be on, from what Studio knows: this computer's server when Studio runs one, each
/// remote server added with Connect to remote server, and an address typed in. No UI: the Classify page, the Train
/// page's classification card and both text-UI pages list the same choices. Keys are read only when a choice is
/// resolved, and go to amql-cli in its environment, never on a command line.
/// </summary>
public static class ClassifierServers
{
    /// <summary>The choice for this computer's server.</summary>
    public const string LocalId = ClassifierServerList.LocalId;

    /// <summary>The choice for an address typed in.</summary>
    public const string UrlId = ClassifierServerList.UrlId;

    /// <summary>This computer's server (when Studio runs one), each remote server Studio knows, and last "a URL" (id <c>url</c>).</summary>
    public static IReadOnlyList<(string Id, string Label)> Choices() => Choices(null);

    /// <summary><see cref="Choices()"/>, keeping this computer's server in the list when <paramref name="keep"/> is it
    /// though it is not running, so a saved choice still shows.</summary>
    public static IReadOnlyList<(string Id, string Label)> Choices(string? keep) =>
        ClassifierServerList.Choices(Local(), ServerController.Instance.IsRunning, Remotes(), keep);

    /// <summary>The address and key of a choice from <see cref="Choices()"/>, or of anything starting http:// or https://
    /// (taken as an address with no key). Null for <c>url</c>, an unknown id or nothing.</summary>
    public static (string Url, string? ApiKey)? Resolve(string idOrUrl) => ClassifierServerList.Resolve(idOrUrl, Local(), Remotes());

    /// <summary>The address and key of a choice, or of the typed address when the choice is <c>url</c>.</summary>
    public static (string Url, string? ApiKey)? Resolve(string? id, string? typedUrl) =>
        id == UrlId
            ? RemoteServer.NormalizeUrl(typedUrl ?? "", out _) is { } url ? (url, null) : null
            : Resolve(id ?? "");

    /// <summary>The choice whose address is <paramref name="url"/>, or null.</summary>
    public static string? IdOf(string url) => ClassifierServerList.IdOf(url, Local(), Remotes());

    /// <summary>The key Studio holds for a server at <paramref name="url"/> (this computer's or a remote one), or null.</summary>
    public static string? KeyFor(string url) => IdOf(url) is { } id ? Resolve(id)?.ApiKey : null;

    private static KnownServer Local()
    {
        var c = ServerController.Instance;
        return new KnownServer(LocalId, "This computer's server", c.BaseUrl, () => c.ApiKey);
    }

    private static IEnumerable<KnownServer> Remotes() =>
        RemoteServers.All.Select(r => new KnownServer(r.Settings.Id, r.Label, r.Settings.Url, () => r.Key));
}
