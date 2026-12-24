namespace Amql.Gui.Services;

/// <summary>The remote servers this app manages (saved in <see cref="AppSettings.RemoteServers"/>), each with its
/// runtime object, kept for the app's life. <see cref="Changed"/> fires when one is added, renamed or removed.</summary>
public static class RemoteServers
{
    private static readonly Dictionary<string, RemoteServer> Live = new(StringComparer.Ordinal);

    public static event Action? Changed;

    public static IReadOnlyList<RemoteServer> All => AppSettings.Current.RemoteServers.Select(Get).ToList();

    public static RemoteServer Get(RemoteServerSettings settings)
    {
        if (!Live.TryGetValue(settings.Id, out var server))
        {
            server = new RemoteServer(settings, AppSettings.Folder, AppSettings.Current.Save);
            Live[settings.Id] = server;
        }
        return server;
    }

    public static RemoteServer? Find(string id) =>
        AppSettings.Current.RemoteServers.FirstOrDefault(s => s.Id == id) is { } settings ? Get(settings) : null;

    /// <summary>Saves a new remote server and answers it.</summary>
    public static RemoteServer Add(string name, string url, string key, bool sendHfToken = false)
    {
        var settings = new RemoteServerSettings { SendHfToken = sendHfToken };
        AppSettings.Current.RemoteServers.Add(settings);
        var server = Get(settings);
        server.Update(name, url, key);
        Changed?.Invoke();
        return server;
    }

    public static void Update(RemoteServer server, string name, string url, string key, bool? sendHfToken = null)
    {
        if (sendHfToken is { } send)
        {
            server.Settings.SendHfToken = send;   // saved by the Update below
        }
        server.Update(name, url, key);
        Changed?.Invoke();
    }

    /// <summary>Forgets a server: nothing on it changes.</summary>
    public static void Remove(RemoteServer server)
    {
        AppSettings.Current.RemoteServers.RemoveAll(s => s.Id == server.Settings.Id);
        Live.Remove(server.Settings.Id);
        SecretStore.Forget(server.Settings.ProtectedKey, AppSettings.Folder);
        AppSettings.Current.Save();
        Changed?.Invoke();
    }
}
