using System.Text.Json.Serialization;

namespace Amql.Gui.Services;

/// <summary>An amql-server on another machine, as saved: a name, its URL and its API key (kept as
/// <see cref="SecretStore"/> keeps secrets, never in clear), and its own cluster partners, just as this machine's
/// server has them, so a model on it can run across servers the same way.</summary>
public sealed class RemoteServerSettings
{
    /// <summary>Stable across renames: the page and the key's file are found by it.</summary>
    public string Id { get; set; } = Guid.NewGuid().ToString("N")[..12];

    public string Name { get; set; } = string.Empty;

    /// <summary>The server's base URL, without <c>/v1</c>: <c>http://10.0.0.2:8000</c>.</summary>
    public string Url { get; set; } = string.Empty;

    /// <summary>The API key (<c>--api-key</c>) as <see cref="SecretStore"/> keeps it; null when the server has none.</summary>
    public string? ProtectedKey { get; set; }

    /// <summary>The servers it runs models across. Only <see cref="ClusterSettings.Servers"/> is used: whether it accepts
    /// joins, its listen address and key are set on its own machine.</summary>
    public ClusterSettings Cluster { get; set; } = new();

    /// <summary>Whether runs on it that stream a Hugging Face dataset are sent this computer's Hugging Face token
    /// (HF_TOKEN, HUGGING_FACE_HUB_TOKEN or the huggingface-cli login), so it reads gated and private datasets as you
    /// can, with no token set where it runs. Off by default: the token leaves this computer only when this is on.</summary>
    public bool SendHfToken { get; set; }

    [JsonIgnore]
    public string Label => string.IsNullOrWhiteSpace(Name) ? Url : Name.Trim();
}

/// <summary>What a check of a server's URL and key found, for the connect dialog.</summary>
/// <param name="Reachable">It answered at all.</param>
/// <param name="Manageable">It lets this machine change it: its API key is set and was given (a server with none
/// is managed only from its own machine).</param>
public sealed record ConnectionCheck(bool Reachable, bool Manageable, string Message, int Models, bool HasStore);

/// <summary>
/// A remote server while the app runs: its client and its cluster model (the same <see cref="ClusterModel"/> the
/// Server page uses for this machine's server, over the remote server's API and its own list of partners). No UI.
/// </summary>
public sealed class RemoteServer
{
    private readonly string _secretFolder;
    private readonly Action _save;
    private string? _key;
    private bool _keyRead;

    public RemoteServer(RemoteServerSettings settings, string secretFolder, Action save)
    {
        Settings = settings;
        _secretFolder = secretFolder;
        _save = save;
        Cluster = new ClusterModel(settings.Cluster, () => Client, secretFolder, save)
        {
            NoServer = $"{settings.Label} does not answer at {settings.Url}.",
            ProbeFromHere = false,
        };
    }

    public RemoteServerSettings Settings { get; }

    public ClusterModel Cluster { get; }

    public string Label => Settings.Label;

    /// <summary>A client over the saved URL and key.</summary>
    public ServerClient Client => new(Settings.Url, Key ?? "");

    /// <summary>The Hugging Face token to send with a run that streams a dataset: this computer's, when
    /// <see cref="RemoteServerSettings.SendHfToken"/> is on and one is set; else null (the server reads with its own).</summary>
    public string? HubToken => Settings.SendHfToken ? Amql.Hf.Datasets.HfDatasets.Token() : null;

    /// <summary>The API key in clear, read once from the store.</summary>
    public string? Key
    {
        get
        {
            if (!_keyRead)
            {
                _key = SecretStore.Unprotect(Settings.ProtectedKey, _secretFolder);
                _keyRead = true;
            }
            return _key;
        }
    }

    /// <summary>The key's file name where there is no DPAPI.</summary>
    public static string KeyFileName(string id) => $"remote-{id}.key";

    /// <summary>Saves a new name, URL and key (an empty key: none).</summary>
    public void Update(string name, string url, string key)
    {
        Settings.Name = name.Trim();
        Settings.Url = url;
        Settings.ProtectedKey = key.Length == 0 ? null : SecretStore.Protect(key, _secretFolder, KeyFileName(Settings.Id));
        _key = key.Length == 0 ? null : key;
        _keyRead = true;
        _save();
    }

    /// <summary>The URL as the client wants it: http:// added when no scheme is given, a trailing <c>/v1</c> and slash
    /// taken off; null and the reason when it is not an http(s) URL.</summary>
    public static string? NormalizeUrl(string text, out string? problem)
    {
        problem = null;
        string url = text.Trim();
        if (url.Length == 0)
        {
            problem = "Give the server's address, such as http://10.0.0.2:8000";
            return null;
        }
        if (!url.Contains("://", StringComparison.Ordinal))
        {
            url = "http://" + url;
        }
        url = url.TrimEnd('/');
        if (url.EndsWith("/v1", StringComparison.OrdinalIgnoreCase))
        {
            url = url[..^3].TrimEnd('/');
        }
        if (!Uri.TryCreate(url, UriKind.Absolute, out var uri) || uri.Scheme is not ("http" or "https") || uri.Host.Length == 0)
        {
            problem = "That is not an http:// or https:// address";
            return null;
        }
        return url;
    }

    /// <summary>Asks a server whether it answers, the key is right and it may be managed from here.</summary>
    public static async Task<ConnectionCheck> CheckAsync(ServerClient client, CancellationToken cancel = default)
    {
        var models = await client.GetModelInfosAsync(cancel);
        if (!models.Ok)
        {
            return models.Status switch
            {
                0 => new ConnectionCheck(false, false, $"No answer: {models.Error}", 0, false),
                401 => new ConnectionCheck(true, false, "The server refused the key: give its API key (--api-key) exactly.", 0, false),
                _ => new ConnectionCheck(true, false, $"The server answered with an error: {models.Error}", 0, false),
            };
        }
        int count = models.Value!.Count;
        var store = await client.GetStoreAsync(cancel);
        if (store.Code == "management_needs_api_key")
        {
            return new ConnectionCheck(true, false,
                $"Connected ({count} model{(count == 1 ? "" : "s")}), but the server has no API key, so it lets only its own machine change it. " +
                "Start it with --api-key to manage it from here; until then it can be watched but not changed.", count, false);
        }
        bool hasStore = store.Ok;
        string storeText = store.Ok ? $"model store at {store.Value!.Store}"
            : store.Code == "no_model_store" ? "no model store (start it with --model-store <folder> to send models to it)"
            : store.RouteMissing ? "an older build without a model store or host monitoring"
            : $"model store: {store.Error}";
        return new ConnectionCheck(true, true, $"Connected: {count} model{(count == 1 ? "" : "s")}, {storeText}.", count, hasStore);
    }
}
