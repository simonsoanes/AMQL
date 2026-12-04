using System.Globalization;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

/// <summary>
/// The Server page's cluster section without its UI (docs/tensor-parallel.md, "The GUI"), shared by the
/// window and the terminal view: the saved list of other servers and what the probe says of each, a
/// model's run across servers (the distribution built from ticks, its preview, Apply), each distributed
/// model's state with its actions, and this server's own part (accepting joins, the key, capacity).
/// <para>Every call to the server goes through <see cref="ServerClient"/>; errors are shown as the server
/// words them. Routes an older server lacks (probe, plan, retry) turn off what needs them, with the
/// reason, and the rest keeps working. Used from one thread (the UI's); nothing here blocks.</para>
/// </summary>
public sealed class ClusterModel
{
    /// <summary>The key's file name where there is no DPAPI (see <see cref="SecretStore"/>).</summary>
    public const string KeyFileName = "cluster-key";

    public const string NoProbe = "this server's version has no cluster probe";
    public const string NoPlan = "this server's version has no cluster plan preview";
    public const string NoRetry = "this server's version has no cluster retry";
    public const string NotRunning = "Start the server first: clusters are managed through it.";

    private readonly Func<ServerClient?> _client;
    private readonly string _secretFolder;
    private readonly Action _save;
    private Dictionary<string, NodeProbe> _probes = new(StringComparer.OrdinalIgnoreCase);
    private bool _refreshing;

    /// <param name="client">The client for the server the page manages, or null while none runs.</param>
    /// <param name="secretFolder">Where the key's file goes on a system without DPAPI.</param>
    /// <param name="save">Saves the settings after a change.</param>
    public ClusterModel(ClusterSettings settings, Func<ServerClient?> client, string secretFolder, Action save)
    {
        Settings = settings;
        _client = client;
        _secretFolder = secretFolder;
        _save = save;
    }

    public ClusterSettings Settings { get; }

    /// <summary>What is said when the server cannot be reached: <see cref="NotRunning"/> for this machine's own server,
    /// which the user starts; a remote server's says it does not answer.</summary>
    public string NoServer { get; init; } = NotRunning;

    /// <summary>Something shown changed (after a refresh, a probe, an action).</summary>
    public event Action? Changed;

    /// <summary>Why cluster features are off, as the last refresh found: no server, or the server's own reason (no CUDA
    /// device: <c>cluster_not_available</c>); null when they are on or not yet known.</summary>
    public string? Unavailable { get; private set; }

    /// <summary>The last refresh's error, as the server worded it.</summary>
    public string? RefreshError { get; private set; }

    public ClusterInfo? Info { get; private set; }

    /// <summary>Every model the server lists.</summary>
    public IReadOnlyList<ServerModelInfo> Models { get; private set; } = [];

    /// <summary>The models with a distribution.</summary>
    public IReadOnlyList<ServerModelInfo> Distributed => Models.Where(m => m.Cluster is not null).ToList();

    public IReadOnlyDictionary<string, NodeProbe> Probes => _probes;

    public bool Probing { get; private set; }

    /// <summary>This server's AMQL build, as its last probe reported it (every node must run the same).</summary>
    public string? Build { get; private set; }

    /// <summary>The last probe's error, as the server worded it (not a node's: those are in <see cref="Probes"/>).</summary>
    public string? ProbeError { get; private set; }

    /// <summary>Set once the server has shown it has no probe route; the probe is then off with this reason.</summary>
    public string? ProbeUnsupported { get; private set; }

    /// <summary>Set once the server has shown it has no plan route: Apply still works, without a preview.</summary>
    public string? PlanUnsupported { get; private set; }

    /// <summary>Set once the server has shown it has no retry route: Retry loads the model instead.</summary>
    public string? RetryUnsupported { get; private set; }

    // ── refresh ─────────────────────────────────────────────────────────────

    /// <summary>Reads the models and this host's clusters (polled at the page's rate). Overlapping calls are skipped.</summary>
    public async Task RefreshAsync(CancellationToken cancel = default)
    {
        if (_refreshing)
        {
            return;
        }
        _refreshing = true;
        try
        {
            var client = _client();
            if (client is null)
            {
                Unavailable = NoServer;
                Info = null;
                Models = [];
                RefreshError = null;
                return;
            }
            var models = await client.GetModelInfosAsync(cancel);
            var cluster = await client.GetClusterAsync(cancel);
            if (models.Ok)
            {
                Models = models.Value!;
            }
            if (cluster.Ok)
            {
                Info = cluster.Value;
                Unavailable = null;
                RefreshError = models.Error;
            }
            else if (cluster.Status == 501 || cluster.Code == "cluster_not_available")
            {
                Info = null;
                Unavailable = cluster.Error;
                RefreshError = models.Error;
            }
            else if (cluster.RouteMissing)
            {
                Info = null;
                Unavailable = "this server's version has no clusters: rebuild amql-server";
                RefreshError = null;
            }
            else
            {
                Unavailable = cluster.Status == 0 ? NoServer : null;
                RefreshError = cluster.Error;
            }
        }
        finally
        {
            _refreshing = false;
            Changed?.Invoke();
        }
    }

    // ── other servers ───────────────────────────────────────────────────────

    /// <summary>A problem with a node address, or null when it is host:port.</summary>
    /// <summary>The address as host:port: a pasted scheme (<c>http://</c>, <c>tcp://</c>) and a trailing slash dropped,
    /// since the node endpoint speaks its own protocol, not a URL's.</summary>
    public static string NormaliseAddress(string address)
    {
        string a = address.Trim();
        int scheme = a.IndexOf("://", StringComparison.Ordinal);
        if (scheme > 0)
        {
            a = a[(scheme + 3)..];
        }
        return a.TrimEnd('/');
    }

    public static string? ValidateAddress(string address)
    {
        string a = NormaliseAddress(address);
        int colon = a.LastIndexOf(':');
        if (a.Length == 0)
        {
            return "Enter the server's cluster address as host:port (its --cluster-listen port).";
        }
        if (colon <= 0 || !int.TryParse(a[(colon + 1)..], NumberStyles.None, CultureInfo.InvariantCulture, out int port) || port is < 1 or > 65535)
        {
            return $"'{a}' is not host:port. Give the port the other server accepts cluster joins on (its --cluster-listen), such as 10.0.0.2:7100.";
        }
        if (a.Any(char.IsWhiteSpace))
        {
            return $"'{a}' has a space in it.";
        }
        return null;
    }

    /// <summary>Adds a server or, with <paramref name="index"/>, changes one. An error message, or null when saved.</summary>
    /// <param name="key">Its own cluster key, when it holds a different one from this server's; null or empty keeps
    /// what it had (none for a new server).</param>
    /// <param name="useThisServersKey">Forget its own key: it holds this server's.</param>
    public string? SaveServer(int? index, string name, string address, string? key = null, bool useThisServersKey = false)
    {
        if (ValidateAddress(address) is { } problem)
        {
            return problem;
        }
        string a = NormaliseAddress(address);
        for (int i = 0; i < Settings.Servers.Count; i++)
        {
            if (i != index && string.Equals(Settings.Servers[i].Address, a, StringComparison.OrdinalIgnoreCase))
            {
                return $"{a} is already on the list, as {Settings.Servers[i].Label}.";
            }
        }
        if (index is { } at)
        {
            if (at < 0 || at >= Settings.Servers.Count)
            {
                return "That server is no longer on the list.";
            }
            var server = Settings.Servers[at];
            server.Name = name.Trim();
            server.Address = a;
            SetServerKey(server, key, useThisServersKey);
        }
        else
        {
            var server = new ClusterServer { Name = name.Trim(), Address = a };
            SetServerKey(server, key, useThisServersKey);
            Settings.Servers.Add(server);
        }
        _save();
        Changed?.Invoke();
        return null;
    }

    private void SetServerKey(ClusterServer server, string? key, bool useThisServersKey)
    {
        if (useThisServersKey || !string.IsNullOrEmpty(key))
        {
            SecretStore.Forget(server.ProtectedKey, _secretFolder);
            server.ProtectedKey = null;
        }
        if (!useThisServersKey && !string.IsNullOrEmpty(key))
        {
            server.ProtectedKey = SecretStore.Protect(key, _secretFolder, KeyFileName + "-" + Guid.NewGuid().ToString("N"));
        }
    }

    /// <summary>The key a server holds when it is not this server's (its own, from the add-server dialog), or null.</summary>
    public string? OwnKeyOf(string address) =>
        Settings.Servers.FirstOrDefault(s => string.Equals(s.Address, address, StringComparison.OrdinalIgnoreCase)) is { HasOwnKey: true } s
            ? SecretStore.Unprotect(s.ProtectedKey, _secretFolder) ?? throw new InvalidOperationException(
                $"{s.Label}: its saved cluster key cannot be read here (saved by another user or machine); enter it again")
            : null;

    public void RemoveServer(int index)
    {
        if (index >= 0 && index < Settings.Servers.Count)
        {
            SecretStore.Forget(Settings.Servers[index].ProtectedKey, _secretFolder);
            Settings.Servers.RemoveAt(index);
            _save();
            Changed?.Invoke();
        }
    }

    /// <summary>The saved name of an address, or the address.</summary>
    public string LabelOf(string address) =>
        Settings.Servers.FirstOrDefault(s => string.Equals(s.Address, address, StringComparison.OrdinalIgnoreCase))?.Label ?? address;

    /// <summary>Asks the server to probe every saved server (or <paramref name="addresses"/>), without joining.</summary>
    public async Task ProbeAsync(IEnumerable<string>? addresses = null, CancellationToken cancel = default)
    {
        var list = (addresses ?? Settings.Servers.Select(s => s.Address)).Distinct(StringComparer.OrdinalIgnoreCase).ToList();
        var client = _client();
        bool local = client is null && ProbeFromHere;
        if (list.Count == 0 || (client is null && !local) || (!local && ProbeUnsupported is not null) || Probing)
        {
            ProbeError = client is null && !local && list.Count > 0 ? NoServer : ProbeError;
            Changed?.Invoke();
            return;
        }
        Probing = true;
        Changed?.Invoke();
        try
        {
            // Each server is probed with the key it holds: its own when it has one, else this server's.
            var groups = new Dictionary<string, List<string>>(StringComparer.Ordinal);
            string? keyError = null;
            foreach (string address in list)
            {
                string? own;
                try
                {
                    own = OwnKeyOf(address);
                }
                catch (InvalidOperationException e)
                {
                    keyError = e.Message;
                    continue;
                }
                string k = own ?? "";
                (groups.TryGetValue(k, out var g) ? g : groups[k] = new List<string>()).Add(address);
            }
            ProbeError = keyError;
            var next = new Dictionary<string, NodeProbe>(_probes, StringComparer.OrdinalIgnoreCase);
            foreach (var (k, group) in groups)
            {
                if (local)
                {
                    // This machine's server is not running: the app probes from here, as it would.
                    string? secret = k.Length > 0 ? k : SecretStore.Unprotect(Settings.ProtectedKey, _secretFolder);
                    if (string.IsNullOrEmpty(secret))
                    {
                        ProbeError = "No cluster key is saved for this server (Clusters ▸ This server), so servers that hold it cannot be probed.";
                        continue;
                    }
                    foreach (var p in await Task.WhenAll(group.Select(a => ProbeHereAsync(a, secret, cancel))))
                    {
                        next[p.Address] = p;
                    }
                    Build = Amql.Inference.Distributed.TpComputation.Build;
                    continue;
                }
                var r = await client!.ProbeAsync(group, key: k.Length > 0 ? k : null, cancel: cancel);
                if (r.RouteMissing)
                {
                    ProbeUnsupported = NoProbe;
                    ProbeError = null;
                    break;
                }
                if (!r.Ok)
                {
                    ProbeError = r.Error;
                    continue;
                }
                Build = r.Value!.Build ?? Build;
                foreach (var p in r.Value.Nodes)
                {
                    next[p.Address] = p;
                }
            }
            _probes = next;
        }
        finally
        {
            Probing = false;
            Changed?.Invoke();
        }
    }

    /// <summary>Probe from the app itself while this machine's server is not running (true for this machine's
    /// own page; a remote server's page probes through that server, the one that would form the cluster).</summary>
    public bool ProbeFromHere { get; init; } = true;

    /// <summary>How long a probe from here waits for a server.</summary>
    public static TimeSpan ProbeTimeout { get; set; } = TimeSpan.FromSeconds(5);

    private static async Task<NodeProbe> ProbeHereAsync(string address, string key, CancellationToken cancel)
    {
        System.Net.EndPoint endpoint;
        try
        {
            endpoint = await ResolveAsync(address, cancel);
        }
        catch (Exception e) when (e is System.Net.Sockets.SocketException or ArgumentException or InvalidOperationException)
        {
            return new NodeProbe(address, false, null, null, null, null, null, null, $"cannot resolve: {e.Message}");
        }
        var r = await Amql.Inference.Distributed.TpProbe.ProbeAsync(address, endpoint, key, null, ProbeTimeout, ct: cancel);
        return new NodeProbe(address, r.Reachable, r.KeyOk, r.Version, r.SameBuild, r.Device, r.FreeBytes, r.HasContainer, r.Error,
            r.CapacityBytes);
    }

    private static async Task<System.Net.EndPoint> ResolveAsync(string address, CancellationToken cancel)
    {
        if (System.Net.IPEndPoint.TryParse(address, out var ip) && ip.Port != 0)
        {
            return ip;
        }
        int colon = address.LastIndexOf(':');
        if (colon > 0 && int.TryParse(address[(colon + 1)..], NumberStyles.None, CultureInfo.InvariantCulture, out int port))
        {
            var found = await System.Net.Dns.GetHostAddressesAsync(address[..colon], cancel);
            var v4 = found.FirstOrDefault(a => a.AddressFamily == System.Net.Sockets.AddressFamily.InterNetwork) ?? found.FirstOrDefault()
                ?? throw new InvalidOperationException($"'{address[..colon]}' has no address");
            return new System.Net.IPEndPoint(v4, port);
        }
        throw new ArgumentException($"'{address}' is not host:port");
    }

    /// <summary>What the probe says of a server, for a row: one status and the build, device and free-memory cells.</summary>
    public ProbeSummary Summarize(string address)
    {
        if (ProbeUnsupported is not null)
        {
            return new ProbeSummary(ProbeUnsupported, "", "", "", null);
        }
        if (!_probes.TryGetValue(address, out var p))
        {
            return new ProbeSummary(Probing ? "probing…" : "not probed yet", "", "", "", null);
        }
        string build = p.Version is null ? "" : p.SameBuild == false ? $"{p.Version} (another build)" : p.SameBuild == true ? $"{p.Version} (same build)" : p.Version;
        string free = p.FreeBytes is { } f ? Size(f) + " free" : "";
        return new ProbeSummary(Problem(p, null) ?? "reachable", build, p.Device ?? "", free, Problem(p, null) is null);
    }

    /// <summary>What stops a node from joining, as the probe and the plan show it, or null when nothing does.</summary>
    /// <param name="bytes">The bytes the plan gives the node, when known.</param>
    public static string? Problem(NodeProbe? p, long? bytes)
    {
        if (p is null)
        {
            return null;
        }
        if (!p.Reachable)
        {
            return "unreachable" + (p.Error is { Length: > 0 } e ? ": " + e : "");
        }
        if (p.KeyOk == false)
        {
            return "wrong key: it does not hold the cluster key it was probed with" + (p.Error is { Length: > 0 } e ? $" ({e})" : "");
        }
        if (p.SameBuild == false)
        {
            return $"another build: it runs {p.Version ?? "another AMQL"}; every node of a cluster must run the same build" +
                   (p.Error is { Length: > 0 } e ? $" ({e})" : "");
        }
        if (p.HasContainer == false)
        {
            return "container missing: it does not have this model's container" + (p.Error is { Length: > 0 } e ? $" ({e})" : "");
        }
        if (bytes is { } need && p.FreeBytes is { } free && need > free)
        {
            return $"not enough room: its share needs {Size(need)} and it has {Size(free)} free";
        }
        return p.Error is { Length: > 0 } other ? other : null;
    }

    // ── this server ─────────────────────────────────────────────────────────

    /// <summary>The flags a server started by the app gets for clusters (the key goes in its environment, never here).</summary>
    public static IReadOnlyList<string> ServerArguments(ClusterSettings settings)
    {
        var a = new List<string>();
        if (settings.AcceptJoins)
        {
            a.Add("--cluster-listen");
            a.Add(settings.ListenEndpoint);
        }
        if (settings.CapacityGb is { } gb && gb > 0)
        {
            a.Add("--cluster-capacity");
            a.Add(gb.ToString("0.###", CultureInfo.InvariantCulture));
        }
        return a;
    }

    /// <summary>The environment a server started by the app gets: <c>AMQL_CLUSTER_KEY</c> when a key is saved.</summary>
    public static IReadOnlyDictionary<string, string> ServerEnvironment(ClusterSettings settings, string secretFolder) =>
        SecretStore.Unprotect(settings.ProtectedKey, secretFolder) is { Length: > 0 } key
            ? new Dictionary<string, string> { ["AMQL_CLUSTER_KEY"] = key }
            : new Dictionary<string, string>();

    /// <summary>A problem with the listen address, or null.</summary>
    public static string? ValidateListen(string address, int port)
    {
        if (string.IsNullOrWhiteSpace(address) || address.Any(char.IsWhiteSpace))
        {
            return "Enter an IP address to listen on: 0.0.0.0 for every interface.";
        }
        return port is < 1 or > 65535 ? "Enter a port from 1 to 65535." : null;
    }

    /// <summary>Saves the key protected and, when a server runs, sets it there now (<c>PUT /v1/cluster/key</c>). The message to show.</summary>
    public async Task<ActionOutcome> SetKeyAsync(string key, CancellationToken cancel = default)
    {
        if (string.IsNullOrEmpty(key))
        {
            return new ActionOutcome(false, "The key is empty: nothing was changed.");
        }
        SecretStore.Forget(Settings.ProtectedKey, _secretFolder);
        Settings.ProtectedKey = SecretStore.Protect(key, _secretFolder, KeyFileName);
        _save();
        Changed?.Invoke();
        if (_client() is not { } client)
        {
            return new ActionOutcome(true, "Key saved. The server gets it when it starts.");
        }
        var r = await client.SetClusterKeyAsync(key, cancel: cancel);
        await RefreshAsync(cancel);
        return r.Ok
            ? new ActionOutcome(true, "Key saved and set on the running server.")
            : new ActionOutcome(false, $"Key saved for the next start; the running server refused it: {r.Error}");
    }

    /// <summary>The name of the key the app sets and clears: the server's default key, the one a distribution that
    /// names none uses (named keys set some other way are left alone).</summary>
    public const string DefaultKeyName = "default";

    /// <summary>Forgets the saved key and clears the running server's default key (<c>DELETE /v1/cluster/key?name=default</c>).</summary>
    public async Task<ActionOutcome> ClearKeyAsync(CancellationToken cancel = default)
    {
        SecretStore.Forget(Settings.ProtectedKey, _secretFolder);
        Settings.ProtectedKey = null;
        _save();
        Changed?.Invoke();
        if (_client() is not { } client)
        {
            return new ActionOutcome(true, "Key removed.");
        }
        var r = await client.ClearClusterKeyAsync(DefaultKeyName, cancel);
        await RefreshAsync(cancel);
        if (!r.Ok && r.Code != "key_not_found")
        {
            return new ActionOutcome(false, $"Key removed from the settings; the running server kept its key: {r.Error}");
        }
        return new ActionOutcome(true, Info?.Keys.Count > 0
            ? $"Key removed, here and from the running server; it still holds other keys: {string.Join(", ", Info.Keys)}."
            : "Key removed, here and from the running server: it accepts no joins now.");
    }

    // ── a model across servers ──────────────────────────────────────────────

    /// <summary>A problem with an optional capacity (GB, or a size with its unit), or null.</summary>
    public static string? ValidateCapacity(string text) =>
        text.Trim().Length == 0 || SizeText(text) is not null ? null : $"'{text.Trim()}' is not a size: give GB (such as 12) or a size with its unit (12GiB, 512MB).";

    /// <summary>A problem with an optional context, or null.</summary>
    public static string? ValidateContext(string text) =>
        text.Trim().Length == 0 || Tokens(text) is not null ? null : $"'{text.Trim()}' is not a token count: give tokens, or K and M (32768, 32K, 1M).";

    /// <summary>A capacity as the server takes it: a number is GB; a size keeps its unit.</summary>
    public static string? SizeText(string text)
    {
        string t = text.Trim().Replace(" ", "", StringComparison.Ordinal);
        if (double.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out double gb))
        {
            return gb > 0 ? gb.ToString("0.###", CultureInfo.InvariantCulture) + "GiB" : null;
        }
        foreach (string unit in new[] { "GiB", "GB", "MiB", "MB" })
        {
            if (t.EndsWith(unit, StringComparison.OrdinalIgnoreCase)
                && double.TryParse(t[..^unit.Length], NumberStyles.Float, CultureInfo.InvariantCulture, out double n) && n > 0)
            {
                return n.ToString("0.###", CultureInfo.InvariantCulture) + unit;
            }
        }
        return null;
    }

    /// <summary>A token count: digits, or K and M (1024 and 1048576).</summary>
    public static int? Tokens(string text)
    {
        string t = text.Trim().ToUpperInvariant();
        long unit = t.EndsWith('K') ? 1024 : t.EndsWith('M') ? 1 << 20 : 1;
        if (unit > 1)
        {
            t = t[..^1];
        }
        return double.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out double n) && n > 0 && n * unit <= int.MaxValue
            ? (int)Math.Round(n * unit)
            : null;
    }

    /// <summary>The distribution a run asks for: the ticked servers (with a capacity where one is given), this server's
    /// capacity and the context when given. The key is this server's default key, so the default path names none.</summary>
    /// <param name="key">The nodes' own key, when they hold a different one from this server's (<see cref="RunKey"/>).</param>
    public static JsonObject Distribution(ClusterRun run, bool load, string? key = null)
    {
        var nodes = new JsonArray();
        foreach (string address in run.Nodes)
        {
            nodes.Add(run.Capacities.TryGetValue(address, out var c) && SizeText(c) is { } size
                ? new JsonObject { ["address"] = address, ["capacity"] = size }
                : JsonValue.Create(address));
        }
        var o = new JsonObject { ["nodes"] = nodes };
        if (!run.ThisServer)
        {
            o["capacity"] = 0;   // the embedding, head and norms only: the layers go to the other servers
        }
        else if (SizeText(run.CoordinatorCapacity) is { } own)
        {
            o["capacity"] = own;
        }
        if (Tokens(run.Context) is { } context)
        {
            o["context"] = context;
        }
        if (load)
        {
            o["load"] = true;
        }
        if (key is not null)
        {
            o["key"] = key;   // the distribution's own key: the server keeps it in memory, never in its state file
        }
        return o;
    }

    /// <summary>The key the ticked servers share when it is their own (not this server's), or null for this server's.
    /// One cluster has one key, so servers holding different keys cannot be run across together.</summary>
    public string? RunKey(ClusterRun run)
    {
        var keys = run.Nodes.Select(OwnKeyOf).Distinct().ToList();
        if (keys.Count > 1)
        {
            throw new InvalidOperationException("The ticked servers hold different cluster keys: a model runs across servers that share one key.");
        }
        return keys.Count == 1 ? keys[0] : null;
    }

    /// <summary>What stops a run from being previewed or applied, or null.</summary>
    public string? Validate(ClusterRun run)
    {
        if (Unavailable is { } why)
        {
            return why;
        }
        if (run.Nodes.Count == 0)
        {
            return "Tick at least one other server.";
        }
        try
        {
            RunKey(run);
        }
        catch (InvalidOperationException e)
        {
            return e.Message;
        }
        foreach (var (address, capacity) in run.Capacities.Where(c => run.Nodes.Contains(c.Key, StringComparer.OrdinalIgnoreCase)))
        {
            if (ValidateCapacity(capacity) is { } p)
            {
                return $"{LabelOf(address)}: {p}";
            }
        }
        if (run.ThisServer && ValidateCapacity(run.CoordinatorCapacity) is { } own)
        {
            return "This server: " + own;
        }
        return ValidateContext(run.Context);
    }

    /// <summary>Lists the model on the server (<c>PUT /v1/models/{id}</c>, not loaded) when it is not there yet.</summary>
    private async Task<string?> EnsureListedAsync(ServerClient client, ClusterRun run, CancellationToken cancel)
    {
        var models = await client.GetModelInfosAsync(cancel);
        if (!models.Ok)
        {
            return models.Error;
        }
        Models = models.Value!;
        if (Models.Any(m => string.Equals(m.Id, run.Model, StringComparison.Ordinal)))
        {
            return null;
        }
        if (run.Entry is null)
        {
            return $"The server does not list '{run.Model}', and AMQL Studio has no container for it.";
        }
        var put = await client.PutModelAsync(run.Model, (JsonObject)run.Entry.DeepClone(), cancel);
        return put.Ok ? null : put.Error;
    }

    /// <summary>The plan the run would get, with each node's problem; changes nothing on the server. A model the server
    /// lists is planned by its id (<c>POST /v1/models/{id}/cluster/plan</c>); one it does not list yet, by its container
    /// (<c>POST /v1/cluster/plan</c>), so a preview never adds a model.</summary>
    public async Task<RunPreview> PreviewAsync(ClusterRun run, CancellationToken cancel = default)
    {
        if (Validate(run) is { } invalid)
        {
            return RunPreview.Failed(invalid);
        }
        if (_client() is not { } client)
        {
            return RunPreview.Failed(NoServer);
        }
        if (PlanUnsupported is not null)
        {
            return await ProbeOnlyPreviewAsync(client, run, NoPlan + ": Apply works without one.", cancel);
        }
        var models = await client.GetModelInfosAsync(cancel);
        if (!models.Ok)
        {
            return RunPreview.Failed(models.Error!);
        }
        Models = models.Value!;
        bool listed = Models.Any(m => string.Equals(m.Id, run.Model, StringComparison.Ordinal));
        ApiResult<ClusterPlanPreview> r;
        if (listed)
        {
            r = await client.PlanAsync(run.Model, Distribution(run, load: false, RunKey(run)), cancel);
            if (r.RouteMissing)
            {
                PlanUnsupported = NoPlan;
                return await ProbeOnlyPreviewAsync(client, run, NoPlan + ": Apply works without one.", cancel);
            }
        }
        else if (ServerClient.Str(run.Entry, "path") is { Length: > 0 } container)
        {
            r = await client.PlanContainerAsync(container, Distribution(run, load: false, RunKey(run)), cancel);
            if (r.RouteMissing)
            {
                // An older server plans only the models it lists: no preview until Apply has added this one.
                return await ProbeOnlyPreviewAsync(client, run, NoContainerPlan, cancel);
            }
        }
        else
        {
            return RunPreview.Failed($"The server does not list '{run.Model}', and AMQL Studio has no container for it.");
        }
        if (!r.Ok)
        {
            return RunPreview.Failed(r.Error!);
        }
        var plan = r.Value!;
        var self = plan.Coordinator;
        var lines = new List<PreviewNode>
        {
            new("This server", "", self?.Bytes is { } own ? Share(own, self.Capacity) : "", self?.Error),
        };
        foreach (string address in run.Nodes)
        {
            var node = plan.Nodes.FirstOrDefault(n => string.Equals(n.Address, address, StringComparison.OrdinalIgnoreCase));
            var probe = node?.Probe ?? (_probes.TryGetValue(address, out var cached) ? cached : null);
            if (node?.Probe is { } fresh)
            {
                _probes[address] = fresh;
            }
            lines.Add(new PreviewNode(LabelOf(address), address, node?.Bytes is { } b ? Share(b, node.Capacity) : "",
                node?.Error ?? Problem(probe, node?.Bytes)));
        }
        Changed?.Invoke();
        return new RunPreview(lines, Divisions(plan), plan.PlanText, plan.Error, null);
    }

    public const string NoContainerPlan = "this server's version previews only the models it lists: Apply adds this one and works without a preview";

    /// <summary>On a server without the plan route (for this model): the probe alone (when it has that), and Apply without a preview.</summary>
    private async Task<RunPreview> ProbeOnlyPreviewAsync(ServerClient client, ClusterRun run, string note, CancellationToken cancel)
    {
        if (ProbeUnsupported is null)
        {
            await ProbeAsync(run.Nodes, cancel);
        }
        var lines = new List<PreviewNode> { new("This server", "", "", null) };
        lines.AddRange(run.Nodes.Select(a => new PreviewNode(LabelOf(a), a, "", Problem(_probes.GetValueOrDefault(a), null))));
        return new RunPreview(lines, "", null, null, note);
    }

    /// <summary>"Divided between the nodes: …. Held whole by one node: …. On this server alone: …" from the plan.</summary>
    public static string Divisions(ClusterPlanPreview plan)
    {
        static string Groups(IEnumerable<PlanOperatorGroup> groups) => string.Join(", ", groups.Select(g =>
            (g.Kind == "experts" ? $"experts in {g.Count} layer{(g.Count == 1 ? "" : "s")}" : $"{g.Count} {g.Kind}{(g.Count == 1 ? "" : "s")}") +
            (g.What.Count > 0 ? $" ({string.Join("; ", g.What)})" : "")));
        var parts = new List<string>();
        if (plan.Divided.Count > 0)
        {
            parts.Add("Divided between the nodes: " + Groups(plan.Divided));
        }
        if (plan.Whole.Count > 0)
        {
            parts.Add("Held whole by one node: " + Groups(plan.Whole));
        }
        if (plan.FixedBytes is { } fixedBytes)
        {
            var pieces = plan.Fixed is { Count: > 0 } f ? f : ["the embedding", "head", "norms"];
            string list = pieces.Count == 1 ? pieces[0] : string.Join(", ", pieces.Take(pieces.Count - 1)) + " and " + pieces[^1];
            parts.Add($"On this server alone: {list} ({Size(fixedBytes)})");
        }
        return string.Join(". ", parts) + (parts.Count > 0 ? "." : "");
    }

    /// <summary>Sets the distribution and loads (<c>PUT …/cluster</c> with <c>"load": true</c>), listing the model first when the server does not.</summary>
    public async Task<ActionOutcome> ApplyAsync(ClusterRun run, CancellationToken cancel = default)
    {
        if (Validate(run) is { } invalid)
        {
            return new ActionOutcome(false, invalid);
        }
        if (_client() is not { } client)
        {
            return new ActionOutcome(false, NoServer);
        }
        if (await EnsureListedAsync(client, run, cancel) is { } listError)
        {
            return new ActionOutcome(false, listError);
        }
        var r = await client.SetDistributionAsync(run.Model, Distribution(run, load: true, RunKey(run)), cancel);
        await RefreshAsync(cancel);
        if (r.Code == "model_waiting_for_cluster")
        {
            // The distribution is set and the model wanted; it could not form yet and the server keeps trying.
            var now = Models.FirstOrDefault(m => string.Equals(m.Id, run.Model, StringComparison.Ordinal));
            return new ActionOutcome(true, now?.Cluster is not null
                ? $"{run.Model} is set to run across {run.Nodes.Count + (run.ThisServer ? 1 : 0)} servers: {StateText(now, DateTimeOffset.Now)}"
                : $"{run.Model} is set to run across {run.Nodes.Count + (run.ThisServer ? 1 : 0)} servers and waits for them: {r.Error}");
        }
        if (!r.Ok)
        {
            return new ActionOutcome(false, r.Error!);
        }
        return new ActionOutcome(true, r.Value!.Cluster is null
            ? $"{run.Model} is set to run across {run.Nodes.Count + (run.ThisServer ? 1 : 0)} servers."
            : $"{run.Model}: {StateText(r.Value, DateTimeOffset.Now)}");
    }

    // ── a distributed model's actions ───────────────────────────────────────

    /// <summary>Retry now (<c>POST …/cluster/retry</c>); on a server without that route, a load, which forms the cluster the same way.</summary>
    public async Task<ActionOutcome> RetryAsync(string model, CancellationToken cancel = default)
    {
        if (_client() is not { } client)
        {
            return new ActionOutcome(false, NoServer);
        }
        if (RetryUnsupported is null)
        {
            var r = await client.RetryClusterAsync(model, cancel);
            if (!r.RouteMissing)
            {
                await RefreshAsync(cancel);
                // 202: the attempt runs in the background; the answer is where the cluster is now (forming, or ready).
                return r.Ok
                    ? new ActionOutcome(true, r.Value!.State == "ready" ? $"{model} is ready." : $"{model}: trying again now ({r.Value.State}).")
                    : new ActionOutcome(false, r.Error!);
            }
            RetryUnsupported = NoRetry;
        }
        var load = await client.LoadModelAsync(model, cancel);
        var outcome = load.Ok
            ? new ActionOutcome(true, $"{model} loaded ({NoRetry}: it was loaded instead).")
            : new ActionOutcome(false, load.Error!);
        await RefreshAsync(cancel);
        return outcome;
    }

    /// <summary>Run locally again: removes the distribution (<c>DELETE …/cluster</c>); the model is unloaded and loads on this host alone next time.</summary>
    public async Task<ActionOutcome> RunLocallyAsync(string model, CancellationToken cancel = default)
    {
        if (_client() is not { } client)
        {
            return new ActionOutcome(false, NoServer);
        }
        var r = await client.RemoveDistributionAsync(model, cancel);
        await RefreshAsync(cancel);
        return r.Ok ? new ActionOutcome(true, $"{model} runs on this server alone again (it loads at its next request).") : new ActionOutcome(false, r.Error!);
    }

    public async Task<ActionOutcome> UnloadAsync(string model, CancellationToken cancel = default)
    {
        if (_client() is not { } client)
        {
            return new ActionOutcome(false, NoServer);
        }
        var r = await client.UnloadModelAsync(model, cancel);
        await RefreshAsync(cancel);
        return r.Ok ? new ActionOutcome(true, $"{model} unloaded: its shards are released on every node.") : new ActionOutcome(false, r.Error!);
    }

    // ── text ────────────────────────────────────────────────────────────────

    /// <summary>A distributed model's state in a line: ready with its nodes and bytes, waiting with the reason and the next attempt.</summary>
    public static string StateText(ServerModelInfo m, DateTimeOffset now)
    {
        var c = m.Cluster!;
        int nodes = c.Nodes.Count + 1;
        long held = c.Nodes.Sum(n => n.Bytes ?? 0);
        string attempt = c.Attempts is { } a and > 0 ? $", attempt {a}" : "";
        return c.State switch
        {
            "ready" => $"ready across {nodes} servers" + (held > 0 ? $" · {Size(held)} on the other servers" : "") + (m.InFlight > 0 ? $" · {m.InFlight} in flight" : ""),
            "forming" => $"forming across {nodes} servers…",
            "waiting" => "waiting" + (c.LastError is { } e ? ": " + e : "") +
                         (c.Refused ? " · refused: a node must be fixed (retried every 30 s)" : "") +
                         (c.NextAttemptInSeconds is { } s ? $" · next attempt in {Math.Max(0, Math.Ceiling(s)):0} s{attempt}" : attempt),
            "failed" => "failed" + (c.LastError is { } e ? ": " + e : ""),
            "unloaded" => $"not loaded · set to run across {nodes} servers",
            var other => other + (c.LastError is { } e ? ": " + e : ""),
        };
    }

    /// <summary>One node of a distributed model: its name, state, share and error.</summary>
    public string NodeText(ClusterNodeStatus n)
    {
        string label = LabelOf(n.Address);
        string name = label == n.Address ? n.Address : $"{label} ({n.Address})";
        string share = n.Bytes is { } b ? Share(b, n.Capacity) : n.Capacity is { } cap ? $"gives up to {Size(cap)}" : "";
        return string.Join(" · ", new[] { name, n.State ?? "", share, n.Error ?? "" }.Where(s => s.Length > 0));
    }

    /// <summary>Bytes held of bytes offered.</summary>
    public static string Share(long bytes, long? capacity) =>
        capacity is { } c && c > 0 ? $"{Size(bytes)} of {Size(c)}" : Size(bytes);

    public static string Size(long bytes) => bytes switch
    {
        >= 1L << 30 => $"{bytes / (double)(1L << 30):0.0} GB",
        >= 1L << 20 => $"{bytes / (double)(1L << 20):0} MB",
        _ => $"{bytes / 1024.0:0} KB",
    };

    /// <summary>The colour class of a state: good, busy, bad or idle.</summary>
    public static string Tone(string state) => state switch
    {
        "ready" or "loaded" => "good",
        "forming" or "loading" or "waiting" or "unloading" => "warn",
        "failed" or "lost" or "unreachable" or "refused" => "bad",
        _ => "idle",
    };
}

/// <summary>A model to run across servers: the ticked servers and the optional numbers.</summary>
public sealed class ClusterRun
{
    public ClusterRun(string model, JsonObject? entry)
    {
        Model = model;
        Entry = entry;
    }

    /// <summary>The id the server lists it by.</summary>
    public string Model { get; }

    /// <summary>Its <c>--config</c> entry, for listing it on a server that does not yet (null: the server must list it already).</summary>
    public JsonObject? Entry { get; }

    /// <summary>The ticked servers' addresses, in the order ticked.</summary>
    public List<string> Nodes { get; } = new();

    /// <summary>Optional capacity per address, as typed (GB, or a size with its unit).</summary>
    public Dictionary<string, string> Capacities { get; } = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>What this server gives the model, as typed; empty: its default.</summary>
    public string CoordinatorCapacity { get; set; } = "";

    /// <summary>This server holds a share of the layers too. Unticked it still coordinates (requests come to it, and it
    /// keeps the embedding, head and norms) but the layers go to the ticked servers alone: capacity 0 to the server.</summary>
    public bool ThisServer { get; set; } = true;

    /// <summary>Tokens of KV cache to plan for, as typed; empty: the model's context.</summary>
    public string Context { get; set; } = "";

    public void Tick(string address, bool on)
    {
        Nodes.RemoveAll(a => string.Equals(a, address, StringComparison.OrdinalIgnoreCase));
        if (on)
        {
            Nodes.Add(address);
        }
    }
}

/// <summary>What an action did: done or not, and the message (the server's own words when it refused).</summary>
public sealed record ActionOutcome(bool Ok, string Message);

/// <summary>A server's row in the list, from its probe.</summary>
/// <param name="Good">True when nothing stops it joining, false when something does, null when not known.</param>
public sealed record ProbeSummary(string Status, string Build, string Device, string Free, bool? Good);

/// <summary>A node's line in a preview.</summary>
public sealed record PreviewNode(string Label, string Address, string Share, string? Problem);

/// <summary>A run's preview.</summary>
/// <param name="Divisions">What divides and what is whole.</param>
/// <param name="Error">Why there is no preview (as the server words it); Apply may still be possible.</param>
/// <param name="Note">Why it is a partial preview (an older server).</param>
public sealed record RunPreview(IReadOnlyList<PreviewNode> Nodes, string Divisions, string? PlanText, string? Error, string? Note)
{
    public static RunPreview Failed(string error) => new([], "", null, error, null);

    public bool HasProblems => Nodes.Any(n => n.Problem is not null);
}
