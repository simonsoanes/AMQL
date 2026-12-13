using System.Text.Json;
using System.Text.Json.Serialization;

namespace Amql.Manager;

/// <summary>
/// <c>manager.json</c>: what the manager serves and how. Comments and trailing
/// commas are allowed; an unknown setting is refused, so a typo is not silently
/// a default.
/// </summary>
public sealed class ManagerConfig
{
    /// <summary>Where the management API and the model endpoint listen.</summary>
    public string Urls { get; set; } = "http://127.0.0.1:8100";

    /// <summary>The bearer key every request must carry (or <c>AMQL_MANAGER_API_KEY</c>).
    /// Required when <see cref="Urls"/> reaches beyond this machine.</summary>
    public string? ApiKey { get; set; }

    /// <summary>The folder holding amql-cli and amql-server; by default the manager's own.</summary>
    public string? BinDir { get; set; }

    /// <summary>Where job logs and the record of running models are kept.</summary>
    public string? DataDir { get; set; }

    /// <summary>The first port given to a model's server; each takes the next free one.</summary>
    public int FirstModelPort { get; set; } = 8201;

    /// <summary>Arguments every model's server gets (e.g. <c>["--kv-format", "nvfp4"]</c>).</summary>
    public List<string> ServerArgs { get; set; } = new();

    public List<ModelEntry> Models { get; set; } = new();

    /// <summary>The URL clients reach this manager at, reported as each model's address
    /// (e.g. <c>http://spark.local:8100</c>); by default the address a request came in on.</summary>
    public string? PublicUrl { get; set; }

    /// <summary>Where a Hugging Face model asked for by a desired-state client is encoded to.</summary>
    public string ContainersDir { get; set; } = "containers";

    public JobSettings Jobs { get; set; } = new();

    public UpdateSettings Update { get; set; } = new();

    /// <summary>This host's cluster settings, passed to the servers the manager runs; null: none.</summary>
    public HostClusterSettings? Cluster { get; set; }

    [JsonIgnore]
    public string? SourcePath { get; private set; }

    private static readonly JsonSerializerOptions Options = new()
    {
        PropertyNameCaseInsensitive = true,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true,
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow,
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        WriteIndented = true,
    };

    public static ManagerConfig Load(string? path)
    {
        ManagerConfig config;
        if (path is null || !File.Exists(path))
        {
            config = new ManagerConfig();
        }
        else
        {
            try
            {
                config = JsonSerializer.Deserialize<ManagerConfig>(File.ReadAllText(path), Options) ?? new ManagerConfig();
            }
            catch (JsonException e)
            {
                throw new ManagerException($"{path}: {e.Message}");
            }
        }
        config.SourcePath = path is null ? null : Path.GetFullPath(path);
        config.ApiKey ??= Environment.GetEnvironmentVariable("AMQL_MANAGER_API_KEY");
        config.Validate();
        return config;
    }

    public void Save(string path) => File.WriteAllText(path, JsonSerializer.Serialize(this, Options));

    private void Validate()
    {
        var ids = new HashSet<string>(StringComparer.Ordinal);
        foreach (var m in Models)
        {
            if (string.IsNullOrWhiteSpace(m.Id) || string.IsNullOrWhiteSpace(m.Path))
            {
                throw new ManagerException("every model needs an 'id' and a 'path'");
            }
            if (!ids.Add(m.Id))
            {
                throw new ManagerException($"model '{m.Id}' is listed twice");
            }
        }
        if (string.IsNullOrEmpty(ApiKey) && !LoopbackOnly(Urls))
        {
            throw new ManagerException(
                $"'{Urls}' listens beyond this machine: set 'api_key' (or AMQL_MANAGER_API_KEY), since the API runs commands and installs updates");
        }
        if (Update.IntervalHours <= 0)
        {
            throw new ManagerException("update.interval_hours must be positive");
        }
        Cluster?.Validate();
        var nodes = Models.Where(m => m.ClusterNode).Select(m => m.Id).ToList();
        if (nodes.Count > 1)
        {
            throw new ManagerException($"only one model's server can take the host's cluster port ('cluster_node' is set on {string.Join(", ", nodes)})");
        }
        if (nodes.Count == 1 && Cluster?.Listen is null)
        {
            throw new ManagerException($"model '{nodes[0]}' is the cluster node, but 'cluster.listen' gives no address");
        }
        foreach (var m in Models.Where(m => m.Cluster is not null))
        {
            if (IsServerConfig(m.Path))
            {
                throw new ManagerException($"model '{m.Id}': its path is an amql-server --config file; give its \"cluster\" there");
            }
            if (m.Cluster!["nodes"] is not System.Text.Json.Nodes.JsonArray { Count: > 0 })
            {
                throw new ManagerException($"model '{m.Id}': \"cluster\" needs \"nodes\" (\"host:port\" or {{\"address\", \"capacity\"}})");
            }
            if (m.Cluster.ContainsKey("key"))
            {
                throw new ManagerException($"model '{m.Id}': a distribution's key is not written in manager.json; use \"key_name\" or the host's " +
                                           "cluster key (cluster.key_file or cluster.key_env)");
            }
            if (m.Cluster.ContainsKey("load"))
            {
                throw new ManagerException($"model '{m.Id}': \"load\" is not a setting here (the model loads when its server starts)");
            }
        }
    }

    internal static bool IsServerConfig(string path) =>
        path.EndsWith(".json", StringComparison.OrdinalIgnoreCase) || path.EndsWith(".jsonc", StringComparison.OrdinalIgnoreCase);

    internal static bool LoopbackOnly(string urls) =>
        urls.Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).All(u =>
            Uri.TryCreate(u.Replace("://+", "://0.0.0.0").Replace("://*", "://0.0.0.0"), UriKind.Absolute, out var uri) &&
            (uri.IsLoopback || uri.Host == "localhost"));

    /// <summary>Creates the folder; with <paramref name="probe"/>, also proves it can be written.</summary>
    private static string Created(string dir, bool probe = false)
    {
        Directory.CreateDirectory(dir);
        if (probe)
        {
            string test = Path.Combine(dir, $".write-test-{Environment.ProcessId}");
            File.WriteAllText(test, "");
            File.Delete(test);
        }
        return dir;
    }

    /// <summary>A path in the config is relative to the config file.</summary>
    public string Resolve(string path) =>
        Path.IsPathRooted(path) || SourcePath is null ? path : Path.GetFullPath(Path.Combine(Path.GetDirectoryName(SourcePath)!, path));

    public string BinDirectory => BinDir is { } dir ? Resolve(dir) : AppContext.BaseDirectory;

    public string DataDirectory
    {
        get
        {
            if (DataDir is { } d)
            {
                return Created(Resolve(d));
            }
            if (Environment.GetEnvironmentVariable("AMQL_ROOT") is { } root)
            {
                return Created(Path.Combine(root, "data"));
            }
            // Beside the binaries, as a build folder has always had it; an install there
            // (Program Files\AMQL from the MSI) cannot be written by an ordinary user, so
            // then the user's local app data, beside the server's own state.
            string beside = Path.Combine(AppContext.BaseDirectory, "manager-data");
            try
            {
                return Created(beside, probe: true);
            }
            catch (Exception e) when (e is UnauthorizedAccessException or IOException)
            {
                return Created(Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "amql", "manager-data"));
            }
        }
    }
}

/// <summary>A model the manager can start: its container, and how.</summary>
public sealed class ModelEntry
{
    public string Id { get; set; } = "";

    /// <summary>The container folder (relative to the config file), or an amql-server
    /// <c>--config</c> file when it ends in <c>.json</c>/<c>.jsonc</c>.</summary>
    public string Path { get; set; } = "";

    /// <summary>The name the model answers to in requests; by default its id.</summary>
    public string? ServedName { get; set; }

    /// <summary>Arguments added after the shared server arguments.</summary>
    public List<string> Args { get; set; } = new();

    /// <summary>Adapter directories the server comes up with (<c>adapters</c> of a desired-state instance):
    /// the model's adapters in order. Empty or null leaves the container's own.</summary>
    public List<string> Adapters { get; set; } = new();

    /// <summary>LoRA adapters the server comes up with (<c>loras</c> of a desired-state instance):
    /// where each one is and the weight its update is added at. Empty or null: none.</summary>
    public List<ModelLora> Loras { get; set; } = new();
    public bool Autostart { get; set; }

    /// <summary>A request for this model starts it if it is stopped.</summary>
    public bool StartOnDemand { get; set; } = true;

    /// <summary>Stopped after this many minutes without a request; 0 keeps it running.</summary>
    public double IdleMinutes { get; set; }

    /// <summary>How long a start may take before it counts as failed.</summary>
    public double StartTimeoutSeconds { get; set; } = 600;

    /// <summary>A fixed port; 0 takes the next free one from <c>first_model_port</c>.</summary>
    public int Port { get; set; }

    /// <summary>The model's distribution, as amql-server takes it (<c>nodes</c>, <c>capacity</c>, <c>context</c>,
    /// <c>key_name</c>; never <c>key</c>); null loads it on this host alone.</summary>
    public System.Text.Json.Nodes.JsonObject? Cluster { get; set; }

    /// <summary>This model's server takes the host's cluster port (<c>cluster.listen</c>), so other hosts'
    /// coordinators join it and it makes room for them by unloading its idle models. At most one.</summary>
    public bool ClusterNode { get; set; }
}

/// <summary>One LoRA a model comes up with: where its folder is and the weight its update is added at.</summary>
public sealed class ModelLora
{
    public string Path { get; set; } = "";

    /// <summary>The weight its update is added at (1 by default, as amql-server takes it).</summary>
    public double Weight { get; set; } = 1.0;
}

/// <summary>This host's cluster settings (manager.json's <c>cluster</c>).</summary>
public sealed class HostClusterSettings
{
    /// <summary>The cluster endpoint other hosts' coordinators join (<c>--cluster-listen</c>), e.g. <c>0.0.0.0:7100</c>;
    /// null: this host is joined to no one's cluster (its models may still be distributed).</summary>
    public string? Listen { get; set; }

    /// <summary>A file holding the cluster key (readable only by the service account); its first line is the key.</summary>
    public string? KeyFile { get; set; }

    /// <summary>An environment variable of the manager holding the cluster key.</summary>
    public string? KeyEnv { get; set; }

    /// <summary>What this host gives a cluster that names no capacity: GiB as a number, or text ("12GiB").</summary>
    public System.Text.Json.JsonElement? Capacity { get; set; }

    /// <summary>This host's name as a coordinator, stable across restarts (default: the machine's name); each
    /// server gets <c>--cluster-name &lt;name&gt;/&lt;model id&gt;</c>.</summary>
    public string? Name { get; set; }

    internal void Validate()
    {
        if (KeyFile is not null && KeyEnv is not null)
        {
            throw new ManagerException("cluster: give 'key_file' or 'key_env', not both");
        }
        if (Listen is not null && (!System.Net.IPEndPoint.TryParse(Listen, out var ip) || ip.Port == 0))
        {
            throw new ManagerException($"cluster.listen: '{Listen}' is not ip:port (e.g. 0.0.0.0:7100)");
        }
        _ = CapacityGib;
    }

    /// <summary>The capacity in GiB, as <c>--cluster-capacity</c> takes it; null when none is given.</summary>
    [JsonIgnore]
    public double? CapacityGib
    {
        get
        {
            if (Capacity is not { } c || c.ValueKind == System.Text.Json.JsonValueKind.Null)
            {
                return null;
            }
            if (c.ValueKind == System.Text.Json.JsonValueKind.Number && c.TryGetDouble(out double gib) && gib > 0)
            {
                return gib;
            }
            if (c.ValueKind == System.Text.Json.JsonValueKind.String && ParseBytes(c.GetString()!) is { } bytes)
            {
                return bytes / (double)(1L << 30);
            }
            throw new ManagerException("cluster.capacity: GiB as a number, or text such as \"12GiB\" or \"512MB\"");
        }
    }

    private static long? ParseBytes(string text)
    {
        string t = text.Trim().ToUpperInvariant().Replace(" ", "");
        (string suffix, long unit)[] units = [("GIB", 1L << 30), ("GB", 1L << 30), ("MIB", 1L << 20), ("MB", 1L << 20)];
        foreach (var (suffix, unit) in units)
        {
            if (t.EndsWith(suffix, StringComparison.Ordinal))
            {
                return double.TryParse(t[..^suffix.Length], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture,
                    out double n) && n > 0 ? (long)(n * unit) : null;
            }
        }
        return null;
    }

    /// <summary>The cluster key, read now from its file or the manager's environment; null when none is configured.
    /// Never logged: it reaches a server through that server's environment (AMQL_CLUSTER_KEY), not its command line.</summary>
    public string? ReadKey(Func<string, string> resolve)
    {
        if (KeyFile is { } file)
        {
            string path = resolve(file);
            try
            {
                string? line = File.ReadLines(path).FirstOrDefault()?.Trim();
                return string.IsNullOrEmpty(line) ? throw new ManagerException($"cluster.key_file: {path} is empty") : line;
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                throw new ManagerException($"cluster.key_file: {path} cannot be read ({e.GetType().Name})");
            }
        }
        if (KeyEnv is { } name)
        {
            return Environment.GetEnvironmentVariable(name) is { Length: > 0 } key ? key
                : throw new ManagerException($"cluster.key_env: the environment variable {name} is not set");
        }
        return null;
    }
}

public sealed class JobSettings
{
    /// <summary>CLI jobs running at once; the rest wait their turn.</summary>
    public int MaxConcurrent { get; set; } = 1;

    /// <summary>Jobs (and models' servers) run below normal priority, so the machine stays usable.</summary>
    public bool LowPriority { get; set; } = true;

    /// <summary>How many finished jobs are kept for reading back.</summary>
    public int KeepFinished { get; set; } = 200;
}

public sealed class UpdateSettings
{
    public bool Enabled { get; set; } = true;

    /// <summary>The GitHub repository whose releases carry the builds.</summary>
    public string Repository { get; set; } = "simonsoanes/AMQL";

    /// <summary>Prereleases are taken too.</summary>
    public bool Prerelease { get; set; }

    public double IntervalHours { get; set; } = 24;

    /// <summary>A newer release found by the daily check is installed then, when no job is running;
    /// otherwise it waits for <c>POST /v1/manage/update/apply</c>.</summary>
    public bool AutoApply { get; set; } = true;

    /// <summary>The environment variable holding a GitHub token, for a private repository
    /// or a higher rate limit.</summary>
    public string TokenVariable { get; set; } = "AMQL_UPDATE_TOKEN";

    /// <summary>The API base, for GitHub Enterprise or a test.</summary>
    public string ApiBase { get; set; } = "https://api.github.com";
}

public sealed class ManagerException(string message) : Exception(message);
