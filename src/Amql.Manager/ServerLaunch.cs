using System.Globalization;
using System.Text.Json.Nodes;

namespace Amql.Manager;

/// <summary>
/// How the manager starts one model's amql-server: its command line, its environment and, for a model
/// with a distribution, the server <c>--config</c> file that carries it (docs/manager.md, "Clusters").
/// Every server gets a state file of its own (<c>--state</c>), so what is changed at run time (a model
/// added, a distribution set, which models are wanted loaded) survives the server's restart, a crash or
/// an update's included. The host's cluster key reaches the server through its environment
/// (<c>AMQL_CLUSTER_KEY</c>), never its command line, which other users of the machine can read.
/// </summary>
public sealed record ServerLaunch(IReadOnlyList<string> Arguments, IReadOnlyDictionary<string, string> Environment,
    string? ConfigPath, string? ConfigText, string StatePath)
{
    /// <summary>The id of the server the manager runs only to take the host's cluster port, when no
    /// model's server is marked <c>cluster_node</c>.</summary>
    public const string NodeId = "cluster-node";

    public static ServerLaunch For(ManagerConfig config, ModelEntry entry, int port, bool nodeOnly = false)
    {
        string dir = Path.Combine(config.DataDirectory, "models");
        string safe = ModelPool.Safe(entry.Id);
        var args = new List<string>();
        string? configPath = null, configText = null;
        if (!nodeOnly)
        {
            string path = config.Resolve(entry.Path);
            if (ManagerConfig.IsServerConfig(path))
            {
                args.AddRange(["--config", path]);
            }
            else if (entry.Cluster is { } cluster)
            {
                // amql-server takes a distribution in a --config entry: the manager writes one for the model.
                configPath = Path.Combine(dir, $"{safe}.server.json");
                configText = new JsonObject
                {
                    ["models"] = new JsonArray(new JsonObject
                    {
                        ["id"] = entry.ServedName ?? entry.Id,
                        ["path"] = Path.GetFullPath(path),
                        ["cluster"] = cluster.DeepClone(),
                    }),
                }.ToJsonString(new System.Text.Json.JsonSerializerOptions { WriteIndented = true });
                args.AddRange(["--config", configPath]);
            }
            else
            {
                args.AddRange(["--model", $"{entry.ServedName ?? entry.Id}={path}"]);
            }
        }
        args.AddRange(["--urls", $"http://127.0.0.1:{port}"]);
        string state = Path.Combine(dir, $"{safe}.state.json");
        args.AddRange(["--state", state]);
        var env = new Dictionary<string, string>(StringComparer.Ordinal);
        if (config.Cluster is { } host)
        {
            bool node = nodeOnly || entry.ClusterNode;
            if (node && host.Listen is { } listen)
            {
                args.AddRange(["--cluster-listen", listen]);
            }
            if (host.CapacityGib is { } gib)
            {
                args.AddRange(["--cluster-capacity", gib.ToString("0.###", CultureInfo.InvariantCulture)]);
            }
            if (host.ReadKey(config.Resolve) is { } key)
            {
                env["AMQL_CLUSTER_KEY"] = key;
            }
        }
        if (config.Cluster is not null || entry.Cluster is not null)
        {
            // Stable across this server's restarts whatever port it gets: a node still holding a shard of
            // its previous life frees it at the next join.
            args.AddRange(["--cluster-name", $"{config.Cluster?.Name ?? System.Environment.MachineName}/{entry.Id}"]);
        }
        args.AddRange(config.ServerArgs);
        args.AddRange(entry.Args);
        return new ServerLaunch(args, env, configPath, configText, state);
    }

    /// <summary>Writes the generated server config (when there is one), readable as manager.json is.</summary>
    public void WriteFiles()
    {
        if (ConfigPath is not null && ConfigText is not null)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(ConfigPath)!);
            File.WriteAllText(ConfigPath, ConfigText);
        }
        Directory.CreateDirectory(Path.GetDirectoryName(StatePath)!);
    }

    /// <summary>The command line as the log shows it (it holds no key).</summary>
    public override string ToString() => string.Join(" ", Arguments.Select(a => a.Contains(' ') ? $"\"{a}\"" : a));
}
