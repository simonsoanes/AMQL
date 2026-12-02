using System.Text.Json.Nodes;
using Amql.Manager;
using Xunit;

namespace Amql.Tests;

/// <summary>The manager's cluster settings (docs/manager.md, "Clusters"): manager.json's <c>cluster</c> and a
/// model's distribution are read and checked, and turn into the arguments, environment and server config
/// each amql-server gets: a state file each, the key only in the environment, the listen address to one
/// server, a cluster name that survives the server's port changing.</summary>
public class ManagerClusterTests
{
    private static ManagerConfig Load(TempDir dir, string json)
    {
        string path = Path.Combine(dir.Path, "manager.json");
        File.WriteAllText(path, json);
        return ManagerConfig.Load(path);
    }

    [Fact]
    public void Host_Cluster_Settings_And_A_Model_Distribution_Are_Read_And_Checked()
    {
        using var dir = new TempDir();
        File.WriteAllText(Path.Combine(dir.Path, "cluster.key"), "file-secret-value\n");
        var config = Load(dir, """
            {
              "data_dir": "data",
              "cluster": { "listen": "0.0.0.0:7100", "key_file": "cluster.key", "capacity": "12GiB", "name": "spark" },
              "models": [
                { "id": "big", "path": "containers/big", "cluster": { "nodes": ["10.0.0.2:7100", {"address": "10.0.0.3:7100", "capacity": "8GiB"}], "context": 8192 } },
                { "id": "small", "path": "containers/small", "cluster_node": true },
              ],
            }
            """);
        Assert.Equal("0.0.0.0:7100", config.Cluster!.Listen);
        Assert.Equal(12.0, config.Cluster.CapacityGib);
        Assert.Equal("file-secret-value", config.Cluster.ReadKey(config.Resolve));
        Assert.Equal(2, config.Models[0].Cluster!["nodes"]!.AsArray().Count);
        Assert.True(config.Models[1].ClusterNode);

        void Refused(string json, string why)
        {
            var e = Assert.Throws<ManagerException>(() => Load(dir, json));
            Assert.Contains(why, e.Message);
        }
        Refused("""{"cluster": {"listen": "nowhere"}}""", "ip:port");
        Refused("""{"cluster": {"key_file": "a", "key_env": "B"}}""", "not both");
        Refused("""{"cluster": {"capacity": "lots"}}""", "capacity");
        Refused("""{"models": [{"id": "a", "path": "a", "cluster_node": true}]}""", "cluster.listen");
        Refused("""{"cluster": {"listen": "0.0.0.0:7100"}, "models": [{"id": "a", "path": "a", "cluster_node": true}, {"id": "b", "path": "b", "cluster_node": true}]}""",
            "only one");
        Refused("""{"models": [{"id": "a", "path": "a", "cluster": {"nodes": ["x:1"], "key": "inline"}}]}""", "key_name");
        Refused("""{"models": [{"id": "a", "path": "a", "cluster": {}}]}""", "nodes");
        Refused("""{"models": [{"id": "a", "path": "pair.jsonc", "cluster": {"nodes": ["x:1"]}}]}""", "--config");
        Refused("""{"cluster": {"lisen": "0.0.0.0:7100"}}""", "lisen");
    }

    [Fact]
    public void Each_Server_Gets_A_State_File_The_Key_In_Its_Environment_And_Its_Distribution_In_A_Config()
    {
        using var dir = new TempDir();
        File.WriteAllText(Path.Combine(dir.Path, "cluster.key"), "file-secret-value");
        var config = Load(dir, """
            {
              "data_dir": "data",
              "server_args": ["--kv-format", "f32"],
              "cluster": { "listen": "0.0.0.0:7100", "key_file": "cluster.key", "capacity": 6.5, "name": "spark" },
              "models": [
                { "id": "big", "path": "containers/big", "served_name": "big-chat", "cluster": { "nodes": ["10.0.0.2:7100"], "key_name": "lab" } },
                { "id": "small", "path": "containers/small", "cluster_node": true, "args": ["--no-warm"] }
              ]
            }
            """);
        var big = ServerLaunch.For(config, config.Models[0], 8201);
        var args = big.Arguments.ToList();
        Assert.Equal(big.ConfigPath, args[args.IndexOf("--config") + 1]);
        Assert.Equal("http://127.0.0.1:8201", args[args.IndexOf("--urls") + 1]);
        Assert.EndsWith(Path.Combine("data", "models", "big.state.json"), args[args.IndexOf("--state") + 1]);
        Assert.Equal("spark/big", args[args.IndexOf("--cluster-name") + 1]);
        Assert.Equal("6.5", args[args.IndexOf("--cluster-capacity") + 1]);
        Assert.DoesNotContain("--cluster-listen", args);   // the node is "small"
        Assert.Equal(["--kv-format", "f32"], args.Skip(args.Count - 2));
        Assert.Equal("file-secret-value", big.Environment["AMQL_CLUSTER_KEY"]);
        Assert.DoesNotContain(args, a => a.Contains("secret"));
        Assert.DoesNotContain("secret", big.ToString());
        var server = JsonNode.Parse(big.ConfigText!)!["models"]![0]!;
        Assert.Equal("big-chat", server["id"]!.GetValue<string>());
        Assert.Equal("lab", server["cluster"]!["key_name"]!.GetValue<string>());
        Assert.DoesNotContain("secret", big.ConfigText);
        big.WriteFiles();
        Assert.True(File.Exists(big.ConfigPath));

        var small = ServerLaunch.For(config, config.Models[1], 8202);
        args = small.Arguments.ToList();
        Assert.Equal("small=" + config.Resolve("containers/small"), args[args.IndexOf("--model") + 1]);
        Assert.Equal("0.0.0.0:7100", args[args.IndexOf("--cluster-listen") + 1]);
        Assert.Equal("--no-warm", args[^1]);
        Assert.Null(small.ConfigPath);

        // Each server's state file is its own.
        Assert.NotEqual(big.StatePath, small.StatePath);
    }

    [Fact]
    public void Without_A_Node_Model_The_Manager_Runs_A_Server_Of_Its_Own_For_The_Cluster_Port()
    {
        using var dir = new TempDir();
        string? saved = Environment.GetEnvironmentVariable("AMQL_TEST_CLUSTER_KEY");
        Environment.SetEnvironmentVariable("AMQL_TEST_CLUSTER_KEY", "env-secret-value");
        try
        {
            var config = Load(dir, """
                { "data_dir": "data", "cluster": { "listen": "0.0.0.0:7100", "key_env": "AMQL_TEST_CLUSTER_KEY" },
                  "models": [{ "id": "a", "path": "containers/a" }] }
                """);
            var pool = new ModelPool(config);
            var node = pool.Get(ServerLaunch.NodeId)!;
            Assert.True(node.NodeOnly);
            Assert.True(node.Entry.Autostart);
            var launch = ServerLaunch.For(config, node.Entry, 8300, nodeOnly: true);
            var args = launch.Arguments.ToList();
            Assert.DoesNotContain("--model", args);
            Assert.DoesNotContain("--config", args);
            Assert.Equal("0.0.0.0:7100", args[args.IndexOf("--cluster-listen") + 1]);
            Assert.Equal("env-secret-value", launch.Environment["AMQL_CLUSTER_KEY"]);
            Assert.Contains("--state", args);

            // A model's own server gets the key (it coordinates with it) but not the port.
            var a = ServerLaunch.For(config, pool.Get("a")!.Entry, 8301).Arguments;
            Assert.DoesNotContain("--cluster-listen", a);

            Environment.SetEnvironmentVariable("AMQL_TEST_CLUSTER_KEY", null);
            Assert.Contains("not set", Assert.Throws<ManagerException>(() => ServerLaunch.For(config, node.Entry, 8300, nodeOnly: true)).Message);
        }
        finally
        {
            Environment.SetEnvironmentVariable("AMQL_TEST_CLUSTER_KEY", saved);
        }
    }

    [Fact]
    public void A_Manager_Without_Cluster_Settings_Starts_Servers_As_Before_With_A_State_File()
    {
        using var dir = new TempDir();
        var config = Load(dir, """{ "data_dir": "data", "models": [{ "id": "a", "path": "containers/a" }] }""");
        var pool = new ModelPool(config);
        Assert.Null(pool.Get(ServerLaunch.NodeId));
        var launch = ServerLaunch.For(config, config.Models[0], 8201);
        Assert.DoesNotContain("--cluster-name", launch.Arguments);
        Assert.Empty(launch.Environment);
        Assert.Contains("--state", launch.Arguments);
    }
}
