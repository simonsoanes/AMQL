using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Gui.Services;

namespace Amql.Tests;

/// <summary>
/// AMQL Studio's cluster management without its UI (src/Amql.Gui/Services/ServerClient.Cluster.cs and
/// ClusterModel.cs, compiled into this project): the client against a stub server that answers with the
/// documented JSON (docs/tensor-parallel.md, "What the API reports"; docs/server.md, "Clusters") and with
/// the shapes servers give today, and the page's logic over it: the probe (reachable, unreachable, wrong
/// key, another build, no container), a waiting and a ready model, the plan preview, Apply, the actions,
/// routes an older server lacks, and the key kept out of the settings and the command line.
/// </summary>
public sealed class StudioClusterTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-studio-cluster-" + Guid.NewGuid().ToString("N"));
    private readonly StubServer _server = new();
    private readonly ClusterSettings _settings = new();
    private int _saves;

    public StudioClusterTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (IOException)
        {
        }
    }

    private ServerClient Client() => new("http://127.0.0.1:8000", "", new HttpClient(_server));

    private ClusterModel Model(bool running = true) => new(_settings, () => running ? Client() : null, _dir, () => _saves++);

    // ── JSON the stub serves ────────────────────────────────────────────────

    private const string WaitingModels = """
        {"object": "list", "data": [
          {"id": "big", "object": "model", "state": "waiting", "in_flight": 0,
           "cluster": {"state": "waiting", "attempts": 4, "next_attempt_in_s": 11.2,
                       "last_error": "10.0.0.3:7100 refused the join: this node runs AMQL 1.2 and the coordinator 1.3",
                       "since": "2026-12-02T10:00:00Z", "capacity": 8589934592, "context": 32768, "key": "default", "refused": true, "formed": false,
                       "nodes": [{"address": "10.0.0.2:7100", "state": "ready", "capacity": 12884901888, "bytes": 0},
                                 {"address": "10.0.0.3:7100", "state": "refused", "error": "another build"}]}},
          {"id": "small", "object": "model", "state": "loaded", "in_flight": 1}
        ]}
        """;

    // A ready model as the server reports it: nodes[] with state and bytes, node_states (deprecated) beside it.
    private const string ReadyModels = """
        {"object": "list", "data": [
          {"id": "big", "object": "model", "state": "loaded", "in_flight": 2,
           "cluster": {"nodes": [{"address": "10.0.0.2:7100", "capacity": 10737418240, "node": 1, "state": "ready", "error": null, "bytes": 5368709120}],
                       "capacity": null, "context": null, "key": "default", "state": "ready", "attempts": 1, "next_attempt_in_s": null,
                       "last_error": null, "since": "2026-12-02T10:00:00.0000000+00:00", "refused": false, "formed": true,
                       "node_states": [{"address": "coordinator", "state": "ready", "bytes_held": 4294967296, "capacity": 8589934592},
                                       {"address": "10.0.0.2:7100", "state": "ready", "bytes_held": 5368709120, "capacity": 10737418240}]}}
        ]}
        """;

    // An older server, from before the cluster report: the distribution's nodes, "formed", and node_states while formed.
    private const string ReadyModelsOlder = """
        {"object": "list", "data": [
          {"id": "big", "object": "model", "state": "loaded", "in_flight": 2,
           "cluster": {"nodes": [{"address": "10.0.0.2:7100", "capacity": null}],
                       "capacity": null, "context": null, "key": "default", "formed": true,
                       "node_states": [{"address": "coordinator", "state": "ready", "bytes_held": 4294967296, "capacity": 8589934592},
                                       {"address": "10.0.0.2:7100", "state": "ready", "bytes_held": 5368709120, "capacity": 10737418240}]}}
        ]}
        """;

    private const string ClusterToday = """
        {"listening": "0.0.0.0:7100", "keys": ["default"], "coordinating": [],
         "memberships": [{"id": "m1", "model": "other", "container": "abc", "coordinator": "10.0.0.9:7100",
                          "bytes_held": 2147483648, "capacity": 4294967296, "key": "default", "since": "2026-12-02T09:00:00.0000000Z"}]}
        """;

    private const string ProbeAnswer = """
        {"build": "1.3+abc", "nodes": [
          {"address": "10.0.0.2:7100", "reachable": true, "key_ok": true, "version": "1.3+abc", "same_build": true,
           "device": "RTX 5090", "free_bytes": 22548578304, "capacity": 21474836480, "has_container": null, "state": "ready", "error": null},
          {"address": "10.0.0.3:7100", "reachable": false, "key_ok": null, "version": null, "same_build": null, "device": null,
           "free_bytes": null, "capacity": null, "has_container": null, "state": "unreachable", "error": "connection refused"},
          {"address": "10.0.0.4:7100", "reachable": true, "key_ok": false, "version": null, "same_build": null, "device": null,
           "free_bytes": null, "capacity": null, "has_container": null, "state": "refused", "error": "the node does not hold this key"},
          {"address": "10.0.0.5:7100", "reachable": true, "key_ok": true, "version": "1.2+def", "same_build": false, "device": null,
           "free_bytes": null, "capacity": null, "has_container": null, "state": "refused", "error": "the node runs 1.2+def, this host 1.3+abc"},
          {"address": "10.0.0.6:7100", "reachable": true, "key_ok": true, "version": "1.3+abc", "same_build": true,
           "device": "RTX 4090", "free_bytes": 1073741824, "capacity": 805306368, "has_container": false, "state": "refused", "error": null}
        ]}
        """;

    // A plan as the server gives it (docs/server.md, "Plan"): the shard plan as the planner writes it (PascalCase),
    // the coordinator first in nodes[], the probe beside it.
    private const string PlanAnswer = """
        {"model": "big",
         "distribution": {"nodes": [{"address": "10.0.0.2:7100", "capacity": null}, {"address": "10.0.0.6:7100", "capacity": null}],
                          "capacity": null, "context": 32768, "key": "default"},
         "plan": {"Capacities": [12884901888, 12884901888, 3221225472], "Bytes": [6442450944, 5368709120, 3221225472],
                  "FixedBytes": 1073741824, "PlannedContext": 32768, "PlannedSequences": 1, "KvFormat": "fp16", "FfnUnitRows": 32,
                  "Operators": [{"Layer": 0, "Ffn": false, "What": "softmax attention", "Divisible": true, "Units": 8, "Label": "0.mixer"},
                                {"Layer": 0, "Ffn": true, "What": "dense FFN", "Divisible": true, "Units": 384, "Label": "0.ffn"},
                                {"Layer": 1, "Ffn": false, "What": "linear attention", "Divisible": false, "Units": 1, "Label": "1.mixer"},
                                {"Layer": 1, "Ffn": true, "What": "dense FFN", "Divisible": true, "Units": 384, "Label": "1.ffn"}],
                  "Mixers": [], "Ffns": [], "Fingerprint": "f00d", "Defaults": []},
         "plan_text": "shard plan f00d: 3 nodes",
         "nodes": [{"address": "coordinator", "node": 0, "bytes": 6442450944, "capacity": 12884901888, "error": null},
                   {"address": "10.0.0.2:7100", "node": 1, "bytes": 5368709120, "capacity": 12884901888, "error": null},
                   {"address": "10.0.0.6:7100", "node": 2, "bytes": 3221225472, "capacity": 3221225472, "error": null}],
         "probe": {"build": "1.3+abc", "nodes": [
           {"address": "10.0.0.2:7100", "reachable": true, "key_ok": true, "version": "1.3+abc", "same_build": true, "device": "RTX 5090",
            "free_bytes": 22548578304, "capacity": 21474836480, "has_container": true, "state": "ready", "error": null},
           {"address": "10.0.0.6:7100", "reachable": true, "key_ok": true, "version": "1.3+abc", "same_build": true, "device": "RTX 4090",
            "free_bytes": 1073741824, "capacity": 805306368, "has_container": true, "state": "ready", "error": null}]},
         "error": null}
        """;

    // ── the client ──────────────────────────────────────────────────────────

    [Fact]
    public async Task A_waiting_model_reports_its_reason_attempts_and_nodes()
    {
        _server.On("GET", "/v1/models", 200, WaitingModels);
        var r = await Client().GetModelInfosAsync();
        Assert.True(r.Ok);
        var big = r.Value!.Single(m => m.Id == "big");
        Assert.Equal("waiting", big.State);
        var c = big.Cluster!;
        Assert.True(c.StateReported);
        Assert.Equal("waiting", c.State);
        Assert.Equal(4, c.Attempts);
        Assert.Equal(11.2, c.NextAttemptInSeconds);
        Assert.Contains("refused the join", c.LastError);
        Assert.Equal(2, c.Nodes.Count);
        Assert.Equal("refused", c.Nodes[1].State);
        Assert.Equal("another build", c.Nodes[1].Error);
        Assert.Equal(12884901888, c.Nodes[0].Capacity);
        Assert.True(c.Refused);
        Assert.Null(r.Value!.Single(m => m.Id == "small").Cluster);

        string text = ClusterModel.StateText(big, DateTimeOffset.Now);
        Assert.StartsWith("waiting: 10.0.0.3:7100 refused the join", text);
        Assert.Contains("refused: a node must be fixed", text);
        Assert.Contains("next attempt in 12 s, attempt 4", text);
    }

    [Fact]
    public async Task A_ready_model_reads_its_nodes_and_leaves_the_coordinator_out()
    {
        _server.On("GET", "/v1/models", 200, ReadyModels);
        var r = await Client().GetModelInfosAsync();
        var c = r.Value!.Single().Cluster!;
        Assert.True(c.StateReported);
        Assert.Equal("ready", c.State);
        Assert.True(c.Formed);
        Assert.False(c.Refused);
        var node = Assert.Single(c.Nodes);
        Assert.Equal("ready", node.State);
        Assert.Equal(5368709120, node.Bytes);
        Assert.Equal(10737418240, node.Capacity);
        Assert.Equal("ready across 2 servers · 5.0 GB on the other servers · 2 in flight", ClusterModel.StateText(r.Value!.Single(), DateTimeOffset.Now));
    }

    [Fact]
    public async Task An_older_servers_ready_model_merges_node_states_without_the_coordinator()
    {
        _server.On("GET", "/v1/models", 200, ReadyModelsOlder);
        var r = await Client().GetModelInfosAsync();
        var c = r.Value!.Single().Cluster!;
        Assert.False(c.StateReported);
        Assert.Equal("ready", c.State);
        Assert.True(c.Formed);
        var node = Assert.Single(c.Nodes);
        Assert.Equal("ready", node.State);
        Assert.Equal(5368709120, node.Bytes);
        Assert.Equal(10737418240, node.Capacity);
        Assert.Equal("ready across 2 servers · 5.0 GB on the other servers · 2 in flight", ClusterModel.StateText(r.Value!.Single(), DateTimeOffset.Now));
    }

    [Fact]
    public async Task The_probe_reads_every_kind_of_node()
    {
        _server.On("POST", "/v1/cluster/probe", 200, ProbeAnswer);
        var r = await Client().ProbeAsync(["10.0.0.2:7100", "10.0.0.3:7100"]);
        Assert.True(r.Ok);
        var body = JsonNode.Parse(_server.Requests.Single().Body!)!;
        Assert.Equal("10.0.0.2:7100", body["nodes"]![0]!.GetValue<string>());
        Assert.Equal("1.3+abc", r.Value!.Build);

        var p = r.Value.Nodes.ToDictionary(x => x.Address);
        Assert.Null(ClusterModel.Problem(p["10.0.0.2:7100"], null));
        Assert.Equal("RTX 5090", p["10.0.0.2:7100"].Device);
        Assert.Equal(21474836480, p["10.0.0.2:7100"].Capacity);
        Assert.Equal("ready", p["10.0.0.2:7100"].State);
        Assert.Equal("unreachable: connection refused", ClusterModel.Problem(p["10.0.0.3:7100"], null));
        Assert.Equal("wrong key: it does not hold the cluster key it was probed with (the node does not hold this key)", ClusterModel.Problem(p["10.0.0.4:7100"], null));
        Assert.StartsWith("another build: it runs 1.2+def", ClusterModel.Problem(p["10.0.0.5:7100"], null));
        Assert.EndsWith("(the node runs 1.2+def, this host 1.3+abc)", ClusterModel.Problem(p["10.0.0.5:7100"], null));
        Assert.StartsWith("container missing", ClusterModel.Problem(p["10.0.0.6:7100"], null));
        Assert.StartsWith("not enough room: its share needs 3.0 GB and it has 1.0 GB free",
            ClusterModel.Problem(p["10.0.0.6:7100"] with { HasContainer = true }, 3221225472));
    }

    [Fact]
    public async Task A_refusal_carries_the_servers_own_words_and_code()
    {
        _server.On("GET", "/v1/cluster", 501,
            """{"error": {"message": "this server has no CUDA device: clusters need one", "type": "not_implemented", "param": null, "code": "cluster_not_available"}}""");
        var r = await Client().GetClusterAsync();
        Assert.False(r.Ok);
        Assert.False(r.RouteMissing);
        Assert.Equal(501, r.Status);
        Assert.Equal("cluster_not_available", r.Code);
        Assert.Equal("this server has no CUDA device: clusters need one", r.Error);
    }

    [Fact]
    public async Task A_route_the_server_lacks_is_told_apart_from_a_refusal()
    {
        _server.On("POST", "/v1/models/missing/cluster/plan", 404,
            """{"error": {"message": "the model 'missing' was not found", "type": "invalid_request_error", "code": "model_not_found"}}""");
        var refused = await Client().PlanAsync("missing", new JsonObject { ["nodes"] = new JsonArray("a:1") });
        Assert.False(refused.RouteMissing);
        Assert.Equal("the model 'missing' was not found", refused.Error);

        // No route at all (an older build): ASP.NET's empty 404.
        var missing = await Client().ProbeAsync(["10.0.0.2:7100"]);
        Assert.True(missing.RouteMissing);
        Assert.False(missing.Ok);
    }

    [Fact]
    public async Task A_server_that_does_not_answer_is_said_so()
    {
        _server.Fail = new HttpRequestException("No connection could be made");
        var r = await Client().GetModelInfosAsync();
        Assert.Equal(0, r.Status);
        Assert.StartsWith("the server did not answer: No connection could be made", r.Error);
    }

    // ── the page's logic ────────────────────────────────────────────────────

    [Fact]
    public async Task Refresh_shows_the_models_across_servers_and_this_hosts_part()
    {
        _server.On("GET", "/v1/models", 200, WaitingModels);
        _server.On("GET", "/v1/cluster", 200, ClusterToday);
        var model = Model();
        int changed = 0;
        model.Changed += () => changed++;
        await model.RefreshAsync();
        Assert.Null(model.Unavailable);
        Assert.Null(model.RefreshError);
        Assert.Equal("big", Assert.Single(model.Distributed).Id);
        Assert.Equal("0.0.0.0:7100", model.Info!.Listening);
        Assert.Equal(new[] { "default" }, model.Info.Keys);
        var membership = Assert.Single(model.Info.Memberships);
        Assert.Equal(2147483648, membership.BytesHeld);
        Assert.True(changed > 0);
    }

    [Fact]
    public async Task Without_a_cluster_engine_the_servers_reason_turns_clusters_off()
    {
        _server.On("GET", "/v1/models", 200, """{"data": []}""");
        _server.On("GET", "/v1/cluster", 501, """{"error": {"message": "--cpu: clusters run on the GPU", "code": "cluster_not_available"}}""");
        var model = Model();
        await model.RefreshAsync();
        Assert.Equal("--cpu: clusters run on the GPU", model.Unavailable);
        var run = new ClusterRun("big", null);
        run.Tick("10.0.0.2:7100", true);
        Assert.Equal("--cpu: clusters run on the GPU", model.Validate(run));
    }

    [Fact]
    public async Task With_no_server_running_nothing_is_called()
    {
        var model = Model(running: false);
        await model.RefreshAsync();
        Assert.Equal(ClusterModel.NotRunning, model.Unavailable);
        Assert.False((await model.RetryAsync("big")).Ok);
        Assert.Empty(_server.Requests);
    }

    [Fact]
    public async Task The_probe_fills_each_saved_servers_row()
    {
        _server.On("POST", "/v1/cluster/probe", 200, ProbeAnswer);
        var model = Model();
        Assert.Null(model.SaveServer(null, "gpu-2", "10.0.0.2:7100"));
        Assert.Null(model.SaveServer(null, "", "10.0.0.3:7100"));
        await model.ProbeAsync();
        var good = model.Summarize("10.0.0.2:7100");
        Assert.Equal("reachable", good.Status);
        Assert.Equal("1.3+abc (same build)", good.Build);
        Assert.Equal("21.0 GB free", good.Free);
        Assert.True(good.Good);
        var down = model.Summarize("10.0.0.3:7100");
        Assert.Equal("unreachable: connection refused", down.Status);
        Assert.False(down.Good);
        Assert.Equal("gpu-2", model.LabelOf("10.0.0.2:7100"));
        Assert.Equal("10.0.0.3:7100", model.LabelOf("10.0.0.3:7100"));
    }

    [Fact]
    public async Task A_server_with_a_different_cluster_key_is_probed_and_run_with_its_own()
    {
        _server.On("POST", "/v1/cluster/probe", 200, ProbeAnswer);
        _server.On("GET", "/v1/models", 200, """{"data": [{"id": "big", "state": "unloaded"}]}""");
        _server.On("POST", "/v1/models/big/cluster/plan", 200, PlanAnswer);
        var model = Model();
        Assert.Null(model.SaveServer(null, "gpu-2", "10.0.0.2:7100", key: "other-secret"));
        Assert.Null(model.SaveServer(null, "laptop", "10.0.0.6:7100"));
        Assert.True(_settings.Servers[0].HasOwnKey);
        Assert.DoesNotContain("other-secret", _settings.Servers[0].ProtectedKey!, StringComparison.Ordinal);

        await model.ProbeAsync();
        var probes = _server.Requests.Where(q => q.Path == "/v1/cluster/probe").Select(q => JsonNode.Parse(q.Body!)!.AsObject()).ToList();
        Assert.Equal(2, probes.Count);
        Assert.Contains(probes, b => (string?)b["key"] == "other-secret" && b["nodes"]!.AsArray().Single()!.GetValue<string>() == "10.0.0.2:7100");
        Assert.Contains(probes, b => b["key"] is null && b["nodes"]!.AsArray().Single()!.GetValue<string>() == "10.0.0.6:7100");

        // Servers holding different keys cannot share one cluster.
        var mixed = new ClusterRun("big", null);
        mixed.Tick("10.0.0.2:7100", true);
        mixed.Tick("10.0.0.6:7100", true);
        Assert.Contains("different cluster keys", model.Validate(mixed));

        var run = new ClusterRun("big", null);
        run.Tick("10.0.0.2:7100", true);
        Assert.Null((await model.PreviewAsync(run)).Error);
        var plan = JsonNode.Parse(_server.Requests.Last(q => q.Path.EndsWith("/plan", StringComparison.Ordinal)).Body!)!.AsObject();
        Assert.Equal("other-secret", (string?)plan["key"]);

        // Back to this server's key.
        Assert.Null(model.SaveServer(0, "gpu-2", "10.0.0.2:7100", useThisServersKey: true));
        Assert.False(_settings.Servers[0].HasOwnKey);
        Assert.Null(model.Validate(mixed));
    }

    [Fact]
    public void Unticking_this_server_puts_the_layers_on_the_others_alone()
    {
        var run = new ClusterRun("big", null) { CoordinatorCapacity = "12" };
        run.Tick("10.0.0.2:7100", true);
        Assert.Equal("12GiB", (string?)ClusterModel.Distribution(run, load: false)["capacity"]);
        run.ThisServer = false;
        run.CoordinatorCapacity = "nonsense";   // not asked for while unticked
        Assert.Equal(0, (int)ClusterModel.Distribution(run, load: false)["capacity"]!);
        Assert.Null(Model().Validate(run));
    }

    [Fact]
    public async Task With_this_server_stopped_the_app_probes_the_others_itself()
    {
        var model = Model(running: false);
        Assert.Null(model.SaveServer(null, "nobody", "127.0.0.1:1"));
        await model.ProbeAsync();
        Assert.Contains("No cluster key is saved", model.ProbeError);   // nothing to prove yet

        Assert.Null(model.SaveServer(0, "nobody", "127.0.0.1:1", key: "sesame"));
        await model.ProbeAsync();
        Assert.Null(model.ProbeError);
        Assert.StartsWith("unreachable", model.Summarize("127.0.0.1:1").Status);
        Assert.Empty(_server.Requests);

        // A remote server's page still probes through that server.
        var remote = new ClusterModel(_settings, () => null, _dir, () => { }) { NoServer = "gone", ProbeFromHere = false };
        await remote.ProbeAsync();
        Assert.Equal("gone", remote.ProbeError);
    }

    [Fact]
    public async Task Without_the_probe_route_the_probe_is_off_with_the_reason_and_not_asked_again()
    {
        var model = Model();
        model.SaveServer(null, "gpu-2", "10.0.0.2:7100");
        await model.ProbeAsync();
        Assert.Equal(ClusterModel.NoProbe, model.ProbeUnsupported);
        Assert.Equal(ClusterModel.NoProbe, model.Summarize("10.0.0.2:7100").Status);
        await model.ProbeAsync();
        Assert.Single(_server.Requests);
    }

    [Fact]
    public async Task The_preview_shows_bytes_per_node_what_divides_and_each_nodes_problem()
    {
        _server.On("GET", "/v1/models", 200, """{"data": [{"id": "big", "state": "unloaded"}]}""");
        _server.On("POST", "/v1/models/big/cluster/plan", 200, PlanAnswer);
        var model = Model();
        model.SaveServer(null, "gpu-2", "10.0.0.2:7100");
        model.SaveServer(null, "laptop", "10.0.0.6:7100");
        var run = new ClusterRun("big", null);
        run.Tick("10.0.0.2:7100", true);
        run.Tick("10.0.0.6:7100", true);
        run.Context = "32K";
        var preview = await model.PreviewAsync(run);
        Assert.Null(preview.Error);
        Assert.Collection(preview.Nodes,
            n => { Assert.Equal("This server", n.Label); Assert.Equal("6.0 GB of 12.0 GB", n.Share); Assert.Null(n.Problem); },
            n => { Assert.Equal("gpu-2", n.Label); Assert.Equal("5.0 GB of 12.0 GB", n.Share); Assert.Null(n.Problem); },
            n => { Assert.Equal("laptop", n.Label); Assert.StartsWith("not enough room: its share needs 3.0 GB and it has 1.0 GB free", n.Problem); });
        Assert.True(preview.HasProblems);
        Assert.Equal("Divided between the nodes: 2 FFNs (dense FFN), 1 mixer (softmax attention). Held whole by one node: 1 mixer (linear attention). " +
                     "On this server alone: the embedding, head and norms (1.0 GB).", preview.Divisions);
        Assert.Equal("shard plan f00d: 3 nodes", preview.PlanText);

        // The plan was asked for without loading, with the ticked nodes and the context in tokens.
        var body = JsonNode.Parse(_server.Requests.Single(q => q.Path.EndsWith("/plan", StringComparison.Ordinal)).Body!)!.AsObject();
        Assert.False(body.ContainsKey("load"));
        Assert.Equal(32768, body["context"]!.GetValue<int>());
        Assert.Equal(2, body["nodes"]!.AsArray().Count);
        Assert.DoesNotContain(_server.Requests, q => q.Method == "PUT");
    }

    [Fact]
    public async Task A_preview_of_a_model_the_server_does_not_list_plans_its_container_and_adds_nothing()
    {
        _server.On("GET", "/v1/models", 200, """{"data": [{"id": "other", "state": "loaded"}]}""");
        _server.On("POST", "/v1/cluster/plan", 200, PlanAnswer);
        var model = Model();
        var run = new ClusterRun("big", new JsonObject { ["id"] = "big", ["path"] = "D:/models/big" });
        run.Tick("10.0.0.2:7100", true);
        var preview = await model.PreviewAsync(run);
        Assert.Null(preview.Error);
        Assert.Equal("6.0 GB of 12.0 GB", preview.Nodes[0].Share);
        var body = JsonNode.Parse(_server.Requests.Single(q => q.Path == "/v1/cluster/plan").Body!)!.AsObject();
        Assert.Equal("D:/models/big", body["container"]!.GetValue<string>());
        Assert.Equal("10.0.0.2:7100", body["nodes"]![0]!.GetValue<string>());
        Assert.DoesNotContain(_server.Requests, q => q.Method == "PUT" || q.Path.StartsWith("/v1/models/big", StringComparison.Ordinal));

        // An older server without that route: the probe alone, said so, and still nothing added.
        var older = new StubServer();
        older.On("GET", "/v1/models", 200, """{"data": []}""");
        var model2 = new ClusterModel(_settings, () => new ServerClient("http://127.0.0.1:8000", "", new HttpClient(older)), _dir, () => { });
        var partial = await model2.PreviewAsync(run);
        Assert.Equal(ClusterModel.NoContainerPlan, partial.Note);
        Assert.Null(model2.PlanUnsupported);
        Assert.DoesNotContain(older.Requests, q => q.Method == "PUT");
    }

    [Fact]
    public void A_plan_with_experts_a_divided_head_a_drafter_and_staging_says_what_is_where()
    {
        var plan = ClusterJson.Plan(JsonNode.Parse("""
            {"model": "moe",
             "plan": {"Capacities": [8589934592, 8589934592], "Bytes": [6442450944, 5368709120], "FixedBytes": 2147483648,
                      "Operators": [{"Layer": 0, "Ffn": false, "What": "softmax attention", "Divisible": true, "Units": 8},
                                    {"Layer": 0, "Ffn": true, "Experts": true, "What": "routed experts", "Divisible": true, "Units": 128}],
                      "HeadOperator": {"Layer": -1, "Ffn": false, "What": "LM head", "Divisible": true, "Units": 64},
                      "Head": [[1, 0, 32], [1, 32, 32]], "HeadRows": 262144, "EmbeddingOnDevice": true,
                      "DrafterBytes": 536870912, "StagingBytes": 268435456, "Fingerprint": "beef"},
             "plan_text": "shard plan beef: 2 nodes",
             "nodes": [{"address": "coordinator", "node": 0, "bytes": 6442450944, "capacity": 8589934592, "error": null},
                       {"address": "10.0.0.2:7100", "node": 1, "bytes": 5368709120, "capacity": 8589934592, "error": null}],
             "probe": {"build": "x", "nodes": []}, "error": null}
            """));
        Assert.Equal(6442450944, plan.Coordinator!.Bytes);
        Assert.Equal(5368709120, Assert.Single(plan.Nodes).Bytes);
        Assert.Equal("Divided between the nodes: experts in 1 layer (routed experts), 1 mixer (softmax attention), 1 head (LM head). " +
                     "On this server alone: the embedding, norms, routers, the drafter (512 MB) and staging buffers (256 MB) (2.0 GB).",
            ClusterModel.Divisions(plan));

        // A plan that cannot be made: no plan, the reason, and the node that caused it.
        var refused = ClusterJson.Plan(JsonNode.Parse("""
            {"model": "big", "plan": null, "plan_text": null,
             "nodes": [{"address": "coordinator", "node": 0, "bytes": null, "capacity": 1073741824, "error": null},
                       {"address": "10.0.0.2:7100", "node": 1, "bytes": null, "capacity": null, "error": "the node does not hold this key"}],
             "probe": {"build": "x", "nodes": [{"address": "10.0.0.2:7100", "reachable": true, "key_ok": false, "state": "refused",
                                                 "error": "the node does not hold this key"}]},
             "error": "10.0.0.2:7100 refused: the node does not hold this key"}
            """));
        Assert.Null(refused.PlanText);
        Assert.Equal("10.0.0.2:7100 refused: the node does not hold this key", refused.Error);
        Assert.Equal("the node does not hold this key", Assert.Single(refused.Nodes).Error);
        Assert.False(refused.Nodes[0].Probe!.KeyOk);
        Assert.Equal("", ClusterModel.Divisions(refused));
    }

    [Fact]
    public async Task Without_the_plan_route_the_preview_falls_back_to_the_probe_and_Apply_still_works()
    {
        _server.On("GET", "/v1/models", 200, """{"data": [{"id": "big", "state": "unloaded"}]}""");
        _server.On("PUT", "/v1/models/big/cluster", 200,
            """{"model": "big", "state": "loaded", "distribution": {"nodes": [{"address": "10.0.0.2:7100", "capacity": null}], "formed": true, "node_states": [{"address": "10.0.0.2:7100", "state": "ready", "bytes_held": 1073741824}]}}""");
        var model = Model();
        var run = new ClusterRun("big", null);
        run.Tick("10.0.0.2:7100", true);
        var preview = await model.PreviewAsync(run);
        Assert.Equal(ClusterModel.NoPlan, model.PlanUnsupported);
        Assert.Null(preview.Error);
        Assert.StartsWith(ClusterModel.NoPlan, preview.Note);
        Assert.Equal(2, preview.Nodes.Count);

        var outcome = await model.ApplyAsync(run);
        Assert.True(outcome.Ok, outcome.Message);
        Assert.Contains("ready across 2 servers", outcome.Message);
    }

    [Fact]
    public async Task Apply_lists_a_model_the_server_does_not_know_then_sets_the_distribution_and_loads()
    {
        _server.On("GET", "/v1/models", 200, """{"data": [{"id": "other", "state": "loaded"}]}""");
        _server.On("PUT", "/v1/models/new-model", 201, """{"id": "new-model", "state": "unloaded", "in_flight": 0}""");
        _server.On("PUT", "/v1/models/new-model/cluster", 200,
            """{"model": "new-model", "state": "loading", "distribution": {"nodes": [], "formed": false}}""");
        var model = Model();
        var entry = new JsonObject { ["id"] = "new-model", ["path"] = "D:/models/new-model", ["format"] = "nvfp4" };
        var run = new ClusterRun("new-model", entry);
        run.Tick("10.0.0.2:7100", true);
        run.Tick("10.0.0.3:7100", true);
        run.Capacities["10.0.0.3:7100"] = "12";
        run.CoordinatorCapacity = "512MB";
        var outcome = await model.ApplyAsync(run);
        Assert.True(outcome.Ok, outcome.Message);

        var put = _server.Requests.Single(q => q.Method == "PUT" && q.Path == "/v1/models/new-model");
        Assert.Equal("D:/models/new-model", JsonNode.Parse(put.Body!)!["path"]!.GetValue<string>());
        Assert.False(JsonNode.Parse(put.Body!)!.AsObject().ContainsKey("load"));
        var cluster = JsonNode.Parse(_server.Requests.Single(q => q.Path == "/v1/models/new-model/cluster").Body!)!.AsObject();
        Assert.True(cluster["load"]!.GetValue<bool>());
        Assert.Equal("10.0.0.2:7100", cluster["nodes"]![0]!.GetValue<string>());
        Assert.Equal("10.0.0.3:7100", cluster["nodes"]![1]!["address"]!.GetValue<string>());
        Assert.Equal("12GiB", cluster["nodes"]![1]!["capacity"]!.GetValue<string>());
        Assert.Equal("512MB", cluster["capacity"]!.GetValue<string>());
        Assert.False(cluster.ContainsKey("context"));
        Assert.False(cluster.ContainsKey("key"));
        Assert.False(cluster.ContainsKey("key_name"));
        // The PUT of the model came before the distribution.
        Assert.True(_server.Requests.FindIndex(q => q.Path == "/v1/models/new-model") < _server.Requests.FindIndex(q => q.Path == "/v1/models/new-model/cluster"));
    }

    [Fact]
    public async Task Apply_shows_the_servers_refusal_as_worded()
    {
        _server.On("GET", "/v1/models", 200, """{"data": [{"id": "big", "state": "unloaded"}]}""");
        _server.On("PUT", "/v1/models/big/cluster", 503,
            """{"error": {"message": "the distribution names no key and this host has no default cluster key", "code": "model_load_failed"}}""");
        var model = Model();
        var run = new ClusterRun("big", null);
        run.Tick("10.0.0.2:7100", true);
        var outcome = await model.ApplyAsync(run);
        Assert.False(outcome.Ok);
        Assert.Equal("the distribution names no key and this host has no default cluster key", outcome.Message);
        Assert.DoesNotContain(_server.Requests, q => q.Method == "PUT" && q.Path == "/v1/models/big");
    }

    [Fact]
    public async Task Apply_whose_nodes_are_not_there_yet_is_set_and_waits()
    {
        _server.On("GET", "/v1/models", 200, WaitingModels);
        _server.On("PUT", "/v1/models/big/cluster", 503,
            """{"error": {"message": "the model 'big' is waiting for its cluster: 10.0.0.3:7100 cannot be reached", "type": "server_error", "param": null, "code": "model_waiting_for_cluster"}}""");
        var model = Model();
        var run = new ClusterRun("big", null);
        run.Tick("10.0.0.2:7100", true);
        run.Tick("10.0.0.3:7100", true);
        var outcome = await model.ApplyAsync(run);
        Assert.True(outcome.Ok, outcome.Message);
        Assert.StartsWith("big is set to run across 3 servers: waiting: 10.0.0.3:7100 refused the join", outcome.Message);
    }

    [Fact]
    public async Task Retry_uses_the_retry_route_and_falls_back_to_a_load_without_it()
    {
        _server.On("POST", "/v1/models/big/cluster/retry", 202,
            """
            {"nodes": [{"address": "10.0.0.2:7100", "node": 1, "capacity": null, "state": "unreachable", "error": "cannot connect", "bytes": null}],
             "capacity": null, "context": null, "key": "default", "state": "forming", "attempts": 5, "next_attempt_in_s": null,
             "last_error": "10.0.0.2:7100 cannot be reached", "since": "2026-12-02T10:00:00.0000000+00:00", "refused": false, "formed": false}
            """);
        var model = Model();
        var retried = await model.RetryAsync("big");
        Assert.True(retried.Ok);
        Assert.Equal("big: trying again now (forming).", retried.Message);
        Assert.Contains(_server.Requests, q => q.Path == "/v1/models/big/cluster/retry");

        var older = new StubServer();
        older.On("POST", "/v1/models/big/load", 200, """{"id": "big", "state": "loaded"}""");
        var model2 = new ClusterModel(_settings, () => new ServerClient("http://127.0.0.1:8000", "", new HttpClient(older)), _dir, () => { });
        var outcome = await model2.RetryAsync("big");
        Assert.True(outcome.Ok, outcome.Message);
        Assert.Equal(ClusterModel.NoRetry, model2.RetryUnsupported);
        Assert.Contains(older.Requests, q => q.Path == "/v1/models/big/load");
        // Known now: the next retry loads at once.
        await model2.RetryAsync("big");
        Assert.Single(older.Requests, q => q.Path.EndsWith("/retry", StringComparison.Ordinal));
    }

    [Fact]
    public async Task Run_locally_removes_the_distribution_and_unload_unloads()
    {
        _server.On("DELETE", "/v1/models/big/cluster", 200, """{"id": "big", "state": "unloaded"}""");
        _server.On("POST", "/v1/models/big/unload", 200, """{"id": "big", "state": "unloaded"}""");
        var model = Model();
        Assert.True((await model.RunLocallyAsync("big")).Ok);
        Assert.True((await model.UnloadAsync("big")).Ok);
        Assert.Contains(_server.Requests, q => q is { Method: "DELETE", Path: "/v1/models/big/cluster" });
        Assert.Contains(_server.Requests, q => q is { Method: "POST", Path: "/v1/models/big/unload" });

        _server.On("DELETE", "/v1/models/big/cluster", 404,
            """{"error": {"message": "the model 'big' has no distribution: it loads on this host alone", "code": "no_distribution"}}""");
        var refused = await model.RunLocallyAsync("big");
        Assert.False(refused.Ok);
        Assert.Equal("the model 'big' has no distribution: it loads on this host alone", refused.Message);
    }

    // ── this server, the key ────────────────────────────────────────────────

    [Fact]
    public void Start_flags_carry_the_listen_address_and_capacity_never_the_key()
    {
        Assert.Empty(ClusterModel.ServerArguments(_settings));
        _settings.AcceptJoins = true;
        _settings.ListenPort = 7200;
        _settings.CapacityGb = 12.5;
        _settings.ProtectedKey = SecretStore.Protect("s3cret-key", _dir, ClusterModel.KeyFileName);
        var args = ClusterModel.ServerArguments(_settings);
        Assert.Equal(new[] { "--cluster-listen", "0.0.0.0:7200", "--cluster-capacity", "12.5" }, args);
        Assert.DoesNotContain(args, a => a.Contains("s3cret", StringComparison.Ordinal));
        Assert.Equal("s3cret-key", ClusterModel.ServerEnvironment(_settings, _dir)["AMQL_CLUSTER_KEY"]);

        // The app's own start: a node-only server (no models) with the key in its environment, not its arguments.
        var profile = new ServerProfile { Port = 8123, Cluster = _settings };
        var (info, commandLine) = ServerLaunch.StartInfo("amql-server.exe", [], null, null, profile, _dir);
        Assert.Equal("s3cret-key", info.Environment["AMQL_CLUSTER_KEY"]);
        Assert.DoesNotContain(info.ArgumentList, a => a.Contains("s3cret", StringComparison.Ordinal));
        Assert.DoesNotContain("s3cret", commandLine, StringComparison.Ordinal);
        Assert.DoesNotContain("--config", info.ArgumentList);
        Assert.Equal(new[] { "--urls", "http://127.0.0.1:8123", "--cluster-listen", "0.0.0.0:7200", "--cluster-capacity", "12.5" }, info.ArgumentList);
    }

    [Fact]
    public void The_prefix_cache_settings_become_server_flags()
    {
        var profile = new ServerProfile
        {
            KvGpuReserveGb = 8, KvGpuBudgetGb = 20, KvIdleSeconds = 120, KvDisk = true, KvDiskBudgetGb = 50, KvExpireSeconds = 600,
        };
        var args = ServerLaunch.Arguments(profile);
        string? Val(string flag)
        {
            int i = args.IndexOf(flag);
            return i >= 0 && i + 1 < args.Count ? args[i + 1] : null;
        }
        Assert.Equal("8", Val("--kv-gpu-reserve"));
        Assert.Equal("20", Val("--kv-gpu-budget"));
        Assert.Equal("120", Val("--kv-idle"));
        Assert.Equal("50", Val("--kv-disk-budget"));
        Assert.Equal("600", Val("--kv-expire"));
        Assert.Contains("--kv-disk", args);
        // Dynamic by default: no budget/reserve flag, and the disk budget only with the disk tier on.
        var dynamic = ServerLaunch.Arguments(new ServerProfile());
        Assert.DoesNotContain("--kv-gpu-budget", dynamic);
        Assert.DoesNotContain("--kv-gpu-reserve", dynamic);
        Assert.DoesNotContain("--kv-disk-budget", dynamic);
    }

    [Fact]
    public async Task The_key_is_saved_protected_and_set_on_the_running_server()
    {
        _server.On("PUT", "/v1/cluster/key", 200, """{"name": "default", "set": true}""");
        _server.On("GET", "/v1/models", 200, """{"data": []}""");
        _server.On("GET", "/v1/cluster", 200, """{"listening": null, "keys": ["default"], "memberships": []}""");
        var model = Model();
        var outcome = await model.SetKeyAsync("s3cret-key");
        Assert.True(outcome.Ok, outcome.Message);
        Assert.DoesNotContain("s3cret", outcome.Message, StringComparison.Ordinal);
        Assert.True(_saves > 0);
        Assert.True(_settings.HasKey);
        Assert.DoesNotContain("s3cret", _settings.ProtectedKey!, StringComparison.Ordinal);
        Assert.DoesNotContain("s3cret", JsonSerializer.Serialize(_settings), StringComparison.Ordinal);
        Assert.Equal("s3cret-key", SecretStore.Unprotect(_settings.ProtectedKey, _dir));
        var put = _server.Requests.Single(q => q.Path == "/v1/cluster/key");
        Assert.Equal("s3cret-key", JsonNode.Parse(put.Body!)!["key"]!.GetValue<string>());

        _server.On("DELETE", "/v1/cluster/key", 200, """{"name": null, "cleared": true}""");
        Assert.True((await model.ClearKeyAsync()).Ok);
        Assert.False(_settings.HasKey);
        Assert.Empty(ClusterModel.ServerEnvironment(_settings, _dir));
    }

    [Fact]
    public async Task A_key_set_with_no_server_running_waits_for_the_start()
    {
        var model = Model(running: false);
        var outcome = await model.SetKeyAsync("another");
        Assert.True(outcome.Ok);
        Assert.Equal("another", ClusterModel.ServerEnvironment(_settings, _dir)["AMQL_CLUSTER_KEY"]);
        Assert.Empty(_server.Requests);
    }

    [Fact]
    public void The_secret_store_round_trips_and_stores_nothing_in_clear()
    {
        string stored = SecretStore.Protect("pa55-word", _dir, "k");
        Assert.DoesNotContain("pa55", stored, StringComparison.Ordinal);
        Assert.Equal("pa55-word", SecretStore.Unprotect(stored, _dir));
        Assert.Null(SecretStore.Unprotect("dpapi:not-base64!", _dir));
        Assert.Null(SecretStore.Unprotect(null, _dir));
    }

    // ── what is typed ───────────────────────────────────────────────────────

    [Fact]
    public void Typed_addresses_capacities_and_contexts_are_checked()
    {
        Assert.Null(ClusterModel.ValidateAddress("10.0.0.2:7100"));
        Assert.Null(ClusterModel.ValidateAddress("gpu-box.lan:7100"));
        Assert.NotNull(ClusterModel.ValidateAddress("10.0.0.2"));
        Assert.NotNull(ClusterModel.ValidateAddress("10.0.0.2:99999"));
        Assert.NotNull(ClusterModel.ValidateAddress(""));

        Assert.Equal("12GiB", ClusterModel.SizeText("12"));
        Assert.Equal("1.5GiB", ClusterModel.SizeText("1.5"));
        Assert.Equal("512MB", ClusterModel.SizeText("512 MB"));
        Assert.Null(ClusterModel.SizeText("lots"));
        Assert.Null(ClusterModel.ValidateCapacity(""));
        Assert.NotNull(ClusterModel.ValidateCapacity("-3"));

        Assert.Equal(32768, ClusterModel.Tokens("32K"));
        Assert.Equal(1 << 20, ClusterModel.Tokens("1M"));
        Assert.Equal(5000, ClusterModel.Tokens("5000"));
        Assert.Null(ClusterModel.Tokens("long"));

        var model = Model();
        Assert.Null(model.SaveServer(null, "a", "10.0.0.2:7100"));
        Assert.NotNull(model.SaveServer(null, "b", "10.0.0.2:7100"));      // already listed
        Assert.Null(model.SaveServer(0, "renamed", "10.0.0.2:7100"));      // itself is fine
        Assert.Equal("renamed", _settings.Servers.Single().Name);
        model.RemoveServer(0);
        Assert.Empty(_settings.Servers);
        Assert.Null(model.SaveServer(null, "dgx", "http://dgx-01.example:7100/"));   // a pasted URL keeps host:port
        Assert.Equal("dgx-01.example:7100", _settings.Servers.Single().Address);
        model.RemoveServer(0);

        var run = new ClusterRun("m", null);
        Assert.Equal("Tick at least one other server.", model.Validate(run));
        run.Tick("10.0.0.2:7100", true);
        run.Capacities["10.0.0.2:7100"] = "huge";
        Assert.StartsWith("10.0.0.2:7100: 'huge' is not a size", model.Validate(run));
    }

    private sealed record Seen(string Method, string Path, string? Body);

    /// <summary>Answers each method and path with fixed JSON (an empty 404 for anything else, as ASP.NET does for
    /// a route it does not have) and records every request.</summary>
    private sealed class StubServer : HttpMessageHandler
    {
        private readonly Dictionary<string, (int Status, string Json)> _routes = new(StringComparer.Ordinal);

        public List<Seen> Requests { get; } = new();

        public Exception? Fail { get; set; }

        public void On(string method, string path, int status, string json) => _routes[method + " " + path] = (status, json);

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            if (Fail is not null)
            {
                throw Fail;
            }
            string path = request.RequestUri!.AbsolutePath;
            string? body = request.Content is null ? null : await request.Content.ReadAsStringAsync(cancellationToken);
            Requests.Add(new Seen(request.Method.Method, path, body));
            return _routes.TryGetValue(request.Method.Method + " " + path, out var answer)
                ? new HttpResponseMessage((HttpStatusCode)answer.Status) { Content = new StringContent(answer.Json, Encoding.UTF8, "application/json") }
                : new HttpResponseMessage(HttpStatusCode.NotFound) { Content = new StringContent("") };
        }
    }
}
