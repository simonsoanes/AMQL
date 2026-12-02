using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cluster.Transport;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Operating a cluster (docs/tensor-parallel.md, "Operating a cluster"), with the real engine and
/// in-process servers on the one GPU: any start order, a node that refuses and is fixed, the probe and
/// plan routes, and a node replacing a stale membership from its coordinator's previous life (a link
/// made silent by a relay that stops forwarding, as a coordinator's host that lost power would leave it).
/// Killing processes is in <see cref="ClusterProcessTests"/>. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class ClusterOperationsTests : IClassFixture<ServerClusterTests.ChatModel>, IDisposable
{
    private readonly ServerClusterTests.ChatModel _c;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;

    public ClusterOperationsTests(ServerClusterTests.ChatModel c)
    {
        _c = c;
        GpuEngine.RequestedKvFormat = "f32";
    }

    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled && TpClusterBackend.EngineAvailable(out _);
    }

    internal sealed class Server : IAsyncDisposable
    {
        public required WebApplication App;
        public required HttpClient Client;
        public required ModelRegistry Registry;
        public required ClusterKeyRing Keys;
        public required IClusterBackend Backend;

        public string Node => Backend.Listening!;

        public async ValueTask DisposeAsync()
        {
            Client.Dispose();
            await App.StopAsync();
            await App.DisposeAsync();
            await Registry.DisposeAsync();
            await Backend.DisposeAsync();
        }

        public async Task<(HttpStatusCode Status, JsonObject Body)> Send(HttpMethod method, string path, string? body = null)
        {
            using var request = new HttpRequestMessage(method, path);
            if (body is not null)
            {
                request.Content = new StringContent(body, Encoding.UTF8, "application/json");
            }
            using var response = await Client.SendAsync(request);
            string text = await response.Content.ReadAsStringAsync();
            return (response.StatusCode, text.Length == 0 ? new JsonObject() : JsonNode.Parse(text)!.AsObject());
        }

        public async Task<(HttpStatusCode Status, string Text)> Chat(string model, string prompt, int tokens = 16)
        {
            var (status, body) = await Send(HttpMethod.Post, "/v1/chat/completions", JsonSerializer.Serialize(new
            {
                model, max_tokens = tokens, temperature = 0,
                messages = new[] { new { role = "user", content = prompt } },
                logprobs = true, top_logprobs = 1, return_tokens_as_token_ids = true,
            }));
            // Compared by token ids: the test model's text is mostly U+FFFD.
            return (status, status == HttpStatusCode.OK ? ServerClusterTests.TokenIds(body) : body.ToJsonString());
        }

        public ModelState State(string id) => Registry.Find(id)!.State;
    }

    internal static async Task<Server> Start(string? key, int? listenPort = 0, string lineage = "test")
    {
        var keys = new ClusterKeyRing();
        if (key is not null)
        {
            keys.Set(new ClusterKey(ClusterKeyRing.DefaultName, key));
        }
        var backend = new TpClusterBackend();
        var registry = new ModelRegistry(new LocalModelLoader(warm: false), backend, keys)
        {
            Lineage = lineage, RetryFirst = TimeSpan.FromMilliseconds(250), RetryLongest = TimeSpan.FromSeconds(2),
        };
        if (listenPort is { } port)
        {
            await backend.StartNodeAsync(new ClusterNodeOptions(new IPEndPoint(IPAddress.Loopback, port), keys, null, registry, ModelHost.DeviceGate),
                CancellationToken.None);
        }
        var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 16));
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        return new Server
        {
            App = app, Client = new HttpClient { BaseAddress = new Uri(address), Timeout = TimeSpan.FromMinutes(5) }, Registry = registry,
            Keys = keys, Backend = backend,
        };
    }

    internal static int FreePort()
    {
        var l = new TcpListener(IPAddress.Loopback, 0);
        l.Start();
        int port = ((IPEndPoint)l.LocalEndpoint).Port;
        l.Stop();
        return port;
    }

    internal static async Task Until(Func<bool> done, string what, int seconds = 60)
    {
        var clock = System.Diagnostics.Stopwatch.StartNew();
        while (!done())
        {
            Assert.True(clock.Elapsed.TotalSeconds < seconds, $"not within {seconds} s: {what}");
            await Task.Delay(50);
        }
    }

    private string Put(string extra = "") => $$"""{"path": {{JsonSerializer.Serialize(_c.Lm)}}{{extra}}}""";

    private static string Spread(string node, string extra = "") =>
        $$"""{"nodes": [{{JsonSerializer.Serialize(node)}}], "capacity": "1GiB", "context": 2048{{extra}}}""";

    private const string Prompt = "What is two plus two?";

    [Theory]
    [InlineData(TpRefusal.OtherBuild, true)]
    [InlineData(TpRefusal.ContainerDiffers, true)]
    [InlineData(TpRefusal.GraphDiffers, true)]
    [InlineData(TpRefusal.SettingsDiffer, true)]
    [InlineData(TpRefusal.Key, true)]
    [InlineData(TpRefusal.PlanDiffers, true)]
    [InlineData(TpRefusal.NoRoom, false)]
    [InlineData(TpRefusal.AlreadyMember, false)]
    [InlineData(TpRefusal.Other, false)]
    public void A_Refusal_Is_Lasting_By_Its_Code_Not_Its_Words(TpRefusal code, bool lasting)
    {
        var peers = new[] { new ClusterPeer("10.0.0.2:7100", null) };
        // The words of a lasting refusal under a code that can heal, and the other way round: the code decides.
        string words = lasting ? "node 1 (10.0.0.2:7100) refused: anything at all" : "node 1 (10.0.0.2:7100) refused: must run the same build, no cluster key";
        var e = TpClusterBackend.Classify(new TpException(code, words), peers);
        Assert.Equal(lasting, e.Lasting);
        Assert.Equal(words, e.Message);
        Assert.Equal("10.0.0.2:7100", e.Node);
        // A failure that is no refusal (a link dropped) is never lasting, whatever it says.
        Assert.False(TpClusterBackend.Classify(new TpException("node 1 (10.0.0.2:7100): must run the same build"), peers).Lasting);
    }

    [Fact]
    public async Task Coordinator_First_Waits_Serving_Its_Other_Models_And_Forms_When_The_Node_Appears_Node_First_Forms_At_Once()
    {
        if (!GpuAvailable())
        {
            return;
        }
        await using var a = await Start("shared-secret");
        Assert.Equal(HttpStatusCode.Created, (await a.Send(HttpMethod.Put, "/v1/models/local", Put(""", "load": true"""))).Status);
        var (_, expected) = await a.Chat("local", Prompt);

        // The node is not there yet: the model waits, the server serves its local model.
        int port = FreePort();
        string node = $"127.0.0.1:{port}";
        var (status, body) = await a.Send(HttpMethod.Put, "/v1/models/x", Put($$""", "cluster": {{Spread(node)}}, "load": true"""));
        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        Assert.Equal("model_waiting_for_cluster", body["error"]!["code"]!.GetValue<string>());
        var x = (await a.Send(HttpMethod.Get, "/v1/models/x")).Body;
        Assert.Equal("waiting", x["state"]!.GetValue<string>());
        Assert.Equal("unreachable", x["cluster"]!["nodes"]![0]!["state"]!.GetValue<string>());
        for (int i = 0; i < 3; i++)
        {
            Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("local", Prompt));
            Assert.Equal(HttpStatusCode.ServiceUnavailable, (await a.Chat("x", Prompt)).Status);
        }

        // The node appears: the model forms with no API call.
        await using var b = await Start("shared-secret", port);
        await Until(() => a.State("x") == ModelState.Loaded, "x formed by the retry once its node listened");
        Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("x", Prompt));
        x = (await a.Send(HttpMethod.Get, "/v1/models/x")).Body;
        Assert.Equal("ready", x["cluster"]!["state"]!.GetValue<string>());
        Assert.Equal("ready", x["cluster"]!["nodes"]![0]!["state"]!.GetValue<string>());
        Assert.True(x["cluster"]!["nodes"]![0]!["bytes"]!.GetValue<long>() > 0);

        // Node first: a coordinator started after its node forms at once.
        await using var c = await Start("shared-secret", listenPort: null, lineage: "c");
        (status, _) = await c.Send(HttpMethod.Put, "/v1/models/y", Put($$""", "cluster": {{Spread(b.Node)}}, "load": true"""));
        Assert.Equal(HttpStatusCode.Created, status);
        Assert.Equal(ModelState.Loaded, c.State("y"));
        Assert.Equal((HttpStatusCode.OK, expected), await c.Chat("y", Prompt));
    }

    [Fact]
    public async Task A_Node_With_Another_Key_Or_Build_Is_A_Refusal_The_Server_Serves_On_And_A_Fixed_Key_Forms()
    {
        if (!GpuAvailable())
        {
            return;
        }
        await using var a = await Start("right-key");
        await using var b = await Start("wrong-key");
        await a.Send(HttpMethod.Put, "/v1/models/local", Put(""", "load": true"""));
        var (status, _) = await a.Send(HttpMethod.Put, "/v1/models/x", Put($$""", "cluster": {{Spread(b.Node)}}, "load": true"""));
        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        var cluster = (await a.Send(HttpMethod.Get, "/v1/models/x")).Body["cluster"]!;
        Assert.Equal("waiting", cluster["state"]!.GetValue<string>());
        Assert.True(cluster["refused"]!.GetValue<bool>());
        Assert.Equal("refused", cluster["nodes"]![0]!["state"]!.GetValue<string>());
        Assert.Contains("prove", cluster["nodes"]![0]!["error"]!.GetValue<string>());
        Assert.Equal(HttpStatusCode.OK, (await a.Chat("local", Prompt)).Status);
        Assert.Empty(b.Backend.Memberships);

        // The operator fixes the node's key: the next (slow-rate) attempt forms it, no call needed.
        b.Keys.Set(new ClusterKey(ClusterKeyRing.DefaultName, "right-key"));
        await Until(() => a.State("x") == ModelState.Loaded, "x formed after the key was fixed");
        Assert.Single(b.Backend.Memberships);

        // A node of another build: refused, named, the server unaffected.
        await using var other = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions { Key = "right-key", Build = "0.0.0-other" });
        (status, _) = await a.Send(HttpMethod.Put, "/v1/models/z", Put($$""", "cluster": {{Spread(other.EndPoint.ToString()!)}}, "load": true"""));
        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        cluster = (await a.Send(HttpMethod.Get, "/v1/models/z")).Body["cluster"]!;
        Assert.True(cluster["refused"]!.GetValue<bool>());
        Assert.Contains("same build", cluster["nodes"]![0]!["error"]!.GetValue<string>());
        Assert.Equal(HttpStatusCode.OK, (await a.Chat("x", Prompt)).Status);
        Assert.Equal(HttpStatusCode.OK, (await a.Chat("local", Prompt)).Status);
    }

    [Fact]
    public async Task Probe_And_Plan_Routes_Against_Reachable_Unreachable_And_Wrong_Key_Nodes()
    {
        if (!GpuAvailable())
        {
            return;
        }
        await using var a = await Start("k");
        await using var good = await Start("k");
        await using var wrong = await Start("not-k");
        await using var noKey = await Start(null);
        string unreachable = $"127.0.0.1:{FreePort()}";
        await a.Send(HttpMethod.Put, "/v1/models/x", Put());
        long before = GpuEngine.DeviceMemory().Free;

        var body = (await a.Send(HttpMethod.Post, "/v1/cluster/probe", JsonSerializer.Serialize(new
        {
            nodes = new[] { good.Node, unreachable, wrong.Node, noKey.Node }, container = _c.Lm,
        }))).Body;
        Assert.Equal(TpComputation.Build, body["build"]!.GetValue<string>());
        var nodes = body["nodes"]!.AsArray();
        var g = nodes[0]!;
        Assert.True(g["reachable"]!.GetValue<bool>());
        Assert.True(g["key_ok"]!.GetValue<bool>());
        Assert.True(g["same_build"]!.GetValue<bool>());
        Assert.Equal(TpComputation.Build, g["version"]!.GetValue<string>());
        Assert.True(g["has_container"]!.GetValue<bool>());
        Assert.True(g["free_bytes"]!.GetValue<long>() > 0);
        Assert.Contains("CUDA", g["device"]!.GetValue<string>());
        Assert.Null(g["error"]);
        Assert.False(nodes[1]!["reachable"]!.GetValue<bool>());
        Assert.Contains("connect", nodes[1]!["error"]!.GetValue<string>());
        Assert.False(nodes[2]!["key_ok"]!.GetValue<bool>());
        Assert.Null(nodes[2]!["version"]);
        Assert.False(nodes[3]!["key_ok"]!.GetValue<bool>());
        Assert.Contains("no cluster key", nodes[3]!["error"]!.GetValue<string>());

        // A container the node does not hold (a node on another machine, here a raw node that looks elsewhere).
        await using (var bare = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions
                     {
                         Key = "k", ResolveContainer = (_, _) => Path.Combine(Path.GetTempPath(), "amql-no-such-container"),
                     }))
        {
            body = (await a.Send(HttpMethod.Post, "/v1/cluster/probe", JsonSerializer.Serialize(new { nodes = new[] { bare.EndPoint.ToString() }, model = "x" }))).Body;
            Assert.False(body["nodes"]![0]!["has_container"]!.GetValue<bool>());
            Assert.Contains("no container", body["nodes"]![0]!["error"]!.GetValue<string>());
        }

        // The plan: bytes per node and the probe, nothing joined or loaded.
        var plan = (await a.Send(HttpMethod.Post, "/v1/models/x/cluster/plan", Spread(good.Node))).Body;
        Assert.NotNull(plan["plan"]);
        Assert.Contains("node 1", plan["plan_text"]!.GetValue<string>());
        var bytes = plan["nodes"]!.AsArray();
        Assert.Equal(2, bytes.Count);
        Assert.True(bytes[0]!["bytes"]!.GetValue<long>() > 0 && bytes[1]!["bytes"]!.GetValue<long>() > 0);
        Assert.True(plan["probe"]!["nodes"]![0]!["reachable"]!.GetValue<bool>());
        var preview = (await a.Send(HttpMethod.Post, "/v1/cluster/plan",
            JsonSerializer.Serialize(new { container = _c.Lm, nodes = new[] { good.Node }, capacity = "1GiB", context = 2048 }))).Body;
        Assert.NotNull(preview["plan"]);
        Assert.Single(a.Registry.Models);   // the preview added nothing
        Assert.Empty(good.Backend.Memberships);
        Assert.Equal(ModelState.Unloaded, a.State("x"));
        Assert.Null((await a.Send(HttpMethod.Get, "/v1/models/x")).Body["cluster"]);   // no distribution was set

        plan = (await a.Send(HttpMethod.Post, "/v1/models/x/cluster/plan", Spread(unreachable))).Body;
        Assert.Null(plan["plan"]);
        Assert.Contains("connect", plan["error"]!.GetValue<string>());
        plan = (await a.Send(HttpMethod.Post, "/v1/models/x/cluster/plan", Spread(wrong.Node))).Body;
        Assert.Null(plan["plan"]);
        Assert.Contains("prove", plan["error"]!.GetValue<string>());
        Assert.False(plan["probe"]!["nodes"]![0]!["key_ok"]!.GetValue<bool>());
        Assert.Contains("prove", plan["nodes"]![1]!["error"]!.GetValue<string>());
        Assert.True(Math.Abs(GpuEngine.DeviceMemory().Free - before) < (256L << 20), "a probe or a plan allocates nothing on the device");
    }

    private static readonly LinkOptions Tcp = new() { Transport = TransportPreference.TcpOnly, Stripes = 2 };

    [Fact]
    public async Task A_Join_From_The_Same_Coordinator_Lineage_Replaces_Its_Stale_Membership_At_Once_And_Frees_Its_Shard()
    {
        if (!GpuAvailable())
        {
            return;
        }
        var log = new List<string>();
        await using var node = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0),
            new TpNodeOptions { Key = "k", Link = Tcp, Log = l => { lock (log) { log.Add(l); } } });
        var target = (IPEndPoint)node.EndPoint;
        long baseline = GpuEngine.DeviceMemory().Free;
        TpClusterOptions Options(string lineage) => new()
        {
            Link = Tcp, Lineage = lineage, Model = "x", CoordinatorCapacityBytes = 1L << 30, ConnectTimeout = TimeSpan.FromSeconds(10),
        };
        TpPeer Peer(EndPoint at) => new() { EndPoint = at, CapacityBytes = 1L << 30 };

        // The first life, through a relay that will go silent (neither closed nor answering).
        await using var relay = new SilentRelay(target);
        var first = await TpCluster.FormAsync(_c.Lm, Options("coordinator-A"), [Peer(relay.EndPoint)], "k", 2048);
        var stale = Assert.Single(node.Memberships);
        Assert.Equal("coordinator-A", stale.Lineage);
        Assert.Equal("127.0.0.1", stale.CoordinatorHost);
        relay.Silence();

        // Another lineage with the same key does not evict it.
        using (var other = await TpCluster.FormAsync(_c.Lm, Options("coordinator-B"), [Peer(target)], "k", 2048))
        {
            Assert.Equal(2, node.Memberships.Count);
            Assert.Contains(node.Memberships, m => m.Id == stale.Id);
        }
        await Until(() => node.Memberships.Count == 1, "the other lineage's membership released");
        Assert.Equal(stale.Id, node.Memberships.Single().Id);

        // The same lineage again (its restart): the stale membership is freed first, well inside the 60 s timeout.
        var clock = System.Diagnostics.Stopwatch.StartNew();
        var second = await TpCluster.FormAsync(_c.Lm, Options("coordinator-A"), [Peer(target)], "k", 2048);
        Assert.True(clock.Elapsed < TimeSpan.FromSeconds(20), $"the join took {clock.Elapsed.TotalSeconds:F1} s");
        var now = Assert.Single(node.Memberships);
        Assert.NotEqual(stale.Id, now.Id);
        lock (log)
        {
            Assert.Contains(log, l => l.Contains("replacing membership") && l.Contains(stale.Id.ToString()));
        }
        var logits = second.Engine;   // the new cluster runs
        Assert.NotNull(logits);
        second.Dispose();
        await Until(() => node.Memberships.Count == 0, "the new membership released");
        first.Dispose();
        await Task.Delay(500);
        long after = GpuEngine.DeviceMemory().Free;
        Assert.True(Math.Abs(after - baseline) < (256L << 20),
            $"device memory free {baseline >> 20} MiB before, {after >> 20} MiB after: a shard leaked?");
    }

    /// <summary>A TCP relay that can go silent: it stops forwarding in both directions and keeps every
    /// connection open, so neither end sees the link close (a host that lost power or its network).</summary>
    private sealed class SilentRelay : IAsyncDisposable
    {
        private readonly TcpListener _listener = new(IPAddress.Loopback, 0);
        private readonly IPEndPoint _target;
        private readonly CancellationTokenSource _stop = new();
        private readonly List<Socket> _sockets = new();
        private readonly TaskCompletionSource _silent = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private readonly Task _accepting;

        public SilentRelay(IPEndPoint target)
        {
            _target = target;
            _listener.Start();
            _accepting = AcceptAsync();
        }

        public IPEndPoint EndPoint => (IPEndPoint)_listener.LocalEndpoint;

        public void Silence() => _silent.TrySetResult();

        private async Task AcceptAsync()
        {
            try
            {
                while (true)
                {
                    var client = await _listener.AcceptSocketAsync(_stop.Token);
                    var server = new Socket(AddressFamily.InterNetwork, SocketType.Stream, ProtocolType.Tcp) { NoDelay = true };
                    await server.ConnectAsync(_target, _stop.Token);
                    client.NoDelay = true;
                    lock (_sockets)
                    {
                        _sockets.Add(client);
                        _sockets.Add(server);
                    }
                    _ = PumpAsync(client, server);
                    _ = PumpAsync(server, client);
                }
            }
            catch (Exception)
            {
                // Stopped.
            }
        }

        private async Task PumpAsync(Socket from, Socket to)
        {
            var buffer = new byte[1 << 16];
            try
            {
                while (!_silent.Task.IsCompleted)
                {
                    var read = from.ReceiveAsync(buffer, _stop.Token).AsTask();
                    if (await Task.WhenAny(read, _silent.Task) != read)
                    {
                        // Silent: what is in flight is dropped and nothing more moves.
                        await Task.Delay(Timeout.Infinite, _stop.Token);
                    }
                    int n = await read;
                    if (n == 0)
                    {
                        return;
                    }
                    if (_silent.Task.IsCompleted)
                    {
                        await Task.Delay(Timeout.Infinite, _stop.Token);
                    }
                    await to.SendAsync(buffer.AsMemory(0, n), _stop.Token);
                }
                await Task.Delay(Timeout.Infinite, _stop.Token);
            }
            catch (Exception)
            {
                // Stopped.
            }
        }

        public async ValueTask DisposeAsync()
        {
            _stop.Cancel();
            _listener.Stop();
            try
            {
                await _accepting;
            }
            catch
            {
            }
            lock (_sockets)
            {
                foreach (var s in _sockets)
                {
                    s.Dispose();
                }
            }
        }
    }
}
