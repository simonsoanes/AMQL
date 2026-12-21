using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Gui.Services;
using Amql.Inference;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// Micromodels as models (docs/micromodels.md, "In the model store"): made in <c>--model-store</c> as containers,
/// listed with the others under kind <c>micromodel</c>, sent to a peer as any container (Studio's transfer and
/// <c>PUT /v1/models</c>), backed up and provisioned, back at a server's start from its state file. Through the real
/// <see cref="ServerApp"/> wiring on in-process servers at 127.0.0.1:0, on the CPU.
/// </summary>
public sealed class MicroModelServerTests : IDisposable
{
    private readonly TempDir _work = new();

    public void Dispose() => _work.Dispose();

    private const string Spec = """
        {"key": "robot.reach", "features": ["dx", "dy"], "outputs": ["vx", "vy"], "hidden": [8], "device": "cpu",
         "learning": {"learning_rate": 0.01, "batch_size": 8, "steps_per_tick": 1, "seed": 3}}
        """;

    private sealed class Server : IAsyncDisposable
    {
        public required WebApplication App { get; init; }
        public required string Url { get; init; }
        public required string? Store { get; init; }
        public required ModelRegistry Registry { get; init; }
        public HttpClient Http { get; } = new();

        public async Task<(HttpStatusCode Status, JsonNode? Body)> Send(HttpMethod method, string path, string? json = null)
        {
            using var req = new HttpRequestMessage(method, Url.TrimEnd('/') + path);
            if (json is not null)
            {
                req.Content = new StringContent(json, Encoding.UTF8, "application/json");
            }
            using var resp = await Http.SendAsync(req);
            string text = await resp.Content.ReadAsStringAsync();
            return (resp.StatusCode, text.Length > 0 ? JsonNode.Parse(text) : null);
        }

        public async ValueTask DisposeAsync()
        {
            Http.Dispose();
            await App.StopAsync();
            await App.DisposeAsync();
            await Registry.DisposeAsync();
        }
    }

    private async Task<Server> Start(string? store, ModelRegistry? registry = null)
    {
        registry ??= new ModelRegistry(new LocalModelLoader(warm: false));
        var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 2) { ModelStore = store });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        return new Server { App = app, Url = url, Store = store, Registry = registry };
    }

    private string Store(string name) => Path.Combine(_work.Path, name);

    private static string Hash(JsonNode created) => created["schema_hash"]!.GetValue<string>();

    /// <summary>Teaches the model (vx, vy) = (dx, dy) / 2 for a few hundred rows; returns its prediction at a probe.</summary>
    private static async Task<float[]> Teach(Server s, string hash, int rounds = 40)
    {
        var rng = new Random(11);
        for (int r = 0; r < rounds; r++)
        {
            var rows = Enumerable.Range(0, 8).Select(_ => new[] { (float)(rng.NextDouble() * 2 - 1), (float)(rng.NextDouble() * 2 - 1) }).ToArray();
            string features = "[" + string.Join(",", rows.Select(x => $"[{x[0]:R},{x[1]:R}]")) + "]";
            string targets = "[" + string.Join(",", rows.Select(x => $"[{x[0] / 2:R},{x[1] / 2:R}]")) + "]";
            var (st, body) = await s.Send(HttpMethod.Post, "/amql/micromodels/robot.reach/observe",
                $$"""{"features": {{features}}, "targets": {{targets}}, "schema_hash": "{{hash}}"}""");
            Assert.True(st == HttpStatusCode.OK, body?.ToJsonString());
        }
        return await Predict(s, hash, "live");
    }

    private static async Task<float[]> Predict(Server s, string hash, string version)
    {
        string v = version == "live" || version == "promoted" ? $"\"{version}\"" : version;
        var (st, body) = await s.Send(HttpMethod.Post, "/amql/micromodels/robot.reach/predict",
            $$"""{"features": [[0.4, -0.2]], "version": {{v}}, "schema_hash": "{{hash}}"}""");
        Assert.True(st == HttpStatusCode.OK, body?.ToJsonString());
        return body!["outputs"]![0]!.AsArray().Select(n => n!.GetValue<float>()).ToArray();
    }

    [Fact]
    public async Task Created_In_The_Store_And_Listed_As_A_Micromodel()
    {
        string store = Store("store");
        await using var s = await Start(store);
        var (st, created) = await s.Send(HttpMethod.Post, "/amql/micromodels", Spec);
        Assert.True(st == HttpStatusCode.Created, created?.ToJsonString());
        Assert.True(File.Exists(Path.Combine(store, "robot.reach", "index.json")));
        Assert.Contains("\"kind\":\"micromodel\"", File.ReadAllText(Path.Combine(store, "robot.reach", "index.json")).Replace(" ", ""));

        // in the model list with the others: kind and capability "micromodel", its shape, loaded
        var (_, models) = await s.Send(HttpMethod.Get, "/v1/models");
        var m = models!["data"]!.AsArray().Single(e => e!["id"]!.GetValue<string>() == "robot.reach")!;
        Assert.Equal("micromodel", m["kind"]!.GetValue<string>());
        Assert.Equal(["micromodel"], m["capabilities"]!.AsArray().Select(c => c!.GetValue<string>()));
        Assert.Equal(2, m["micromodel"]!["inputs"]!.GetValue<int>());
        Assert.Equal(2, m["micromodel"]!["outputs"]!.GetValue<int>());

        // and in the store's listing, marked
        var (_, containers) = await s.Send(HttpMethod.Get, "/amql/containers");
        var c = containers!["data"]!.AsArray().Single(e => e!["name"]!.GetValue<string>() == "robot.reach")!;
        Assert.Equal("micromodel", c["kind"]!.GetValue<string>());
        Assert.Equal(["robot.reach"], c["models"]!.AsArray().Select(n => n!.GetValue<string>()));

        // it is not a chat model: a completion is refused plainly
        var (chat, err) = await s.Send(HttpMethod.Post, "/v1/chat/completions", """{"model": "robot.reach", "messages": [{"role": "user", "content": "hi"}]}""");
        Assert.Equal(HttpStatusCode.BadRequest, chat);
        Assert.Equal("model_not_supported", err!["error"]!["code"]!.GetValue<string>());

        // the routes for other models' containers refuse it by kind, before reading it
        foreach (var (method, path, body) in new (HttpMethod, string, string?)[]
                 {
                     (HttpMethod.Get, "/amql/models/robot.reach/explore", null),
                     (HttpMethod.Get, "/amql/containers/robot.reach/explore", null),
                     (HttpMethod.Post, "/amql/containers/robot.reach/commit", """{"update": true}"""),
                     (HttpMethod.Post, "/amql/containers/robot.reach/commit", """{"revert_to": 1}"""),
                     (HttpMethod.Post, "/amql/containers/robot.reach/fold", """{"model": "robot.reach", "adapters": ["x"]}"""),
                 })
        {
            var (refusal, e) = await s.Send(method, path, body);
            Assert.True(refusal == HttpStatusCode.BadRequest && e!["error"]!["code"]!.GetValue<string>() == "model_is_micromodel",
                $"{method} {path}: {refusal} {e?.ToJsonString()}");
        }

        // a second with the same name, refused; delete removes the listing, the container and its store versions
        Assert.Equal(HttpStatusCode.Conflict, (await s.Send(HttpMethod.Post, "/amql/micromodels", Spec)).Status);
        string older = Path.Combine(store, "robot.reach@2");
        Directory.CreateDirectory(older);
        foreach (var f in Directory.GetFiles(Path.Combine(store, "robot.reach")))
        {
            File.Copy(f, Path.Combine(older, Path.GetFileName(f)));
        }
        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Delete, "/amql/micromodels/robot.reach")).Status);
        Assert.Null(s.Registry.Find("robot.reach"));
        Assert.False(Directory.Exists(Path.Combine(store, "robot.reach")));
        Assert.False(Directory.Exists(older));
    }

    [Fact]
    public async Task Reading_A_Micromodel_Or_Asking_It_To_Chat_Loads_Nothing()
    {
        string store = Store("a");
        string hash;
        await using (var a = await Start(store))
        {
            var (_, created) = await a.Send(HttpMethod.Post, "/amql/micromodels", Spec);
            hash = Hash(created!);
            await Teach(a, hash, rounds: 5);
            await a.Send(HttpMethod.Post, "/amql/micromodels/robot.reach/snapshot", """{"promote": true}""");
        }
        // listed again, not loaded (as after a restart where it was unloaded)
        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        var m = registry.Add(new ConfiguredModel("robot.reach", Path.Combine(store, "robot.reach"), null, new ModelDefaults()));
        await using var s = await Start(store, registry);
        var (st, d) = await s.Send(HttpMethod.Get, "/amql/micromodels/robot.reach");
        Assert.Equal(HttpStatusCode.OK, st);
        Assert.Equal("unloaded", d!["live"]!["state"]!.GetValue<string>());
        Assert.Equal(40, d["live"]!["observed"]!.GetValue<long>());
        Assert.Single(d["versions"]!.AsArray());
        var (_, versions) = await s.Send(HttpMethod.Get, "/amql/micromodels/robot.reach/versions");
        Assert.Equal(1, versions!["promoted"]!.GetValue<int>());
        using (var artifact = await s.Http.GetAsync(s.Url.TrimEnd('/') + "/amql/micromodels/robot.reach/versions/1/artifact"))
        {
            Assert.Equal(HttpStatusCode.OK, artifact.StatusCode);
        }
        var (_, manifest) = await s.Send(HttpMethod.Get, "/amql/micromodels/manifest");
        Assert.Equal("robot.reach", manifest!["models"]![0]!["model_key"]!.GetValue<string>());
        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Post, "/amql/micromodels/robot.reach/checkpoint")).Status);
        var (chat, err) = await s.Send(HttpMethod.Post, "/v1/chat/completions", """{"model": "robot.reach", "messages": [{"role": "user", "content": "hi"}]}""");
        Assert.Equal(HttpStatusCode.BadRequest, chat);
        Assert.Equal("model_is_micromodel", err!["error"]!["code"]!.GetValue<string>());
        Assert.Equal(ModelState.Unloaded, m.State);   // none of that loaded it
        Assert.False(registry.MicroHostMade);   // nor made the engine (or its GPU pool)
        var (_, list) = await s.Send(HttpMethod.Get, "/amql/micromodels");
        Assert.Equal("unloaded", list!["data"]![0]!["live"]!["state"]!.GetValue<string>());
        Assert.False(registry.MicroHostMade);

        // using it does
        await Predict(s, hash, "promoted");
        Assert.Equal(ModelState.Loaded, m.State);
    }

    [Fact]
    public async Task Before_A_Successor_Starts_Its_Micromodels_Are_Written_And_Closed()
    {
        string store = Store("a");
        await using var s = await Start(store);
        var (_, created) = await s.Send(HttpMethod.Post, "/amql/micromodels", Spec);
        await Teach(s, Hash(created!), rounds: 3);
        Assert.Equal(1, s.Registry.CloseMicromodelsForHandover());
        Assert.False(s.Registry.MicroHost.IsOpen("robot.reach"));
        Assert.Equal(ModelState.Loaded, s.Registry.Find("robot.reach")!.State);   // the state file brings it back loaded
        Assert.Equal(24, Amql.MicroModel.Hosting.MicroModelContainer.ReadMeta(Path.Combine(store, "robot.reach")).Counters["observed"]!.GetValue<long>());
    }

    [Fact]
    public async Task A_Micromodel_That_Failed_To_Load_Is_Not_Tried_Again_At_Once()
    {
        string store = Store("a");
        string hash;
        await using (var a = await Start(store))
        {
            var (_, created) = await a.Send(HttpMethod.Post, "/amql/micromodels", Spec);
            hash = Hash(created!);
        }
        string meta = Path.Combine(store, "robot.reach", "model.json");
        string good = File.ReadAllText(meta);
        File.WriteAllText(meta, "not json");
        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        registry.Add(new ConfiguredModel("robot.reach", Path.Combine(store, "robot.reach"), null, new ModelDefaults()));
        await using var s = await Start(store, registry);
        string predict = $$"""{"features": [[0.4, -0.2]], "version": "live", "schema_hash": "{{hash}}"}""";
        Assert.Equal(HttpStatusCode.ServiceUnavailable, (await s.Send(HttpMethod.Post, "/amql/micromodels/robot.reach/predict", predict)).Status);
        File.WriteAllText(meta, good);   // mended, but within the back-off it is not tried
        var (st, e) = await s.Send(HttpMethod.Post, "/amql/micromodels/robot.reach/predict", predict);
        Assert.Equal(HttpStatusCode.ServiceUnavailable, st);
        Assert.Contains("tried again", e!["error"]!["message"]!.GetValue<string>());
        var was = RegistryMicroModelCatalog.RetryAfterFailure;
        RegistryMicroModelCatalog.RetryAfterFailure = TimeSpan.Zero;
        try
        {
            Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Post, "/amql/micromodels/robot.reach/predict", predict)).Status);
        }
        finally
        {
            RegistryMicroModelCatalog.RetryAfterFailure = was;
        }
    }

    [Fact]
    public async Task Without_A_Model_Store_Creating_Is_Refused()
    {
        await using var s = await Start(store: null);
        var (st, body) = await s.Send(HttpMethod.Post, "/amql/micromodels", Spec);
        Assert.Equal(HttpStatusCode.NotImplemented, st);
        Assert.Contains("model-store", body!.ToJsonString());
    }

    [Fact]
    public async Task Sent_To_A_Peer_It_Serves_The_Same_Model()
    {
        await using var a = await Start(Store("a"));
        await using var b = await Start(Store("b"));
        var (_, created) = await a.Send(HttpMethod.Post, "/amql/micromodels", Spec);
        string hash = Hash(created!);
        await Teach(a, hash);
        Assert.Equal(HttpStatusCode.Created, (await a.Send(HttpMethod.Post, "/amql/micromodels/robot.reach/snapshot", """{"promote": true}""")).Status);
        Assert.Equal(HttpStatusCode.OK, (await a.Send(HttpMethod.Post, "/amql/micromodels/robot.reach/checkpoint")).Status);
        var promotedAtA = await Predict(a, hash, "promoted");
        var liveAtA = await Predict(a, hash, "live");

        // Studio's Send: the container's files to the peer's store, then listed there as a model, loaded
        var files = ContainerTransfer.Files(Path.Combine(Store("a"), "robot.reach"));
        Assert.Contains(files, f => f.Path == "versions/1.amm");
        Assert.Contains(files, f => f.Path == "live.amm");
        var peer = new ServerClient(b.Url, "");
        var sent = await ContainerTransfer.SendAsync(files, new TransferHashes(), "robot.reach", new TransferTarget("b", peer), false, null, CancellationToken.None);
        Assert.True(sent.Ok, sent.Message);
        var put = await peer.PutModelAsync("robot.reach", ContainerTransfer.RemoteEntry(null, sent.Stored!.Path, load: true));
        Assert.True(put.Ok, put.Error);

        var (_, models) = await b.Send(HttpMethod.Get, "/v1/models");
        Assert.Equal("micromodel", models!["data"]!.AsArray().Single(e => e!["id"]!.GetValue<string>() == "robot.reach")!["kind"]!.GetValue<string>());
        Assert.Equal(promotedAtA, await Predict(b, hash, "promoted"));
        Assert.Equal(liveAtA, await Predict(b, hash, "live"));
        var (_, versions) = await b.Send(HttpMethod.Get, "/amql/micromodels/robot.reach/versions");
        Assert.Single(versions!["data"]!.AsArray());
    }

    [Fact]
    public async Task Backed_Up_And_Provisioned_It_Comes_Back_As_It_Was()
    {
        string backup = Path.Combine(_work.Path, "backup");
        float[] promoted, live;
        string hash;
        await using (var a = await Start(Store("a")))
        {
            var (_, created) = await a.Send(HttpMethod.Post, "/amql/micromodels", Spec);
            hash = Hash(created!);
            await Teach(a, hash, rounds: 20);
            await a.Send(HttpMethod.Post, "/amql/micromodels/robot.reach/snapshot", """{"promote": true}""");
            live = await Teach(a, hash, rounds: 10);   // learnt after the snapshot: only the backup's checkpoint carries it
            promoted = await Predict(a, hash, "promoted");

            var (st, body) = await a.Send(HttpMethod.Post, "/amql/backup", $$"""{"to": {{JsonValue.Create(backup).ToJsonString()}}}""");
            Assert.True(st == HttpStatusCode.Accepted, body?.ToJsonString());
            for (int i = 0; i < 200; i++)
            {
                var (_, status) = await a.Send(HttpMethod.Get, "/amql/backup");
                if (status!["state"]!.GetValue<string>() != "running")
                {
                    Assert.Equal("done", status["state"]!.GetValue<string>());
                    break;
                }
                await Task.Delay(50);
            }
        }

        // a new node provisioned from the backup: the config file lists it, the server loads it, it answers as before
        var got = await Provisioning.ProvisionAsync(backup, null, Store("node"), _ => { });
        // a version file of the same size and a newer date but other bytes (a version 1 made on the node itself) is
        // replaced at the next provisioning: micromodel files are compared by content
        string v1 = Path.Combine(Store("node"), "robot.reach", "versions", "1.amm");
        var original = File.ReadAllBytes(v1);
        var other = (byte[])original.Clone();
        other[^1] ^= 0xFF;
        File.WriteAllBytes(v1, other);
        File.SetLastWriteTimeUtc(v1, DateTime.UtcNow.AddHours(1));
        got = await Provisioning.ProvisionAsync(backup, null, Store("node"), _ => { });
        Assert.Equal(original, File.ReadAllBytes(v1));
        var spec = Assert.Single(ServerConfig.Read(got.ConfigFile));
        Assert.Equal("robot.reach", spec.Id);
        // the server's own start path over the provisioned config: a micromodel-only server starts
        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        var (exit, weights) = await ServerStart.LoadStartModelsAsync(registry, [spec], null, new HashSet<string>(), TextWriter.Null, TextWriter.Null);
        Assert.Null(exit);
        Assert.Empty(weights);
        Assert.Equal(ModelState.Loaded, registry.Find("robot.reach")!.State);
        await using var node = await Start(Store("node"), registry);
        Assert.Equal(promoted, await Predict(node, hash, "promoted"));
        Assert.Equal(live, await Predict(node, hash, "live"));
    }

    [Fact]
    public async Task At_A_Restart_The_State_File_Brings_It_Back_Loaded()
    {
        string state = Path.Combine(_work.Path, "state.json");
        float[] live;
        string hash;
        var first = new ModelRegistry(new LocalModelLoader(warm: false)) { StateFile = new ServerStateFile(state) };
        await using (var a = await Start(Store("a"), first))
        {
            var (_, created) = await a.Send(HttpMethod.Post, "/amql/micromodels", Spec);
            hash = Hash(created!);
            live = await Teach(a, hash, rounds: 10);
        }   // stopping unloads it: the live weights are checkpointed into its container

        var read = new ServerStateFile(state).Read(out var error)!;
        Assert.Null(error);
        var entry = read.Models.Single(e => e.Id == "robot.reach");
        Assert.True(entry.Wanted);
        // the server's own start path: the state file's wanted micromodel is loaded, and the start goes on
        var again = new ModelRegistry(new LocalModelLoader(warm: false)) { StateFile = new ServerStateFile(state) };
        var output = new StringWriter();
        var (exit, weights) = await ServerStart.LoadStartModelsAsync(again, [], read, new HashSet<string>(), output, output);
        Assert.True(exit is null, output.ToString());
        Assert.Empty(weights);
        Assert.Contains("robot.reach: micromodel", output.ToString());
        await using var b = await Start(Store("a"), again);
        Assert.Equal(live, await Predict(b, hash, "live"));
        var (_, d) = await b.Send(HttpMethod.Get, "/amql/micromodels/robot.reach");
        Assert.Equal(80, d!["live"]!["observed"]!.GetValue<long>());
    }
}
