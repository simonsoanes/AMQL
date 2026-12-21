using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Server;
using Amql.Vindex3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// Models as a runtime property of amql-server (add, remove, load, unload, load on demand, unload after
/// the requests in flight) and the cluster surface against an in-memory backend that records its calls:
/// routes, states, keys, eviction. On the CPU, with the tiny fixtures; no cluster engine is involved.
/// </summary>
public sealed class ServerModelRegistryTests : IClassFixture<ServerModelRegistryTests.Containers>
{
    public sealed class Containers : IDisposable
    {
        private readonly TempDir _dir = new();

        public string Lm => Path.Combine(_dir.Path, "lm");
        public string Emb => Path.Combine(_dir.Path, "emb");

        public Containers()
        {
            ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), Lm, "qwen-lm-tiny");
            ModelConverter.ConvertToEmbedding(Lm, Emb);
        }

        public void Dispose() => _dir.Dispose();
    }

    private readonly Containers _c;

    public ServerModelRegistryTests(Containers c) => _c = c;

    // ── test doubles ────────────────────────────────────────────────────

    /// <summary>The server's loader, counted, and held at the start of a load while <see cref="Hold"/> is taken.</summary>
    private sealed class CountingLoader : IModelLoader
    {
        private readonly LocalModelLoader _inner = new(warm: false);
        public int Loads;
        public readonly List<ModelHost> Hosts = new();
        public readonly SemaphoreSlim Hold = new(1, 1);
        public readonly SemaphoreSlim Started = new(0, int.MaxValue);

        public string ResolvePath(ConfiguredModel spec) => _inner.ResolvePath(spec);

        public ModelHost Load(ConfiguredModel spec, string path, Func<ComponentOpPlan, OperandStore, DecodeSession>? sessions)
        {
            Interlocked.Increment(ref Loads);
            Started.Release();
            Hold.Wait();
            Hold.Release();
            var host = _inner.Load(spec, path, sessions);
            lock (Hosts)
            {
                Hosts.Add(host);
            }
            return host;
        }
    }

    private sealed class FakeDistributed(ClusterFormRequest request) : IDistributedModel
    {
        public ClusterFormRequest Request { get; } = request;
        public int Sessions;
        public int Releases;
        public bool Disposed;

        public JsonNode PlanJson => new JsonObject { ["nodes"] = 1 + Request.Peers.Count };
        public string PlanText => $"plan over {1 + Request.Peers.Count} nodes";

        public IReadOnlyList<ClusterNodeState> Nodes =>
            new[] { new ClusterNodeState("coordinator", "ready", 1000, Request.CoordinatorCapacity) }
                .Concat(Request.Peers.Select(p => new ClusterNodeState(p.Address, "ready", 500, p.Capacity))).ToList();

        public DecodeSession CreateSession(ComponentOpPlan plan, OperandStore store)
        {
            Interlocked.Increment(ref Sessions);
            return new DecodeSession(plan, store);
        }

        public event Action<string>? Ended;

        public void End(string reason) => Ended?.Invoke(reason);

        public Task ReleaseAsync(CancellationToken cancel)
        {
            Interlocked.Increment(ref Releases);
            return Task.CompletedTask;
        }

        public ValueTask DisposeAsync()
        {
            Disposed = true;
            return ValueTask.CompletedTask;
        }
    }

    private sealed class FakeBackend : IClusterBackend
    {
        public readonly List<FakeDistributed> Formed = new();
        public readonly List<ClusterMembership> Members = new();
        public readonly List<(string Id, string Reason)> Ends = new();
        public ClusterNodeOptions? Node;
        public string? Refuse;

        public FakeBackend() => MembershipEnded += (m, reason) => Ends.Add((m.Id, reason));

        public bool Available => true;
        public string? Listening => Node?.Listen.ToString();
        public IReadOnlyList<ClusterMembership> Memberships => Members.ToList();

        public Task StartNodeAsync(ClusterNodeOptions options, CancellationToken cancel)
        {
            Node = options;
            return Task.CompletedTask;
        }

        /// <summary>When set, each node's probe (null: this backend does not probe).</summary>
        public Func<string, ClusterProbe>? Probe;
        public bool RefuseLasting;
        public int Attempts;

        public Task<IReadOnlyList<ClusterProbe>?> ProbeAsync(IReadOnlyList<string> addresses, ClusterKey key, string? containerPath, CancellationToken cancel) =>
            Task.FromResult(Probe is { } p ? (IReadOnlyList<ClusterProbe>?)addresses.Select(p).ToList() : null);

        public Task<ClusterPlanPreview> PlanAsync(ClusterFormRequest request, CancellationToken cancel) =>
            Refuse is { } why ? throw new ClusterException(why)
                : Task.FromResult(new ClusterPlanPreview(new JsonObject { ["nodes"] = 1 + request.Peers.Count }, "a plan",
                    Enumerable.Repeat(100L, 1 + request.Peers.Count).ToList(), Enumerable.Repeat(1000L, 1 + request.Peers.Count).ToList()));

        public Task<IDistributedModel> FormAsync(ClusterFormRequest request, CancellationToken cancel)
        {
            Interlocked.Increment(ref Attempts);
            if (Refuse is { } why)
            {
                throw new ClusterException(why, RefuseLasting);
            }
            var d = new FakeDistributed(request);
            lock (Formed)
            {
                Formed.Add(d);
            }
            return Task.FromResult<IDistributedModel>(d);
        }

        public Task<bool> LeaveAsync(string membershipId, CancellationToken cancel)
        {
            var m = Members.FirstOrDefault(x => x.Id == membershipId);
            if (m is null)
            {
                return Task.FromResult(false);
            }
            Members.Remove(m);
            MembershipEnded?.Invoke(m, "left");
            return Task.FromResult(true);
        }

        public event Action<ClusterMembership, string>? MembershipEnded;

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    private sealed class Server : IAsyncDisposable
    {
        public required WebApplication App;
        public required HttpClient Client;
        public required ModelRegistry Registry;

        public async ValueTask DisposeAsync()
        {
            Client.Dispose();
            await App.StopAsync();
            await App.DisposeAsync();
            await Registry.DisposeAsync();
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

        /// <summary>Posts a file to /v1/audio/transcriptions as a multipart form.</summary>
        public async Task<HttpStatusCode> Upload(byte[] file, string model)
        {
            using var form = new MultipartFormDataContent { { new ByteArrayContent(file), "file", "clip.wav" }, { new StringContent(model), "model" } };
            using var response = await Client.PostAsync("/v1/audio/transcriptions", form);
            return response.StatusCode;
        }

        public async Task<string> State(string id) => (await Send(HttpMethod.Get, $"/v1/models/{id}")).Body["state"]!.GetValue<string>();
    }

    private static async Task<Server> Start(ModelRegistry registry, string? apiKey = null, string? voiceStore = null)
    {
        var app = ServerApp.Build(registry, new ServerSettings(ApiKey: apiKey, DefaultMaxTokens: 2) { VoiceStore = voiceStore });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        var client = new HttpClient { BaseAddress = new Uri(address) };
        if (apiKey is not null)
        {
            client.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
        }
        return new Server { App = app, Client = client, Registry = registry };
    }

    private string Put(string path, string extra = "") =>
        $$"""{"path": {{JsonSerializer.Serialize(path)}}{{extra}}}""";

    private const string Embed = """{"model":"emb","input":"hello"}""";

    // ── models at run time ──────────────────────────────────────────────

    [Fact]
    public async Task A_Model_Added_At_Run_Time_Loads_On_Its_First_Request_And_Unloads_Freeing_Its_Engines()
    {
        var loader = new CountingLoader();
        await using var s = await Start(new ModelRegistry(loader));

        var (status, body) = await s.Send(HttpMethod.Put, "/v1/models/emb", Put(_c.Emb));
        Assert.Equal(HttpStatusCode.Created, status);
        Assert.Equal("unloaded", body["state"]!.GetValue<string>());
        Assert.Equal(0, loader.Loads);

        var (ok, embedded) = await s.Send(HttpMethod.Post, "/v1/embeddings", Embed);
        Assert.Equal(HttpStatusCode.OK, ok);
        Assert.Equal("list", embedded["object"]!.GetValue<string>());
        Assert.Equal("loaded", await s.State("emb"));
        Assert.Equal(1, loader.Loads);
        Assert.Contains("embeddings", (await s.Send(HttpMethod.Get, "/v1/models/emb")).Body["capabilities"]!.AsArray().Select(c => c!.GetValue<string>()));

        var (unloaded, after) = await s.Send(HttpMethod.Post, "/v1/models/emb/unload");
        Assert.Equal(HttpStatusCode.OK, unloaded);
        Assert.Equal("unloaded", after["state"]!.GetValue<string>());
        Assert.True(loader.Hosts.Single().Disposed);
        // Still listed, with what it served, and named requests load it again.
        Assert.Contains("emb", (await s.Send(HttpMethod.Get, "/v1/models")).Body["data"]!.AsArray().Select(m => m!["id"]!.GetValue<string>()));
        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Post, "/v1/embeddings", Embed)).Status);
        Assert.Equal(2, loader.Loads);

        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Delete, "/v1/models/emb")).Status);
        Assert.True(loader.Hosts.All(h => h.Disposed));
        Assert.Equal(HttpStatusCode.NotFound, (await s.Send(HttpMethod.Get, "/v1/models/emb")).Status);
        Assert.Equal(HttpStatusCode.NotFound, (await s.Send(HttpMethod.Post, "/v1/embeddings", Embed)).Status);
    }

    [Fact]
    public async Task A_Model_With_Idle_Minutes_Is_Unloaded_After_Them_And_Loaded_Again_By_The_Next_Request()
    {
        var loader = new CountingLoader();
        var registry = new ModelRegistry(loader);
        await using var s = await Start(registry);
        await s.Send(HttpMethod.Put, "/v1/models/emb", Put(_c.Emb, """, "idle_minutes": 5"""));
        await s.Send(HttpMethod.Put, "/v1/models/lm", Put(_c.Lm, """, "load": true"""));
        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Post, "/v1/embeddings", Embed)).Status);
        Assert.Equal(2, loader.Loads);

        Assert.Empty(await registry.ReleaseIdleAsync(DateTime.UtcNow.AddMinutes(4)));
        Assert.Equal(["emb"], await registry.ReleaseIdleAsync(DateTime.UtcNow.AddMinutes(6)));
        Assert.Equal("unloaded", await s.State("emb"));
        Assert.Equal("loaded", await s.State("lm"));   // no idle_minutes: kept
        Assert.True(loader.Hosts.First(h => h.Embedder is not null).Disposed);

        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Post, "/v1/embeddings", Embed)).Status);
        Assert.Equal(3, loader.Loads);
    }

    [Fact]
    public void Idle_Minutes_Are_Read_From_And_Written_To_A_Model_Entry()
    {
        using var doc = JsonDocument.Parse("""{"id": "asr", "path": "x", "idle_minutes": 2.5}""");
        var spec = ServerConfig.ParseModel(doc.RootElement, "test", Directory.GetCurrentDirectory(), null);
        Assert.Equal(2.5, spec.IdleMinutes);
        Assert.Equal(2.5, ServerConfig.ToJson(spec, out _)["idle_minutes"]!.GetValue<double>());
        using var bad = JsonDocument.Parse("""{"id": "asr", "path": "x", "idle_minutes": -1}""");
        Assert.Throws<InvalidDataException>(() => ServerConfig.ParseModel(bad.RootElement, "test", Directory.GetCurrentDirectory(), null));
    }

    [Fact]
    public async Task Transcription_Is_Refused_Clearly_When_No_Model_Serves_It()
    {
        await using var s = await Start(new ModelRegistry(new CountingLoader()));
        await s.Send(HttpMethod.Put, "/v1/models/emb", Put(_c.Emb, """, "load": true"""));
        // Not multipart.
        var (status, body) = await s.Send(HttpMethod.Post, "/v1/audio/transcriptions", """{"model":"emb"}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("file", body["error"]!["param"]!.GetValue<string>());
        // A model that does not transcribe, and an unreadable file.
        var wav = Amql.Inference.Audio.AudioFile.WriteWav(new float[1600], 16000, 1);
        Assert.Equal(HttpStatusCode.BadRequest, await s.Upload(wav, "emb"));
        Assert.Equal(HttpStatusCode.BadRequest, await s.Upload("not audio"u8.ToArray(), "emb"));
    }

    [Fact]
    public async Task Voices_Are_Stored_Listed_Found_By_Alias_And_Deleted()
    {
        using var dir = new TempDir();
        await using var s = await Start(new ModelRegistry(new CountingLoader()), voiceStore: dir.Path);
        var clip = Amql.Inference.Audio.AudioFile.WriteWav(Enumerable.Range(0, 48000).Select(i => 0.3f * MathF.Sin(i * 0.05f)).ToArray(), 24000, 1);
        async Task<(HttpStatusCode, JsonObject)> AddVoice(string name, string aliases)
        {
            using var form = new MultipartFormDataContent
            {
                { new ByteArrayContent(clip), "file", "ref.wav" }, { new StringContent(name), "name" }, { new StringContent(aliases), "aliases" },
            };
            using var response = await s.Client.PostAsync("/amql/voices", form);
            return (response.StatusCode, JsonNode.Parse(await response.Content.ReadAsStringAsync())!.AsObject());
        }
        var (status, voice) = await AddVoice("Cori", "en_GB-cori-medium, en_GB-cori-high");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("cori", voice["id"]!.GetValue<string>());
        // An alias another voice holds is refused.
        Assert.Equal(HttpStatusCode.Conflict, (await AddVoice("other", "en_GB-cori-medium")).Item1);
        Assert.Equal(HttpStatusCode.BadRequest, (await AddVoice("no spaces", "")).Item1);

        var (_, list) = await s.Send(HttpMethod.Get, "/v1/audio/voices");
        Assert.Equal(["cori"], list["data"]!.AsArray().Select(v => v!["id"]!.GetValue<string>()));
        Assert.Equal("cori", new VoiceStore(dir.Path).Resolve("en_GB-cori-medium")!.Name);

        // Speech: an unknown voice is an error, never another voice; formats are checked before any work.
        (status, var body) = await s.Send(HttpMethod.Post, "/v1/audio/speech", """{"model":"tts","input":"hi","voice":"alloy"}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("voice_not_found", body["error"]!["code"]!.GetValue<string>());
        (status, body) = await s.Send(HttpMethod.Post, "/v1/audio/speech", """{"model":"tts","input":"hi","voice":"cori","response_format":"aac"}""");
        Assert.Equal("response_format", body["error"]!["param"]!.GetValue<string>());
        (status, body) = await s.Send(HttpMethod.Post, "/v1/audio/speech", """{"model":"tts","input":"hi","voice":"cori","stream_format":"sse","response_format":"wav"}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        // A known voice and no model that speaks.
        await s.Send(HttpMethod.Put, "/v1/models/emb", Put(_c.Emb, """, "load": true"""));
        (status, body) = await s.Send(HttpMethod.Post, "/v1/audio/speech", """{"model":"emb","input":"hi","voice":"en_GB-cori-medium"}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        // Omitting the sole voice reaches the same model validation.
        var omitted = await s.Send(HttpMethod.Post, "/v1/audio/speech", """{"model":"emb","input":"hi"}""");
        Assert.Equal(body["error"]!["message"]!.GetValue<string>(), omitted.Item2["error"]!["message"]!.GetValue<string>());

        (status, _) = await s.Send(HttpMethod.Delete, "/amql/voices/cori");
        Assert.Equal(HttpStatusCode.OK, status);
        (status, _) = await s.Send(HttpMethod.Delete, "/amql/voices/cori");
        Assert.Equal(HttpStatusCode.NotFound, status);
    }

    [Fact]
    public async Task Put_With_Load_Loads_At_Once_And_Put_Again_Replaces_The_Settings()
    {
        var loader = new CountingLoader();
        await using var s = await Start(new ModelRegistry(loader));
        var (status, body) = await s.Send(HttpMethod.Put, "/v1/models/lm", Put(_c.Lm, """, "load": true, "max_tokens": 3"""));
        Assert.Equal(HttpStatusCode.Created, status);
        Assert.Equal("loaded", body["state"]!.GetValue<string>());
        Assert.Equal(3, body["defaults"]!["max_tokens"]!.GetValue<int>());

        (status, body) = await s.Send(HttpMethod.Put, "/v1/models/lm", Put(_c.Lm, """, "max_tokens": 5"""));
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("unloaded", body["state"]!.GetValue<string>());
        Assert.True(loader.Hosts.Single().Disposed);
        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Post, "/v1/models/lm/load")).Status);
        Assert.Equal(5, (await s.Send(HttpMethod.Get, "/v1/models/lm")).Body["defaults"]!["max_tokens"]!.GetValue<int>());

        Assert.Equal(HttpStatusCode.BadRequest, (await s.Send(HttpMethod.Put, "/v1/models/x", """{"path": "a", "temprature": 1}""")).Status);
        Assert.Equal(HttpStatusCode.BadRequest, (await s.Send(HttpMethod.Put, "/v1/models/x", """{"id": "y", "path": "a"}""")).Status);
    }

    [Fact]
    public async Task Concurrent_Requests_For_An_Unloaded_Model_Wait_For_One_Load()
    {
        var loader = new CountingLoader();
        await using var s = await Start(new ModelRegistry(loader));
        await s.Send(HttpMethod.Put, "/v1/models/emb", Put(_c.Emb));

        loader.Hold.Wait();
        var requests = Enumerable.Range(0, 4).Select(_ => s.Send(HttpMethod.Post, "/v1/embeddings", Embed)).ToList();
        Assert.True(await loader.Started.WaitAsync(TimeSpan.FromSeconds(30)));
        Assert.Equal("loading", await s.State("emb"));
        loader.Hold.Release();
        foreach (var r in requests)
        {
            Assert.Equal(HttpStatusCode.OK, (await r).Status);
        }
        Assert.Equal(1, loader.Loads);
    }

    [Fact]
    public async Task A_Failed_Load_Is_Reported_And_Tried_Again_By_The_Next_Request()
    {
        var loader = new CountingLoader();
        await using var s = await Start(new ModelRegistry(loader));
        string missing = Path.Combine(Path.GetTempPath(), "amql-no-such-container-" + Guid.NewGuid().ToString("N"));
        await s.Send(HttpMethod.Put, "/v1/models/gone", Put(missing));

        var (status, body) = await s.Send(HttpMethod.Post, "/v1/models/gone/load");
        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        Assert.Equal("model_load_failed", body["error"]!["code"]!.GetValue<string>());
        var model = (await s.Send(HttpMethod.Get, "/v1/models/gone")).Body;
        Assert.Equal("failed", model["state"]!.GetValue<string>());
        Assert.False(string.IsNullOrEmpty(model["error"]!.GetValue<string>()));

        Assert.Equal(HttpStatusCode.ServiceUnavailable, (await s.Send(HttpMethod.Post, "/v1/embeddings", """{"model":"gone","input":"x"}""")).Status);
        Assert.Equal(2, loader.Loads);
    }

    [Fact]
    public async Task Unloading_Waits_For_The_Requests_In_Flight_And_Never_Frees_An_Engine_In_Use()
    {
        var loader = new CountingLoader();
        var registry = new ModelRegistry(loader);
        var model = registry.Add(new ConfiguredModel("emb", _c.Emb, null, new ModelDefaults()));
        var lease = await registry.AcquireAsync(model, CancellationToken.None);

        await Assert.ThrowsAsync<ApiException>(() => registry.UnloadAsync(model, ifIdle: true, CancellationToken.None));
        var unload = registry.UnloadAsync(model, ifIdle: false, CancellationToken.None);
        await Task.Delay(100);
        Assert.False(unload.IsCompleted);
        Assert.Equal(ModelState.Unloading, model.State);
        Assert.False(lease.Host.Disposed);
        // The request still runs on its engines.
        Assert.NotEmpty(lease.Host.Embedder!.Embed(lease.Host.Embedder.Encode("still here")));

        // A request arriving now waits for the unload, then loads the model again.
        var next = registry.AcquireAsync(model, CancellationToken.None);
        await Task.Delay(50);
        Assert.False(next.IsCompleted);

        lease.Dispose();
        await unload.WaitAsync(TimeSpan.FromSeconds(30));
        Assert.True(lease.Host.Disposed);
        using var again = await next.WaitAsync(TimeSpan.FromSeconds(60));
        Assert.NotSame(lease.Host, again.Host);
        Assert.Equal(2, loader.Loads);
        again.Dispose();
        await registry.DisposeAsync();
        Assert.True(again.Host.Disposed);
    }

    [Fact]
    public async Task Models_Given_At_Start_Are_The_Same_Registry_Loaded()
    {
        using var host = ModelHost.Load("emb", _c.Emb);
        await using var app = ServerApp.Build(new[] { host }, new ServerSettings());
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        using var client = new HttpClient { BaseAddress = new Uri(app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First()) };
        var list = JsonNode.Parse(await client.GetStringAsync("/v1/models"))!["data"]!.AsArray();
        Assert.Equal("loaded", list.Single()!["state"]!.GetValue<string>());
        // No model named: the sole embedding model, as before.
        var r = await client.PostAsync("/v1/embeddings", new StringContent("""{"input":"hi"}""", Encoding.UTF8, "application/json"));
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        // Unloaded through the API, it loads again from the same settings.
        Assert.Equal(HttpStatusCode.OK, (await client.PostAsync("/v1/models/emb/unload", null)).StatusCode);
        Assert.True(host.Disposed);
        Assert.Equal(HttpStatusCode.OK, (await client.PostAsync("/v1/embeddings", new StringContent("""{"model":"emb","input":"hi"}""", Encoding.UTF8, "application/json"))).StatusCode);
        var status = JsonNode.Parse(await client.GetStringAsync("/amql/status"))!["models"]!.AsArray().Single()!;
        Assert.Equal("loaded", status["state"]!.GetValue<string>());
        await app.StopAsync();
    }

    [Fact]
    public async Task Management_Routes_Need_The_Api_Key_When_One_Is_Set()
    {
        await using var s = await Start(new ModelRegistry(new CountingLoader()), apiKey: "sk-test");
        s.Client.DefaultRequestHeaders.Authorization = null;
        Assert.Equal(HttpStatusCode.Unauthorized, (await s.Send(HttpMethod.Put, "/v1/models/emb", Put(_c.Emb))).Status);
        s.Client.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", "sk-test");
        Assert.Equal(HttpStatusCode.Created, (await s.Send(HttpMethod.Put, "/v1/models/emb", Put(_c.Emb))).Status);
    }

    // ── clusters ────────────────────────────────────────────────────────

    [Fact]
    public async Task Without_A_Cluster_Engine_Every_Cluster_Route_Answers_501()
    {
        // A host without the engine (no CUDA device): ClusterBackends.Create picks this one then.
        await using var s = await Start(new ModelRegistry(new CountingLoader(), new NoClusterBackend("no CUDA device")));
        await s.Send(HttpMethod.Put, "/v1/models/lm", Put(_c.Lm));
        foreach (var (method, path, body) in new (HttpMethod, string, string?)[]
                 {
                     (HttpMethod.Get, "/v1/cluster", null),
                     (HttpMethod.Get, "/v1/models/lm/cluster", null),
                     (HttpMethod.Put, "/v1/models/lm/cluster", """{"nodes": ["10.0.0.2:7100"]}"""),
                     (HttpMethod.Delete, "/v1/models/lm/cluster", null),
                     (HttpMethod.Delete, "/v1/cluster/memberships/m1", null),
                     (HttpMethod.Put, "/v1/cluster/key", """{"key": "secret"}"""),
                     (HttpMethod.Delete, "/v1/cluster/key", null),
                     (HttpMethod.Put, "/v1/models/lm2", Put(_c.Lm, """, "cluster": {"nodes": ["10.0.0.2:7100"]}""")),
                 })
        {
            var (status, answer) = await s.Send(method, path, body);
            Assert.True(status == HttpStatusCode.NotImplemented, $"{method} {path}: {status}");
            Assert.Equal("cluster_not_available", answer["error"]!["code"]!.GetValue<string>());
        }
        // And the models are served exactly as before.
        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Post, "/v1/models/lm/load")).Status);
    }

    [Fact]
    public async Task A_Distributed_Model_Forms_At_Load_Uses_Its_Cluster_Session_And_Releases_At_Unload()
    {
        var backend = new FakeBackend();
        var keys = new ClusterKeyRing();
        keys.Set(new ClusterKey(ClusterKeyRing.DefaultName, "group-secret-1"));
        await using var s = await Start(new ModelRegistry(new CountingLoader(), backend, keys));
        await s.Send(HttpMethod.Put, "/v1/models/lm", Put(_c.Lm));
        await s.Send(HttpMethod.Put, "/v1/models/emb", Put(_c.Emb, """, "load": true"""));

        var (status, body) = await s.Send(HttpMethod.Put, "/v1/models/lm/cluster",
            """{"nodes": ["10.0.0.2:7100", {"address": "10.0.0.3:7100", "capacity": "2GiB"}], "capacity": 1073741824, "context": 4096, "load": true}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("loaded", body["state"]!.GetValue<string>());
        var formed = backend.Formed.Single();
        Assert.Equal(new[] { "10.0.0.2:7100", "10.0.0.3:7100" }, formed.Request.Peers.Select(p => p.Address));
        Assert.Equal(2L << 30, formed.Request.Peers[1].Capacity);
        Assert.Equal(1L << 30, formed.Request.CoordinatorCapacity);
        Assert.Equal(4096, formed.Request.PlannedContext);
        Assert.Equal("group-secret-1"u8.ToArray(), formed.Request.Key.Secret);
        Assert.Same(ModelHost.DeviceGate, formed.Request.DeviceGate);
        Assert.Equal(1, formed.Sessions);
        Assert.Equal(3, body["plan"]!["nodes"]!.GetValue<int>());
        Assert.Equal(3, body["distribution"]!["node_states"]!.AsArray().Count);

        // Served through its normal endpoint, the local model beside it.
        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Post, "/v1/chat/completions",
            """{"model":"lm","messages":[{"role":"user","content":"hi"}],"max_tokens":2}""")).Status);
        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Post, "/v1/embeddings", Embed)).Status);

        var cluster = (await s.Send(HttpMethod.Get, "/v1/cluster")).Body;
        Assert.Equal("lm", cluster["coordinating"]!.AsArray().Single()!["model"]!.GetValue<string>());
        Assert.Equal(new[] { "default" }, cluster["keys"]!.AsArray().Select(k => k!.GetValue<string>()));

        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Post, "/v1/models/lm/unload")).Status);
        Assert.Equal(1, formed.Releases);
        Assert.True(formed.Disposed);

        // The distribution removed: the model loads on this host alone.
        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Delete, "/v1/models/lm/cluster")).Status);
        Assert.Equal(HttpStatusCode.NotFound, (await s.Send(HttpMethod.Get, "/v1/models/lm/cluster")).Status);
        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Post, "/v1/models/lm/load")).Status);
        Assert.Single(backend.Formed);
    }

    /// <summary>A distributed model's LoRAs are composed and checked on this host before its cluster forms, and the
    /// cluster is formed under their patch; a LoRA whose target is held quantised is refused before any node is asked.</summary>
    [Fact]
    public async Task A_Distributed_Model_Is_Formed_Under_Its_Loras_And_A_Quantised_Target_Is_Refused_Before_Any_Node_Is_Asked()
    {
        using var dir = new TempDir();
        List<(string, string, long, long)> targets;
        using (var container = Vindex3Container.Open(_c.Lm))
        using (var store = container.CreateOperandStore())
        {
            targets = AdapterHotSwapTests.Targets(Planner.Plan(container, container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store), store);
        }
        string loraDir = AdapterHotSwapTests.WriteLora(Path.Combine(dir.Path, "facts"), targets, 1.0, 5);
        var backend = new FakeBackend();
        var keys = new ClusterKeyRing();
        keys.Set(new ClusterKey(ClusterKeyRing.DefaultName, "secret"));
        await using var s = await Start(new ModelRegistry(new CountingLoader(), backend, keys));
        string loras = $$""", "loras": [{{JsonSerializer.Serialize(loraDir)}}]""";

        var (status, _) = await s.Send(HttpMethod.Put, "/v1/models/lm",
            Put(_c.Lm, $$"""{{loras}}, "cluster": {"nodes": ["10.0.0.2:7100"]}, "load": true"""));
        Assert.Equal(HttpStatusCode.Created, status);
        Assert.Equal("loaded", await s.State("lm"));
        var formed = Assert.Single(backend.Formed);
        var patch = formed.Request.Patch;
        Assert.NotNull(patch);
        Assert.True(patch!.KeepStoredPrecision);
        Assert.Empty(WeightPatch.ChangedBetween(patch, LoraAdapter.Compose([(LoraAdapter.Load(loraDir), 1.0)])));
        var host = s.Registry.Find("lm")!.Host!;
        Assert.Equal("facts", Assert.Single(host.Loras).Name);

        // The same model without the LoRA: another fingerprint, and no patch.
        await s.Send(HttpMethod.Put, "/v1/models/bare", Put(_c.Lm, """, "cluster": {"nodes": ["10.0.0.2:7100"]}, "load": true"""));
        Assert.Null(backend.Formed[1].Request.Patch);
        Assert.NotEqual(s.Registry.Find("bare")!.Host!.Fingerprint, host.Fingerprint);

        // Its down projections held as F16: the LoRA cannot go in, and no node is asked.
        string f16 = Path.Combine(dir.Path, "f16");
        AdapterHotSwapTests.CopyDownProjAsF16(_c.Lm, f16);
        int attempts = backend.Attempts;
        await s.Send(HttpMethod.Put, "/v1/models/q", Put(f16, $$"""{{loras}}, "cluster": {"nodes": ["10.0.0.2:7100"]}, "load": true"""));
        var model = s.Registry.Find("q")!;
        await Until(() => model.State == ModelState.Waiting, "waiting");
        Assert.True(model.ClusterRefused);
        var body = (await s.Send(HttpMethod.Get, "/v1/models/q")).Body;
        Assert.Contains("F16", body["cluster"]!["last_error"]!.GetValue<string>());
        Assert.Equal(attempts, backend.Attempts);
        Assert.Equal(2, backend.Formed.Count);
    }

    private static async Task Until(Func<bool> done, string what, int ms = 10_000)
    {
        for (int waited = 0; !done(); waited += 20)
        {
            Assert.True(waited < ms, $"not within {ms} ms: {what}");
            await Task.Delay(20);
        }
    }

    [Fact]
    public async Task A_Cluster_That_Ends_Goes_Back_To_Waiting_And_Forms_Again_Without_Any_Request()
    {
        var backend = new FakeBackend();
        var keys = new ClusterKeyRing();
        keys.Set(new ClusterKey("lab", "lab-secret"));
        await using var s = await Start(new ModelRegistry(new CountingLoader(), backend, keys) { RetryFirst = TimeSpan.FromMilliseconds(100) });
        await s.Send(HttpMethod.Put, "/v1/models/lm", Put(_c.Lm, """, "cluster": {"nodes": ["10.0.0.2:7100"], "key_name": "lab"}, "load": true"""));
        var first = backend.Formed.Single();
        Assert.Equal("lab", first.Request.Key.Name);

        // The node is gone for now: the cluster ends, the model waits, a request gets 503 at once with Retry-After.
        backend.Refuse = "node 1 (10.0.0.2:7100): cannot connect: refused";
        first.End("link to 10.0.0.2:7100 dropped");
        var model = s.Registry.Find("lm")!;
        await Until(() => model.State == ModelState.Waiting, "waiting");
        var body = (await s.Send(HttpMethod.Get, "/v1/models/lm")).Body;
        Assert.Equal("waiting", body["state"]!.GetValue<string>());
        Assert.NotNull(body["cluster"]!["last_error"]);
        Assert.NotNull(body["error"]);
        Assert.Equal(1, first.Releases);
        using (var request = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions")
               {
                   Content = new StringContent("""{"model":"lm","messages":[{"role":"user","content":"hi"}],"max_tokens":2}""", Encoding.UTF8, "application/json"),
               })
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            using var response = await s.Client.SendAsync(request);
            Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
            Assert.True(response.Headers.RetryAfter?.Delta is { TotalSeconds: >= 1 }, "Retry-After");
            Assert.Contains("model_waiting_for_cluster", await response.Content.ReadAsStringAsync());
            Assert.True(clock.ElapsedMilliseconds < 2000, "a request for a waiting model does not block for the retry");
        }

        // The retry keeps trying in the background, and forms it once the node is back: no request needed.
        await Until(() => backend.Attempts >= 3, "attempts in the background");
        backend.Refuse = null;
        await Until(() => model.State == ModelState.Loaded, "formed again by the retry");
        Assert.Equal(2, backend.Formed.Count);
        body = (await s.Send(HttpMethod.Get, "/v1/models/lm")).Body;
        Assert.Equal("ready", body["cluster"]!["state"]!.GetValue<string>());
        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Post, "/v1/chat/completions",
            """{"model":"lm","messages":[{"role":"user","content":"hi"}],"max_tokens":2}""")).Status);
    }

    [Fact]
    public async Task A_Cluster_That_Cannot_Form_Waits_With_Its_Reason_And_A_Refusal_Is_Retried_At_The_Slowest_Rate()
    {
        var backend = new FakeBackend();
        await using var s = await Start(new ModelRegistry(new CountingLoader(), backend));
        // No key anywhere: a setting of this host, which waiting does not heal.
        var (status, body) = await s.Send(HttpMethod.Put, "/v1/models/lm", Put(_c.Lm, """, "cluster": {"nodes": ["10.0.0.2:7100"]}, "load": true"""));
        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        Assert.Equal("model_waiting_for_cluster", body["error"]!["code"]!.GetValue<string>());
        Assert.Contains("no default cluster key", body["error"]!["message"]!.GetValue<string>());
        var cluster = (await s.Send(HttpMethod.Get, "/v1/models/lm")).Body["cluster"]!;
        Assert.Equal("waiting", cluster["state"]!.GetValue<string>());
        Assert.True(cluster["refused"]!.GetValue<bool>());
        Assert.InRange(cluster["next_attempt_in_s"]!.GetValue<double>(), 20, 37);

        // A node short of room heals by waiting: the next attempt is due in about a second.
        backend.Refuse = "10.0.0.2:7100 offers 1.0 GiB, the shard needs 3.2 GiB";
        await s.Send(HttpMethod.Put, "/v1/models/lm/cluster", """{"nodes": ["10.0.0.2:7100"], "key": "own-secret"}""");
        (status, body) = await s.Send(HttpMethod.Post, "/v1/models/lm/load");
        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        Assert.Contains("needs 3.2 GiB", body["error"]!["message"]!.GetValue<string>());
        cluster = (await s.Send(HttpMethod.Get, "/v1/models/lm")).Body["cluster"]!;
        Assert.False(cluster["refused"]!.GetValue<bool>());
        Assert.True(cluster["next_attempt_in_s"]!.GetValue<double>() <= 3);
        Assert.True(cluster["attempts"]!.GetValue<int>() >= 1);
        Assert.Empty(backend.Formed);

        // An explicit unload ends the wanting: no more attempts.
        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Post, "/v1/models/lm/unload")).Status);
        Assert.Equal("unloaded", await s.State("lm"));
        int attempts = backend.Attempts;
        await Task.Delay(3000);
        Assert.Equal(attempts, backend.Attempts);
    }

    [Fact]
    public async Task Probed_Nodes_Are_Reported_Per_Node_And_Retry_Tries_Now()
    {
        var backend = new FakeBackend
        {
            Probe = a => a.StartsWith("10.0.0.2")
                ? new ClusterProbe(a, false, null, null, null, null, null, null, null, "cannot connect: refused")
                : new ClusterProbe(a, true, false, null, null, null, null, null, null, "did not prove the cluster key"),
        };
        var keys = new ClusterKeyRing();
        keys.Set(new ClusterKey(ClusterKeyRing.DefaultName, "k"));
        await using var s = await Start(new ModelRegistry(new CountingLoader(), backend, keys));
        var (status, _) = await s.Send(HttpMethod.Put, "/v1/models/lm",
            Put(_c.Lm, """, "cluster": {"nodes": ["10.0.0.2:7100", "10.0.0.3:7100"]}, "load": true"""));
        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        var cluster = (await s.Send(HttpMethod.Get, "/v1/models/lm")).Body["cluster"]!;
        var nodes = cluster["nodes"]!.AsArray();
        Assert.Equal("unreachable", nodes[0]!["state"]!.GetValue<string>());
        Assert.Equal("refused", nodes[1]!["state"]!.GetValue<string>());
        Assert.Contains("prove", nodes[1]!["error"]!.GetValue<string>());
        Assert.True(cluster["refused"]!.GetValue<bool>());
        Assert.Equal(0, backend.Attempts);   // not formed while a node is down

        // Both fixed; retry now forms it, without waiting for the 30 s attempt.
        backend.Probe = a => new ClusterProbe(a, true, true, "v", true, "CUDA device", 1L << 30, 1L << 30, true, null);
        var (retried, body) = await s.Send(HttpMethod.Post, "/v1/models/lm/cluster/retry");
        Assert.Equal(HttpStatusCode.Accepted, retried);
        Assert.NotNull(body["state"]);           // the model's cluster object, as it is now
        Assert.Equal(2, body["nodes"]!.AsArray().Count);
        var model = s.Registry.Find("lm")!;
        await Until(() => model.State == ModelState.Loaded, "formed after retry");
        body = (await s.Send(HttpMethod.Get, "/v1/models/lm")).Body["cluster"]!.AsObject();
        Assert.Equal("ready", body["state"]!.GetValue<string>());
        Assert.All(body["nodes"]!.AsArray(), n => Assert.Equal("ready", n!["state"]!.GetValue<string>()));
        Assert.Equal([1, 2], body["nodes"]!.AsArray().Select(n => n!["node"]!.GetValue<int>()));

        // The probe (container by model id) and plan routes.
        var probe = (await s.Send(HttpMethod.Post, "/v1/cluster/probe", """{"nodes": ["10.0.0.4:7100", "10.0.0.5:7100"], "container": "lm"}""")).Body;
        Assert.Equal(["10.0.0.4:7100", "10.0.0.5:7100"], probe["nodes"]!.AsArray().Select(n => n!["address"]!.GetValue<string>()));
        var p = probe["nodes"]![0]!;
        Assert.True(p["reachable"]!.GetValue<bool>());
        Assert.True(p["key_ok"]!.GetValue<bool>());
        Assert.True(p["has_container"]!.GetValue<bool>());
        var plan = (await s.Send(HttpMethod.Post, "/v1/models/lm/cluster/plan", """{"nodes": ["10.0.0.4:7100"], "key_name": "default"}""")).Body;
        Assert.Equal("a plan", plan["plan_text"]!.GetValue<string>());
        Assert.Equal(["coordinator", "10.0.0.4:7100"], plan["nodes"]!.AsArray().Select(n => n!["address"]!.GetValue<string>()));
        Assert.Equal(100, plan["nodes"]![1]!["bytes"]!.GetValue<long>());
        Assert.Single(plan["probe"]!["nodes"]!.AsArray());
        Assert.Null(plan["error"]);
        var preview = (await s.Send(HttpMethod.Post, "/v1/cluster/plan",
            JsonSerializer.Serialize(new { container = _c.Lm, nodes = new[] { "10.0.0.4:7100" } }))).Body;
        Assert.Equal("a plan", preview["plan_text"]!.GetValue<string>());
        backend.Refuse = "node 1 (10.0.0.4:7100): offers 1.0 GiB, the shard needs 3.2 GiB";
        var (planStatus, refused) = await s.Send(HttpMethod.Post, "/v1/models/lm/cluster/plan", """{"nodes": ["10.0.0.4:7100"]}""");
        Assert.Equal(HttpStatusCode.OK, planStatus);
        Assert.Null(refused["plan"]);
        Assert.Contains("3.2 GiB", refused["error"]!.GetValue<string>());
        Assert.Equal(HttpStatusCode.NotFound, (await s.Send(HttpMethod.Post, "/v1/models/nope/cluster/plan", """{"nodes": ["a:1"]}""")).Status);
        Assert.Single(backend.Formed);   // the plans changed nothing
        Assert.Equal(["lm"], s.Registry.Models.Select(m => m.Id));
    }

    [Fact]
    public async Task The_State_File_Keeps_Run_Time_Models_Distributions_And_Wanting_Never_Keys()
    {
        using var dir = new TempDir();
        string path = Path.Combine(dir.Path, "state.json");
        var backend = new FakeBackend();
        var keys = new ClusterKeyRing();
        keys.Set(new ClusterKey(ClusterKeyRing.DefaultName, "k"));
        var start = new ConfiguredModel("emb", _c.Emb, null, new ModelDefaults());
        var registry = new ModelRegistry(new CountingLoader(), backend, keys) { StateFile = new ServerStateFile(path) };
        registry.AddFromStart(start);
        await using (var s = await Start(registry))
        {
            await s.Send(HttpMethod.Put, "/v1/models/lm", Put(_c.Lm, """, "cluster": {"nodes": ["10.0.0.2:7100"]}, "load": true"""));
            await s.Send(HttpMethod.Put, "/v1/models/own", Put(_c.Lm, """, "cluster": {"nodes": ["10.0.0.5:7100"], "key": "never-written-secret"}"""));
            Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Delete, "/v1/models/emb")).Status);
        }
        string text = File.ReadAllText(path);
        Assert.DoesNotContain("never-written-secret", text);
        var state = new ServerStateFile(path).Read(out var error)!;
        Assert.Null(error);
        var lm = state.Models.Single(m => m.Id == "lm");
        Assert.True(lm.Wanted);
        Assert.Equal("10.0.0.2:7100", lm.Spec!.Distribution!.Nodes.Single().Address);
        var own = state.Models.Single(m => m.Id == "own");
        Assert.False(own.Wanted);
        Assert.True(own.Spec!.Distribution!.OwnKeyNotKept);
        Assert.Throws<ClusterException>(() => own.Spec.Distribution.ResolveKey(keys));
        Assert.Equal(["emb"], state.RemovedConfig);

        // Unloading ends the wanting, across a restart too.
        var again = new ModelRegistry(new CountingLoader(), backend, keys) { StateFile = new ServerStateFile(path) };
        foreach (var e in state.Models)
        {
            var m = again.Add(e.Spec!);
            if (e.Wanted)
            {
                await again.LoadAsync(m, CancellationToken.None);
            }
        }
        Assert.Equal(ModelState.Loaded, again.Find("lm")!.State);
        await again.UnloadAsync(again.Find("lm")!, ifIdle: false, CancellationToken.None, endWanting: true);
        await again.DisposeAsync();
        Assert.False(new ServerStateFile(path).Read(out _)!.Models.Single(m => m.Id == "lm").Wanted);

        // A corrupt file is reported and ignored (kept aside), never thrown.
        File.WriteAllText(path, "{ not json");
        Assert.Null(new ServerStateFile(path).Read(out error));
        Assert.NotNull(error);
        Assert.True(File.Exists(path + ".unreadable"));
        File.WriteAllText(path, """{"version": 99, "models": []}""");
        Assert.Null(new ServerStateFile(path).Read(out error));
        Assert.Contains("version", error);
        Assert.Empty(new ServerStateFile(Path.Combine(dir.Path, "missing.json")).Read(out error)!.Models);
        Assert.Null(error);
    }

    [Fact]
    public async Task Keys_Are_Set_From_This_Machine_And_Never_Reported()
    {
        var backend = new FakeBackend();
        await using var s = await Start(new ModelRegistry(new CountingLoader(), backend));
        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Put, "/v1/cluster/key", """{"key": "top-secret-value"}""")).Status);
        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Put, "/v1/cluster/key", """{"name": "lab", "key": "another-secret-value"}""")).Status);
        await s.Send(HttpMethod.Put, "/v1/models/lm", Put(_c.Lm, """, "cluster": {"nodes": ["10.0.0.2:7100"], "key": "inline-secret-value"}"""));

        var everything = new StringBuilder();
        foreach (string path in new[] { "/v1/cluster", "/v1/models", "/v1/models/lm", "/v1/models/lm/cluster", "/amql/status" })
        {
            everything.Append(await s.Client.GetStringAsync(path));
        }
        string all = everything.ToString();
        Assert.DoesNotContain("secret-value", all);
        Assert.Contains("\"lab\"", all);
        Assert.Contains("\"own\"", all);

        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Delete, "/v1/cluster/key?name=lab")).Status);
        Assert.Equal(new[] { "default" }, (await s.Send(HttpMethod.Get, "/v1/cluster")).Body["keys"]!.AsArray().Select(k => k!.GetValue<string>()));
        Assert.Equal(HttpStatusCode.NotFound, (await s.Send(HttpMethod.Delete, "/v1/cluster/key?name=lab")).Status);
        Assert.Equal(HttpStatusCode.BadRequest, (await s.Send(HttpMethod.Put, "/v1/cluster/key", """{"key": ""}""")).Status);
    }

    [Fact]
    public async Task Memberships_Are_Listed_And_Left()
    {
        var backend = new FakeBackend();
        backend.Members.Add(new ClusterMembership("m1", "other-model", "sha256:abc", "10.0.0.9:7100", 123456, null, "default", DateTimeOffset.UtcNow));
        await using var s = await Start(new ModelRegistry(new CountingLoader(), backend));
        var listed = (await s.Send(HttpMethod.Get, "/v1/cluster")).Body["memberships"]!.AsArray().Single()!;
        Assert.Equal("10.0.0.9:7100", listed["coordinator"]!.GetValue<string>());
        Assert.Equal(123456, listed["bytes_held"]!.GetValue<long>());
        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Delete, "/v1/cluster/memberships/m1")).Status);
        Assert.Equal(("m1", "left"), backend.Ends.Single());
        Assert.Equal(HttpStatusCode.NotFound, (await s.Send(HttpMethod.Delete, "/v1/cluster/memberships/m1")).Status);
    }

    [Fact]
    public async Task Room_For_A_Join_Comes_From_The_Least_Recently_Used_Idle_Local_Model()
    {
        var backend = new FakeBackend();
        var keys = new ClusterKeyRing();
        keys.Set(new ClusterKey(ClusterKeyRing.DefaultName, "k"));
        var registry = new ModelRegistry(new CountingLoader(), backend, keys);
        var old = registry.Add(new ConfiguredModel("old", _c.Emb, null, new ModelDefaults()));
        var busy = registry.Add(new ConfiguredModel("busy", _c.Emb, null, new ModelDefaults()));
        var spread = registry.Add(new ConfiguredModel("spread", _c.Lm, null, new ModelDefaults())
        {
            Distribution = new ClusterSpec([new ClusterPeer("10.0.0.2:7100", null)], null, null, null, null),
        });
        var newer = registry.Add(new ConfiguredModel("newer", _c.Emb, null, new ModelDefaults()));
        await registry.LoadAsync(spread, CancellationToken.None);
        await registry.LoadAsync(old, CancellationToken.None);
        await Task.Delay(20);
        await registry.LoadAsync(newer, CancellationToken.None);
        using var holding = await registry.AcquireAsync(busy, CancellationToken.None);
        var listen = new System.Net.IPEndPoint(System.Net.IPAddress.Loopback, 7100);
        await backend.StartNodeAsync(new ClusterNodeOptions(listen, keys, null, registry, ModelHost.DeviceGate), CancellationToken.None);

        IClusterHost host = backend.Node!.Host;
        Assert.Equal("old", await host.UnloadIdleModelAsync(CancellationToken.None));
        Assert.Equal("newer", await host.UnloadIdleModelAsync(CancellationToken.None));
        Assert.Null(await host.UnloadIdleModelAsync(CancellationToken.None));   // busy has a request; spread is distributed
        Assert.Equal(ModelState.Loaded, busy.State);
        Assert.Equal(ModelState.Loaded, spread.State);
        Assert.Equal(ModelState.Unloaded, old.State);
        holding.Dispose();
        await registry.DisposeAsync();
    }

    [Fact]
    public void A_Distribution_In_The_Config_File_Is_Read_With_Its_Key_Kept_Out_Of_Reports()
    {
        using var dir = new TempDir();
        string file = Path.Combine(dir.Path, "models.json");
        File.WriteAllText(file, """
            {"models": [{"id": "big", "path": "big", "cluster": {"nodes": ["10.0.0.2:7100", {"address": "gpu3:7100", "capacity": "12GiB"}],
                         "capacity": 8589934592, "context": 32768, "key": "s3cret"}},
                        {"id": "small", "path": "small"}]}
            """);
        var models = ServerConfig.Read(file);
        var d = models[0].Distribution!;
        Assert.Equal(new[] { "10.0.0.2:7100", "gpu3:7100" }, d.Nodes.Select(n => n.Address));
        Assert.Equal(12L << 30, d.Nodes[1].Capacity);
        Assert.Equal(8L << 30, d.Capacity);
        Assert.Equal(32768, d.Context);
        Assert.Equal("big", d.Key!.Name);
        Assert.DoesNotContain("s3cret", d.ToJson().ToJsonString());
        Assert.DoesNotContain("s3cret", d.Key.ToString());
        Assert.Null(models[1].Distribution);

        File.WriteAllText(file, """{"models": [{"path": "big", "cluster": {"nodes": ["no-port"]}}]}""");
        Assert.Throws<InvalidDataException>(() => ServerConfig.Read(file));
        File.WriteAllText(file, """{"models": [{"path": "big", "cluster": {"nodes": ["a:1"], "key": "x", "key_name": "y"}}]}""");
        Assert.Throws<InvalidDataException>(() => ServerConfig.Read(file));
    }
}
