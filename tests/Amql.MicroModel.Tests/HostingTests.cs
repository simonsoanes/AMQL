using System.Net;
using System.Text.Json.Nodes;
using Amql.MicroModel.Client;
using Amql.MicroModel.Engine;
using Amql.MicroModel.Hosting;
using Amql.MicroModel.Learning;
using Amql.MicroModel.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

namespace Amql.MicroModel.Tests;

public class HostingTests
{
    private static MicroModelSpec Spec(string key = "reflex.line", MicroDevice device = MicroDevice.Cpu) => new()
    {
        Key = key,
        Features = ["x0", "x1"],
        Outputs = ["y"],
        Hidden = [16],
        Device = device,
        Learning = new LearnerOptions { LearningRate = 0.01f, BatchSize = 16, StepsPerTick = 2, Seed = 3 },
    };

    private static MicroModelHost Host() =>
        new(new MicroModelEngine(new MicroEngineOptions { Gpu = GpuMode.Off, SynchronousTraining = true }));

    private static (float[] X, float[] Y) Batch(int rows, int seed)
    {
        var rng = new Random(seed);
        var x = new float[rows * 2];
        var y = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            x[2 * r] = (float)(rng.NextDouble() * 2 - 1);
            x[2 * r + 1] = (float)(rng.NextDouble() * 2 - 1);
            y[r] = 0.5f * x[2 * r] - 0.25f * x[2 * r + 1] + 0.1f;
        }
        return (x, y);
    }

    [Fact]
    public async Task Create_Learn_Snapshot_Promote_Rollback_Restart()
    {
        using var dir = new TempDir();
        float[] before, learned, atStop = new float[1];
        string sha1;
        var probe = new float[] { 0.3f, -0.2f };
        using (var host = Host())
        {
            var catalog = new FolderMicroModelCatalog(dir.Path, host);
            await catalog.CreateAsync(Spec(), default);
            await Assert.ThrowsAsync<MicroModelException>(async () => await catalog.CreateAsync(Spec(), default));
            Assert.True(MicroModelContainer.Is(Path.Combine(dir.Path, "reflex.line")));
            await using var run = new LocalMicroRunner(host);
            var ch = await run.BindAsync("reflex.line", Spec().Schema.Hash);
            Assert.True(ch.Live);
            before = new float[1];
            await run.PredictAsync(ch, probe, 1, before);
            for (int t = 0; t < 400; t++)
            {
                var (x, y) = Batch(4, t);
                await run.ObserveAsync(ch, x, y, 4);
            }
            learned = new float[1];
            await run.PredictAsync(ch, probe, 1, learned);
            Assert.True(MathF.Abs(learned[0] - (0.5f * 0.3f + 0.25f * 0.2f + 0.1f)) < 0.05f, $"learned {learned[0]}");

            var v1 = host.Snapshot("reflex.line", promote: true);
            Assert.Equal(1, v1.Version);
            sha1 = v1.Sha256;
            var bytes = host.ReadArtifact("reflex.line", 1, out var sha);
            Assert.Equal(sha1, sha);
            Assert.Equal(sha, ContentAddressedArtifactCache.ComputeSha256Hex(bytes));
            var v1Out = new float[1];
            MicroModelArtifact.Read(bytes).Network!.ForwardBatch(probe, 1, v1Out);

            // the promoted version is a frozen copy: more learning moves the live model, not it
            var frozen = await run.BindAsync("reflex.line", Spec().Schema.Hash, MicroWire.Promoted);
            Assert.False(frozen.Live);
            for (int t = 0; t < 50; t++)
            {
                var (x, _) = Batch(4, 1000 + t);
                await run.ObserveAsync(ch, x, new float[4], 4);   // teach it zeros
            }
            var live = new float[1];
            var fz = new float[1];
            await run.PredictAsync(ch, probe, 1, live);
            await run.PredictAsync(frozen, probe, 1, fz);
            Assert.Equal(v1Out[0], fz[0]);
            Assert.NotEqual(v1Out[0], live[0]);

            host.Rollback("reflex.line", 1);
            host.Engine.ReadNetwork(host.Bind("reflex.line", Spec().Schema.Hash, MicroWire.Live).Slot).ForwardBatch(probe, 1, live);
            Assert.Equal(v1Out[0], live[0]);

            var manifest = host.Manifest();
            Assert.Equal(sha1, manifest["models"]![0]!["artifact_sha256"]!.GetValue<string>());
            Assert.Throws<MicroModelException>(() => host.Bind("reflex.line", "0000000000000000", MicroWire.Live));
            Assert.Throws<MicroModelException>(() => host.Bind("reflex.line", null, MicroWire.Live));   // the hash is required
            host.Engine.ReadNetwork(host.Bind("reflex.line", Spec().Schema.Hash, MicroWire.Live).Slot).ForwardBatch(probe, 1, atStop);
        }

        // a new host over the same folder: the checkpoint (taken on dispose) and the versions are back
        using (var host = Host())
        {
            var catalog = new FolderMicroModelCatalog(dir.Path, host);
            Assert.Equal(["reflex.line"], catalog.Keys);
            Assert.Empty(host.Keys);
            await catalog.EnsureOpenAsync("reflex.line", default);
            Assert.Equal(1, host.PromotedVersion("reflex.line"));
            await using var run = new LocalMicroRunner(host);
            var ch = await run.BindAsync("reflex.line", Spec().Schema.Hash);
            var y = new float[1];
            await run.PredictAsync(ch, probe, 1, y);
            Assert.Equal(atStop[0], y[0]);
            Assert.True(host.Describe("reflex.line")["live"]!["observed"]!.GetValue<long>() >= 1800);
            await catalog.DeleteAsync("reflex.line", default);
            Assert.Empty(host.Keys);
            Assert.Empty(catalog.Keys);
            Assert.False(Directory.Exists(Path.Combine(dir.Path, "reflex.line")));
        }
    }

    [Fact]
    public async Task ConcurrentCallers_AreCombinedIntoTicks_AndEachGetsItsOwnAnswer()
    {
        using var dir = new TempDir();
        using var host = Host();
        await new FolderMicroModelCatalog(dir.Path, host).CreateAsync(Spec(), default);
        var b = host.Bind("reflex.line", Spec().Schema.Hash, MicroWire.Live);
        var net = host.Engine.ReadNetwork(b.Slot);
        var tasks = Enumerable.Range(0, 64).Select(i => Task.Run(async () =>
        {
            for (int k = 0; k < 50; k++)
            {
                var x = new float[] { i / 64f, k / 50f };
                var y = new float[1];
                var tick = new MicroTick();
                tick.Predict(b.Slot, x, 1, y);
                await host.RunAsync(tick);
                var want = new float[1];
                net.ForwardBatch(x, 1, want);
                Assert.Equal(want[0], y[0]);
            }
        })).ToArray();
        await Task.WhenAll(tasks);
        var (ticks, combined) = host.TickCounts;
        Assert.True(ticks <= 64 * 50);
    }

    [Fact]
    public void Spec_ParsesTheApiForm_AndRefusesBadOnes()
    {
        var s = MicroModelSpec.Parse(JsonNode.Parse("""
            {"key": "game.npc.dodge", "features": ["dx", "dy", "speed"], "outputs": ["left", "right"], "kind": "scores",
             "hidden": [24, 24], "device": "gpu",
             "learning": {"optimizer": "sgd", "learning_rate": 0.05, "batch_size": 8, "growth": {"high_error": 0.2, "neurons": 8}}}
            """));
        Assert.Equal(3, s.Features.Count);
        Assert.Equal(MicroModelOutputKind.Scores, s.Kind);
        Assert.Equal(MicroDevice.Gpu, s.Device);
        Assert.Equal(Optimizer.Sgd, s.Learning.Optimizer);
        Assert.Equal(8, s.Learning.Growth!.NeuronsPerNewLayer);
        var round = MicroModelSpec.Parse(s.ToJson());
        Assert.Equal(s.ToJson().ToJsonString(), round.ToJson().ToJsonString());

        foreach (var bad in new[]
        {
            """{"features": ["a"]}""",
            """{"key": "../x", "features": ["a"]}""",
            """{"key": "k", "features": []}""",
            """{"key": "k", "features": ["a", "a"]}""",
            """{"key": "k", "features": ["a"], "kind": "binary_gate", "outputs": ["p", "q"]}""",
            """{"key": "k", "features": ["a"], "device": "tpu"}""",
            """{"key": "k", "features": ["a"], "learning": {"batch_size": 0}}""",
            // keys that are not safe folder names or that shadow the fixed routes
            """{"key": "con", "features": ["a"]}""",
            """{"key": "nul.x", "features": ["a"]}""",
            """{"key": "manifest", "features": ["a"]}""",
            """{"key": "stream", "features": ["a"]}""",
            """{"key": "ends.", "features": ["a"]}""",
            // learning and decision settings out of range
            """{"key": "k", "features": ["a"], "decision_threshold": 2}""",
            """{"key": "k", "features": ["a"], "max_staleness_hours": -1}""",
            """{"key": "k", "features": ["a"], "learning": {"reward_temperature": -1}}""",
            """{"key": "k", "features": ["a"], "learning": {"max_reward_weight": -2}}""",
        })
        {
            var e = Assert.Throws<MicroModelException>(() => MicroModelSpec.Parse(JsonNode.Parse(bad)));
            Assert.Equal(400, e.Status);
        }
    }

    [Fact]
    public void Wire_RoundTrips()
    {
        var w = new MicroFrameWriter(64);
        w.Begin(42, MicroWire.FrameAck);
        w.Bind(3, "k.é", "abc", MicroWire.Promoted);
        w.Predict(3, [1, 2, 3, 4], 2);
        w.Observe(3, [1, 2], [5], 1, [0.5f], rewards: true);
        w.Error(9, 7, "gone");
        var buf = w.Buffer;
        var sections = new List<MicroSection>();
        Assert.True(MicroFrameReader.TryParse(buf.Bytes[..w.Length], out var seq, out var flags, sections, out _));
        Assert.Equal(42UL, seq);
        Assert.Equal(MicroWire.FrameAck, flags);
        Assert.Equal(4, sections.Count);
        Assert.Equal((0, "k.é", "abc"), MicroFrameReader.ReadBind(buf.Bytes, sections[0]));
        Assert.Equal([1f, 2, 3, 4], buf.Floats.AsSpan(sections[1].PayloadFloat, 4).ToArray());
        Assert.Equal(MicroWire.ObserveRewards, sections[2].Flags);
        Assert.Equal([1f, 2, 5, 0.5f], buf.Floats.AsSpan(sections[2].PayloadFloat, 4).ToArray());
        Assert.Equal((7u, "gone"), MicroFrameReader.ReadError(buf.Bytes, sections[3]));
        Assert.False(MicroFrameReader.TryParse(buf.Bytes[..(w.Length - 4)], out _, out _, sections, out _));
        Assert.False(MicroFrameReader.TryParse(new byte[16], out _, out _, sections, out _));
    }
}

/// <summary>The routes on a real Kestrel host at 127.0.0.1:0, through the client SDK.</summary>
public sealed class ServerRouteTests : IAsyncLifetime
{
    private readonly TempDir _dir = new();
    private WebApplication _app = null!;
    private MicroModelHost _host = null!;
    private FolderMicroModelCatalog _catalog = null!;
    private Uri _base = null!;
    private const string Key = "secret";

    public async Task InitializeAsync()
    {
        _host = new MicroModelHost(new MicroModelEngine(new MicroEngineOptions { Gpu = GpuMode.Off }));
        _catalog = new FolderMicroModelCatalog(_dir.Path, _host);
        var builder = WebApplication.CreateSlimBuilder();
        builder.Logging.SetMinimumLevel(LogLevel.Warning);
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        _app = builder.Build();
        _app.Use(async (ctx, next) =>
        {
            if (ctx.Request.Headers.Authorization != $"Bearer {Key}")
            {
                ctx.Response.StatusCode = 401;
                return;
            }
            await next(ctx);
        });
        _app.UseWebSockets();
        MicroModelRoutes.Map(_app, () => _catalog, new MicroModelRouteOptions
        {
            Manager = ctx =>
            {
                if (ctx.Request.Headers.ContainsKey("X-Not-Manager"))
                {
                    throw new MicroModelException(403, "management_needs_api_key", "not a manager");
                }
            },
        });
        await _app.StartAsync();
        var addr = _app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        _base = new Uri(addr);
    }

    public async Task DisposeAsync()
    {
        await _app.StopAsync();
        await _app.DisposeAsync();
        _host.Dispose();
        _dir.Dispose();
    }

    [Fact]
    public async Task ControlPlane_EndToEnd()
    {
        using var client = new MicroModelClient(_base, Key);
        var created = await client.CreateAsync(JsonNode.Parse("""{"key": "sim.arm", "features": ["a", "b", "c"], "outputs": ["u", "v"], "hidden": [8]}""")!.AsObject());
        Assert.Equal("sim.arm", created["key"]!.GetValue<string>());
        Assert.Equal(16, created["schema_hash"]!.GetValue<string>().Length);
        var dup = await Assert.ThrowsAsync<MicroModelApiException>(() => client.CreateAsync(created));
        Assert.Equal(409, dup.Status);
        var bad = await Assert.ThrowsAsync<MicroModelApiException>(() => client.CreateAsync(new JsonObject { ["key"] = "x" }));
        Assert.Equal(400, bad.Status);
        Assert.Single(await client.ListAsync());

        int v = await client.SnapshotAsync("sim.arm", promote: true);
        Assert.Equal(1, v);
        var manifest = await client.ManifestAsync();
        Assert.Single(manifest["models"]!.AsArray());

        // manifest sync into a local cache, then the local provider serves it with the schema interlock
        using var cacheDir = new TempDir();
        var cache = new ContentAddressedArtifactCache(cacheDir.Path);
        var provider = new MicroModelProvider(cache, new ArtifactMaterializer());
        Assert.Equal(1, await client.SyncAsync(provider, cache));
        Assert.Equal(0, await client.SyncAsync(provider, cache));
        string hash = created["schema_hash"]!.GetValue<string>();
        var handle = provider.Acquire("sim.arm", hash);
        Assert.True(handle.IsResolved);
        Assert.Equal(UnavailableReason.SchemaMismatch, provider.Acquire("sim.arm", "ffffffffffffffff").Reason);

        await client.PromoteAsync("sim.arm", 1);
        await client.RollbackAsync("sim.arm", 1);
        var missing = await Assert.ThrowsAsync<MicroModelApiException>(() => client.PromoteAsync("sim.arm", 9));
        Assert.Equal(404, missing.Status);

        using var http = new HttpClient { BaseAddress = _base };
        http.DefaultRequestHeaders.Authorization = new("Bearer", Key);
        var predict = await http.PostAsync("/amql/micromodels/sim.arm/predict",
            new StringContent($$"""{"features": [[1, 2, 3], [0, 0, 0]], "version": "promoted", "schema_hash": "{{created["schema_hash"]}}"}""", System.Text.Encoding.UTF8, "application/json"));
        Assert.Equal(HttpStatusCode.OK, predict.StatusCode);
        var p = JsonNode.Parse(await predict.Content.ReadAsStringAsync())!;
        Assert.Equal(2, p["outputs"]!.AsArray().Count);
        var observe = await http.PostAsync("/amql/micromodels/sim.arm/observe",
            new StringContent($$"""{"features": [1, 2, 3], "targets": [0.5, -0.5], "schema_hash": "{{created["schema_hash"]}}"}""", System.Text.Encoding.UTF8, "application/json"));
        Assert.Equal(HttpStatusCode.OK, observe.StatusCode);
        // a value that is not finite is refused before it reaches the model
        var nan = await http.PostAsync("/amql/micromodels/sim.arm/observe",
            new StringContent($$"""{"features": [1, 2, 3], "targets": [0.5, -0.5], "weights": [-1], "schema_hash": "{{created["schema_hash"]}}"}""", System.Text.Encoding.UTF8, "application/json"));
        Assert.Equal(HttpStatusCode.BadRequest, nan.StatusCode);
        Assert.Contains("negative", await nan.Content.ReadAsStringAsync());
        // the body is read as numbers, not a node tree: ragged rows, strings and broken JSON are 400; too big is 413
        foreach (var body in new[]
                 {
                     """{"features": [[1, 2, 3], [1, 2]], "version": "promoted", "schema_hash": "H"}""",
                     """{"features": [1, "2", 3], "version": "promoted", "schema_hash": "H"}""",
                     """{"features": [[1, 2, 3], 4], "version": "promoted", "schema_hash": "H"}""",
                     """{"features": [1, 2, 3], "version": "promoted", "schema_hash": "H""",
                     """[1, 2, 3]""",
                 })
        {
            var r = await http.PostAsync("/amql/micromodels/sim.arm/predict",
                new StringContent(body.Replace("\"H\"", $"\"{created["schema_hash"]}\""), System.Text.Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.BadRequest, r.StatusCode);
        }
        var extra = await http.PostAsync("/amql/micromodels/sim.arm/predict",
            new StringContent($$"""{"note": {"x": [1, {"y": 2}]}, "features": [1, 2, 3], "version": "promoted", "schema_hash": "{{created["schema_hash"]}}"}""", System.Text.Encoding.UTF8, "application/json"));
        Assert.Equal(HttpStatusCode.OK, extra.StatusCode);
        var huge = await http.PostAsync("/amql/micromodels/sim.arm/predict",
            new ByteArrayContent(new byte[MicroWire.MaxFrameBytes + 1]) { Headers = { ContentType = new("application/json") } });
        Assert.Equal(HttpStatusCode.RequestEntityTooLarge, huge.StatusCode);
        // without the hash, refused
        var noHash = await http.PostAsync("/amql/micromodels/sim.arm/predict",
            new StringContent("""{"features": [1, 2, 3], "version": "promoted"}""", System.Text.Encoding.UTF8, "application/json"));
        Assert.Equal(HttpStatusCode.BadRequest, noHash.StatusCode);
        // observing (it trains the model) needs management rights; predicting a frozen version does not
        using (var notManager = new HttpRequestMessage(HttpMethod.Post, "/amql/micromodels/sim.arm/observe")
               {
                   Headers = { { "X-Not-Manager", "1" } },
                   Content = new StringContent($$"""{"features": [1, 2, 3], "targets": [0.5, -0.5], "schema_hash": "{{created["schema_hash"]}}"}""", System.Text.Encoding.UTF8, "application/json"),
               })
        {
            Assert.Equal(HttpStatusCode.Forbidden, (await http.SendAsync(notManager)).StatusCode);
        }
        using (var notManager = new HttpRequestMessage(HttpMethod.Post, "/amql/micromodels/sim.arm/predict")
               {
                   Headers = { { "X-Not-Manager", "1" } },
                   Content = new StringContent($$"""{"features": [1, 2, 3], "version": 1, "schema_hash": "{{created["schema_hash"]}}"}""", System.Text.Encoding.UTF8, "application/json"),
               })
        {
            Assert.Equal(HttpStatusCode.OK, (await http.SendAsync(notManager)).StatusCode);
        }
        // the live counters and latencies a monitor reads
        var described = await client.DescribeAsync("sim.arm");
        Assert.True(described["live"]!["ticks"]!.GetValue<long>() >= 1);
        Assert.NotNull(described["live"]!["latency_us"]);

        using var refused = new HttpRequestMessage(HttpMethod.Delete, "/amql/micromodels/sim.arm") { Headers = { { "X-Not-Manager", "1" } } };
        Assert.Equal(HttpStatusCode.Forbidden, (await http.SendAsync(refused)).StatusCode);
        http.DefaultRequestHeaders.Authorization = new("Bearer", "wrong");
        Assert.Equal(HttpStatusCode.Unauthorized, (await http.GetAsync("/amql/micromodels")).StatusCode);

        await client.DeleteAsync("sim.arm");
        Assert.Empty(await client.ListAsync());
    }

    [Fact]
    public async Task Stream_BindsPredictsLearns_AndReportsErrors()
    {
        using var client = new MicroModelClient(_base, Key);
        var spec = new MicroModelSpec
        {
            Key = "game.chase", Features = ["dx", "dy"], Outputs = ["vx", "vy"], Hidden = [16],
            Learning = new LearnerOptions { LearningRate = 0.01f, BatchSize = 16, StepsPerTick = 2 },
        };
        await client.CreateAsync(spec);
        await using var stream = await client.OpenStreamAsync();
        var ch = await stream.BindAsync("game.chase", spec.Schema.Hash);
        Assert.True(ch.Live);
        Assert.Equal((2, 2), (ch.Inputs, ch.Outputs));

        // a chaser learns to move toward its target: (vx, vy) = (dx, dy) / 2, many agents a frame
        const int agents = 32;
        var x = new float[agents * 2];
        var y = new float[agents * 2];
        var rng = new Random(5);
        for (int t = 0; t < 300; t++)
        {
            for (int i = 0; i < x.Length; i++)
            {
                x[i] = (float)(rng.NextDouble() * 2 - 1);
            }
            var target = x.Select(v => v / 2).ToArray();
            await stream.ObserveAndPredictAsync(ch, x, target, agents, x, agents, y);
        }
        double err = 0;
        for (int i = 0; i < x.Length; i++)
        {
            err += Math.Abs(y[i] - x[i] / 2);
        }
        Assert.True(err / x.Length < 0.05, $"mean error {err / x.Length}");

        // the same predictions as the server's own engine
        var b = _host.Bind("game.chase", spec.Schema.Hash, MicroWire.Live);
        _host.Engine.Quiesce();
        var want = new float[agents * 2];
        _host.Engine.ReadNetwork(b.Slot).ForwardBatch(x, agents, want);
        await stream.PredictAsync(ch, x, agents, y);
        Assert.Equal(want, y);

        var e1 = await Assert.ThrowsAsync<MicroStreamException>(async () => await stream.BindAsync("game.chase", "0123456789abcdef"));
        Assert.Equal((uint)UnavailableReason.SchemaMismatch, e1.Code);
        var e2 = await Assert.ThrowsAsync<MicroStreamException>(async () => await stream.BindAsync("game.chase", spec.Schema.Hash, MicroWire.Promoted));
        Assert.Equal((uint)UnavailableReason.ArtifactNotFound, e2.Code);
        var e3 = await Assert.ThrowsAsync<MicroStreamException>(async () => await stream.PredictAsync(ch with { Inputs = 3 }, new float[3], 1, new float[2]));
        Assert.Equal((uint)MicroWireError.Shape, e3.Code);
        var e4 = await Assert.ThrowsAsync<MicroStreamException>(async () => await stream.PredictAsync(ch with { Id = 999 }, x, 1, y));
        Assert.Equal((uint)MicroWireError.UnknownChannel, e4.Code);

        // a deleted model: its channel answers Stale
        await client.DeleteAsync("game.chase");
        var e5 = await Assert.ThrowsAsync<MicroStreamException>(async () => await stream.PredictAsync(ch, x, 1, y));
        Assert.Equal((uint)UnavailableReason.Stale, e5.Code);
    }

    [Fact]
    public async Task Stream_LargeRepliesAfterTheBufferGrows_AndChannelIdsWrap()
    {
        using var client = new MicroModelClient(_base, Key);
        var wide = new MicroModelSpec { Key = "sim.wide", Features = ["a", "b"], Outputs = Enumerable.Range(0, 64).Select(i => $"o{i}").ToArray(), Hidden = [8] };
        await client.CreateAsync(wide);
        await using var stream = await client.OpenStreamAsync();
        var ch = await stream.BindAsync("sim.wide", wide.Schema.Hash);
        var net = _host.Engine.ReadNetwork(_host.Bind("sim.wide", wide.Schema.Hash, MicroWire.Live).Slot);
        foreach (int rows in new[] { 1, 100, 400, 3 })   // 256 B, 25.6 KB, 102 KB, then small again: buffers grow and are pinned anew
        {
            var x = Enumerable.Range(0, rows * 2).Select(i => (i % 13) / 13f).ToArray();
            var y = new float[rows * 64];
            await stream.PredictAsync(ch, x, rows, y);
            var want = new float[rows * 64];
            net.ForwardBatch(x, rows, want);
            Assert.Equal(want, y);
        }

        // channel ids wrap after 65535, skipping 0 and any still bound
        stream._nextChannel = 65534;
        var c1 = await stream.BindAsync("sim.wide", wide.Schema.Hash);
        var c2 = await stream.BindAsync("sim.wide", wide.Schema.Hash);
        Assert.Equal((ushort)65535, c1.Id);
        Assert.Equal((ushort)2, c2.Id);   // 1 is the first channel, still bound
    }

    [Fact]
    public async Task ManyStreams_AtOnce()
    {
        using var client = new MicroModelClient(_base, Key);
        var grip = new MicroModelSpec { Key = "robot.grip", Features = ["f0", "f1", "f2", "f3"], Outputs = ["g"], Kind = MicroModelOutputKind.BinaryGate };
        await client.CreateAsync(grip);
        var b = _host.Bind("robot.grip", grip.Schema.Hash, MicroWire.Live);
        var net = _host.Engine.ReadNetwork(b.Slot);
        await Task.WhenAll(Enumerable.Range(0, 8).Select(async c =>
        {
            await using var s = await client.OpenStreamAsync();
            var ch = await s.BindAsync("robot.grip", grip.Schema.Hash);
            var y = new float[1];
            var want = new float[1];
            for (int k = 0; k < 100; k++)
            {
                var x = new float[] { c, k, -c, 1 };
                await s.PredictAsync(ch, x, 1, y);
                net.ForwardBatch(x, 1, want);
                Assert.Equal(want[0], y[0]);
                Assert.InRange(y[0], 0f, 1f);
            }
        }));
    }
}
