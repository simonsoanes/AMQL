using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Merge;
using Amql.Server;
using Amql.Train;
using Amql.Train.Block;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Drafter runs (<c>/amql/drafter-runs</c>, docs/block-drafter-generation.md section 7) on the CPU, over
/// fixtures/qwen-lm-tiny served from a model store: the request checked; a run with a device that trains the tiny
/// drafter of <see cref="BlockDrafterTrainerTests"/> from made-up sequences, paused at a step boundary, resumed and
/// finished, its status (held-out curve, conditional rates, each side's speed); the served engine's device refusing a
/// model served on the CPU; a measure that fails the gate refusing promotion; and a passing one promoting the run's
/// container as a new store version, served at once, with rollback to the version before. No GPU.
/// </summary>
[Collection("AMQL_CLI")]
public sealed class DrafterRunRoutesTests : IAsyncLifetime
{
    private readonly TempDir _dir = new();
    private WebApplication _app = null!;
    private ModelRegistry _registry = null!;
    private HttpClient _http = null!;
    private Func<DrafterRunContext, BlockRunEnd> _deviceBefore = null!;

    private string Runs => Path.Combine(_dir.Path, "runs");
    private string Store => Path.Combine(_dir.Path, "store");
    private string Container => Path.Combine(Store, "base");
    private string RunDir(string name) => Path.Combine(Runs, DrafterRunRoutes.Folder, name);

    // Holds the fake device's turns until set.
    private static readonly ManualResetEventSlim Go = new(true);

    // Turns after which the fake device holds itself (Go reset by the device, so no step runs past it); 0: never.
    private static int HoldAfter;
    private static int Turns;
    private static readonly ManualResetEventSlim Holding = new(false);

    public async Task InitializeAsync()
    {
        _deviceBefore = DrafterRunRoutes.Device;
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), Container, "qwen-lm-tiny");
        _registry = new ModelRegistry(new LocalModelLoader(warm: false));
        _app = ServerApp.Build(_registry, new ServerSettings(ApiKey: "k", DefaultMaxTokens: 8) { ModelStore = Store, TrainRuns = Runs });
        _app.Urls.Add("http://127.0.0.1:0");
        await _app.StartAsync();
        string url = _app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        _http = new HttpClient { BaseAddress = new Uri(url) };
        _http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", "k");
        var body = new JsonObject { ["path"] = Container, ["load"] = true };
        using var put = await _http.PutAsync("/v1/models/m", new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json"));
        Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
    }

    public async Task DisposeAsync()
    {
        Go.Set();
        DrafterRunRoutes.Device = _deviceBefore;
        DrafterRunRoutes.MeasureLauncher = null;
        _http.Dispose();
        await _app.StopAsync();
        await _app.DisposeAsync();
        await _registry.DisposeAsync();
        _dir.Dispose();
    }

    private async Task<(HttpStatusCode Status, JsonNode? Body)> Send(HttpMethod method, string path, JsonObject? json = null)
    {
        using var request = new HttpRequestMessage(method, path);
        if (json is not null)
        {
            request.Content = new StringContent(json.ToJsonString(), Encoding.UTF8, "application/json");
        }
        using var response = await _http.SendAsync(request);
        string text = await response.Content.ReadAsStringAsync();
        return (response.StatusCode, text.Length > 0 && (text[0] is '{' or '[') ? JsonNode.Parse(text) : null);
    }

    private static string? State(JsonNode? info) => (string?)info?["state"];

    private async Task<JsonNode> WaitFor(string run, Func<JsonNode, bool> done, int seconds = 120)
    {
        var until = DateTime.UtcNow.AddSeconds(seconds);
        while (true)
        {
            var (status, info) = await Send(HttpMethod.Get, $"/amql/drafter-runs/{run}");
            Assert.Equal(HttpStatusCode.OK, status);
            if (done(info!))
            {
                return info!;
            }
            Assert.True(DateTime.UtcNow < until, $"run '{run}' still {State(info)}: {info}");
            await Task.Delay(50);
        }
    }

    /// <summary>A device that trains the tiny drafter on the CPU from made-up sequences, as the served one would train
    /// the model's: the same run, pause, stop and resume.</summary>
    private static BlockRunEnd CpuDevice(DrafterRunContext c)
    {
        var s = BlockDrafterTrainerTests.Setup_(gated: true, seed: 3);
        using var b = new CpuBackend();
        using var trainer = BlockDrafterTrainerTests.Trainer_(b, s);
        if (File.Exists(Path.Combine(c.State, "drafter-state.bin")))
        {
            trainer.LoadState(c.State);
        }
        var o = c.Request.Options;
        var stream = new BlockStream(1L << 30, s.Ex.Taps.Length / s.Ex.Tokens.Length);
        var options = new BlockRunOptions { Tokens = o.Tokens, Anchors = 8, PerSequence = 4, Warmup = 2, EvalEvery = o.EvalEvery, SaveEvery = o.SaveEvery, LearningRate = 1e-2 };
        var run = new BlockDrafterRun(trainer, stream, BlockDrafterRunTests.Producer(s), [s.Ex], options, c.Dir, c.Log)
        {
            DeviceTurn = work =>
            {
                if (HoldAfter > 0 && Interlocked.Increment(ref Turns) == HoldAfter)
                {
                    Go.Reset();
                    Holding.Set();
                }
                Go.Wait(TimeSpan.FromSeconds(60));
                work();
            },
        };
        if (BlockRunProgress.Read(c.State) is { Finished: false } p)
        {
            run.Restore(p);
        }
        c.Live.Stream = stream;
        c.Live.Run = run;
        c.Live.Memory = new JsonObject { ["trainer_held_bytes"] = 1 };
        c.Live.Phase = "running";
        return run.Run(new Random(1), c.Live.Pause.Token, c.Live.Stop.Token);
    }

    private static void WriteMeasure(string dir, bool passed, long same, long all) =>
        File.WriteAllText(Path.Combine(dir, DrafterRunRoutes.MeasureFile), new JsonObject
        {
            ["passed"] = passed,
            ["measured"] = DateTime.UtcNow.AddSeconds(1).ToString("o"),
            ["figures"] = new JsonArray(
                new JsonObject { ["name"] = "agreement", ["pass"] = (double)same / all >= 0.97, ["detail"] = $"{same} of {all}" },
                new JsonObject { ["name"] = "lossless", ["pass"] = true, ["detail"] = "6 of 6 replies the same" }),
        }.ToJsonString());

    [Fact]
    public void The_Recipe_Settings_Parse_Keep_Their_Defaults_And_Survive_The_Saved_Request()
    {
        string root = Path.Combine(Path.GetTempPath(), "amql-drafter-req-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var plain = DrafterRequest.Parse(System.Text.Json.JsonDocument.Parse("""{"model":"m"}""").RootElement, root).Options;
            Assert.Equal((0.0, false, 1, 0.9, 0.95), (plain.Temperature, plain.AllRows, plain.Accumulate, plain.Beta1, plain.Beta2));
            Assert.Equal((7.0, false), (plain.Decay, plain.OwnTargets));
            var recipe = DrafterRequest.Parse(System.Text.Json.JsonDocument.Parse("""{"model":"m","decay":4,"own_targets":true}""").RootElement, root);
            var back = DrafterRequest.Parse(System.Text.Json.JsonDocument.Parse(recipe.ToJson().ToJsonString()).RootElement, root).Options;
            Assert.Equal((4.0, true), (back.Decay, back.OwnTargets));
            var set = DrafterRequest.Parse(System.Text.Json.JsonDocument.Parse(
                """{"model":"m","temperature":0.8,"all_rows":true,"accumulate":22,"beta1":0.9,"beta2":0.999}""").RootElement, root);
            Assert.Equal((0.8, true, 22, 0.9, 0.999), (set.Options.Temperature, set.Options.AllRows, set.Options.Accumulate, set.Options.Beta1, set.Options.Beta2));
            // What a run folder keeps reads back the same.
            var again = DrafterRequest.Parse(System.Text.Json.JsonDocument.Parse(set.ToJson().ToJsonString()).RootElement, root).Options;
            Assert.Equal((0.8, true, 22, 0.9, 0.999), (again.Temperature, again.AllRows, again.Accumulate, again.Beta1, again.Beta2));
            var run = Amql.Cli.DrafterJob.RunOptions(set.Options, 24);
            Assert.Equal((22, 0.9f, 0.999f), (run.Accumulate, run.Beta1, run.Beta2));
            foreach (var bad in new[] { """{"model":"m","accumulate":0}""", """{"model":"m","beta2":1}""", """{"model":"m","temperature":-1}""" })
            {
                Assert.Throws<ApiException>(() => DrafterRequest.Parse(System.Text.Json.JsonDocument.Parse(bad).RootElement, root));
            }
        }
        finally
        {
            Directory.Delete(root, true);
        }
    }

    [Fact]
    public void A_Run_Steps_With_Rowan_Unless_It_Asks_For_Adamw_And_A_Kept_Run_From_Before_Keeps_Adamw()
    {
        string root = Path.Combine(Path.GetTempPath(), "amql-drafter-opt-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            DrafterRequest Parse(string json) => DrafterRequest.Parse(System.Text.Json.JsonDocument.Parse(json).RootElement, root);
            var plain = Parse("""{"model":"m"}""");
            Assert.False(plain.Online);
            var online = Parse("""{"model":"m","online":true,"tokens":1,"anchors":1}""");
            Assert.True(online.Online);
            Assert.Equal("plain", online.Start);
            Assert.Empty(online.Options.Data);
            Assert.True(Parse(online.ToJson().ToJsonString()).Online);
            Assert.Throws<ApiException>(() => Parse("""{"model":"m","online":true,"optimizer":"adamw"}"""));
            Assert.Throws<ApiException>(() => Parse("""{"model":"m","online":true,"accumulate":2}"""));
            Assert.Equal((BlockOptimizer.Rowan, 0.01), (plain.Options.Optimizer, plain.Options.RowanTrust));
            var adamw = Parse("""{"model":"m","optimizer":"AdamW"}""");
            Assert.Equal(BlockOptimizer.AdamW, adamw.Options.Optimizer);
            Assert.Equal((BlockOptimizer.AdamW, 0.02), (Parse(adamw.ToJson().ToJsonString()).Options.Optimizer,
                Parse("""{"model":"m","rowan_trust":0.02}""").Options.RowanTrust));
            Assert.Throws<ApiException>(() => Parse("""{"model":"m","optimizer":"sgd"}"""));
            Assert.Throws<ApiException>(() => Parse("""{"model":"m","rowan_trust":-1}"""));

            // A run folder's request as kept: read back as sent; one written before the setting existed was AdamW's.
            string dir = Path.Combine(root, "run");
            Directory.CreateDirectory(dir);
            var kept = plain.ToJson();
            File.WriteAllText(Path.Combine(dir, DrafterRunRoutes.RequestFile), kept.ToJsonString());
            Assert.Equal(BlockOptimizer.Rowan, DrafterRequest.Read(dir).Options.Optimizer);
            kept.Remove("optimizer");
            kept.Remove("rowan_trust");
            File.WriteAllText(Path.Combine(dir, DrafterRunRoutes.RequestFile), kept.ToJsonString());
            Assert.Equal(BlockOptimizer.AdamW, DrafterRequest.Read(dir).Options.Optimizer);
        }
        finally
        {
            Directory.Delete(root, true);
        }
    }

    [Fact]
    public async Task A_Request_Is_Checked_Before_Anything_Starts()
    {
        async Task Refused(JsonObject body, HttpStatusCode status, string param)
        {
            var (code, error) = await Send(HttpMethod.Post, "/amql/drafter-runs/bad", body);
            Assert.True(code == status, $"{body}: {code} {error}");
            Assert.Equal(param, (string?)error!["error"]!["param"]);
            Assert.False(Directory.Exists(RunDir("bad")) && File.Exists(Path.Combine(RunDir("bad"), DrafterRunRoutes.RequestFile)));
        }
        await Refused(new JsonObject(), HttpStatusCode.BadRequest, "model");
        await Refused(new JsonObject { ["model"] = "m", ["start"] = "best" }, HttpStatusCode.BadRequest, "start");
        // A run never promotes itself: there is no such setting.
        await Refused(new JsonObject { ["model"] = "m", ["promote"] = "if_gate_passes" }, HttpStatusCode.BadRequest, "promote");
        await Refused(new JsonObject { ["model"] = "m", ["speed"] = 2 }, HttpStatusCode.BadRequest, "speed");
        await Refused(new JsonObject { ["model"] = "m", ["data"] = "../outside.jsonl" }, HttpStatusCode.BadRequest, "data");
        await Refused(new JsonObject { ["model"] = "m", ["data"] = "hf://models/x" }, HttpStatusCode.BadRequest, "data");
        await Refused(new JsonObject { ["model"] = "m", ["anchor_share"] = 0 }, HttpStatusCode.BadRequest, "anchor_share");
        await Refused(new JsonObject { ["model"] = "m", ["weighting"] = "linear" }, HttpStatusCode.BadRequest, "weighting");
        var (missing, _) = await Send(HttpMethod.Post, "/amql/drafter-runs/bad", new JsonObject { ["model"] = "nope" });
        Assert.Equal(HttpStatusCode.NotFound, missing);
        var (none, _) = await Send(HttpMethod.Get, "/amql/drafter-runs/none");
        Assert.Equal(HttpStatusCode.NotFound, none);
        var (notGoing, _) = await Send(HttpMethod.Post, "/amql/drafter-runs/none/pause");
        Assert.Equal(HttpStatusCode.NotFound, notGoing);
    }

    [Fact]
    public async Task A_Run_Pauses_Resumes_Finishes_And_Its_Failed_Measure_Refuses_Promotion()
    {
        DrafterRunRoutes.Device = CpuDevice;
        Go.Reset();
        var (created, info) = await Send(HttpMethod.Post, "/amql/drafter-runs/r1", new JsonObject
        {
            ["model"] = "m", ["tokens"] = 20_000, ["eval_every"] = 5000, ["save_every"] = 50, ["hfToken"] = "hf_secret_never_kept",
        });
        Assert.Equal(HttpStatusCode.Created, created);
        Assert.Null(info!["promote"]);
        Assert.Null(info["request"]!["promote"]);
        Assert.Contains("87.6%", (string?)info["note"]);
        Assert.DoesNotContain("hf_secret", File.ReadAllText(Path.Combine(RunDir("r1"), DrafterRunRoutes.RequestFile)));
        // Defaults filled in: the public data set, its refusal and multilingual parts left out.
        Assert.Equal("hf://datasets/allenai/tulu-3-sft-mixture", (string?)info["request"]!["data"]![0]);
        Assert.Contains("wildjailbreak", info["request"]!["skip_sources"]!.AsArray().Select(n => (string?)n));
        var (busy, _) = await Send(HttpMethod.Post, "/amql/drafter-runs/r1", new JsonObject { ["model"] = "m" });
        Assert.Equal(HttpStatusCode.Conflict, busy);

        // A few steps, then held at a turn while the pause is asked for: it ends at that step's end, the state written.
        Turns = 0;
        Holding.Reset();
        HoldAfter = 5;
        Go.Set();
        Assert.True(Holding.Wait(TimeSpan.FromSeconds(60)));
        HoldAfter = 0;
        var (paused, _) = await Send(HttpMethod.Post, "/amql/drafter-runs/r1/pause");
        Assert.Equal(HttpStatusCode.OK, paused);
        Go.Set();
        info = await WaitFor("r1", i => State(i) == "paused");
        int step = (int)info["step"]!;
        Assert.True(step >= 1, info.ToJsonString());
        Assert.True((long)info["tokens_seen"]! is > 0 and < 20_000);
        Assert.Equal(step, BlockRunProgress.Read(Path.Combine(RunDir("r1"), "state"))!.Step);
        var (measureWhilePaused, _) = await Send(HttpMethod.Post, "/amql/drafter-runs/r1/promote");
        Assert.Equal(HttpStatusCode.Conflict, measureWhilePaused);

        var (resumed, _) = await Send(HttpMethod.Post, "/amql/drafter-runs/r1/resume");
        Assert.Equal(HttpStatusCode.OK, resumed);
        info = await WaitFor("r1", i => State(i) == "finished");
        Assert.True((int)info["step"]! > step);
        Assert.True((long)info["tokens_seen"]! >= 20_000);
        var evals = info["evals"]!.AsArray();
        Assert.Equal(0L, (long)evals[0]!["tokens"]!);
        Assert.Equal((long)info["tokens_seen"]!, (long)evals[^1]!["tokens"]!);
        Assert.Equal(3, evals[^1]!["rows_given_previous"]!.AsArray().Count);
        Assert.True((double?)info["speed"]!["trainer_anchors_per_second"] > 0);
        Assert.True((double?)info["speed"]!["making_tokens_per_second"] > 0);
        var (listed, list) = await Send(HttpMethod.Get, "/amql/drafter-runs");
        Assert.Equal(HttpStatusCode.OK, listed);
        Assert.Contains(list!["data"]!.AsArray(), r => (string?)r!["name"] == "r1" && (string?)r["state"] == "finished");
        var (again, _) = await Send(HttpMethod.Post, "/amql/drafter-runs/r1/resume");
        Assert.Equal(HttpStatusCode.Conflict, again);

        // Promotion before a measure, then after one that fails the gate at today's agreement.
        var (early, refusal) = await Send(HttpMethod.Post, "/amql/drafter-runs/r1/promote");
        Assert.Equal(HttpStatusCode.Conflict, early);
        Assert.Contains("not been measured", (string?)refusal!["error"]!["message"]);
        DrafterRunRoutes.MeasureLauncher = (_, _, c) => WriteMeasure(c.Dir, passed: false, 10_003, 11_424);
        var (measured, _) = await Send(HttpMethod.Post, "/amql/drafter-runs/r1/measure");
        Assert.Equal(HttpStatusCode.Accepted, measured);
        info = await WaitFor("r1", i => State(i) == "rejected");
        Assert.False((bool?)info["measure"]!["passed"]);
        var (refused, why) = await Send(HttpMethod.Post, "/amql/drafter-runs/r1/promote");
        Assert.Equal(HttpStatusCode.Conflict, refused);
        Assert.Equal("gate_not_passed", (string?)why!["error"]!["code"]);
        Assert.Contains("agreement", (string?)why["error"]!["message"]);
        Assert.Equal(Path.GetFullPath(Container), Path.GetFullPath(_registry.Find("m")!.Spec.Path));

        var (deleted, _) = await Send(HttpMethod.Delete, "/amql/drafter-runs/r1");
        Assert.Equal(HttpStatusCode.OK, deleted);
        Assert.False(Directory.Exists(RunDir("r1")));
    }

    [Fact]
    public async Task A_Stopped_Run_Writes_Nothing_More_And_Can_Be_Resumed_From_Its_Last_Save()
    {
        DrafterRunRoutes.Device = CpuDevice;
        Go.Reset();
        var (created, _) = await Send(HttpMethod.Post, "/amql/drafter-runs/s1", new JsonObject { ["model"] = "m", ["tokens"] = 2000, ["eval_every"] = 1000 });
        Assert.Equal(HttpStatusCode.Created, created);
        var stopping = Task.Run(() => Send(HttpMethod.Post, "/amql/drafter-runs/s1/stop"));
        await Task.Delay(200);
        Go.Set();
        Assert.Equal(HttpStatusCode.OK, (await stopping).Status);
        var info = await WaitFor("s1", i => State(i) == "stopped");
        Assert.False(File.Exists(Path.Combine(RunDir("s1"), "state", BlockRunProgress.File)));
        var (resumed, _) = await Send(HttpMethod.Post, "/amql/drafter-runs/s1/resume");
        Assert.Equal(HttpStatusCode.OK, resumed);
        await WaitFor("s1", i => State(i) == "finished");
    }

    [Fact]
    public async Task The_Served_Engine_Refuses_A_Model_Served_On_The_Cpu()
    {
        DrafterRunRoutes.Device = ServedDrafterDevice.Run;
        var (created, _) = await Send(HttpMethod.Post, "/amql/drafter-runs/cpu", new JsonObject { ["model"] = "m" });
        Assert.Equal(HttpStatusCode.Created, created);
        var info = await WaitFor("cpu", i => State(i) is "failed");
        Assert.Contains("cannot be read for a drafter while it serves", (string?)info["message"]);
        // Nothing made: no container of its own, no state.
        Assert.False(Directory.Exists(Path.Combine(RunDir("cpu"), DrafterRunRoutes.ContainerFolder)));
    }

    [Fact]
    public async Task A_Promotion_Whose_Reload_Fails_Puts_The_Version_Before_Back_And_Says_So()
    {
        // The run's container is missing one of the model's own segments: it is copied in, and does not load.
        DrafterRunRoutes.Device = c =>
        {
            LinkedCopyTests.Prepare(Container, c.Container);
            string lost = Directory.EnumerateFiles(Path.Combine(c.Container, "segments"))
                .First(f => !Path.GetFileName(f).StartsWith(Amql.Inference.BlockDrafterPlan.Stack, StringComparison.Ordinal));
            File.Delete(lost);
            new BlockRunProgress(1, 1, 2000, 10, 0, 0, new Dictionary<string, long>(), 1, Finished: true).Write(c.State);
            return BlockRunEnd.Finished;
        };
        DrafterRunRoutes.MeasureLauncher = (_, _, c) => WriteMeasure(c.Dir, passed: true, 990, 1000);
        var before = Hashes(Container);
        Assert.Equal(HttpStatusCode.Created, (await Send(HttpMethod.Post, "/amql/drafter-runs/f1", new JsonObject { ["model"] = "m", ["start"] = "plain" })).Status);
        await WaitFor("f1", i => State(i) == "finished");
        Assert.Equal(HttpStatusCode.Accepted, (await Send(HttpMethod.Post, "/amql/drafter-runs/f1/measure")).Status);
        await WaitFor("f1", i => State(i) == "measured");

        var (status, error) = await Send(HttpMethod.Post, "/amql/drafter-runs/f1/promote");
        Assert.True(status == (HttpStatusCode)422, error?.ToJsonString());
        Assert.Equal("promotion_rolled_back", (string?)error!["error"]!["code"]);
        Assert.Contains("previous files were put back", (string?)error["error"]!["message"]);
        var model = _registry.Find("m")!;
        Assert.Equal(ModelState.Loaded, model.State);
        Assert.Equal(Path.GetFullPath(Container), Path.GetFullPath(model.Spec.Path));
        Assert.Equal(before, Hashes(Container));
        Assert.False(Directory.Exists(Path.Combine(Store, "base@2")));
        var info = (await Send(HttpMethod.Get, "/amql/drafter-runs/f1")).Body!;
        Assert.False((bool?)info["promotion"]!["promoted"]);
        Assert.True((bool?)info["promotion"]!["rolled_back"]);
        var (rolled, _) = await Send(HttpMethod.Post, "/amql/models/m/drafter/rollback");
        Assert.Equal(HttpStatusCode.Conflict, rolled);
    }

    private static Dictionary<string, string> Hashes(string dir) =>
        Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories).ToDictionary(f => Path.GetRelativePath(dir, f),
            f => Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(f))));

    [Fact]
    public async Task A_Whole_Run_Without_A_Promote_Leaves_The_Served_Model_And_Its_Drafter_As_They_Were()
    {
        // A served container with a block drafter of its own; the run's copy links its segments.
        string drafted = Path.Combine(Store, "drafted");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), drafted, "qwen-lm-tiny");
        Attach.BlockDrafterPlain(drafted, new BlockPlainOptions
        {
            Layers = 1, Heads = 2, KvHeads = 1, TargetLayers = [0, 1], Block = 4, Window = 32, TopK = 4, MaskToken = 0,
        });
        var put = await Send(HttpMethod.Put, "/v1/models/d", new JsonObject { ["path"] = drafted, ["load"] = true });
        Assert.True(put.Status == HttpStatusCode.OK || put.Status == HttpStatusCode.Created, put.Body?.ToJsonString());
        var before = Hashes(drafted);
        Assert.Contains(before.Keys, k => k.Contains(Amql.Inference.BlockDrafterPlan.Stack));
        var host = _registry.Find("d")!.Host!;
        int weights = host.WeightsVersion;

        // The device as the served one makes its container (linked, a fresh drafter attached in the copy), then trains.
        DrafterRunRoutes.Device = c =>
        {
            LinkedCopyTests.Prepare(drafted, c.Container);
            return CpuDevice(c);
        };
        DrafterRunRoutes.MeasureLauncher = (_, _, c) => WriteMeasure(c.Dir, passed: true, 990, 1000);
        Go.Set();
        var (created, _) = await Send(HttpMethod.Post, "/amql/drafter-runs/w1", new JsonObject { ["model"] = "d", ["tokens"] = 4000, ["eval_every"] = 2000 });
        Assert.Equal(HttpStatusCode.Created, created);
        await WaitFor("w1", i => State(i) == "finished");
        Assert.Equal(HttpStatusCode.Accepted, (await Send(HttpMethod.Post, "/amql/drafter-runs/w1/measure")).Status);
        await WaitFor("w1", i => State(i) == "measured");

        Assert.Equal(before, Hashes(drafted));
        Assert.Same(host, _registry.Find("d")!.Host);
        Assert.Equal(weights, host.WeightsVersion);
        Assert.Equal(Path.GetFullPath(drafted), Path.GetFullPath(_registry.Find("d")!.Spec.Path));
        Assert.False(Directory.Exists(Path.Combine(Store, "drafted@2")));
        // Its drafter is in its own folder, nowhere else.
        Assert.True(File.Exists(Path.Combine(RunDir("w1"), DrafterRunRoutes.ContainerFolder, "index.json")));
    }

    [Fact]
    public async Task A_Passing_Measure_Promotes_A_New_Store_Version_And_Rollback_Goes_Back()
    {
        // The run's container as the served device makes it: the served one linked, a plain drafter made in it.
        DrafterRunRoutes.Device = c =>
        {
            LinkedCopyTests.Prepare(Container, c.Container);
            new BlockRunProgress(1, 1, 2000, 10, 0, 0, new Dictionary<string, long>(), 1, Finished: true).Write(c.State);
            return BlockRunEnd.Finished;
        };
        DrafterRunRoutes.MeasureLauncher = (_, _, c) => WriteMeasure(c.Dir, passed: true, 990, 1000);
        var (created, _) = await Send(HttpMethod.Post, "/amql/drafter-runs/p1", new JsonObject { ["model"] = "m", ["start"] = "plain" });
        Assert.Equal(HttpStatusCode.Created, created);
        await WaitFor("p1", i => State(i) == "finished");
        Assert.Equal(HttpStatusCode.Accepted, (await Send(HttpMethod.Post, "/amql/drafter-runs/p1/measure")).Status);
        await WaitFor("p1", i => State(i) == "measured");

        var (promoted, record) = await Send(HttpMethod.Post, "/amql/drafter-runs/p1/promote");
        Assert.True(promoted == HttpStatusCode.OK, record?.ToJsonString());
        Assert.True((bool?)record!["promoted"]);
        Assert.Equal(1, (int?)record["from_version"]);
        Assert.Equal(2, (int?)record["to_version"]);
        Assert.Contains("this node only", (string?)record["peers"]);
        // Put in by a reload, never the in-place weight swap; said in the reply, with what became of kept conversations.
        Assert.Contains("reloaded", (string?)record["reload"]);
        Assert.Contains("kept conversations were not carried over", (string?)record["reload"]);
        Assert.Empty(record["update"]!["swapped"]!.AsArray());
        Assert.Contains("m", record["update"]!["reloaded"]!.AsArray().Select(n => (string?)n));
        string version2 = Path.Combine(Store, "base@2");
        var model = _registry.Find("m")!;
        Assert.Equal(Path.GetFullPath(version2), Path.GetFullPath(model.Spec.Path));
        Assert.Equal(ModelState.Loaded, model.State);
        // The drafter is in the new version; the one served before is kept, untouched.
        Assert.True(File.Exists(Path.Combine(version2, "segments", $"{Amql.Inference.BlockDrafterPlan.Stack}.bin")));
        Assert.False(File.Exists(Path.Combine(Container, "segments", $"{Amql.Inference.BlockDrafterPlan.Stack}.bin")));
        Assert.True(File.Exists(Path.Combine(Container, "index.json")));
        Assert.Equal("promoted", State((await Send(HttpMethod.Get, "/amql/drafter-runs/p1")).Body));
        // Why kept conversations are not carried over: a saved state is keyed by the container's files.
        Assert.NotEqual(KvPageStore.Fingerprint(Container, "g"), KvPageStore.Fingerprint(version2, "g"));

        var (rolled, back) = await Send(HttpMethod.Post, "/amql/models/m/drafter/rollback");
        Assert.True(rolled == HttpStatusCode.OK, back?.ToJsonString());
        Assert.Equal(1, (int?)back!["version"]);
        Assert.Equal(Path.GetFullPath(Container), Path.GetFullPath(_registry.Find("m")!.Spec.Path));
        var (twice, _) = await Send(HttpMethod.Post, "/amql/models/m/drafter/rollback");
        Assert.Equal(HttpStatusCode.Conflict, twice);
    }
}

/// <summary>The linked copy a drafter run makes of the served container: segments linked, the rest copied, and a
/// drafter attached to the copy leaving the original as it was.</summary>
public sealed class LinkedCopyTests
{
    /// <summary>A run's container as the served device prepares one: <paramref name="served"/> linked, a plain block
    /// drafter (two layers, taps after layers 0 and 1) made in it.</summary>
    internal static void Prepare(string served, string dir)
    {
        LinkedCopy.Copy(served, dir);
        Attach.BlockDrafterPlain(dir, new BlockPlainOptions
        {
            Layers = 1, Heads = 2, KvHeads = 1, TargetLayers = [0, 1], Block = 4, Window = 32, TopK = 4, MaskToken = 0,
        });
    }

    [Fact]
    public void A_Drafter_Attached_To_The_Copy_Leaves_The_Original_As_It_Was()
    {
        using var dir = new TempDir();
        string served = Path.Combine(dir.Path, "served"), copy = Path.Combine(dir.Path, "copy");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), served, "qwen-lm-tiny");
        var before = Directory.EnumerateFiles(served, "*", SearchOption.AllDirectories)
            .ToDictionary(f => Path.GetRelativePath(served, f), f => Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(f))));
        var (linked, copied) = LinkedCopy.Copy(served, copy);
        Assert.True(linked > 0 && copied > 0);
        Assert.Throws<InvalidOperationException>(() => LinkedCopy.Copy(served, copy));
        Attach.BlockDrafterPlain(copy, new BlockPlainOptions
        {
            Layers = 1, Heads = 2, KvHeads = 1, TargetLayers = [0, 1], Block = 4, Window = 32, TopK = 4, MaskToken = 0,
        });
        var after = Directory.EnumerateFiles(served, "*", SearchOption.AllDirectories)
            .ToDictionary(f => Path.GetRelativePath(served, f), f => Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(f))));
        Assert.Equal(before, after);
        Assert.True(File.Exists(Path.Combine(copy, "segments", $"{Amql.Inference.BlockDrafterPlan.Stack}.bin")));
        Assert.NotEqual(File.ReadAllText(Path.Combine(served, "index.json")), File.ReadAllText(Path.Combine(copy, "index.json")));
        // Deleting the copy removes its links only.
        Directory.Delete(copy, recursive: true);
        Assert.Equal(before.Keys.Order(), Directory.EnumerateFiles(served, "*", SearchOption.AllDirectories).Select(f => Path.GetRelativePath(served, f)).Order());
    }
}
