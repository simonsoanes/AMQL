using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Inference.DynamicAdapters;
using Amql.Server;

namespace Amql.Tests;

// A LoRA adapter run on the engine a model serves from (POST /amql/adapter-runs/{name} with "hot": true): what a client
// sends is trained beside the weights, between requests, and comes back as the same report and zip as the child's.
public sealed partial class DynamicAdapterServerTests
{
    private static DynamicAdapterSettings HotSettings => new() { Mode = DynamicAdapterMode.Off, BakeShare = 0.5 };

    private static async Task PutInput(Served s, string run, string file, params JsonObject[] lines)
    {
        using var put = await s.Http.PutAsync($"/amql/adapter-runs/{run}/input/{file}",
            new StringContent(string.Join("\n", lines.Select(l => l.ToJsonString())), Encoding.UTF8, "application/x-ndjson"));
        Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
    }

    private static JsonObject Taught(string id, string user, string completion) => new()
    {
        ["id"] = id,
        ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = user }),
        ["completion"] = completion,
    };

    private static Task<(HttpStatusCode Code, JsonObject Body)> StartHotRun(Served s, string run, params string[] arguments) =>
        Send(s, HttpMethod.Post, $"/amql/adapter-runs/{run}", new JsonObject
        {
            ["kind"] = "lora", ["over"] = "on", ["hot"] = true, ["data"] = "train.jsonl", ["anchors"] = "anchors.jsonl",
            ["arguments"] = new JsonArray(arguments.Select(a => (JsonNode?)a).ToArray()),
        });

    private static async Task<JsonObject> RunIs(Served s, string run, Func<JsonObject, bool> there)
    {
        for (int i = 0; i < 1200; i++)
        {
            var (_, info) = await Send(s, HttpMethod.Get, $"/amql/adapter-runs/{run}");
            if (there(info))
            {
                return info;
            }
            await Task.Delay(50);
        }
        throw new TimeoutException($"run {run} did not get there");
    }

    private static bool Ended(JsonObject info) => (string?)info["state"] is not ("running" or "new");

    private static async Task Inputs(Served s, string run)
    {
        await PutInput(s, run, "train.jsonl", Taught("t1", "capital of x?", " y"), Taught("t2", "capital of p?", " q"));
        await PutInput(s, run, "anchors.jsonl", new JsonObject { ["id"] = "a1", ["prompt"] = "hello there" });
    }

    [Fact]
    public async Task A_hot_run_trains_what_a_client_sent_beside_requests_and_its_zip_is_served()
    {
        if (!Gpu() || !SeamBuilt())
        {
            return;
        }
        await using var s = await Start(HotSettings, ("on", null));
        var (_, listed) = await Send(s, HttpMethod.Get, "/v1/models/on/adapters");
        Assert.True((bool)listed["hot_training"]!["available"]!, listed.ToJsonString());

        var ask = Ask("on", null);
        await Chat(s, ask);
        string idle = Logprobs(await Chat(s, ask));
        await Inputs(s, "h1");
        var (code, started) = await StartHotRun(s, "h1", "--steps", "30", "--rank", "4", "--lr", "0.02", "--anchor-tokens", "3");
        Assert.True(code == HttpStatusCode.Created, started.ToJsonString());
        Assert.True((bool)started["hot"]!);

        // One at a time, and nothing it does reaches a reply.
        await Inputs(s, "h2");
        var (second, busy) = await StartHotRun(s, "h2", "--steps", "1");
        if (!Ended(await RunIs(s, "h1", _ => true)))
        {
            Assert.Equal(HttpStatusCode.Conflict, second);
            Assert.Equal("training_busy", (string?)busy["error"]!["code"]);
        }
        JsonObject info;
        do
        {
            Assert.Equal(idle, Logprobs(await Chat(s, ask)));
            info = await RunIs(s, "h1", _ => true);
        }
        while (!Ended(info));
        Assert.True((string?)info["state"] == "finished", info.ToJsonString());
        Assert.Equal(idle, Logprobs(await Chat(s, ask)));
        var host = s.Registry.Find("on")!.Host!;
        Assert.False(host.HotTrains);
        Assert.Empty(host.Generator!.Batch!.Engine.Loras);   // the trainer's own is off the device

        var (_, report) = await Send(s, HttpMethod.Get, "/amql/adapter-runs/h1/files/report.json");
        Assert.True((double)report["finalLoss"]! < (double)report["initialLoss"]!, report.ToJsonString());
        Assert.Equal(1, (int)report["anchors"]!["measured"]!);
        Assert.Equal("rowan", (string?)report["optimizer"]);
        // Not told which layers, it takes a bake's: the last ones, more than lora-train's one.
        Assert.True(report["layers"]!.AsArray().Count > 1, report["layers"]!.ToJsonString());
        var (_, log) = await Send(s, HttpMethod.Get, "/amql/adapter-runs/h1/output");
        Assert.Contains("loss ", log.ToJsonString());

        // The zip goes on as any adapter's does, into the weights being served.
        byte[] zip = await s.Http.GetByteArrayAsync("/amql/adapter-runs/h1/files/adapter.zip");
        string before = host.Fingerprint;
        Assert.Equal(before, (string?)info["over_fingerprint"]);
        var content = new ByteArrayContent(zip);
        content.Headers.ContentType = new("application/zip");
        using var put = await s.Http.PutAsync("/v1/models/on/adapters/taught", content);
        Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        Assert.NotEqual(before, host.Fingerprint);
        Assert.Equal("taught", Assert.Single(host.Loras).Name);

        // A further run is trained over it, and says so.
        await Inputs(s, "h3");
        (code, started) = await StartHotRun(s, "h3", "--steps", "2", "--optimizer", "adam");
        Assert.True(code == HttpStatusCode.Created, started.ToJsonString());
        info = await RunIs(s, "h3", Ended);
        Assert.True((string?)info["state"] == "finished", info.ToJsonString());
        (_, var further) = await Send(s, HttpMethod.Get, "/amql/adapter-runs/h3/files/report.json");
        Assert.Equal("adam", (string?)further["optimizer"]);
        Assert.StartsWith("taught", (string?)further["over"]![0]!["name"]);   // its folder, stamped when it was sent
        // What was taught is there from its first step: the engine it trained on had the first LoRA in its weights.
        Assert.True((double)further["initialLoss"]! < (double)report["initialLoss"]!, further.ToJsonString());
    }

    [Fact]
    public async Task A_hot_run_ends_when_the_weights_change_when_it_is_stopped_and_when_its_model_is_unloaded()
    {
        if (!Gpu() || !SeamBuilt())
        {
            return;
        }
        await using var s = await Start(HotSettings, ("on", null));
        var host = s.Registry.Find("on")!.Host!;
        string[] endless = ["--steps", "1000000", "--target-loss", "0", "--rank", "2", "--anchor-tokens", "3", "--no-decode"];

        // A small one first, for a LoRA to apply.
        await Inputs(s, "small");
        await StartHotRun(s, "small", "--steps", "1", "--rank", "2");
        Assert.Equal("finished", (string?)(await RunIs(s, "small", Ended))["state"]);
        byte[] zip = await s.Http.GetByteArrayAsync("/amql/adapter-runs/small/files/adapter.zip");

        await Inputs(s, "swapped");
        Assert.Equal(HttpStatusCode.Created, (await StartHotRun(s, "swapped", endless)).Code);
        await RunIs(s, "swapped", i => (int?)i["step"] > 0);
        var content = new ByteArrayContent(zip);
        content.Headers.ContentType = new("application/zip");
        using (var put = await s.Http.PutAsync("/v1/models/on/adapters/taught", content))
        {
            Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        }
        var info = await RunIs(s, "swapped", Ended);
        Assert.Equal("failed", (string?)info["state"]);
        Assert.Contains("weights changed", (string?)info["message"]);
        Assert.Empty(host.Generator!.Batch!.Engine.Loras);

        await Inputs(s, "stopped");
        Assert.Equal(HttpStatusCode.Created, (await StartHotRun(s, "stopped", endless)).Code);
        await RunIs(s, "stopped", i => (int?)i["step"] > 0);
        Assert.Empty(await s.Registry.ReleaseIdleAsync(DateTime.UtcNow.AddYears(1)));
        (_, info) = await Send(s, HttpMethod.Post, "/amql/adapter-runs/stopped/stop");
        Assert.Equal("stopped", (string?)info["state"]);
        Assert.False(host.HotTrains);
        Assert.Empty(host.Generator!.Batch!.Engine.Loras);

        // Stopped while a request is open: it was waiting for it, and its last turn still frees its LoRA.
        await Inputs(s, "waiting");
        Assert.Equal(HttpStatusCode.Created, (await StartHotRun(s, "waiting", endless)).Code);
        await RunIs(s, "waiting", i => (int?)i["step"] > 0);
        using (var request = Amql.Inference.Scheduling.GpuGovernor.Shared.Open(Amql.Inference.Scheduling.GpuWork.Interactive, 10))
        {
            await Task.Delay(500);   // a turn under way when it opened ends
            var (_, held) = await Send(s, HttpMethod.Get, "/amql/adapter-runs/waiting");
            await Task.Delay(500);
            var (_, later) = await Send(s, HttpMethod.Get, "/amql/adapter-runs/waiting");
            Assert.Equal((int?)held["step"], (int?)later["step"]);   // no step while the request is open
            (_, info) = await Send(s, HttpMethod.Post, "/amql/adapter-runs/waiting/stop");
            Assert.Equal("stopped", (string?)info["state"]);
            Assert.False(host.HotTrains);
            Assert.Empty(host.Generator!.Batch!.Engine.Loras);
        }

        await Inputs(s, "unloaded");
        Assert.Equal(HttpStatusCode.Created, (await StartHotRun(s, "unloaded", endless)).Code);
        await RunIs(s, "unloaded", i => (int?)i["step"] > 0);
        await s.Registry.UnloadAsync(s.Registry.Find("on")!, ifIdle: false, CancellationToken.None);
        Assert.True(host.Disposed);
        Assert.True(Ended(await RunIs(s, "unloaded", _ => true)));
    }
}
