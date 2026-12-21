using System.Text.Json.Nodes;
using Amql.Gui.Services;
using Amql.Inference;
using Amql.MicroModel.Hosting;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// AMQL Studio and micromodels (docs/micromodels.md): the New micromodel form, recognising a micromodel's container
/// in the model lists, the live view's numbers, and Studio's client against an in-process amql-server with a model
/// store: create, list with the micro marker (models and store), read, snapshot, promote, roll back, try, delete.
/// </summary>
public sealed class StudioMicroModelTests : IDisposable
{
    private readonly TempDir _work = new();

    public void Dispose() => _work.Dispose();

    private static MicroModelForm Form() => new()
    {
        Key = "game.npc.dodge", Features = "dx, dy speed", Outputs = "left,right", Kind = "scores", Hidden = "16, 8", Device = "cpu",
        LearningRate = "0.01", BatchSize = "8", ReplayCapacity = "512", StepsPerTick = "2", Seed = "4",
    };

    [Fact]
    public void The_Form_Builds_The_Create_Body_And_Refuses_What_The_Server_Would()
    {
        var spec = Form().Build(out var error);
        Assert.Null(error);
        Assert.Equal("game.npc.dodge", spec!["key"]!.GetValue<string>());
        Assert.Equal(["dx", "dy", "speed"], spec["features"]!.AsArray().Select(f => f!.GetValue<string>()));
        Assert.Equal(["left", "right"], spec["outputs"]!.AsArray().Select(f => f!.GetValue<string>()));
        Assert.Equal([16, 8], spec["hidden"]!.AsArray().Select(f => f!.GetValue<int>()));
        Assert.Equal(512, spec["learning"]!["replay_capacity"]!.GetValue<int>());
        Assert.Equal(MicroModelSpec.Parse(spec).Schema.Hash, MicroModelSpec.Parse(spec).Schema.Hash);

        foreach (var (bad, says) in new (Action<MicroModelForm> Change, string Says)[]
        {
            (f => f.Key = "", "key"),
            (f => f.Key = "con", "key"),
            (f => f.Features = "", "feature"),
            (f => f.Features = "a, a", "a"),
            (f => f.Hidden = "16, x", "width"),
            (f => f.LearningRate = "fast", "learning rate"),
            (f => f.BatchSize = "0", "batch"),
            (f => { f.Kind = "binary_gate"; f.Outputs = "p, q"; }, "binary"),
        })
        {
            var f = Form();
            bad(f);
            Assert.Null(f.Build(out var why));
            Assert.Contains(says, why, StringComparison.OrdinalIgnoreCase);
        }
    }

    [Fact]
    public void A_Micromodel_Container_Is_Recognised_And_Others_Are_Not()
    {
        string dir = Path.Combine(_work.Path, "game.npc.dodge");
        MicroModelContainer.Create(dir, MicroModelSpec.Parse(Form().Build(out _)!));
        Assert.Equal("3 → 2, scores", MicroModelView.ShapeOf(dir));
        string other = Path.Combine(_work.Path, "lm");
        Directory.CreateDirectory(other);
        File.WriteAllText(Path.Combine(other, "index.json"), """{"format": "vindex3", "kind": "model"}""");
        Assert.Null(MicroModelView.ShapeOf(other));
        Assert.Null(MicroModelView.ShapeOf(Path.Combine(_work.Path, "missing")));
    }

    private static JsonObject Describe(long ticks, long observed, long predictions, int? promoted = 1) => JsonNode.Parse($$"""
        {"key": "m", "features": ["dx", "dy"], "outputs": ["vx", "vy"], "kind": "continuous", "schema_hash": "0123456789abcdef",
         "live": {"device": "gpu", "widths": [2, 8, 2], "ticks": {{ticks}}, "observed": {{observed}}, "buffered": 64, "steps": 30,
                  "predictions": {{predictions}}, "loss": 0.0125, "error_ema": 0.02, "growths": 1,
                  "latency_us": {"p50": 41.5, "p99": 180.25, "samples": 100}, "last_error": null},
         "versions": [{"version": 1, "sha256": "aabbccddeeff00112233", "created": "2026-12-21T10:00:00Z", "steps": 20, "widths": [2, 8, 2]},
                      {"version": 2, "sha256": "ffeeddccbbaa99887766", "created": "2026-12-21T11:00:00Z", "steps": 30, "widths": [2, 8, 2]}],
         "promoted": {{(promoted is null ? "null" : promoted.ToString())}}}
        """)!.AsObject();

    [Fact]
    public void The_Live_View_Reads_Rates_Losses_Latency_And_Versions()
    {
        var t0 = new DateTime(2026, 12, 21, 12, 0, 0, DateTimeKind.Utc);
        var first = MicroModelStatus.From("m", Describe(100, 400, 1000), null, t0);
        Assert.Null(first.TicksPerSecond);
        Assert.Contains("–", first.TicksLine);
        var second = MicroModelStatus.From("m", Describe(300, 600, 5000), first, t0.AddSeconds(2));
        Assert.Equal(100, second.TicksPerSecond);
        Assert.Equal(100, second.ObservedPerSecond);
        Assert.Equal(2000, second.PredictionsPerSecond);
        Assert.Equal("dx, dy → vx, vy · continuous · 2→8→2 on the GPU", second.ShapeLine);
        Assert.Contains("300 ticks (100/s)", second.TicksLine);
        Assert.Contains("1 growth", second.TicksLine);
        Assert.Contains("2,000/s", second.DataLine);
        Assert.Contains("loss 0.0125", second.LossLine);
        Assert.Equal("latency per call p50 41.5 µs · p99 180.3 µs", second.LatencyLine);
        Assert.Equal("2 versions, v1 promoted", second.VersionsLine);
        Assert.True(second.Versions[0].Promoted);
        Assert.False(second.Versions[1].Promoted);
        Assert.StartsWith("v1 (promoted) · ", second.Versions[0].Label);
        Assert.Contains("aabbccddeeff", second.Versions[0].Label);

        // the try box
        Assert.Equal([0.5f, -1f], second.ParseFeatures("0.5, -1", out _));
        Assert.Null(second.ParseFeatures("0.5", out var e1));
        Assert.Contains("2 values", e1);
        Assert.Null(second.ParseFeatures("0.5, x", out var e2));
        Assert.Contains("'x'", e2);
        Assert.Equal("vx 0.25 · vy -0.5", second.OutputsLine([0.25f, -0.5f]));

        var none = MicroModelStatus.From("m", Describe(0, 0, 0, promoted: null), null, t0);
        Assert.Equal("2 versions, none promoted", none.VersionsLine);
        var empty = MicroModelStatus.From("m", new JsonObject { ["live"] = new JsonObject() }, null, t0);
        Assert.Equal("latency: no calls yet", empty.LatencyLine);
        Assert.StartsWith("no versions yet", empty.VersionsLine);
    }

    [Fact]
    public async Task Studio_Creates_Lists_Watches_And_Manages_A_Micromodel_On_A_Server()
    {
        string store = Path.Combine(_work.Path, "store");
        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 2) { ModelStore = store });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        try
        {
            string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
            var client = new ServerClient(url, "");
            var form = Form();
            form.Features = "dx, dy";
            form.Outputs = "vx, vy";
            form.Kind = "continuous";
            var spec = form.Build(out _)!;
            var created = await client.CreateMicroModelAsync(spec);
            Assert.True(created.Ok, created.Error);
            var again = await client.CreateMicroModelAsync(spec);
            Assert.False(again.Ok);
            Assert.Equal(409, again.Status);

            // the lists Studio shows: the model with the micro marker, the store's container likewise
            var models = await client.GetRemoteModelsAsync();
            var m = Assert.Single(models.Value!);
            Assert.True(m.IsMicromodel);
            Assert.False(m.IsChat);
            var listing = await client.GetStoreAsync();
            var c = Assert.Single(listing.Value!.Containers);
            Assert.True(c.IsMicromodel);
            Assert.Equal(["game.npc.dodge"], c.Models);

            // the live view, after some learning over the server's own route
            var d0 = await client.GetMicroModelAsync("game.npc.dodge");
            Assert.True(d0.Ok, d0.Error);
            var s0 = MicroModelStatus.From("game.npc.dodge", d0.Value!, null, DateTime.UtcNow);
            using (var http = new HttpClient())
            {
                for (int i = 0; i < 5; i++)
                {
                    var r = await http.PostAsync(url.TrimEnd('/') + "/amql/micromodels/game.npc.dodge/observe", new StringContent(
                        $$"""{"features": [[0.1, 0.2], [0.3, -0.4]], "targets": [[0.05, 0.1], [0.15, -0.2]], "schema_hash": "{{s0.SchemaHash}}"}""",
                        System.Text.Encoding.UTF8, "application/json"));
                    Assert.True(r.IsSuccessStatusCode);
                }
            }
            var s1 = MicroModelStatus.From("game.npc.dodge", (await client.GetMicroModelAsync("game.npc.dodge")).Value!, s0, DateTime.UtcNow.AddMilliseconds(1));
            Assert.Equal(10, s1.Observed);
            Assert.True(s1.Ticks >= 5);
            Assert.True(s1.TicksPerSecond > 0);
            Assert.NotNull(s1.LatencyP50Us);
            Assert.Equal("cpu", s1.Device);

            // versions: snapshot, snapshot and promote, roll back, try each
            Assert.Equal(1, (await client.SnapshotMicroModelAsync("game.npc.dodge", promote: false)).Value);
            Assert.Equal(2, (await client.SnapshotMicroModelAsync("game.npc.dodge", promote: true)).Value);
            Assert.True((await client.PromoteMicroModelAsync("game.npc.dodge", 1)).Ok);
            Assert.False((await client.PromoteMicroModelAsync("game.npc.dodge", 9)).Ok);
            Assert.True((await client.RollbackMicroModelAsync("game.npc.dodge", 1)).Ok);
            Assert.True((await client.CheckpointMicroModelAsync("game.npc.dodge")).Ok);
            var s2 = MicroModelStatus.From("game.npc.dodge", (await client.GetMicroModelAsync("game.npc.dodge")).Value!, s1, DateTime.UtcNow.AddSeconds(1));
            Assert.Equal(1, s2.Promoted);
            Assert.Equal(2, s2.Versions.Count);
            var v1 = await client.PredictMicroModelAsync("game.npc.dodge", [0.2f, 0.1f], "1", s2.SchemaHash);
            var live = await client.PredictMicroModelAsync("game.npc.dodge", [0.2f, 0.1f], "live", s2.SchemaHash);
            var promoted = await client.PredictMicroModelAsync("game.npc.dodge", [0.2f, 0.1f], "promoted", s2.SchemaHash);
            Assert.True(v1.Ok, v1.Error);
            Assert.Equal(2, v1.Value!.Length);
            Assert.Equal(v1.Value, live.Value);       // rolled back to v1
            Assert.Equal(v1.Value, promoted.Value);   // v1 promoted
            var wrong = await client.PredictMicroModelAsync("game.npc.dodge", [0.2f, 0.1f], "live", "ffffffffffffffff");
            Assert.False(wrong.Ok);

            Assert.True((await client.DeleteMicroModelAsync("game.npc.dodge")).Ok);
            Assert.Empty((await client.GetRemoteModelsAsync()).Value!);
            Assert.False(Directory.Exists(Path.Combine(store, "game.npc.dodge")));
            Assert.False((await client.GetMicroModelAsync("game.npc.dodge")).Ok);
        }
        finally
        {
            await app.StopAsync();
            await app.DisposeAsync();
            await registry.DisposeAsync();
        }
    }
}
