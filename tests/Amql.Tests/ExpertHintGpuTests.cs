using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Server;
using Amql.Vindex3;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>Expert hints on the device (docs/expert-hints.md): what the router does with one, each sequence with its own, and a
/// served model's requests. Skips without CUDA.</summary>
[Collection("gpu")]
public sealed class ExpertHintGpuTests
{
    private static void OnQwen4(Action<GpuEngine, int[], IReadOnlyList<int>> body)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        using var dir = new TempDir();
        string at = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", "qwen4_exp-gdn-tiny"), at, "qwen4-tiny",
            new() { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(at);
        using var store = container.CreateOperandStore();
        using var session = new DecodeSession(Planner.Plan(container, "target", store), store);
        var engine = session.DeviceEngine();
        Assert.True(engine is not null, session.GpuRefusal);
        Assert.Null(engine!.ExpertHintRefusal);
        body(engine, ArchZooTests.Golden("qwen4_exp-gdn-tiny").Ids.ToArray(), engine.RoutedExperts);
    }

    private static float[]?[] Bias(IReadOnlyList<int> routed, Func<int, int, float> value) =>
        routed.Select((n, l) => n == 0 ? null : Enumerable.Range(0, n).Select(e => value(l, e)).ToArray()).ToArray();

    // The logits of reading four tokens then the rest one at a time.
    private static List<float[]> Steps(GpuEngine engine, int[] ids, DeviceExpertHint? hint)
    {
        var seq = engine.NewSequence();
        engine.SetExpertHint(seq, hint);
        var rows = new List<float[]> { engine.Prefill(seq, ids.AsSpan(0, 4)).ToArray() };
        foreach (int id in ids[4..])
        {
            engine.StepInPlace([seq], [id]);
            rows.Add(engine.HostLogits(0).ToArray());
        }
        engine.Release(seq);
        return rows;
    }

    [Fact]
    public void A_hint_moves_the_choice_and_one_of_nothing_moves_nothing() => OnQwen4((engine, ids, routed) =>
    {
        var alone = Steps(engine, ids, null);
        var nothing = engine.LoadExpertHint(Bias(routed, (_, _) => 0));
        Assert.Equal(alone, Steps(engine, ids, nothing));   // bit for bit

        // One the router cannot outweigh: every row of every layer picks the last expert.
        var last = engine.LoadExpertHint(Bias(routed, (l, e) => e == routed[l] - 1 ? 60 : 0));
        int seen = 0;
        engine.RoutingTap = r =>
        {
            for (int row = 0; row < r.Rows; row++, seen++)
            {
                Assert.Contains(routed[r.Layer] - 1, r.Experts[(row * r.TopK)..((row + 1) * r.TopK)]);
                Assert.Equal(1, r.Weights[(row * r.TopK)..((row + 1) * r.TopK)].Sum(), 3);   // chosen by the hint, weighed by the router
            }
        };
        var seq = engine.NewSequence();
        engine.SetExpertHint(seq, last);
        engine.Prefill(seq, ids);
        engine.RoutingTap = null;
        Assert.Equal(ids.Length * routed.Count(n => n > 0), seen);
        Assert.Throws<InvalidOperationException>(() => engine.FreeExpertHint(last));   // still run
        engine.Release(seq);

        Assert.NotEqual(alone, Steps(engine, ids, last));
        Assert.Equal(alone, Steps(engine, ids, null));
        engine.FreeExpertHint(last);
        engine.FreeExpertHint(nothing);
        Assert.Throws<ArgumentException>(() => engine.LoadExpertHint(new float[]?[routed.Count]));
    });

    [Fact]
    public void Sequences_with_different_hints_share_a_batch_each_with_its_own() => OnQwen4((engine, ids, routed) =>
    {
        var a = engine.LoadExpertHint(Bias(routed, (l, e) => e == 0 ? 60 : 0));
        var b = engine.LoadExpertHint(Bias(routed, (l, e) => e == routed[l] - 1 ? 60 : 0), weighs: true);
        DeviceExpertHint?[] hints = [null, a, b, a, null];
        var alone = hints.Select(h => Steps(engine, ids, h)).ToArray();
        var seqs = hints.Select(h =>
        {
            var seq = engine.NewSequence();
            engine.SetExpertHint(seq, h);
            engine.Prefill(seq, ids.AsSpan(0, 4));
            return seq;
        }).ToArray();
        for (int t = 4; t < ids.Length; t++)
        {
            engine.StepInPlace(seqs, Enumerable.Repeat(ids[t], seqs.Length).ToArray());
            for (int s = 0; s < seqs.Length; s++)
            {
                double off = engine.HostLogits(s).ToArray().Zip(alone[s][t - 3], (x, y) => Math.Abs(x - y)).Max();
                Assert.True(off < 0.05, $"sequence {s}, token {t}: {off} from its reply alone");
            }
        }
        foreach (var seq in seqs)
        {
            engine.Release(seq);
        }
    });

    [Fact]
    public async Task Requests_name_what_they_need_and_share_what_is_kept()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled || !TextGenerator.BatchingEnabled)
        {
            return;
        }
        using var model = new ServerClusterTests.ChatModel();
        using var dir = new TempDir();
        string moe = Path.Combine(dir.Path, "moe");
        var some = Enumerable.Range(0, 48).Select(i => 5 + i * 7 % 300).ToArray();
        MoeIfy.Transform(model.Lm, moe, clusterTokens: some[..32], evalTokens: some[32..], experts: 4, topK: 1);
        JsonNode Maths() => new JsonObject { ["maths"] = 1 };

        string plain, followed;
        await using (var registry = new ModelRegistry(new LocalModelLoader(warm: false), new TpClusterBackend(), new ClusterKeyRing()))
        await using (var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 16)))
        {
            using var client = await Start(app, moe);
            plain = (await Chat(client, null)).Text;
            followed = (await Chat(client, null, "And then?")).Text;
            var asked = await Chat(client, Maths());   // no map: advice that changes nothing, and says so
            Assert.Equal((plain, "ignored: the model has no expert map"), (asked.Text, asked.Header));
            await app.StopAsync();
        }

        int layers, experts;
        using (var container = Vindex3Container.Open(moe))
        using (var store = container.CreateOperandStore())
        {
            var plan = Planner.Plan(container, "target", store);
            (layers, experts) = (plan.Layers.Count, 4);
        }
        // Mathematics is the first expert, history the last, beyond what the router says.
        var values = new float[2 * layers * experts];
        for (int l = 0; l < layers; l++)
        {
            values[l * experts] = 1;
            values[(layers + l) * experts + experts - 1] = 1;
        }
        new ExpertMap(layers, experts, 60, true, [new("mathematics", "subject"), new("history", "subject")], values,
            new Dictionary<string, string> { ["maths"] = "mathematics" }).Save(ExpertMap.FolderOf(moe));

        await using var one = new ModelRegistry(new LocalModelLoader(warm: false), new TpClusterBackend(), new ClusterKeyRing());
        await using var served = ServerApp.Build(one, new ServerSettings(DefaultMaxTokens: 16));
        using var http = await Start(served, moe);
        var maths = await Chat(http, Maths());
        var history = await Chat(http, new JsonArray("history"));
        Assert.Equal("maths=1", maths.Header);
        Assert.True(maths.Text != plain || history.Text != plain, $"neither hint changed '{plain}'");
        // The prompt is read once for all of them: a hint is the reply's, so what is kept is the model's alone.
        Assert.True(history.Cached > 0);
        var again = await Chat(http, null);
        Assert.True(again.Cached > 0);
        Assert.Equal(plain, again.Text);
        var both = await Task.WhenAll(Chat(http, Maths()), Chat(http, null), Chat(http, new JsonArray("history")), Chat(http, null));
        Assert.Equal([maths.Text, plain, history.Text, plain], both.Select(b => b.Text));
        // A conversation that goes on from a hinted turn reads nothing the hint was in.
        await Chat(http, Maths());
        Assert.Equal(followed, (await Chat(http, null, "And then?")).Text);
        Assert.Equal(followed, (await Chat(http, null, "And then?")).Text);
        Assert.Equal("mathematics=0.5; unknown: astrology", (await Chat(http, new JsonObject { ["mathematics"] = 0.5, ["astrology"] = 1 })).Header);

        // The Responses API too.
        using var ask = new StringContent(new JsonObject { ["model"] = "m", ["max_output_tokens"] = 16, ["input"] = "Hello", ["store"] = false,
            ["amql"] = new JsonObject { ["experts"] = Maths() } }.ToJsonString(), Encoding.UTF8, "application/json");
        using var response = await http.PostAsync("/v1/responses", ask);
        Assert.True(response.IsSuccessStatusCode, await response.Content.ReadAsStringAsync());
        Assert.Equal("maths=1", response.Headers.GetValues("X-Amql-Experts").Single());

        var listed = JsonNode.Parse(await http.GetStringAsync("/v1/models/m/experts"))!;
        Assert.True(listed["available"]!.GetValue<bool>());
        Assert.Equal(["mathematics", "history"], listed["concepts"]!.AsArray().Select(c => c!["name"]!.GetValue<string>()));
        await served.StopAsync();
    }

    private static async Task<HttpClient> Start(Microsoft.AspNetCore.Builder.WebApplication app, string path)
    {
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        var client = new HttpClient
        {
            BaseAddress = new Uri(app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First()),
            Timeout = TimeSpan.FromMinutes(2),
        };
        using var put = new StringContent($$"""{"path": {{JsonSerializer.Serialize(path)}}}""", Encoding.UTF8, "application/json");
        using var loaded = await client.PutAsync("/v1/models/m", put);
        Assert.True(loaded.IsSuccessStatusCode, await loaded.Content.ReadAsStringAsync());
        return client;
    }

    private static async Task<(string Text, int Cached, string? Header)> Chat(HttpClient client, JsonNode? experts, string? then = null)
    {
        var body = new JsonObject
        {
            ["model"] = "m", ["max_tokens"] = 16, ["temperature"] = 0,
            ["messages"] = new JsonArray(new JsonObject { ["role"] = "system", ["content"] = string.Join(" ", Enumerable.Range(0, 80).Select(i => $"rule {i} holds.")) },
                new JsonObject { ["role"] = "user", ["content"] = "Tell me a story" }),
        };
        if (then is not null)
        {
            body["messages"]!.AsArray().Add(new JsonObject { ["role"] = "assistant", ["content"] = "Once there was a rule." });
            body["messages"]!.AsArray().Add(new JsonObject { ["role"] = "user", ["content"] = then });
        }
        if (experts is not null)
        {
            body["amql"] = new JsonObject { ["experts"] = experts };
        }
        using var content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json");
        using var response = await client.PostAsync("/v1/chat/completions", content);
        string text = await response.Content.ReadAsStringAsync();
        Assert.True(response.StatusCode == HttpStatusCode.OK, text);
        var reply = JsonNode.Parse(text)!;
        return (reply["choices"]![0]!["message"]!["content"]!.GetValue<string>(), reply["usage"]!["prompt_tokens_details"]?["cached_tokens"]?.GetValue<int>() ?? 0,
            response.Headers.TryGetValues("X-Amql-Experts", out var said) ? said.Single() : null);
    }
}
