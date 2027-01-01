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

/// <summary>Expert limits (docs/expert-limits.md): what a count and a coverage do to a layer's picks, sequences with different ones
/// in a batch, and a served model's requests. The device tests skip without CUDA.</summary>
[Collection("gpu")]
public sealed class ExpertLimitTests
{
    private static void OnQwen4(Action<GpuEngine, int[], RoutedFfnOp> body, bool fourBit)
    {
        const string fixture = "qwen4_exp-gdn-tiny";
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        using var dir = new TempDir();
        string at = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", fixture), at, "qwen4-tiny",
            new() { IncludeVision = false, IncludeMtp = false });
        if (fourBit)
        {
            string quantised = Path.Combine(dir.Path, "q");
            QuantiseContainer.Transform(at, quantised, new QuantiseOptions(Fp4Format.Nvfp4) { Rounding = Fp4Rounding.Nearest });
            at = quantised;
        }
        using var container = Vindex3Container.Open(at);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var session = new DecodeSession(plan, store);
        var engine = session.DeviceEngine();
        Assert.True(engine is not null, session.GpuRefusal);
        Assert.Null(engine!.ExpertLimitRefusal);
        body(engine, ArchZooTests.Golden(fixture).Ids.ToArray(), plan.Layers.Select(l => l.Ffn?.Routed).OfType<RoutedFfnOp>().First());
    }

    // The logits of reading four tokens then the rest one at a time, and what each run of rows picked.
    private static (List<float[]> Logits, List<RoutedRows> Routed) Steps(GpuEngine engine, int[] ids, ExpertLimit? limit, bool tap = false)
    {
        var seq = engine.NewSequence();
        engine.SetExpertLimit(seq, limit);
        var routed = new List<RoutedRows>();
        engine.RoutingTap = tap ? routed.Add : null;
        var rows = new List<float[]> { engine.Prefill(seq, ids.AsSpan(0, 4)).ToArray() };
        foreach (int id in ids[4..])
        {
            engine.StepInPlace([seq], [id]);
            rows.Add(engine.HostLogits(0).ToArray());
        }
        engine.RoutingTap = null;
        engine.Release(seq);
        return (rows, routed);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void A_count_picks_that_many_and_the_models_own_changes_nothing(bool fourBit) => OnQwen4((engine, ids, op) =>
    {
        var own = Steps(engine, ids, null, tap: true);
        Assert.Equal(own.Logits, Steps(engine, ids, new ExpertLimit(op.TopK)).Logits);   // bit for bit
        Assert.Equal(own.Logits, Steps(engine, ids, new ExpertLimit(0, 1)).Logits);
        Assert.True(op.TopK < op.NumExperts, "the fixture leaves nothing to ask for");

        foreach (int count in new[] { 1, op.TopK + 1, op.NumExperts, op.NumExperts + 100, ExpertLimit.All })
        {
            int want = count == ExpertLimit.All ? op.NumExperts : Math.Min(count, op.NumExperts);
            var ran = Steps(engine, ids, new ExpertLimit(count), tap: true);
            Assert.All(ran.Routed, r => Assert.Equal(want, r.TopK));
            foreach (var r in ran.Routed)
            {
                for (int row = 0; row < r.Rows; row++)
                {
                    var picks = r.Experts[(row * want)..((row + 1) * want)];
                    Assert.Equal(want, picks.Distinct().Count());
                    Assert.Equal(1, r.Weights[(row * want)..((row + 1) * want)].Sum(), 3);
                }
            }
            if (want != op.TopK)
            {
                Assert.NotEqual(own.Logits, ran.Logits);
            }
            Assert.Equal(ran.Logits, Steps(engine, ids, new ExpertLimit(count)).Logits);   // as captured, without the tap
        }
        Assert.Equal(own.Logits, Steps(engine, ids, null).Logits);

        // A verify of several rows routes with the limit too, and can be tapped.
        var seq = engine.NewSequence();
        engine.SetExpertLimit(seq, new ExpertLimit(1));
        engine.Prefill(seq, ids.AsSpan(0, 4));
        var seen = new List<RoutedRows>();
        engine.RoutingTap = seen.Add;
        engine.Verify(seq, ids.AsSpan(4, 2));
        engine.RoutingTap = null;
        Assert.NotEmpty(seen);
        Assert.All(seen, r => Assert.Equal((2, 1), (r.Rows, r.TopK)));
        engine.Accept(seq, 2);
        engine.Release(seq);
    }, fourBit);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void A_coverage_keeps_the_strongest_that_hold_it(bool fourBit) => OnQwen4((engine, ids, op) =>
    {
        // Every expert, so that there is a tail to leave out. The first layer reads the same input whatever the limit.
        var all = Steps(engine, ids, new ExpertLimit(ExpertLimit.All), tap: true).Routed;
        const float cover = 0.6f;
        var some = Steps(engine, ids, new ExpertLimit(ExpertLimit.All, cover), tap: true).Routed;
        int first = all.Min(r => r.Layer), k = op.NumExperts, left = 0;
        foreach (var (a, s) in all.Where(r => r.Layer == first).Zip(some.Where(r => r.Layer == first)))
        {
            for (int row = 0; row < (a == all.First(r => r.Layer == first) ? a.Rows : 0); row++)
            {
                var weights = a.Weights[(row * k)..((row + 1) * k)];
                float have = 0;
                int keep = 0;
                while (keep < k && have < cover * weights.Sum() - 1e-5f)
                {
                    have += weights[keep++];
                }
                var kept = s.Experts[(row * k)..((row + 1) * k)];
                Assert.Equal(a.Experts[(row * k)..(row * k + keep)], kept[..keep]);
                Assert.All(kept[keep..], e => Assert.Equal(-1, e));
                Assert.All(s.Weights[(row * k + keep)..((row + 1) * k)], w => Assert.Equal(0, w));
                Assert.Equal(1, s.Weights[(row * k)..((row + 1) * k)].Sum(), 3);
                left += k - keep;
            }
        }
        Assert.True(left > 0, "the coverage left nothing out");

        // So small a share is the strongest expert alone: the skipping path and the plain one agree.
        var one = Steps(engine, ids, new ExpertLimit(1)).Logits;
        var least = Steps(engine, ids, new ExpertLimit(op.TopK, 1e-6f)).Logits;
        Assert.True(Apart(one, least) < 1e-3, $"one expert by count and by coverage: {Apart(one, least)} apart");
    }, fourBit);

    private static double Apart(List<float[]> a, List<float[]> b) => a.Zip(b, (x, y) => x.Zip(y, (p, q) => (double)Math.Abs(p - q)).Max()).Max();

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Sequences_with_different_limits_share_a_batch_each_with_its_own(bool fourBit) => OnQwen4((engine, ids, op) =>
    {
        ExpertLimit?[] limits = [null, new(1), new(ExpertLimit.All), new(1), new(ExpertLimit.All, 0.5f), null];
        var alone = limits.Select(l => Steps(engine, ids, l).Logits).ToArray();
        var seqs = limits.Select(l =>
        {
            var seq = engine.NewSequence();
            engine.SetExpertLimit(seq, l);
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
        var copy = engine.Fork(seqs[1]);
        Assert.Equal(new ExpertLimit(1), GpuEngine.ExpertLimitOf(copy));   // a copy of its state runs what computed it
        engine.Release(copy);
        foreach (var seq in seqs)
        {
            engine.Release(seq);
        }
    }, fourBit);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void A_long_prompt_with_every_expert_reads_as_its_tokens_one_at_a_time(bool fourBit) => OnQwen4((engine, ids, op) =>
    {
        // Long enough for the prompt kernels, and for more than one piece of rows.
        var prompt = Enumerable.Range(0, 1100).Select(i => ids[i % ids.Length]).ToArray();
        foreach (var limit in new ExpertLimit[] { new(ExpertLimit.All), new(1), new(ExpertLimit.All, 0.7f) })
        {
            var whole = engine.NewSequence();
            engine.SetExpertLimit(whole, limit);
            var read = engine.Prefill(whole, prompt).ToArray();
            var stepped = engine.NewSequence();
            engine.SetExpertLimit(stepped, limit);
            engine.Prefill(stepped, prompt.AsSpan(0, 1));
            foreach (int id in prompt[1..])
            {
                engine.StepInPlace([stepped], [id]);
            }
            double off = engine.HostLogits(0).ToArray().Zip(read, (x, y) => Math.Abs(x - y)).Max();
            Assert.True(off < 0.1, $"{limit}: {off} between the prompt read whole and token by token");
            engine.Release(whole);
            engine.Release(stepped);
        }
    }, fourBit);

    [Fact]
    public void Options_are_read_and_wrong_ones_refused()
    {
        ExpertLimit? limit = null;
        Assert.Null(ExpertLimit.SetOption("--expert-count", "-1", ref limit));
        Assert.Null(ExpertLimit.SetOption("--expert-coverage", "0.9", ref limit));
        Assert.Equal(new ExpertLimit(-1, 0.9f), limit);
        foreach (var (name, value) in new[] { ("--expert-count", "-2"), ("--expert-count", "some"), ("--expert-coverage", "1.5"), ("--expert-coverage", "NaN"), ("--expert-coverage", null) })
        {
            Assert.NotNull(ExpertLimit.SetOption(name, value, ref limit));
        }
        Assert.Equal(new ExpertLimit(-1, 0.9f), limit);
        Assert.Equal([8, 2, 256, 256], new[] { 0, 2, 999, -1 }.Select(n => new ExpertLimit(n).Picks(8, 256)));
    }

    [Fact]
    public async Task Requests_choose_their_limit_and_reuse_only_their_own()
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
        MoeIfy.Transform(model.Lm, moe, clusterTokens: some[..32], evalTokens: some[32..], experts: 4, topK: 2);
        await using var registry = new ModelRegistry(new LocalModelLoader(warm: false), new TpClusterBackend(), new ClusterKeyRing());
        await using var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 16));
        using var http = await Start(app, moe);

        var own = await Chat(http, null);
        Assert.Null(own.Header);
        Assert.Equal((own.Text, (string?)null), Said(await Chat(http, new JsonObject { ["expert_count"] = 2 })));   // the model's own count
        var one = await Chat(http, new JsonObject { ["expert_count"] = 1 });
        Assert.Equal(("count=1", 0), (one.Header, one.Cached));   // what the model's own count read is not taken for it
        var again = await Chat(http, new JsonObject { ["expert_count"] = 1 });
        Assert.Equal(one.Text, again.Text);
        Assert.True(again.Cached > 0);
        var all = await Chat(http, new JsonObject { ["expert_count"] = -1, ["expert_coverage"] = 0.9 });
        Assert.Equal("count=all; coverage=0.9", all.Header);
        var together = await Task.WhenAll(Chat(http, new JsonObject { ["expert_count"] = 1 }), Chat(http, null), Chat(http, new JsonObject { ["expert_count"] = -1, ["expert_coverage"] = 0.9 }));
        Assert.Equal([one.Text, own.Text, all.Text], together.Select(t => t.Text));

        foreach (var (field, value) in new (string, JsonNode)[] { ("expert_count", -2), ("expert_count", "all"), ("expert_count", 1.5), ("expert_coverage", 2), ("expert_coverage", "most") })
        {
            using var bad = await Ask(http, "/v1/chat/completions", new JsonObject { [field] = value.DeepClone() });
            Assert.Equal(HttpStatusCode.BadRequest, bad.StatusCode);
            Assert.Contains("amql." + field, await bad.Content.ReadAsStringAsync());
        }

        // The Responses API too.
        using var response = await Ask(http, "/v1/responses", new JsonObject { ["expert_count"] = 1 });
        Assert.True(response.IsSuccessStatusCode, await response.Content.ReadAsStringAsync());
        Assert.Equal("count=1", response.Headers.GetValues("X-Amql-Expert-Limit").Single());

        // The server's own, for requests that do not say; 0 is the model's count again.
        ExpertLimitRequest.Default = new ExpertLimit(1);
        try
        {
            var byDefault = await Chat(http, null);
            Assert.Equal((one.Text, "count=1"), Said(byDefault));
            Assert.Equal((own.Text, (string?)null), Said(await Chat(http, new JsonObject { ["expert_count"] = 0 })));
        }
        finally
        {
            ExpertLimitRequest.Default = null;
        }
        await app.StopAsync();
    }

    [Fact]
    public async Task A_model_without_experts_refuses_a_request_and_passes_over_a_flag()
    {
        using var model = new ServerClusterTests.ChatModel();
        await using var registry = new ModelRegistry(new LocalModelLoader(warm: false), new TpClusterBackend(), new ClusterKeyRing());
        await using var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 4));
        using var http = await Start(app, model.Lm);
        using var refused = await Ask(http, "/v1/chat/completions", new JsonObject { ["expert_count"] = 1 });
        Assert.Equal(HttpStatusCode.BadRequest, refused.StatusCode);
        Assert.Contains("expert_limit_unavailable", await refused.Content.ReadAsStringAsync());
        ExpertLimitRequest.Default = new ExpertLimit(1);
        try
        {
            Assert.Null((await Chat(http, null)).Header);
        }
        finally
        {
            ExpertLimitRequest.Default = null;
        }
        await app.StopAsync();
    }

    private static (string, string?) Said((string Text, int Cached, string? Header) reply) => (reply.Text, reply.Header);

    private static Task<HttpResponseMessage> Ask(HttpClient client, string route, JsonObject? amql)
    {
        string system = string.Join(" ", Enumerable.Range(0, 80).Select(i => $"rule {i} holds."));
        JsonArray Turns() => new(new JsonObject { ["role"] = "system", ["content"] = system }, new JsonObject { ["role"] = "user", ["content"] = "Tell me a story" });
        var body = route.EndsWith("responses", StringComparison.Ordinal)
            ? new JsonObject { ["model"] = "m", ["max_output_tokens"] = 16, ["temperature"] = 0, ["store"] = false, ["input"] = Turns() }
            : new JsonObject { ["model"] = "m", ["max_tokens"] = 16, ["temperature"] = 0, ["messages"] = Turns() };
        if (amql is not null)
        {
            body["amql"] = amql;
        }
        return client.PostAsync(route, new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json"));
    }

    private static async Task<(string Text, int Cached, string? Header)> Chat(HttpClient client, JsonObject? amql)
    {
        using var response = await Ask(client, "/v1/chat/completions", amql);
        string text = await response.Content.ReadAsStringAsync();
        Assert.True(response.StatusCode == HttpStatusCode.OK, text);
        var reply = JsonNode.Parse(text)!;
        return (reply["choices"]![0]!["message"]!["content"]!.GetValue<string>(), reply["usage"]!["prompt_tokens_details"]?["cached_tokens"]?.GetValue<int>() ?? 0,
            response.Headers.TryGetValues("X-Amql-Expert-Limit", out var said) ? said.Single() : null);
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
}
