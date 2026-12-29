using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Server;
using Amql.Vindex3;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

/// <summary>The "loop" field of a request (LoopRequest.cs): one served model answers requests with and without it, in any
/// order and beside each other, and a conversation's state is only reused by a request of the same passes. Skips without CUDA.</summary>
[Collection("gpu")]
public class LoopAdapterServerTests
{
    /// <summary>An adapter for a model of any one-stream residual: random, with every gate well open.</summary>
    private static LoopAdapter Random(ComponentOpPlan plan, int start, int end)
    {
        var rng = new Random(5);
        float[] R(long n, double scale, double at = 0) => Enumerable.Range(0, (int)n).Select(_ => (float)(at + scale * (rng.NextDouble() * 2 - 1))).ToArray();
        int w = plan.HiddenSize, rank = 4, slots = 7;
        LoopGate Gate() => new(R(w, 0.8), R(slots * (long)w, 0.4), R(slots * (long)w, 0.4));
        return new LoopAdapter
        {
            Name = "loop", Start = start, End = end, Streams = 1, Hidden = w, Eps = 1e-6f, DefaultPasses = 3, TrainedPasses = 3, Slots = slots,
            PreviousNorm = R(w, 0.2, 1), AnchorNorm = R(w, 0.2, 1), Entry = new LoopLowRank(R(2L * w * rank, 0.1), R((long)w * rank, 0.5), rank, 2 * w),
            Carry = Gate(), Inject = Gate(),
            Mixers = new Dictionary<int, LoopMixer> { [end - 1] = new(R(w, 0.2, 1), new LoopLowRank(R((long)w * rank, 0.1), R((long)w * rank, 0.5), rank, w), Gate(), Gate()) },
        };
    }

    [Fact]
    public async Task Requests_Choose_Their_Passes()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled || !TextGenerator.BatchingEnabled)
        {
            return;
        }
        using var model = new ServerClusterTests.ChatModel();
        int layers;
        await using (var registry = new ModelRegistry(new LocalModelLoader(warm: false), new TpClusterBackend(), new ClusterKeyRing()))
        await using (var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 16)))
        {
            using var client = await Start(app, model.Lm);
            // Nothing attached: refused by name, and "off" is no error.
            var (status, text) = await Post(client, "Hello", JsonValue.Create(3));
            Assert.True(status == HttpStatusCode.BadRequest && text.Contains("no loop adapter to run: none is attached"), text);
            Alone = (await Chat(client, "Tell me a story", JsonValue.Create(false))).Text;
            await app.StopAsync();
        }
        using (var container = Vindex3Container.Open(model.Lm))
        using (var store = container.CreateOperandStore())
        {
            var plan = Planner.Plan(container, "target", store);
            layers = plan.Layers.Count;
            var adapter = Random(plan, Math.Max(0, layers - 2), layers - (layers > 2 ? 1 : 0));
            Assert.Null(adapter.Refusal(plan));
            adapter.Save(Path.Combine(LoopAdapter.FolderOf(model.Lm), "loop"));
        }
        try
        {
            // What each count says on a server that has run nothing else.
            var fresh = new Dictionary<int, string>();
            foreach (int passes in new[] { 1, 2, 3, 5 })
            {
                await using var registry = new ModelRegistry(new LocalModelLoader(warm: false), new TpClusterBackend(), new ClusterKeyRing());
                await using var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 16));
                using var client = await Start(app, model.Lm);
                fresh[passes] = (await Chat(client, "Tell me a story", passes == 1 ? null : JsonValue.Create(passes))).Text;
                await app.StopAsync();
            }
            Assert.Equal(Alone, fresh[1]);
            Assert.NotEqual(fresh[1], fresh[3]);

            await using var one = new ModelRegistry(new LocalModelLoader(warm: false), new TpClusterBackend(), new ClusterKeyRing());
            await using var served = ServerApp.Build(one, new ServerSettings(DefaultMaxTokens: 16));
            using var http = await Start(served, model.Lm);
            var orders = new (JsonNode? Field, int Passes)[]
            {
                (null, 1), (JsonValue.Create(3), 3), (JsonValue.Create(false), 1), (JsonNode.Parse("""{"adapter": "loop", "passes": 2}"""), 2),
                (JsonValue.Create(5), 5), (JsonValue.Create(true), 3), (JsonValue.Create(1), 1),
            };
            var seen = new HashSet<int>();
            foreach (var (field, passes) in orders)
            {
                var (text, cached) = await Chat(http, "Tell me a story", field?.DeepClone());
                Assert.Equal(fresh[passes], text);
                // The same prompt again: read on from what the same count kept, never from another's.
                Assert.True(seen.Add(passes) ? cached == 0 : cached > 0, $"{passes} passes reused {cached} tokens; run before: {string.Join(", ", seen)}");
            }
            // Beside each other.
            var together = await Task.WhenAll(orders.Select(o => Chat(http, "Tell me a story", o.Field?.DeepClone())));
            for (int i = 0; i < orders.Length; i++)
            {
                Assert.Equal(fresh[orders[i].Passes], together[i].Text);
            }
            foreach (var (field, says) in new[] { ("17", "at most 16"), ("-1", "-1 passes"), ("\"3\"", "'loop' must be"),
                         ("""{"adapter": "other"}""", "not 'other'"), ("""{"times": 3}""", "loop.times") })
            {
                var (status, text) = await Post(http, "Hello", JsonNode.Parse(field));
                Assert.True(status == HttpStatusCode.BadRequest && JsonNode.Parse(text)!["error"]!["message"]!.GetValue<string>().Contains(says), text);
            }
            await served.StopAsync();
        }
        finally
        {
            Directory.Delete(LoopAdapter.FolderOf(model.Lm), true);
        }
    }

    private string Alone = "";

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
        Assert.True((await client.PutAsync("/v1/models/m", put)).IsSuccessStatusCode);
        return client;
    }

    private static async Task<(HttpStatusCode Status, string Text)> Post(HttpClient client, string prompt, JsonNode? loop)
    {
        var body = new JsonObject
        {
            ["model"] = "m", ["max_tokens"] = 16, ["temperature"] = 0,
            ["messages"] = new JsonArray(new JsonObject { ["role"] = "system", ["content"] = string.Join(" ", Enumerable.Range(0, 80).Select(i => $"rule {i} holds.")) },
                new JsonObject { ["role"] = "user", ["content"] = prompt }),
        };
        if (loop is not null)
        {
            body["loop"] = loop;
        }
        using var content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json");
        using var response = await client.PostAsync("/v1/chat/completions", content);
        return (response.StatusCode, await response.Content.ReadAsStringAsync());
    }

    private static async Task<(string Text, int Cached)> Chat(HttpClient client, string prompt, JsonNode? loop)
    {
        var (status, text) = await Post(client, prompt, loop);
        Assert.True(status == HttpStatusCode.OK, text);
        var reply = JsonNode.Parse(text)!;
        return (reply["choices"]![0]!["message"]!["content"]!.GetValue<string>(),
            reply["usage"]!["prompt_tokens_details"]?["cached_tokens"]?.GetValue<int>() ?? 0);
    }
}
