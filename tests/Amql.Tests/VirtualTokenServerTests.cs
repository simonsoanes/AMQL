using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Server;
using Amql.Vindex3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// Prompt- and prefix-tuning adapters on a served model (docs/prompt-prefix-tuning.md, "Serving"), on the CPU, where the
/// model is served one request at a time: a baked default runs for a request that picks none, "none" runs the model
/// alone, a named one runs, one added over the API is held and taken off again, and unknown names are refused.
/// </summary>
[Collection("AMQL_CLI")]
public sealed class VirtualTokenServerTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private static StringContent Json(JsonObject o) => new(o.ToJsonString(), Encoding.UTF8, "application/json");

    private static VirtualTokenAdapter Random(string name, ComponentOpPlan plan, string? model, VirtualTuning tuning, int seed)
    {
        var rng = new Random(seed);
        float R() => (float)(rng.NextDouble() * 2 - 1);
        const int tokens = 3;
        if (tuning == VirtualTuning.Prompt)
        {
            return VirtualTokenAdapter.ForPrompt(name, plan, model, Enumerable.Range(0, tokens * plan.HiddenSize).Select(_ => R() * 2).ToArray());
        }
        var layers = VirtualTokenAdapter.PrefixLayers(plan).Select(l => new VirtualPrefixLayer(l.Layer, l.KvDim,
            Enumerable.Range(0, tokens * l.KvDim).Select(_ => R() * 3).ToArray(), Enumerable.Range(0, tokens * l.KvDim).Select(_ => R() * 3).ToArray())).ToList();
        return VirtualTokenAdapter.ForPrefix(name, plan, model, tokens, layers);
    }

    [Fact]
    public async Task A_default_a_named_adapter_and_none_each_run_as_asked()
    {
        if (Environment.GetEnvironmentVariable("AMQL_GPU") != "off")
        {
            return;   // the GPU serves in batches, which refuse virtual tokens: this is the one-at-a-time path
        }
        string lm = Path.Combine(_dir.Path, "lm");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), lm, "qwen-lm-tiny");
        string prefixDir = Path.Combine(_dir.Path, "src", "lead");
        using (var c = Vindex3Container.Open(lm))
        using (var store = c.CreateOperandStore())
        {
            var plan = Planner.Plan(c, "target", store);
            string house = Path.Combine(_dir.Path, "src", "house");
            Random("house", plan, c.Index.Model, VirtualTuning.Prompt, 1).Save(house);
            VirtualTokenDefaults.Bake(house, lm, "house", plan, c.Index.Model, makeDefault: true);
            Random("lead", plan, c.Index.Model, VirtualTuning.Prefix, 2).Save(prefixDir);
        }

        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 2) { ModelStore = _dir.Path });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        try
        {
            string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
            using var http = new HttpClient { BaseAddress = new Uri(url) };
            using (var put = await http.PutAsync("/v1/models/m", Json(new JsonObject { ["path"] = lm, ["load"] = true })))
            {
                Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
            }
            async Task<(HttpStatusCode Status, string Body)> Ask(JsonObject? amql)
            {
                var body = new JsonObject
                {
                    ["model"] = "m", ["max_tokens"] = 3, ["temperature"] = 0, ["logprobs"] = true, ["top_logprobs"] = 3,
                    ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = "12+34=" }),
                };
                if (amql is not null)
                {
                    body["amql"] = amql;
                }
                using var r = await http.PostAsync("/v1/chat/completions", Json(body));
                string text = await r.Content.ReadAsStringAsync();
                if (!r.IsSuccessStatusCode)
                {
                    return (r.StatusCode, text);
                }
                var choice = JsonNode.Parse(text)!["choices"]![0]!;
                return (r.StatusCode, choice["message"]!["content"] + " " + choice["logprobs"]!.ToJsonString());
            }
            async Task<string> Reply(JsonObject? amql)
            {
                var (status, body) = await Ask(amql);
                Assert.True(status == HttpStatusCode.OK, body);
                return body;
            }

            var listed = JsonNode.Parse(await http.GetStringAsync("/v1/models/m/virtual-tokens"))!;
            Assert.True((bool)listed["available"]!, listed.ToJsonString());
            Assert.Equal("house", (string?)listed["default"]);

            string plain = await Reply(null);
            string none = await Reply(new JsonObject { ["virtual_tokens"] = "none" });
            Assert.NotEqual(plain, none);   // the default changes this prompt's logits, so the checks below mean something
            Assert.Equal(plain, await Reply(new JsonObject { ["virtual_tokens"] = "house" }));
            Assert.Equal(none, await Reply(new JsonObject { ["virtual_tokens"] = "none" }));   // nothing was left behind

            // Added over the API: held, run when named, and taken off again.
            using (var put = await http.PutAsync("/v1/models/m/virtual-tokens/lead", Json(new JsonObject { ["path"] = prefixDir })))
            {
                Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
            }
            string lead = await Reply(new JsonObject { ["virtual_tokens"] = "lead" });
            Assert.NotEqual(none, lead);
            Assert.NotEqual(plain, lead);
            Assert.Equal(lead, await Reply(new JsonObject { ["virtual_tokens"] = "lead" }));
            Assert.Equal(plain, await Reply(null));
            using (var del = await http.DeleteAsync("/v1/models/m/virtual-tokens/lead"))
            {
                Assert.True(del.IsSuccessStatusCode, await del.Content.ReadAsStringAsync());
            }
            var (status, refused) = await Ask(new JsonObject { ["virtual_tokens"] = "lead" });
            Assert.Equal(HttpStatusCode.BadRequest, status);
            Assert.Contains("adapter_not_found", refused);
            Assert.Contains("house", refused);   // the names it has
            using (var del = await http.DeleteAsync("/v1/models/m/virtual-tokens/house"))
            {
                Assert.Equal(HttpStatusCode.NotFound, del.StatusCode);   // baked: taken out with the CLI, not here
            }
            (status, refused) = await Ask(new JsonObject { ["virtual_tokens"] = 3 });
            Assert.Equal(HttpStatusCode.BadRequest, status);
        }
        finally
        {
            await app.DisposeAsync();
            await registry.DisposeAsync();
        }
    }
}
