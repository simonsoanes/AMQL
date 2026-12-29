using System.Net;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Server;

namespace Amql.Tests;

/// <summary>Adapters a request names (docs/server.md, "Adapters chosen per request"): <c>"amql": {"lora", "entail",
/// "keep_defaults"}</c>. The parsing and the refusals run on the CPU; what a reply runs, on the GPU.</summary>
public sealed partial class AdapterSwitchTests
{
    private static RequestAdapterChoice? Choice(string json)
    {
        using var doc = JsonDocument.Parse(json);
        return RequestAdapterChoice.Read(doc.RootElement);
    }

    [Fact]
    public void A_request_names_its_adapters_in_its_amql_object()
    {
        Assert.Null(Choice("""{"model":"m"}"""));
        Assert.Null(Choice("""{"amql":{"open":true}}"""));   // the object's other fields name no adapter
        Assert.Null(Choice("""{"amql":{"lora":null,"entail":null}}"""));
        Assert.Equal(("facts", false), (Choice("""{"amql":{"lora":"facts"}}""")!.Lora, Choice("""{"amql":{"lora":"facts"}}""")!.KeepDefaults));
        var both = Choice("""{"amql":{"lora":"facts","entail":["maths","maths","dates"],"keep_defaults":true}}""")!;
        Assert.Equal(["maths", "dates"], both.Entail!);
        Assert.True(both.KeepDefaults);
        Assert.Empty(Choice("""{"amql":{"entail":[]}}""")!.Entail!);   // none: no Entail adapter runs
        foreach (string bad in new[]
        {
            """{"amql":{"lora":["a","b"]}}""", """{"amql":{"lora":""}}""", """{"amql":{"lora":3}}""",
            """{"amql":{"entail":"maths"}}""", """{"amql":{"entail":[1]}}""", """{"amql":{"entail":[""]}}""",
            """{"amql":{"entail":["maths"],"keep_defaults":"yes"}}""",
        })
        {
            Assert.Equal(400, Assert.Throws<ApiException>(() => Choice(bad)).Status);
        }
    }

    [Fact]
    public async Task A_name_the_model_does_not_have_is_refused_with_the_names_it_has()
    {
        string lm = Container("qwen-lm-tiny");
        ShippedAdapters.Attach(lm, [("maths", Maths(lm))]);
        await using var s = await Start(lm, load: true, adapters: []);
        async Task<(HttpStatusCode, string)> Ask(JsonObject amql)
        {
            using var r = await s.Http.PostAsync("/v1/chat/completions", Json(new JsonObject
            {
                ["model"] = "m", ["max_tokens"] = 1, ["amql"] = amql,
                ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = "12+34=" }),
            }));
            return (r.StatusCode, await r.Content.ReadAsStringAsync());
        }
        var (status, body) = await Ask(new JsonObject { ["entail"] = new JsonArray("nothing") });
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains("adapter_not_found", body);
        Assert.Contains("maths", body);   // the names it has, the switched-off one too
        // Served one request at a time, the model runs the Entail adapters it was loaded with: naming some is refused.
        (status, body) = await Ask(new JsonObject { ["entail"] = new JsonArray("maths") });
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains("adapter_unavailable", body);
        (status, body) = await Ask(new JsonObject { ["lora"] = "nothing" });
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains("it has none", body);
        (status, body) = await Ask(new JsonObject { ["lora"] = new JsonArray("a") });
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains("amql.lora", body);
        // Asked plainly it is served as ever.
        (status, body) = await Ask(new JsonObject { ["open"] = false });
        Assert.True(status == HttpStatusCode.OK, body);
    }

    [Fact]
    public async Task Each_request_runs_the_adapters_it_names_and_one_that_names_none_runs_the_models()
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Container("qwen-lm-engine");
        // A program whose effect shows on any prompt: once a newline has been read, it says "b".
        string say = Path.Combine(_dir.Path, "src", "say");
        EntailSparseAdapter.Write("program say_b\nstate x\ntoken \"\\n\" means x = 1\nemit \"b\" when x\n", lm, say);
        ShippedAdapters.Attach(lm, [("say", say)]);
        await using var s = await Start(lm, load: true, adapters: ["say"]);
        var host = s.Registry.Find("m")!.Host!;
        var (status, put) = await s.Send(HttpMethod.Put, "/v1/models/m/adapters/facts", LoraZip(lm, 5));
        Assert.True(status == HttpStatusCode.Created, put.ToJsonString());
        Assert.Equal(HttpStatusCode.OK, (await s.Switch("facts", false)).Status);   // off: run only when named
        Assert.Empty(host.Loras);

        async Task<(string Reply, string? Header)> Ask(JsonObject? amql = null)
        {
            var body = new JsonObject
            {
                ["model"] = "m", ["max_tokens"] = 4, ["temperature"] = 0, ["logprobs"] = true, ["top_logprobs"] = 5,
                ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = "12+34=" }),
            };
            if (amql is not null)
            {
                body["amql"] = amql;
            }
            using var r = await s.Http.PostAsync("/v1/chat/completions", Json(body));
            string text = await r.Content.ReadAsStringAsync();
            Assert.True(r.IsSuccessStatusCode, text);
            var choice = JsonNode.Parse(text)!["choices"]![0]!;
            return (choice["message"]!["content"] + " " + choice["logprobs"]!.ToJsonString(),
                r.Headers.TryGetValues("X-Amql-Adapters", out var h) ? h.Single() : null);
        }

        var (withSay, header) = await Ask();
        Assert.Null(header);   // named none: the model's own
        var (none, noneHeader) = await Ask(new JsonObject { ["entail"] = new JsonArray() });
        Assert.Equal("entail=", noneHeader);
        Assert.NotEqual(withSay, none);   // the adapter changes this prompt's logits, so the checks below mean something
        Assert.Equal(withSay, (await Ask(new JsonObject { ["entail"] = new JsonArray("say") })).Reply);
        Assert.Equal(withSay, (await Ask(new JsonObject { ["entail"] = new JsonArray(), ["keep_defaults"] = true })).Reply);
        Assert.Equal(withSay, (await Ask()).Reply);   // and the next plain request is as it was

        // A LoRA that is off runs beside the weights for the request that names it, and for no other.
        var (lora, loraHeader) = await Ask(new JsonObject { ["lora"] = "facts" });
        Assert.Equal("lora=facts", loraHeader);
        Assert.NotEqual(withSay, lora);
        Assert.Equal(lora, (await Ask(new JsonObject { ["lora"] = "facts" })).Reply);   // its kept state serves it again
        Assert.Equal(withSay, (await Ask()).Reply);   // never the plain request's
        Assert.Equal(["facts"], host.RequestAdapters.Loaded.Loras);

        // The program off too: plain requests run neither; named, each runs as it did.
        Assert.Equal(HttpStatusCode.OK, (await s.Switch("say", false)).Status);
        Assert.Equal(none, (await Ask()).Reply);
        Assert.Equal(withSay, (await Ask(new JsonObject { ["entail"] = new JsonArray("say") })).Reply);
        Assert.Equal(withSay, (await Ask(new JsonObject { ["entail"] = new JsonArray("say"), ["keep_defaults"] = true })).Reply);
        Assert.Equal(lora, (await Ask(new JsonObject { ["lora"] = "facts", ["entail"] = new JsonArray("say") })).Reply);
        Assert.Equal(["say"], host.RequestAdapters.Loaded.Entail);
        Assert.Equal(none, (await Ask()).Reply);

        // A second upload of its name replaces the one kept: the next request loads the new one.
        var before = host.RequestAdapters.Loaded;
        Assert.Equal(["facts"], before.Loras);
        (status, put) = await s.Send(HttpMethod.Put, "/v1/models/m/adapters/facts", LoraZip(lm, 6));
        Assert.True(status == HttpStatusCode.Created, put.ToJsonString());
        Assert.Equal(HttpStatusCode.OK, (await s.Switch("facts", false)).Status);
        var (second, _) = await Ask(new JsonObject { ["lora"] = "facts" });
        Assert.NotEqual(lora, second);
        lora = second;
        // At the cap the one used longest ago that nothing runs goes.
        int cap = RequestAdapterPool.MaxLoras;
        try
        {
            RequestAdapterPool.MaxLoras = 1;
            (status, put) = await s.Send(HttpMethod.Put, "/v1/models/m/adapters/other", LoraZip(lm, 7));
            Assert.True(status == HttpStatusCode.Created, put.ToJsonString());
            Assert.Equal(HttpStatusCode.OK, (await s.Switch("other", false)).Status);
            await Ask(new JsonObject { ["lora"] = "other" });
            Assert.Equal(["other"], host.RequestAdapters.Loaded.Loras);
            Assert.Equal(lora, (await Ask(new JsonObject { ["lora"] = "facts" })).Reply);   // loaded again, as it was
        }
        finally
        {
            RequestAdapterPool.MaxLoras = cap;
        }

        // Switched on, the LoRA is merged: naming it changes nothing, and every request runs it.
        Assert.Contains((await s.Switch("facts", true)).Status, new[] { HttpStatusCode.OK, HttpStatusCode.Created });
        var merged = await Ask();
        Assert.Equal(merged.Reply, (await Ask(new JsonObject { ["lora"] = "facts" })).Reply);
        Assert.Equal("lora=facts (merged)", (await Ask(new JsonObject { ["lora"] = "facts" })).Header);
    }
}
