using Amql.Merge;
using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Hf;
using Amql.Inference.DynamicAdapters;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// <c>amql-cli dynamic-adapters bake</c> (docs/dynamic-prefix-learning-adapters.md, §4): promotion by a frequency
/// threshold, the deterministic hold-out, training prompts rendered with the shrunk tools as the server renders
/// them, the independent reading and scoring of decoded calls, the keep-or-roll-back gate, and one bake end to end
/// on a tiny model on the managed (CPU) path.
/// </summary>
[Collection("gpu")]
public sealed class DynamicBakeTests : IDisposable
{
    private readonly TempDir _dir = new();
    private readonly ITestOutputHelper _out;

    public DynamicBakeTests(ITestOutputHelper output) => _out = output;

    public void Dispose() => _dir.Dispose();

    private const string System = "You are a test assistant. Answer briefly.";

    private const int End = 349;   // <|im_end|> in the tiny fixture's tokenizer

    private static JsonArray Tools() => JsonNode.Parse("""
        [{"type":"function","function":{"name":"get_weather","description":"Get the weather for a city. It reads a live service.",
          "parameters":{"type":"object","properties":{
            "city":{"type":"string","description":"The town, as people write it."},
            "days":{"type":"integer","minimum":1,"maximum":7,"description":"How many days of forecast."}},
           "required":["city"],"additionalProperties":false}}},
         {"type":"function","function":{"name":"search","description":"Search the web.",
          "parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}]
        """)!.AsArray();

    private static string Tiny => Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny");

    private static readonly Lazy<(ChatTemplate Template, HfTokenizer Tokenizer)> Model = new(() =>
        (ChatTemplate.Load(Tiny)!, HfTokenizer.FromTokenizerFile(Path.Combine(Tiny, "tokenizer.json"))));

    private static DynamicPrefix Prefix() => ScenarioHash.Prefix(System, Tools());

    private static JsonObject Args(string city, int? days = null)
    {
        var o = new JsonObject { ["city"] = city };
        if (days is { } d)
        {
            o["days"] = d;
        }
        return o;
    }

    private static string CallText(string name, JsonObject args) =>
        $"<tool_call>\n<function={name}>\n" +
        string.Concat(args.Select(p => $"<parameter={p.Key}>\n{(p.Value is JsonValue v && v.TryGetValue(out string? s) ? s : p.Value!.ToJsonString())}\n</parameter>\n")) +
        "</function>\n</tool_call>";

    private static DynamicCandidate Candidate(DynamicPrefix prefix, (string Name, JsonObject Args)[] calls, int i, DateTime at,
        string? reply = null, int[]? tokens = null, bool adapted = false, int? stop = End, string user = "Question")
    {
        var (hash, label) = ScenarioHash.Scenario(prefix.Hash, calls.Select(c => (c.Name, (JsonNode?)c.Args)).ToList());
        var extra = new JsonObject
        {
            ["thinking"] = false,
            ["variables"] = new JsonObject { ["enable_thinking"] = false },
            ["adapted"] = adapted,
            ["control"] = false,
        };
        if (stop is { } s)
        {
            extra["stop_token"] = s;
        }
        return new DynamicCandidate(at, hash, label,
            new JsonArray(new JsonObject { ["role"] = "user", ["content"] = $"{user} {i}" }),
            reply ?? string.Join("\n", calls.Select(c => CallText(c.Name, c.Args))),
            tokens,
            new JsonArray(calls.Select(c => (JsonNode?)new JsonObject { ["name"] = c.Name, ["arguments"] = c.Args.DeepClone() }).ToArray()),
            100, 10, extra);
    }

    private static DynamicScenarioInfo Info(DynamicPrefix prefix, long seen, params (string Name, JsonObject Args)[] calls)
    {
        var (hash, label) = ScenarioHash.Scenario(prefix.Hash, calls.Select(c => (c.Name, (JsonNode?)c.Args)).ToList());
        return new DynamicScenarioInfo(hash, label, seen, (int)Math.Min(seen, 24), DateTime.UtcNow);
    }

    // ── 1. promotion ─────────────────────────────────────────────────

    [Fact]
    public void A_tool_is_promoted_when_its_single_calls_together_reach_the_threshold()
    {
        var prefix = Prefix();
        var scenarios = new List<DynamicScenarioInfo>
        {
            Info(prefix, 15, ("get_weather", Args("Leeds"))),
            Info(prefix, 6, ("get_weather", Args("Leeds", 3))),             // another shape of the same tool
            Info(prefix, 19, ("search", new JsonObject { ["query"] = "x" })),  // one short
            Info(prefix, 500, ("search", new JsonObject { ["query"] = "x" }), ("get_weather", Args("Leeds"))),   // several calls: no tool's
            Info(prefix, 300),                                                // a plain reply
            Info(prefix, 900, ("not_offered", new JsonObject())),
        };
        foreach (var calls in new[] { null, scenarios.ToDictionary(s => s.Hash, s => (JsonArray?)null) })
        {
            var p = DynamicBake.Promote(prefix, scenarios, calls, minSeen: 20);
            Assert.Equal(["get_weather"], p.Baked);
            Assert.Equal(21, p.SeenByTool["get_weather"]);
            Assert.Equal(19, p.SeenByTool["search"]);
            Assert.False(p.SeenByTool.ContainsKey("not_offered"));
            Assert.Equal(new[] { scenarios[0].Hash, scenarios[1].Hash }.Order(), p.HeadScenarios.Order());
        }
        Assert.Empty(DynamicBake.Promote(prefix, scenarios, null, minSeen: 22).Baked);
        Assert.Equal(["get_weather", "search"], DynamicBake.Promote(prefix, scenarios, null, minSeen: 19).Baked);
    }

    [Fact]
    public void A_scenarios_tool_comes_from_its_calls_or_its_label()
    {
        Assert.Equal("get_weather", DynamicBake.SingleCallTool("get_weather{city:string}", null));
        Assert.Null(DynamicBake.SingleCallTool("a{} + b{}", null));
        Assert.Null(DynamicBake.SingleCallTool(ScenarioHash.ReplyLabel, null));
        Assert.Equal("b", DynamicBake.SingleCallTool("misleading{}", new JsonArray(new JsonObject { ["name"] = "b" })));
        Assert.Null(DynamicBake.SingleCallTool("a{}", new JsonArray(new JsonObject { ["name"] = "a" }, new JsonObject { ["name"] = "a" })));
    }

    [Fact]
    public void A_prefix_whose_active_version_bakes_the_same_tools_is_up_to_date()
    {
        var entry = new DynamicAdapterEntry("p", "v0001", "dir", ["get_weather", "search"], null);
        Assert.True(DynamicBake.UpToDate(entry, ["search", "get_weather"]));
        Assert.False(DynamicBake.UpToDate(entry, ["get_weather"]));
        Assert.False(DynamicBake.UpToDate(null, ["get_weather"]));
    }

    // ── 3. the hold-out ──────────────────────────────────────────────

    [Fact]
    public void The_holdout_is_per_scenario_deterministic_and_leaves_small_scenarios_whole()
    {
        var prefix = Prefix();
        var t0 = new DateTime(2026, 12, 1, 0, 0, 0, DateTimeKind.Utc);
        var all = new List<DynamicCandidate>();
        for (int i = 0; i < 10; i++)
        {
            all.Add(Candidate(prefix, [("get_weather", Args($"Town {i}"))], i, t0.AddMinutes(i), adapted: i == 9));
        }
        for (int i = 0; i < 2; i++)
        {
            all.Add(Candidate(prefix, [("search", new JsonObject { ["query"] = $"q{i}" })], i, t0.AddMinutes(i)));
        }
        for (int i = 0; i < 30; i++)
        {
            all.Add(Candidate(prefix, [], i, t0.AddMinutes(i), reply: $"Hello {i}."));
        }
        var (train, held) = DynamicBake.Split(all, 0.2, 24);
        string weather = all[0].Scenario, search = all[10].Scenario, reply = all[12].Scenario;

        Assert.DoesNotContain(all[9], train.Concat(held));                     // generated with an adapter
        Assert.Equal(2, held.Count(c => c.Scenario == weather));               // ceil(0.2 x 9)
        Assert.Equal(7, train.Count(c => c.Scenario == weather));
        Assert.Equal(2, train.Count(c => c.Scenario == search));               // under three: all trained on
        Assert.DoesNotContain(held, c => c.Scenario == search);
        Assert.Equal(5, held.Count(c => c.Scenario == reply));                 // ceil(0.2 x 24) of the newest 24
        Assert.Equal(19, train.Count(c => c.Scenario == reply));
        Assert.All(train.Concat(held).Where(c => c.Scenario == reply), c => Assert.True(c.At >= t0.AddMinutes(6)));

        var shuffled = all.OrderBy(c => DynamicBake.LineHash(c)).ToList();
        var (train2, held2) = DynamicBake.Split(shuffled, 0.2, 24);
        Assert.Equal(held.Select(c => c.ToJsonLine()), held2.Select(c => c.ToJsonLine()));
        Assert.Equal(train.Select(c => c.ToJsonLine()), train2.Select(c => c.ToJsonLine()));
    }

    // ── 4. examples ──────────────────────────────────────────────────

    [Fact]
    public void Examples_are_rendered_with_the_baked_tools_shrunk_and_the_recorded_reply_tokens()
    {
        var (template, tokenizer) = Model.Value;
        var prefix = Prefix();
        var prompts = new DynamicPrompts(template, tokenizer, prefix, ["get_weather"]);
        var c = Candidate(prefix, [("get_weather", Args("Leeds"))], 1, DateTime.UtcNow, tokens: [5, 6, 7]);

        string shrunk = prompts.Render(c.Messages, false, DynamicPrompts.VariablesOf(c));
        string full = prompts.Render(c.Messages, false, DynamicPrompts.VariablesOf(c), shrunk: false);
        Assert.Contains("get_weather", shrunk);                 // the baked tool is still named
        Assert.Contains("Get the weather for a city.", shrunk); // with its first sentence
        Assert.DoesNotContain("\"city\"", shrunk);              // but none of its parameters
        Assert.DoesNotContain("\"days\"", shrunk);
        Assert.DoesNotContain("It reads a live service", shrunk);
        Assert.Contains("\"query\"", shrunk);                   // the tool not baked keeps its schema
        Assert.Contains("\"city\"", full);
        Assert.Contains("\"days\"", full);
        Assert.StartsWith(template.Apply([new ChatMessage("system", System), new ChatMessage("user", "Question 1")], false,
            prompts.FullTools)[..20], full);
        Assert.True(prompts.SavedTokensPerRequest() > 0);

        var example = prompts.Example("x", c, 4096, out string? why)!;
        Assert.Null(why);
        Assert.Equal(tokenizer.EncodeToIds(shrunk).ToArray(), example.Prompt);
        Assert.Equal([5, 6, 7, End], example.Completion);       // as recorded, then its stop token

        var ended = c with { ReplyTokens = [5, 6, End] };
        Assert.Equal([5, 6, End], prompts.Example("x", ended, 4096, out _)!.Completion);   // not twice
        var noStop = c with { Extra = new JsonObject { ["thinking"] = false } };
        Assert.Equal([5, 6, 7], prompts.Example("x", noStop, 4096, out _)!.Completion);
        var text = c with { ReplyTokens = null };
        Assert.Equal(tokenizer.EncodeToIds(c.Reply).Append(End).ToArray(), prompts.Example("x", text, 4096, out _)!.Completion);

        Assert.Null(prompts.Example("x", c, example.Prompt.Length + 3, out why));
        Assert.Contains("over", why);
        Assert.Null(prompts.Example("x", c with { ReplyTokens = [], Extra = null }, 4096, out why));
        Assert.Equal("empty reply", why);
        Assert.Null(prompts.Example("x", c with { Messages = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = new JsonArray(new JsonObject { ["type"] = "image_url" }) }) }, 4096, out why));
        Assert.StartsWith("does not render", why);
    }

    /// <summary>The bake reads recorded messages as the server reads a request's, so the two render the same text.</summary>
    [Fact]
    public void Recorded_messages_render_as_the_server_renders_the_request()
    {
        var (template, tokenizer) = Model.Value;
        var prefix = Prefix();
        var messages = JsonNode.Parse("""
            [{"role":"user","content":[{"type":"text","text":"weather in "},{"type":"text","text":"Leeds?"}]},
             {"role":"assistant","content":"","reasoning_content":"look it up","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Leeds\",\"days\":2}"}}]},
             {"role":"tool","content":"rain","tool_call_id":"call_1","name":"get_weather"},
             {"role":"assistant","content":"It rains."},
             {"role":"user","content":"And search for umbrellas."}]
            """)!.AsArray();
        var variables = new JsonObject { ["enable_thinking"] = true };
        var baked = new[] { "get_weather" };

        using var doc = JsonDocument.Parse(messages.ToJsonString());
        var server = doc.RootElement.EnumerateArray().Select((m, i) => ServerApp.ChatMessageFrom(m, $"m[{i}]")).Prepend(new ChatMessage("system", System)).ToList();
        var serverTools = PrefixShrink.Tools(prefix.Tools, baked).Select(t => JsonSerializer.SerializeToElement(t)).ToList();
        var serverVariables = variables.ToDictionary(p => p.Key, p => JsonSerializer.SerializeToElement(p.Value));
        string expected = template.Apply(server, true, serverTools, serverVariables);

        var prompts = new DynamicPrompts(template, tokenizer, prefix, baked);
        Assert.Equal(expected, prompts.Render(messages, true, variables));
        // And as the server records them (arguments as objects).
        Assert.Equal(expected, prompts.Render(DynamicTurn.MessagesJson(server.Skip(1)), true, variables));
    }

    /// <summary>
    /// The cross-check with the server: for the same request the bake's prompt has the token count the server's
    /// has, with the full tools and with the shrunk ones a request sends. (An adapted request renders with the
    /// shrunk tools, and is checked to give the same prompt as sending them in DynamicAdapterServerTests, on the
    /// GPU; serving one adapted needs the device seam, so it is not repeated here.)
    /// </summary>
    [Fact]
    public async Task The_bakes_prompts_have_the_servers_token_counts()
    {
        var (template, tokenizer) = Model.Value;
        string lm = Container();
        var settings = new ServerSettings(DefaultMaxTokens: 1) { ModelStore = Path.Combine(_dir.Path, "store") };
        await using var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        await using var app = ServerApp.Build(registry, settings);
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        using var http = new HttpClient { BaseAddress = new Uri(url) };
        var spec = new JsonObject { ["path"] = lm, ["adapters"] = new JsonArray(), ["load"] = true };
        using (var put = await http.PutAsync("/v1/models/tiny", new StringContent(spec.ToJsonString(), Encoding.UTF8, "application/json")))
        {
            Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        }

        var prefix = Prefix();
        var baked = new[] { "get_weather" };
        var prompts = new DynamicPrompts(template, tokenizer, prefix, baked);
        var messages = JsonNode.Parse("""
            [{"role":"user","content":"weather in Leeds?"},
             {"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Leeds\"}"}}]},
             {"role":"tool","content":"rain","tool_call_id":"call_1"},
             {"role":"user","content":"Thanks."}]
            """)!.AsArray();
        foreach (bool shrunk in new[] { false, true })
        {
            var tools = shrunk ? PrefixShrink.Tools(prefix.Tools, baked) : Tools();
            var request = new JsonObject
            {
                ["model"] = "tiny",
                ["max_tokens"] = 1,
                ["temperature"] = 0,
                ["chat_template_kwargs"] = new JsonObject { ["enable_thinking"] = false },
                ["messages"] = new JsonArray(new JsonNode?[] { new JsonObject { ["role"] = "system", ["content"] = System } }
                    .Concat(messages.Select(m => m!.DeepClone())).ToArray()),
                ["tools"] = tools,
            };
            using var r = await http.PostAsync("/v1/chat/completions", new StringContent(request.ToJsonString(), Encoding.UTF8, "application/json"));
            string text = await r.Content.ReadAsStringAsync();
            Assert.True(r.StatusCode == HttpStatusCode.OK, text);
            int served = JsonNode.Parse(text)!["usage"]!["prompt_tokens"]!.GetValue<int>();
            Assert.Equal(served, prompts.Prompt(messages, false, new JsonObject { ["enable_thinking"] = false }, shrunk).Length);
        }
    }

    // ── 6. scoring ───────────────────────────────────────────────────

    [Fact]
    public void Decoded_replies_are_scored_against_the_recorded_calls()
    {
        var dialect = Model.Value.Template.Dialect;
        var prefix = Prefix();
        var expected = Candidate(prefix, [("get_weather", Args("Paris", 3))], 0, DateTime.UtcNow);

        DynamicCallScore Score(string reply, DynamicCandidate? c = null) => DynamicCalls.Score(reply, prefix, c ?? expected, dialect, false);

        Assert.Equal(new DynamicCallScore(true, true, true, 1), Score(CallText("get_weather", Args("Paris", 3)) + "<|im_end|>"));
        Assert.Equal(new DynamicCallScore(true, true, false, 1), Score(CallText("get_weather", Args("Rome", 5))));
        // days is an integer: "three" stays text, which the schema refuses and which is another shape.
        Assert.Equal(new DynamicCallScore(false, false, false, 1),
            Score(CallText("get_weather", new JsonObject { ["city"] = "Paris", ["days"] = "three" })));
        Assert.Equal(new DynamicCallScore(false, true, false, 1), Score(CallText("get_weather", Args("Paris", 9))));   // above its maximum
        Assert.Equal(new DynamicCallScore(false, false, false, 0), Score("It is sunny in Paris."));
        Assert.Equal(new DynamicCallScore(true, false, false, 1), Score(CallText("search", new JsonObject { ["query"] = "Paris" })));
        Assert.Equal(new DynamicCallScore(true, false, false, 2),
            Score(CallText("get_weather", Args("Paris", 3)) + "\n" + CallText("get_weather", Args("Paris", 3))));
        // A call inside the reasoning is no call.
        Assert.Equal(0, Score("<think>\n" + CallText("get_weather", Args("Paris", 3)) + "\n</think>\n\nNo.").Calls);
        Assert.Equal(1, DynamicCalls.Score("thinking on\n</think>\n" + CallText("get_weather", Args("Paris", 3)), prefix, expected, dialect, true).Calls);

        var plain = Candidate(prefix, [], 0, DateTime.UtcNow, reply: "Hello.");
        Assert.Equal(new DynamicCallScore(true, true, true, 0), Score("Hello there.", plain));
        Assert.Equal(new DynamicCallScore(true, false, false, 1), Score(CallText("get_weather", Args("Paris")), plain));
    }

    [Fact]
    public void The_bakes_call_reader_reads_what_the_servers_reads()
    {
        var dialect = Templates.Qwen.Dialect;
        var tools = Tools();
        var elements = tools.Select(t => JsonSerializer.SerializeToElement(t)).ToList();
        string[] replies =
        [
            CallText("get_weather", Args("Paris", 3)),
            "Let me look.\n\n" + CallText("get_weather", Args("New York")) + "\n" + CallText("search", new JsonObject { ["query"] = "a <b> & \"c\"\nline two" }),
            CallText("get_weather", new JsonObject { ["city"] = "Paris", ["days"] = "three" }),
            "No call here.",
        ];
        foreach (string reply in replies)
        {
            var mine = DynamicCalls.Read(reply, dialect, false, tools);
            var server = ReplyParser.Parse(reply, false, elements, syntax: Templates.QwenCalls).ToolCalls;
            Assert.Equal(server.Count, mine.Count);
            for (int i = 0; i < server.Count; i++)
            {
                Assert.Equal(server[i].Name, mine[i].Name);
                Assert.True(JsonNode.DeepEquals(JsonNode.Parse(server[i].Arguments), mine[i].Arguments),
                    $"{server[i].Arguments} vs {mine[i].Arguments.ToJsonString()}");
            }
        }
    }

    [Fact]
    public void Calls_written_as_json_objects_are_read_too()
    {
        var hermes = ChatTemplate.Parse(
            "{% if tools %}{{ '<|s|>system\\n' + (tools | tojson) + '<|e|>\\n' }}{% endif %}{% for m in messages %}{{ '<|s|>' + m.role + '\\n' }}" +
            "{{ m.content }}{% if m.tool_calls %}{% for c in m.tool_calls %}{{ '<tool_call>\\n{\"name\": \"' + c.function.name + '\", \"arguments\": ' + (c.function.arguments | tojson) + '}\\n</tool_call>' }}{% if not loop.last %}{{ '\\n' }}{% endif %}{% endfor %}{% endif %}" +
            "{{ '<|e|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|s|>assistant\\n' }}{% endif %}");
        Assert.Equal(ArgumentStyle.Json, hermes.Dialect.Calls!.Style);
        var calls = DynamicCalls.Read("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"a </tool_call> b\", \"days\": 2}}\n</tool_call>\n" +
                                      "<tool_call>\n{\"name\": \"search\", \"arguments\": \"{\\\"query\\\": \\\"x\\\"}\"}\n</tool_call>", hermes.Dialect, false, Tools());
        Assert.Equal(2, calls.Count);
        Assert.Equal("get_weather", calls[0].Name);
        Assert.Equal("a </tool_call> b", calls[0].Arguments["city"]!.GetValue<string>());
        Assert.Equal(2, calls[0].Arguments["days"]!.GetValue<int>());
        Assert.Equal("x", calls[1].Arguments["query"]!.GetValue<string>());
    }

    // ── 6. the gate ──────────────────────────────────────────────────

    [Fact]
    public void The_gate_holds_the_head_and_the_tail_to_their_thresholds()
    {
        var good = new DynamicRates(10, 1.0, 0.9, 0.5);
        var none = new DynamicRates(0, 0, 0, 0);
        var g = DynamicBake.Gate(good, none, 0.9, 0.9);
        Assert.True(g.Passed);
        Assert.False(g.TailMeasured);
        Assert.Contains("tail not measured", g.Reason);

        Assert.True(DynamicBake.Gate(good, new DynamicRates(4, 0.5, 0.9, 0), 0.9, 0.9).Passed);   // the tail is held to its scenario only
        Assert.False(DynamicBake.Gate(good with { SameScenario = 0.8 }, none, 0.9, 0.9).Passed);
        Assert.False(DynamicBake.Gate(good with { Valid = 0.85 }, none, 0.9, 0.9).Passed);
        var tail = DynamicBake.Gate(good, new DynamicRates(4, 1, 0.75, 1), 0.9, 0.9);
        Assert.False(tail.Passed);
        Assert.Contains("tail same_scenario 75%", tail.Reason);
        Assert.True(DynamicBake.Gate(good, new DynamicRates(4, 1, 0.75, 1), 0.9, 0.75).Passed);

        var head = DynamicBake.Gate(none, good, 0.9, 0.9);
        Assert.False(head.Passed);
        Assert.False(head.HeadMeasured);
        Assert.Contains("nothing verified", head.Reason);

        var rates = DynamicRates.Of([new DynamicCallScore(true, true, false, 1), new DynamicCallScore(false, true, false, 1),
            new DynamicCallScore(true, false, false, 0), new DynamicCallScore(true, true, true, 1)]);
        Assert.Equal(new DynamicRates(4, 0.75, 0.75, 0.25), rates);
    }

    // ── end to end ───────────────────────────────────────────────────

    // The tiny fixture with room for a prompt with tools (its config says 512 positions).
    private string Container()
    {
        string lm = Path.Combine(_dir.Path, "tiny");
        if (Directory.Exists(lm))
        {
            return lm;
        }
        string source = Path.Combine(_dir.Path, "src");
        Directory.CreateDirectory(source);
        foreach (string f in Directory.GetFiles(Tiny))
        {
            File.Copy(f, Path.Combine(source, Path.GetFileName(f)));
        }
        string config = Path.Combine(source, "config.json");
        File.WriteAllText(config, File.ReadAllText(config).Replace("\"max_position_embeddings\": 512", "\"max_position_embeddings\": 4096"));
        ModelToContainer.Encode(source, lm, "qwen-lm-tiny");
        return lm;
    }

    [Fact]
    public void A_bake_writes_a_version_keeps_or_rolls_it_back_by_its_gate_and_is_then_up_to_date()
    {
        string lm = Container();
        var (_, tokenizer) = Model.Value;
        string root = Path.Combine(_dir.Path, "store", ".adapters", "tiny", DynamicAdapterStore.Folder);
        var prefix = Prefix();
        var t0 = DateTime.UtcNow.AddHours(-1);
        using (var store = new DynamicAdapterStore(root))
        {
            // The head: 20 calls of get_weather, each the same short reply a tiny model can learn. The tail: three
            // searches and three plain replies.
            string weather = CallText("get_weather", Args("Paris"));
            for (int i = 0; i < 20; i++)
            {
                store.Record(prefix, Candidate(prefix, [("get_weather", Args("Paris"))], i, t0.AddSeconds(i),
                    tokens: tokenizer.EncodeToIds(weather).ToArray(), user: "Weather please"));
            }
            string search = CallText("search", new JsonObject { ["query"] = "cats" });
            for (int i = 0; i < 3; i++)
            {
                store.Record(prefix, Candidate(prefix, [("search", new JsonObject { ["query"] = "cats" })], i, t0.AddSeconds(30 + i),
                    tokens: tokenizer.EncodeToIds(search).ToArray(), user: "Find cats"));
            }
            for (int i = 0; i < 3; i++)
            {
                store.Record(prefix, Candidate(prefix, [], i, t0.AddSeconds(40 + i), reply: "Hi.", tokens: tokenizer.EncodeToIds("Hi.").ToArray(), user: "Hello"));
            }
            // A reply generated with an adapter is never trained on.
            store.Record(prefix, Candidate(prefix, [("get_weather", Args("Oslo"))], 99, t0.AddSeconds(50), adapted: true, user: "Weather please"));
        }

        var settings = new DynamicBakeSettings
        {
            ContainerDir = lm,
            Root = root,
            StopTokens = new HashSet<int> { End },
            Steps = 12,
            EvalEvery = 6,
            LearningRate = 2e-2,
            ExtraDecodeTokens = 2,
        };
        (int Code, string Text) Run(DynamicBakeSettings s)
        {
            var o = new StringWriter();
            int code = DynamicBake.Bake(s, o);
            _out.WriteLine(o.ToString());
            return (code, o.ToString());
        }

        var status = new StringWriter();
        DynamicBake.Status(root, false, status);
        _out.WriteLine(status.ToString());
        Assert.Contains("get_weather{city:string}", status.ToString());
        Assert.Contains("no active version", status.ToString());

        var dry = Run(settings with { DryRun = true });
        Assert.Equal(0, dry.Code);
        Assert.Contains("dry run: would bake get_weather", dry.Text);
        Assert.False(Directory.Exists(Path.Combine(root, DynamicAdapterStore.AdaptersFolder, prefix.Hash)));

        var first = Run(settings);
        string registry = File.ReadAllText(Path.Combine(root, DynamicAdapterStore.RegistryFile));
        var entry = JsonNode.Parse(registry)!["prefixes"]![prefix.Hash]!;
        Assert.Contains("held out", first.Text);
        Assert.Contains("    head    4", first.Text);   // ceil(0.2 x 20) head cases held out
        if (first.Text.Contains("gate: passed"))
        {
            Assert.Equal(0, first.Code);
            Assert.Equal("v0001", entry["active"]!.GetValue<string>());
            Assert.Contains("refresh the server: POST /v1/models/tiny/dynamic-adapters/refresh", first.Text);
        }
        else
        {
            Assert.Contains("gate: failed", first.Text);
            Assert.Equal(2, first.Code);
            Assert.Null(entry["active"]);
            Assert.Equal("rejected", entry["versions"]![0]!["state"]!.GetValue<string>());
            Assert.False(Directory.Exists(Path.Combine(root, DynamicAdapterStore.AdaptersFolder, prefix.Hash, "v0001")));

            var forced = Run(settings with { Force = true, KeepRun = true });
            Assert.Equal(0, forced.Code);
            Assert.Contains("activated anyway (--force)", forced.Text);
            Assert.Contains("refresh the server: POST /v1/models/tiny/dynamic-adapters/refresh", forced.Text);
            Assert.True(File.Exists(Path.Combine(root, DynamicAdapterStore.AdaptersFolder, prefix.Hash, "v0002", "train.log.jsonl")));
            entry = JsonNode.Parse(File.ReadAllText(Path.Combine(root, DynamicAdapterStore.RegistryFile)))!["prefixes"]![prefix.Hash]!;
            Assert.True(entry["versions"]!.AsArray().Single(v => v!["state"]!.GetValue<string>() == "active")!["info"]!["forced"]!.GetValue<bool>());
        }

        using (var store = DynamicBake.Open(root))
        {
            var active = store.Active(prefix.Hash)!;
            Assert.Equal(["get_weather"], active.BakedTools);
            Assert.True(File.Exists(Path.Combine(active.Dir, "adapter_config.json")));
            Assert.True(File.Exists(Path.Combine(active.Dir, "adapter_model.safetensors")));
            Assert.True(File.Exists(Path.Combine(active.Dir, DynamicAdapterStore.DynamicFile)));
            var info = active.Info!;
            Assert.Equal(16 + 2 + 2, info["trained_on"]!.GetValue<int>());   // of three searches and three replies, one each is held out
            Assert.Equal(4 + 1 + 1, info["held_out"]!.GetValue<int>());
            Assert.True(info["saved_tokens_per_request"]!.GetValue<int>() > 0);
            Assert.Equal(info["saved_tokens_per_request"]!.GetValue<long>() * 27, info["saved_tokens_seen"]!.GetValue<long>());
            Assert.Equal(4, info["head"]!["after"]!["n"]!.GetValue<int>());
            Assert.Equal(2, info["tail"]!["after"]!["n"]!.GetValue<int>());
            using var lora = File.OpenRead(Path.Combine(active.Dir, "adapter_config.json"));
            Assert.Equal(4, JsonNode.Parse(lora)!["targets"]!.AsArray().Count);   // the last four layers that take one
        }

        var again = Run(settings);
        Assert.Equal(0, again.Code);
        Assert.Contains("up to date", again.Text);

        status = new StringWriter();
        DynamicBake.Status(root, false, status);
        _out.WriteLine(status.ToString());
        Assert.Contains("bakes get_weather", status.ToString());
        var json = new StringWriter();
        DynamicBake.Status(root, true, json);
        Assert.Equal(["get_weather"], JsonNode.Parse(json.ToString())!["prefixes"]![0]!["active"]!["baked_tools"]!.AsArray().Select(t => t!.GetValue<string>()));
    }

    // ── baking on a server: options, the auto trigger, the job, ready versions ──

    [Fact]
    public void A_bakes_options_come_from_a_request_body_and_out_of_range_values_are_refused()
    {
        using var doc = JsonDocument.Parse("""{"min_seen":5,"holdout":0.25,"layers":[3,1,3],"rank":4,"lr":0.01,"steps":7,"eval_every":3,"min_pass":0.5,"force":true,"activate":true}""");
        var o = DynamicBakeOptions.From(doc.RootElement);
        Assert.Equal(5, o.MinSeen);
        Assert.Equal(0.25, o.Holdout);
        Assert.Equal([1, 3], o.Layers);
        Assert.Equal(4, o.Rank);
        Assert.Equal(7, o.Steps);
        Assert.Equal(3, o.EvalEvery);
        Assert.True(o.Force);
        Assert.True(o.Activate);
        Assert.False(o.DryRun);
        var settings = o.Settings("c", "r");
        Assert.Equal(3, settings.EvalEvery);
        Assert.True(settings.Activate);
        Assert.Equal(3, DynamicBake.TrainOptions(settings, [1], null).TargetEvalGap);
        Assert.False(DynamicBakeOptions.From(JsonDocument.Parse("{}").RootElement).Activate);   // a caller's bake keeps its version ready
        Assert.Equal(10, new DynamicBakeOptions().EvalEvery);
        foreach (string bad in new[] { """{"holdout":1}""", """{"steps":0}""", """{"rank":"8"}""", """{"layers":[]}""", """{"min_pass":1.2}""", """{"force":1}""" })
        {
            using var d = JsonDocument.Parse(bad);
            Assert.Equal(400, Assert.Throws<ApiException>(() => DynamicBakeOptions.From(d.RootElement)).Status);
        }
    }

    [Fact]
    public void Auto_mode_bakes_when_enough_candidates_came_and_the_head_is_not_what_is_served()
    {
        var active = new DynamicAdapterEntry("p", "v0001", "dir", ["get_weather"], null);
        Assert.True(DynamicAdapterHost.AutoBakeDue(200, 200, ["get_weather"], null, running: false));
        Assert.False(DynamicAdapterHost.AutoBakeDue(199, 200, ["get_weather"], null, running: false));
        Assert.False(DynamicAdapterHost.AutoBakeDue(500, 200, ["get_weather"], null, running: true));
        Assert.False(DynamicAdapterHost.AutoBakeDue(500, 200, [], null, running: false));
        Assert.False(DynamicAdapterHost.AutoBakeDue(500, 200, ["get_weather"], active, running: false));
        Assert.True(DynamicAdapterHost.AutoBakeDue(500, 200, ["get_weather", "search"], active, running: false));
        Assert.Equal(DynamicAdapterMode.Auto, DynamicAdapterHost.ModeOf("auto"));
        Assert.Equal("auto", DynamicAdapterHost.ModeName(DynamicAdapterMode.Auto));
    }

    [Fact]
    public void A_job_keeps_its_lines_phases_and_outcomes_and_ends_cancelled_when_asked()
    {
        var job = new DynamicBakeJob("bake-0001", "m", "request", new DynamicBakeOptions(), ["p1", "p2"]);
        Assert.Equal("queued", job.State);
        job.Run((hash, o, progress, cancel) =>
        {
            progress.Phase!("train");
            progress.Entry!(new JsonObject { ["kind"] = "step", ["step"] = 1, ["loss"] = 0.5 });
            o.WriteLine($"prefix {hash}");
            o.Write("two\nparts");
            o.WriteLine();
            return new DynamicBakeOutcome(hash, hash == "p1" ? "ready" : "nothing_to_bake", "done")
            {
                Version = hash == "p1" ? "v0001" : null,
                Seconds = new Dictionary<string, double> { ["train"] = 1.5, ["select"] = 0.25 },
            };
        }, _ => "", "root", "container");
        Assert.Equal("ready", job.State);
        Assert.True(job.Done.IsCompleted);
        var all = job.ToJson(since: 0);
        var lines = all["log"]!.AsArray().Select(l => l!.GetValue<string>()).ToList();
        Assert.Contains("prefix p1", lines);
        Assert.Contains("two", lines);
        Assert.Contains("parts", lines);
        Assert.Contains("summary:", lines);
        Assert.Contains(lines, l => l.Contains("/v1/models/m/dynamic-adapters/p1/activate"));
        Assert.Equal(3.0, all["seconds"]!["train"]!.GetValue<double>());
        Assert.Equal(2, all["losses"]!.AsArray().Count);
        Assert.Equal("v0001", all["version"]!.GetValue<string>());
        int next = all["log_next"]!.GetValue<int>();
        Assert.Equal(lines.Count, next);
        Assert.Empty(job.ToJson(since: next)["log"]!.AsArray());
        Assert.Equal(2, job.ToJson(since: next - 2)["log"]!.AsArray().Count);

        var cancelled = new DynamicBakeJob("bake-0002", "m", "request", new DynamicBakeOptions(), ["p1"]);
        Assert.True(cancelled.Cancel("asked"));
        cancelled.Run((hash, o, progress, cancel) => { cancel.ThrowIfCancellationRequested(); return null!; }, _ => "", "root", "container");
        Assert.Equal("cancelled", cancelled.State);
        Assert.Equal("asked", cancelled.ToJson()["cancelled"]!.GetValue<string>());
        Assert.False(cancelled.Cancel("again"));
    }

    [Fact]
    public void A_ready_version_is_kept_listed_and_served_only_once_activated()
    {
        string root = Path.Combine(_dir.Path, "ready");
        var prefix = Prefix();
        using (var store = new DynamicAdapterStore(root))
        {
            string v1 = Path.GetFileName(store.NewVersion(prefix.Hash));
            store.SaveReady(prefix.Hash, v1, ["get_weather"], new JsonObject { ["gate"] = "passed" });
            Assert.Null(store.Active(prefix.Hash));
            Assert.Empty(store.ActiveAdapters());
            Assert.Equal("ready", Assert.Single(store.Versions(prefix.Hash)).State);
            Assert.Equal(v1, store.Servable(prefix.Hash, null)!.Version);
        }
        using (var again = new DynamicAdapterStore(root))   // it survives a restart
        {
            var ready = again.Servable(prefix.Hash, null)!;
            Assert.Equal("v0001", ready.Version);
            Assert.Equal("passed", ready.Info!["gate"]!.GetValue<string>());
            again.Activate(prefix.Hash, ready.Version, ready.Tools, ready.Info);
            Assert.Equal("v0001", again.Active(prefix.Hash)!.Version);
            Assert.Null(again.Servable(prefix.Hash, null));   // no ready one left
            for (int i = 0; i < 6; i++)
            {
                again.SaveReady(prefix.Hash, Path.GetFileName(again.NewVersion(prefix.Hash)), ["get_weather"]);
            }
            var listed = again.Versions(prefix.Hash);
            Assert.Equal(again.Limits.KeepVersions, listed.Count(v => v.State == "ready"));
            Assert.Equal("v0007", listed.First(v => v.State == "ready").Version);
            Assert.Equal("v0001", again.Active(prefix.Hash)!.Version);   // ready ones never change what is served
            Assert.False(Directory.Exists(Path.Combine(root, DynamicAdapterStore.AdaptersFolder, prefix.Hash, "v0002")));
        }
    }

    // ── stopping when good enough ────────────────────────────────────

    /// <summary>A stop check over held-out cases (true: exact); the misses it decodes are counted.</summary>
    private static (LoraStopCheck Check, List<int> Decoded) StopCheck(bool[] exact, int step = 10)
    {
        var decoded = new List<int>();
        var examples = exact.Select((_, i) => new LoraExample($"h{i}", [1, 2, 3], [7, 8])).ToList();
        var cases = exact.Select((x, i) => new LoraEvalCase($"h{i}", x, x ? 0.01 : 1.0, x ? -1 : 0, x ? [7, 8] : [])).ToList();
        return (new LoraStopCheck(step, 0.5, examples, cases, i =>
        {
            if (exact[i])
                return [7, 8];   // an exact case's output is its completion, as the trainer gives it
            decoded.Add(i);
            return [9, 9];
        }), decoded);
    }

    [Fact]
    public void The_stop_check_proves_the_gate_from_exact_cases_and_decodes_misses_only_near_the_bar()
    {
        var good = new DynamicCallScore(true, true, true, 1);
        var bad = new DynamicCallScore(false, false, false, 0);
        DynamicCallScore Exactly(int i, int[] output) => output.SequenceEqual([7, 8]) ? good : bad;
        DynamicCallScore MissesRight(int i, int[] output) => output.SequenceEqual([7, 8]) || output.SequenceEqual([9, 9]) ? good : bad;
        bool[] Cases(int heads, int headExact, int tails, int tailExact) =>
            Enumerable.Range(0, heads).Select(i => i < headExact).Concat(Enumerable.Range(0, tails).Select(i => i < tailExact)).ToArray();
        List<bool> Heads(int heads, int tails) => Enumerable.Repeat(true, heads).Concat(Enumerable.Repeat(false, tails)).ToList();

        // Every head case exact and scoring well: the gate (0.9 + 0.03) holds on the exact cases alone, nothing decoded.
        var (check, decoded) = StopCheck(Cases(20, 20, 4, 4));
        Assert.True(DynamicBake.GoodEnough(check, Heads(20, 4), Exactly, 0.9, 0.9, 0.03));
        Assert.Empty(decoded);
        Assert.Contains("exact cases alone", check.Reason);

        // 19 of 20 exact (95%) clears 93% without decoding; 18 of 20 (90%) does not, but is within 0.10 of the bar:
        // the two misses are decoded, and pass or fail the raised gate by what they say.
        (check, decoded) = StopCheck(Cases(20, 19, 0, 0));
        Assert.True(DynamicBake.GoodEnough(check, Heads(20, 0), Exactly, 0.9, 0.9, 0.03));
        Assert.Empty(decoded);
        (check, decoded) = StopCheck(Cases(20, 18, 0, 0));
        Assert.True(DynamicBake.GoodEnough(check, Heads(20, 0), MissesRight, 0.9, 0.9, 0.03));
        Assert.Equal([18, 19], decoded.Order());
        Assert.Contains("misses decoded", check.Reason);
        (check, decoded) = StopCheck(Cases(20, 18, 0, 0));
        Assert.False(DynamicBake.GoodEnough(check, Heads(20, 0), Exactly, 0.9, 0.9, 0.03));
        Assert.Equal(2, decoded.Count);
        Assert.Null(check.Reason);

        // Far below the bar (80% < 93% - 10%): nothing decoded, no stop.
        (check, decoded) = StopCheck(Cases(20, 16, 0, 0));
        Assert.False(DynamicBake.GoodEnough(check, Heads(20, 0), MissesRight, 0.9, 0.9, 0.03));
        Assert.Empty(decoded);

        // The tail is held to its own bar: 3 of 4 exact (75%) is more than 0.10 under 93%, so no stop and no decode.
        (check, decoded) = StopCheck(Cases(20, 20, 4, 3));
        Assert.False(DynamicBake.GoodEnough(check, Heads(20, 4), MissesRight, 0.9, 0.9, 0.03));
        Assert.Empty(decoded);
        // With the tail's bar at 0.7 + 0.03 the exact cases prove it.
        (check, decoded) = StopCheck(Cases(20, 20, 4, 3));
        Assert.True(DynamicBake.GoodEnough(check, Heads(20, 4), Exactly, 0.9, 0.7, 0.03));
        Assert.Empty(decoded);

        // An exact case is scored, not assumed: exact but invalid calls count against the gate.
        (check, decoded) = StopCheck(Cases(20, 20, 0, 0));
        Assert.False(DynamicBake.GoodEnough(check, Heads(20, 0), (i, o) => i < 3 ? bad : good, 0.9, 0.9, 0.03));

        // No head case: nothing verifies the baked calls, never a stop.
        (check, decoded) = StopCheck(Cases(0, 0, 4, 4));
        Assert.False(DynamicBake.GoodEnough(check, Heads(0, 4), Exactly, 0.9, 0.9, 0.03));
    }

    /// <summary>
    /// A trainer that runs no model: at each evaluation (every EvalEvery steps) every held-out case says its recorded
    /// completion from step <paramref name="goodFrom"/> on, and a wrong reply before; it asks the bake's stop check as
    /// the real trainer does, and stops where it says.
    /// </summary>
    private sealed class ScriptedTrainer(int goodFrom, int[] wrong) : IDynamicBakeTrainer
    {
        public List<int> Asked { get; } = [];
        public LoraTrainOptions? Options { get; private set; }

        public string Describe => "scripted";
        public string ContainerModel => "scripted";
        public List<int> DefaultLayers(int count = 4) => [0];

        public LoraTrainReport Train(IReadOnlyList<LoraExample> train, IReadOnlyList<LoraExample> eval, LoraTrainOptions options,
            Action<object> log, CancellationToken cancel)
        {
            Options = options;
            List<LoraEvalCase> At(int step) => eval.Select(e => step >= goodFrom
                ? new LoraEvalCase(e.Id, true, 0.01, -1, e.Completion.ToArray())
                : new LoraEvalCase(e.Id, false, 1.0, 0, [])).ToList();
            var before = At(0).Select(c => c with { Output = wrong }).ToList();
            int step = options.EvalEvery;
            List<LoraEvalCase> after = before;
            string? reason = null;
            for (; step <= options.Steps; step += options.EvalEvery)
            {
                after = At(step);
                if (options.StopWhen is { } stop)
                {
                    var cases = after;
                    var check = new LoraStopCheck(step, 0.1, eval, cases, i => cases[i].Exact ? cases[i].Output : wrong);
                    Asked.Add(step);
                    if (stop(check))
                    {
                        reason = check.Reason;
                        break;
                    }
                }
            }
            int run = Math.Min(step, options.Steps);
            after = after.Select(c => c.Exact ? c : c with { Output = wrong }).ToList();
            var layer = new LoraLayer
            {
                Layer = 0, Down = new Amql.Vindex3.OperandRef("o", "model.layers.0.mlp.down_proj.weight"), Hidden = 2, Inter = 2, Rank = 1, Scale = 1,
                A = [0, 0], B = [0, 0],
            };
            return new LoraTrainReport([layer], run, 1.0, 0.1, [], [], before, after, []) { StopReason = reason };
        }
    }

    [Fact]
    public void A_bake_stops_at_the_first_evaluation_that_passes_with_margin_and_verifies_as_before()
    {
        var (template, tokenizer) = Model.Value;
        var prefix = Prefix();
        var t0 = DateTime.UtcNow.AddHours(-1);
        string weather = CallText("get_weather", Args("Paris"));
        int[] wrong = tokenizer.EncodeToIds("Sorry.").ToArray();
        (DynamicBakeOutcome Outcome, string Text, ScriptedTrainer Trainer) Bake(string name, int goodFrom, bool early)
        {
            string root = Path.Combine(_dir.Path, name, ".adapters", "tiny", DynamicAdapterStore.Folder);
            using (var record = new DynamicAdapterStore(root))
            {
                for (int i = 0; i < 20; i++)
                {
                    record.Record(prefix, Candidate(prefix, [("get_weather", Args("Paris"))], i, t0.AddSeconds(i),
                        tokens: tokenizer.EncodeToIds(weather).ToArray(), user: "Weather please"));
                }
            }
            var trainer = new ScriptedTrainer(goodFrom, wrong);
            var settings = new DynamicBakeSettings { ContainerDir = "unused", Root = root, StopTokens = new HashSet<int> { End }, EarlyStop = early };
            using var store = DynamicBake.Open(root);
            var o = new StringWriter();
            var outcome = DynamicBake.BakePrefix(settings, store, prefix.Hash, new DynamicBakeModel(template, tokenizer, settings.StopTokens, trainer), o);
            _out.WriteLine(o.ToString());
            return (outcome, o.ToString(), trainer);
        }

        // Good from step 30: asked at 10, 20 and 30, stopped at 30 of up to 120; the final gate is the plain one.
        var early = Bake("early", 30, true);
        Assert.Equal([10, 20, 30], early.Trainer.Asked);
        Assert.Equal(30, early.Outcome.StepsRun);
        Assert.Equal(0, early.Trainer.Options!.TrainView);
        Assert.Contains("stopped at step 30 of up to 120", early.Text);
        Assert.Contains("gate: passed", early.Text);
        Assert.Equal("activated", early.Outcome.Kind);
        Assert.NotNull(early.Outcome.StopReason);
        Assert.Equal(1.0, early.Outcome.Head!.Value.After.Exact);

        // --no-early-stop: no check, every step run, the same verdict.
        var all = Bake("all", 30, false);
        Assert.Null(all.Trainer.Options!.StopWhen);
        Assert.Equal(120, all.Outcome.StepsRun);
        Assert.Contains("ran every step (--no-early-stop)", all.Text);
        Assert.Equal("activated", all.Outcome.Kind);

        // Never good enough: asked at every evaluation, never stopped, and the gate rejects it as before.
        var never = Bake("never", int.MaxValue, true);
        Assert.Equal(Enumerable.Range(1, 12).Select(i => i * 10), never.Trainer.Asked);
        Assert.Equal(120, never.Outcome.StepsRun);
        Assert.Contains("ran every step: no evaluation passed the gate by 3%", never.Text);
        Assert.Contains("gate: failed", never.Text);
        Assert.Equal("rejected", never.Outcome.Kind);
    }
    [Fact]
    public void A_bake_from_samples_trains_on_the_samples_and_the_promotion_it_is_given_not_on_the_store()
    {
        var (template, tokenizer) = Model.Value;
        var prefix = Prefix();
        var t0 = DateTime.UtcNow.AddHours(-1);
        int[] call = tokenizer.EncodeToIds(CallText("get_weather", Args("Paris"))).ToArray();
        var samples = Enumerable.Range(0, 20)
            .Select(i => Candidate(prefix, [("get_weather", Args("Paris"))], i, t0.AddSeconds(i), tokens: call, user: "Weather please")).ToList();
        var promotion = new DynamicPromotion(["get_weather"], new Dictionary<string, long> { ["get_weather"] = 500 }, new HashSet<string> { samples[0].Scenario });
        string root = Path.Combine(_dir.Path, "sampled", ".adapters", "tiny", DynamicAdapterStore.Folder);
        using var store = new DynamicAdapterStore(root, new DynamicAdapterLimits { Storage = DynamicCandidateStorage.Memory });
        var trainer = new ScriptedTrainer(10, tokenizer.EncodeToIds("Sorry.").ToArray());
        var settings = new DynamicBakeSettings { ContainerDir = "unused", Root = root, StopTokens = new HashSet<int> { End } };
        var o = new StringWriter();
        var outcome = DynamicBake.BakePrefix(settings, store, prefix.Hash, new DynamicBakeModel(template, tokenizer, settings.StopTokens, trainer), o,
            sampled: new DynamicSampled(prefix, samples, promotion));
        _out.WriteLine(o.ToString());
        Assert.Equal("activated", outcome.Kind);
        Assert.Contains("candidates: 20 sampled", o.ToString());
        Assert.Equal(16, outcome.TrainedOn);
        Assert.Equal(4, outcome.HeldOut);
        // The store held nothing of the prefix, before or after: no text, no candidates.
        Assert.Null(store.ReadPrefix(prefix.Hash));
        Assert.Empty(store.Read(prefix.Hash));
        Assert.Equal(outcome.Version, store.Active(prefix.Hash)!.Version);
    }

    [Fact]
    public void A_bake_of_the_whole_prefix_trains_on_prompts_with_neither_the_system_prompt_nor_the_tools()
    {
        var (template, tokenizer) = Model.Value;
        var prefix = Prefix() with { System = "You are QX-Desk, the parcel desk of Quillfeather and Sons." };
        prefix = prefix with { Hash = ScenarioHash.Prefix(prefix.System, prefix.Tools).Hash };
        var t0 = DateTime.UtcNow.AddHours(-1);
        int[] call = tokenizer.EncodeToIds(CallText("get_weather", Args("Paris"))).ToArray();
        var samples = Enumerable.Range(0, 12)
            .Select(i => Candidate(prefix, [("get_weather", Args("Paris"))], i, t0.AddSeconds(i), tokens: call, user: $"Weather please, {i}")).ToList();
        samples.AddRange(Enumerable.Range(0, 8).Select(i => Candidate(prefix, [], 20 + i, t0.AddSeconds(20 + i), reply: "Tides come from the moon.", user: $"Explain tides, {i}")));
        var query = new JsonObject { ["query"] = "tide tables" };
        int[] search = tokenizer.EncodeToIds(CallText("search", query)).ToArray();
        samples.AddRange(Enumerable.Range(0, 5).Select(i => Candidate(prefix, [("search", query)], 40 + i, t0.AddSeconds(40 + i), tokens: search, user: $"Look up tides, {i}")));
        // Later turns: a reply, then the user's next message.
        samples.AddRange(Enumerable.Range(0, 14).Select(i => Candidate(prefix, [], 60 + i, t0.AddSeconds(60 + i), reply: "Twice a day.", user: "x") with
        {
            Messages = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = $"Explain tides, {i}" },
                new JsonObject { ["role"] = "assistant", ["content"] = "Tides come from the moon." },
                new JsonObject { ["role"] = "user", ["content"] = $"How often, {i}?" }),
        }));
        var promotion = Amql.Server.DynamicAdapterHost.WholePromotion(prefix, samples);
        Assert.Equal([BakedTools.WholePrefix], promotion.Baked);
        Assert.Equal(12, promotion.SeenByTool["get_weather"]);
        Assert.Equal(5, promotion.SeenByTool["search"]);

        string root = Path.Combine(_dir.Path, "whole", ".adapters", "tiny", DynamicAdapterStore.Folder);
        using var store = new DynamicAdapterStore(root, new DynamicAdapterLimits { Storage = DynamicCandidateStorage.Memory });
        var trainer = new RecordingTrainer(new ScriptedTrainer(10, tokenizer.EncodeToIds("Sorry.").ToArray()));
        var settings = new DynamicBakeSettings { ContainerDir = "unused", Root = root, StopTokens = new HashSet<int> { End } };
        var o = new StringWriter();
        var outcome = DynamicBake.BakePrefix(settings, store, prefix.Hash, new DynamicBakeModel(template, tokenizer, settings.StopTokens, trainer), o,
            sampled: new DynamicSampled(prefix, samples, promotion));
        _out.WriteLine(o.ToString());
        Assert.Equal("activated", outcome.Kind);
        Assert.Contains("bakes the whole prompt", o.ToString());
        Assert.Contains("first 32 tokens as with the full prompt: 0% -> 100%", o.ToString());
        Assert.True(BakedTools.IsWhole(prefix.Hash, store.Active(prefix.Hash)!.BakedTools));   // kept as a hash in a store that keeps no text

        // Every prompt trained or held out is the user's turn alone: no system prompt, no tool.
        var prompts = trainer.TrainSeen.Concat(trainer.EvalSeen).Select(e => tokenizer.DecodeText(e.Prompt.ToArray(), skipSpecialTokens: false)).ToList();
        Assert.Equal(39, prompts.Count);
        Assert.Equal(1, store.Active(prefix.Hash)!.Info!["max_turns"]!.GetValue<int>());   // the deepest trained
        Assert.Contains(trainer.EvalSeen, e => tokenizer.DecodeText(e.Prompt.ToArray(), skipSpecialTokens: false).Contains("How often"));   // later turns held out too
        Assert.All(prompts, p =>
        {
            Assert.DoesNotContain("QX-Desk", p);
            Assert.DoesNotContain("get_weather", p);
        });
        var whole = new DynamicPrompts(template, tokenizer, prefix, [BakedTools.WholePrefix]);
        var turn = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = "Hello." });
        Assert.Contains("QX-Desk", whole.Render(turn, false, null, shrunk: false));
        Assert.Contains("get_weather", whole.Render(turn, false, null, shrunk: false));
        Assert.Equal(template.Apply([new ChatMessage("user", "Hello.")], false, null), whole.Render(turn, false, null));
        Assert.True(whole.SavedTokensPerRequest() > 0);

        // A tool the samples never call refuses the bake: it would leave the prompt with nothing to call it by.
        string root2 = Path.Combine(_dir.Path, "whole2", ".adapters", "tiny", DynamicAdapterStore.Folder);
        using var store2 = new DynamicAdapterStore(root2, new DynamicAdapterLimits { Storage = DynamicCandidateStorage.Memory });
        var noSearch = samples.Where(c => DynamicBake.SingleCallTool(c.Label, c.Calls) != "search").ToList();
        var o2 = new StringWriter();
        var refused = DynamicBake.BakePrefix(settings, store2, prefix.Hash, new DynamicBakeModel(template, tokenizer, settings.StopTokens, trainer), o2,
            sampled: new DynamicSampled(prefix, noSearch, Amql.Server.DynamicAdapterHost.WholePromotion(prefix, noSearch)));
        Assert.Equal("nothing_to_bake", refused.Kind);
        Assert.Contains("1 of the 2 tools were called fewer than 2 times", refused.Summary);

        // Plain replies that do not follow the full prompt's reject it, whatever the calls do.
        string root3 = Path.Combine(_dir.Path, "whole3", ".adapters", "tiny", DynamicAdapterStore.Folder);
        using var store3 = new DynamicAdapterStore(root3, new DynamicAdapterLimits { Storage = DynamicCandidateStorage.Memory });
        var o3 = new StringWriter();
        var offText = DynamicBake.BakePrefix(settings, store3, prefix.Hash,
            new DynamicBakeModel(template, tokenizer, settings.StopTokens, new PlainOffTrainer(new ScriptedTrainer(10, tokenizer.EncodeToIds("Sorry.").ToArray()), samples)), o3,
            sampled: new DynamicSampled(prefix, samples, promotion));
        _out.WriteLine(o3.ToString());
        Assert.Equal("rejected", offText.Kind);
        Assert.Contains("plain replies follow the full prompt's 0%", offText.Summary);
    }

    // Passes its inner trainer's report through, with every plain reply's held-out case wrong from its first token
    // after training (its output, and so its call check, unchanged).
    private sealed class PlainOffTrainer(IDynamicBakeTrainer inner, IReadOnlyList<DynamicCandidate> samples) : IDynamicBakeTrainer
    {
        public string Describe => inner.Describe;
        public string ContainerModel => inner.ContainerModel;
        public List<int> DefaultLayers(int count = 4) => inner.DefaultLayers(count);

        public LoraTrainReport Train(IReadOnlyList<LoraExample> train, IReadOnlyList<LoraExample> eval, LoraTrainOptions options, Action<object> log, CancellationToken cancel)
        {
            var report = inner.Train(train, eval, options, log, cancel);
            // Example ids end in the first 8 characters of their scenario.
            var plain = samples.Where(c => c.Calls is not { Count: > 0 }).Select(c => "-" + c.Scenario[..8]).ToHashSet(StringComparer.Ordinal);
            return report with
            {
                EvalAfter = report.EvalAfter.Select((c, i) => plain.Any(eval[i].Id.EndsWith) ? c with { FirstWrong = 0 } : c).ToList(),
            };
        }
    }

    [Fact]
    public void A_version_that_bakes_tools_never_replaces_one_of_the_whole_prompt_that_became_active_while_it_trained()
    {
        var (template, tokenizer) = Model.Value;
        var prefix = Prefix();
        var t0 = DateTime.UtcNow.AddHours(-1);
        int[] call = tokenizer.EncodeToIds(CallText("get_weather", Args("Paris"))).ToArray();
        var samples = Enumerable.Range(0, 20)
            .Select(i => Candidate(prefix, [("get_weather", Args("Paris"))], i, t0.AddSeconds(i), tokens: call, user: "Weather please")).ToList();
        var promotion = new DynamicPromotion(["get_weather"], new Dictionary<string, long> { ["get_weather"] = 500 }, new HashSet<string> { samples[0].Scenario });
        string root = Path.Combine(_dir.Path, "race", ".adapters", "tiny", DynamicAdapterStore.Folder);
        using var store = new DynamicAdapterStore(root, new DynamicAdapterLimits { Storage = DynamicCandidateStorage.Memory });
        string? wholeVersion = null;
        var trainer = new ScriptedTrainer(10, tokenizer.EncodeToIds("Sorry.").ToArray());
        // Once trained and saved, before it is verified: a peer's version of the whole prompt arrives and is activated.
        var progress = new DynamicBakeProgress
        {
            Phase = phase =>
            {
                if (phase == "verify")
                {
                    wholeVersion = Path.GetFileName(store.NewVersion(prefix.Hash));
                    store.Activate(prefix.Hash, wholeVersion, [BakedTools.WholePrefix], new JsonObject());
                }
            },
        };
        var settings = new DynamicBakeSettings { ContainerDir = "unused", Root = root, StopTokens = new HashSet<int> { End } };
        var o = new StringWriter();
        var outcome = DynamicBake.BakePrefix(settings, store, prefix.Hash, new DynamicBakeModel(template, tokenizer, settings.StopTokens, trainer), o,
            progress, sampled: new DynamicSampled(prefix, samples, promotion));
        Assert.Equal("rejected", outcome.Kind);
        Assert.Contains("a version of the whole prompt, became active while it trained", outcome.Summary);
        Assert.Equal(wholeVersion, store.Active(prefix.Hash)!.Version);
    }

    [Fact]
    public void A_requests_depth_is_its_assistant_turns_and_a_prefix_it_cannot_cover_is_refused()
    {
        static ChatMessage M(string role) => new(role, "x");
        Assert.Equal(0, Amql.Server.DynamicAdapterHost.Turns([M("system"), M("user")]));
        Assert.Equal(1, Amql.Server.DynamicAdapterHost.Turns([M("system"), M("user"), M("assistant"), M("user")]));
        Assert.Equal(2, Amql.Server.DynamicAdapterHost.Turns([M("system"), M("user"), M("assistant"), M("tool"), M("assistant"), M("user")]));
        static bool Shape(int max, params string[] roles) => Amql.Server.DynamicAdapterHost.WholeShape(roles.Select(M).ToList(), max);
        Assert.True(Shape(0, "system", "user"));
        Assert.True(Shape(0, "user"));
        Assert.False(Shape(0, "system", "user", "assistant", "user"));   // deeper than trained
        Assert.True(Shape(1, "system", "user", "assistant", "user"));
        Assert.True(Shape(1, "system", "user", "assistant", "tool", "tool"));
        Assert.False(Shape(1, "system", "user", "assistant", "tool", "assistant", "user"));
        Assert.True(Shape(2, "system", "user", "assistant", "tool", "assistant", "user"));
        Assert.False(Shape(3, "system"));
        Assert.False(Shape(3, "system", "user", "user"));               // shapes never trained
        Assert.False(Shape(3, "system", "user", "system", "user"));
        Assert.False(Shape(3, "system", "user", "tool"));
        Assert.False(Shape(3, "system", "assistant", "user"));
        Assert.False(Shape(3, "system", "user", "assistant"));          // a prefill

        var prefix = Prefix();
        Assert.Null(Amql.Server.DynamicAdapterHost.WholeRefusal(prefix, 2));
        Assert.Contains("2 tools, more than the 1", Amql.Server.DynamicAdapterHost.WholeRefusal(prefix, 1));
        var marked = JsonNode.Parse("""[{"type":"function","function":{"name":"*prefix*","parameters":{"type":"object"}}}]""")!.AsArray();
        Assert.Contains("reserved mark", Amql.Server.DynamicAdapterHost.WholeRefusal(ScenarioHash.Prefix("s", marked), 48));
    }

    [Fact]
    public void A_sample_conversation_goes_one_turn_on_with_each_calls_result_or_the_users_next_message()
    {
        var prefix = Prefix();
        var first = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = "Weather in Paris and Leeds?" });
        var calls = JsonNode.Parse("""
            {"finish_reason":"tool_calls","message":{"role":"assistant","content":"","reasoning_content":"think",
             "tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}},
                           {"id":"c2","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Leeds\"}"}}]}}
            """)!.AsObject();
        var asked = new List<(string? Tool, string About, string Prompt)>();
        var longer = Amql.Server.DynamicAdapterHost.Continue(prefix, first, calls, (tool, about, prompt) =>
        {
            asked.Add((tool, about.ToJsonString(), prompt));
            return tool is null ? null : $"{{\"temp\": {asked.Count}}}";
        })!;
        Assert.Equal(["user", "assistant", "tool", "tool"], longer.Select(m => m!["role"]!.GetValue<string>()));
        Assert.Null(longer[1]!["reasoning_content"]);   // sent back as a client sends it: no reasoning
        Assert.Equal(2, longer[1]!["tool_calls"]!.AsArray().Count);
        Assert.Equal("c2", longer[3]!["tool_call_id"]!.GetValue<string>());
        Assert.Equal("{\"temp\": 2}", longer[3]!["content"]!.GetValue<string>());
        Assert.Equal([("get_weather", "{\"city\":\"Paris\"}"), ("get_weather", "{\"city\":\"Leeds\"}")], asked.Select(a => (a.Tool, a.About)));
        Assert.Contains("Weather in Paris and Leeds?", asked[0].Prompt);
        Assert.Single(first);   // the conversation it came from is unchanged

        var plain = JsonNode.Parse("""{"finish_reason":"stop","message":{"role":"assistant","content":"Sunny."}}""")!.AsObject();
        var follow = Amql.Server.DynamicAdapterHost.Continue(prefix, first, plain, (tool, about, prompt) => tool is null ? "  And tomorrow? " : null)!;
        Assert.Equal(["user", "assistant", "user"], follow.Select(m => m!["role"]!.GetValue<string>()));
        Assert.Equal("And tomorrow?", follow[2]!["content"]!.GetValue<string>());
        Assert.Null(Amql.Server.DynamicAdapterHost.Continue(prefix, first, plain, (_, _, _) => " "));   // nothing written
        Assert.Null(Amql.Server.DynamicAdapterHost.Continue(prefix, first, calls, (_, _, _) => null));
    }

    [Fact]
    public void A_whole_version_serves_a_depth_only_when_it_and_every_depth_below_trained_enough_and_passed()
    {
        static DynamicCallScore Score(bool ok) => new(ok, ok, ok, 1);
        var good = Enumerable.Repeat((Turns: 1, Head: false, Before: Score(false), After: Score(true)), 2)
            .Concat(Enumerable.Repeat((Turns: 2, Head: true, Before: Score(false), After: Score(true)), 2))
            .Concat(Enumerable.Repeat((Turns: 3, Head: false, Before: Score(false), After: Score(false)), 2)).ToList();
        int[] Trained(int d1, int d2, int d3) => [.. Enumerable.Repeat(0, 20), .. Enumerable.Repeat(1, d1), .. Enumerable.Repeat(2, d2), .. Enumerable.Repeat(3, d3)];
        var (max, per) = DynamicBake.TrainedDepth(Trained(10, 10, 10), good, 8, 0.9, 0.9);
        Assert.Equal(2, max);   // depth 3 fails its own gate
        Assert.False(per["3"]!["passed"]!.GetValue<bool>());
        Assert.Equal(0, DynamicBake.TrainedDepth(Trained(5, 10, 10), good, 8, 0.9, 0.9).MaxTurns);   // too few at depth 1 closes the rest
        Assert.Equal(1, DynamicBake.TrainedDepth(Trained(10, 10, 10), good.Where(h => h.Turns != 2).ToList(), 8, 0.9, 0.9).MaxTurns);   // no held-out case
        Assert.Equal(0, DynamicBake.TrainedDepth(Enumerable.Repeat(0, 20).ToList(), [], 8, 0.9, 0.9).MaxTurns);
    }

    [Fact]
    public void Only_a_finished_reply_whose_calls_fit_their_tools_goes_on_to_a_further_turn()
    {
        var prefix = Prefix();
        JsonObject Choice(string json) => JsonNode.Parse(json)!.AsObject();
        Assert.True(Amql.Server.DynamicAdapterHost.Continuable(prefix, Choice("""{"finish_reason":"stop","message":{"content":"Hi."}}""")));
        Assert.False(Amql.Server.DynamicAdapterHost.Continuable(prefix, Choice("""{"finish_reason":"length","message":{"content":"Hi"}}""")));
        Assert.True(Amql.Server.DynamicAdapterHost.Continuable(prefix, Choice("""
            {"finish_reason":"tool_calls","message":{"tool_calls":[{"id":"a","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]}}
            """)));
        Assert.False(Amql.Server.DynamicAdapterHost.Continuable(prefix, Choice("""
            {"finish_reason":"tool_calls","message":{"tool_calls":[{"id":"a","function":{"name":"no_such_tool","arguments":"{}"}}]}}
            """)));
        Assert.False(Amql.Server.DynamicAdapterHost.Continuable(prefix, Choice("""
            {"finish_reason":"tool_calls","message":{"tool_calls":[{"id":"a","function":{"name":7,"arguments":"{}"}}]}}
            """)));

        // Arguments as an object and no id go on; a name that is not text gives nothing rather than throwing.
        var first = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = "Weather?" });
        var objectArgs = Choice("""{"finish_reason":"tool_calls","message":{"content":null,"tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":{"city":"Leeds"}}}]}}""");
        string? seen = null;
        var longer = Amql.Server.DynamicAdapterHost.Continue(prefix, first, objectArgs, (tool, about, _) => { seen = about.ToJsonString(); return "{}"; })!;
        Assert.Equal("{\"city\":\"Leeds\"}", seen);
        Assert.Null(longer[2]!["tool_call_id"]);
        Assert.Null(Amql.Server.DynamicAdapterHost.Continue(prefix, first,
            Choice("""{"finish_reason":"tool_calls","message":{"tool_calls":[{"id":1,"function":{"name":7,"arguments":"{}"}}]}}"""), (_, _, _) => "{}"));
    }

    [Fact]
    public void A_whole_prefix_with_no_tool_is_decided_by_its_tail_alone()
    {
        var none = DynamicRates.Of([]);
        var good = DynamicRates.Of(Enumerable.Repeat(new DynamicCallScore(true, true, true, 0), 10).ToList());
        var bad = DynamicRates.Of(Enumerable.Repeat(new DynamicCallScore(false, false, false, 0), 10).ToList());
        Assert.False(DynamicBake.Gate(none, good, 0.9, 0.9).Passed);   // a tool prefix must verify its calls
        Assert.True(DynamicBake.Gate(none, good, 0.9, 0.9, needHead: false).Passed);
        Assert.False(DynamicBake.Gate(none, bad, 0.9, 0.9, needHead: false).Passed);
    }

    [Fact]
    public void An_active_version_of_the_whole_prefix_is_up_to_date_for_any_of_its_tools()
    {
        var prefix = Prefix();
        var entry = new DynamicAdapterEntry(prefix.Hash, "v0001", "dir", [BakedTools.Token(prefix.Hash, BakedTools.WholePrefix)], null);
        Assert.True(DynamicBake.UpToDate(entry, ["get_weather"]));
        Assert.False(DynamicBake.UpToDate(entry with { BakedTools = ["get_weather"] }, ["get_time"]));
    }

    [Fact]
    public void Example_turns_are_the_first_user_message_of_each_record_from_a_local_file_or_folder()
    {
        string folder = Path.Combine(_dir.Path, "examples");
        Directory.CreateDirectory(Path.Combine(folder, "more"));
        File.WriteAllLines(Path.Combine(folder, "chat.jsonl"),
        [
            """{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Name three rivers in Spain."},{"role":"assistant","content":"Ebro, Tajo, Duero."}]}""",
            """{"conversations":[{"from":"human","value":"Write a haiku about frost."},{"from":"gpt","value":"..."}]}""",
            """{"messages":[{"role":"user","content":"Hi"}]}""",
            """{"messages":[{"role":"user","content":"Name three rivers in Spain."}]}""",
            """{"prompt":"Summarise the plot of Hamlet in two lines."}""",
            """{"messages":"not a chat"}""",
        ]);
        File.WriteAllText(Path.Combine(folder, "more", "notes.csv"), "instruction,output\n\"Convert 5 miles to km.\",8\n");
        File.WriteAllText(Path.Combine(folder, "README.md"), "# not data");
        var pool = DynamicExampleTurns.Load(folder, 1000, 1000, 1);
        Assert.Equal(
            ["Convert 5 miles to km.", "Name three rivers in Spain.", "Summarise the plot of Hamlet in two lines.", "Write a haiku about frost."],
            pool.Order(StringComparer.Ordinal).ToList());
        Assert.Equal(2, DynamicExampleTurns.Draw(pool, 2, new Random(3)).Distinct().Count());
        Assert.Equal(4, DynamicExampleTurns.Draw(pool, 10, new Random(3)).Count);
        Assert.Equal(2, DynamicExampleTurns.Load(folder, 1000, 2, 1).Count);   // the reservoir keeps at most that many
        Assert.Throws<FileNotFoundException>(() => DynamicExampleTurns.Load(Path.Combine(_dir.Path, "empty-folder-" + Guid.NewGuid().ToString("N")[..6]), 10, 10, 1));
    }

    private sealed class RecordingTrainer(IDynamicBakeTrainer inner) : IDynamicBakeTrainer
    {
        public List<LoraExample> TrainSeen { get; } = [];
        public List<LoraExample> EvalSeen { get; } = [];
        public string Describe => inner.Describe;
        public string ContainerModel => inner.ContainerModel;
        public List<int> DefaultLayers(int count = 4) => inner.DefaultLayers(count);

        LoraTrainReport IDynamicBakeTrainer.Train(IReadOnlyList<LoraExample> train, IReadOnlyList<LoraExample> eval, LoraTrainOptions options,
            Action<object> log, CancellationToken cancel)
        {
            TrainSeen.AddRange(train);
            EvalSeen.AddRange(eval);
            return inner.Train(train, eval, options, log, cancel);
        }
    }

    [Theory]
    [InlineData("[\"a\", \"b\", \"a\", \" \", \"c\"]", 5, new[] { "a", "b", "c" })]
    [InlineData("Here you are:\n```json\n[\"one\", \"two\"]\n```", 1, new[] { "one" })]
    [InlineData("no array at all", 3, new string[0])]
    [InlineData("[\"unclosed\"", 3, new string[0])]
    [InlineData("[1, {\"x\": 2}, \"kept\"]", 3, new[] { "kept" })]
    public void A_writers_answer_gives_the_distinct_strings_of_its_array(string text, int count, string[] expected) =>
        Assert.Equal(expected, Amql.Server.DynamicAdapterHost.WrittenMessages(text, count));

    [Fact]
    public void A_writer_is_shown_the_system_prompt_cut_to_its_limit_every_tool_and_the_chosen_tools_definition()
    {
        var prefix = Prefix() with { System = new string('s', Amql.Server.DynamicAdapterHost.WriterSystemChars + 50) };
        string asked = Amql.Server.DynamicAdapterHost.WriterPrompt(prefix, "get_weather", 7);
        Assert.Contains(new string('s', Amql.Server.DynamicAdapterHost.WriterSystemChars) + "\n[...]", asked);
        Assert.DoesNotContain(new string('s', Amql.Server.DynamicAdapterHost.WriterSystemChars + 1), asked);
        foreach (string name in prefix.ToolNames)
        {
            Assert.Contains("- " + name, asked);
        }
        Assert.Contains("needs the tool `get_weather`", asked);
        Assert.Contains("\"name\":\"get_weather\"", asked);
        Assert.Contains("JSON array of 7 strings", asked);
        Assert.Contains("that need no tool", Amql.Server.DynamicAdapterHost.WriterPrompt(Prefix(), null, 3));
    }
    [Fact]
    public void A_split_grouped_by_tool_holds_cases_out_of_a_tool_whose_calls_spread_over_many_shapes()
    {
        var prefix = Prefix();
        var t0 = DateTime.UtcNow.AddHours(-1);
        // Ten calls in ten argument shapes: by scenario none has three, so nothing is held out.
        var spread = Enumerable.Range(0, 10).Select(i => Candidate(prefix, [("get_weather", Args("Paris", i % 2 == 0 ? null : i))], i, t0.AddSeconds(i))).ToList();
        spread.AddRange(Enumerable.Range(0, 8).Select(i => Candidate(prefix, [("get_weather", new JsonObject { ["city"] = "Leeds", [$"x{i}"] = i })], 10 + i, t0.AddSeconds(10 + i))));
        Assert.Empty(DynamicBake.Split(spread, 0.2, 24).Holdout.Where(c => spread.Count(o => o.Scenario == c.Scenario) < 3));
        var (train, held) = DynamicBake.Split(spread, 0.2, int.MaxValue, c => DynamicBake.SingleCallTool(c.Label, c.Calls) ?? "tail");
        Assert.Equal(4, held.Count);   // ceil(0.2 x 18)
        Assert.Equal(14, train.Count);
        Assert.Equal(held, DynamicBake.Split(spread, 0.2, int.MaxValue, c => DynamicBake.SingleCallTool(c.Label, c.Calls) ?? "tail").Holdout);   // the same every run
    }

    [Fact]
    public void A_samples_kwargs_carry_the_requests_variables_and_its_thinking()
    {
        using var doc = global::System.Text.Json.JsonDocument.Parse("{\"reasoning_effort\":\"high\",\"tone\":{\"x\":1}}");
        var variables = doc.RootElement.EnumerateObject().ToDictionary(p => p.Name, p => p.Value.Clone());
        Assert.Equal("{\"reasoning_effort\":\"high\",\"tone\":{\"x\":1},\"enable_thinking\":true}",
            Amql.Server.DynamicAdapterHost.SampleKwargs(true, variables).ToJsonString());
        Assert.Equal("{\"enable_thinking\":false}", Amql.Server.DynamicAdapterHost.SampleKwargs(false, new Dictionary<string, global::System.Text.Json.JsonElement>()).ToJsonString());
    }
}
