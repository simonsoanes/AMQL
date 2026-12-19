using System.Net;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.DynamicAdapters;
using Amql.Server;
using Amql.Vindex3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// Dynamic adapters on amql-server (docs/server.md, "Dynamic adapters"): the call check and the shrunk tools the
/// server and the bake share; the settings; tool requests recorded as candidates beside the model's manually
/// maintained adapters, which they leave alone; and, on the GPU, an active version served per request with the
/// baked tools' schemas out of the prompt, its LoRA run on its own sequence and its KV state kept apart.
/// </summary>
[Collection("gpu")]
public sealed class DynamicAdapterServerTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private static bool Gpu()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    // Whether the native library has the per-sequence LoRA seam (a build older than it serves no dynamic adapter).
    private static bool SeamBuilt()
    {
        string file = Path.Combine(AppContext.BaseDirectory, "amql_cuda.dll");
        return File.Exists(file) && NativeLibrary.TryLoad(file, out var lib) && NativeLibrary.TryGetExport(lib, "amqe_lora_add", out _);
    }

    // ── the call check ───────────────────────────────────────────────

    private static string? Check(string schema, string arguments)
    {
        using var doc = JsonDocument.Parse(schema);
        return ToolCallCheck.Problem(doc.RootElement, arguments);
    }

    private const string Weather = """
        {"type":"object","properties":{
          "city":{"type":"string","minLength":2,"maxLength":40},
          "unit":{"type":"string","enum":["c","f"]},
          "days":{"type":"integer","minimum":1,"maximum":7},
          "tags":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":2},
          "when":{"anyOf":[{"type":"string"},{"type":"null"}]},
          "pick":{"oneOf":[{"type":"integer"},{"type":"number","minimum":10}]},
          "kind":{"const":"forecast"},
          "either":{"type":["string","boolean"]}},
         "required":["city"],"additionalProperties":false}
        """;

    [Theory]
    [InlineData("""{"city":"Leeds"}""")]
    [InlineData("""{"city":"Leeds","unit":"c","days":3,"tags":["a"],"when":null,"kind":"forecast","either":true}""")]
    [InlineData("""{"city":"Leeds","days":3.0,"pick":2}""")]
    [InlineData("""{"city":"Leeds","pick":12.5}""")]
    public void A_call_the_schema_allows_passes(string arguments) =>
        Assert.Null(Check(Weather, arguments));

    [Fact]
    public void Keywords_the_check_does_not_read_are_ignored() =>
        Assert.Null(Check("""{"type":"object","format":"x","properties":{"p":{"type":"string","pattern":"^z$","format":"date"}}}""", """{"p":"a"}"""));

    [Theory]
    [InlineData("""{"unit":"c"}""", "required")]
    [InlineData("""{"city":"L"}""", "fewer than 2")]
    [InlineData("""{"city":"Leeds","unit":"k"}""", "not one of")]
    [InlineData("""{"city":"Leeds","days":0}""", "minimum")]
    [InlineData("""{"city":"Leeds","days":2.5}""", "not integer")]
    [InlineData("""{"city":"Leeds","tags":[]}""", "fewer than 1")]
    [InlineData("""{"city":"Leeds","tags":["a",1]}""", "not string")]
    [InlineData("""{"city":"Leeds","when":3}""", "anyOf")]
    [InlineData("""{"city":"Leeds","pick":12}""", "oneOf")]
    [InlineData("""{"city":"Leeds","kind":"now"}""", "constant")]
    [InlineData("""{"city":"Leeds","either":1}""", "string or boolean")]
    [InlineData("""{"city":"Leeds","extra":1}""", "not a parameter")]
    [InlineData("""["Leeds"]""", "not an object")]
    [InlineData("""{"city":""", "not JSON")]
    public void A_call_the_schema_does_not_allow_is_a_problem(string arguments, string why)
    {
        string? problem = Check(Weather, arguments);
        Assert.NotNull(problem);
        Assert.Contains(why, problem);
    }

    [Fact]
    public void A_call_is_checked_against_its_tool_and_an_unknown_tool_is_a_problem()
    {
        var tools = JsonNode.Parse("""[{"type":"function","function":{"name":"weather","parameters":""" + Weather + "}}," + """
             {"name":"bare","parameters":{"type":"object","properties":{"n":{"type":"number"}}}},
             {"type":"function","function":{"name":"free"}}]
            """)!.AsArray();
        Assert.Null(ToolCallCheck.Problem(tools, "weather", """{"city":"Leeds"}"""));
        Assert.NotNull(ToolCallCheck.Problem(tools, "weather", """{"city":3}"""));
        Assert.Null(ToolCallCheck.Problem(tools, "bare", """{"n":1}"""));
        Assert.NotNull(ToolCallCheck.Problem(tools, "bare", """{"n":"one"}"""));
        Assert.Null(ToolCallCheck.Problem(tools, "free", """{"anything":[1,2]}"""));
        Assert.Null(ToolCallCheck.Problem(tools, "free", ""));
        Assert.NotNull(ToolCallCheck.Problem(tools, "free", "[]"));
        Assert.Contains("not one of the tools", ToolCallCheck.Problem(tools, "missing", "{}"));
    }

    // ── the shrunk tools ─────────────────────────────────────────────

    [Theory]
    [InlineData(null, "")]
    [InlineData("  \n ", "")]
    [InlineData("Get the weather.", "Get the weather.")]
    [InlineData("Get the   weather\tnow. Uses a live service.", "Get the weather now.")]
    [InlineData("  First line\nsecond line", "First line")]
    [InlineData("Version 1.5 of the tool", "Version 1.5 of the tool")]
    public void A_description_is_cut_to_one_line(string? description, string expected) =>
        Assert.Equal(expected, PrefixShrink.OneLine(description));

    [Fact]
    public void A_long_description_is_cut_at_its_limit()
    {
        string line = PrefixShrink.OneLine(new string('x', 400));
        Assert.Equal(PrefixShrink.MaxDescription, line.Length);
    }

    [Fact]
    public void Baked_tools_lose_their_schemas_and_the_rest_are_kept_whole_in_order()
    {
        var prefix = ScenarioHash.Prefix("sys", Tools());
        var shrunk = PrefixShrink.Tools(prefix.Tools, ["get_weather"]);
        Assert.Equal(prefix.ToolNames, shrunk.Select(t => ScenarioHash.ToolName(t)!));
        var weather = shrunk.Single(t => ScenarioHash.ToolName(t) == "get_weather")!;
        Assert.Equal("""{"type":"function","function":{"name":"get_weather","description":"Get the weather for a city."}}""", weather.ToJsonString());
        var add = shrunk.Single(t => ScenarioHash.ToolName(t) == "add")!;
        Assert.True(JsonNode.DeepEquals(add, prefix.Tools.Single(t => ScenarioHash.ToolName(t) == "add")));
        Assert.True(JsonNode.DeepEquals(prefix.Tools, PrefixShrink.Tools(prefix.Tools, [])));
    }

    // ── settings ─────────────────────────────────────────────────────

    [Fact]
    public void A_models_dynamic_adapter_mode_goes_through_its_settings()
    {
        var spec = new ConfiguredModel("m", "/models/m", null, new ModelDefaults { DynamicAdapters = "record" });
        using var doc = JsonDocument.Parse(ServerConfig.ToJson(spec, out _).ToJsonString());
        Assert.Equal("record", ServerConfig.ParseModel(doc.RootElement, "test", "/", null).Defaults.DynamicAdapters);
        using var bad = JsonDocument.Parse("""{"path":"/m","dynamic_adapters":"always"}""");
        Assert.Throws<InvalidDataException>(() => ServerConfig.ParseModel(bad.RootElement, "test", "/", null));
        Assert.Equal(DynamicAdapterMode.On, DynamicAdapterHost.ModeOf("ON"));
        Assert.Null(DynamicAdapterHost.ModeOf("sometimes"));
    }

    [Fact]
    public void A_models_store_is_beside_its_adapters_or_where_the_settings_say()
    {
        string store = Path.Combine(_dir.Path, "store");
        Assert.Equal(Path.Combine(store, ".adapters", "a_b", "dynamic-adapters"),
            DynamicAdapterHost.RootFor(new ServerSettings { ModelStore = store }, "a/b"));
        Assert.Equal(Path.Combine(_dir.Path, "dyn", "a_b"),
            DynamicAdapterHost.RootFor(new ServerSettings { ModelStore = store, DynamicAdapters = new() { Dir = Path.Combine(_dir.Path, "dyn") } }, "a/b"));
        Assert.Equal(Path.Combine(_dir.Path, "state", "a_b"),
            DynamicAdapterHost.RootFor(new ServerSettings { DynamicAdapters = new() { StateRoot = Path.Combine(_dir.Path, "state") } }, "a/b"));
    }

    [Fact]
    public void Recorded_messages_read_back_as_the_same_messages()
    {
        var messages = JsonNode.Parse("""
            [{"role":"user","content":"weather in Leeds?"},
             {"role":"assistant","content":"","reasoning_content":"look it up","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Leeds\"}"}}]},
             {"role":"tool","content":"rain","tool_call_id":"call_1","name":"get_weather"},
             {"role":"assistant","content":"It rains."}]
            """)!.AsArray();
        using var doc = JsonDocument.Parse(messages.ToJsonString());
        var read = doc.RootElement.EnumerateArray().Select((m, i) => ServerApp.ChatMessageFrom(m, $"m[{i}]")).ToList();
        var json = DynamicTurn.MessagesJson(read);
        Assert.Equal(JsonValueKind.Object, json[1]!["tool_calls"]![0]!["function"]!["arguments"]!.GetValueKind());
        using var again = JsonDocument.Parse(json.ToJsonString());
        var back = again.RootElement.EnumerateArray().Select((m, i) => ServerApp.ChatMessageFrom(m, $"m[{i}]")).ToList();
        Assert.Equal(DynamicTurn.MessagesJson(read).ToJsonString(), DynamicTurn.MessagesJson(back).ToJsonString());
        Assert.Equal("call_1", back[2].CallId);
        Assert.Equal("look it up", back[1].Reasoning);
    }

    // ── the server ───────────────────────────────────────────────────

    private const string SystemPrompt = "You are a test assistant. Answer briefly.";

    private static JsonArray Tools() => JsonNode.Parse("""
        [{"type":"function","function":{"name":"get_weather","description":"Get the weather for a city. It reads a live service and may be slow.",
          "parameters":{"type":"object","properties":{
            "city":{"type":"string","description":"The city's name, as people write it, for example Leeds or Paris."},
            "unit":{"type":"string","enum":["celsius","fahrenheit"],"description":"The temperature unit to answer in."},
            "days":{"type":"integer","minimum":1,"maximum":7,"description":"How many days of forecast to give, from today."}},
           "required":["city"],"additionalProperties":false}}},
         {"type":"function","function":{"name":"add","description":"Add two numbers.",
          "parameters":{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}},"required":["a","b"]}}}]
        """)!.AsArray();

    private sealed class Served : IAsyncDisposable
    {
        public required WebApplication App { get; init; }
        public required HttpClient Http { get; init; }
        public required ModelRegistry Registry { get; init; }
        public required ServerSettings Settings { get; init; }

        public async ValueTask DisposeAsync()
        {
            Http.Dispose();
            await App.DisposeAsync();
            await Registry.DisposeAsync();
        }
    }

    private string Engine()
    {
        string lm = Path.Combine(_dir.Path, "engine");
        if (!Directory.Exists(lm))
        {
            ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine"), lm, "qwen-lm-engine");
        }
        return lm;
    }

    private string Store => Path.Combine(_dir.Path, "store");

    private async Task<Served> Start(DynamicAdapterSettings dynamic, params (string Id, string? Mode)[] models)
    {
        string lm = Engine();
        var settings = new ServerSettings(DefaultMaxTokens: 8) { ModelStore = Store, DynamicAdapters = dynamic };
        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        var app = ServerApp.Build(registry, settings);
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        var http = new HttpClient { BaseAddress = new Uri(url) };
        foreach (var (id, mode) in models)
        {
            var spec = new JsonObject { ["path"] = lm, ["adapters"] = new JsonArray(), ["load"] = true };
            if (mode is not null)
            {
                spec["dynamic_adapters"] = mode;
            }
            using var put = await http.PutAsync($"/v1/models/{id}", new StringContent(spec.ToJsonString(), Encoding.UTF8, "application/json"));
            Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        }
        return new Served { App = app, Http = http, Registry = registry, Settings = settings };
    }

    private static JsonObject Ask(string model, JsonArray? tools, string system = SystemPrompt, string user = "What is the weather in Leeds?",
        int maxTokens = 8, double temperature = 0, int seed = 1, JsonObject? extra = null)
    {
        var o = new JsonObject
        {
            ["model"] = model,
            ["max_tokens"] = maxTokens,
            ["temperature"] = temperature,
            ["seed"] = seed,
            ["logprobs"] = true,
            ["top_logprobs"] = 5,
            ["return_tokens_as_token_ids"] = true,
            ["chat_template_kwargs"] = new JsonObject { ["enable_thinking"] = false },
            ["messages"] = new JsonArray(
                new JsonObject { ["role"] = "system", ["content"] = system },
                new JsonObject { ["role"] = "user", ["content"] = user }),
        };
        if (tools is not null)
        {
            o["tools"] = tools.DeepClone();
        }
        foreach (var (k, v) in extra ?? [])
        {
            o[k] = v?.DeepClone();
        }
        return o;
    }

    private static async Task<JsonObject> Chat(Served s, JsonObject request)
    {
        using var r = await s.Http.PostAsync("/v1/chat/completions", new StringContent(request.ToJsonString(), Encoding.UTF8, "application/json"));
        string text = await r.Content.ReadAsStringAsync();
        Assert.True(r.StatusCode == HttpStatusCode.OK, text);
        return JsonNode.Parse(text)!.AsObject();
    }

    private static async Task<JsonObject> Status(Served s, string model) =>
        JsonNode.Parse(await s.Http.GetStringAsync($"/v1/models/{model}/dynamic-adapters"))!.AsObject();

    private static int PromptTokens(JsonObject r) => r["usage"]!["prompt_tokens"]!.GetValue<int>();

    private static int Cached(JsonObject r) => r["usage"]!["prompt_tokens_details"]!["cached_tokens"]!.GetValue<int>();

    // The first position's five most likely tokens and their logprobs.
    private static (string Token, float Logprob)[] First(JsonObject r) =>
        r["choices"]![0]!["logprobs"]!["content"]![0]!["top_logprobs"]!.AsArray()
            .Select(t => (t!["token"]!.GetValue<string>(), t["logprob"]!.GetValue<float>())).ToArray();

    private static string Reply(JsonObject r) =>
        string.Join(" ", r["choices"]![0]!["logprobs"]!["content"]!.AsArray().Select(t => t!["token"]!.GetValue<string>()));

    private string Root(string id) => DynamicAdapterHost.RootFor(new ServerSettings { ModelStore = Store }, id);

    private static List<string> CandidateFiles(string root) =>
        Directory.Exists(Path.Combine(root, "candidates"))
            ? Directory.EnumerateFiles(Path.Combine(root, "candidates"), "*.jsonl", SearchOption.AllDirectories).ToList()
            : [];

    [Fact]
    public async Task A_tool_request_is_recorded_as_a_candidate_and_one_that_cannot_be_served_adapted_is_not()
    {
        await using var s = await Start(new DynamicAdapterSettings { Mode = DynamicAdapterMode.Record }, ("rec", null));
        string root = Root("rec");
        var prefix = ScenarioHash.Prefix(SystemPrompt, Tools());

        // A random model's reply ends of its own accord now and then: sampled until one does.
        JsonObject? ended = null;
        int seed;
        for (seed = 0; seed < 40 && ended is null; seed++)
        {
            var r = await Chat(s, Ask("rec", Tools(), maxTokens: 300, temperature: 1, seed: seed));
            if (r["choices"]![0]!["finish_reason"]!.GetValue<string>() is "stop" or "tool_calls")
            {
                ended = r;
            }
        }
        Assert.True(ended is not null, "no reply ended of its own accord in 40 tries");
        var status = await Status(s, "rec");
        Assert.Equal("record", status["mode"]!.GetValue<string>());
        Assert.False(status["serving"]!.GetValue<bool>());
        Assert.Equal(1, status["stats"]!["recorded"]!.GetValue<long>());
        Assert.Equal(seed - 1, status["stats"]!["skipped"]!.AsObject().Sum(k => k.Value!.GetValue<long>()));
        Assert.Null(ended!["dynamic_adapter"]);

        var files = CandidateFiles(root);
        string file = Assert.Single(files);
        Assert.Equal(Path.Combine(root, "candidates", prefix.Hash), Path.GetDirectoryName(Path.GetDirectoryName(file)));
        Assert.True(File.Exists(Path.Combine(root, "candidates", prefix.Hash, "prefix.json")));
        var candidate = DynamicAdapterStore.ReadFrom(root, prefix.Hash).Single();
        Assert.Equal(Path.GetFileName(Path.GetDirectoryName(file)), candidate.Scenario);
        var calls = ended["choices"]![0]!["message"]!["tool_calls"]?.AsArray() ?? [];
        Assert.Equal(calls.Count, candidate.Calls!.Count);
        if (calls.Count == 0)
        {
            Assert.Equal(ScenarioHash.ReplyLabel, candidate.Label);
        }
        var user = Assert.Single(candidate.Messages);   // the system prompt is the prefix's, not the candidate's
        Assert.Equal("user", user!["role"]!.GetValue<string>());
        Assert.Equal(ended["usage"]!["completion_tokens"]!.GetValue<int>(), candidate.ReplyTokens!.Length);
        Assert.Equal(candidate.ReplyTokens.Length, candidate.CompletionTokens);
        Assert.Equal(PromptTokens(ended), candidate.PromptTokens);
        Assert.False(candidate.Extra!["thinking"]!.GetValue<bool>());
        Assert.False(candidate.Extra["adapted"]!.GetValue<bool>());
        Assert.False(candidate.Extra["control"]!.GetValue<bool>());
        Assert.Null(candidate.Extra["version"]);
        Assert.Equal(PromptTokens(ended), candidate.Extra["full_prompt_tokens"]!.GetValue<int>());
        Assert.Equal(JsonValueKind.Object, candidate.Extra["variables"]!.GetValueKind());
        if (calls.Count == 0)
        {
            Assert.NotNull(candidate.Extra["stop_token"]);   // the token it ended on, which reply_tokens leaves out
        }

        // Nothing is recorded for a forced call, an output format, a request with no tools or one with a stop string.
        await Chat(s, Ask("rec", Tools(), maxTokens: 300, temperature: 1, seed: seed - 1, extra: new JsonObject { ["tool_choice"] = "required" }));
        await Chat(s, Ask("rec", Tools(), maxTokens: 300, temperature: 1, seed: seed - 1,
            extra: new JsonObject { ["response_format"] = new JsonObject { ["type"] = "json_object" } }));
        await Chat(s, Ask("rec", null, maxTokens: 300, temperature: 1, seed: seed - 1));
        var after = await Status(s, "rec");
        Assert.Equal(1, after["stats"]!["recorded"]!.GetValue<long>());
        Assert.Single(CandidateFiles(root));
        Assert.Equal(DynamicAdapterStore.ReadFrom(root, prefix.Hash).Count(), 1);
    }

    [Fact]
    public async Task The_manual_adapters_list_and_sweep_leave_the_dynamic_folder_alone()
    {
        await using var s = await Start(new DynamicAdapterSettings { Mode = DynamicAdapterMode.Record }, ("rec", null));
        string root = Root("rec");
        await Chat(s, Ask("rec", Tools()));   // opens the store
        Assert.True(Directory.Exists(root));
        string marker = Path.Combine(root, "candidates", "keep.txt");
        File.WriteAllText(marker, "x");

        var listed = JsonNode.Parse(await s.Http.GetStringAsync("/v1/models/rec/adapters"))!;
        Assert.Empty(listed["lora"]!.AsArray());
        Assert.Empty(listed["entail"]!.AsArray());

        if (Gpu())
        {
            // A LoRA sent as a zip and taken away: the sweep deletes its upload, never the dynamic folder.
            using var container = Vindex3Container.Open(Engine());
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store);
            string lora = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "facts"), AdapterHotSwapTests.Targets(plan, store), 1.0, 5);
            string zip = Path.Combine(_dir.Path, "facts.zip");
            System.IO.Compression.ZipFile.CreateFromDirectory(lora, zip);
            using var content = new ByteArrayContent(await File.ReadAllBytesAsync(zip));
            content.Headers.ContentType = new System.Net.Http.Headers.MediaTypeHeaderValue("application/zip");
            using (var put = await s.Http.PutAsync("/v1/models/rec/adapters/facts?kind=lora", content))
            {
                Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
            }
            string adapters = Path.GetDirectoryName(root)!;
            Assert.Single(Directory.GetDirectories(adapters, "facts@*"));
            using (var delete = await s.Http.DeleteAsync("/v1/models/rec/adapters/facts"))
            {
                Assert.True(delete.IsSuccessStatusCode, await delete.Content.ReadAsStringAsync());
            }
            Assert.Empty(Directory.GetDirectories(adapters, "facts@*"));
        }
        Assert.True(File.Exists(marker));
        Assert.True(Directory.Exists(Path.Combine(root, "adapters")));
    }

    // Makes a random LoRA over every site of the fixture the active version of the prefix, baking get_weather.
    private void Activate(string root, DynamicPrefix prefix, double scale = 60)
    {
        using var container = Vindex3Container.Open(Engine());
        using var operands = container.CreateOperandStore();
        var plan = Planner.Plan(container, container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, operands);
        var targets = AdapterHotSwapTests.Targets(plan, operands);
        Assert.All(targets, t => Assert.True(LoraSites.LayerOf(plan, t.Item1 + "/" + t.Item2) >= 0, $"{t.Item2} is no LoRA site"));
        using var store = new DynamicAdapterStore(root);
        string dir = store.NewVersion(prefix.Hash);
        AdapterHotSwapTests.WriteLora(dir, targets, scale, 11);
        store.Activate(prefix.Hash, Path.GetFileName(dir), ["get_weather"], new JsonObject { ["note"] = "test" });
    }

    [Fact]
    public async Task An_active_version_serves_its_prefix_with_a_shorter_prompt_on_its_own_sequence()
    {
        if (!Gpu())
        {
            return;
        }
        // A native build without the seam fails here rather than passing without its assertions.
        Assert.True(SeamBuilt(), "amql_cuda.dll has no amqe_lora_add: rebuild native/amql_cuda");
        await using var s = await Start(new DynamicAdapterSettings { Mode = DynamicAdapterMode.Record, Control = 0 }, ("on", "on"), ("off", "off"));
        var prefix = ScenarioHash.Prefix(SystemPrompt, Tools());
        Activate(Root("on"), prefix);
        using (var refresh = await s.Http.PostAsync("/v1/models/on/dynamic-adapters/refresh", null))
        {
            string text = await refresh.Content.ReadAsStringAsync();
            Assert.True(refresh.IsSuccessStatusCode, text);
            var status = JsonNode.Parse(text)!;
            Assert.True(status["serving"]!.GetValue<bool>(), text);
            var active = status["prefixes"]!.AsArray().Single(p => p!["hash"]!.GetValue<string>() == prefix.Hash)!["active"]!;
            Assert.True(active["loaded"]!.GetValue<bool>(), text);
            Assert.Equal("v0001", active["version"]!.GetValue<string>());
        }

        // Adapted: the baked tool's schema is out of the prompt, by exactly the reported saving.
        var adapted = await Chat(s, Ask("on", Tools()));
        Assert.Equal(prefix.Hash, adapted["dynamic_adapter"]!["prefix"]!.GetValue<string>());
        Assert.Equal("v0001", adapted["dynamic_adapter"]!["version"]!.GetValue<string>());
        int saved = adapted["usage"]!["prompt_tokens_details"]!["dynamic_saved_tokens"]!.GetValue<int>();
        Assert.True(saved > 0);
        var full = await Chat(s, Ask("off", Tools()));
        Assert.Null(full["dynamic_adapter"]);
        Assert.Equal(PromptTokens(full), PromptTokens(adapted) + saved);

        // The LoRA ran: the same shrunk prompt without it gives other logits.
        var shrunk = PrefixShrink.Tools(prefix.Tools, ["get_weather"]);
        var plain = await Chat(s, Ask("off", shrunk));
        Assert.Equal(PromptTokens(adapted), PromptTokens(plain));
        float moved = First(adapted).Zip(First(plain), (a, b) => a.Token == b.Token ? Math.Abs(a.Logprob - b.Logprob) : float.PositiveInfinity).Max();
        Assert.True(moved > 1e-3, $"the adapter did not change the first token's distribution ({moved})");

        // The same adapted request again reuses its own kept state ...
        var again = await Chat(s, Ask("on", Tools()));
        Assert.True(Cached(again) > 0, again.ToJsonString());
        Assert.Equal(Reply(adapted), Reply(again));
        // ... and an unadapted request with the very same tokens does not: it reads its prompt with the weights alone.
        var sameTokens = await Chat(s, Ask("on", shrunk));
        Assert.Null(sameTokens["dynamic_adapter"]);
        Assert.Equal(PromptTokens(adapted), PromptTokens(sameTokens));
        Assert.Equal(0, Cached(sameTokens));
        Assert.Equal(Reply(plain), Reply(sameTokens));
        Assert.True(First(plain).Zip(First(sameTokens), (a, b) => Math.Abs(a.Logprob - b.Logprob)).Max() < 1e-3);
        // A base request after it does reuse the base state.
        Assert.True(Cached(await Chat(s, Ask("on", shrunk))) > 0);

        // Together in one batch, an adapted reply and an unadapted one each answer as alone.
        var other = Ask("on", Tools(), system: "You are another assistant entirely.", user: "Add 2 and 3.");
        string aloneOther = Reply(await Chat(s, other));
        var both = await Task.WhenAll(Chat(s, Ask("on", Tools(), user: "Weather in Paris?")), Chat(s, other));
        Assert.NotNull(both[0]["dynamic_adapter"]);
        Assert.Null(both[1]["dynamic_adapter"]);
        string aloneAdapted = Reply(await Chat(s, Ask("on", Tools(), user: "Weather in Paris?")));
        Assert.Equal(aloneAdapted, Reply(both[0]));
        Assert.Equal(aloneOther, Reply(both[1]));

        var status2 = await Status(s, "on");
        Assert.True(status2["stats"]!["adapted"]!.GetValue<long>() >= 4);
        Assert.Equal(1, status2["stats"]!["loaded_loras"]!.GetValue<int>());

        // Deactivated: served as before.
        using (var delete = await s.Http.DeleteAsync($"/v1/models/on/dynamic-adapters/{prefix.Hash}"))
        {
            Assert.True(delete.IsSuccessStatusCode, await delete.Content.ReadAsStringAsync());
        }
        var after = await Chat(s, Ask("on", Tools()));
        Assert.Null(after["dynamic_adapter"]);
        Assert.Equal(PromptTokens(full), PromptTokens(after));
        using (var missing = await s.Http.DeleteAsync($"/v1/models/on/dynamic-adapters/{prefix.Hash}"))
        {
            Assert.Equal(HttpStatusCode.NotFound, missing.StatusCode);
        }
    }

    [Fact]
    public async Task A_refresh_loads_the_active_version_on_the_device_and_a_deactivated_one_stops_serving()
    {
        if (!Gpu())
        {
            return;
        }
        await using var s = await Start(new DynamicAdapterSettings { Mode = DynamicAdapterMode.On }, ("on", null));
        var before = await Status(s, "on");
        Assert.True(before["serving"]!.GetValue<bool>(), before.ToJsonString());
        Assert.Empty(before["prefixes"]!.AsArray());

        var prefix = ScenarioHash.Prefix(SystemPrompt, Tools());
        Activate(Root("on"), prefix);
        using (var refresh = await s.Http.PostAsync("/v1/models/on/dynamic-adapters/refresh", null))
        {
            string text = await refresh.Content.ReadAsStringAsync();
            Assert.True(refresh.IsSuccessStatusCode, text);
            var listed = JsonNode.Parse(text)!;
            var p = Assert.Single(listed["prefixes"]!.AsArray())!;
            Assert.Equal(prefix.Hash, p["hash"]!.GetValue<string>());
            Assert.True(p["active"]!["loaded"]!.GetValue<bool>(), text);
            Assert.Null(p["active"]!["error"]);
            Assert.Equal(new[] { "get_weather" }, p["active"]!["baked_tools"]!.AsArray().Select(t => t!.GetValue<string>()));
            Assert.Equal("test", p["active"]!["info"]!["note"]!.GetValue<string>());
            Assert.Equal(1, listed["stats"]!["loaded_loras"]!.GetValue<int>());
        }
        var host = s.Registry.Find("on")!.Host!;
        Assert.Single(host.Generator!.Batch!.Engine.Loras);

        // A refresh with nothing changed loads nothing again.
        using (await s.Http.PostAsync("/v1/models/on/dynamic-adapters/refresh", null))
        {
        }
        Assert.Single(host.Generator!.Batch!.Engine.Loras);

        using (var delete = await s.Http.DeleteAsync($"/v1/models/on/dynamic-adapters/{prefix.Hash}?candidates=true"))
        {
            string text = await delete.Content.ReadAsStringAsync();
            Assert.True(delete.IsSuccessStatusCode, text);
            var listed = JsonNode.Parse(text)!;
            Assert.True(listed["changed"]!["deactivated"]!.GetValue<bool>());
            Assert.All(listed["prefixes"]!.AsArray(), p => Assert.Null(p!["active"]));
        }
        using var bad = await s.Http.DeleteAsync("/v1/models/on/dynamic-adapters/not..a..hash");
        Assert.Equal(HttpStatusCode.BadRequest, bad.StatusCode);
    }

    [Fact]
    public async Task With_a_control_fraction_of_one_every_request_is_served_as_before()
    {
        if (!Gpu())   // no LoRA runs, so the seam need not be built
        {
            return;
        }
        await using var s = await Start(new DynamicAdapterSettings { Mode = DynamicAdapterMode.On, Control = 1.0 }, ("on", null));
        var prefix = ScenarioHash.Prefix(SystemPrompt, Tools());
        Activate(Root("on"), prefix);
        using (var refresh = await s.Http.PostAsync("/v1/models/on/dynamic-adapters/refresh", null))
        {
            Assert.True(refresh.IsSuccessStatusCode, await refresh.Content.ReadAsStringAsync());
        }
        var first = await Chat(s, Ask("on", Tools()));
        var second = await Chat(s, Ask("on", Tools()));
        Assert.Null(first["dynamic_adapter"]);
        Assert.Null(second["dynamic_adapter"]);
        Assert.Null(first["usage"]!["prompt_tokens_details"]!["dynamic_saved_tokens"]);
        var status = await Status(s, "on");
        Assert.Equal(2, status["stats"]!["control"]!.GetValue<long>());
        Assert.Equal(0, status["stats"]!["adapted"]!.GetValue<long>());
    }

    [Fact]
    public async Task A_model_with_its_mode_off_answers_a_short_state_and_records_nothing()
    {
        await using var s = await Start(new DynamicAdapterSettings { Mode = DynamicAdapterMode.Record }, ("quiet", "off"));
        await Chat(s, Ask("quiet", Tools()));
        var status = await Status(s, "quiet");
        Assert.Equal("off", status["mode"]!.GetValue<string>());
        Assert.False(Directory.Exists(Root("quiet")));
        using var refresh = await s.Http.PostAsync("/v1/models/quiet/dynamic-adapters/refresh", null);
        Assert.True(refresh.IsSuccessStatusCode);
        using var delete = await s.Http.DeleteAsync("/v1/models/quiet/dynamic-adapters/abc");
        Assert.Equal(HttpStatusCode.Conflict, delete.StatusCode);
    }
}
