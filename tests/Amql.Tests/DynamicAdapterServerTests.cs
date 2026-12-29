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
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Dynamic adapters on amql-server (docs/server.md, "Dynamic adapters"): the call check and the shrunk tools the
/// server and the bake share; the settings; tool requests recorded as candidates beside the model's manually
/// maintained adapters, which they leave alone; and, on the GPU, an active version served per request with the
/// baked tools' schemas out of the prompt, its LoRA run on its own sequence and its KV state kept apart.
/// </summary>
[Collection("gpu")]
public sealed partial class DynamicAdapterServerTests : IDisposable
{
    private readonly TempDir _dir = new();
    private readonly ITestOutputHelper _out;

    public DynamicAdapterServerTests(ITestOutputHelper output) => _out = output;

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
    public void A_models_candidate_storage_and_collect_threshold_go_through_its_settings()
    {
        Assert.Equal(DynamicCandidateStorage.Memory, new DynamicAdapterSettings().Candidates);   // nothing written by default
        Assert.Equal(20, new DynamicAdapterSettings().CollectAfter);
        var spec = new ConfiguredModel("m", "/models/m", null, new ModelDefaults { DynamicCandidates = "disk", DynamicCollectAfter = 5 });
        using var doc = JsonDocument.Parse(ServerConfig.ToJson(spec, out _).ToJsonString());
        var defaults = ServerConfig.ParseModel(doc.RootElement, "test", "/", null).Defaults;
        Assert.Equal("disk", defaults.DynamicCandidates);
        Assert.Equal(5, defaults.DynamicCollectAfter);
        using var bad = JsonDocument.Parse("""{"path":"/m","dynamic_candidates":"cloud"}""");
        Assert.Throws<InvalidDataException>(() => ServerConfig.ParseModel(bad.RootElement, "test", "/", null));
        using var zero = JsonDocument.Parse("""{"path":"/m","dynamic_collect_after":0}""");
        Assert.Throws<InvalidDataException>(() => ServerConfig.ParseModel(zero.RootElement, "test", "/", null));
        Assert.Equal(DynamicCandidateStorage.Disk, DynamicAdapterHost.CandidatesOf("DISK"));
        Assert.Null(DynamicAdapterHost.CandidatesOf("cloud"));
    }

    [Fact]
    public void A_models_store_is_in_its_container_or_where_the_settings_say()
    {
        string container = Path.Combine(_dir.Path, "c");
        string inside = Path.Combine(container, "adapters", "models", "a_b", "dynamic-adapters");
        Assert.Equal(inside, DynamicAdapterHost.RootFor(new ServerSettings(), "a/b", container));
        Assert.Equal(inside, DynamicAdapterHost.RootFor(new ServerSettings { ModelStore = _dir.Path }, "a/b", container + "@3"));
        Assert.Equal(Path.Combine(_dir.Path, "dyn", "a_b"),
            DynamicAdapterHost.RootFor(new ServerSettings { DynamicAdapters = new() { Dir = Path.Combine(_dir.Path, "dyn") } }, "a/b", container));
    }

    [Fact]
    public void A_store_kept_outside_the_container_is_copied_in_once()
    {
        string container = Path.Combine(_dir.Path, "c"), former = Path.Combine(_dir.Path, "store", ".adapters", "m", "dynamic-adapters");
        Directory.CreateDirectory(Path.Combine(former, "adapters", "p", "v0001"));
        File.WriteAllText(Path.Combine(former, "registry.json"), "one");
        File.WriteAllText(Path.Combine(former, "adapters", "p", "v0001", "w"), "weights");
        var settings = new ServerSettings { ModelStore = Path.Combine(_dir.Path, "store") };
        string root = DynamicAdapterHost.OpenRoot(settings, "m", container);
        Assert.Equal(DynamicAdapterHost.RootFor(settings, "m", container), root);
        Assert.Equal("weights", File.ReadAllText(Path.Combine(root, "adapters", "p", "v0001", "w")));
        File.WriteAllText(Path.Combine(former, "registry.json"), "two");   // the old build, gone back to, goes on with its own
        Assert.Equal("one", File.ReadAllText(Path.Combine(DynamicAdapterHost.OpenRoot(settings, "m", container), "registry.json")));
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

    private Task<Served> Start(DynamicAdapterSettings dynamic, params (string Id, string? Mode)[] models) =>
        Start(dynamic, Store, null, Engine(), models);

    private async Task<Served> Start(DynamicAdapterSettings dynamic, string store, IReadOnlyList<string>? peers, string lm, params (string Id, string? Mode)[] models)
    {
        // A folder of its own: the servers of a test serve one container, which would otherwise hold all their stores.
        var settings = new ServerSettings(DefaultMaxTokens: 8) { ModelStore = store, TrainRuns = Path.Combine(store, ".train-runs"), DynamicAdapters = dynamic with { Dir = Path.Combine(store, "dynamic") }, Peers = peers ?? [] };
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

    private string Root(string id) => DynamicAdapterHost.RootFor(new ServerSettings { DynamicAdapters = new() { Dir = Path.Combine(Store, "dynamic") } }, id, Engine());

    private static List<string> CandidateFiles(string root) =>
        Directory.Exists(Path.Combine(root, "candidates"))
            ? Directory.EnumerateFiles(Path.Combine(root, "candidates"), "*.jsonl", SearchOption.AllDirectories).ToList()
            : [];

    [Fact]
    public async Task A_tool_request_is_recorded_as_a_candidate_and_one_that_cannot_be_served_adapted_is_not()
    {
        await using var s = await Start(new DynamicAdapterSettings { Candidates = DynamicCandidateStorage.Disk, CollectAfter = 1, Mode = DynamicAdapterMode.Record }, ("rec", null));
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
        await using var s = await Start(new DynamicAdapterSettings { Candidates = DynamicCandidateStorage.Disk, CollectAfter = 1, Mode = DynamicAdapterMode.Record }, ("rec", null));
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
            string adapters = ModelAdapters.Root(Engine(), "rec");   // where the uploads go, and a dynamic store by default
            string beside = Path.Combine(DynamicAdapterHost.RootFor(new ServerSettings(), "rec", Engine()), "keep.txt");
            Assert.StartsWith(adapters, beside);
            Directory.CreateDirectory(Path.GetDirectoryName(beside)!);
            File.WriteAllText(beside, "x");
            Assert.Single(Directory.GetDirectories(adapters, "facts@*"));
            using (var delete = await s.Http.DeleteAsync("/v1/models/rec/adapters/facts"))
            {
                Assert.True(delete.IsSuccessStatusCode, await delete.Content.ReadAsStringAsync());
            }
            Assert.Empty(Directory.GetDirectories(adapters, "facts@*"));
            Assert.True(File.Exists(beside));
        }
        Assert.True(File.Exists(marker));
        Assert.True(Directory.Exists(Path.Combine(root, "adapters")));
    }

    // Makes a random LoRA over every site of the fixture the active version of the prefix, baking get_weather.
    private void Activate(string root, DynamicPrefix prefix, double scale = 60, string[]? tools = null)
    {
        using var container = Vindex3Container.Open(Engine());
        using var operands = container.CreateOperandStore();
        var plan = Planner.Plan(container, container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, operands);
        var targets = AdapterHotSwapTests.Targets(plan, operands);
        Assert.All(targets, t => Assert.True(LoraSites.LayerOf(plan, t.Item1 + "/" + t.Item2) >= 0, $"{t.Item2} is no LoRA site"));
        using var store = new DynamicAdapterStore(root);
        string dir = store.NewVersion(prefix.Hash);
        AdapterHotSwapTests.WriteLora(dir, targets, scale, 11);
        store.Activate(prefix.Hash, Path.GetFileName(dir), tools ?? ["get_weather"], new JsonObject { ["note"] = "test" });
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
        await using var s = await Start(new DynamicAdapterSettings { Candidates = DynamicCandidateStorage.Disk, CollectAfter = 1, Mode = DynamicAdapterMode.Record, Control = 0 }, ("on", "on"), ("off", "off"));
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
        await using var s = await Start(new DynamicAdapterSettings { Candidates = DynamicCandidateStorage.Disk, CollectAfter = 1, Mode = DynamicAdapterMode.On }, ("on", null));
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
        await using var s = await Start(new DynamicAdapterSettings { Candidates = DynamicCandidateStorage.Disk, CollectAfter = 1, Mode = DynamicAdapterMode.On, Control = 1.0 }, ("on", null));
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
        await using var s = await Start(new DynamicAdapterSettings { Candidates = DynamicCandidateStorage.Disk, CollectAfter = 1, Mode = DynamicAdapterMode.Record }, ("quiet", "off"));
        await Chat(s, Ask("quiet", Tools()));
        var status = await Status(s, "quiet");
        Assert.Equal("off", status["mode"]!.GetValue<string>());
        Assert.False(Directory.Exists(Root("quiet")));
        using var refresh = await s.Http.PostAsync("/v1/models/quiet/dynamic-adapters/refresh", null);
        Assert.True(refresh.IsSuccessStatusCode);
        using var delete = await s.Http.DeleteAsync("/v1/models/quiet/dynamic-adapters/abc");
        Assert.Equal(HttpStatusCode.Conflict, delete.StatusCode);
    }

    // ── baking on the server ─────────────────────────────────────────

    private const int End = 349;   // <|im_end|> in the fixture's tokenizer

    private static string CallText(string name, JsonObject args) =>
        $"<tool_call>\n<function={name}>\n" +
        string.Concat(args.Select(p => $"<parameter={p.Key}>\n{(p.Value is JsonValue v && v.TryGetValue(out string? t) ? t : p.Value!.ToJsonString())}\n</parameter>\n")) +
        "</function>\n</tool_call>";

    private static int _seeded;

    // A candidate as the server records one: a user message, the reply's tokens, its calls, the request's settings.
    private static DynamicCandidate Candidate(DynamicPrefix prefix, HfTokenizer tokenizer, string user, (string Name, JsonObject Args)[] calls, string? reply = null)
    {
        var (hash, label) = ScenarioHash.Scenario(prefix.Hash, calls.Select(c => (c.Name, (JsonNode?)c.Args)).ToList());
        reply ??= string.Join("\n", calls.Select(c => CallText(c.Name, c.Args)));
        return new DynamicCandidate(DateTime.UtcNow.AddHours(-1).AddSeconds(Interlocked.Increment(ref _seeded)), hash, label,
            new JsonArray(new JsonObject { ["role"] = "user", ["content"] = user }),
            reply, tokenizer.EncodeToIds(reply).ToArray(),
            new JsonArray(calls.Select(c => (JsonNode?)new JsonObject { ["name"] = c.Name, ["arguments"] = c.Args.DeepClone() }).ToArray()),
            100, 10, new JsonObject
            {
                ["thinking"] = false,
                ["variables"] = new JsonObject { ["enable_thinking"] = false },
                ["adapted"] = false,
                ["control"] = false,
                ["stop_token"] = End,
            });
    }

    private static DynamicCandidate WeatherCall(DynamicPrefix prefix, HfTokenizer tokenizer, int i) =>
        Candidate(prefix, tokenizer, $"Weather please {i}", [("get_weather", new JsonObject { ["city"] = "Paris" })]);

    // The traffic a client's agent makes on the prefix: twenty calls of get_weather (the same short call, which a tiny
    // model can learn), three additions and three plain replies, written into the model's own store.
    private static void Seed(DynamicAdapterHost dynamic, DynamicPrefix prefix, HfTokenizer tokenizer)
    {
        for (int i = 0; i < 20; i++)
        {
            dynamic.Store.Record(prefix, WeatherCall(prefix, tokenizer, i));
        }
        for (int i = 0; i < 3; i++)
        {
            dynamic.Store.Record(prefix, Candidate(prefix, tokenizer, $"Add things {i}", [("add", new JsonObject { ["a"] = 2, ["b"] = 3 })]));
            dynamic.Store.Record(prefix, Candidate(prefix, tokenizer, $"Hello {i}", [], reply: "Hi."));
        }
    }

    private const string BakeRoute = "/v1/models/on/dynamic-adapters/bake";

    private static async Task<(HttpStatusCode Code, JsonObject Body)> Send(Served s, HttpMethod method, string route, JsonObject? body = null)
    {
        using var request = new HttpRequestMessage(method, route);
        if (body is not null)
        {
            request.Content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json");
        }
        using var r = await s.Http.SendAsync(request);
        string text = await r.Content.ReadAsStringAsync();
        return (r.StatusCode, JsonNode.Parse(text)!.AsObject());
    }

    private static async Task<JsonObject> Job(Served s, int? since = null)
    {
        var (code, job) = await Send(s, HttpMethod.Get, BakeRoute + (since is { } n ? $"?since={n}" : ""));
        Assert.True(code == HttpStatusCode.OK, job.ToJsonString());
        return job;
    }

    private static bool Running(JsonObject job) => job["state"]!.GetValue<string>() is "queued" or "running";

    // Every generated token and its five most likely, with their logprobs, as they came.
    private static string Logprobs(JsonObject r) => r["choices"]![0]!["logprobs"]!["content"]!.ToJsonString();

    private static double Median(List<double> xs) => xs.Count == 0 ? double.NaN : xs.Order().ElementAt(xs.Count / 2);

    [Fact]
    public async Task A_bake_on_the_server_trains_between_requests_and_its_version_serves_the_next_request()
    {
        if (!Gpu())
        {
            return;
        }
        Assert.True(SeamBuilt(), "amql_cuda.dll has no amqe_lora_add: rebuild native/amql_cuda");
        await using var s = await Start(new DynamicAdapterSettings { Candidates = DynamicCandidateStorage.Disk, CollectAfter = 1, Mode = DynamicAdapterMode.Record, Control = 0 }, ("on", "on"));
        var host = s.Registry.Find("on")!.Host!;
        var engine = host.Generator!.Batch!.Engine;
        var tokenizer = host.Generator.Tokenizer;
        var prefix = ScenarioHash.Prefix(SystemPrompt, Tools());

        // Candidates come over HTTP as requests are served (a random model's reply ends of its own accord now and then) ...
        for (int seed = 0; seed < 6; seed++)
        {
            await Chat(s, Ask("on", Tools(), maxTokens: 48, temperature: 1, seed: seed));
        }
        var stats = (await Status(s, "on"))["stats"]!;
        Assert.Equal(6, stats["recorded"]!.GetValue<long>() + stats["skipped"]!.AsObject().Sum(k => k.Value!.GetValue<long>()));
        var dynamic = host.DynamicAdapters(s.Settings)!;
        // ... and the head of an agent's traffic is written into the same store as the server writes candidates.
        Seed(dynamic, prefix, tokenizer);

        // Idle: a request on another prefix, and one on this prefix, each answered as it will be answered again.
        var other = Ask("on", Tools(), system: "You are another assistant entirely.", user: "Add 2 and 3.");
        var mine = Ask("on", Tools(), user: "Weather please 99");
        await Chat(s, other);
        await Chat(s, mine);
        var idleOther = await Chat(s, other);
        var idleMine = await Chat(s, mine);
        var idle = new List<double>();
        for (int i = 0; i < 8; i++)
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var r = await Chat(s, other);
            idle.Add(sw.Elapsed.TotalMilliseconds);
            Assert.Equal(Logprobs(idleOther), Logprobs(r));
        }

        // The bake starts, and only one runs at a time.
        var body = new JsonObject { ["prefix"] = prefix.Hash, ["steps"] = 40, ["lr"] = 2e-2, ["eval_every"] = 10 };
        var (code, started) = await Send(s, HttpMethod.Post, BakeRoute, body);
        Assert.True(code == HttpStatusCode.Accepted, started.ToJsonString());
        Assert.Equal(prefix.Hash, Assert.Single(started["prefixes"]!.AsArray())!.GetValue<string>());
        Assert.Equal("request", started["trigger"]!.GetValue<string>());
        var (busy, refused) = await Send(s, HttpMethod.Post, BakeRoute, body);
        Assert.Equal(HttpStatusCode.Conflict, busy);
        Assert.Contains("one bake at a time", refused.ToJsonString());

        // While it trains, requests are admitted and decoded between its turns, and answer exactly as when idle.
        var during = new List<double>();
        int requestsDuring = 0, mineDuring = 0;
        var deadline = DateTime.UtcNow.AddMinutes(10);
        while (Running(await Job(s)) && DateTime.UtcNow < deadline)
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var r = await Chat(s, other);
            during.Add(sw.Elapsed.TotalMilliseconds);
            Assert.Equal(Logprobs(idleOther), Logprobs(r));
            // The prefix being baked is served as before (it has no active version) until the bake is over.
            var m = await Chat(s, mine);
            Assert.Null(m["dynamic_adapter"]);
            Assert.Equal(Logprobs(idleMine), Logprobs(m));
            mineDuring++;
            requestsDuring++;
        }
        var job = await Job(s, since: 0);
        _out.WriteLine(string.Join("\n", job["log"]!.AsArray().Select(l => l!.GetValue<string>())));
        _out.WriteLine($"requests on another prefix: idle median {Median(idle):F1} ms (n {idle.Count}), during the bake median {Median(during):F1} ms, " +
                       $"max {(during.Count == 0 ? 0 : during.Max()):F1} ms (n {during.Count}); {mineDuring} on the baked prefix before activation; " +
                       $"turns {job["turns"]}, seconds {job["seconds"]!.ToJsonString()}");
        Assert.True(requestsDuring > 0, "the bake ended before a request ran during it");
        Assert.False(Running(job), "the bake did not end within ten minutes");
        string state = job["state"]!.GetValue<string>();
        // Asked for by a caller, a version that passes is kept ready and not served.
        Assert.True(state is "ready" or "rejected", job.ToJsonString());
        foreach (string phase in new[] { "select", "train", "evaluate", "verify", "activate", "total", "device", "waiting_for_turns" })
        {
            Assert.True(job["seconds"]![phase]!.GetValue<double>() >= 0, phase);
        }
        Assert.True(job["seconds"]!["train"]!.GetValue<double>() > 0);
        Assert.True(job["turns"]!.GetValue<long>() > 0);
        Assert.NotEmpty(job["losses"]!.AsArray());
        Assert.Equal(4, job["verify"]!["head"]!["after"]!["n"]!.GetValue<int>());
        Assert.True(job["saved_tokens_per_request"]!.GetValue<int>() > 0);
        Assert.Contains(job["log"]!.AsArray(), l => l!.GetValue<string>().StartsWith("  gate: ", StringComparison.Ordinal));
        _out.WriteLine($"the gate {(state == "ready" ? "passed" : "failed")}: {job["gate"]}");
        if (state == "rejected")
        {
            var forced = body.DeepClone().AsObject();
            forced["force"] = true;
            forced["wait"] = true;
            (code, job) = await Send(s, HttpMethod.Post, BakeRoute, forced);
            Assert.True(code == HttpStatusCode.OK, job.ToJsonString());
            Assert.Equal("ready", job["state"]!.GetValue<string>());
        }
        string version = job["version"]!.GetValue<string>();
        _out.WriteLine(job.ToJsonString());
        var listed = (await Status(s, "on"))["prefixes"]!.AsArray().Single(p => p!["hash"]!.GetValue<string>() == prefix.Hash)!;
        Assert.Null(listed["active"]);
        Assert.Equal("ready", listed["versions"]!.AsArray().Single(v => v!["version"]!.GetValue<string>() == version)!["state"]!.GetValue<string>());
        // Ready is not serving: the prefix's requests are answered as before, and nothing new is beside the weights.
        Assert.Equal(Logprobs(idleMine), Logprobs(await Chat(s, mine)));
        Assert.Empty(engine.Loras);

        // An explicit activation serves it.
        var (activatedCode, activated) = await Send(s, HttpMethod.Post, $"/v1/models/on/dynamic-adapters/{prefix.Hash}/activate", new JsonObject());
        Assert.True(activatedCode == HttpStatusCode.OK, activated.ToJsonString());
        Assert.Equal(version, activated["changed"]!["version"]!.GetValue<string>());
        Assert.True(activated["changed"]!["loaded"]!.GetValue<bool>(), activated.ToJsonString());
        Assert.Equal(HttpStatusCode.NotFound, (await Send(s, HttpMethod.Post, $"/v1/models/on/dynamic-adapters/{prefix.Hash}/activate", new JsonObject())).Code);

        // The next request on the prefix runs the new version with the shorter prompt, with no restart ...
        var adapted = await Chat(s, mine);
        Assert.Equal(prefix.Hash, adapted["dynamic_adapter"]!["prefix"]!.GetValue<string>());
        Assert.Equal(version, adapted["dynamic_adapter"]!["version"]!.GetValue<string>());
        int saved = adapted["usage"]!["prompt_tokens_details"]!["dynamic_saved_tokens"]!.GetValue<int>();
        Assert.Equal(job["saved_tokens_per_request"]!.GetValue<int>(), saved);
        Assert.Equal(PromptTokens(idleMine), PromptTokens(adapted) + saved);
        // ... a request on another prefix is answered as before ...
        Assert.Equal(Logprobs(idleOther), Logprobs(await Chat(s, other)));
        // ... and the only LoRA beside the weights is the version served: the trainer's is gone.
        Assert.Equal($"dynamic-{prefix.Hash}-{version}", Assert.Single(engine.Loras).Name);
    }

    [Fact]
    public async Task A_cancelled_bake_leaves_the_active_version_serving_and_no_trainer_lora_loaded()
    {
        if (!Gpu())
        {
            return;
        }
        Assert.True(SeamBuilt(), "amql_cuda.dll has no amqe_lora_add: rebuild native/amql_cuda");
        await using var s = await Start(new DynamicAdapterSettings { Candidates = DynamicCandidateStorage.Disk, CollectAfter = 1, Mode = DynamicAdapterMode.On, Control = 0 }, ("on", null));
        var host = s.Registry.Find("on")!.Host!;
        var engine = host.Generator!.Batch!.Engine;
        var prefix = ScenarioHash.Prefix(SystemPrompt, Tools());
        // The active version bakes another tool than the traffic's head, so there is something to bake.
        Activate(Root("on"), prefix, tools: ["add"]);
        using (var refresh = await s.Http.PostAsync("/v1/models/on/dynamic-adapters/refresh", null))
        {
            Assert.True(refresh.IsSuccessStatusCode, await refresh.Content.ReadAsStringAsync());
        }
        var dynamic = host.DynamicAdapters(s.Settings)!;
        Seed(dynamic, prefix, host.Generator.Tokenizer);
        var mine = Ask("on", Tools(), user: "Weather please 99");
        await Chat(s, mine);
        var before = await Chat(s, mine);
        Assert.Equal("v0001", before["dynamic_adapter"]!["version"]!.GetValue<string>());

        var (code, started) = await Send(s, HttpMethod.Post, BakeRoute, new JsonObject { ["prefix"] = prefix.Hash, ["steps"] = 100_000, ["eval_every"] = 100_000 });
        Assert.True(code == HttpStatusCode.Accepted, started.ToJsonString());
        var deadline = DateTime.UtcNow.AddMinutes(2);
        JsonObject job;
        while ((job = await Job(s))["step"]!.GetValue<int>() < 2 && Running(job) && DateTime.UtcNow < deadline)
        {
            await Task.Delay(50);
        }
        Assert.True(Running(job), job.ToJsonString());
        Assert.Equal("train", job["phase"]!.GetValue<string>());
        // While it trains, the prefix is served by its active version exactly as before.
        var during = await Chat(s, mine);
        Assert.Equal("v0001", during["dynamic_adapter"]!["version"]!.GetValue<string>());
        Assert.Equal(Logprobs(before), Logprobs(during));
        Assert.True(Running(await Job(s)), "the bake ended before the request ran during it");
        var (cancelled, answer) = await Send(s, HttpMethod.Delete, BakeRoute);
        Assert.True(cancelled == HttpStatusCode.OK, answer.ToJsonString());
        Assert.Equal("cancelled", answer["state"]!.GetValue<string>());
        Assert.Equal("cancelled by a caller", answer["cancelled"]!.GetValue<string>());
        Assert.Equal(HttpStatusCode.NotFound, (await Send(s, HttpMethod.Delete, BakeRoute)).Code);

        // The version it trained is rejected; the one before still serves, and is the only LoRA beside the weights.
        var status = await Status(s, "on");
        var active = status["prefixes"]!.AsArray().Single(p => p!["hash"]!.GetValue<string>() == prefix.Hash)!["active"]!;
        Assert.Equal("v0001", active["version"]!.GetValue<string>());
        Assert.True(active["loaded"]!.GetValue<bool>());
        var registry = JsonNode.Parse(File.ReadAllText(Path.Combine(Root("on"), DynamicAdapterStore.RegistryFile)))!["prefixes"]![prefix.Hash]!;
        var trained = registry["versions"]!.AsArray().Single(v => v!["version"]!.GetValue<string>() == "v0002")!;
        Assert.Equal("rejected", trained["state"]!.GetValue<string>());
        Assert.Equal("dynamic-" + prefix.Hash + "-v0001", Assert.Single(engine.Loras).Name);
        var after = await Chat(s, mine);
        Assert.Equal("v0001", after["dynamic_adapter"]!["version"]!.GetValue<string>());
        Assert.Equal(Logprobs(before), Logprobs(after));
    }

    [Fact]
    public async Task Auto_mode_bakes_a_prefix_once_its_threshold_is_crossed_and_waits_as_long_again_after_a_reject()
    {
        if (!Gpu())
        {
            return;
        }
        Assert.True(SeamBuilt(), "amql_cuda.dll has no amqe_lora_add: rebuild native/amql_cuda");
        // A gate no bake can pass, so each one is rejected.
        var settings = new DynamicAdapterSettings
        {
            Candidates = DynamicCandidateStorage.Disk,
            CollectAfter = 1,
            Mode = DynamicAdapterMode.Auto,
            Control = 0,
            BakeAfter = 4,
            AutoBake = new DynamicBakeOptions { Steps = 2, EvalEvery = 2, MinPass = 1.5 },
        };
        await using var s = await Start(settings, ("on", null));
        var host = s.Registry.Find("on")!.Host!;
        var tokenizer = host.Generator!.Tokenizer;
        var dynamic = host.DynamicAdapters(s.Settings)!;
        dynamic.SampleBakes = false;   // this tests the bake from held candidates
        Assert.Equal(DynamicAdapterMode.Auto, dynamic.Mode);
        var prefix = ScenarioHash.Prefix(SystemPrompt, Tools());
        Seed(dynamic, prefix, tokenizer);   // the head is there, but none of it came as a recorded request

        for (int i = 0; i < 3; i++)
        {
            dynamic.Recorded(prefix, WeatherCall(prefix, tokenizer, 100 + i));
            Assert.Null(dynamic.Bake);
        }
        dynamic.Recorded(prefix, WeatherCall(prefix, tokenizer, 103));
        var first = dynamic.Bake;
        Assert.NotNull(first);
        Assert.Equal("auto", first!.Trigger);
        Assert.Equal([prefix.Hash], first.Prefixes);
        // While it runs, more candidates start nothing else.
        dynamic.Recorded(prefix, WeatherCall(prefix, tokenizer, 104));
        Assert.Same(first, dynamic.Bake);
        await first.Done.WaitAsync(TimeSpan.FromMinutes(5));
        Assert.True(first.State == "rejected", first.ToJson(0).ToJsonString());

        // Backed off: as many candidates again before the next attempt (the one recorded while it ran counted).
        for (int i = 0; i < 3; i++)
        {
            Assert.Same(first, dynamic.Bake);
            dynamic.Recorded(prefix, WeatherCall(prefix, tokenizer, 200 + i));
        }
        var second = dynamic.Bake;
        Assert.NotSame(first, second);
        Assert.Equal("auto", second!.Trigger);
        await second.Done.WaitAsync(TimeSpan.FromMinutes(5));
        Assert.Equal("rejected", second.State);
        var status = await Status(s, "on");
        Assert.Equal("auto", status["mode"]!.GetValue<string>());
        Assert.Equal(4, status["bake"]!["auto"]!["bake_after"]!.GetValue<int>());
        Assert.Equal(second.Id, status["bake"]!["job"]!["id"]!.GetValue<string>());
        Assert.Equal(0, status["prefixes"]!.AsArray().Single(p => p!["hash"]!.GetValue<string>() == prefix.Hash)!["since_bake_attempt"]!.GetValue<long>());
        Assert.Empty(host.Generator.Batch!.Engine.Loras);   // nothing was served, and the trainer freed its own
    }

    [Fact]
    public async Task Auto_mode_serves_a_version_that_passes_its_gate_at_once_and_only_for_its_prefix()
    {
        if (!Gpu())
        {
            return;
        }
        Assert.True(SeamBuilt(), "amql_cuda.dll has no amqe_lora_add: rebuild native/amql_cuda");
        // A gate every measured bake passes, so the automatic bake's activation is what is tested.
        var settings = new DynamicAdapterSettings
        {
            Candidates = DynamicCandidateStorage.Disk,
            CollectAfter = 1,
            Mode = DynamicAdapterMode.Auto,
            Control = 0,
            BakeAfter = 2,
            AutoBake = new DynamicBakeOptions { Steps = 4, EvalEvery = 2, MinPass = 0, MinTail = 0 },
        };
        await using var s = await Start(settings, ("on", null));
        var host = s.Registry.Find("on")!.Host!;
        var tokenizer = host.Generator!.Tokenizer;
        var dynamic = host.DynamicAdapters(s.Settings)!;
        dynamic.SampleBakes = false;   // the other prefix reaches the trigger too: this tests the bake from held candidates
        var prefix = ScenarioHash.Prefix(SystemPrompt, Tools());
        Seed(dynamic, prefix, tokenizer);
        var other = Ask("on", Tools(), system: "You are another assistant entirely.", user: "Add 2 and 3.");
        var mine = Ask("on", Tools(), user: "Weather please 99");
        await Chat(s, other);
        var idleOther = await Chat(s, other);
        dynamic.Recorded(prefix, WeatherCall(prefix, tokenizer, 100));
        Assert.Null(dynamic.Bake);
        dynamic.Recorded(prefix, WeatherCall(prefix, tokenizer, 101));
        var job = dynamic.Bake!;
        Assert.True(job.Options.Activate);
        await job.Done.WaitAsync(TimeSpan.FromMinutes(5));
        Assert.True(job.State == "activated", job.ToJson(0).ToJsonString());
        var adapted = await Chat(s, mine);
        Assert.Equal(job.Results.Single().Version, adapted["dynamic_adapter"]!["version"]!.GetValue<string>());
        Assert.Equal(Logprobs(idleOther), Logprobs(await Chat(s, other)));
        Assert.Single(host.Generator.Batch!.Engine.Loras);
    }

    [Fact]
    public async Task A_bake_is_scoped_to_the_prefix_the_caller_names_or_sends()
    {
        await using var s = await Start(new DynamicAdapterSettings { Candidates = DynamicCandidateStorage.Disk, CollectAfter = 1, Mode = DynamicAdapterMode.Record }, ("on", "record"));
        var host = s.Registry.Find("on")!.Host!;
        var dynamic = host.DynamicAdapters(s.Settings)!;
        var prefix = ScenarioHash.Prefix(SystemPrompt, Tools());
        Seed(dynamic, prefix, host.Generator!.Tokenizer);
        var options = new DynamicBakeOptions();
        IReadOnlyList<string> Scope(JsonObject body)
        {
            using var doc = JsonDocument.Parse(body.ToJsonString());
            return DynamicAdapterRoutes.Scope(dynamic, doc.RootElement, options);
        }
        ApiException Refused(JsonObject body) => Assert.Throws<ApiException>(() => Scope(body));

        Assert.Equal([prefix.Hash], Scope(new JsonObject { ["prefix"] = prefix.Hash }));
        Assert.Equal([prefix.Hash], Scope(new JsonObject { ["system"] = SystemPrompt, ["tools"] = Tools() }));
        var request = Ask("on", Tools());
        Assert.Equal([prefix.Hash], Scope(new JsonObject { ["messages"] = request["messages"]!.DeepClone(), ["tools"] = Tools() }));
        Assert.Equal([prefix.Hash], Scope(new JsonObject { ["prefix"] = prefix.Hash, ["system"] = SystemPrompt, ["tools"] = Tools() }));
        Assert.Equal([prefix.Hash], Scope(new JsonObject { ["prefix"] = "all" }));
        // The tools in another order are the same prefix, as a request's are.
        Assert.Equal([prefix.Hash], Scope(new JsonObject { ["system"] = SystemPrompt, ["tools"] = new JsonArray(Tools().Reverse().Select(t => t!.DeepClone()).ToArray()) }));

        var none = Refused(new JsonObject());
        Assert.Equal(400, none.Status);
        Assert.Contains($"{prefix.Hash} (get_weather)", none.Message);
        var elsewhere = Refused(new JsonObject { ["system"] = "Someone else's prompt.", ["tools"] = Tools() });
        Assert.Equal(404, elsewhere.Status);
        Assert.Equal(400, Refused(new JsonObject { ["prefix"] = prefix.Hash, ["system"] = "Someone else's prompt.", ["tools"] = Tools() }).Status);
        Assert.Equal(400, Refused(new JsonObject { ["system"] = SystemPrompt }).Status);
        Assert.Equal(400, Refused(new JsonObject { ["prefix"] = "all", ["system"] = SystemPrompt, ["tools"] = Tools() }).Status);

        // Over HTTP: no scope is a 400; a body that names one goes as far as the model allows.
        var (code, error) = await Send(s, HttpMethod.Post, BakeRoute, new JsonObject { ["steps"] = 2 });
        Assert.Equal(HttpStatusCode.BadRequest, code);
        Assert.Contains("get_weather", error.ToJsonString());
        Assert.Equal(HttpStatusCode.BadRequest, (await Send(s, HttpMethod.Post, BakeRoute, new JsonObject { ["prefix"] = prefix.Hash, ["holdout"] = 1 })).Code);
        Assert.Equal(HttpStatusCode.NotFound, (await Send(s, HttpMethod.Get, BakeRoute)).Code);
        if (host.Generator.Batch is null)
        {
            // On the processor the model runs one request at a time: no LoRA can run beside its weights.
            var (refusedCode, refused) = await Send(s, HttpMethod.Post, BakeRoute, new JsonObject { ["prefix"] = prefix.Hash, ["dry_run"] = true });
            Assert.Equal(HttpStatusCode.Conflict, refusedCode);
            Assert.Contains("cannot bake on the server", refused.ToJsonString());
        }
        else
        {
            // A dry run says what it would bake and trains nothing.
            var (dryCode, dry) = await Send(s, HttpMethod.Post, BakeRoute, new JsonObject { ["system"] = SystemPrompt, ["tools"] = Tools(), ["dry_run"] = true, ["wait"] = true });
            Assert.True(dryCode == HttpStatusCode.OK, dry.ToJsonString());
            Assert.Equal("dry_run", dry["state"]!.GetValue<string>());
            Assert.Equal([prefix.Hash], dry["prefixes"]!.AsArray().Select(p => p!.GetValue<string>()));
            Assert.Contains(dry["log"]!.AsArray(), l => l!.GetValue<string>().Contains("dry run: would bake get_weather"));
            Assert.Equal(0, dry["turns"]!.GetValue<long>());
        }
    }

    // ── on every peer ────────────────────────────────────────────────

    // A random LoRA over the fixture's sites, kept in a store as a ready version of the prefix, baking get_weather.
    private void Ready(string root, DynamicPrefix prefix, double scale = 60)
    {
        using var container = Vindex3Container.Open(Engine());
        using var operands = container.CreateOperandStore();
        var plan = Planner.Plan(container, container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, operands);
        using var store = new DynamicAdapterStore(root);
        store.ReadPrefix(prefix.Hash);
        string dir = store.NewVersion(prefix.Hash);
        AdapterHotSwapTests.WriteLora(dir, AdapterHotSwapTests.Targets(plan, operands), scale, 11);
        store.SaveReady(prefix.Hash, Path.GetFileName(dir), ["get_weather"], new JsonObject { ["gate"] = "passed", ["forced"] = false });
    }

    private static JsonObject? Version(JsonObject status, string prefix, string version) =>
        status["prefixes"]!.AsArray().FirstOrDefault(p => p!["hash"]!.GetValue<string>() == prefix)?["versions"]!.AsArray()
            .FirstOrDefault(v => v!["version"]!.GetValue<string>() == version)?.AsObject();

    [Fact]
    public async Task A_finished_version_goes_to_every_peer_of_the_same_container_and_sync_repairs_one_that_missed_it()
    {
        bool gpu = Gpu();
        string lm = Engine();
        string other = Path.Combine(_dir.Path, "other");
        foreach (string file in Directory.GetFiles(lm, "*", SearchOption.AllDirectories))
        {
            string dest = Path.Combine(other, Path.GetRelativePath(lm, file));
            Directory.CreateDirectory(Path.GetDirectoryName(dest)!);
            File.Copy(file, dest);
        }
        File.AppendAllText(Path.Combine(other, "index.json"), " ");   // the same weights under another identity
        var settings = new DynamicAdapterSettings { Candidates = DynamicCandidateStorage.Disk, CollectAfter = 1, Mode = DynamicAdapterMode.On, Control = 0 };
        await using var peer = await Start(settings, Path.Combine(_dir.Path, "peer"), null, lm, ("on", null));
        await using var stranger = await Start(settings, Path.Combine(_dir.Path, "stranger"), null, other, ("on", null));
        await using var head = await Start(settings, Path.Combine(_dir.Path, "head"), [peer.Http.BaseAddress!.ToString().TrimEnd('/'), stranger.Http.BaseAddress!.ToString().TrimEnd('/')], lm, ("on", null));
        string headRoot = DynamicAdapterHost.RootFor(head.Settings, "on", Engine());
        string peerRoot = DynamicAdapterHost.RootFor(peer.Settings, "on", Engine());
        var prefix = ScenarioHash.Prefix(SystemPrompt, Tools());
        var tokenizer = head.Registry.Find("on")!.Host!.Generator!.Tokenizer;
        Seed(head.Registry.Find("on")!.Host!.DynamicAdapters(head.Settings)!, prefix, tokenizer);   // candidates: the head's alone
        Ready(headRoot, prefix);
        var mine = Ask("on", Tools(), user: "Weather please 99");

        // Activated on the head: every peer of its container gets the version and serves it; another container does not.
        var (code, activated) = await Send(head, HttpMethod.Post, $"/v1/models/on/dynamic-adapters/{prefix.Hash}/activate");
        Assert.True(code == HttpStatusCode.OK, activated.ToJsonString());
        var peers = activated["peers"]!.AsArray();
        _out.WriteLine(peers.ToJsonString());
        Assert.Equal("changed", peers.Single(p => p!["address"]!.GetValue<string>() == peer.Http.BaseAddress!.ToString().TrimEnd('/'))!["state"]!.GetValue<string>());
        Assert.Equal("no_model", peers.Single(p => p!["address"]!.GetValue<string>() == stranger.Http.BaseAddress!.ToString().TrimEnd('/'))!["state"]!.GetValue<string>());
        var headStatus = await Status(head, "on");
        var peerStatus = await Status(peer, "on");
        Assert.Equal(Version(headStatus, prefix.Hash, "v0001")!["sha256"]!.GetValue<string>(), Version(peerStatus, prefix.Hash, "v0001")!["sha256"]!.GetValue<string>());
        Assert.Equal("active", Version(peerStatus, prefix.Hash, "v0001")!["state"]!.GetValue<string>());
        Assert.Empty(DynamicAdapterStore.ReadFrom(peerRoot, prefix.Hash));   // candidates never travel
        Assert.Empty((await Status(stranger, "on"))["prefixes"]!.AsArray());
        if (gpu && SeamBuilt())
        {
            var a = await Chat(head, mine);
            var b = await Chat(peer, mine);
            Assert.Equal("v0001", b["dynamic_adapter"]!["version"]!.GetValue<string>());
            Assert.Equal(Logprobs(a), Logprobs(b));
        }

        // Deactivated on the head: on the peer too.
        (code, var deleted) = await Send(head, HttpMethod.Delete, $"/v1/models/on/dynamic-adapters/{prefix.Hash}");
        Assert.True(code == HttpStatusCode.OK, deleted.ToJsonString());
        Assert.Equal("changed", deleted["peers"]!.AsArray().Single(p => p!["model"] is not null)!["state"]!.GetValue<string>());
        Assert.Null((await Status(peer, "on"))["prefixes"]!.AsArray().Single(p => p!["hash"]!.GetValue<string>() == prefix.Hash)!["active"]);
        if (gpu)
        {
            Assert.Null((await Chat(peer, mine))["dynamic_adapter"]);
        }

        // With ?peers=none the head alone changes; a sync then brings the peer that missed it level.
        (code, activated) = await Send(head, HttpMethod.Post, $"/v1/models/on/dynamic-adapters/{prefix.Hash}/activate?peers=none", new JsonObject { ["version"] = "v0001" });
        Assert.True(code == HttpStatusCode.OK, activated.ToJsonString());
        Assert.False(activated.ContainsKey("peers"));
        Assert.Null((await Status(peer, "on"))["prefixes"]!.AsArray().Single(p => p!["hash"]!.GetValue<string>() == prefix.Hash)!["active"]);
        Ready(headRoot, prefix, scale: 30);   // and a second version, ready on the head only
        (code, var synced) = await Send(head, HttpMethod.Post, "/v1/models/on/dynamic-adapters/sync");
        Assert.True(code == HttpStatusCode.OK, synced.ToJsonString());
        _out.WriteLine(synced.ToJsonString());
        Assert.Equal("changed", synced["peers"]!.AsArray().Single(p => p!["model"] is not null)!["state"]!.GetValue<string>());
        peerStatus = await Status(peer, "on");
        Assert.Equal("v0001", peerStatus["prefixes"]!.AsArray().Single(p => p!["hash"]!.GetValue<string>() == prefix.Hash)!["active"]!["version"]!.GetValue<string>());
        Assert.Equal("ready", Version(peerStatus, prefix.Hash, "v0002")!["state"]!.GetValue<string>());
        (code, synced) = await Send(head, HttpMethod.Post, "/v1/models/on/dynamic-adapters/sync");
        Assert.Equal("unchanged", synced["peers"]!.AsArray().Single(p => p!["model"] is not null)!["state"]!.GetValue<string>());

        // A version sent to a model of another container is refused.
        string zip = Path.Combine(_dir.Path, "v.zip");
        string staging = Path.Combine(_dir.Path, "v");
        Directory.CreateDirectory(staging);
        foreach (string f in Directory.GetFiles(Path.Combine(headRoot, DynamicAdapterStore.AdaptersFolder, prefix.Hash, "v0001")))
        {
            File.Copy(f, Path.Combine(staging, Path.GetFileName(f)));
        }
        File.WriteAllText(Path.Combine(staging, "prefix.json"), prefix.ToJson().ToJsonString());
        System.IO.Compression.ZipFile.CreateFromDirectory(staging, zip);
        using var content = new ByteArrayContent(await File.ReadAllBytesAsync(zip));
        string identity = head.Registry.Find("on")!.Host!.ContainerIdentity;
        using var refused = await stranger.Http.PutAsync($"/v1/models/on/dynamic-adapters/{prefix.Hash}/versions/v0001?peers=none&state=active&container={Uri.EscapeDataString(identity)}", content);
        Assert.Equal(HttpStatusCode.Conflict, refused.StatusCode);
        Assert.Contains("different_container", await refused.Content.ReadAsStringAsync());
    }

    // A guest's own steps write the engine's host logits buffer, which a reply reads at the start of the batch's next
    // iteration: without GenerationRun.Detach every answer during them came out different (31 distinct in 40).
    [Fact]
    public async Task Steps_of_a_guest_between_the_batchs_iterations_leave_every_reply_as_it_was()
    {
        if (!Gpu())
        {
            return;
        }
        await using var s = await Start(new DynamicAdapterSettings { Candidates = DynamicCandidateStorage.Disk, CollectAfter = 1, Mode = DynamicAdapterMode.On, Control = 0 }, ("on", null));
        var batch = s.Registry.Find("on")!.Host!.Generator!.Batch!;
        var engine = batch.Engine;
        var other = Ask("on", Tools(), system: "You are another assistant entirely.", user: "Add 2 and 3.");
        await Chat(s, other);
        string idle = Logprobs(await Chat(s, other));
        int[] tokens = Enumerable.Range(0, 60).Select(i => 5 + (i * 7) % 200).ToArray();
        GpuSequence? seq = null;
        batch.GuestTurn(() => seq = engine.NewSequence());
        using var stop = new CancellationTokenSource();
        int turns = 0;
        var guest = Task.Run(() =>
        {
            while (!stop.IsCancellationRequested)
            {
                int turn = turns;
                batch.GuestTurn(() =>
                {
                    if (turn % 10 == 0)
                    {
                        engine.Reset(seq!);
                        engine.Prefill(seq!, tokens.AsSpan(0, 20));
                    }
                    else
                    {
                        engine.Step(new[] { seq! }, new[] { tokens[turn % 60] });
                    }
                });
                turns++;
            }
        });
        try
        {
            for (int i = 0; i < 40; i++)
            {
                Assert.Equal(idle, Logprobs(await Chat(s, other)));
            }
        }
        finally
        {
            stop.Cancel();
            await guest;
            batch.GuestTurn(() => engine.Release(seq!));
        }
        Assert.True(turns > 40, $"only {turns} guest turns ran beside the requests");
    }

    // ── candidates in memory (the default) ───────────────────────────

    private static JsonArray SecretTools() => JsonNode.Parse(DynamicAdapterMemoryTests.ToolsJson)!.AsArray();

    private static JsonObject AskSecret(string model, string user, int maxTokens = 8, double temperature = 0, int seed = 1) =>
        Ask(model, SecretTools(), system: DynamicAdapterMemoryTests.System, user: user, maxTokens: maxTokens, temperature: temperature, seed: seed);

    private static DynamicAdapterSettings InMemory(DynamicAdapterMode mode, int collectAfter) => new()
    {
        Mode = mode,
        Control = 0,
        Candidates = DynamicCandidateStorage.Memory,
        CollectAfter = collectAfter,
    };

    // The head of an agent's traffic on the secret prefix, written into the store as the server records it: twenty calls
    // of lookup_qxparcel, three of cancel_qxorder and three plain replies, every one naming the client.
    private static void SeedSecret(DynamicAdapterHost dynamic, DynamicPrefix prefix, HfTokenizer tokenizer)
    {
        for (int i = 0; i < 20; i++)
        {
            Assert.True(dynamic.Store.Record(prefix, Candidate(prefix, tokenizer, $"Prudence Quillfeather asks after parcel {i}",
                [("lookup_qxparcel", new JsonObject { ["qx_tracking_code"] = "QXVAL31337" })])));
        }
        for (int i = 0; i < 3; i++)
        {
            dynamic.Store.Record(prefix, Candidate(prefix, tokenizer, $"Prudence Quillfeather cancels {i}", [("cancel_qxorder", new JsonObject { ["qx_order_ref"] = "QXVAL31337" })]));
            dynamic.Store.Record(prefix, Candidate(prefix, tokenizer, $"Prudence Quillfeather says hello {i}", [], reply: "Certainly Prudence."));
        }
    }

    // Everything under the roots and everything logged, scanned for the secret traffic's text.
    private static void NoLeak(string where, StringWriter log, IEnumerable<string> extra, params string[] roots)
    {
        var secrets = DynamicAdapterMemoryTests.Secrets.Concat(extra.Select(x => x.Trim())).Where(x => x.Length >= 8).Distinct().ToList();
        var found = roots.SelectMany(r => LeakScan.Files(r, secrets)).ToList();
        string logged;
        lock (log)
        {
            logged = log.ToString();
        }
        found.AddRange(LeakScan.Text(logged, secrets).Select(x => "log: " + x));
        Assert.True(found.Count == 0, $"{where}: {string.Join("; ", found)}");
    }

    private static StringWriter CaptureLog(out TextWriter was)
    {
        was = Console.Error;
        var log = new StringWriter();
        Console.SetError(TextWriter.Synchronized(log));
        return log;
    }

    [Fact]
    public async Task In_memory_a_prefix_is_a_hash_and_a_count_until_its_threshold_then_its_text_is_held_and_never_written()
    {
        var log = CaptureLog(out var was);
        try
        {
            await using var s = await Start(InMemory(DynamicAdapterMode.Record, collectAfter: 3), ("rec", null));
            string root = Root("rec");
            var dynamic = s.Registry.Find("rec")!.Host!.DynamicAdapters(s.Settings)!;
            var prefix = ScenarioHash.Prefix(DynamicAdapterMemoryTests.System, SecretTools());
            var replies = new List<string>();
            void Heard(JsonObject r)
            {
                var message = r["choices"]![0]!["message"]!;
                replies.Add((string?)message["content"] ?? "");
                foreach (var call in message["tool_calls"]?.AsArray() ?? [])
                {
                    replies.Add(call!["function"]!["arguments"]!.GetValue<string>());
                }
            }

            // Two requests: below the threshold, a hash and a count, in memory and on disk.
            for (int i = 0; i < 2; i++)
            {
                Heard(await Chat(s, AskSecret("rec", $"Prudence Quillfeather asks after parcel {i}", maxTokens: 300, temperature: 1, seed: i)));
            }
            var counts = dynamic.Store.Counts(prefix.Hash)!;
            Assert.Equal(2, counts.Seen);
            Assert.False(counts.Collecting);
            Assert.False(counts.TextHeld);
            Assert.Equal(0, counts.Held);
            Assert.Equal(0, counts.LabelsHeld);
            Assert.Null(dynamic.Store.ReadPrefix(prefix.Hash));
            var status = await Status(s, "rec");
            Assert.Equal("memory", status["candidates"]!.GetValue<string>());
            var listed = status["prefixes"]!.AsArray().Single(p => p!["hash"]!.GetValue<string>() == prefix.Hash)!;
            Assert.Equal(2, listed["seen"]!.GetValue<long>());
            Assert.False(listed["collecting"]!.GetValue<bool>());
            Assert.False(listed["text_held"]!.GetValue<bool>());
            Assert.Equal(0, listed["candidates_held"]!.GetValue<int>());
            Assert.Equal(0, status["stats"]!["recorded"]!.GetValue<long>());
            dynamic.Store.FlushCounts();
            Assert.Equal([Path.Combine(root, "counts", prefix.Hash + ".json")], Directory.GetFiles(root, "*", SearchOption.AllDirectories));
            NoLeak("below the threshold", log, replies, root);

            // The third request starts collection; replies that end of their own accord are held from then on.
            for (int seed = 2; seed < 42 && dynamic.Store.Counts(prefix.Hash)!.Held == 0; seed++)
            {
                Heard(await Chat(s, AskSecret("rec", $"Prudence Quillfeather asks after parcel {seed}", maxTokens: 300, temperature: 1, seed: seed)));
                Assert.True(dynamic.Store.Counts(prefix.Hash)!.Collecting);
            }
            counts = dynamic.Store.Counts(prefix.Hash)!;
            Assert.True(counts.TextHeld);
            Assert.True(counts.Held > 0, "no reply ended of its own accord in 40 tries");
            status = await Status(s, "rec");
            listed = status["prefixes"]!.AsArray().Single(p => p!["hash"]!.GetValue<string>() == prefix.Hash)!;
            Assert.True(listed["collecting"]!.GetValue<bool>());
            Assert.True(listed["text_held"]!.GetValue<bool>());
            Assert.Equal(counts.Held, listed["candidates_held"]!.GetValue<int>());
            Assert.Null(listed["tools"]);
            Assert.Null(listed["system_chars"]);
            Assert.All(listed["scenarios"]!.AsArray(), sc => Assert.Null(sc!["label"]));
            Assert.Empty(LeakScan.Text(status.ToJsonString(), DynamicAdapterMemoryTests.Secrets));   // the status shows no text either
            dynamic.Store.FlushCounts();
            NoLeak("collecting", log, replies, root);
            Assert.False(Directory.Exists(Path.Combine(root, "candidates")));
        }
        finally
        {
            Console.SetError(was);
        }
    }

    [Fact]
    public async Task In_memory_a_bake_reads_the_held_candidates_and_no_bake_peer_or_restart_writes_their_text()
    {
        if (!Gpu())
        {
            return;
        }
        Assert.True(SeamBuilt(), "amql_cuda.dll has no amqe_lora_add: rebuild native/amql_cuda");
        var log = CaptureLog(out var was);
        try
        {
            string lm = Engine();
            string headStore = Path.Combine(_dir.Path, "head"), memStore = Path.Combine(_dir.Path, "peer-memory"), diskStore = Path.Combine(_dir.Path, "peer-disk");
            await using var peerMem = await Start(InMemory(DynamicAdapterMode.On, collectAfter: 2), memStore, null, lm, ("on", null));
            // A peer that keeps text on disk takes a version with hashes, and records nothing of these requests.
            await using var peerDisk = await Start(InMemory(DynamicAdapterMode.On, collectAfter: 1000) with { Candidates = DynamicCandidateStorage.Disk }, diskStore, null, lm, ("on", null));
            Served? head = await Start(InMemory(DynamicAdapterMode.On, collectAfter: 2), headStore,
                [peerMem.Http.BaseAddress!.ToString().TrimEnd('/'), peerDisk.Http.BaseAddress!.ToString().TrimEnd('/')], lm, ("on", null));
            try
            {
                string headRoot = DynamicAdapterHost.RootFor(head.Settings, "on", Engine());
                string memRoot = DynamicAdapterHost.RootFor(peerMem.Settings, "on", Engine());
                string diskRoot = DynamicAdapterHost.RootFor(peerDisk.Settings, "on", Engine());
                var host = head.Registry.Find("on")!.Host!;
                var dynamic = host.DynamicAdapters(head.Settings)!;
                var prefix = ScenarioHash.Prefix(DynamicAdapterMemoryTests.System, SecretTools());
                var mine = AskSecret("on", "Prudence Quillfeather asks after parcel 99");
                string[] roots = [headRoot, memRoot, diskRoot];

                // Nothing to bake before the prefix is collecting.
                await Chat(head, mine);
                var (code, job) = await Send(head, HttpMethod.Post, BakeRoute, new JsonObject { ["prefix"] = prefix.Hash, ["wait"] = true });
                Assert.True(code == HttpStatusCode.OK, job.ToJsonString());
                Assert.Equal("nothing_to_bake", job["state"]!.GetValue<string>());
                Assert.Contains("not collecting yet", job.ToJsonString());
                var idleMine = await Chat(head, mine);   // the second request: collecting
                SeedSecret(dynamic, prefix, host.Generator!.Tokenizer);

                // A bake that cannot pass its gate is rejected ...
                (code, job) = await Send(head, HttpMethod.Post, BakeRoute, new JsonObject
                {
                    ["prefix"] = prefix.Hash, ["steps"] = 1, ["lr"] = 1e-9, ["early_stop"] = false, ["min_pass"] = 1.0, ["min_tail"] = 1.0, ["wait"] = true,
                });
                Assert.True(code == HttpStatusCode.OK, job.ToJsonString());
                _out.WriteLine(string.Join("\n", job["log"]!.AsArray().Select(l => l!.GetValue<string>())));
                Assert.Equal("rejected", job["state"]!.GetValue<string>());
                Assert.Empty(LeakScan.Text(job.ToJsonString(), DynamicAdapterMemoryTests.Secrets));   // nor does the job hold any
                NoLeak("after a rejected bake", log, [], roots);

                // ... a forced one is kept ready and goes to the peers ...
                (code, job) = await Send(head, HttpMethod.Post, BakeRoute, new JsonObject
                {
                    ["prefix"] = prefix.Hash, ["steps"] = 40, ["lr"] = 2e-2, ["eval_every"] = 10, ["force"] = true, ["wait"] = true,
                });
                Assert.True(code == HttpStatusCode.OK, job.ToJsonString());
                _out.WriteLine(string.Join("\n", job["log"]!.AsArray().Select(l => l!.GetValue<string>())));
                Assert.Equal("ready", job["state"]!.GetValue<string>());
                string version = job["version"]!.GetValue<string>();
                Assert.Equal(["#" + ScenarioHash.ToolHash(prefix.Hash, "lookup_qxparcel")], job["baked_tools"]!.AsArray().Select(t => t!.GetValue<string>()));
                Assert.Empty(LeakScan.Text(job.ToJsonString(), DynamicAdapterMemoryTests.Secrets));
                NoLeak("after a forced bake", log, [], roots);

                // ... and activated, it serves the prefix here and on both peers alike, its tools found by hash.
                (code, var activated) = await Send(head, HttpMethod.Post, $"/v1/models/on/dynamic-adapters/{prefix.Hash}/activate", new JsonObject());
                Assert.True(code == HttpStatusCode.OK, activated.ToJsonString());
                _out.WriteLine(activated["peers"]!.ToJsonString());
                Assert.All(activated["peers"]!.AsArray(), p => Assert.Equal("changed", p!["state"]!.GetValue<string>()));
                NoLeak("after replication", log, [], roots);
                var adapted = await Chat(head, mine);
                Assert.Equal(version, adapted["dynamic_adapter"]!["version"]!.GetValue<string>());
                int saved = adapted["usage"]!["prompt_tokens_details"]!["dynamic_saved_tokens"]!.GetValue<int>();
                Assert.True(saved > 0);
                Assert.Equal(PromptTokens(idleMine), PromptTokens(adapted) + saved);
                foreach (var peer in new[] { peerMem, peerDisk })
                {
                    var there = await Chat(peer, mine);
                    Assert.Equal(version, there["dynamic_adapter"]!["version"]!.GetValue<string>());
                    Assert.Equal(saved, there["usage"]!["prompt_tokens_details"]!["dynamic_saved_tokens"]!.GetValue<int>());
                    Assert.Equal(Logprobs(adapted), Logprobs(there));
                }
                dynamic.Store.FlushCounts();
                NoLeak("after serving", log, [], roots);
                var registry = JsonNode.Parse(File.ReadAllText(Path.Combine(headRoot, "registry.json")))!;
                _out.WriteLine(registry.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
                _out.WriteLine(File.ReadAllText(Path.Combine(headRoot, "counts", prefix.Hash + ".json")));
                _out.WriteLine(File.ReadAllText(Path.Combine(headRoot, "adapters", prefix.Hash, version, DynamicAdapterStore.DynamicFile)));
                _out.WriteLine(string.Join("\n", Directory.GetFiles(headRoot, "*", SearchOption.AllDirectories).Select(f => Path.GetRelativePath(headRoot, f))));

                // After a restart, with no text on disk, the first request on the prefix is served adapted ...
                await head.DisposeAsync();
                head = null;
                head = await Start(InMemory(DynamicAdapterMode.On, collectAfter: 2), headStore, null, lm, ("on", null));
                var first = await Chat(head, mine);
                Assert.Equal(version, first["dynamic_adapter"]!["version"]!.GetValue<string>());
                Assert.Equal(saved, first["usage"]!["prompt_tokens_details"]!["dynamic_saved_tokens"]!.GetValue<int>());
                Assert.Equal(Logprobs(adapted), Logprobs(first));
                // ... its counts came back, and a bake waits for fresh candidates.
                var restarted = head.Registry.Find("on")!.Host!.DynamicAdapters(head.Settings)!;
                Assert.True(restarted.Store.Counts(prefix.Hash)!.Seen >= 3);
                Assert.True(restarted.Store.Scenarios(prefix.Hash).Sum(x => x.Seen) >= 26);
                (code, job) = await Send(head, HttpMethod.Post, BakeRoute, new JsonObject { ["prefix"] = prefix.Hash, ["force"] = true, ["wait"] = true });
                Assert.True(code == HttpStatusCode.OK, job.ToJsonString());
                _out.WriteLine(string.Join("\n", job["log"]!.AsArray().Select(l => l!.GetValue<string>())));
                Assert.Equal("nothing_to_bake", job["state"]!.GetValue<string>());
                Assert.Contains("not enough candidates held", job.ToJsonString());
                restarted.Store.FlushCounts();
                NoLeak("after a restart", log, [], roots);
            }
            finally
            {
                if (head is not null)
                {
                    await head.DisposeAsync();
                }
            }
        }
        finally
        {
            Console.SetError(was);
        }
    }
}
