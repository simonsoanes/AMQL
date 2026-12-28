using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Server;
using Amql.Vindex3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>The settings a model carries in its container (docs/server.md, "Settings a model carries").</summary>
[Collection("gpu")]
public sealed class ModelSettingsTests(ServerClusterTests.ChatModel chat) : IClassFixture<ServerClusterTests.ChatModel>, IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private static KeyValuePair<string, JsonNode?> Set(string key, JsonNode? value) => KeyValuePair.Create(key, value);

    private string Folder(string name)
    {
        string dir = Path.Combine(_dir.Path, name);
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "index.json"), "{}");
        return dir;
    }

    private string Copy(string name)
    {
        string dir = Path.Combine(_dir.Path, name);
        foreach (string file in Directory.EnumerateFiles(chat.Lm, "*", SearchOption.AllDirectories))
        {
            string to = Path.Combine(dir, Path.GetRelativePath(chat.Lm, file));
            Directory.CreateDirectory(Path.GetDirectoryName(to)!);
            File.Copy(file, to);
        }
        return dir;
    }

    [Fact]
    public void Every_setting_in_the_catalogue_can_be_shown_checked_and_explained()
    {
        Assert.Equal(ModelSettings.Catalogue.Count, ModelSettings.Catalogue.Select(s => s.Key).Distinct().Count());
        foreach (var s in ModelSettings.Catalogue)
        {
            Assert.All(new[] { s.Key, s.Group, s.Title, s.Help, s.Unset }, t => Assert.False(string.IsNullOrWhiteSpace(t), s.Key));
            Assert.Equal(s.Kind == SettingKind.Choice, s.Choices.Count > 0);
            JsonNode value = s.Kind switch
            {
                SettingKind.Choice => s.Choices[^1].Value,
                SettingKind.Toggle => true,
                _ => s.Min ?? 1,
            };
            // As JSON and as typed text it is the same value, read back in its own type.
            Assert.True(JsonNode.DeepEquals(s.Check(value), s.Check(value.ToString())), s.Key);
            Assert.NotEmpty(s.Show(s.Check(value)));
            var one = ModelSettings.Empty.With([Set(s.Key, value)]);
            _ = s.Kind switch
            {
                SettingKind.Choice => (object?)one.Choice(s.Key),
                SettingKind.Toggle => one.Flag(s.Key),
                SettingKind.Integer => one.Whole(s.Key),
                _ => one.Number(s.Key),
            } ?? throw new InvalidOperationException(s.Key);
        }
        Assert.True(ModelSettings.Find("copy_match")!.Max <= CopyDraftIndex.LongestMatch);
        Assert.True(ModelSettings.Find("max_drafts")!.Max <= GpuEngine.MaxDrafts);
        Assert.Equal(ContextExtension.Methods.Order(), ModelSettings.Find("rope_extend")!.Choices.Select(c => c.Value).Order());
        Assert.Throws<KeyNotFoundException>(() => ModelSettings.Empty.Flag("no_such_setting"));
    }

    [Fact]
    public void They_are_kept_in_the_container_and_a_bad_file_never_stops_a_model()
    {
        string dir = Folder("c"), file = Path.Combine(dir, ModelSettings.FileName);
        Assert.True(ModelSettings.Load(dir).IsEmpty);
        ModelSettings.Change(dir, [Set("draft_together", "Drafter"), Set("temperature", "0.7"), Set("max_context", "256K"), Set("think", false)]);
        var now = ModelSettings.Load(dir);
        Assert.Equal(("drafter", 0.7, 262144, (bool?)false), (now.Choice("draft_together"), now.Number("temperature"), now.Whole("max_context"), now.Flag("think")));
        Assert.Equal(262144, now.Context!.Length);

        // One bad value changes nothing at all.
        foreach (var (key, bad) in new[] { ("temperature", "warm"), ("temperature", "9"), ("draft_alone", "sometimes"), ("max_drafts", "2.5"), ("think", "perhaps"), ("nonsense", "1") })
        {
            var e = Assert.Throws<FormatException>(() => ModelSettings.Change(dir, [Set("top_k", 5), Set(key, bad)]));
            Assert.Contains(key, e.Message);
        }
        Assert.Null(ModelSettings.Load(dir).Whole("top_k"));

        // What a newer build wrote is kept; what does not fit is named and left out.
        File.WriteAllText(file, """{"version": 1, "settings": {"from_the_future": [1, 2], "top_k": 40, "top_p": 7}}""");
        now = ModelSettings.Load(dir);
        Assert.Equal((40, (double?)null, 2), (now.Whole("top_k"), now.Number("top_p"), now.Problems.Count));
        ModelSettings.Change(dir, [Set("top_k", null), Set("think", true)]);
        var written = JsonNode.Parse(File.ReadAllText(file))!["settings"]!.AsObject();
        Assert.Equal(["think", "from_the_future"], written.Select(p => p.Key));
        File.WriteAllText(file, "{ not json");
        Assert.True(ModelSettings.Load(dir).IsEmpty);
        Assert.Single(ModelSettings.Load(dir).Problems);

        // Nothing set, no file; and a copy follows its original either way.
        ModelSettings.Change(dir, [Set("think", true)]);
        string copy = Folder("copy");
        ModelSettings.Carry(dir, copy);
        Assert.True(ModelSettings.Load(copy).Flag("think"));
        ModelSettings.Change(dir, [Set("think", null)]);
        Assert.False(File.Exists(file));
        ModelSettings.Carry(dir, copy);
        Assert.True(ModelSettings.Load(copy).IsEmpty);
        Assert.Contains(ModelSettings.FileName, HfAncillaryFiles.Names);
    }

    [Fact]
    public void Changing_them_leaves_kept_conversations_alone()
    {
        string dir = Folder("c");
        string before = KvPageStore.Fingerprint(dir, "g");
        ModelSettings.Change(dir, [Set("temperature", 0.5)]);
        Assert.Equal(before, KvPageStore.Fingerprint(dir, "g"));
    }

    [Fact]
    public void They_come_after_the_servers_own_entry_and_before_the_makers()
    {
        string dir = Folder("c");
        File.WriteAllText(Path.Combine(dir, "generation_config.json"), """{"temperature": 0.6, "top_p": 0.95, "top_k": 20}""");
        var settings = ModelSettings.Empty.With([Set("temperature", 0.3), Set("top_p", 0.5), Set("thinking_budget", 0)]);
        var d = GenerationDefaults.Fill(GenerationDefaults.Fill(new ModelDefaults(Temperature: 1.1f), settings), dir);
        Assert.Equal((1.1f, 0.5f, 20, 0), (d.Temperature, d.TopP, d.TopK, d.ThinkingBudget));
    }

    [Fact]
    public void The_plan_takes_its_formats_and_drafter_from_them()
    {
        string path = Path.Combine(_dir.Path, "drafted");
        GenerateMtp.Transform(chat.Lm, path, Array.Empty<int>());
        ComponentOpPlan Plan()
        {
            using var container = Vindex3Container.Open(path);
            using var store = container.CreateOperandStore();
            return Planner.Plan(container, "target", store);
        }
        using (var container = Vindex3Container.Open(path))
        {
            Assert.Equal(["mtp"], ModelSettings.DraftersOf(container.Graph!));
        }
        Assert.Null(Plan().DrafterChoice);
        Assert.Null(Plan().PromptChunkRows);
        ModelSettings.Change(path, [Set("prompt_chunk", "4K")]);
        Assert.Equal(4096, Plan().PromptChunkRows);
        Assert.Equal(4096, Plan().With(null, null).PromptChunkRows);
        Assert.Throws<FormatException>(() => ModelSettings.Change(path, [Set("prompt_chunk", 513)]));
        ModelSettings.Change(path, [Set("prompt_chunk", null)]);
        Assert.Null(Plan().PromptChunkRows);
        Assert.Null(Plan().ForReading().FourBitReads);
        ModelSettings.Change(path, [Set("four_bit_reads", 300)]);
        Assert.Equal((300, true), (Plan().ForReading().FourBitReads, Plan().ForReading().ReadsOnly));
        Assert.False(Plan().ReadsOnly);
        ModelSettings.Change(path, [Set("four_bit_reads", null)]);
        ModelSettings.Change(path, [Set("drafter", "none"), Set("kv_format", "f32")]);
        Assert.Equal(("none", "f32"), (Plan().DrafterChoice, Plan().KvFormat));

        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        bool HasDrafter(int rows)
        {
            using var container = Vindex3Container.Open(path);
            using var store = container.CreateOperandStore();
            using var session = new DecodeSession(Planner.Plan(container, "target", store), store) { ExactGpuPrefill = true };
            session.Prefill([1]);
            Assert.Equal(rows, session.DeviceEngine()!.PromptChunkRows);
            return session.DeviceEngine()!.HasDrafter;
        }
        Assert.False(HasDrafter(GpuEngine.ChunkRows));
        ModelSettings.Change(path, [Set("drafter", null), Set("prompt_chunk", 4096)]);
        Assert.True(HasDrafter(4096));
    }

    [Fact]
    public async Task A_server_shows_changes_and_applies_them()
    {
        string lm = Copy("lm");
        await using var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        await using var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 4));
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        using var http = new HttpClient { BaseAddress = new Uri(app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First()) };
        async Task<(HttpStatusCode Status, JsonObject Body)> Send(HttpMethod method, string path, string? body = null)
        {
            using var request = new HttpRequestMessage(method, path) { Content = body is null ? null : new StringContent(body, Encoding.UTF8, "application/json") };
            using var response = await http.SendAsync(request);
            return (response.StatusCode, JsonNode.Parse(await response.Content.ReadAsStringAsync())!.AsObject());
        }
        static JsonObject Row(JsonObject described, string key) => described["groups"]!.AsArray()
            .SelectMany(g => g!["settings"]!.AsArray()).Select(s => s!.AsObject()).Single(s => (string?)s["key"] == key);

        await Send(HttpMethod.Put, "/v1/models/m", $$"""{"path": {{JsonSerializer.Serialize(lm)}}, "top_k": 7}""");
        var (status, shown) = await Send(HttpMethod.Get, "/v1/models/m/settings");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Empty(shown["settings"]!.AsObject());
        Assert.Equal(ModelSettings.Catalogue.Count, shown["groups"]!.AsArray().Sum(g => g!["settings"]!.AsArray().Count));
        Assert.Equal((7, "this server's own entry for the model"), ((int)Row(shown, "top_k")["in_use"]!, (string)Row(shown, "top_k")["from"]!));
        Assert.Equal("this model holds no n-gram table", (string?)Row(shown, "ngram_format")["idle"]);

        // Set before the model is loaded: read as it loads.
        (status, _) = await Send(HttpMethod.Put, "/v1/models/m/settings", """{"settings": {"max_tokens": 3, "top_k": 9, "max_context": 512}}""");
        Assert.Equal(HttpStatusCode.OK, status);
        const string ask = """{"model": "m", "messages": [{"role": "user", "content": "Hello"}]}""";
        async Task<int> Said() => (int)(await Send(HttpMethod.Post, "/v1/chat/completions", ask)).Body["usage"]!["completion_tokens"]!;
        Assert.InRange(await Said(), 1, 3);
        var host = registry.Find("m")!.Host!;
        Assert.Equal((3, 7), (host.Defaults.MaxTokens, host.Defaults.TopK));   // the server's own entry comes first
        Assert.Equal(512, host.Context!.Length);
        Assert.Null(registry.Find("m")!.Spec.Context);                       // and stays the server's own
        Assert.Null(registry.Find("m")!.Spec.Defaults.MaxTokens);

        // While it runs: at once, but for what is read at load.
        (_, shown) = await Send(HttpMethod.Put, "/v1/models/m/settings", """{"settings": {"max_tokens": 1, "loop_guard": false, "kv_format": "f32"}}""");
        Assert.Same(host, registry.Find("m")!.Host);
        Assert.Equal((1, (bool?)false), (host.Defaults.MaxTokens, host.Generator!.Settings.Flag("loop_guard")));
        Assert.Equal(["kv_format"], shown["needs_reload"]!.AsArray().Select(k => (string)k!));
        Assert.Equal(1, await Said());
        (_, shown) = await Send(HttpMethod.Put, "/v1/models/m/settings", """{"settings": {}, "reload": true}""");
        Assert.Empty(shown["needs_reload"]!.AsArray());
        Assert.NotSame(host, registry.Find("m")!.Host);

        // Cleared, and refused when wrong.
        await Send(HttpMethod.Put, "/v1/models/m/settings", """{"settings": {"max_tokens": null}}""");
        Assert.Null(registry.Find("m")!.Host!.Defaults.MaxTokens);
        (status, var refused) = await Send(HttpMethod.Put, "/v1/models/m/settings", """{"settings": {"top_p": 3}}""");
        Assert.Equal((HttpStatusCode.BadRequest, true), (status, ((string)refused["error"]!["message"]!).Contains("top_p")));
        Assert.Equal(HttpStatusCode.BadRequest, (await Send(HttpMethod.Put, "/v1/models/m/settings", "{}")).Status);
        Assert.Equal(HttpStatusCode.NotFound, (await Send(HttpMethod.Get, "/v1/models/other/settings")).Status);
        await app.StopAsync();
    }

    [Fact]
    public async Task A_change_is_repeated_on_the_peer_that_serves_the_container()
    {
        async Task<(ModelRegistry Registry, WebApplication App, HttpClient Http)> Serve(string name, params string[] peers)
        {
            var registry = new ModelRegistry(new LocalModelLoader(warm: false));
            var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 4) { Peers = peers });
            app.Urls.Add("http://127.0.0.1:0");
            await app.StartAsync();
            var http = new HttpClient { BaseAddress = new Uri(app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First()) };
            string body = $$"""{"path": {{JsonSerializer.Serialize(Copy(name))}}, "load": true}""";
            using var put = await http.PutAsync($"/v1/models/{name}", new StringContent(body, Encoding.UTF8, "application/json"));
            Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
            return (registry, app, http);
        }
        var there = await Serve("there");
        var here = await Serve("here", there.Http.BaseAddress!.ToString().TrimEnd('/'));
        try
        {
            async Task<JsonObject> Put(string path, string settings)
            {
                using var answer = await here.Http.PutAsync(path, new StringContent($$"""{"settings": {{settings}}}""", Encoding.UTF8, "application/json"));
                string text = await answer.Content.ReadAsStringAsync();
                Assert.True(answer.IsSuccessStatusCode, text);
                return JsonNode.Parse(text)!.AsObject();
            }
            var peer = Assert.Single((await Put("/v1/models/here/settings", """{"top_k": 12}"""))["peers"]!.AsArray())!;
            Assert.Equal("changed", (string?)peer["state"]);
            var (mine, theirs) = (here.Registry.Find("here")!, there.Registry.Find("there")!);
            Assert.Equal((12, 12), (mine.Host!.Defaults.TopK, theirs.Host!.Defaults.TopK));
            Assert.Equal(12, ModelSettings.Load(theirs.Spec.Path).Whole("top_k"));
            Assert.Null((await Put("/v1/models/here/settings?peers=none", """{"top_k": null}"""))["peers"]);
            Assert.Equal((null, 12), (mine.Host!.Settings.Whole("top_k"), theirs.Host!.Settings.Whole("top_k")));
        }
        finally
        {
            foreach (var (registry, app, http) in new[] { here, there })
            {
                http.Dispose();
                await app.StopAsync();
                await registry.DisposeAsync();
            }
        }
    }

    [Fact]
    public void Studio_draws_the_form_from_the_description_and_sends_only_what_changed()
    {
        var settings = ModelSettings.Empty.With([Set("draft_together", "copy"), Set("temperature", 0.7), Set("think", true)]);
        var described = settings.Describe(null, s => s.Key == "top_k" ? (7, "this server's own entry for the model") : null);
        described["model"] = "m";
        described["loaded"] = true;
        described["needs_reload"] = new JsonArray("kv_format");
        described = JsonNode.Parse(described.ToJsonString())!.AsObject();   // as it comes from a server
        var form = Amql.Gui.Services.ModelSettingsForm.Read(described);
        Assert.Equal(ModelSettings.Catalogue.Select(s => s.Key), form.Rows.Select(r => r.Key));
        Assert.False(form.Changed);
        Assert.Empty(form.Changes());
        var rows = form.Rows.ToDictionary(r => r.Key);
        Assert.Equal(("copy", "0.7", "true", ""), (rows["draft_together"].Text, rows["temperature"].Text, rows["think"].Text, rows["max_tokens"].Text));
        Assert.Equal(["", "true", "false"], rows["think"].Choices.Select(c => c.Value));
        Assert.Contains("7", rows["top_k"].Note);
        Assert.True(form.Loaded);
        Assert.Contains("Conversation memory format", Amql.Gui.Services.ModelSettingsForm.Said(described));

        rows["draft_together"].Text = "drafter";
        rows["temperature"].Text = "";
        rows["max_context"].Text = " 64K ";
        rows["max_tokens"].Text = "  ";
        Assert.Equal("""{"draft_together":"drafter","temperature":null,"max_context":"64K"}""", form.Changes().ToJsonString());
        var now = settings.With(form.Changes());
        Assert.Equal(("drafter", (double?)null, 65536, (bool?)true), (now.Choice("draft_together"), now.Number("temperature"), now.Whole("max_context"), now.Flag("think")));
    }
}
