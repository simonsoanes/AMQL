using System.IO.Compression;
using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Tracing;
using Amql.Server;
using Amql.Vindex3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// Adapters a model has and does not run (docs/server.md, "Switching an adapter off and on"): listed, switched off with
/// their files and weight kept, on again as they were, and remembered by the container and the state file. The switches
/// change a serving model, which needs the batch scheduler: those run on the GPU, skipped without one, as
/// AdapterHotSwapTests' do. And a prompt traced on a server ("Tracing a prompt"), on the CPU.
/// </summary>
[Collection("AMQL_CLI")]
public sealed partial class AdapterSwitchTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private static bool Gpu()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    private sealed class Served : IAsyncDisposable
    {
        public required WebApplication App { get; init; }
        public required HttpClient Http { get; init; }
        public required ModelRegistry Registry { get; init; }

        public async ValueTask DisposeAsync()
        {
            Http.Dispose();
            await App.DisposeAsync();
            await Registry.DisposeAsync();
        }

        public async Task<JsonNode> Get(string path) => JsonNode.Parse(await Http.GetStringAsync(path))!;

        public async Task<(HttpStatusCode Status, JsonNode Body)> Send(HttpMethod method, string path, HttpContent? content = null)
        {
            using var request = new HttpRequestMessage(method, path) { Content = content };
            using var r = await Http.SendAsync(request);
            return (r.StatusCode, JsonNode.Parse(await r.Content.ReadAsStringAsync())!);
        }

        public Task<(HttpStatusCode Status, JsonNode Body)> Switch(string name, bool on, string query = "") =>
            Send(HttpMethod.Put, $"/v1/models/m/adapters/{name}/enabled{query}", Json(new JsonObject { ["enabled"] = on }));
    }

    private async Task<Served> Start(string path, bool load, JsonArray? adapters = null)
    {
        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 2) { ModelStore = _dir.Path });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        var s = new Served { App = app, Http = new HttpClient { BaseAddress = new Uri(url) }, Registry = registry };
        var body = new JsonObject { ["path"] = path, ["load"] = load };
        if (adapters is not null)
        {
            body["adapters"] = adapters;
        }
        var (status, answer) = await s.Send(HttpMethod.Put, "/v1/models/m", Json(body));
        Assert.True((int)status < 300, answer.ToJsonString());
        return s;
    }

    private static StringContent Json(JsonObject o) => new(o.ToJsonString(), Encoding.UTF8, "application/json");

    private string Container(string fixture)
    {
        string lm = Path.Combine(_dir.Path, "lm");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, fixture), lm, fixture);
        return lm;
    }

    private string Maths(string partner)
    {
        string dir = Path.Combine(_dir.Path, "src", "maths");
        EntailSparseAdapter.Write(File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "mathematics.entail.txt")), partner, dir);
        return dir;
    }

    private HttpContent LoraZip(string lm, int seed)
    {
        List<(string, string, long, long)> targets;
        using (var c = Vindex3Container.Open(lm))
        using (var store = c.CreateOperandStore())
        {
            targets = AdapterHotSwapTests.Targets(Planner.Plan(c, c.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store), store);
        }
        string dir = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", $"facts{seed}"), targets, 1.0, seed);
        string zip = Path.Combine(_dir.Path, $"facts{seed}.zip");
        ZipFile.CreateFromDirectory(dir, zip);
        var body = new ByteArrayContent(File.ReadAllBytes(zip));
        body.Headers.ContentType = new("application/zip");
        return body;
    }

    private static string[] Names(JsonNode list) => [.. list.AsArray().Select(a => (string)a!["name"]!)];

    [Fact]
    public async Task What_a_model_has_and_does_not_run_is_listed_without_loading_it()
    {
        string lm = Container("qwen-lm-tiny");
        ShippedAdapters.Attach(lm, [("maths", Maths(lm))]);
        // An upload nothing runs, an older one of its name, and one half unpacked.
        string root = ModelAdapters.Root(lm, "m");
        AdapterHotSwapTests.WriteLora(Path.Combine(root, "facts@20260101000000000"), [("o", "w", 3, 4)], 1.0, 1);
        string newest = AdapterHotSwapTests.WriteLora(Path.Combine(root, "facts@20260102000000000"), [("o", "w", 3, 4)], 1.0, 2);
        AdapterHotSwapTests.WriteLora(Path.Combine(root, "half@20260102000000000.unpacked"), [("o", "w", 3, 4)], 1.0, 3);

        await using var s = await Start(lm, load: false, adapters: []);
        var listed = await s.Get("/v1/models/m/adapters");
        Assert.Empty(listed["entail"]!.AsArray());
        var inactive = listed["inactive"]!.AsArray();
        Assert.Equal(["facts", "maths"], Names(inactive).Order());
        var maths = inactive.Single(a => (string?)a!["name"] == "maths")!;
        Assert.Equal(("entail", "built_in"), ((string?)maths["kind"], (string?)maths["origin"]));
        var facts = inactive.Single(a => (string?)a!["name"] == "facts")!;
        Assert.Equal(("lora", "added", newest), ((string?)facts["kind"], (string?)facts["origin"], (string?)facts["path"]));

        // The Explorer's answer describes each, and says what dynamic adapters there are.
        var x = await s.Get("/amql/models/m/explore");
        var described = x["running"]!["inactive"]!.AsArray().Single(a => (string?)a!["name"] == "maths")!;
        Assert.Equal("program", (string?)described["form"]);
        Assert.True((bool)described["tokenizer_matches"]!);
        Assert.NotNull(x["dynamic"]);
        // The container alone, with no server's word on what runs: what its folder says it was given.
        var given = ContainerDescription.Describe(lm)["given"]!.AsArray();
        Assert.Contains(given, a => (string?)a!["model"] == "m" && ((string?)a["name"])!.StartsWith("facts", StringComparison.Ordinal));

        Assert.Equal(HttpStatusCode.BadRequest, (await s.Send(HttpMethod.Put, "/v1/models/m/adapters/maths/enabled", Json(new JsonObject()))).Status);
        Assert.Equal(HttpStatusCode.NotFound, (await s.Switch("nothing", true)).Status);
        Assert.Equal(HttpStatusCode.NotFound, (await s.Switch("nothing", false)).Status);
        Assert.Equal(HttpStatusCode.OK, (await s.Switch("maths", false)).Status);   // already off: nothing to do, nothing loaded
        Assert.Equal(ModelState.Unloaded, s.Registry.Find("m")!.State);
    }

    [Fact]
    public async Task An_adapter_switched_off_is_kept_and_switched_on_runs_as_it_did()
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Container("qwen-lm-engine");
        ShippedAdapters.Attach(lm, [("maths", Maths(lm))]);
        await using var s = await Start(lm, load: true, adapters: ["maths"]);
        var model = s.Registry.Find("m")!;
        var host = model.Host!;
        async Task<string> Fingerprint() => (string)(await s.Get("/v1/models/m"))["fingerprint"]!;
        var (status, put) = await s.Send(HttpMethod.Put, "/v1/models/m/adapters/facts?weight=0.5", LoraZip(lm, 5));
        Assert.True(status == HttpStatusCode.Created, put.ToJsonString());
        string both = await Fingerprint(), folder = Assert.Single(host.Loras).Dir;

        // Off: not run, listed with its weight, its files where they were; the container remembers it.
        (status, var off) = await s.Switch("facts", false);
        Assert.True(status == HttpStatusCode.OK, off.ToJsonString());
        Assert.Equal("switched_off", (string?)off["changed"]!["action"]);
        Assert.Empty(host.Loras);
        var kept = Assert.Single(off["inactive"]!.AsArray())!;
        Assert.Equal(("facts", 0.5, folder), ((string?)kept["name"], (double?)kept["weight"], (string?)kept["path"]));
        Assert.True(File.Exists(Path.Combine(folder, LoraAdapter.TensorsFile)));
        Assert.NotEqual(both, await Fingerprint());
        Assert.Equal(new OffAdapter(folder, "lora", 0.5), Assert.Single(model.Spec.Off!));
        var carried = ModelAdapters.With(new ConfiguredModel("m", lm, null, new ModelDefaults()));
        Assert.Equal(new OffAdapter(folder, "lora", 0.5), Assert.Single(carried.Off!));
        Assert.Empty(carried.Loras ?? []);

        // The built-in Entail adapter too; nothing sweeps the LoRA that is off.
        (status, off) = await s.Switch("maths", false);
        Assert.True(status == HttpStatusCode.OK, off.ToJsonString());
        Assert.Empty(host.AdapterNames);
        Assert.Equal(["facts", "maths"], Names(off["inactive"]!).Order());
        Assert.True(Directory.Exists(folder));

        // A model loaded again runs neither, and still has both.
        Assert.Equal(HttpStatusCode.OK, (await s.Send(HttpMethod.Post, "/v1/models/m/unload")).Status);
        Assert.Equal(["facts", "maths"], Names((await s.Get("/v1/models/m/adapters"))["inactive"]!).Order());

        // On again (the model is loaded for it): the same weight, and the same state as before.
        (status, var on) = await s.Switch("facts", true);
        Assert.True(status is HttpStatusCode.OK or HttpStatusCode.Created, on.ToJsonString());
        (status, on) = await s.Switch("maths", true, "?kind=entail");
        Assert.True(status is HttpStatusCode.OK or HttpStatusCode.Created, on.ToJsonString());
        Assert.Empty(on["inactive"]!.AsArray());
        var lora = Assert.Single(model.Host!.Loras);
        Assert.Equal((folder, 0.5), (lora.Dir, lora.Weight));
        Assert.Equal(both, await Fingerprint());
        Assert.Empty(model.Spec.Off ?? []);
    }

    [Fact]
    public async Task One_that_is_off_is_replaced_by_a_new_one_of_its_name_and_deleted_when_asked()
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Container("qwen-lm-engine");
        ShippedAdapters.Attach(lm, [("maths", Maths(lm))]);
        await using var s = await Start(lm, load: true, adapters: []);
        var model = s.Registry.Find("m")!;
        Assert.Equal(HttpStatusCode.Created, (await s.Send(HttpMethod.Put, "/v1/models/m/adapters/facts", LoraZip(lm, 5))).Status);
        string first = Assert.Single(model.Host!.Loras).Dir;
        Assert.Equal(HttpStatusCode.OK, (await s.Switch("facts", false)).Status);
        Assert.Equal(HttpStatusCode.Created, (await s.Send(HttpMethod.Put, "/v1/models/m/adapters/facts", LoraZip(lm, 6))).Status);
        string second = Assert.Single(model.Host!.Loras).Dir;
        Assert.NotEqual(first, second);
        Assert.False(Directory.Exists(first));

        Assert.Equal(HttpStatusCode.OK, (await s.Switch("facts", false)).Status);
        Assert.True(Directory.Exists(second));
        var (status, gone) = await s.Send(HttpMethod.Delete, "/v1/models/m/adapters/facts");
        Assert.True(status == HttpStatusCode.OK, gone.ToJsonString());
        Assert.Equal(["maths"], Names(gone["inactive"]!));
        Assert.False(Directory.Exists(second));
        Assert.Equal(HttpStatusCode.NotFound, (await s.Switch("facts", true)).Status);

        // The container's own stays the container's.
        (status, var refused) = await s.Send(HttpMethod.Delete, "/v1/models/m/adapters/maths");
        Assert.Equal(HttpStatusCode.Conflict, status);
        Assert.Contains("adapter_built_in", refused.ToJsonString());
        Assert.True(Directory.Exists(Path.Combine(lm, ShippedAdapters.Folder, "maths")));
    }

    [Fact]
    public async Task A_prompt_is_traced_on_the_server_and_read_back_as_a_local_trace_is()
    {
        string lm = Container("qwen-lm-tiny");
        string? before = Environment.GetEnvironmentVariable("AMQL_CLI");
        Environment.SetEnvironmentVariable("AMQL_CLI", null);
        try
        {
            await using var s = await Start(lm, load: false);
            foreach (string at in new[] { "/amql/models/m/trace", "/amql/containers/lm/trace" })
            {
                using var r = await s.Http.PostAsync(at, Json(new JsonObject { ["prompt"] = "12+34=", ["steps"] = 2, ["logit_lens"] = true, ["max_ram_gb"] = 1 }));
                string text = await r.Content.ReadAsStringAsync();
                Assert.True(r.IsSuccessStatusCode, text);
                Assert.Equal("application/x-ndjson", r.Content.Headers.ContentType!.MediaType);
                var kinds = text.Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(l => (string)JsonNode.Parse(l)!["kind"]!).ToList();
                Assert.Equal("exit", kinds[^1]);
                Assert.Equal(0, (int)JsonNode.Parse(text.TrimEnd().Split('\n')[^1])!["code"]!);
                Assert.Contains("header", kinds);
                Assert.Contains("node", kinds);
                Assert.Contains("end", kinds);
                string file = Path.Combine(_dir.Path, "trace.ndjson");
                File.WriteAllText(file, text);
                Assert.NotNull(TraceRecorder.ReadStream(file));
            }
            Assert.Equal(ModelState.Unloaded, s.Registry.Find("m")!.State);   // the served model has no part in it

            var (status, whole) = await s.Send(HttpMethod.Post, "/amql/models/m/trace",
                Json(new JsonObject { ["prompt"] = "12+34=", ["steps"] = 1, ["max_ram_gb"] = 1, ["stream"] = false }));
            Assert.Equal(HttpStatusCode.OK, status);
            Assert.Equal("exit", (string?)whole["records"]!.AsArray()[^1]!["kind"]);

            // One at a time; and a caller that goes away ends its run, so the next one starts.
            JsonObject one = new() { ["prompt"] = "12+34=", ["steps"] = 1, ["max_ram_gb"] = 1, ["stream"] = false };
            using (var request = new HttpRequestMessage(HttpMethod.Post, "/amql/models/m/trace")
                   { Content = Json(new JsonObject { ["prompt"] = "12+34=", ["steps"] = 4096, ["max_ram_gb"] = 1, ["attention"] = true, ["logit_lens"] = true }) })
            using (var running = await s.Http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead))
            {
                Assert.True(running.IsSuccessStatusCode);
                (status, var busy) = await s.Send(HttpMethod.Post, "/amql/models/m/trace", Json(one));
                Assert.Equal(HttpStatusCode.Conflict, status);
                Assert.Contains("trace_busy", busy.ToJsonString());
            }
            var waited = System.Diagnostics.Stopwatch.StartNew();
            while ((status = (await s.Send(HttpMethod.Post, "/amql/models/m/trace", Json(one))).Status) == HttpStatusCode.Conflict && waited.Elapsed.TotalSeconds < 20)
            {
                await Task.Delay(100);
            }
            Assert.Equal(HttpStatusCode.OK, status);

            Assert.Equal(HttpStatusCode.BadRequest, (await s.Send(HttpMethod.Post, "/amql/models/m/trace", Json(new JsonObject()))).Status);
            Assert.Equal(HttpStatusCode.BadRequest, (await s.Send(HttpMethod.Post, "/amql/models/m/trace",
                Json(new JsonObject { ["prompt"] = "a", ["steps"] = 0 }))).Status);
            Assert.Equal(HttpStatusCode.NotFound, (await s.Send(HttpMethod.Post, "/amql/models/none/trace", Json(new JsonObject { ["prompt"] = "a" }))).Status);
        }
        finally
        {
            Environment.SetEnvironmentVariable("AMQL_CLI", before);
        }
    }
}
