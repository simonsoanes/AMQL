using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Hf;
using Amql.Inference;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// Looking into a container without its files (docs/server.md, "Exploring a model"): the description Studio's
/// Explorer draws, an object's tensors and a window of one, an adapter carried and taken out again, and the
/// server's explore routes for a model (not loaded: no GPU needed) and a container of its model store.
/// </summary>
public sealed class ExploreRoutesTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private string Tiny(string name)
    {
        string dir = Path.Combine(_dir.Path, name);
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), dir, "qwen-lm-tiny");
        return dir;
    }

    private string Maths(string partner)
    {
        string dir = Path.Combine(_dir.Path, "src", "maths");
        EntailSparseAdapter.Write(File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "mathematics.entail.txt")), partner, dir);
        return dir;
    }

    [Fact]
    public void A_container_is_described_with_its_adapters_and_tensors_read_as_a_window()
    {
        string lm = Tiny("lm");
        var d = ContainerDescription.Describe(lm);
        Assert.Equal("qwen-lm-tiny", (string?)d["index"]!["model"]);
        Assert.NotEmpty(d["components"]!.AsArray());
        Assert.Empty(d["adapters"]!.AsArray());
        var objects = d["objects"]!.AsArray().OfType<JsonObject>().ToList();
        Assert.NotEmpty(objects);

        // Every object lists the tensors its segment holds, and each can be read as a window.
        var obj = objects.First(o => (int?)o["tensors"] > 0);
        string id = (string)obj["id"]!;
        var tensors = ContainerDescription.Tensors(lm, id).OfType<JsonObject>().ToList();
        Assert.Equal((int)obj["tensors"]!, tensors.Count);
        var matrix = tensors.First(t => t["shape"]!.AsArray().Count == 2);
        long rows = (long)matrix["shape"]![0]!, cols = (long)matrix["shape"]![1]!;
        var w = ContainerDescription.Tensor(lm, id, (string)matrix["name"]!, rows: 3, cols: 2);
        Assert.Equal([Math.Min(rows, 3), Math.Min(cols, 2)], w["window"]!.AsArray().Select(x => (long)x!));
        Assert.Equal([rows, cols], w["shape"]!.AsArray().Select(x => (long)x!));
        Assert.Equal(Math.Min(rows, 3) * Math.Min(cols, 2), w["values"]!.AsArray().Count);
        Assert.Equal(rows * cols, (long)w["stats"]!["count"]!);

        // The window is the tensor's own first rows and columns.
        using (var container = Amql.Vindex3.Vindex3Container.Open(lm))
        using (var store = container.CreateOperandStore())
        {
            var all = store.ResolveWidened(id, (string)matrix["name"]!).Values;
            Assert.Equal(all[1 * (int)cols + 1], (float)w["values"]![1 * (int)Math.Min(cols, 2) + 1]!);
        }

        // An adapter carried, described, then taken out.
        string maths = Maths(lm);
        ShippedAdapters.Attach(lm, [("maths", maths)]);
        var adapter = Assert.Single(ContainerDescription.Describe(lm)["adapters"]!.AsArray())!;
        Assert.Equal("maths", (string?)adapter["name"]);
        Assert.Equal("entail", (string?)adapter["kind"]);
        Assert.Equal("program", (string?)adapter["form"]);
        Assert.True((bool)adapter["tokenizer_matches"]!);
        Assert.True((long)adapter["bytes"]! > 0);

        Assert.True(ShippedAdapters.Detach(lm, "maths"));
        Assert.False(ShippedAdapters.Detach(lm, "maths"));
        Assert.Empty(ShippedAdapters.List(lm));
        Assert.False(Directory.Exists(Path.Combine(lm, ShippedAdapters.Folder, "maths")));
        Assert.Null(JsonNode.Parse(File.ReadAllText(Path.Combine(lm, "index.json")))!["adapters"]);
        Assert.NotNull(Amql.Vindex3.Vindex3Container.Open(lm));   // still a container
    }

    // Two concepts, three layers of four experts; the middle layer routes nothing.
    private static ExpertMap Map() => new(3, 4, 0.5f, weighs: false,
        [new("python", "code"), new("rust", "code")],
        [
            2, -1, -1, 0,    0, 0, 0, 0,    0.5f, 1, -1, -0.5f,
            -1, 1.5f, 0, -0.5f,    0, 0, 0, 0,    1, 0, -2, 1,
        ],
        new Dictionary<string, string> { ["py"] = "python" }, new Dictionary<string, List<string>> { ["programming"] = ["python", "rust"] }, "a note");

    [Fact]
    public void An_expert_map_is_described_and_read_by_concept_by_expert_and_by_what_each_expert_is_for()
    {
        string lm = Tiny("lm");
        Assert.Null(ContainerDescription.Describe(lm)["experts"]);
        Assert.Throws<KeyNotFoundException>(() => ExpertMapDescription.Values(lm));

        Map().Save(ExpertMap.FolderOf(lm));
        var s = ContainerDescription.Describe(lm)["experts"]!;
        Assert.Equal((3, 4, "a note"), ((int)s["layers"]!, (int)s["experts"]!, (string?)s["note"]));
        var python = s["concepts"]![0]!;
        Assert.Equal(("python", "code", "py"), ((string?)python["name"], (string?)python["kind"], (string?)python["aliases"]![0]));
        Assert.Equal([(0, 0, 2.0, 3.0), (2, 1, 1.0, 1.0), (2, 0, 0.5, -0.5)],
            python["top"]!.AsArray().Select(t => ((int)t!["layer"]!, (int)t["expert"]!, (double)t["value"]!, (double)t["ahead"]!)));
        Assert.Equal("rust", (string?)s["groups"]!["programming"]![1]);

        static IEnumerable<double> Read(JsonNode d) => d["values"]!.AsArray().Select(v => (double)v!);
        Assert.Equal([2, -1, -1, 0, 0, 0, 0, 0, 0.5, 1, -1, -0.5], Read(ExpertMapDescription.Values(lm, "PY")));
        Assert.Equal([0.5, 0.25, -0.5, -0.25, 0, 0, 0, 0, 0.75, 0.5, -1.5, 0.25], Read(ExpertMapDescription.Values(lm, "programming")));

        var all = ExpertMapDescription.Values(lm);
        Assert.Equal([2, 1.5, 0, 0, 0, 0, 0, 0, 1, 1, -1, 1], Read(all));
        Assert.Equal([0, 1, 1, 0, null, null, null, null, 1, 0, 0, 1], all["concept"]!.AsArray().Select(c => (int?)c));

        Assert.Equal([3, 2.5, 1, 0.5, 0, 0, 0, 0, 0.5, 1, 1, 1.5], all["ahead"]!.AsArray().Select(v => (double)v!));

        // Values at the bound are alike, whatever their layer's mean left of them: the expert of one concept alone comes first.
        string held = Path.Combine(_dir.Path, "held");
        new ExpertMap(1, 3, 0.5f, false, [new("a", "x"), new("b", "x")], [3.25f, 2.75f, 2, 3, -1, 0]).Save(ExpertMap.FolderOf(held));
        Assert.Equal([1, 0, 2], ExpertMapDescription.Values(held, "a")["top"]!.AsArray().Select(t => (int)t!["expert"]!));

        var one = ExpertMapDescription.Values(lm, layer: 0, expert: 1)["concepts"]!.AsArray();
        Assert.Equal([("rust", 1.5), ("python", -1.0)], one.Select(c => ((string)c!["name"]!, (double)c["value"]!)));

        Assert.Throws<KeyNotFoundException>(() => ExpertMapDescription.Values(lm, "cobol"));
        Assert.Throws<KeyNotFoundException>(() => ExpertMapDescription.Values(lm, layer: 3, expert: 0));
        Assert.Throws<KeyNotFoundException>(() => ExpertMapDescription.Values(lm, layer: 0));

        // A map that cannot be read does not keep the rest of the container from being described.
        File.WriteAllBytes(Path.Combine(ExpertMap.FolderOf(lm), "map.bin"), [0, 0]);
        var d = ContainerDescription.Describe(lm);
        Assert.NotNull(d["experts"]!["error"]);
        Assert.NotEmpty(d["objects"]!.AsArray());
        Assert.Throws<InvalidDataException>(() => ExpertMapDescription.Values(lm));
    }

    [Fact]
    public async Task A_server_describes_its_models_and_store_containers_over_http()
    {
        string store = Path.Combine(_dir.Path, "store");
        Directory.CreateDirectory(store);
        string lm = Tiny(Path.Combine("store", "tiny"));
        ShippedAdapters.Attach(lm, [("maths", Maths(lm))]);
        Map().Save(ExpertMap.FolderOf(lm));

        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        await using var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 2) { ModelStore = store });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        try
        {
            string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
            using var http = new HttpClient { BaseAddress = new Uri(url) };
            using (var put = await http.PutAsync("/v1/models/tiny", new StringContent(
                       new JsonObject { ["path"] = lm }.ToJsonString(), Encoding.UTF8, "application/json")))
            {
                Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
            }

            var d = JsonNode.Parse(await http.GetStringAsync("/amql/models/tiny/explore"))!;
            Assert.Equal("tiny", (string?)d["model"]);
            Assert.Equal("qwen-lm-tiny", (string?)d["index"]!["model"]);
            Assert.Equal("maths", (string?)Assert.Single(d["adapters"]!.AsArray())!["name"]);
            Assert.False((bool)d["running"]!["loaded"]!);

            string id = (string)d["objects"]!.AsArray().First(o => (int?)o!["tensors"] > 0)!["id"]!;
            var tensors = JsonNode.Parse(await http.GetStringAsync($"/amql/models/tiny/explore/tensors?object={Uri.EscapeDataString(id)}"))!["tensors"]!.AsArray();
            Assert.NotEmpty(tensors);
            string name = (string)tensors[0]!["name"]!;
            var t = JsonNode.Parse(await http.GetStringAsync(
                $"/amql/models/tiny/explore/tensor?object={Uri.EscapeDataString(id)}&name={Uri.EscapeDataString(name)}&rows=2&cols=2"))!;
            Assert.True(t["values"]!.AsArray().Count <= 4);
            Assert.NotNull(t["stats"]!["mean"]);

            using (var missing = await http.GetAsync($"/amql/models/tiny/explore/tensor?object={Uri.EscapeDataString(id)}&name=nope"))
            {
                Assert.Equal(HttpStatusCode.NotFound, missing.StatusCode);
            }
            using (var none = await http.GetAsync("/amql/models/nope/explore"))
            {
                Assert.Equal(HttpStatusCode.NotFound, none.StatusCode);
            }

            var c = JsonNode.Parse(await http.GetStringAsync("/amql/containers/tiny/explore"))!;
            Assert.Equal("tiny", (string?)c["container"]);
            Assert.Null(c["running"]);
            Assert.Single(c["adapters"]!.AsArray());

            foreach (string at in new[] { "/amql/models/tiny/explore", "/amql/containers/tiny/explore" })
            {
                Assert.Equal(2, JsonNode.Parse(await http.GetStringAsync(at))!["experts"]!["concepts"]!.AsArray().Count);
                Assert.Equal(12, JsonNode.Parse(await http.GetStringAsync(at + "/experts?concept=python"))!["values"]!.AsArray().Count);
                Assert.Equal("rust", (string?)JsonNode.Parse(await http.GetStringAsync(at + "/experts?layer=0&expert=1"))!["concepts"]![0]!["name"]);
                foreach (var (query, status) in new[] { ("?concept=cobol", HttpStatusCode.NotFound), ("?layer=9&expert=0", HttpStatusCode.NotFound), ("?layer=x&expert=0", HttpStatusCode.BadRequest) })
                {
                    using var refused = await http.GetAsync(at + "/experts" + query);
                    Assert.Equal(status, refused.StatusCode);
                }
            }

            // An adapter sent as a zip and refused (not an adapter at all) leaves no folder in the store.
            string junk = Path.Combine(_dir.Path, "src", "junk");
            Directory.CreateDirectory(junk);
            File.WriteAllText(Path.Combine(junk, "adapter.json"), "{\"format\":\"not-an-adapter\"}");
            string zip = Path.Combine(_dir.Path, "junk.zip");
            System.IO.Compression.ZipFile.CreateFromDirectory(junk, zip);
            using (var body = new ByteArrayContent(File.ReadAllBytes(zip)))
            {
                body.Headers.ContentType = new("application/zip");
                using var put = await http.PutAsync("/v1/models/tiny/adapters/junk?kind=entail", body);
                Assert.False(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
            }
            string uploads = ModelAdapters.Root(registry.Find("tiny")!.Spec.Path, "tiny");
            Assert.True(!Directory.Exists(uploads) || Directory.GetDirectories(uploads, "junk@*").Length == 0);
        }
        finally
        {
            await registry.DisposeAsync();
        }
    }
}
