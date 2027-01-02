using System.IO.Compression;
using System.Net;
using System.Net.Http.Headers;
using System.Text;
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

/// <summary>
/// <c>POST /amql/containers/{name}/experts</c> and <c>GET</c>, over HTTP on the CPU with no model loaded: a store container of
/// a tiny routed model (qwen3_moe, 4 experts in layers 1-3) gets a new expert copied from a concept's strongest, as a new
/// container, as a staged update that is then committed, and from an expert adapter sent as a zip.
/// </summary>
public sealed class NewExpertRouteTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private string Store => Path.Combine(_dir.Path, "store");

    private static StringContent Json(JsonObject o) => new(o.ToJsonString(), Encoding.UTF8, "application/json");

    private static int ExpertsOf(string container)
    {
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        return Planner.Plan(c, "target", store).Layers[1].Ffn!.Routed!.NumExperts;
    }

    [Fact]
    public async Task An_Expert_Is_Added_As_A_New_Container_As_A_Committed_Update_And_From_A_Zip()
    {
        string container = Path.Combine(Store, "moe");
        var values = new float[4 * 4];
        values[1 * 4 + 3] = 2f; values[2 * 4 + 0] = 1f; values[3 * 4 + 2] = 1f;
        foreach (string c in new[] { container, Path.Combine(Store, "moe-b") })
        {
            ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", "qwen3_moe"), c, "qwen3_moe",
                new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
            new ExpertMap(4, 4, 1f, false, [new ExpertMap.Concept("python", "topic")], values).Save(ExpertMap.FolderOf(c));
        }
        // An adapter made elsewhere (from the model as it is), sent as a zip below.
        string adapter = Path.Combine(_dir.Path, "adapter"), zip = Path.Combine(_dir.Path, "adapter.zip");
        NewExpert.Make(container, "zipped", "python", []).Save(adapter);
        ZipFile.CreateFromDirectory(adapter, zip);

        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        await using var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 8) { ModelStore = Store });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        try
        {
            using var http = new HttpClient { BaseAddress = new Uri(app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First()) };
            async Task<(HttpStatusCode, JsonObject)> Post(string route, JsonObject body)
            {
                using var r = await http.PostAsync(route, Json(body));
                return (r.StatusCode, JsonNode.Parse(await r.Content.ReadAsStringAsync())!.AsObject());
            }

            // As a new container.
            var (status, made) = await Post("/amql/containers/moe/experts", new JsonObject { ["name"] = "python-plus", ["from"] = "python", ["as"] = "moe-plus" });
            Assert.True(status == HttpStatusCode.Created, made.ToJsonString());
            Assert.False((bool)made["staged"]!);
            Assert.Equal(4, (int)made["index"]!);
            Assert.Equal(5, ExpertsOf(Path.Combine(Store, "moe-plus")));
            Assert.Equal(4, ExpertsOf(container));

            // Refused: no source, and a name the map already has.
            var (bad, refusal) = await Post("/amql/containers/moe/experts", new JsonObject { ["name"] = "x" });
            Assert.Equal(HttpStatusCode.BadRequest, bad);
            (bad, refusal) = await Post("/amql/containers/moe/experts", new JsonObject { ["name"] = "python", ["from"] = "python" });
            Assert.Equal(HttpStatusCode.BadRequest, bad);
            Assert.Contains("already a concept", refusal.ToJsonString());

            // Staged as an update, then committed: the store's newest version has it.
            var (staged, update) = await Post("/amql/containers/moe/experts", new JsonObject { ["name"] = "extra", ["from_experts"] = new JsonArray("1:2", "2:0", "3:1") });
            Assert.True(staged == HttpStatusCode.Created, update.ToJsonString());
            Assert.True((bool)update["staged"]!);
            var (committed, answer) = await Post("/amql/containers/moe/commit", new JsonObject
            {
                ["update"] = true,
                ["files"] = new JsonArray(update["files"]!.AsArray().Select(f => (JsonNode?)new JsonObject { ["path"] = (string)f!["path"]!, ["sha256"] = (string)f["sha256"]! }).ToArray()),
            });
            Assert.True(committed == HttpStatusCode.OK || committed == HttpStatusCode.Created, answer.ToJsonString());
            using (var listed = await http.GetAsync("/amql/containers/moe/experts"))
            {
                var list = JsonNode.Parse(await listed.Content.ReadAsStringAsync())!["added"]!.AsArray();
                Assert.Equal("extra", (string)Assert.Single(list)!["name"]!);
            }

            // The zipped adapter onto the updated container (5 experts now): refused, it was made from 4.
            using (var body = new ByteArrayContent(await File.ReadAllBytesAsync(zip)))
            {
                body.Headers.ContentType = new MediaTypeHeaderValue("application/zip");
                using var r = await http.PostAsync("/amql/containers/moe/experts?as=moe-zip", body);
                string text = await r.Content.ReadAsStringAsync();
                Assert.Equal(HttpStatusCode.BadRequest, r.StatusCode);
                Assert.Contains("made from a model", text);
            }
            // Onto a container of its shape it goes in.
            using (var body = new ByteArrayContent(await File.ReadAllBytesAsync(zip)))
            {
                body.Headers.ContentType = new MediaTypeHeaderValue("application/zip");
                using var r = await http.PostAsync("/amql/containers/moe-b/experts?as=moe-zip", body);
                string text = await r.Content.ReadAsStringAsync();
                Assert.True(r.StatusCode == HttpStatusCode.Created, text);
                Assert.Equal("zipped", (string)JsonNode.Parse(text)!["expert"]!);
            }
            Assert.Equal(5, ExpertsOf(Path.Combine(Store, "moe-zip")));
        }
        finally
        {
            await app.StopAsync();
            await registry.DisposeAsync();
        }
    }
}
