using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Hf;
using Amql.Merge;
using Amql.Server;
using Amql.Vindex3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// <c>POST /amql/containers/{name}/fold</c> and the commit's <c>drop_adapters</c> and <c>effective_weights_unchanged</c>,
/// over HTTP on the CPU with fixtures/qwen-lm-tiny: the model's LoRA and Entail adapter folded, the update committed
/// with both dropped, the replies the same; a failed reload leaves the model's adapters as they were.
/// </summary>
[Collection("gpu")]
public sealed class ContainerFoldRouteTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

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
    }

    private string Store => Path.Combine(_dir.Path, "store");

    /// <summary>The store's container "base", a LoRA and an Entail adapter for it, and a server running model "m" from
    /// it with both.</summary>
    private async Task<(Served Server, string Lora, string Maths)> Start()
    {
        string container = Path.Combine(Store, "base");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), container, "qwen-lm-tiny");
        List<(string, string, long, long)> targets;
        using (var c = Vindex3Container.Open(container))
        using (var store = c.CreateOperandStore())
        {
            targets = store.ObjectIds.SelectMany(o => store.TensorNames(o).Select(t => (Object: o, Tensor: t)))
                .Where(x => x.Tensor.EndsWith("down_proj.weight", StringComparison.Ordinal))
                .Select(x => (x.Object, x.Tensor, store.TensorInfo(x.Object, x.Tensor).Shape[0], store.TensorInfo(x.Object, x.Tensor).Shape[1])).ToList();
        }
        string lora = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", "facts"), targets, 4.0, 3);
        string maths = Path.Combine(_dir.Path, "src", "maths");
        EntailSparseAdapter.Write("program say_b\nstate x\ntoken \"\\n\" means x = 1\nemit \"b\" when x\n", container, maths);

        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 8) { ModelStore = Store });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        var http = new HttpClient { BaseAddress = new Uri(url) };
        using var put = await http.PutAsync("/v1/models/m", Json(new JsonObject
        {
            ["path"] = container, ["adapters"] = new JsonArray(maths), ["loras"] = new JsonArray(lora), ["load"] = true,
        }));
        Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        return (new Served { App = app, Http = http, Registry = registry }, lora, maths);
    }

    private static StringContent Json(JsonObject o) => new(o.ToJsonString(), Encoding.UTF8, "application/json");

    private static async Task<(HttpStatusCode Status, JsonObject Body)> Post(Served s, string route, JsonObject body)
    {
        using var r = await s.Http.PostAsync(route, Json(body));
        string text = await r.Content.ReadAsStringAsync();
        return (r.StatusCode, JsonNode.Parse(text)!.AsObject());
    }

    private static async Task<List<string>> Replies(Served s)
    {
        var replies = new List<string>();
        foreach (var prompt in new[] { "12+34=", "a cat sat", "hello a" })
        {
            var (status, body) = await Post(s, "/v1/chat/completions", new JsonObject
            {
                ["model"] = "m", ["max_tokens"] = 8, ["temperature"] = 0,
                ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = prompt }),
            });
            Assert.Equal(HttpStatusCode.OK, status);
            replies.Add((string)body["choices"]![0]!["message"]!["content"]!);
        }
        return replies;
    }

    private static async Task<string> Fingerprint(Served s) =>
        (string)JsonNode.Parse(await s.Http.GetStringAsync("/v1/models/m/adapters"))!["fingerprint"]!;

    /// <summary>The adapters the model runs: Entail names, then LoRA names with weights.</summary>
    private static async Task<string> Adapters(Served s)
    {
        var o = JsonNode.Parse(await s.Http.GetStringAsync("/v1/models/m/adapters"))!;
        return string.Join(",", o["entail"]!.AsArray().Select(a => (string)a!["name"]!)) + ";" +
               string.Join(",", o["lora"]!.AsArray().Select(a => $"{(string)a!["name"]!}@{(double)a["weight"]!}"));
    }

    private static JsonObject Commit(JsonObject fold, params string[] drop) => new()
    {
        ["update"] = true,
        ["files"] = new JsonArray(fold["files"]!.AsArray().Select(f => (JsonNode?)new JsonObject { ["path"] = (string)f!["path"]!, ["sha256"] = (string)f["sha256"]! }).ToArray()),
        ["drop_adapters"] = new JsonArray(drop.Select(d => (JsonNode?)d).ToArray()),
    };

    [Fact]
    public async Task Folding_The_Models_Adapters_And_Committing_With_Them_Dropped_Serves_The_Same_Replies()
    {
        var (s, _, _) = await Start();
        await using var _s = s;
        var before = await Replies(s);
        Assert.Equal("maths;facts@1", await Adapters(s));
        string fingerprint = await Fingerprint(s);

        var (status, fold) = await Post(s, "/amql/containers/base/fold", new JsonObject { ["model"] = "m", ["adapters"] = new JsonArray("facts", "maths") });
        Assert.True(status == HttpStatusCode.Created, fold.ToJsonString());
        Assert.True((bool)fold["staged"]!);
        Assert.Equal(["maths"], fold["adapters_carried"]!.AsArray().Select(a => (string)a!));
        Assert.True(File.Exists(Path.Combine(Store, ".incoming", "base", "index.json")));

        var (committed, answer) = await Post(s, "/amql/containers/base/commit", Commit(fold, "facts", "maths"));
        Assert.True(committed == HttpStatusCode.Created, answer.ToJsonString());
        Assert.Equal(Path.Combine(Store, "base@2"), (string?)answer["path"]);
        Assert.Equal(["m"], answer["reloaded"]!.AsArray().Select(a => (string)a!));   // on the CPU a weight swap is refused
        Assert.True((bool?)answer["effective_weights_unchanged"], answer.ToJsonString());
        var compared = Assert.Single(answer["effective_weights"]!.AsArray())!;
        Assert.True((bool)compared["device"]! && (bool)compared["managed"]!);

        // The LoRA left; the Entail adapter runs once, now the container's own copy.
        Assert.Equal("maths;", await Adapters(s));
        // The container and the adapter lists changed, so the fingerprint did, though the effective weights did not.
        Assert.NotEqual(fingerprint, await Fingerprint(s));
        var spec = s.Registry.Find("m")!.Spec;
        Assert.Equal(Path.Combine(Store, "base@2"), spec.Path);
        Assert.Equal([Path.Combine(Store, "base@2", "adapters", "maths")], spec.Adapters!);
        Assert.Empty(spec.Loras ?? []);
        Assert.Equal(before, await Replies(s));
    }

    [Fact]
    public async Task Committing_A_Fold_Without_Dropping_The_Lora_Reports_The_Weights_Changed()
    {
        var (s, _, _) = await Start();
        await using var _s = s;
        var (status, fold) = await Post(s, "/amql/containers/base/fold", new JsonObject { ["model"] = "m", ["adapters"] = new JsonArray("facts") });
        Assert.True(status == HttpStatusCode.Created, fold.ToJsonString());
        var (committed, answer) = await Post(s, "/amql/containers/base/commit", Commit(fold));
        Assert.True(committed == HttpStatusCode.Created, answer.ToJsonString());
        Assert.False((bool?)answer["effective_weights_unchanged"], answer.ToJsonString());
        Assert.Contains("down_proj", (string?)answer["effective_weights"]![0]!["first_difference"]);
        Assert.Equal("maths;facts@1", await Adapters(s));   // the LoRA now goes on twice, as asked
    }

    [Fact]
    public async Task A_Failed_Reload_Leaves_The_Adapters_As_They_Were()
    {
        var (s, lora, maths) = await Start();
        await using var _s = s;
        var before = await Replies(s);
        string fingerprint = await Fingerprint(s);
        var (status, fold) = await Post(s, "/amql/containers/base/fold", new JsonObject { ["model"] = "m", ["adapters"] = new JsonArray("facts", "maths") });
        Assert.True(status == HttpStatusCode.Created, fold.ToJsonString());

        // The staged update is spoiled (same length, so it counts as arrived): the reload on it fails.
        string tokenizer = Path.Combine(Store, ".incoming", "base", "tokenizer.json");
        var spoiled = Enumerable.Repeat((byte)'x', (int)new FileInfo(tokenizer).Length).ToArray();
        File.WriteAllBytes(tokenizer, spoiled);
        var commit = Commit(fold, "facts", "maths");
        foreach (var f in commit["files"]!.AsArray().Where(f => (string)f!["path"]! == "tokenizer.json"))
            f!["sha256"] = Convert.ToHexStringLower(SHA256.HashData(spoiled));

        var (committed, answer) = await Post(s, "/amql/containers/base/commit", commit);
        Assert.Equal(HttpStatusCode.UnprocessableEntity, committed);
        Assert.Contains("did not load", (string?)answer["error"]!["message"]);
        Assert.Equal("maths;facts@1", await Adapters(s));
        var spec = s.Registry.Find("m")!.Spec;
        Assert.Equal(Path.Combine(Store, "base"), spec.Path);
        Assert.Equal([maths], spec.Adapters!);
        Assert.Equal([lora], spec.Loras!.Select(l => l.Path));
        Assert.Equal(fingerprint, await Fingerprint(s));
        Assert.Equal(before, await Replies(s));
        Assert.True(File.Exists(Path.Combine(Store, ".incoming", "base", "index.json")));   // the upload is kept to mend
    }

    [Fact]
    public async Task What_Cannot_Be_Folded_Or_Dropped_Is_Refused()
    {
        var (s, _, _) = await Start();
        await using var _s = s;
        async Task<(HttpStatusCode, string)> Fold(JsonObject body)
        {
            var (status, o) = await Post(s, "/amql/containers/base/fold", body);
            return (status, o["error"] is { } e ? $"{(string?)e["message"]} {(string?)e["code"]}" : o.ToJsonString());
        }
        var (st, text) = await Fold(new JsonObject { ["model"] = "m", ["adapters"] = new JsonArray("nope") });
        Assert.Equal(HttpStatusCode.BadRequest, st);
        Assert.Contains("no adapter named 'nope'", text);
        (st, text) = await Fold(new JsonObject { ["model"] = "m", ["adapters"] = new JsonArray() });
        Assert.Equal(HttpStatusCode.BadRequest, st);
        (st, text) = await Fold(new JsonObject { ["model"] = "other", ["adapters"] = new JsonArray("facts") });
        Assert.Equal(HttpStatusCode.NotFound, st);

        // Into a new container: a name taken is refused; a new one is written beside.
        (st, text) = await Fold(new JsonObject { ["model"] = "m", ["adapters"] = new JsonArray("facts"), ["as"] = "baked" });
        Assert.Equal(HttpStatusCode.Created, st);
        Assert.True(File.Exists(Path.Combine(Store, "baked", "index.json")));
        Assert.False(Directory.Exists(Path.Combine(Store, ".incoming", "base")));
        (st, text) = await Fold(new JsonObject { ["model"] = "m", ["adapters"] = new JsonArray("facts"), ["as"] = "baked" });
        Assert.Equal(HttpStatusCode.Conflict, st);
        Assert.Contains("container_exists", text);

        // A staged update while one is staged; then a drop of an adapter nobody runs, which keeps the upload.
        (st, text) = await Fold(new JsonObject { ["model"] = "m", ["adapters"] = new JsonArray("facts") });
        Assert.Equal(HttpStatusCode.Created, st);
        var fold = JsonNode.Parse(text)!.AsObject();
        (st, text) = await Fold(new JsonObject { ["model"] = "m", ["adapters"] = new JsonArray("facts") });
        Assert.Equal(HttpStatusCode.Conflict, st);
        Assert.Contains("upload_exists", text);
        var (committed, answer) = await Post(s, "/amql/containers/base/commit", Commit(fold, "nope"));
        Assert.Equal(HttpStatusCode.BadRequest, committed);
        Assert.Contains("'nope'", (string?)answer["error"]!["message"]);
        Assert.Equal("maths;facts@1", await Adapters(s));
        Assert.True(File.Exists(Path.Combine(Store, ".incoming", "base", ".manifest.json")) ||
                    Directory.EnumerateFiles(Path.Combine(Store, ".incoming", "base"), "*manifest*").Any());
    }
}
