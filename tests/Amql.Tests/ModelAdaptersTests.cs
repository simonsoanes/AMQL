using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Gui.Services;
using Amql.Hf;
using Amql.Server;
using Amql.Vindex3;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

/// <summary>Adapters given to a model, kept in its container (<see cref="ModelAdapters"/>), what of a container goes to
/// another machine, and the folders a server uses when it is told none.</summary>
[Collection("gpu")]
public sealed class ModelAdaptersTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private string At(params string[] parts) => Path.Combine([_dir.Path, .. parts]);

    private static void Write(string path, string text = "x")
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, text);
    }

    private static ConfiguredModel Spec(string id, string path) => new(id, path, null, new ModelDefaults());

    [Fact]
    public void The_store_is_the_folder_the_containers_are_in()
    {
        Assert.Equal(At("models"), DefaultFolders.ModelStore([At("models", "a") + Path.DirectorySeparatorChar, At("other", "b")], At("state", "s.json")));
        Assert.Equal(At("state", "containers"), DefaultFolders.ModelStore([], At("state", "s.json")));
        Assert.Equal(At("models", ".train-runs"), DefaultFolders.TrainRuns(At("models")));
    }

    [Fact]
    public void A_containers_adapters_go_with_it_and_what_people_wrote_does_not()
    {
        string c = At("c");
        string[] go =
        [
            "index.json", "segments/a.bin", "adapters/dates/program.json", "adapters/models/m/active.json",
            "adapters/models/m/facts@1/adapter_model.safetensors", "adapters/models/m/dynamic-adapters/registry.json",
            "adapters/models/m/dynamic-adapters/adapters/p/v0001/adapter_model.safetensors",
        ];
        string[] stay =
        [
            "kv-cache/page.bin", "adapters/models/m/facts@2.zip", "adapters/models/m/facts@2.unpacked/w",
            "adapters/models/m/dynamic-adapters/candidates/p/prefix.json", "adapters/models/m/dynamic-adapters/candidates/p/s/1.jsonl",
            "adapters/models/m/dynamic-adapters/adapters/p/v0001/train.log.jsonl", "adapters/models/m/dynamic-adapters/rejected-runs/p/v0002/report.json",
        ];
        foreach (string f in go.Concat(stay))
        {
            Write(Path.Combine(c, f));
        }
        var expected = go.Order(StringComparer.Ordinal).ToList();
        Assert.Equal(expected, ContainerTransfer.Files(c).Select(f => f.Path));
        Assert.Equal(expected, HfUploader.Files(c).Select(f => f.Path));
        Provisioning.Backup([(Spec("m", c), true)], [], At("backup"));
        Assert.Equal(expected, Directory.EnumerateFiles(At("backup", "c"), "*", SearchOption.AllDirectories)
            .Select(f => Path.GetRelativePath(At("backup", "c"), f).Replace('\\', '/')).Order(StringComparer.Ordinal));
        // A container made from it (other weights) takes the built-in ones alone.
        Assert.Equal(["adapters/dates/program.json", "index.json", "segments/a.bin"],
            ContainerState.ModelFiles(c).Select(f => Path.GetRelativePath(c, f).Replace('\\', '/')).Order(StringComparer.Ordinal));
    }

    [Fact]
    public void What_a_model_runs_is_recorded_without_folders_outside_the_container()
    {
        string c = At("c");
        Write(Path.Combine(c, "index.json"), """{"model":"tiny","adapters":["dates"]}""");
        Write(Path.Combine(c, "adapters", "dates", "p"));
        string added = Path.Combine(ModelAdapters.Root(c, "m"), "maths@1");
        Write(Path.Combine(added, "p"));
        Write(At("outside", "p"));
        ModelAdapters.Record(Spec("m", c) with { Adapters = [added, At("outside"), Path.Combine(c, "adapters", "dates")] });
        Assert.DoesNotContain("outside", File.ReadAllText(Path.Combine(ModelAdapters.Root(c, "m"), ModelAdapters.ActiveFile)));

        Assert.Equal([added, Path.Combine(c, "adapters", "dates")], ModelAdapters.With(Spec("m", c)).Adapters!);
        Assert.Null(ModelAdapters.With(Spec("n", c)).Adapters);                                     // another model of it
        Assert.Empty(ModelAdapters.With(Spec("m", c) with { Adapters = [] }).Adapters!);            // settings that say win
        Write(Path.Combine(c, "index.json"), """{"model":"another"}""");
        Assert.Null(ModelAdapters.With(Spec("m", c)).Adapters);                                     // replaced by another model
    }

    [Fact]
    public void A_record_naming_a_folder_outside_the_container_is_not_followed()
    {
        string c = At("c");
        Write(Path.Combine(c, "index.json"), """{"model":"tiny"}""");
        Write(At("outside", "p"));
        Write(Path.Combine(ModelAdapters.Root(c, "m"), ModelAdapters.ActiveFile),
            """{"format":"amql-model-adapters-v1","model":"tiny","entail":[],"loras":[{"added":"../../../../outside"},{"added":".."}]}""");
        Assert.Null(ModelAdapters.With(Spec("m", c)).Loras);
    }

    /// <summary>Over HTTP on the CPU: a container sent with its LoRA runs it on the other server, and an update of the
    /// container, and the sweep of the version before it, keep the LoRA and the model running it.</summary>
    [Fact]
    public async Task A_container_sent_with_its_adapters_runs_them_and_an_update_keeps_them()
    {
        string source = At("source", "tiny");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), source, "qwen-lm-tiny");
        List<(string, string, long, long)> targets;
        using (var c = Vindex3Container.Open(source))
        using (var weights = c.CreateOperandStore())
        {
            targets = weights.ObjectIds.SelectMany(o => weights.TensorNames(o).Select(t => (Object: o, Tensor: t)))
                .Where(x => x.Tensor.EndsWith("down_proj.weight", StringComparison.Ordinal))
                .Select(x => (x.Object, x.Tensor, weights.TensorInfo(x.Object, x.Tensor).Shape[0], weights.TensorInfo(x.Object, x.Tensor).Shape[1])).ToList();
        }
        string lora = AdapterHotSwapTests.WriteLora(Path.Combine(ModelAdapters.Root(source, "m"), "facts@20261223000000000"), targets, 4.0, 3);
        ModelAdapters.Record(Spec("m", source) with { Loras = [new LoraSpec(lora, 0.5)] });

        string store = At("store");
        await using var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        await using var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 2) { ModelStore = store });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        using var http = new HttpClient { BaseAddress = new Uri(url) };
        async Task<TransferOutcome> Send(bool update) => await ContainerTransfer.SendAsync(ContainerTransfer.Files(source), new TransferHashes(), "tiny",
            new TransferTarget("test", new ServerClient(url, null)), false, null, CancellationToken.None, update);
        async Task<JsonNode> Lora() => Assert.Single(JsonNode.Parse(await http.GetStringAsync("/v1/models/m/adapters"))!["lora"]!.AsArray())!;

        var sent = await Send(update: false);
        Assert.True(sent.Ok, sent.Message);
        using (var put = await http.PutAsync("/v1/models/m", new StringContent(
                   new JsonObject { ["path"] = sent.Stored!.Path, ["load"] = true }.ToJsonString(), Encoding.UTF8, "application/json")))
        {
            Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        }
        var runs = await Lora();
        Assert.Equal(("facts", 0.5), ((string)runs["name"]!, (double)runs["weight"]!));
        string there = (string)runs["path"]!;
        Assert.StartsWith(Path.Combine(store, "tiny", "adapters", "models", "m"), there);

        // An update (the tokenizer's file differs, so it is a reload): served from tiny@2, the LoRA where it was.
        File.AppendAllText(Path.Combine(source, "tokenizer.json"), "\n");
        sent = await Send(update: true);
        Assert.True(sent.Ok, sent.Message);
        Assert.Equal(Path.Combine(store, "tiny@2"), registry.Find("m")!.Spec.Path);
        Assert.Equal(there, (string)(await Lora())["path"]!);
        Assert.False(Directory.Exists(Path.Combine(store, "tiny@2", "adapters", "models")));
        Assert.Equal(HttpStatusCode.OK, (await http.PostAsync("/v1/models/m/unload", null)).StatusCode);
        var listed = Assert.Single(JsonNode.Parse(await http.GetStringAsync("/amql/containers"))!["data"]!.AsArray())!;   // sweeps
        Assert.Single(listed["versions"]!.AsArray());
        Assert.False(File.Exists(Path.Combine(store, "tiny", "index.json")));
        Assert.True(Directory.Exists(there));
        using (var load = await http.PostAsync("/v1/models/m/load", null))
        {
            Assert.True(load.IsSuccessStatusCode, await load.Content.ReadAsStringAsync());
        }
        Assert.Equal(there, (string)(await Lora())["path"]!);
    }
}
