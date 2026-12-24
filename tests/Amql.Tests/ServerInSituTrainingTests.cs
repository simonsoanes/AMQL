using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Gui.Services;
using Amql.Gui.Training;
using Amql.Hf;
using Amql.Inference;
using Amql.Server;
using Amql.Vindex3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Training a loaded model in the server's process (docs/remote-training.md, "Training the loaded model"), on the CPU
/// with fixtures/qwen-lm-tiny: the run reads the weights the model serves and trains as amql-cli does; its result goes
/// into the served weights by a swap, kept beside the LoRAs; a fold saves it into the container and the commit serves
/// it from there; what is refused.
/// </summary>
[Collection("gpu")]
public sealed class ServerInSituTrainingTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny");

    private static WeightPatchEntry Entry(string obj, string tensor, params float[] delta) => new(obj, tensor, [delta.Length], delta);

    [Fact]
    public void Patches_add_and_a_runs_result_replaces_what_it_trained_less_what_goes_on_beside_it()
    {
        var a = WeightPatch.FromEntries([Entry("o", "x", 1, 2), Entry("o", "y", 5)]);
        var b = WeightPatch.FromEntries([Entry("o", "x", 10, 20), Entry("o", "z", 7)]);
        var sum = WeightPatch.Sum(a, b)!;
        Assert.Equal([11f, 22f], sum.Entries.Single(e => e.TensorName == "x").Delta);
        Assert.Equal([5f], sum.Entries.Single(e => e.TensorName == "y").Delta);
        Assert.Equal([7f], sum.Entries.Single(e => e.TensorName == "z").Delta);
        Assert.Same(a, WeightPatch.Sum(a, null));
        Assert.Same(b, WeightPatch.Sum(null, b));
        Assert.Null(WeightPatch.Sum(null, null));
        // The run started from trained a + LoRAs b and wrote x (from the store) and w: x keeps going with b beside it.
        var run = WeightPatch.FromEntries([Entry("o", "x", 12, 25), Entry("o", "w", 3)]);
        var next = WeightPatch.Retrained(a, run, b)!;
        Assert.Equal([2f, 5f], next.Entries.Single(e => e.TensorName == "x").Delta);
        Assert.Equal([5f], next.Entries.Single(e => e.TensorName == "y").Delta);
        Assert.Equal([3f], next.Entries.Single(e => e.TensorName == "w").Delta);
        Assert.DoesNotContain(next.Entries, e => e.TensorName == "z");
        Assert.Throws<InvalidDataException>(() => WeightPatch.Sum(a, WeightPatch.FromEntries([Entry("o", "x", 1)])));
    }

    /// <summary>
    /// What a run leaves to be served keeps the stored precision, as a LoRA's patch does: a BF16 matrix it changed is
    /// rounded back to BF16 for the device, so the buffer keeps its size and the result can be swapped in. The run's own
    /// patch file does not say so (it is exact f32), and the sum with a LoRA's patch, or with none, still does.
    /// </summary>
    [Fact]
    public void A_runs_result_is_served_in_the_stored_precision()
    {
        var run = WeightPatch.FromEntries([Entry("o", "x", 12, 25)]);
        Assert.False(run.KeepStoredPrecision);
        var first = WeightPatch.Retrained(null, run, null)!;
        Assert.True(first.KeepStoredPrecision);
        Assert.Equal([12f, 25f], first.Entries.Single().Delta);
        Assert.True(WeightPatch.Sum(first, null)!.KeepStoredPrecision);
        var lora = WeightPatch.FromEntries([Entry("o", "x", 1, 1)], keepStoredPrecision: true);
        Assert.True(WeightPatch.Sum(first, lora)!.KeepStoredPrecision);
        // Over an earlier result and beside a LoRA.
        var second = WeightPatch.Retrained(first, WeightPatch.FromEntries([Entry("o", "y", 3)]), lora)!;
        Assert.True(second.KeepStoredPrecision);
        Assert.Equal(2, second.Entries.Count);
    }

    /// <summary>
    /// A held-out row longer than every training row: the run sizes itself for it and evaluates it, where the length
    /// was taken from the training rows alone and the first evaluation failed the run. The weights it trains are those
    /// of the same run without the held-out rows, bit for bit.
    /// </summary>
    [Fact]
    public void A_held_out_row_longer_than_every_training_row_is_evaluated()
    {
        string container = Container("base");
        string data = Path.Combine(_dir.Path, "short.jsonl"), eval = Path.Combine(_dir.Path, "long.jsonl");
        File.WriteAllLines(data, Enumerable.Range(0, 8).Select(i => new JsonObject { ["text"] = i % 2 == 0 ? "the cat sat" : "a mat and" }.ToJsonString()));
        File.WriteAllLines(eval, [new JsonObject { ["text"] = "the cat sat on a mat and then ran off and then sat on the mat" }.ToJsonString()]);
        string with = Path.Combine(_dir.Path, "with-eval"), without = Path.Combine(_dir.Path, "without-eval");
        Assert.Equal(0, (int)ClassifyCli.Call("TrainRun", [typeof(string[])], [Args(container, data, with, "--eval", eval, "--eval-every", "1")])!);
        Assert.Contains("\"eval\"", File.ReadAllText(Path.Combine(with, "train.log.jsonl")), StringComparison.Ordinal);
        Assert.Equal(0, (int)ClassifyCli.Call("TrainRun", [typeof(string[])], [Args(container, data, without)])!);
        Assert.Equal(File.ReadAllBytes(Path.Combine(without, "patch.safetensors")), File.ReadAllBytes(Path.Combine(with, "patch.safetensors")));
    }

    private string Container(string name)
    {
        string container = Path.Combine(_dir.Path, "store", name);
        ModelToContainer.Encode(Fixture, container, "qwen-lm-tiny");
        return container;
    }

    private string Data()
    {
        string path = Path.Combine(_dir.Path, "data.jsonl");
        var rng = new Random(5);
        string[] words = ["the", "cat", "sat", "on", "a", "mat", "and", "then", "ran", "off"];
        File.WriteAllLines(path, Enumerable.Range(0, 16).Select(_ =>
            new JsonObject { ["text"] = string.Join(' ', Enumerable.Range(0, 12).Select(_ => words[rng.Next(words.Length)])) }.ToJsonString()));
        return path;
    }

    private static readonly string[] Options =
        ["--steps", "3", "--batch", "2", "--seq-len", "32", "--lr", "3e-3", "--warmup", "0", "--schedule", "constant", "--device", "cpu", "--threads", "2"];

    private static string[] Args(string container, string data, string run, params string[] extra) =>
        [container, "--data", data, "--out", run, "--patch-only", .. Options, .. extra];

    [Fact]
    public void A_run_over_served_weights_trains_as_the_command_line_does_and_prints_to_its_own_writer()
    {
        string container = Container("base"), data = Data();
        string cli = Path.Combine(_dir.Path, "cli"), served = Path.Combine(_dir.Path, "served");
        Assert.Equal(0, (int)ClassifyCli.Call("TrainRun", [typeof(string[])], [Args(container, data, cli)])!);

        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        using var output = new StringWriter();
        Assert.Equal(0, ServedTraining.Run(Args(container, data, served), new ServedTrainSource { Container = c, Store = store }, output));
        Assert.Contains("patch", output.ToString(), StringComparison.Ordinal);
        Assert.Equal(File.ReadAllBytes(Path.Combine(cli, "patch.safetensors")), File.ReadAllBytes(Path.Combine(served, "patch.safetensors")));
        Assert.NotNull(ServedTraining.FinishedPatch(served));
        // The store is still open: the run did not dispose what it was lent.
        Assert.NotEmpty(store.ObjectIds);
        // Only the run's own lines went there.
        Console.WriteLine("printed-outside-the-run");
        Assert.DoesNotContain("printed-outside-the-run", output.ToString(), StringComparison.Ordinal);

        // Starting from a served patch is starting from --patch.
        string patchFile = Path.Combine(cli, "patch.safetensors");
        string fromPatch = Path.Combine(_dir.Path, "from-patch"), fromServed = Path.Combine(_dir.Path, "from-served");
        Assert.Equal(0, (int)ClassifyCli.Call("TrainRun", [typeof(string[])], [Args(container, data, fromPatch, "--patch", patchFile)])!);
        Assert.Equal(0, ServedTraining.Run(Args(container, data, fromServed),
            new ServedTrainSource { Container = c, Store = store, Start = WeightPatch.Load(patchFile) }, TextWriter.Null));
        Assert.Equal(File.ReadAllBytes(Path.Combine(fromPatch, "patch.safetensors")), File.ReadAllBytes(Path.Combine(fromServed, "patch.safetensors")));

        // What a served run cannot be: a process of its own.
        using var refused = new StringWriter();
        Assert.Equal(2, ServedTraining.Run([.. Args(container, data, Path.Combine(_dir.Path, "x")), "--in-place"],
            new ServedTrainSource { Container = c, Store = store }, refused));
        Assert.Contains("no --new, --in-place", refused.ToString(), StringComparison.Ordinal);
    }

    [Fact]
    public void A_stop_pauses_a_served_run_with_a_checkpoint()
    {
        string container = Container("base"), data = Data();
        string run = Path.Combine(_dir.Path, "paused");
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        using var stop = new CancellationTokenSource();
        stop.Cancel();
        using var output = new StringWriter();
        Assert.Equal(0, ServedTraining.Run(Args(container, data, run), new ServedTrainSource { Container = c, Store = store, Stop = stop.Token }, output));
        Assert.Null(ServedTraining.FinishedPatch(run));
        Assert.True(File.Exists(Path.Combine(run, "latest.json")), output.ToString());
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
    }

    private async Task<Served> Serve(string container)
    {
        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 8)
        {
            ModelStore = Path.Combine(_dir.Path, "store"), TrainRuns = Path.Combine(_dir.Path, "runs"),
        });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        var http = new HttpClient { BaseAddress = new Uri(url), Timeout = TimeSpan.FromMinutes(5) };
        using var put = await http.PutAsync("/v1/models/m", Body(new JsonObject { ["path"] = container, ["load"] = true }));
        Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        return new Served { App = app, Http = http, Registry = registry };
    }

    private static StringContent Body(JsonObject o) => new(o.ToJsonString(), Encoding.UTF8, "application/json");

    private static async Task<(HttpStatusCode Status, JsonObject Body)> Send(Served s, HttpMethod method, string route, JsonObject? body = null)
    {
        using var request = new HttpRequestMessage(method, route) { Content = body is null ? null : Body(body) };
        using var response = await s.Http.SendAsync(request);
        string text = await response.Content.ReadAsStringAsync();
        return (response.StatusCode, text.Length > 0 ? JsonNode.Parse(text)!.AsObject() : new JsonObject());
    }

    private static async Task<JsonObject> Ended(Served s, string run)
    {
        for (int i = 0; i < 600; i++)
        {
            var (_, info) = await Send(s, HttpMethod.Get, $"/amql/training/runs/{run}");
            if ((string?)info["state"] is "finished" or "failed" or "stopped" or "interrupted" or "paused")
            {
                return info;
            }
            await Task.Delay(200);
        }
        throw new TimeoutException($"run '{run}' did not end");
    }

    private static async Task<string> Reply(Served s)
    {
        var (status, body) = await Send(s, HttpMethod.Post, "/v1/chat/completions", new JsonObject
        {
            ["model"] = "m", ["max_tokens"] = 6, ["temperature"] = 0,
            ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = "the cat" }),
        });
        Assert.Equal(HttpStatusCode.OK, status);
        return (string)body["choices"]![0]!["message"]!["content"]!;
    }

    private static async Task<string> Fingerprint(Served s) =>
        (string)JsonNode.Parse(await s.Http.GetStringAsync("/v1/models/m/adapters"))!["fingerprint"]!;

    private static JsonArray Arguments(params string[] extra) =>
        new([.. Options.Concat(extra).Select(o => (JsonNode?)o)]);

    [Fact]
    public async Task A_loaded_model_is_trained_in_the_server_its_weights_swapped_saved_to_its_container_and_served_from_there()
    {
        string container = Container("base"), data = Data();
        await using var s = await Serve(container);
        using (var put = await s.Http.PutAsync("/amql/training/runs/r1/data/data", new StringContent(File.ReadAllText(data))))
        {
            Assert.Equal(HttpStatusCode.OK, put.StatusCode);
        }

        // Refused: a model not loaded, both a model and a container, nodes.
        var (status, refusal) = await Send(s, HttpMethod.Post, "/amql/training/runs/r1", new JsonObject { ["over"] = "nobody" });
        Assert.Equal(HttpStatusCode.NotFound, status);
        (status, refusal) = await Send(s, HttpMethod.Post, "/amql/training/runs/r1", new JsonObject { ["over"] = "m", ["container"] = "base" });
        Assert.Equal(HttpStatusCode.BadRequest, status);
        (status, refusal) = await Send(s, HttpMethod.Post, "/amql/training/runs/r1", new JsonObject { ["over"] = "m", ["apply"] = "disk" });
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("apply", (string?)refusal["error"]?["param"]);

        (status, _) = await Send(s, HttpMethod.Post, "/amql/training/runs/r1",
            new JsonObject { ["over"] = "m", ["arguments"] = Arguments() });
        Assert.Equal(HttpStatusCode.OK, status);
        var info = await Ended(s, "r1");
        Assert.Equal("finished", (string?)info["state"]);
        Assert.Equal("m", (string?)info["over"]);
        Assert.Equal("base", (string?)info["container"]);
        var applied = info["applied"]!.AsObject();
        Assert.True((bool)applied["applied"]!, applied.ToJsonString());

        var (_, trained) = await Send(s, HttpMethod.Get, "/amql/models/m/trained");
        Assert.Equal("r1", (string?)trained["trained"]!["run"]);
        Assert.NotEmpty(trained["trained"]!["tensors"]!.AsArray());
        string after = await Reply(s);

        // Unloaded and loaded again (as an idle unload does): built with them again, not lost.
        Assert.Equal(HttpStatusCode.OK, (await Send(s, HttpMethod.Post, "/v1/models/m/unload")).Status);
        Assert.Equal(HttpStatusCode.OK, (await Send(s, HttpMethod.Post, "/v1/models/m/load")).Status);
        (_, trained) = await Send(s, HttpMethod.Get, "/amql/models/m/trained");
        Assert.Equal("r1", (string?)trained["trained"]?["run"]);
        Assert.Equal(after, await Reply(s));

        // Saved into the container: a fold of the trained weights, staged, then committed as an update.
        (status, var fold) = await Send(s, HttpMethod.Post, "/amql/containers/base/fold", new JsonObject { ["model"] = "m", ["trained"] = true });
        Assert.True(status == HttpStatusCode.Created, fold.ToJsonString());
        Assert.Equal("r1", (string?)fold["trained"]);
        (status, var commit) = await Send(s, HttpMethod.Post, "/amql/containers/base/commit",
            new JsonObject { ["update"] = true, ["files"] = fold["files"]!.DeepClone() });
        Assert.True(status == HttpStatusCode.OK || status == HttpStatusCode.Created, commit.ToJsonString());
        (_, trained) = await Send(s, HttpMethod.Get, "/amql/models/m/trained");
        Assert.Null(trained["trained"]);
        // The model serves the same weights, now from its files.
        Assert.Equal(after, await Reply(s));
    }

    [Fact]
    public async Task Trained_weights_can_be_taken_out_and_a_run_kept_from_the_weights_with_apply_none()
    {
        string container = Container("base"), data = Data();
        await using var s = await Serve(container);
        string before = await Reply(s), print = await Fingerprint(s);
        using (var put = await s.Http.PutAsync("/amql/training/runs/r2/data/data", new StringContent(File.ReadAllText(data))))
        {
            Assert.Equal(HttpStatusCode.OK, put.StatusCode);
        }
        var (status, _) = await Send(s, HttpMethod.Post, "/amql/training/runs/r2",
            new JsonObject { ["over"] = "m", ["apply"] = "none", ["arguments"] = Arguments() });
        Assert.Equal(HttpStatusCode.OK, status);
        var info = await Ended(s, "r2");
        Assert.Equal("finished", (string?)info["state"]);
        Assert.False((bool)info["applied"]!["applied"]!);
        var (_, trained) = await Send(s, HttpMethod.Get, "/amql/models/m/trained");
        Assert.Null(trained["trained"]);
        Assert.Equal(before, await Reply(s));
        (status, var none) = await Send(s, HttpMethod.Post, "/amql/containers/base/fold", new JsonObject { ["model"] = "m", ["trained"] = true });
        Assert.Equal(HttpStatusCode.Conflict, status);
        Assert.Equal("no_trained", (string?)none["error"]?["code"]);

        // Another run, applied, then taken out: the model serves its container's weights again.
        using (var put = await s.Http.PutAsync("/amql/training/runs/r3/data/data", new StringContent(File.ReadAllText(data))))
        {
            Assert.Equal(HttpStatusCode.OK, put.StatusCode);
        }
        (status, _) = await Send(s, HttpMethod.Post, "/amql/training/runs/r3", new JsonObject { ["over"] = "m", ["arguments"] = Arguments() });
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.True((bool)(await Ended(s, "r3"))["applied"]!["applied"]!);
        Assert.NotEqual(print, await Fingerprint(s));
        (status, var discarded) = await Send(s, HttpMethod.Delete, "/amql/models/m/trained");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("r3", (string?)discarded["discarded"]);
        Assert.Null(discarded["trained"]);
        Assert.Equal(print, await Fingerprint(s));
        Assert.Equal(before, await Reply(s));
    }

    [Fact]
    public async Task Studio_trains_the_loaded_model_finds_it_by_its_container_and_saves_its_weights_into_it()
    {
        string container = Container("base"), data = Data();
        await using var s = await Serve(container);
        var client = new ServerClient(s.Http.BaseAddress!.ToString().TrimEnd('/'), "");

        // The model served from the store's container "base" and loaded; a name not loaded is refused.
        var (model, problem) = await RemoteTraining.LoadedModelAsync(client, "base", null, "srv");
        Assert.Equal("m", model);
        Assert.Null(problem);
        (model, problem) = await RemoteTraining.LoadedModelAsync(client, "base", "other", "srv");
        Assert.Null(model);
        Assert.Contains("no model 'other'", problem, StringComparison.Ordinal);

        Assert.True((await client.PutTrainingDataAsync("st", "data", data)).Ok);
        var started = await client.StartTrainingAsync("st", "base", Options, null, over: "m");
        Assert.True(started.Ok, started.Error);
        RemoteTrainingRun run;
        do
        {
            await Task.Delay(200);
            run = (await client.GetTrainingRunAsync("st")).Value!;
        }
        while (run.Going || run.Applied is null && run.State == "finished");
        Assert.Equal("finished", run.State);
        Assert.Equal("m", run.Over);
        Assert.Equal("base", run.Container);
        Assert.True(run.Applied!.Applied);
        Assert.Equal("reloaded", run.Applied.Mode);
        Assert.Contains("loaded again with them", RemoteTraining.AppliedText(run, "srv"), StringComparison.Ordinal);
        string after = await Reply(s);

        // The link a run folder keeps names the model and the save.
        string folder = Path.Combine(_dir.Path, "mirror");
        var link = new RemoteRunLink("id", "st") { Container = "base", Over = "m", SaveTrained = true };
        TrainingRuns.WriteRemote(folder, link);
        var read = TrainingRuns.ReadRemote(folder)!;
        Assert.Equal("m", read.Over);
        Assert.True(read.SaveTrained);

        var (ok, text) = await RemoteTraining.SaveTrainedAsync(client, read, "srv");
        Assert.True(ok, text);
        var (_, trained) = await Send(s, HttpMethod.Get, "/amql/models/m/trained");
        Assert.Null(trained["trained"]);
        Assert.Equal(after, await Reply(s));
    }
}
