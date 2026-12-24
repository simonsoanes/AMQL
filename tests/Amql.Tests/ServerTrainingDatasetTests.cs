using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Hf.Datasets;
using Amql.Inference;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// A remote training run on a Hugging Face dataset (docs/hf-datasets.md, "On a server"): the client names the dataset,
/// the server looks it up on the Hub with its own token (here a stub Hub) and keeps only its files' pinned names, and
/// the trainer is given those names to stream, so no data is uploaded and none is written on the server.
/// </summary>
[Collection("hf-datasets")]
public sealed class ServerTrainingDatasetTests : IAsyncLifetime
{
    private readonly TempDir _dir = new();
    private WebApplication _app = null!;
    private ModelRegistry _registry = null!;
    private HttpClient _http = null!;
    private StubHub _hub = null!;

    private string Runs => Path.Combine(_dir.Path, "runs");

    public async Task InitializeAsync()
    {
        _hub = new StubHub().Add("data/train-0.jsonl", "{\"text\":\"a\"}\n").Add("data/train-1.jsonl", "{\"text\":\"b\"}\n")
            .Add("data/test.jsonl", "{\"text\":\"c\"}\n");
        HfDatasets.UseHandler(_hub);
        string store = Path.Combine(_dir.Path, "store");
        Directory.CreateDirectory(Path.Combine(store, "tiny"));
        File.WriteAllText(Path.Combine(store, "tiny", "index.json"), "{}");
        _registry = new ModelRegistry(new LocalModelLoader(warm: false));
        _app = ServerApp.Build(_registry, new ServerSettings(ApiKey: "k") { ModelStore = store, TrainRuns = Runs });
        _app.Urls.Add("http://127.0.0.1:0");
        await _app.StartAsync();
        string url = _app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        _http = new HttpClient { BaseAddress = new Uri(url) };
        _http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", "k");
    }

    public async Task DisposeAsync()
    {
        _http.Dispose();
        await _app.StopAsync();
        await _app.DisposeAsync();
        await _registry.DisposeAsync();
        HfDatasets.UseHandler(null);
        _dir.Dispose();
    }

    private async Task<(HttpStatusCode Status, JsonNode? Body)> Put(string path, string json)
    {
        using var response = await _http.PutAsync(path, new StringContent(json, Encoding.UTF8, "application/json"));
        string text = await response.Content.ReadAsStringAsync();
        return (response.StatusCode, text.Length > 0 ? JsonNode.Parse(text) : null);
    }

    [Fact]
    public async Task A_dataset_is_named_not_sent_and_becomes_the_trainers_pinned_files()
    {
        var (status, body) = await Put("/amql/training/runs/hf1/dataset/data?index=1", """{ "dataset": "hf://datasets/someone/data" }""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal(2, body!["files"]!.GetValue<int>());
        Assert.Equal(StubHub.Commit, body["commit"]!.GetValue<string>());
        var (heldStatus, _) = await Put("/amql/training/runs/hf1/dataset/eval", """{ "dataset": "https://huggingface.co/datasets/someone/data/viewer/default/test" }""");
        Assert.Equal(HttpStatusCode.OK, heldStatus);
        // An uploaded file beside it, first in training order.
        using (var put = await _http.PutAsync("/amql/training/runs/hf1/data/data", new StringContent("{\"text\":\"local\"}\n")))
        {
            Assert.Equal(HttpStatusCode.OK, put.StatusCode);
        }

        // Nothing of the dataset was downloaded or written: the run holds its files' names only.
        Assert.Equal(0, _hub.FileCalls);
        string input = Path.Combine(Runs, "hf1", "input");
        string reference = Path.Combine(input, "data-1" + TrainingRoutes.DatasetExtension);
        var lines = File.ReadAllLines(reference);
        Assert.Equal([$"hf://datasets/someone/data@{StubHub.Commit}/data/train-0.jsonl", $"hf://datasets/someone/data@{StubHub.Commit}/data/train-1.jsonl"], lines);
        Assert.Equal(lines, TrainingRoutes.DataArguments(reference));
        Assert.Equal([$"hf://datasets/someone/data@{StubHub.Commit}/data/test.jsonl"],
            TrainingRoutes.DataArguments(Path.Combine(input, "eval" + TrainingRoutes.DatasetExtension)));
        Assert.Equal([Path.Combine(input, "data.jsonl")], TrainingRoutes.DataArguments(Path.Combine(input, "data.jsonl")));

        // Naming a dataset again replaces it; a file in its place replaces the name.
        using (var put = await _http.PutAsync("/amql/training/runs/hf1/data/data?index=1&ext=parquet", new StringContent("PAR1")))
        {
            Assert.Equal(HttpStatusCode.OK, put.StatusCode);
        }
        Assert.False(File.Exists(reference));
        Assert.True(File.Exists(Path.Combine(input, "data-1.parquet")));
    }

    [Fact]
    public async Task Studios_client_names_the_dataset_and_reads_the_answer()
    {
        var client = new Amql.Gui.Services.ServerClient(_http.BaseAddress!.ToString().TrimEnd('/'), "k");
        var named = await client.PutTrainingDatasetAsync("hf4", "data", "hf://datasets/someone/data?split=train", index: 0);
        Assert.True(named.Ok, named.Error);
        Assert.Equal(StubHub.Commit, named.Value!.Commit);
        Assert.Equal(2, named.Value.Files);
        Assert.True(named.Value.Bytes > 0);
        var refused = await client.PutTrainingDatasetAsync("hf4", "eval", "hf://datasets/someone/data?split=dev");
        Assert.False(refused.Ok);
        Assert.Equal("dataset_unreadable", refused.Code);
    }

    [Fact]
    public async Task The_trainer_is_given_the_datasets_files_to_stream()
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }
        // A fake amql-cli that writes down what it was given; it runs in the run's folder.
        string cli = Path.Combine(_dir.Path, "fake-cli.sh");
        File.WriteAllText(cli, "#!/bin/sh\nprintf '%s\\n' \"$@\" > args.txt\n");
        File.SetUnixFileMode(cli, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        string? before = Environment.GetEnvironmentVariable("AMQL_CLI");
        Environment.SetEnvironmentVariable("AMQL_CLI", cli);
        try
        {
            Assert.Equal(HttpStatusCode.OK, (await Put("/amql/training/runs/hf3/dataset/data", """{ "dataset": "hf://datasets/someone/data?split=train" }""")).Status);
            Assert.Equal(HttpStatusCode.OK, (await Put("/amql/training/runs/hf3/dataset/eval", """{ "dataset": "hf://datasets/someone/data?split=test" }""")).Status);
            using var start = await _http.PostAsync("/amql/training/runs/hf3",
                new StringContent("""{ "container": "tiny", "arguments": ["--steps", "2"] }""", Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.OK, start.StatusCode);
            string args = Path.Combine(Runs, "hf3", "args.txt");
            for (int i = 0; i < 100 && !File.Exists(args); i++)
            {
                await Task.Delay(50);
            }
            await Task.Delay(100);
            var given = File.ReadAllLines(args);
            string pin = $"hf://datasets/someone/data@{StubHub.Commit}/data/";
            Assert.Equal(["--data", pin + "train-0.jsonl", "--data", pin + "train-1.jsonl", "--eval", pin + "test.jsonl", "--out"],
                given.Skip(2).Take(7).ToArray());
            Assert.Equal(0, _hub.FileCalls);
        }
        finally
        {
            Environment.SetEnvironmentVariable("AMQL_CLI", before);
        }
    }

    [Theory]
    [InlineData("""{ "dataset": "/etc/passwd" }""", "invalid_argument")]
    [InlineData("""{ "dataset": "owner/name" }""", "invalid_argument")]
    [InlineData("""{ }""", "invalid_argument")]
    [InlineData("""{ "dataset": "hf://datasets/someone/data?split=dev" }""", "dataset_unreadable")]
    [InlineData("""{ "dataset": "hf://datasets/someone/data/missing.parquet" }""", "dataset_unreadable")]
    public async Task What_is_not_a_readable_dataset_is_refused(string json, string code)
    {
        var (status, body) = await Put("/amql/training/runs/hf2/dataset/data", json);
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal(code, body!["error"]!["code"]!.GetValue<string>());
        Assert.Empty(Directory.Exists(Path.Combine(Runs, "hf2", "input")) ? Directory.GetFiles(Path.Combine(Runs, "hf2", "input")) : []);
    }

    [Fact]
    public void A_reference_that_names_anything_but_dataset_files_is_refused()
    {
        string file = Path.Combine(_dir.Path, "data" + TrainingRoutes.DatasetExtension);
        File.WriteAllLines(file, [$"hf://datasets/someone/data@{StubHub.Commit}/data/test.jsonl", "/etc/passwd"]);
        Assert.Throws<ApiException>(() => TrainingRoutes.DataArguments(file));
        File.WriteAllLines(file, ["hf://datasets/someone/data"]);     // not pinned to a commit
        Assert.Throws<ApiException>(() => TrainingRoutes.DataArguments(file));
    }
}
