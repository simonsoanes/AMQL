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
/// Runs on a server that stream a Hugging Face dataset (docs/hf-datasets.md, "On a server"): training, persona flag
/// and adapter runs. The client names the dataset; the server looks it up on the Hub (here a stub Hub) with the
/// client's token when one is sent, else its own, keeps only its files' pinned names, and the run streams them; the
/// token reaches the run in its environment only, and is written nowhere.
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
    public async Task A_validation_dataset_is_named_and_kept_pinned_in_place_of_a_file()
    {
        using (var upload = await _http.PutAsync("/amql/validation-runs/v/data", new StringContent("{\"text\":\"a\"}\n")))
        {
            Assert.Equal(HttpStatusCode.OK, upload.StatusCode);
        }
        var (status, body) = await Put("/amql/validation-runs/v/dataset", $$"""{ "dataset": "hf://datasets/someone/data?split=train", "hfToken": "{{UserToken}}" }""");
        Assert.True(status == HttpStatusCode.OK, body?.ToJsonString());
        Assert.Equal(2, (int)body!["files"]!);
        (status, _) = await Put("/amql/validation-runs/v/dataset?index=1", """{ "dataset": "hf://datasets/someone/data/data/test.jsonl" }""");
        Assert.Equal(HttpStatusCode.OK, status);
        string input = Path.Combine(Runs, ValidationRunRoutes.Folder, "v", "input");
        Assert.Equal(["data-1.hf", "data.hf"], Directory.GetFiles(input).Select(Path.GetFileName).Order(StringComparer.Ordinal));
        string pin = $"hf://datasets/someone/data@{StubHub.Commit}/data/";
        Assert.Equal([pin + "train-0.jsonl", pin + "train-1.jsonl"], File.ReadAllLines(Path.Combine(input, "data.hf")));
        Assert.Equal(UserToken, _hub.TokensSeen.First());
        Assert.Equal(0, _hub.FileCalls);
        (status, body) = await Put("/amql/validation-runs/v/dataset", """{ "dataset": "not a dataset" }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);

        // A training run's validation files, likewise.
        (status, _) = await Put("/amql/training/runs/tv/dataset/validate?index=2", """{ "dataset": "hf://datasets/someone/data?split=test" }""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal([pin + "test.jsonl"], File.ReadAllLines(Path.Combine(Runs, "tv", "input", "validate-2.hf")));
        HoldsNoToken(Runs);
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

    private const string UserToken = "hf_userTokenForTests123";

    /// <summary>A fake amql-cli that writes down its arguments and the token it was given; null on Windows.</summary>
    private string? FakeCli()
    {
        if (OperatingSystem.IsWindows())
        {
            return null;
        }
        string cli = Path.Combine(_dir.Path, "fake-cli.sh");
        File.WriteAllText(cli, "#!/bin/sh\nprintf '%s\\n' \"$@\" > args.txt\nprintf '%s' \"$HF_TOKEN\" > token.txt\n");
        File.SetUnixFileMode(cli, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        return cli;
    }

    private static async Task<string> WaitForFile(string path)
    {
        for (int i = 0; i < 100 && !File.Exists(path); i++)
        {
            await Task.Delay(50);
        }
        await Task.Delay(100);
        return File.ReadAllText(path);
    }

    /// <summary>Every file under <paramref name="dir"/> but the fake's own record of the token holds no token.</summary>
    private static void HoldsNoToken(string dir)
    {
        foreach (string f in Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories).Where(f => Path.GetFileName(f) != "token.txt"))
        {
            Assert.DoesNotContain(UserToken, File.ReadAllText(f));
        }
    }

    [Fact]
    public void A_token_used_for_a_flow_of_work_reads_a_gated_dataset_and_is_not_answered_to_another_from_the_cache()
    {
        if (Amql.Hf.HfDownloader.ResolveToken() is not null)
        {
            return;     // this machine has a token of its own: the refusals below cannot be seen
        }
        _hub.RequiredToken = UserToken;
        Assert.Throws<HfDatasetException>(() => HfDatasets.Resolve("hf://datasets/someone/data?split=test"));
        using (HfDatasets.UseToken(UserToken))
        {
            Assert.Single(HfDatasets.Resolve("hf://datasets/someone/data?split=test").Files);
        }
        Assert.Throws<HfDatasetException>(() => HfDatasets.Resolve("hf://datasets/someone/data?split=test"));
        Assert.Null(HfDatasets.Token());
    }

    [Fact]
    public async Task The_clients_token_reads_a_gated_dataset_and_reaches_the_trainer_in_its_environment_only()
    {
        if (FakeCli() is not { } cli)
        {
            return;
        }
        _hub.RequiredToken = UserToken;
        string? before = Environment.GetEnvironmentVariable("AMQL_CLI");
        Environment.SetEnvironmentVariable("AMQL_CLI", cli);
        try
        {
            if (Amql.Hf.HfDownloader.ResolveToken() is null)
            {
                var (refused, why) = await Put("/amql/training/runs/hf5/dataset/data", """{ "dataset": "hf://datasets/someone/data?split=train" }""");
                Assert.Equal(HttpStatusCode.BadRequest, refused);
                Assert.Equal("dataset_unreadable", why!["error"]!["code"]!.GetValue<string>());
            }
            var (status, _) = await Put("/amql/training/runs/hf5/dataset/data", $$"""{ "dataset": "hf://datasets/someone/data?split=train", "hfToken": "{{UserToken}}" }""");
            Assert.Equal(HttpStatusCode.OK, status);
            using (var start = await _http.PostAsync("/amql/training/runs/hf5",
                new StringContent($$"""{ "container": "tiny", "arguments": ["--steps", "2"], "hfToken": "{{UserToken}}" }""", Encoding.UTF8, "application/json")))
            {
                Assert.Equal(HttpStatusCode.OK, start.StatusCode);
            }
            string run = Path.Combine(Runs, "hf5");
            Assert.Equal(UserToken, await WaitForFile(Path.Combine(run, "token.txt")));
            Assert.DoesNotContain(UserToken, File.ReadAllText(Path.Combine(run, "args.txt")));
            HoldsNoToken(run);
            var (bad, _) = await Put("/amql/training/runs/hf6/dataset/data", """{ "dataset": "hf://datasets/someone/data", "hfToken": "two words" }""");
            Assert.Equal(HttpStatusCode.BadRequest, bad);
        }
        finally
        {
            Environment.SetEnvironmentVariable("AMQL_CLI", before);
        }
    }

    [Fact]
    public async Task Persona_flag_streams_a_named_dataset_with_the_clients_token()
    {
        if (FakeCli() is not { } cli)
        {
            return;
        }
        _hub.RequiredToken = UserToken;
        string? before = Environment.GetEnvironmentVariable("AMQL_CLI");
        Environment.SetEnvironmentVariable("AMQL_CLI", cli);
        try
        {
            using (var put = await _http.PutAsync("/amql/persona-runs/fl/input/a.persona.json", new StringContent(PersonaSpecTests.Minimal)))
            {
                Assert.Equal(HttpStatusCode.OK, put.StatusCode);
            }
            var (named, answer) = await Put("/amql/persona-runs/fl/dataset", $$"""{ "dataset": "hf://datasets/someone/data?split=train", "hfToken": "{{UserToken}}" }""");
            Assert.Equal(HttpStatusCode.OK, named);
            Assert.Equal(2, answer!["files"]!.GetValue<int>());
            using (var start = await _http.PostAsync("/amql/persona-runs/fl",
                new StringContent($$"""{ "command": "flag", "container": "tiny", "hfToken": "{{UserToken}}" }""", Encoding.UTF8, "application/json")))
            {
                Assert.Equal(HttpStatusCode.Created, start.StatusCode);
            }
            string run = Path.Combine(Runs, PersonaRunRoutes.Folder, "fl");
            Assert.Equal(UserToken, await WaitForFile(Path.Combine(run, "token.txt")));
            var args = File.ReadAllLines(Path.Combine(run, "args.txt"));
            string pin = $"hf://datasets/someone/data@{StubHub.Commit}/data/";
            Assert.Equal(["persona", "flag", pin + "train-0.jsonl", "--spec"], args[..4]);
            int more = Array.IndexOf(args, "--data");
            Assert.Equal(pin + "train-1.jsonl", args[more + 1]);
            Assert.Equal(0, _hub.FileCalls);
            HoldsNoToken(run);
        }
        finally
        {
            Environment.SetEnvironmentVariable("AMQL_CLI", before);
        }
    }

    [Fact]
    public void An_adapter_runs_dataset_is_read_as_rows_from_the_hub_with_the_token_given()
    {
        _hub.Add("data/rows.jsonl", "{\"prompt\":\"p1\",\"completion\":\"c1\"}\n\n{\"prompt\":\"p2\",\"completion\":\"c2\"}\n");
        _hub.RequiredToken = UserToken;
        using (HfDatasets.UseToken(UserToken))
        {
            var lines = AdapterRunRoutes.Lines("hf://datasets/someone/data/data/rows.jsonl").Where(l => l.Trim().Length > 0).ToList();
            Assert.Equal(2, lines.Count);
            Assert.Equal("p2", (string?)JsonNode.Parse(lines[1])!["prompt"]);
        }
        Assert.DoesNotContain(_hub.TokensSeen, t => t is not null && t != UserToken);
    }

    [Fact]
    public void Flag_scores_every_file_of_a_dataset_into_one_output_reading_each_from_the_hub()
    {
        _hub.Add("flag/a.jsonl", "{\"prompt\":\"q1\",\"completion\":\"haha\"}\n{\"prompt\":\"q2\",\"completion\":\"no\"}\n")
            .Add("flag/b.jsonl", "{\"prompt\":\"q3\",\"completion\":\"haha too\"}\n");
        var dir = Amql.Persona.PersonaMath.Unit(PersonaMathTests.Gaussian(new Random(7), 32));
        var vectors = PersonaMathTests.Vectors(32, ("humorous", dir, 1.5));
        var model = new PersonaExtractTests.SyntheticModel(ex => ex.Reply is { } r && r.Contains("haha", StringComparison.Ordinal)
            ? dir.Select(x => 3 * x).ToArray() : new double[32], noise: 0.01);
        var traits = Amql.Cli.PersonaFlag.Traits(vectors, ["humorous"], null, raw: false);
        var files = DataFiles.Expand(["hf://datasets/someone/data/flag/*.jsonl"]);
        Assert.Equal(2, files.Count);
        string output = Path.Combine(_dir.Path, "flagged.jsonl");
        var counts = Amql.Cli.PersonaFlag.FlagFiles(model, files, output, traits, "response", proxy: false);
        Assert.Equal(3, counts.Read);
        var rows = File.ReadAllLines(output).Select(l => JsonNode.Parse(l)!).ToList();
        Assert.Equal(["q1", "q2", "q3"], rows.Select(r => (string)r["prompt"]!).ToArray());
        double Score(int i) => (double)rows[i][traits[0].Column]!;
        Assert.True(Score(0) > Score(1) && Score(2) > Score(1), $"{Score(0)} {Score(1)} {Score(2)}");     // the "haha" replies, from both files
        Assert.Single(Directory.GetFiles(_dir.Path, "*.jsonl"));     // nothing of the dataset kept
    }

    [Fact]
    public async Task Studio_sends_the_token_only_to_a_server_set_to_take_it()
    {
        var settings = new Amql.Gui.Services.RemoteServerSettings { Url = _http.BaseAddress!.ToString().TrimEnd('/') };
        var server = new Amql.Gui.Services.RemoteServer(settings, _dir.Path, () => { });
        Assert.Null(server.HubToken);
        Environment.SetEnvironmentVariable("HF_TOKEN", UserToken);
        try
        {
            Assert.Null(server.HubToken);
            settings.SendHfToken = true;
            Assert.Equal(UserToken, server.HubToken);
        }
        finally
        {
            Environment.SetEnvironmentVariable("HF_TOKEN", null);
        }
        _hub.RequiredToken = UserToken;
        var client = new Amql.Gui.Services.ServerClient(settings.Url, "k");
        var named = await client.PutPersonaDatasetAsync("st", "hf://datasets/someone/data?split=test", UserToken);
        Assert.True(named.Ok, named.Error);
        Assert.Equal(1, named.Value!.Files);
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
