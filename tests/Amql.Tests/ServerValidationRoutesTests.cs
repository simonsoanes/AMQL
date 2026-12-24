using System.Globalization;
using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Server;
using Amql.Hf;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Corpus validation on a remote server (docs/corpus-validation.md, "On a remote server"): <c>/amql/validation-runs</c>
/// and the validation files of <c>/amql/training</c>, against an in-process server whose amql-cli is the real one
/// (<c>AMQL_CLI</c> = the amql-cli.dll beside the tests), on the tiny CPU fixture. The child runs below normal priority
/// on two threads.
/// </summary>
[Collection("AMQL_CLI")]
public sealed class ServerValidationRoutesTests : IAsyncLifetime
{
    private static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny");

    private readonly ITestOutputHelper _output;
    private readonly TempDir _dir = new();
    private WebApplication _app = null!;
    private ModelRegistry _registry = null!;
    private HttpClient _http = null!;
    private string? _cliBefore;

    public ServerValidationRoutesTests(ITestOutputHelper output) => _output = output;

    private string Runs => Path.Combine(_dir.Path, "runs");
    private string Store => Path.Combine(_dir.Path, "store");

    public async Task InitializeAsync()
    {
        _cliBefore = Environment.GetEnvironmentVariable("AMQL_CLI");
        Environment.SetEnvironmentVariable("AMQL_CLI", Path.Combine(AppContext.BaseDirectory, "amql-cli.dll"));
        string tiny = Path.Combine(Store, "tiny");
        ModelToContainer.Encode(Fixture, tiny, "qwen-lm-tiny");
        foreach (string f in new[] { "tokenizer.json", "tokenizer_config.json" })
        {
            if (!File.Exists(Path.Combine(tiny, f)))
            {
                File.Copy(Path.Combine(Fixture, f), Path.Combine(tiny, f));
            }
        }
        _registry = new ModelRegistry(new LocalModelLoader(warm: false));
        // A classifier at 127.0.0.1 is allowed (the default list); 10.9.9.9 is not.
        _app = ServerApp.Build(_registry, new ServerSettings(ApiKey: "k") { ModelStore = Store, TrainRuns = Runs });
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
        Environment.SetEnvironmentVariable("AMQL_CLI", _cliBefore);
        _dir.Dispose();
    }

    private async Task<(HttpStatusCode Status, JsonNode? Body)> Send(HttpMethod method, string path, string? json = null)
    {
        using var request = new HttpRequestMessage(method, path);
        if (json is not null)
        {
            request.Content = new StringContent(json, Encoding.UTF8, "application/json");
        }
        using var response = await _http.SendAsync(request);
        string text = await response.Content.ReadAsStringAsync();
        return (response.StatusCode, text.Length > 0 ? JsonNode.Parse(text) : null);
    }

    private async Task<HttpStatusCode> Put(string path, string text)
    {
        using var response = await _http.PutAsync(path, new StringContent(text));
        if (response.StatusCode != HttpStatusCode.OK)
        {
            _output.WriteLine(await response.Content.ReadAsStringAsync());
        }
        return response.StatusCode;
    }

    private async Task<JsonNode> WaitFor(string path, params string[] states)
    {
        for (int i = 0; i < 1200; i++)
        {
            var (_, info) = await Send(HttpMethod.Get, path);
            if (states.Contains((string?)info!["state"]))
            {
                return info;
            }
            await Task.Delay(100);
        }
        var (_, output) = await Send(HttpMethod.Get, path + "/output");
        _output.WriteLine(output?.ToJsonString());
        throw new TimeoutException(path + " did not reach " + string.Join("/", states));
    }

    private async Task<string> Output(string path)
    {
        var (_, output) = await Send(HttpMethod.Get, path + "/output");
        return string.Join("\n", output!["lines"]!.AsArray().Select(l => (string?)l));
    }

    private static string Sentence(Random rng)
    {
        string[] words = ["the", "cat", "sat", "on", "a", "mat", "dog", "ran", "to", "park", "bird", "sang", "in", "tree"];
        return string.Join(' ', Enumerable.Range(0, 4 + rng.Next(5)).Select(_ => words[rng.Next(words.Length)]));
    }

    private static string Jsonl(int rows, int seed) =>
        string.Join("\n", Enumerable.Range(0, rows).Select(i =>
            new JsonObject { ["text"] = Sentence(new Random(seed * 100 + i)), ["topic"] = i % 3 == 0 ? "pets" : "places" }.ToJsonString())) + "\n";

    private static string Csv(int rows, int seed)
    {
        var sb = new StringBuilder("text,topic\n");
        for (int i = 0; i < rows; i++)
        {
            sb.Append(CultureInfo.InvariantCulture, $"\"{Sentence(new Random(seed * 100 + i))}\",{(i % 2 == 0 ? "pets" : "places")}\n");
        }
        return sb.ToString();
    }

    private async Task<JsonObject> FetchJson(string path)
    {
        using var response = await _http.GetAsync(path);
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        return JsonNode.Parse(await response.Content.ReadAsStringAsync())!.AsObject();
    }

    private const string Cpu = "\"--device\", \"cpu\", \"--threads\", \"2\", \"--seq-len\", \"32\"";

    [Fact]
    public async Task A_validation_runs_on_the_server_and_its_report_and_log_are_fetched()
    {
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/v1/data?index=0", Jsonl(9, 1)));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/v1/data?index=1&ext=csv", Csv(6, 2)));
        var (_, fresh) = await Send(HttpMethod.Get, "/amql/validation-runs/v1");
        Assert.Equal("new", (string?)fresh!["state"]);
        var (status, started) = await Send(HttpMethod.Post, "/amql/validation-runs/v1",
            $$"""{ "container": "tiny", "arguments": ["--class-field", "topic", "--fail-above", "8", {{Cpu}}] }""");
        Assert.Equal(HttpStatusCode.Created, status);
        Assert.Equal("tiny", (string?)started!["container"]);
        var info = await WaitFor("/amql/validation-runs/v1", "finished", "failed");
        _output.WriteLine(await Output("/amql/validation-runs/v1"));
        Assert.Equal("finished", (string?)info["state"]);
        Assert.Equal(15, (long?)info["rowsDone"]);
        Assert.Equal(15, (long?)info["rowsOf"]);

        var (_, files) = await Send(HttpMethod.Get, "/amql/validation-runs/v1/files");
        var paths = files!.AsArray().Select(f => (string)f!["path"]!).ToList();
        Assert.Contains("result/report.json", paths);
        Assert.Contains("result/rows.jsonl", paths);
        Assert.Contains("result/validate.log.jsonl", paths);
        Assert.DoesNotContain(paths, p => p.Contains("set.jsonl", StringComparison.Ordinal));
        var report = await FetchJson("/amql/validation-runs/v1/files/result/report.json");
        Assert.Equal(15, (int)report["all"]!["rows"]!);
        Assert.Equal(["pets", "places"], report["classes"]!.AsArray().Select(c => (string)c!["name"]!));
        Assert.Equal(["data.jsonl", "data-1.csv"], report["files"]!.AsArray().Select(c => (string)c!["name"]!));
        Assert.NotNull(report["all"]!["failing"]);

        using (var log = await _http.GetAsync("/amql/validation-runs/v1/log?from=0"))
        {
            string text = await log.Content.ReadAsStringAsync();
            Assert.Equal(text.Length.ToString(CultureInfo.InvariantCulture), log.Headers.GetValues("X-Log-Length").Single());
            Assert.Contains("\"kind\":\"finished\"", text);
        }

        // Against the first as its baseline: the same model and rows, so no change.
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/v2/data", Jsonl(9, 1)));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/v2/data?index=1&ext=csv", Csv(6, 2)));
        (status, _) = await Send(HttpMethod.Post, "/amql/validation-runs/v2",
            $$"""{ "container": "tiny", "baseline": "v1", "arguments": ["--class-field", "topic", {{Cpu}}] }""");
        Assert.Equal(HttpStatusCode.Created, status);
        Assert.Equal("finished", (string?)(await WaitFor("/amql/validation-runs/v2", "finished", "failed"))["state"]);
        var second = await FetchJson("/amql/validation-runs/v2/files/result/report.json");
        Assert.Equal(0.0, (double)second["all"]!["change"]!, 9);

        // A run that has run takes no more files; one that is going cannot be deleted; a finished one can.
        Assert.Equal(HttpStatusCode.Conflict, await Put("/amql/validation-runs/v1/data", Jsonl(2, 3)));
        var (listed, list) = await Send(HttpMethod.Get, "/amql/validation-runs");
        Assert.Equal(["v1", "v2"], list!["data"]!.AsArray().Select(r => (string)r!["name"]!));
        Assert.Equal(HttpStatusCode.OK, (await Send(HttpMethod.Delete, "/amql/validation-runs/v2")).Status);
        // Validation runs are not training runs.
        var (_, training) = await Send(HttpMethod.Get, "/amql/training");
        Assert.DoesNotContain(training!["runs"]!.AsArray(), r => ((string?)r!["name"])?.StartsWith('.') == true);
    }

    [Fact]
    public async Task A_remote_training_run_validates_and_its_checkpoint_is_validated_on_its_own()
    {
        // The store's container has a second version, so the run trains on tiny@2 (its newest).
        CopyFolder(Path.Combine(Store, "tiny"), Path.Combine(Store, "tiny@2"));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/t1/data/data", Jsonl(24, 5)));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/t1/data/validate?ext=csv", Csv(6, 6)));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/t1/data/validate?index=1", Jsonl(5, 7)));
        var (status, body) = await Send(HttpMethod.Post, "/amql/training/runs/t1", $$"""
            { "container": "tiny", "arguments": ["--steps", "2", "--batch", "2", "--warmup", "0", "--save-every", "2",
              "--validate-every", "1", "--validate-class-field", "topic", {{Cpu}}] }
            """);
        Assert.True(status == HttpStatusCode.OK, body?.ToJsonString());
        var info = await WaitFor("/amql/training/runs/t1", "finished", "failed", "interrupted");
        _output.WriteLine(await Output("/amql/training/runs/t1"));
        Assert.Equal("finished", (string?)info["state"]);

        var (_, files) = await Send(HttpMethod.Get, "/amql/training/runs/t1/files");
        var paths = files!.AsArray().Select(f => (string)f!["path"]!).ToList();
        Assert.Contains("validation/step-0000000.json", paths);
        Assert.Contains("validation/step-0000002.json", paths);
        Assert.Contains("validation/step-0000002.rows.jsonl", paths);
        var step2 = await FetchJson("/amql/training/runs/t1/files/validation/step-0000002.json");
        Assert.Equal(11, (int)step2["all"]!["rows"]!);
        Assert.Equal(["validate.csv", "validate-1.jsonl"], step2["files"]!.AsArray().Select(c => (string)c!["name"]!));
        using (var log = await _http.GetAsync("/amql/training/runs/t1/log"))
        {
            Assert.Equal(3, (await log.Content.ReadAsStringAsync()).Split('\n').Count(l => l.Contains("\"kind\":\"validate\"", StringComparison.Ordinal)));
        }

        // The run's checkpoint, validated on its own on the same rows (the container comes from the run): the same loss.
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/of-t1/data?ext=csv", Csv(6, 6)));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/of-t1/data?index=1", Jsonl(5, 7)));
        (status, body) = await Send(HttpMethod.Post, "/amql/validation-runs/of-t1",
            $$"""{ "run": "t1", "weights": "step-0000002", "arguments": ["--class-field", "topic", {{Cpu}}] }""");
        Assert.True(status == HttpStatusCode.Created, body?.ToJsonString());
        Assert.Equal("tiny@2", (string?)body!["container"]);
        Assert.Equal("step-0000002", (string?)body["weights"]);
        Assert.Equal("finished", (string?)(await WaitFor("/amql/validation-runs/of-t1", "finished", "failed"))["state"]);
        _output.WriteLine(await Output("/amql/validation-runs/of-t1"));
        var alone = await FetchJson("/amql/validation-runs/of-t1/files/result/report.json");
        Assert.Equal((double)step2["all"]!["loss"]!, (double)alone["all"]!["loss"]!, 5);

        // A container other than the one the run trained on is refused.
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/other/data", Jsonl(2, 1)));
        (status, body) = await Send(HttpMethod.Post, "/amql/validation-runs/other", """{ "run": "t1", "container": "elsewhere" }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("container", (string?)body!["error"]!["param"]);
    }

    private static void CopyFolder(string from, string to)
    {
        Directory.CreateDirectory(to);
        foreach (string f in Directory.GetFiles(from))
        {
            File.Copy(f, Path.Combine(to, Path.GetFileName(f)));
        }
        foreach (string d in Directory.GetDirectories(from))
        {
            CopyFolder(d, Path.Combine(to, Path.GetFileName(d)));
        }
    }

    [Fact]
    public async Task A_stop_ends_a_run_as_stopped_whether_or_not_it_was_scoring()
    {
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/s1/data", Jsonl(4000, 9)));
        var (status, _) = await Send(HttpMethod.Post, "/amql/validation-runs/s1", $$"""{ "container": "tiny", "arguments": ["--batch", "1", {{Cpu}}] }""");
        Assert.Equal(HttpStatusCode.Created, status);
        var (stopStatus, stopping) = await Send(HttpMethod.Post, "/amql/validation-runs/s1/stop");
        Assert.True(stopStatus == HttpStatusCode.OK, stopping?.ToJsonString());
        var info = await WaitFor("/amql/validation-runs/s1", "stopped", "finished", "failed");
        _output.WriteLine(await Output("/amql/validation-runs/s1"));
        Assert.Equal("stopped", (string?)info["state"]);
        Assert.Equal(HttpStatusCode.Conflict, (await Send(HttpMethod.Post, "/amql/validation-runs/s1/stop")).Status);

        // Once scoring: the STOP file, and a report of the rows scored.
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/s2/data", Jsonl(4000, 9)));
        Assert.Equal(HttpStatusCode.Created, (await Send(HttpMethod.Post, "/amql/validation-runs/s2", $$"""{ "container": "tiny", "arguments": ["--batch", "1", {{Cpu}}] }""")).Status);
        await WaitFor("/amql/validation-runs/s2", "running", "finished");
        for (int i = 0; i < 600 && (long?)(await Send(HttpMethod.Get, "/amql/validation-runs/s2")).Body!["rowsOf"] is null; i++)
        {
            await Task.Delay(50);
        }
        Assert.Equal(HttpStatusCode.OK, (await Send(HttpMethod.Post, "/amql/validation-runs/s2/stop")).Status);
        info = await WaitFor("/amql/validation-runs/s2", "stopped", "finished", "failed");
        Assert.Equal("stopped", (string?)info["state"]);
        var report = await FetchJson("/amql/validation-runs/s2/files/result/report.json");
        Assert.False((bool)report["complete"]!);
        Assert.InRange((int)report["all"]!["rows"]!, 1, 3999);
    }

    [Fact]
    public async Task A_gap_in_the_files_is_refused_and_a_place_can_be_cleared()
    {
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/g/data", Jsonl(2, 1)));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/g/data?index=2", Jsonl(2, 2)));
        var (status, body) = await Send(HttpMethod.Post, "/amql/validation-runs/g", """{ "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains("index 1", (string?)body!["error"]!["message"]);
        Assert.Equal(HttpStatusCode.OK, (await Send(HttpMethod.Delete, "/amql/validation-runs/g/data?index=2")).Status);
        Assert.Equal(["data.jsonl"], Directory.GetFiles(Path.Combine(Runs, ValidationRunRoutes.Folder, "g", "input")).Select(Path.GetFileName));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/tg/data/validate?index=1", Jsonl(2, 2)));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/tg/data/data", Jsonl(2, 2)));
        (status, body) = await Send(HttpMethod.Post, "/amql/training/runs/tg", """{ "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("index", (string?)body!["error"]!["param"]);
        Assert.Equal(HttpStatusCode.OK, (await Send(HttpMethod.Delete, "/amql/training/runs/tg/data/validate?index=1")).Status);
        Assert.Equal(HttpStatusCode.OK, (await Send(HttpMethod.Delete, "/amql/training/runs/tg/validate-rules")).Status);
    }

    [Fact]
    public async Task Classify_rules_run_on_the_server_and_a_classifier_is_held_to_the_judge_hosts()
    {
        // Rules that need no classifier (kind none): the rows are sorted by the rules alone.
        string rules = """
            {
              "version": 1, "name": "test",
              "input": { "format": "auto" },
              "classifier": { "kind": "none", "server": "" },
              "rules": [ { "name": "pets", "when": { "all": [ { "field": "topic", "op": "equals", "value": "pets" } ] }, "then": { "output": "pets" } } ],
              "otherwise": { "output": "other" },
              "outputs": { "pets": { "format": "jsonl", "record": null }, "other": { "format": "jsonl", "record": null } }
            }
            """;
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/c1/data", Jsonl(9, 1)));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/c1/rules", rules));
        var (status, body) = await Send(HttpMethod.Post, "/amql/validation-runs/c1", $$"""{ "container": "tiny", "arguments": [{{Cpu}}] }""");
        Assert.True(status == HttpStatusCode.Created, body?.ToJsonString());
        Assert.Equal("finished", (string?)(await WaitFor("/amql/validation-runs/c1", "finished", "failed"))["state"]);
        var report = await FetchJson("/amql/validation-runs/c1/files/result/report.json");
        Assert.Equal([("other", 6), ("pets", 3)], report["classes"]!.AsArray().Select(g => ((string)g!["name"]!, (int)g["rows"]!)));

        // A classifier the server's --judge-hosts does not allow is refused before anything runs; so are rules that do not load.
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/c2/data", Jsonl(3, 1)));
        Assert.Equal(HttpStatusCode.BadRequest, await Put("/amql/validation-runs/c2/rules", "{ \"version\": 1 "));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/c2/rules", rules.Replace("\"kind\": \"none\", \"server\": \"\"", "\"kind\": \"classify\", \"server\": \"http://10.9.9.9:8000\", \"model\": \"m\"")));
        (status, body) = await Send(HttpMethod.Post, "/amql/validation-runs/c2", """{ "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("judge_not_allowed", (string?)body!["error"]!["code"]);
        (status, body) = await Send(HttpMethod.Post, "/amql/validation-runs/c2", """{ "container": "tiny", "classifyServer": "http://user:pw@127.0.0.1:9/" }""");
        Assert.Equal("invalid_argument", (string?)body!["error"]!["code"]);
        // The same for a training run's classifier.
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/t2/data/data", Jsonl(4, 1)));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/t2/data/validate", Jsonl(3, 1)));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/t2/validate-rules", rules));
        (status, body) = await Send(HttpMethod.Post, "/amql/training/runs/t2",
            """{ "container": "tiny", "validate": { "classifyServer": "http://10.9.9.9:8000" }, "arguments": ["--steps", "1"] }""");
        Assert.Equal("judge_not_allowed", (string?)body!["error"]!["code"]);
        // Over a loaded model (in this process) the rules are refused.
        (status, body) = await Send(HttpMethod.Post, "/amql/training/runs/t2", """{ "over": "tiny" }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("validate", (string?)body!["error"]!["param"]);
    }

    [Theory]
    [InlineData("""{ "container": "tiny", "arguments": ["--tokenizer", "x"] }""", "--tokenizer")]
    [InlineData("""{ "container": "tiny", "arguments": ["--out", "x"] }""", "--out")]
    [InlineData("""{ "container": "tiny", "arguments": ["--data", "x"] }""", "--data")]
    [InlineData("""{ "container": "tiny", "weights": "best" }""", "weights")]
    [InlineData("""{ "container": "tiny", "run": "no-such" }""", "run")]
    [InlineData("""{ "container": "tiny", "run": ".persona-runs" }""", "run")]
    [InlineData("""{ "container": "tiny", "baseline": "no-such" }""", "baseline")]
    [InlineData("""{ "container": "tiny", "classifyServer": "http://127.0.0.1:9" }""", "classifyServer")]
    [InlineData("""{ "container": "tiny", "arguments": ["--class-by", "label"] }""", "rules")]
    [InlineData("""{ "container": "missing" }""", "container")]
    public async Task What_a_start_may_not_ask_for_is_refused(string json, string param)
    {
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/bad/data", Jsonl(2, 1)));
        var (status, body) = await Send(HttpMethod.Post, "/amql/validation-runs/bad", json);
        Assert.True(status is HttpStatusCode.BadRequest or HttpStatusCode.NotFound, $"{status} {body?.ToJsonString()}");
        Assert.Equal(param, (string?)body!["error"]!["param"]);
        Assert.Equal("new", (string?)(await Send(HttpMethod.Get, "/amql/validation-runs/bad")).Body!["state"]);
    }

    [Fact]
    public async Task Uploads_are_checked_and_one_input_is_kept_at_each_place()
    {
        Assert.Equal(HttpStatusCode.BadRequest, await Put("/amql/validation-runs/u/data?ext=exe", "x"));
        Assert.Equal(HttpStatusCode.BadRequest, await Put("/amql/validation-runs/u/data?index=-1", "x"));
        Assert.Equal(HttpStatusCode.BadRequest, await Put("/amql/validation-runs/..x/data", "x"));
        Assert.Equal(HttpStatusCode.BadRequest, await Put("/amql/training/runs/u/data/validate?ext=exe", "x"));
        Assert.Equal(HttpStatusCode.BadRequest, await Put("/amql/training/runs/u/data/data?ext=csv", "x"));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/u/data", Jsonl(2, 1)));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/validation-runs/u/data?ext=csv", Csv(2, 1)));
        string input = Path.Combine(Runs, ValidationRunRoutes.Folder, "u", "input");
        Assert.Equal(["data.csv"], Directory.GetFiles(input).Select(Path.GetFileName));
    }
}
