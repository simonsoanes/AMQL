using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// Training runs for a remote client (docs/remote-training.md): <c>/amql/training</c> against an in-process server
/// whose amql-cli is a fake (a batch file, through <c>AMQL_CLI</c>) that writes a log and a checkpoint, waits for a
/// GO file or pauses on PAUSE. Windows only (the fake is a .cmd); no GPU, no real training.
/// </summary>
[Collection("AMQL_CLI")]
public sealed class ServerTrainingRoutesTests : IAsyncLifetime
{
    private const string Fake = """
        @echo off
        if "%2"=="export" goto export
        >args.txt echo %*
        if "%1"=="optimise" (
          echo {"best":true}> report.json
          mkdir export
          echo {}> export\index.json
          exit /b 0
        )
        >key.txt echo key=%AMQL_CLUSTER_KEY%
        echo fake trainer starting
        echo {"kind":"start","step":0,"steps":2}>> train.log.jsonl
        echo {"kind":"step","step":1,"loss":2.5}>> train.log.jsonl
        echo {"kind":"checkpoint","step":1}>> train.log.jsonl
        mkdir checkpoints\step-1 2>nul
        echo {"step":1}> checkpoints\step-1\state.json
        echo weights> checkpoints\step-1\weights.safetensors
        echo moments> checkpoints\step-1\optimizer.safetensors
        mkdir best 2>nul
        echo best> best\weights.safetensors
        echo {"checkpoint":"checkpoints/step-1","step":1}> latest.json
        if exist FAIL (
          echo it went wrong
          exit /b 3
        )
        :wait
        if exist PAUSE (
          echo {"kind":"paused","step":1,"reason":"PAUSE file"}>> train.log.jsonl
          exit /b 0
        )
        if exist GO goto done
        ping -n 2 127.0.0.1 >nul
        goto wait
        :done
        echo {"kind":"step","step":2,"loss":2.0}>> train.log.jsonl
        echo {"kind":"finished","step":2}>> train.log.jsonl
        echo fake trainer done
        exit /b 0
        :export
        >bake-args.txt echo %*
        if exist BAKEFAIL (
          echo the bake went wrong
          exit /b 4
        )
        :last
        if "%~2"=="" goto gotlast
        shift
        goto last
        :gotlast
        mkdir "%~1"
        echo {"baked":true}> "%~1\index.json"
        echo trained> "%~1\weights.bin"
        echo baked into %~1
        exit /b 0
        """;

    private readonly TempDir _dir = new();
    private WebApplication _app = null!;
    private ModelRegistry _registry = null!;
    private HttpClient _http = null!;
    private string? _cliBefore;

    private string Runs => Path.Combine(_dir.Path, "runs");
    private string Store => Path.Combine(_dir.Path, "store");

    public async Task InitializeAsync()
    {
        string cli = Path.Combine(_dir.Path, "fake-cli.cmd");
        File.WriteAllText(cli, Fake.Replace("\n", "\r\n"));
        _cliBefore = Environment.GetEnvironmentVariable("AMQL_CLI");
        Environment.SetEnvironmentVariable("AMQL_CLI", cli);
        Directory.CreateDirectory(Path.Combine(Store, "tiny"));
        File.WriteAllText(Path.Combine(Store, "tiny", "index.json"), "{}");
        _registry = new ModelRegistry(new LocalModelLoader(warm: false));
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
        await _app.StopAsync();   // kills a run still going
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

    private async Task Upload(string run, string which = "data", string text = "{\"text\":\"hello\"}\n")
    {
        using var response = await _http.PutAsync($"/amql/training/runs/{run}/data/{which}", new StringContent(text));
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
    }

    private async Task<JsonNode> WaitFor(string run, Func<JsonNode, bool> done)
    {
        for (int i = 0; i < 300; i++)
        {
            var (_, info) = await Send(HttpMethod.Get, $"/amql/training/runs/{run}");
            if (done(info!))
            {
                return info!;
            }
            await Task.Delay(100);
        }
        throw new TimeoutException($"run {run} did not get there");
    }

    private static string State(JsonNode info) => info["state"]!.GetValue<string>();

    [Fact]
    public async Task Optimise_uses_store_paths_and_serves_the_report_and_export()
    {
        if (!OperatingSystem.IsWindows()) return;
        var (status, started) = await Send(HttpMethod.Post, "/amql/optimise",
            """{"container":"tiny","suite":{"cases":[{"prompt":"a"}]},"judge":"self","export":true}""");
        Assert.Equal(HttpStatusCode.Accepted, status);
        string name = started!["name"]!.GetValue<string>();
        await WaitFor(name, info => State(info) == "finished");
        string args = File.ReadAllText(Path.Combine(Runs, name, "args.txt"));
        Assert.Contains("--judge self", args);
        Assert.Contains(Path.Combine(Store, "tiny"), args);
        Assert.Equal(HttpStatusCode.OK, (await Send(HttpMethod.Get, $"/amql/optimise/{name}/report")).Status);
        Assert.Equal(HttpStatusCode.OK, (await Send(HttpMethod.Get, $"/amql/training/runs/{name}/files/export/index.json")).Status);
    }

    private const int TrainingRoutesLimit = 16 << 20;

    [Fact]
    public async Task Optimise_convert_takes_calibration_text_not_a_server_path()
    {
        if (!OperatingSystem.IsWindows()) return;
        var (refused, _) = await Send(HttpMethod.Post, "/amql/optimise",
            """{"container":"tiny","suite":{"cases":[{"prompt":"a"}],"convert":{"calibration":"C:/secret.txt"}},"calibration":"text"}""");
        Assert.Equal(HttpStatusCode.BadRequest, refused);
        // Any spelling of a path key (the CLI reads the suite case-insensitively), and a scratch path too.
        foreach (var key in new[] { "Calibration", "CALIBRATION", "scratch", "Scratch" })
        {
            (refused, _) = await Send(HttpMethod.Post, "/amql/optimise",
                $$$"""{"container":"tiny","suite":{"cases":[{"prompt":"a"}],"convert":{"{{{key}}}":"C:/secret"}},"calibration":"text"}""");
            Assert.Equal(HttpStatusCode.BadRequest, refused);
        }
        (refused, _) = await Send(HttpMethod.Post, "/amql/optimise",
            """{"container":"tiny","suite":{"cases":[{"prompt":"a"}],"convert":{"stepsPerLayer":5}}}""");
        Assert.Equal(HttpStatusCode.BadRequest, refused);
        // Calibration text has a size limit.
        (refused, _) = await Send(HttpMethod.Post, "/amql/optimise",
            $$$"""{"container":"tiny","suite":{"cases":[{"prompt":"a"}],"convert":{}},"calibration":"{{{new string('a', TrainingRoutesLimit + 1)}}}"}""");
        Assert.Equal(HttpStatusCode.BadRequest, refused);
        var (status, started) = await Send(HttpMethod.Post, "/amql/optimise",
            """{"container":"tiny","suite":{"cases":[{"prompt":"a"}],"convert":{"stepsPerLayer":5}},"calibration":"the quick brown fox"}""");
        Assert.Equal(HttpStatusCode.Accepted, status);
        string name = started!["name"]!.GetValue<string>();
        await WaitFor(name, info => State(info) == "finished");
        string dir = Path.Combine(Runs, name);
        Assert.Equal("the quick brown fox", File.ReadAllText(Path.Combine(dir, "calibration.txt")));
        var suite = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, "suite.json")))!;
        Assert.Equal(Path.Combine(dir, "calibration.txt"), suite["convert"]!["calibration"]!.GetValue<string>());
        Assert.Equal(5, suite["convert"]!["stepsPerLayer"]!.GetValue<int>());
    }

    [Fact]
    public async Task Run_finishes_and_serves_its_results()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        var (status, list) = await Send(HttpMethod.Get, "/amql/training");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.True(list!["enabled"]!.GetValue<bool>());
        Assert.EndsWith("fake-cli.cmd", list["cli"]!.GetValue<string>());

        using (var put = await _http.PutAsync("/amql/training/runs/r1/data/data?ext=jsonl", new StringContent("{\"text\":\"hi\"}\n")))
        {
            var body = JsonNode.Parse(await put.Content.ReadAsStringAsync())!;
            Assert.Equal(14, body["bytes"]!.GetValue<long>());
            Assert.Equal(64, body["sha256"]!.GetValue<string>().Length);
        }
        await Upload("r1", "eval");
        Assert.Equal("new", State((await Send(HttpMethod.Get, "/amql/training/runs/r1")).Body!));

        (status, var started) = await Send(HttpMethod.Post, "/amql/training/runs/r1",
            """{ "container": "tiny", "arguments": ["--steps", "2", "--lr", "1e-4", "--tf32"] }""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Contains(State(started!), new[] { "starting", "running" });
        Assert.Equal("tiny", started!["container"]!.GetValue<string>());

        // A second run while the first goes: refused.
        await Upload("r2");
        (status, var busy) = await Send(HttpMethod.Post, "/amql/training/runs/r2", """{ "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.Conflict, status);
        Assert.Equal("training_busy", busy!["error"]!["code"]!.GetValue<string>());

        await WaitFor("r1", i => State(i) == "running" && i["checkpointStep"]?.GetValue<int>() == 1);
        string dir = Path.Combine(Runs, "r1");
        File.WriteAllText(Path.Combine(dir, "GO"), "");
        var info = await WaitFor("r1", i => State(i) == "finished");
        Assert.Equal(2, info["step"]!.GetValue<int>());
        Assert.Equal(2, info["totalSteps"]!.GetValue<int>());
        Assert.Equal(0, info["exitCode"]!.GetValue<int>());

        // The command line the server built: its own paths, the client's options after them.
        string args = File.ReadAllText(Path.Combine(dir, "args.txt")).Trim();
        // The run ends with its patch alone: the store changes only by a bake and a commit.
        Assert.StartsWith($"train {Path.Combine(Store, "tiny")} --data {Path.Combine(dir, "input", "data.jsonl")} --eval {Path.Combine(dir, "input", "eval.jsonl")} --out {dir} --patch-only", args);
        Assert.EndsWith("--steps 2 --lr 1e-4 --tf32", args);
        Assert.Equal("key=", File.ReadAllText(Path.Combine(dir, "key.txt")).Trim());

        // Output lines, by line number.
        (_, var output) = await Send(HttpMethod.Get, "/amql/training/runs/r1/output?from=0");
        var lines = output!["lines"]!.AsArray().Select(l => l!.GetValue<string>()).ToList();
        Assert.Contains("fake trainer starting", lines);
        Assert.Contains("fake trainer done", lines);
        long next = output["next"]!.GetValue<long>();
        (_, output) = await Send(HttpMethod.Get, $"/amql/training/runs/r1/output?from={next}");
        Assert.Empty(output!["lines"]!.AsArray());

        // The log from a byte offset, with its length.
        byte[] whole = File.ReadAllBytes(Path.Combine(dir, "train.log.jsonl"));
        using (var log = await _http.GetAsync("/amql/training/runs/r1/log?from=10"))
        {
            Assert.Equal(whole.Length.ToString(), log.Headers.GetValues("X-Log-Length").Single());
            Assert.Equal(whole[10..], await log.Content.ReadAsByteArrayAsync());
        }

        // Results: the checkpoint and best without the moments.
        (_, var files) = await Send(HttpMethod.Get, "/amql/training/runs/r1/files");
        var paths = files!.AsArray().Select(f => f!["path"]!.GetValue<string>()).ToList();
        Assert.Contains("train.log.jsonl", paths);
        Assert.Contains("latest.json", paths);
        Assert.Contains("checkpoints/step-1/state.json", paths);
        Assert.Contains("checkpoints/step-1/weights.safetensors", paths);
        Assert.Contains("best/weights.safetensors", paths);
        Assert.DoesNotContain(paths, p => p.Contains("optimizer"));
        using (var moments = await _http.GetAsync("/amql/training/runs/r1/files/checkpoints/step-1/optimizer.safetensors"))
        {
            Assert.Equal(HttpStatusCode.NotFound, moments.StatusCode);
        }
        using (var outside = await _http.GetAsync("/amql/training/runs/r1/files/input/data.jsonl"))
        {
            Assert.Equal(HttpStatusCode.NotFound, outside.StatusCode);
        }

        // Range on a result file.
        byte[] weights = File.ReadAllBytes(Path.Combine(dir, "checkpoints", "step-1", "weights.safetensors"));
        using (var request = new HttpRequestMessage(HttpMethod.Get, "/amql/training/runs/r1/files/checkpoints/step-1/weights.safetensors"))
        {
            request.Headers.Range = new RangeHeaderValue(2, null);
            using var part = await _http.SendAsync(request);
            Assert.Equal(HttpStatusCode.PartialContent, part.StatusCode);
            Assert.Equal(weights[2..], await part.Content.ReadAsByteArrayAsync());
        }

        // Started again over its own results: refused; deleted, it is gone.
        (status, var again) = await Send(HttpMethod.Post, "/amql/training/runs/r1", """{ "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.Conflict, status);
        Assert.Equal("run_exists", again!["error"]!["code"]!.GetValue<string>());
        (status, _) = await Send(HttpMethod.Delete, "/amql/training/runs/r1");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.False(Directory.Exists(dir));
    }

    /// <summary>A finished run, its checkpoint written by the fake.</summary>
    private async Task<string> FinishedRun(string run)
    {
        await Upload(run);
        var (status, _) = await Send(HttpMethod.Post, $"/amql/training/runs/{run}", """{ "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.OK, status);
        await WaitFor(run, i => State(i) == "running" && i["checkpointStep"]?.GetValue<int>() == 1);
        string dir = Path.Combine(Runs, run);
        File.WriteAllText(Path.Combine(dir, "GO"), "");
        await WaitFor(run, i => State(i) == "finished");
        return dir;
    }

    [Fact]
    public async Task Bake_by_default_stages_an_update_of_the_container_trained_and_the_commit_puts_it_in_place()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        string dir = await FinishedRun("b1");
        var (status, baked) = await Send(HttpMethod.Post, "/amql/training/runs/b1/bake", """{ "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.Created, status);
        Assert.Equal("tiny", baked!["name"]!.GetValue<string>());
        Assert.True(baked["staged"]!.GetValue<bool>());
        string bakeArgs = File.ReadAllText(Path.Combine(dir, "bake-args.txt")).Trim();
        Assert.StartsWith($"train export {dir} --container {Path.Combine(Store, "tiny")} --patch-out", bakeArgs);
        Assert.DoesNotContain("--best", bakeArgs);
        // Nothing in the store has changed yet.
        Assert.False(File.Exists(Path.Combine(Store, "tiny", "weights.bin")));

        var files = baked["files"]!.AsArray();
        Assert.Contains(files, f => f!["path"]!.GetValue<string>() == "weights.bin");
        var commit = new JsonObject
        {
            ["update"] = true,
            ["files"] = new JsonArray(files.Select(f => (JsonNode?)new JsonObject { ["path"] = f!["path"]!.GetValue<string>(), ["sha256"] = f["sha256"]!.GetValue<string>() }).ToArray()),
        };
        (status, var committed) = await Send(HttpMethod.Post, "/amql/containers/tiny/commit", commit.ToJsonString());
        Assert.Equal(HttpStatusCode.Created, status);
        string current = committed!["path"]!.GetValue<string>();
        Assert.Equal("trained", File.ReadAllText(Path.Combine(current, "weights.bin")).Trim());

        // Baked again with nothing committed in between: one staged update at a time.
        (status, _) = await Send(HttpMethod.Post, "/amql/training/runs/b1/bake", """{ "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.Created, status);
        (status, var twice) = await Send(HttpMethod.Post, "/amql/training/runs/b1/bake", """{ "container": "tiny", "best": true }""");
        Assert.Equal(HttpStatusCode.Conflict, status);
        Assert.Equal("upload_exists", twice!["error"]!["code"]!.GetValue<string>());
    }

    [Fact]
    public async Task Bake_as_another_name_writes_a_new_container_and_leaves_the_trained_one()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        string dir = await FinishedRun("b2");
        var (status, baked) = await Send(HttpMethod.Post, "/amql/training/runs/b2/bake", """{ "container": "tiny", "as": "tiny-trained", "best": true }""");
        Assert.Equal(HttpStatusCode.Created, status);
        Assert.False(baked!["staged"]!.GetValue<bool>());
        Assert.Equal("tiny-trained", baked["name"]!.GetValue<string>());
        Assert.Contains("--best", File.ReadAllText(Path.Combine(dir, "bake-args.txt")));
        Assert.Equal("trained", File.ReadAllText(Path.Combine(Store, "tiny-trained", "weights.bin")).Trim());
        Assert.False(File.Exists(Path.Combine(Store, "tiny", "weights.bin")));

        (status, var exists) = await Send(HttpMethod.Post, "/amql/training/runs/b2/bake", """{ "container": "tiny", "as": "tiny-trained" }""");
        Assert.Equal(HttpStatusCode.Conflict, status);
        Assert.Equal("container_exists", exists!["error"]!["code"]!.GetValue<string>());
    }

    [Fact]
    public async Task A_failed_bake_leaves_nothing_staged()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        string dir = await FinishedRun("b3");
        File.WriteAllText(Path.Combine(dir, "BAKEFAIL"), "");
        var (status, failed) = await Send(HttpMethod.Post, "/amql/training/runs/b3/bake", """{ "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.InternalServerError, status);
        Assert.Equal("bake_failed", failed!["error"]!["code"]!.GetValue<string>());
        Assert.Contains("the bake went wrong", failed["error"]!["message"]!.GetValue<string>());
        File.Delete(Path.Combine(dir, "BAKEFAIL"));
        // Nothing was left staged: a bake goes through now.
        (status, _) = await Send(HttpMethod.Post, "/amql/training/runs/b3/bake", """{ "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.Created, status);
    }

    [Fact]
    public async Task A_run_still_going_is_not_baked()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        await Upload("b4");
        var (status, _) = await Send(HttpMethod.Post, "/amql/training/runs/b4", """{ "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.OK, status);
        await WaitFor("b4", i => State(i) == "running");
        (status, var busy) = await Send(HttpMethod.Post, "/amql/training/runs/b4/bake", """{ "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.Conflict, status);
        Assert.Equal("training_busy", busy!["error"]!["code"]!.GetValue<string>());
    }

    [Fact]
    public async Task Several_data_files_are_passed_in_index_order()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        using (var put = await _http.PutAsync("/amql/training/runs/m1/data/data?index=2&ext=txt", new StringContent("third")))
        {
            Assert.Equal(HttpStatusCode.OK, put.StatusCode);
        }
        await Upload("m1");
        using (var put = await _http.PutAsync("/amql/training/runs/m1/data/data?index=1", new StringContent("{\"text\":\"b\"}\n")))
        {
            Assert.Equal(HttpStatusCode.OK, put.StatusCode);
        }
        using (var bad = await _http.PutAsync("/amql/training/runs/m1/data/eval?index=1", new StringContent("x")))
        {
            Assert.Equal(HttpStatusCode.BadRequest, bad.StatusCode);
        }
        using (var bad = await _http.PutAsync("/amql/training/runs/m1/data/data?index=-1", new StringContent("x")))
        {
            Assert.Equal(HttpStatusCode.BadRequest, bad.StatusCode);
        }
        var (status, _) = await Send(HttpMethod.Post, "/amql/training/runs/m1", """{ "container": "tiny", "arguments": ["--steps", "2", "--data-mix"] }""");
        Assert.Equal(HttpStatusCode.OK, status);
        string dir = Path.Combine(Runs, "m1");
        await WaitFor("m1", i => State(i) == "running" && i["checkpointStep"]?.GetValue<int>() == 1);
        File.WriteAllText(Path.Combine(dir, "GO"), "");
        await WaitFor("m1", i => State(i) == "finished");
        string args = File.ReadAllText(Path.Combine(dir, "args.txt")).Trim();
        string input = Path.Combine(dir, "input");
        Assert.StartsWith($"train {Path.Combine(Store, "tiny")} --data {Path.Combine(input, "data.jsonl")} --data {Path.Combine(input, "data-1.jsonl")} " +
                          $"--data {Path.Combine(input, "data-2.txt")} --out {dir}", args);
        Assert.EndsWith("--steps 2 --data-mix", args);
    }

    [Fact]
    public async Task Pause_writes_the_file_and_resume_and_stop_follow()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        await Upload("p");
        var (status, _) = await Send(HttpMethod.Post, "/amql/training/runs/p", """{ "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.OK, status);
        await WaitFor("p", i => State(i) == "running");
        (status, var pausing) = await Send(HttpMethod.Post, "/amql/training/runs/p/pause");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.True(File.Exists(Path.Combine(Runs, "p", "PAUSE")));
        Assert.Contains(State(pausing!), new[] { "pausing", "paused" });
        await WaitFor("p", i => State(i) == "paused");

        // Resume (the fake writes no run.json, so the container is named); a stop then kills it.
        File.Delete(Path.Combine(Runs, "p", "args.txt"));
        File.Delete(Path.Combine(Runs, "p", "key.txt"));   // written after args.txt: there, args.txt is whole
        (status, _) = await Send(HttpMethod.Post, "/amql/training/runs/p/resume", """{ "container": "tiny", "arguments": ["--save-minutes", "5"] }""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.False(File.Exists(Path.Combine(Runs, "p", "PAUSE")));
        await WaitFor("p", i => State(i) == "running" && File.Exists(Path.Combine(Runs, "p", "key.txt")) && File.Exists(Path.Combine(Runs, "p", "args.txt")));
        Assert.StartsWith($"train {Path.Combine(Store, "tiny")} --out {Path.Combine(Runs, "p")} --resume --patch-only --save-minutes 5",
            File.ReadAllText(Path.Combine(Runs, "p", "args.txt")).Trim());
        (status, _) = await Send(HttpMethod.Delete, "/amql/training/runs/p");
        Assert.Equal(HttpStatusCode.Conflict, status);
        (status, var stopped) = await Send(HttpMethod.Post, "/amql/training/runs/p/stop");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("stopped", State(stopped!));
        (status, _) = await Send(HttpMethod.Post, "/amql/training/runs/p/stop");
        Assert.Equal(HttpStatusCode.Conflict, status);
    }

    [Fact]
    public async Task A_failing_cli_shows_failed_with_its_last_line()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        await Upload("f");
        File.WriteAllText(Path.Combine(Runs, "f", "FAIL"), "");
        await Send(HttpMethod.Post, "/amql/training/runs/f", """{ "container": "tiny" }""");
        var info = await WaitFor("f", i => State(i) == "failed");
        Assert.Equal(3, info["exitCode"]!.GetValue<int>());
        Assert.Equal("it went wrong", info["message"]!.GetValue<string>());
    }

    [Fact]
    public async Task Cluster_key_goes_by_the_environment_only()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        await Upload("tp");
        string body = """{ "container": "tiny", "tp": { "local": ["0","cpu"], "nodes": ["10.0.0.2:7000"], "capacities": [12, 8.5] } }""";
        var (status, refused) = await Send(HttpMethod.Post, "/amql/training/runs/tp", body);
        Assert.Equal(HttpStatusCode.Conflict, status);
        Assert.Equal("no_cluster_key", refused!["error"]!["code"]!.GetValue<string>());

        _registry.Keys.Set(new ClusterKey(ClusterKeyRing.DefaultName, "s3cret"));
        (status, var started) = await Send(HttpMethod.Post, "/amql/training/runs/tp", body);
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.DoesNotContain("s3cret", started!.ToJsonString());
        Assert.Equal(["local:0", "local:cpu", "10.0.0.2:7000"], started["nodes"]!.AsArray().Select(n => n!.GetValue<string>()));
        await WaitFor("tp", i => State(i) == "running");
        string dir = Path.Combine(Runs, "tp");
        string args = File.ReadAllText(Path.Combine(dir, "args.txt")).Trim();
        Assert.EndsWith("--tp-local 0,cpu --tp 10.0.0.2:7000 --tp-capacity 12,8.5", args);
        Assert.DoesNotContain("s3cret", args);
        Assert.Equal("key=s3cret", File.ReadAllText(Path.Combine(dir, "key.txt")).Trim());
        await Send(HttpMethod.Post, "/amql/training/runs/tp/stop");
    }

    [Fact]
    public async Task A_dp_block_becomes_the_data_parallel_options()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        await Upload("dp");
        string body = """
            { "container": "tiny", "dp": { "local": ["1","cpu"], "nodes": ["10.0.0.2:7000"], "capacities": [2, 1, 1, 0.5],
              "sync": "every:8", "outer": "nesterov", "outerLr": 0.5, "outerMomentum": 0.8, "wire": "bf16" } }
            """;
        var (status, refused) = await Send(HttpMethod.Post, "/amql/training/runs/dp", body);
        Assert.Equal(HttpStatusCode.Conflict, status);
        Assert.Equal("no_cluster_key", refused!["error"]!["code"]!.GetValue<string>());

        _registry.Keys.Set(new ClusterKey(ClusterKeyRing.DefaultName, "s3cret"));
        (status, var started) = await Send(HttpMethod.Post, "/amql/training/runs/dp", body);
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.DoesNotContain("s3cret", started!.ToJsonString());
        Assert.Equal(["local:1", "local:cpu", "10.0.0.2:7000"], started["nodes"]!.AsArray().Select(n => n!.GetValue<string>()));
        await WaitFor("dp", i => State(i) == "running");
        string dir = Path.Combine(Runs, "dp");
        string args = File.ReadAllText(Path.Combine(dir, "args.txt")).Trim();
        Assert.EndsWith("--dp-local 1,cpu --dp 10.0.0.2:7000 --dp-capacity 2,1,1,0.5 --dp-sync every:8 --dp-outer nesterov --dp-outer-lr 0.5 --dp-outer-momentum 0.8 --dp-wire bf16", args);
        Assert.DoesNotContain("s3cret", args);
        Assert.Equal("key=s3cret", File.ReadAllText(Path.Combine(dir, "key.txt")).Trim());
        await Send(HttpMethod.Post, "/amql/training/runs/dp/stop");
    }

    [Theory]
    [InlineData("""{ "local": ["1"] }, "tp": { "local": ["0"] }""", "dp")]
    [InlineData("""{ }""", "dp")]
    [InlineData("""{ "local": ["1 --bake"] }""", "dp.local")]
    [InlineData("""{ "nodes": ["nohost"] }""", "dp.nodes")]
    [InlineData("""{ "local": ["1"], "capacities": [1, -1] }""", "dp.capacities")]
    [InlineData("""{ "local": ["1"], "sync": "every:0" }""", "dp.sync")]
    [InlineData("""{ "local": ["1"], "sync": "every:2 --bake x" }""", "dp.sync")]
    [InlineData("""{ "local": ["1"], "outer": "adam" }""", "dp.outer")]
    [InlineData("""{ "local": ["1"], "outerLr": 0 }""", "dp.outerLr")]
    [InlineData("""{ "local": ["1"], "outerMomentum": 1 }""", "dp.outerMomentum")]
    [InlineData("""{ "local": ["1"], "wire": "f16" }""", "dp.wire")]
    public async Task A_dp_block_that_is_wrong_is_refused(string dp, string named)
    {
        await Upload("d");
        var (status, body) = await Send(HttpMethod.Post, "/amql/training/runs/d", $$"""{ "container": "tiny", "dp": {{dp}} }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal(named, body!["error"]!["param"]!.GetValue<string>());
    }

    [Theory]
    [InlineData("""["--data", "x.jsonl"]""", "--data")]
    [InlineData("""["--out", "elsewhere"]""", "--out")]
    [InlineData("""["--patch=p.safetensors"]""", "--patch")]
    [InlineData("""["--tp", "h:1"]""", "--tp")]
    [InlineData("""["--tp-key", "k"]""", "--tp-key")]
    [InlineData("""["stray"]""", "stray")]
    [InlineData("""["--rm"]""", "--rm")]
    public async Task Arguments_outside_the_allow_list_are_refused(string arguments, string named)
    {
        await Upload("a");
        var (status, body) = await Send(HttpMethod.Post, "/amql/training/runs/a", $$"""{ "container": "tiny", "arguments": {{arguments}} }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("invalid_argument", body!["error"]!["code"]!.GetValue<string>());
        Assert.Contains(named, body["error"]!["message"]!.GetValue<string>());
        Assert.False(File.Exists(Path.Combine(Runs, "a", "args.txt")));
    }

    [Theory]
    [InlineData("..")]
    [InlineData("a..b")]
    [InlineData("has space")]
    [InlineData("x%2F..%2Fy")]
    [InlineData("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")]
    public async Task Run_names_are_checked(string name)
    {
        using var response = await _http.PutAsync($"/amql/training/runs/{name}/data/data", new StringContent("x"));
        Assert.True(response.StatusCode is HttpStatusCode.BadRequest or HttpStatusCode.NotFound, response.StatusCode.ToString());
        Assert.False(Directory.Exists(Path.Combine(_dir.Path, "y")));
        Assert.Empty(Directory.Exists(Runs) ? Directory.GetDirectories(Runs) : []);
    }

    [Fact]
    public async Task Containers_come_from_the_store_by_name_only()
    {
        await Upload("c");
        var (status, body) = await Send(HttpMethod.Post, "/amql/training/runs/c", """{ "container": "..\\tiny" }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        (status, body) = await Send(HttpMethod.Post, "/amql/training/runs/c", """{ "container": "missing" }""");
        Assert.Equal(HttpStatusCode.NotFound, status);
        Assert.Equal("container_not_found", body!["error"]!["code"]!.GetValue<string>());
    }

    [Fact]
    public async Task Without_train_runs_every_route_answers_501()
    {
        await using var app = ServerApp.Build(_registry, new ServerSettings { ModelStore = Store });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        using var http = new HttpClient { BaseAddress = new Uri(url) };
        var list = JsonNode.Parse(await http.GetStringAsync("/amql/training"))!;
        Assert.False(list["enabled"]!.GetValue<bool>());
        using var response = await http.GetAsync("/amql/training/runs/x");
        Assert.Equal(HttpStatusCode.NotImplemented, response.StatusCode);
        Assert.Contains("no_training", await response.Content.ReadAsStringAsync());
        await app.StopAsync();
    }

    [Fact]
    public async Task The_api_key_is_needed()
    {
        using var http = new HttpClient { BaseAddress = _http.BaseAddress };
        using var response = await http.GetAsync("/amql/training");
        Assert.Equal(HttpStatusCode.Unauthorized, response.StatusCode);
    }
}
