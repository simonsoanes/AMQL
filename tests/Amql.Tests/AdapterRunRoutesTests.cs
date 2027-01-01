using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Entail;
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
/// Adapter build runs (<c>/amql/adapter-runs</c>, docs/server.md): over a model served on the CPU from
/// fixtures/qwen-lm-tiny, with the real <c>amql-cli adapter-run</c> (the one built beside the tests, through
/// <c>AMQL_CLI</c>) for what a run produces, and the training tests' kind of fake CLI (a .cmd that waits for a GO
/// file) for the one-run-at-a-time rule, stop and delete. No GPU.
/// </summary>
[Collection("AMQL_CLI")]
public sealed class AdapterRunRoutesTests : IAsyncLifetime
{
    private const string Fake = """
        @echo off
        >args.txt echo %*
        echo fake run starting
        :wait
        if exist ..\GO goto done
        ping -n 2 127.0.0.1 >nul
        goto wait
        :done
        echo fake run done
        exit /b 0
        """;

    // Says "b" once a newline has been read (every chat reply), and "c" likewise: the second is overruled.
    private const string SayB = "program say_b\nstate x\ntoken \"\\n\" means x = 1\nemit \"b\" when x\n";
    private const string SayC = "program say_c\nstate x\ntoken \"\\n\" means x = 1\nemit \"c\" when x\n";

    private readonly TempDir _dir = new();
    private WebApplication _app = null!;
    private ModelRegistry _registry = null!;
    private HttpClient _http = null!;
    private string? _cliBefore;

    private string Runs => Path.Combine(_dir.Path, "runs");
    private string Store => Path.Combine(_dir.Path, "store");
    private string Container => Path.Combine(Store, "base");
    private string RunDir(string name) => Path.Combine(Runs, AdapterRunRoutes.Folder, name);

    public async Task InitializeAsync()
    {
        _cliBefore = Environment.GetEnvironmentVariable("AMQL_CLI");
        UseRealCli();
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), Container, "qwen-lm-tiny");
        _registry = new ModelRegistry(new LocalModelLoader(warm: false));
        _app = ServerApp.Build(_registry, new ServerSettings(ApiKey: "k", DefaultMaxTokens: 8) { ModelStore = Store, TrainRuns = Runs });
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

    private static void UseRealCli()
    {
        string cli = Path.Combine(AppContext.BaseDirectory, "amql-cli.dll");
        Assert.True(File.Exists(cli), $"{cli} is not built beside the tests");
        Environment.SetEnvironmentVariable("AMQL_CLI", cli);
    }

    private void UseFakeCli()
    {
        string cli = Path.Combine(_dir.Path, "fake-cli.cmd");
        File.WriteAllText(cli, Fake.Replace("\n", "\r\n"));
        Environment.SetEnvironmentVariable("AMQL_CLI", cli);
    }

    private string Adapter(string name, string program)
    {
        string dir = Path.Combine(_dir.Path, "src", name);
        EntailSparseAdapter.Write(program, Container, dir);
        return dir;
    }

    private async Task ServeModel(JsonArray? adapters = null, JsonArray? loras = null)
    {
        var body = new JsonObject { ["path"] = Container, ["adapters"] = adapters ?? new JsonArray(), ["load"] = true };
        if (loras is not null)
        {
            body["loras"] = loras;
        }
        using var put = await _http.PutAsync("/v1/models/m", new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json"));
        Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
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

    private async Task Input(string run, string file, string text)
    {
        using var put = await _http.PutAsync($"/amql/adapter-runs/{run}/input/{file}", new StringContent(text));
        string body = await put.Content.ReadAsStringAsync();
        Assert.True(put.StatusCode == HttpStatusCode.OK, body);
        Assert.Equal(Encoding.UTF8.GetByteCount(text), (long)JsonNode.Parse(body)!["bytes"]!);
    }

    private async Task<JsonNode> WaitFor(string run, Func<JsonNode, bool> done, int seconds = 120)
    {
        for (int i = 0; i < seconds * 10; i++)
        {
            var (_, info) = await Send(HttpMethod.Get, $"/amql/adapter-runs/{run}");
            if (done(info!))
            {
                return info!;
            }
            await Task.Delay(100);
        }
        throw new TimeoutException($"run {run} did not get there");
    }

    private static string State(JsonNode info) => (string)info["state"]!;

    private JsonObject Report(string run) => JsonNode.Parse(File.ReadAllText(Path.Combine(RunDir(run), "report.json")))!.AsObject();

    private static string Cases => string.Join("\n",
        new JsonObject { ["id"] = "one", ["prompt"] = "hello", ["expect"] = "b", ["must_fire"] = false }.ToJsonString(),
        new JsonObject
        {
            ["id"] = "two", ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = "a cat sat" }), ["expect"] = "z",
        }.ToJsonString()) + "\n";

    [Fact]
    public async Task An_Entail_Run_With_A_Compile_Error_Reports_It()
    {
        await ServeModel();
        await Input("bad", "program.entail.txt", "program bad\nstate x\nemit \"b\" when nothing_declared\n");
        var (status, started) = await Send(HttpMethod.Post, "/amql/adapter-runs/bad", """{ "kind": "entail", "over": "m", "program": "program.entail.txt" }""");
        Assert.True(status == HttpStatusCode.Created, started?.ToJsonString());
        Assert.Equal("entail", (string?)started!["kind"]);
        Assert.Matches("^amql-[0-9a-f]{24}$", (string?)started["over_fingerprint"]);
        var info = await WaitFor("bad", i => State(i) is not ("running" or "new"));
        Assert.Equal("failed", State(info));
        var report = Report("bad");
        Assert.False((bool)report["compiled"]!);
        string message = (string)report["error"]!["message"]!;
        Assert.Contains("nothing_declared", message);
        Assert.Equal(3, (int?)report["error"]!["line"]);
        Assert.Equal(message, (string?)info["message"]);
        Assert.False(File.Exists(Path.Combine(RunDir("bad"), "adapter.zip")));
    }

    [Fact]
    public async Task An_Entail_Run_Beside_Two_Served_Adapters_Shows_Their_Effect_And_Its_Zip_Is_Accepted_Unchanged()
    {
        string a = Adapter("A", SayB), b = Adapter("B", SayC);
        await ServeModel(new JsonArray(a, b));
        var (_, listed) = await Send(HttpMethod.Get, "/v1/models/m/adapters");
        string fingerprint = (string)listed!["fingerprint"]!;

        // A program that speaks only after "zzz", which no reply holds.
        await Input("good", "program.entail.txt", "program quiet\nconst LIMIT = 1\nstate y\ntoken \"zzz\" means y = 1\nemit \"q\" when y\n");
        await Input("good", "cases.jsonl", Cases);
        await Input("good", "silence.txt", "Some plain prose, with nothing in it for the program.\nAnd a second line.");
        var (status, started) = await Send(HttpMethod.Post, "/amql/adapter-runs/good",
            """{ "kind": "entail", "over": "m", "program": "program.entail.txt", "constants": {"LIMIT": 2}, "cases": "cases.jsonl", "silence": "silence.txt", "chat": true, "think": false, "max_tokens": 6 }""");
        Assert.True(status == HttpStatusCode.Created, started?.ToJsonString());
        Assert.Equal(fingerprint, (string?)started!["over_fingerprint"]);
        var info = await WaitFor("good", i => State(i) is not ("running" or "new"));
        Assert.True(State(info) == "finished", info.ToJsonString());
        Assert.Equal(2, (int?)info["step"]);
        Assert.Equal(2, (int?)info["total_steps"]);
        Assert.NotNull(info["finished"]);

        var report = Report("good");
        Assert.True((bool)report["compiled"]!);
        Assert.Equal(2, (int)report["of"]!);
        var cases = report["cases"]!.AsArray();
        // The served adapters' effect: every reply is "b", said by A, with B overruled (a conflict).
        foreach (var c in cases)
        {
            Assert.StartsWith("b", (string)c!["output"]!);
            Assert.True((bool)c["conflict"]!);
            Assert.False((bool)c["fired"]!);
            var said = c["provenance"]!.AsArray().First(p => (string)p!["source"]! == "said")!;
            Assert.StartsWith("A,B", (string)said["by"]!);
        }
        Assert.True((bool)cases[0]!["right"]!);
        Assert.False((bool)cases[1]!["right"]!);
        Assert.Equal(1, (int)report["right"]!);
        Assert.Equal(0, (int)report["fired_when_silent_expected"]!);
        Assert.Equal(2, (int)report["conflicts"]!);
        Assert.True((int)report["silence"]!["positions"]! > 5);
        Assert.Equal(0, (int)report["silence"]!["spoke"]!);
        Assert.Equal(0, (int)report["silence"]!["narrowed"]!);
        Assert.True((double)report["ms_per_token"]! > 0);

        // The results, and the zip taken as it is by PUT …/adapters/{name}: the same files, so the same hash.
        var (_, files) = await Send(HttpMethod.Get, "/amql/adapter-runs/good/files");
        var paths = files!.AsArray().Select(f => (string)f!["path"]!).ToList();
        Assert.Contains("adapter.zip", paths);
        Assert.Contains("report.json", paths);
        Assert.Contains("run.log.jsonl", paths);
        byte[] zip = await _http.GetByteArrayAsync("/amql/adapter-runs/good/files/adapter.zip");
        string expected = AdapterFiles.Sha256Of(Path.Combine(RunDir("good"), "adapter"))!;
        using (var body = new ByteArrayContent(zip))
        {
            body.Headers.ContentType = new MediaTypeHeaderValue("application/zip");
            using var put = await _http.PutAsync("/v1/models/m/adapters/quiet", body);
            string text = await put.Content.ReadAsStringAsync();
            if (put.StatusCode == HttpStatusCode.Conflict && text.Contains("adapters_fixed"))
            {
                // On the CPU a model's Entail set is fixed at load (requests run one at a time): the zip, unpacked as
                // that route unpacks it, is given to the model at load instead.
                string unpacked = Path.Combine(_dir.Path, "uploaded", "quiet");
                System.IO.Compression.ZipFile.ExtractToDirectory(new MemoryStream(zip), unpacked);
                await ServeModel(new JsonArray(a, b, unpacked));
            }
            else
            {
                Assert.True(put.StatusCode == HttpStatusCode.Created, text);
            }
        }
        (_, listed) = await Send(HttpMethod.Get, "/v1/models/m/adapters");
        var entry = listed!["entail"]!.AsArray().Single(e => (string)e!["name"]! == "quiet")!;
        Assert.Equal(expected, (string?)entry["sha256"]);
        Assert.NotEqual(fingerprint, (string?)listed["fingerprint"]);

        // The log, and a second start over its own results refused.
        using (var log = await _http.GetAsync("/amql/adapter-runs/good/log"))
        {
            Assert.Contains("\"kind\":\"case\"", await log.Content.ReadAsStringAsync());
        }
        (status, var again) = await Send(HttpMethod.Post, "/amql/adapter-runs/good", """{ "kind": "entail", "over": "m", "program": "program.entail.txt" }""");
        Assert.Equal(HttpStatusCode.Conflict, status);
        Assert.Equal("run_exists", (string?)again!["error"]!["code"]);
    }

    [Fact]
    public void A_Run_Is_Refused_When_What_Its_Child_Holds_Exceeds_The_Budget_Even_Over_A_Quantised_Container()
    {
        // The child runs on the CPU, where a quantised container is widened like any other: no kind is exempt.
        string quantised = Path.Combine(_dir.Path, "quantised");
        foreach (var file in Directory.GetFiles(Container, "*", SearchOption.AllDirectories))
        {
            string to = Path.Combine(quantised, Path.GetRelativePath(Container, file));
            Directory.CreateDirectory(Path.GetDirectoryName(to)!);
            File.Copy(file, to);
        }
        string indexPath = Path.Combine(quantised, "index.json");
        var index = JsonNode.Parse(File.ReadAllText(indexPath))!.AsObject();
        index["quantisation"] = new JsonObject { ["format"] = "nvfp4", ["objects"] = new JsonArray() };
        File.WriteAllText(indexPath, index.ToJsonString());

        long need;
        using (var c = Vindex3Container.Open(quantised))
        {
            need = c.WidenedF32Bytes();
        }
        var refused = Assert.Throws<ApiException>(() => AdapterRunRoutes.CheckMemory(quantised, "entail", need - 1));
        Assert.Equal(507, refused.Status);
        Assert.Equal("insufficient_memory", refused.Code);
        AdapterRunRoutes.CheckMemory(quantised, "entail", need);

        // An Entail run with no cases compiles from the tokenizer alone, so it is not checked at all: a model of any size.
        Assert.False(AdapterRunRoutes.ReadsWeights("entail", cases: false));
        Assert.True(AdapterRunRoutes.ReadsWeights("entail", cases: true));
        Assert.True(AdapterRunRoutes.ReadsWeights("lora", cases: false));

        // A LoRA run holds the weights in f32 when that fits, else as stored (lean, its RAM target): refused only when
        // neither fits. Its examples' prefixes are the child's to check, before it reads a weight.
        AdapterRunRoutes.CheckMemory(quantised, "lora", Math.Max(need, ComputeBudget.LeanRamBytes));
        AdapterRunRoutes.CheckMemory(quantised, "lora", ComputeBudget.LeanRamBytes);
        refused = Assert.Throws<ApiException>(() => AdapterRunRoutes.CheckMemory(quantised, "lora", Math.Min(need, ComputeBudget.LeanRamBytes) - 1));
        Assert.Equal(507, refused.Status);
        Assert.Contains("LoRA training would hold the weights in f32", refused.Message);
    }

    /// <summary>A data line that ends with the assistant's reply, calls and all, with the tools it was offered: the
    /// prompt is the conversation before the reply as a request renders it, and the completion is the reply in the
    /// model's own call syntax (swe-bench improve trains on such lines).</summary>
    [Fact]
    public async Task A_Lora_Line_Ending_With_A_Reply_Is_Cut_Into_Prompt_And_Completion_In_The_Models_Own_Syntax()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        await ServeModel();
        UseFakeCli();
        var tools = new JsonArray(JsonNode.Parse("""
            {"type":"function","function":{"name":"read_file","description":"Reads a file.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}
            """));
        var messages = new JsonArray(
            new JsonObject { ["role"] = "system", ["content"] = "You fix code." },
            new JsonObject { ["role"] = "user", ["content"] = "Fix the bug." },
            new JsonObject
            {
                ["role"] = "assistant", ["content"] = "",
                ["tool_calls"] = new JsonArray(new JsonObject
                {
                    ["id"] = "c1", ["type"] = "function",
                    ["function"] = new JsonObject { ["name"] = "read_file", ["arguments"] = """{"path":"src/A.cs"}""" },
                }),
            });
        await Input("r1", "data.jsonl", new JsonObject { ["id"] = "x", ["messages"] = messages, ["tools"] = tools }.ToJsonString() + "\n");
        var (status, started) = await Send(HttpMethod.Post, "/amql/adapter-runs/r1", """{ "kind": "lora", "over": "m", "data": "data.jsonl" }""");
        var template = _registry.Find("m")!.Host!.Generator!.Template;
        var list = messages.Select((m, i) => ServerApp.ChatMessageFrom(System.Text.Json.JsonDocument.Parse(m!.ToJsonString()).RootElement, $"m{i}")).ToList();
        var toolList = tools.Select(t => System.Text.Json.JsonDocument.Parse(t!.ToJsonString()).RootElement).ToList();
        if (!template.Dialect.WritesCalls)
        {
            // A template that cannot write calls: refused with the reason, before anything runs.
            Assert.Equal(HttpStatusCode.BadRequest, status);
            Assert.Contains("tool calls", (string?)started!["error"]!["message"]);
            return;
        }
        Assert.True(status == HttpStatusCode.Created, started?.ToJsonString());
        var spec = JsonNode.Parse(File.ReadAllText(Path.Combine(RunDir("r1"), "spec.json")))!;
        var line = JsonNode.Parse(File.ReadAllLines((string)spec["data"]!)[0])!;
        string prompt = template.Apply(list[..^1], false, toolList);
        Assert.Equal(prompt, (string)line["prompt"]!);
        string completion = (string)line["completion"]!;
        Assert.Equal(template.Render(list, false, toolList, generation: false), prompt + completion);
        Assert.Contains("read_file", completion);
        Assert.Contains("src/A.cs", completion);
        await Send(HttpMethod.Post, "/amql/adapter-runs/r1/stop");
    }

    [Fact]
    public async Task A_Lora_Run_Trains_Over_The_Models_Loras_From_Chat_Data_And_Reports_The_Anchors()
    {
        List<(string, string, long, long)> targets;
        using (var c = Vindex3Container.Open(Container))
        using (var store = c.CreateOperandStore())
        {
            targets = store.ObjectIds.SelectMany(o => store.TensorNames(o).Select(t => (Object: o, Tensor: t)))
                .Where(x => x.Tensor.EndsWith("down_proj.weight", StringComparison.Ordinal))
                .Select(x => (x.Object, x.Tensor, store.TensorInfo(x.Object, x.Tensor).Shape[0], store.TensorInfo(x.Object, x.Tensor).Shape[1])).ToList();
        }
        string lora = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", "facts"), targets, 1.0, 3);
        await ServeModel(loras: new JsonArray(new JsonObject { ["path"] = lora, ["weight"] = 0.5 }));

        string Line(string id, string user, string completion) => new JsonObject
        {
            ["id"] = id, ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = user }), ["completion"] = completion,
        }.ToJsonString();
        await Input("l1", "train.jsonl", Line("t1", "capital of x?", " y") + "\n" + Line("t2", "capital of p?", " q") + "\n");
        await Input("l1", "anchors.jsonl", new JsonObject { ["id"] = "a1", ["prompt"] = "hello there" }.ToJsonString() + "\n");
        const string Body = """{ "kind": "lora", "over": "m", "data": "train.jsonl", "anchors": "anchors.jsonl", "arguments": ["--steps", "2", "--rank", "2", "--anchor-tokens", "3", "--no-decode"] }""";

        // A LoRA served at a weight other than 1 cannot be trained over.
        var (status, refused) = await Send(HttpMethod.Post, "/amql/adapter-runs/l1", Body);
        Assert.Equal(HttpStatusCode.Conflict, status);
        Assert.Equal("over_unsupported", (string?)refused!["error"]!["code"]);

        await ServeModel(loras: new JsonArray(new JsonObject { ["path"] = lora }));
        (status, var started) = await Send(HttpMethod.Post, "/amql/adapter-runs/l1", Body);
        Assert.True(status == HttpStatusCode.Created, started?.ToJsonString());
        var info = await WaitFor("l1", i => State(i) is not ("running" or "new"), seconds: 300);
        Assert.True(State(info) == "finished", info.ToJsonString());
        Assert.Equal(2, (int?)info["total_steps"]);

        // The data was rendered with the model's own template, as the server renders a chat request.
        var spec = JsonNode.Parse(File.ReadAllText(Path.Combine(RunDir("l1"), "spec.json")))!;
        string rendered = File.ReadAllLines((string)spec["data"]!)[0];
        var host = _registry.Find("m")!.Host!;
        Assert.Equal(host.Generator!.Template.Apply([new Amql.Cli.ChatMessage("user", "capital of x?")], false), (string)JsonNode.Parse(rendered)!["prompt"]!);
        Assert.Equal(lora, (string?)spec["loras"]![0]!["path"]);

        var report = Report("l1");
        Assert.Equal(2, (int)report["steps"]!);
        Assert.Equal("facts", (string?)report["over"]![0]!["name"]);
        Assert.Equal(1, (int)report["anchors"]!["of"]!);
        Assert.Equal(1, (int)report["anchors"]!["measured"]!);
        Assert.NotNull(report["anchors"]!["drifted"]);
        Assert.Equal(2, report["train"]!.AsArray().Count(t => !((string)t!["id"]!).StartsWith("anchor:")));
        // The zip holds the LoRA's two files, nothing else.
        using var zip = System.IO.Compression.ZipFile.OpenRead(Path.Combine(RunDir("l1"), "adapter.zip"));
        Assert.Equal([LoraAdapter.ConfigFile, LoraAdapter.TensorsFile], zip.Entries.Select(e => e.FullName).Order());
    }

    [Fact]
    public async Task A_Hot_Run_Is_Refused_Where_The_Model_Has_No_Engine_And_For_An_Entail_Program()
    {
        await ServeModel();
        await Input("h", "train.jsonl", """{"prompt":"a","completion":" b"}""");
        var (status, body) = await Send(HttpMethod.Post, "/amql/adapter-runs/h", """{ "kind": "lora", "hot": true, "over": "m", "data": "train.jsonl" }""");
        Assert.Equal(HttpStatusCode.Conflict, status);
        Assert.Equal("hot_training_refused", (string?)body!["error"]!["code"]);
        (status, body) = await Send(HttpMethod.Post, "/amql/adapter-runs/h", """{ "kind": "entail", "hot": true, "over": "m", "program": "train.jsonl" }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        (status, body) = await Send(HttpMethod.Post, "/amql/adapter-runs/h", """{ "kind": "lora", "over": "m", "data": "train.jsonl", "arguments": ["--optimizer", "sven"] }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains("rowan or adam", (string?)body!["error"]!["message"]);
        // Neither has run: the same folder can be started again.
        var (_, info) = await Send(HttpMethod.Get, "/amql/adapter-runs/h");
        Assert.Equal("new", State(info!));
        var (_, listed) = await Send(HttpMethod.Get, "/v1/models/m/adapters");
        Assert.False((bool)listed!["hot_training"]!["available"]!);
        Assert.NotNull((string?)listed["hot_training"]!["reason"]);
    }

    [Fact]
    public async Task Refusals_Auth_And_Invalid_Arguments()
    {
        await ServeModel();
        await Input("r", "train.jsonl", "{\"prompt\":\"a\",\"completion\":\"b\"}\n");
        async Task<(HttpStatusCode, string?)> Start(string body)
        {
            var (status, o) = await Send(HttpMethod.Post, "/amql/adapter-runs/r", body);
            return (status, (string?)o?["error"]?["code"]);
        }
        Assert.Equal((HttpStatusCode.BadRequest, "invalid_argument"), await Start("""{ "kind": "lora", "over": "m", "data": "train.jsonl", "arguments": ["--out", "x"] }"""));
        Assert.Equal((HttpStatusCode.BadRequest, "invalid_argument"), await Start("""{ "kind": "lora", "over": "m", "data": "train.jsonl", "arguments": ["--over", "x"] }"""));
        Assert.Equal((HttpStatusCode.BadRequest, "invalid_argument"), await Start("""{ "kind": "lora", "over": "m", "data": "train.jsonl", "arguments": ["--steps"] }"""));
        Assert.Equal((HttpStatusCode.BadRequest, "invalid_argument"), await Start("""{ "kind": "graft", "over": "m" }"""));
        Assert.Equal((HttpStatusCode.BadRequest, "invalid_argument"), await Start("""{ "kind": "lora", "over": "m", "data": "missing.jsonl" }"""));
        Assert.Equal((HttpStatusCode.BadRequest, "invalid_argument"), await Start("""{ "kind": "entail", "over": "m" }"""));
        Assert.Equal(HttpStatusCode.NotFound, (await Start("""{ "kind": "entail", "over": "nobody", "program": "train.jsonl" }""")).Item1);
        Assert.Equal(HttpStatusCode.NotFound, (await Send(HttpMethod.Get, "/amql/adapter-runs/none")).Status);
        Assert.Equal(HttpStatusCode.BadRequest, (await Send(HttpMethod.Get, "/amql/adapter-runs/a..b")).Status);
        using (var bad = await _http.PutAsync("/amql/adapter-runs/r/input/..x", new StringContent("x")))
        {
            Assert.Equal(HttpStatusCode.BadRequest, bad.StatusCode);
        }
        Assert.False(File.Exists(Path.Combine(RunDir("r"), "spec.json")));

        // Without the key: refused, as every management route is.
        using var anonymous = new HttpClient { BaseAddress = _http.BaseAddress };
        using (var r = await anonymous.GetAsync("/amql/adapter-runs/r"))
        {
            Assert.Equal(HttpStatusCode.Unauthorized, r.StatusCode);
        }
        using (var r = await anonymous.PutAsync("/amql/adapter-runs/r/input/x.txt", new StringContent("x")))
        {
            Assert.Equal(HttpStatusCode.Unauthorized, r.StatusCode);
        }
    }

    [Fact]
    public async Task One_Run_At_A_Time_Across_Both_Kinds_And_Stop_And_Delete()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        await ServeModel();
        UseFakeCli();
        await Input("e1", "program.entail.txt", SayB);
        var (status, _) = await Send(HttpMethod.Post, "/amql/adapter-runs/e1", """{ "kind": "entail", "over": "m", "program": "program.entail.txt" }""");
        Assert.Equal(HttpStatusCode.Created, status);
        await WaitFor("e1", i => File.Exists(Path.Combine(RunDir("e1"), "args.txt")));
        Assert.Equal($"--cpu adapter-run {RunDir("e1")}", File.ReadAllText(Path.Combine(RunDir("e1"), "args.txt")).Trim());

        // A second adapter run, and a training run, while it goes: refused.
        await Input("e2", "program.entail.txt", SayB);
        var (busy, o) = await Send(HttpMethod.Post, "/amql/adapter-runs/e2", """{ "kind": "entail", "over": "m", "program": "program.entail.txt" }""");
        Assert.Equal(HttpStatusCode.Conflict, busy);
        Assert.Equal("training_busy", (string?)o!["error"]!["code"]);
        Assert.False(File.Exists(Path.Combine(RunDir("e2"), "spec.json")));   // a refused start leaves the run as it was
        using (var put = await _http.PutAsync("/amql/training/runs/t1/data/data", new StringContent("{\"text\":\"hi\"}\n")))
        {
            Assert.Equal(HttpStatusCode.OK, put.StatusCode);
        }
        (busy, o) = await Send(HttpMethod.Post, "/amql/training/runs/t1", """{ "container": "base" }""");
        Assert.Equal(HttpStatusCode.Conflict, busy);
        Assert.Equal("training_busy", (string?)o!["error"]!["code"]);
        // The adapter runs' folder is not a training run.
        var (_, training) = await Send(HttpMethod.Get, "/amql/training");
        Assert.DoesNotContain(training!["runs"]!.AsArray(), r => (string)r!["name"]! == AdapterRunRoutes.Folder);

        // Deleting a run that goes is refused; stopped, it reads so, and then it can go.
        Assert.Equal(HttpStatusCode.Conflict, (await Send(HttpMethod.Delete, "/amql/adapter-runs/e1")).Status);
        var (stopped, info) = await Send(HttpMethod.Post, "/amql/adapter-runs/e1/stop");
        Assert.Equal(HttpStatusCode.OK, stopped);
        Assert.Equal("stopped", State(info!));
        Assert.Equal(HttpStatusCode.Conflict, (await Send(HttpMethod.Post, "/amql/adapter-runs/e1/stop")).Status);
        var (_, output) = await Send(HttpMethod.Get, "/amql/adapter-runs/e1/output?from=0");
        Assert.Contains("fake run starting", output!["lines"]!.AsArray().Select(l => (string)l!));

        // With the first stopped, a training run may start; then an adapter run is refused while it goes.
        (status, _) = await Send(HttpMethod.Post, "/amql/training/runs/t1", """{ "container": "base" }""");
        Assert.Equal(HttpStatusCode.OK, status);
        (busy, _) = await Send(HttpMethod.Post, "/amql/adapter-runs/e2", """{ "kind": "entail", "over": "m", "program": "program.entail.txt" }""");
        Assert.Equal(HttpStatusCode.Conflict, busy);
        File.WriteAllText(Path.Combine(Runs, "GO"), "");
        for (int i = 0; i < 300 && (string?)(await Send(HttpMethod.Get, "/amql/training/runs/t1")).Body!["state"] is "starting" or "running"; i++)
        {
            await Task.Delay(100);
        }

        (status, var deleted) = await Send(HttpMethod.Delete, "/amql/adapter-runs/e1");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.True((bool)deleted!["deleted"]!);
        Assert.False(Directory.Exists(RunDir("e1")));
        Assert.Equal(HttpStatusCode.NotFound, (await Send(HttpMethod.Get, "/amql/adapter-runs/e1")).Status);
    }

    /// <summary>A self-train candidate's lora-train arguments take Rowan (the default since 2027-01-01) unless the client
    /// passes its own optimiser.</summary>
    [Fact]
    public void A_Self_Train_Candidate_Trains_With_Rowan_Unless_Told()
    {
        var method = typeof(AdapterRunRoutes).GetMethod("SelfTrainArguments",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!;
        List<string> Arguments(params string[] given) =>
            ((JsonArray)method.Invoke(null, [new JsonArray(given.Select(g => (JsonNode?)g).ToArray()), 3])!).Select(a => (string)a!).ToList();
        string OptimizerOf(List<string> a) => a[a.IndexOf("--optimizer") + 1];
        Assert.Equal("rowan", OptimizerOf(Arguments()));
        var adam = Arguments("--optimizer", "adam");
        Assert.Equal("adam", OptimizerOf(adam));
        Assert.Single(adam, a => a == "--optimizer");
    }
}
