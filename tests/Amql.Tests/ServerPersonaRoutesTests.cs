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
/// A persona on a server (docs/persona-vectors.md, section 5; docs/remote-training.md): a training run's spec sent with
/// its data and passed as <c>--persona</c>, the persona options on the allow-list, and <c>/amql/persona-runs</c> for the
/// Persona page's Profile, Measure, Bake and Flag. Against an in-process server whose amql-cli is a fake batch file
/// that writes its arguments and the judge key it was given; Windows only; no model, no GPU.
/// </summary>
[Collection("AMQL_CLI")]
public sealed class ServerPersonaRoutesTests : IAsyncLifetime
{
    private const string Fake = """
        @echo off
        >args.txt echo %*
        >key.txt echo key=%AMQL_JUDGE_API_KEY%
        if not "%1"=="persona" goto train
        if "%2"=="measure" echo {"kind":"amql-persona-measure-v1","rows":[]}> result\measure.json
        if "%2"=="profile" echo {"model":{"name":"tiny"}}> result\tiny.persona-profile.json
        echo fake persona %2 done
        if not exist FAIL goto one
        echo error: the first thing that went wrong
        echo error: the spec reaches outside --confine
        echo run 'amql-cli help' for usage
        exit /b 2
        :one
        if "%2"=="bake" if exist ONE exit /b 1
        exit /b 0
        :train
        echo {"kind":"start","step":0,"steps":1}>> train.log.jsonl
        :wait
        if exist GO goto done
        ping -n 2 127.0.0.1 >nul
        goto wait
        :done
        echo {"kind":"finished","step":1}>> train.log.jsonl
        exit /b 0
        """;

    private readonly string _root = Path.Combine(Path.GetTempPath(), "amql-persona-server-" + Guid.NewGuid().ToString("N")[..8]);
    private WebApplication _app = null!;
    private ModelRegistry _registry = null!;
    private HttpClient _http = null!;
    private string? _cliBefore;

    private string Runs => Path.Combine(_root, "runs");
    private string Store => Path.Combine(_root, "store");

    public async Task InitializeAsync()
    {
        Directory.CreateDirectory(_root);
        string cli = Path.Combine(_root, "fake-cli.cmd");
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
        await _app.StopAsync();
        await _app.DisposeAsync();
        await _registry.DisposeAsync();
        Environment.SetEnvironmentVariable("AMQL_CLI", _cliBefore);
        try
        {
            Directory.Delete(_root, recursive: true);
        }
        catch (IOException)
        {
        }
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

    private async Task<HttpStatusCode> Put(string path, string text = "{}")
    {
        using var response = await _http.PutAsync(path, new StringContent(text));
        return response.StatusCode;
    }

    private async Task<JsonNode> WaitFor(string path, Func<JsonNode, bool> done)
    {
        for (int i = 0; i < 300; i++)
        {
            var (_, info) = await Send(HttpMethod.Get, path);
            if (done(info!))
            {
                return info!;
            }
            await Task.Delay(100);
        }
        throw new TimeoutException($"{path} did not get there");
    }

    private static string Code(JsonNode? body) => body!["error"]!["code"]!.GetValue<string>();

    /// <summary>A spec the rules take (the two built-ins), as text.</summary>
    private static string Spec(Action<JsonObject>? change = null)
    {
        var o = JsonNode.Parse(PersonaSpecTests.Minimal)!.AsObject();
        change?.Invoke(o);
        return o.ToJsonString();
    }

    private static void AddTrait(JsonObject spec, string name, JsonObject source) =>
        spec["traits"]!.AsArray().Add(new JsonObject
        {
            ["name"] = name, ["sense"] = "style", ["target"] = 0, ["accept"] = new JsonObject { ["min"] = -0.3, ["max"] = 0.3 },
            ["source"] = source,
        });

    // ── a training run's persona ────────────────────────────────────────────

    [Fact]
    public async Task Persona_training_is_refused_while_the_trainer_does_not_take_it()
    {
        // The switch for an older CLI that would ignore --persona: on by default, off here.
        Assert.True(TrainingRoutes.TrainerTakesPersona);
        TrainingRoutes.TrainerTakesPersona = false;
        try
        {
            await Refused();
        }
        finally
        {
            TrainingRoutes.TrainerTakesPersona = true;
        }
    }

    private async Task Refused()
    {
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/p/data/data", "{\"text\":\"hi\"}\n"));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/p/persona/a.persona.json", Spec()));
        foreach (string body in new[]
        {
            """{ "container": "tiny", "persona": true }""",
            """{ "container": "tiny", "arguments": ["--persona-mode", "pin"] }""",
            """{ "container": "tiny", "arguments": ["--persona-share", "0.2"] }""",
        })
        {
            var (status, answer) = await Send(HttpMethod.Post, "/amql/training/runs/p", body);
            Assert.Equal(HttpStatusCode.BadRequest, status);
            Assert.Equal("persona_not_supported", Code(answer));
            Assert.Contains("--persona", answer!["error"]!["message"]!.GetValue<string>());
        }
        Assert.False(File.Exists(Path.Combine(Runs, "p", "args.txt")));
    }

    [Fact]
    public async Task A_training_run_gets_the_spec_it_was_sent_as_its_persona_once_the_trainer_takes_it()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/p/data/data", "{\"text\":\"hi\"}\n"));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/p/persona/a.persona.json", Spec()));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/p/persona/a.persona/artefacts/curt.json"));
        var (status, _) = await Send(HttpMethod.Post, "/amql/training/runs/p",
            """{ "container": "tiny", "persona": true, "arguments": ["--steps", "1", "--persona-mode", "pin", "--persona-share", "0.2", "--persona-gate"] }""");
        Assert.Equal(HttpStatusCode.OK, status);
        await WaitFor("/amql/training/runs/p", i => i["state"]!.GetValue<string>() == "running");
        string args = File.ReadAllText(Path.Combine(Runs, "p", "args.txt")).Trim();
        string spec = Path.Combine(Runs, "p", "input", "persona", "a.persona.json");
        Assert.Contains("--persona " + spec, args);
        Assert.Contains("--persona-mode pin --persona-share 0.2 --persona-gate", args);
        // Confined to the run: nothing the spec names may reach outside it (train --confine).
        Assert.Contains("--confine " + Path.Combine(Runs, "p"), args);
        // Its files cannot change while it goes.
        Assert.Equal(HttpStatusCode.Conflict, await Put("/amql/training/runs/p/persona/a.persona.json"));
        await Send(HttpMethod.Post, "/amql/training/runs/p/stop");
    }

    /// <summary>Studio's side of the same start: the Train page's Persona group as a server's arguments, the spec's
    /// files sent as Studio sends them (PersonaCommands.Upload), and the start asking for the persona; the (fake)
    /// trainer is run with the spec, confined to the run, and with the group's options.</summary>
    [Fact]
    public async Task Studio_starts_a_persona_run_on_a_server_end_to_end()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        string local = Path.Combine(_root, "studio");
        Directory.CreateDirectory(Path.Combine(local, "a.persona"));
        File.WriteAllText(Path.Combine(local, "a.persona", "persona.jsonl"), "{\"prompt\":\"hi\"}\n");
        File.WriteAllText(Path.Combine(local, "a.persona", "vectors.safetensors"), "not read by the fake trainer");
        string specPath = Path.Combine(local, "a.persona.json");
        File.WriteAllText(specPath, Spec(o =>
        {
            o["prompts"] = new JsonObject { ["persona"] = "a.persona/persona.jsonl" };
            o["vectors"] = new JsonObject { ["file"] = "a.persona/vectors.safetensors", ["sha256"] = new string('0', 64) };
        }));
        string data = Path.Combine(local, "d.jsonl");
        File.WriteAllText(data, "{\"text\":\"hi\"}\n");
        var settings = new Amql.Gui.Training.TrainingSettings
        {
            Container = "C:/models/tiny", DataFiles = [data], RunDirectory = Path.Combine(local, "run"),
            Persona = new Amql.Gui.Training.PersonaTrainingSettings
            {
                Enabled = true, Spec = specPath, Mode = "counter", Share = 0.5, Gate = true, HoldGain = 0.25, MaxTokens = 16,
            },
        };
        Assert.Empty(Amql.Gui.Training.TrainingPersona.Problems(settings));
        var arguments = Amql.Gui.Training.TrainingArguments.RemoteArguments(settings);
        Assert.DoesNotContain(specPath, arguments);

        var client = new Amql.Gui.Services.ServerClient(_http.BaseAddress!.ToString(), "k");
        Assert.True((await client.PutTrainingDataAsync("studio", "data", data)).Ok);
        using (var upload = Amql.Gui.Persona.PersonaCommands.Upload(specPath))
        {
            Assert.Empty(upload.Problems);
            foreach (var (file, relative) in upload.Files)
            {
                var put = await client.PutTrainingPersonaFileAsync("studio", relative, file);
                Assert.True(put.Ok, put.Error);
            }
        }
        var started = await client.StartTrainingAsync("studio", "tiny", arguments, null, persona: true);
        Assert.True(started.Ok, started.Error);
        await WaitFor("/amql/training/runs/studio", i => i["state"]!.GetValue<string>() == "running");
        string args = File.ReadAllText(Path.Combine(Runs, "studio", "args.txt")).Trim();
        Assert.Contains("--persona " + Path.Combine(Runs, "studio", "input", "persona", "a.persona.json"), args);
        Assert.Contains("--confine " + Path.Combine(Runs, "studio"), args);
        Assert.Contains("--persona-mode counter --persona-share 0.5 --persona-hold-gain 0.25 --persona-max-tokens 16 --persona-gate", args);
        Assert.True(File.Exists(Path.Combine(Runs, "studio", "input", "persona", "a.persona", "persona.jsonl")));
        await Send(HttpMethod.Post, "/amql/training/runs/studio/stop");
    }

    [Fact]
    public async Task A_spec_left_by_an_earlier_attempt_is_not_used_unless_the_start_asks_for_a_persona()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/stale/data/data", "{\"text\":\"hi\"}\n"));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/stale/persona/old.persona.json", Spec()));
        var (status, _) = await Send(HttpMethod.Post, "/amql/training/runs/stale", """{ "container": "tiny", "arguments": ["--steps", "1"] }""");
        Assert.Equal(HttpStatusCode.OK, status);
        await WaitFor("/amql/training/runs/stale", i => i["state"]!.GetValue<string>() == "running");
        Assert.DoesNotContain("--persona", File.ReadAllText(Path.Combine(Runs, "stale", "args.txt")));
        await Send(HttpMethod.Post, "/amql/training/runs/stale/stop");
    }

    [Theory]
    [InlineData("""["--persona-mode", "teacher"]""", "invalid_argument")]
    [InlineData("""["--persona-mode=teacher"]""", "invalid_argument")]
    [InlineData("""["--persona", "C:/elsewhere.persona.json"]""", "invalid_argument")]
    [InlineData("""["--persona-data", "x.jsonl"]""", "invalid_argument")]
    [InlineData("""["--persona-share", "0.2"]""", "invalid_argument")]
    public async Task Persona_options_a_server_does_not_take_are_refused(string arguments, string code)
    {
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/q/data/data", "{\"text\":\"hi\"}\n"));
        var (status, body) = await Send(HttpMethod.Post, "/amql/training/runs/q", $$"""{ "container": "tiny", "arguments": {{arguments}} }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal(code, Code(body));
        Assert.False(File.Exists(Path.Combine(Runs, "q", "args.txt")));
    }

    [Theory]
    [InlineData("..%2Fescape.json")]
    [InlineData("a/../../b.json")]
    [InlineData("sp ace.json")]
    [InlineData("a/b/c/d/e/f/g.json")]
    public async Task Persona_files_stay_inside_their_folder(string path)
    {
        var status = await Put($"/amql/training/runs/r/persona/{path}");
        Assert.True(status is HttpStatusCode.BadRequest or HttpStatusCode.NotFound, status.ToString());
        Assert.False(File.Exists(Path.Combine(Runs, "r", "input", "escape.json")));
        Assert.False(File.Exists(Path.Combine(Runs, "escape.json")));
    }

    [Fact]
    public async Task Two_specs_and_a_spec_reaching_outside_are_refused_once_the_trainer_takes_it()
    {
        await Put("/amql/training/runs/two/data/data", "{\"text\":\"hi\"}\n");
        await Put("/amql/training/runs/two/persona/a.persona.json", Spec());
        await Put("/amql/training/runs/two/persona/b.persona.json", Spec());
        var (status, body) = await Send(HttpMethod.Post, "/amql/training/runs/two", """{ "container": "tiny", "persona": true }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("invalid_argument", Code(body));

        await Put("/amql/training/runs/out/data/data", "{\"text\":\"hi\"}\n");
        await Put("/amql/training/runs/out/persona/a.persona.json", Spec(o => o["neutral"] = "../../data/x.jsonl"));
        (status, body) = await Send(HttpMethod.Post, "/amql/training/runs/out", """{ "container": "tiny", "persona": true }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("invalid_spec", Code(body));
    }

    // ── the paths in a spec ─────────────────────────────────────────────────

    [Theory]
    [InlineData("name")]
    [InlineData("trait name")]
    [InlineData("neutral")]
    [InlineData("prompts.persona")]
    [InlineData("prompts.neutral")]
    [InlineData("vectors.file")]
    [InlineData("guard.suite")]
    [InlineData("roles.file")]
    [InlineData("examples.positive")]
    [InlineData("examples.negative")]
    [InlineData("import.probe")]
    [InlineData("import.vectors")]
    [InlineData("judge.server")]
    public async Task A_spec_that_reaches_outside_its_run_is_refused_before_anything_runs(string field)
    {
        string spec = Spec(o =>
        {
            switch (field)
            {
                case "name": o["name"] = "../../escape"; break;
                case "trait name": AddTrait(o, "a/../b", new JsonObject { ["kind"] = "roles", ["file"] = "r.json" }); break;
                case "neutral": o["neutral"] = "../n.jsonl"; break;
                case "prompts.persona": o["prompts"] = new JsonObject { ["persona"] = "C:/Windows/win.ini" }; break;
                case "prompts.neutral": o["prompts"] = new JsonObject { ["neutral"] = "/etc/passwd" }; break;
                case "vectors.file": o["vectors"] = new JsonObject { ["file"] = "..\\..\\v.safetensors" }; break;
                case "guard.suite": o["guard"] = new JsonObject { ["suite"] = "a/../../g.json" }; break;
                case "roles.file": AddTrait(o, "r", new JsonObject { ["kind"] = "roles", ["file"] = "../r.json" }); break;
                case "examples.positive": AddTrait(o, "e", new JsonObject { ["kind"] = "examples", ["positive"] = "../y.jsonl", ["negative"] = "n.jsonl" }); break;
                case "examples.negative": AddTrait(o, "e", new JsonObject { ["kind"] = "examples", ["positive"] = "y.jsonl", ["negative"] = "C:n.jsonl" }); break;
                case "import.probe": AddTrait(o, "i", new JsonObject { ["kind"] = "import", ["probe"] = "./../p.json" }); break;
                case "import.vectors": AddTrait(o, "i", new JsonObject { ["kind"] = "import", ["vectors"] = "../../other/vectors.safetensors" }); break;
                case "judge.server": o["judge"] = new JsonObject { ["server"] = "http://169.254.169.254" }; break;
            }
        });
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/esc/input/a.persona.json", spec));
        foreach (string command in new[] { "measure", "bake" })
        {
            var (status, body) = await Send(HttpMethod.Post, "/amql/persona-runs/esc", $$"""{ "command": "{{command}}", "container": "tiny" }""");
            Assert.Equal(HttpStatusCode.BadRequest, status);
            Assert.Equal("invalid_spec", Code(body));
        }
        string dir = Path.Combine(Runs, PersonaRunRoutes.Folder, "esc");
        Assert.False(File.Exists(Path.Combine(dir, "args.txt")));
        Assert.False(File.Exists(Path.Combine(dir, "request.json")));
    }

    [Fact]
    public async Task A_spec_whose_paths_stay_inside_runs_with_the_run_folder_as_its_confinement()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        string spec = Spec(o =>
        {
            o["name"] = "plain";
            o["prompts"] = new JsonObject { ["persona"] = "prompts/p.jsonl" };
            o["guard"] = new JsonObject { ["suite"] = "files/1-g.json" };
            AddTrait(o, "warm", new JsonObject { ["kind"] = "examples", ["positive"] = "warm/yes.jsonl", ["negative"] = "warm/no.jsonl" });
        });
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/ok/input/a.persona.json", spec));
        var (status, _) = await Send(HttpMethod.Post, "/amql/persona-runs/ok", """{ "command": "bake", "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.Created, status);
        await WaitFor("/amql/persona-runs/ok", i => i["state"]!.GetValue<string>() is not "running");
        string dir = Path.Combine(Runs, PersonaRunRoutes.Folder, "ok");
        Assert.Contains("--confine " + dir + " --judge-hosts", File.ReadAllText(Path.Combine(dir, "args.txt")).Trim());
    }

    // ── persona runs ────────────────────────────────────────────────────────

    [Fact]
    public async Task A_measure_runs_on_the_store_container_with_the_uploaded_spec_and_the_key_in_the_environment_only()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/m1/input/a.persona.json", Spec()));
        var (status, started) = await Send(HttpMethod.Post, "/amql/persona-runs/m1",
            """{ "command": "measure", "container": "tiny", "arguments": ["--steered", "--tolerance", "0.1"], "judge": "http://127.0.0.1:8000:big", "judgeKey": "s3cret" }""");
        Assert.Equal(HttpStatusCode.Created, status);
        Assert.DoesNotContain("s3cret", started!.ToJsonString());
        var done = await WaitFor("/amql/persona-runs/m1", i => i["state"]!.GetValue<string>() is not "running");
        Assert.Equal("finished", done["state"]!.GetValue<string>());
        string dir = Path.Combine(Runs, PersonaRunRoutes.Folder, "m1");
        string args = File.ReadAllText(Path.Combine(dir, "args.txt")).Trim();
        Assert.StartsWith("persona measure " + Path.Combine(Store, "tiny"), args);
        Assert.Contains("--spec " + Path.Combine(dir, "input", "a.persona.json"), args);
        Assert.Contains("--save " + Path.Combine(dir, "result", "measure.json"), args);
        Assert.EndsWith("--judge http://127.0.0.1:8000:big --steered --tolerance 0.1 --confine " + dir + " --judge-hosts " + Amql.Persona.JudgeHosts.Default, args);
        Assert.DoesNotContain("s3cret", args);
        Assert.Equal("key=s3cret", File.ReadAllText(Path.Combine(dir, "key.txt")).Trim());
        Assert.DoesNotContain("s3cret", File.ReadAllText(Path.Combine(dir, "request.json")));

        var (_, files) = await Send(HttpMethod.Get, "/amql/persona-runs/m1/files");
        Assert.Contains(files!.AsArray(), f => f!["path"]!.GetValue<string>() == "result/measure.json");
        using var got = await _http.GetAsync("/amql/persona-runs/m1/files/result/measure.json");
        Assert.Equal(HttpStatusCode.OK, got.StatusCode);
        Assert.Contains("amql-persona-measure-v1", await got.Content.ReadAsStringAsync());
        var (_, output) = await Send(HttpMethod.Get, "/amql/persona-runs/m1/output?from=0");
        Assert.Contains(output!["lines"]!.AsArray(), l => l!.GetValue<string>().Contains("fake persona measure done"));

        // Not again under the same name; gone when deleted; the training list never shows persona runs.
        Assert.Equal(HttpStatusCode.Conflict, (await Send(HttpMethod.Post, "/amql/persona-runs/m1", """{ "command": "measure", "container": "tiny" }""")).Status);
        var (_, training) = await Send(HttpMethod.Get, "/amql/training");
        Assert.DoesNotContain(PersonaRunRoutes.Folder, training!.ToJsonString());
        Assert.Equal(HttpStatusCode.OK, (await Send(HttpMethod.Delete, "/amql/persona-runs/m1")).Status);
        Assert.False(Directory.Exists(dir));
    }

    [Theory]
    [InlineData("""{ "command": "extract", "container": "tiny" }""", "invalid_argument")]
    [InlineData("""{ "command": "measure", "container": "tiny", "arguments": ["--spec", "C:/x.json"] }""", "invalid_argument")]
    [InlineData("""{ "command": "measure", "container": "tiny", "arguments": ["--save", "C:/x.json"] }""", "invalid_argument")]
    [InlineData("""{ "command": "bake", "container": "tiny", "arguments": ["--out", "C:/x"] }""", "invalid_argument")]
    [InlineData("""{ "command": "measure", "container": "tiny", "arguments": ["--judge", "http://x"] }""", "invalid_argument")]
    [InlineData("""{ "command": "measure", "container": "tiny", "judge": "file:///etc/passwd" }""", "invalid_argument")]
    [InlineData("""{ "command": "measure", "container": "tiny", "judge": "http://a b" }""", "invalid_argument")]
    [InlineData("""{ "command": "measure", "container": "tiny", "judge": "http://user:pw@judge:8000" }""", "invalid_argument")]
    [InlineData("""{ "command": "measure", "container": "tiny", "judge": "http://user%40x@judge:8000" }""", "invalid_argument")]
    [InlineData("""{ "command": "measure", "container": "..\\tiny" }""", "invalid_container_name")]
    [InlineData("""{ "command": "measure", "container": "tiny", "arguments": ["stray"] }""", "invalid_argument")]
    public async Task Persona_runs_take_only_their_allow_list(string body, string code)
    {
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/bad/input/a.persona.json", Spec()));
        var (status, answer) = await Send(HttpMethod.Post, "/amql/persona-runs/bad", body);
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal(code, Code(answer));
        Assert.False(File.Exists(Path.Combine(Runs, PersonaRunRoutes.Folder, "bad", "args.txt")));
    }

    [Fact]
    public async Task Measure_without_a_spec_and_flag_without_data_are_refused()
    {
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/nospec/input/notes.txt", "x"));
        var (status, body) = await Send(HttpMethod.Post, "/amql/persona-runs/nospec", """{ "command": "measure", "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("no_spec", Code(body));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/nodata/input/a.persona.json", Spec()));
        (status, body) = await Send(HttpMethod.Post, "/amql/persona-runs/nodata", """{ "command": "flag", "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("no_data", Code(body));
    }

    [Theory]
    [InlineData("..%2F..%2Fx.json")]
    [InlineData("a/../../x.json")]
    [InlineData("a b.json")]
    public async Task Persona_run_inputs_stay_inside_their_folder(string path)
    {
        var status = await Put($"/amql/persona-runs/in/input/{path}");
        Assert.True(status is HttpStatusCode.BadRequest or HttpStatusCode.NotFound, status.ToString());
        Assert.False(File.Exists(Path.Combine(Runs, "x.json")));
        Assert.False(File.Exists(Path.Combine(Runs, PersonaRunRoutes.Folder, "x.json")));
    }

    [Fact]
    public async Task A_run_named_like_the_persona_folder_is_not_a_training_run()
    {
        var status = await Put($"/amql/training/runs/{PersonaRunRoutes.Folder}/data/data", "x");
        Assert.Equal(HttpStatusCode.BadRequest, status);
    }

    [Fact]
    public async Task A_failed_run_says_the_last_error_line_and_a_bake_exit_of_1_is_a_failure()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/f/input/a.persona.json", Spec()));
        string dir = Path.Combine(Runs, PersonaRunRoutes.Folder, "f");
        File.WriteAllText(Path.Combine(dir, "FAIL"), "");
        var (status, _) = await Send(HttpMethod.Post, "/amql/persona-runs/f", """{ "command": "measure", "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.Created, status);
        var done = await WaitFor("/amql/persona-runs/f", i => i["state"]!.GetValue<string>() is not "running");
        Assert.Equal("failed", done["state"]!.GetValue<string>());
        Assert.Equal("error: the spec reaches outside --confine", done["message"]!.GetValue<string>());
        Assert.Equal(2, done["exitCode"]!.GetValue<int>());

        // Exit 1 is measure's failing table (an answer); from bake it is a failure.
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/b1/input/a.persona.json", Spec()));
        File.WriteAllText(Path.Combine(Runs, PersonaRunRoutes.Folder, "b1", "ONE"), "");
        await Send(HttpMethod.Post, "/amql/persona-runs/b1", """{ "command": "bake", "container": "tiny" }""");
        done = await WaitFor("/amql/persona-runs/b1", i => i["state"]!.GetValue<string>() is not "running");
        Assert.Equal("failed", done["state"]!.GetValue<string>());
        Assert.Equal(1, done["exitCode"]!.GetValue<int>());
    }

    [Fact]
    public async Task An_inherited_judge_key_never_reaches_a_run_that_was_not_given_one()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        string? before = Environment.GetEnvironmentVariable("AMQL_JUDGE_API_KEY");
        Environment.SetEnvironmentVariable("AMQL_JUDGE_API_KEY", "the-servers-own");
        try
        {
            Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/k/input/a.persona.json", Spec()));
            await Send(HttpMethod.Post, "/amql/persona-runs/k", """{ "command": "measure", "container": "tiny", "judge": "http://127.0.0.1:8000" }""");
            await WaitFor("/amql/persona-runs/k", i => i["state"]!.GetValue<string>() is not "running");
            Assert.Equal("key=", File.ReadAllText(Path.Combine(Runs, PersonaRunRoutes.Folder, "k", "key.txt")).Trim());
        }
        finally
        {
            Environment.SetEnvironmentVariable("AMQL_JUDGE_API_KEY", before);
        }
    }

    [Theory]
    [InlineData("..")]
    [InlineData(".")]
    [InlineData("a/./b")]
    [InlineData("a/../b")]
    [InlineData("C:x")]
    [InlineData("C:/x")]
    [InlineData("a\\b")]
    [InlineData("...")]
    [InlineData("a//b")]
    [InlineData("/a")]
    [InlineData("a/")]
    [InlineData("")]
    [InlineData("a b")]
    [InlineData("1/2/3/4/5/6/7")]
    [InlineData("CON")]
    [InlineData("nul.txt")]
    [InlineData("a/COM1.json")]
    [InlineData("lpt9")]
    [InlineData("a./b")]
    [InlineData("a/b.")]
    public void Input_paths_outside_plain_relative_names_are_refused(string relative)
    {
        string root = Path.Combine(_root, "input-root");
        var e = Assert.Throws<ApiException>(() => TrainingRoutes.InputPath(root, relative));
        Assert.Equal(400, e.Status);
    }

    [Theory]
    [InlineData("a.json")]
    [InlineData("a/b/c.json")]
    [InlineData("a.persona/artefacts/x.json")]
    [InlineData("1/2/3/4/5/6")]
    public void Plain_relative_input_paths_land_under_the_root(string relative)
    {
        string root = Path.Combine(_root, "input-root");
        string full = TrainingRoutes.InputPath(root, relative);
        Assert.Equal(Path.GetFullPath(Path.Combine(root, relative)), full);
    }

    // ── the guard suite's own files, train keys, judge hosts, the run's gate ─

    [Theory]
    [InlineData("""{ "checks": [ { "name": "a", "kind": "drift", "prompts": "C:/Windows/win.ini" } ] }""")]
    [InlineData("""{ "checks": [ { "name": "a", "kind": "expect", "match": "x", "prompts": "../../../secret.txt" } ] }""")]
    [InlineData("""{ "checks": [ { "name": "a", "kind": "answers", "cases": "sub/../../../x.jsonl" } ] }""")]
    [InlineData("""{ "checks": [ { "name": "a", "kind": "copy", "cases": "/etc/passwd" } ] }""")]
    [InlineData("""{ "checks": [ { "name": "a", "kind": "drift", "prompts": 7 } ] }""")]
    public async Task A_guard_suite_that_names_a_file_outside_is_refused(string suite)
    {
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/gs/input/a.persona.json", Spec(o => o["guard"] = new JsonObject { ["suite"] = "g/suite.json" })));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/gs/input/g/suite.json", suite));
        var (status, body) = await Send(HttpMethod.Post, "/amql/persona-runs/gs", """{ "command": "measure", "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("invalid_spec", Code(body));
        Assert.Contains("guard suite", body!["error"]!["message"]!.GetValue<string>());
    }

    [Fact]
    public async Task A_guard_suite_whose_files_stay_inside_runs()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/gok/input/a.persona.json", Spec(o => o["guard"] = new JsonObject { ["suite"] = "g/suite.json" })));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/gok/input/g/suite.json",
            """{ "checks": [ { "name": "a", "kind": "drift", "prompts": "p/prompts.txt" } ] }"""));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/gok/input/g/p/prompts.txt", "hello\n"));
        var (status, _) = await Send(HttpMethod.Post, "/amql/persona-runs/gok", """{ "command": "measure", "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.Created, status);
        await WaitFor("/amql/persona-runs/gok", i => i["state"]!.GetValue<string>() is not "running");
    }

    [Theory]
    [InlineData("""{ "suite": 7 }""", null)]
    [InlineData(null, """{ "data": "../x.jsonl" }""")]
    [InlineData(null, """{ "script": "x" }""")]
    public async Task A_non_string_guard_suite_and_unknown_or_escaping_train_keys_are_400(string? guard, string? train)
    {
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/tk/input/a.persona.json", Spec(o =>
        {
            if (guard is not null) o["guard"] = JsonNode.Parse(guard);
            if (train is not null) o["train"] = JsonNode.Parse(train);
        })));
        var (status, body) = await Send(HttpMethod.Post, "/amql/persona-runs/tk", """{ "command": "measure", "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("invalid_spec", Code(body));
    }

    [Theory]
    [InlineData("http://169.254.169.254")]
    [InlineData("http://[fe80::1]:8000")]
    [InlineData("http://10.0.0.2:8000")]
    [InlineData("http://192.168.1.10:8000:big")]
    [InlineData("http://0.0.0.0:8000")]
    public async Task A_judge_the_server_does_not_list_is_refused(string judge)
    {
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/jh/input/a.persona.json", Spec()));
        var (status, body) = await Send(HttpMethod.Post, "/amql/persona-runs/jh", $$"""{ "command": "measure", "container": "tiny", "judge": "{{judge}}" }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("judge_not_allowed", Code(body));
        Assert.False(File.Exists(Path.Combine(Runs, PersonaRunRoutes.Folder, "jh", "request.json")));
    }

    [Fact]
    public void The_runs_gate_keeps_uploads_and_a_start_apart()
    {
        string key = "test:" + Guid.NewGuid().ToString("N");
        bool going = false;
        var upload = RunGates.Upload(key, () => going, "g");
        var e = Assert.Throws<ApiException>(() => RunGates.Start(key, "g", () => true));
        Assert.Equal("upload_in_progress", e.Code);
        upload.Dispose();
        upload.Dispose();                                                     // once only
        Assert.True(RunGates.Start(key, "g", () =>
        {
            // While the start holds the gate, an upload is refused.
            Assert.Equal("training_busy", Assert.Throws<ApiException>(() => RunGates.Upload(key, () => false, "g")).Code);
            return true;
        }));
        going = true;
        Assert.Equal("training_busy", Assert.Throws<ApiException>(() => RunGates.Upload(key, () => going, "g")).Code);
    }

    [Fact]
    public async Task A_run_that_has_run_takes_no_more_files()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/done/input/a.persona.json", Spec()));
        await Send(HttpMethod.Post, "/amql/persona-runs/done", """{ "command": "measure", "container": "tiny" }""");
        await WaitFor("/amql/persona-runs/done", i => i["state"]!.GetValue<string>() is not "running");
        Assert.Equal(HttpStatusCode.Conflict, await Put("/amql/persona-runs/done/input/a.persona.json", Spec()));
    }

    [Theory]
    [InlineData("10.1.2.3", "10.0.0.0/8", null)]
    [InlineData("10.1.2.3", "localhost,127.0.0.0/8,::1", "not one of")]
    [InlineData("169.254.169.254", "169.254.0.0/16", "link-local")]
    [InlineData("127.0.0.1", "localhost,127.0.0.0/8,::1", null)]
    [InlineData("::1", "localhost,127.0.0.0/8,::1", null)]
    [InlineData("::ffff:169.254.1.1", "::/0,0.0.0.0/0", "link-local")]
    [InlineData("fe80::1", "::/0", "link-local")]
    [InlineData("0.0.0.0", "0.0.0.0/0", "unspecified")]
    public void Judge_hosts_allow_by_range_and_never_link_local(string address, string list, string? why)
    {
        string? problem = Amql.Persona.JudgeHosts.Parse(list).Problem(address, System.Net.IPAddress.Parse(address));
        if (why is null) Assert.Null(problem);
        else Assert.Contains(why, problem);
    }

    [Fact]
    public void A_listed_name_reaches_public_addresses_only_unless_its_range_is_listed()
    {
        var hosts = Amql.Persona.JudgeHosts.Parse("judge.example");
        Assert.Null(hosts.Problem("judge.example", System.Net.IPAddress.Parse("93.184.216.34")));
        Assert.Contains("private", hosts.Problem("judge.example", System.Net.IPAddress.Parse("10.0.0.5")));
        Assert.Contains("private", hosts.Problem("judge.example", System.Net.IPAddress.Parse("127.0.0.1")));
        Assert.Contains("not one of", hosts.Problem("other.example", System.Net.IPAddress.Parse("93.184.216.34")));
        Assert.Null(Amql.Persona.JudgeHosts.Parse("judge.example,10.0.0.0/8").Problem("judge.example", System.Net.IPAddress.Parse("10.0.0.5")));
        Assert.Throws<FormatException>(() => Amql.Persona.JudgeHosts.Parse("10.0.0.0/99"));
    }

    [Fact]
    public async Task The_judge_client_refuses_to_connect_where_the_hosts_do_not_allow()
    {
        using var http = new HttpClient(Amql.Persona.JudgeHosts.Parse("localhost").Handler());
        // localhost is listed by name, but resolves to loopback, whose range is not listed: refused before connecting.
        var e = await Assert.ThrowsAsync<HttpRequestException>(() => http.GetAsync("http://localhost:9/v1/models"));
        Assert.Contains("loopback or private", e.Message + e.InnerException?.Message);
    }
}
