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
        if "%1"=="persona" (
          if "%2"=="measure" echo {"kind":"amql-persona-measure-v1","rows":[]}> result\measure.json
          if "%2"=="profile" echo {"model":{"name":"tiny"}}> result\tiny.persona-profile.json
          echo fake persona %2 done
          if exist FAIL exit /b 3
          exit /b 0
        )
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

    // ── a training run's persona ────────────────────────────────────────────

    [Fact]
    public async Task A_training_run_gets_the_spec_it_was_sent_as_its_persona()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/p/data/data", "{\"text\":\"hi\"}\n"));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/p/persona/a.persona.json"));
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/training/runs/p/persona/a.persona/artefacts/curt.json"));
        var (status, started) = await Send(HttpMethod.Post, "/amql/training/runs/p",
            """{ "container": "tiny", "arguments": ["--steps", "1", "--persona-mode", "pin", "--persona-share", "0.2", "--persona-gate"] }""");
        Assert.Equal(HttpStatusCode.OK, status);
        await WaitFor("/amql/training/runs/p", i => i["state"]!.GetValue<string>() == "running");
        string args = File.ReadAllText(Path.Combine(Runs, "p", "args.txt")).Trim();
        string spec = Path.Combine(Runs, "p", "input", "persona", "a.persona.json");
        Assert.Contains("--persona " + spec, args);
        Assert.Contains("--persona-mode pin --persona-share 0.2 --persona-gate", args);
        Assert.True(File.Exists(Path.Combine(Runs, "p", "input", "persona", "a.persona", "artefacts", "curt.json")));
        // Its files cannot change while it goes.
        Assert.Equal(HttpStatusCode.Conflict, await Put("/amql/training/runs/p/persona/a.persona.json"));
        await Send(HttpMethod.Post, "/amql/training/runs/p/stop");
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
    public async Task Two_specs_are_refused()
    {
        await Put("/amql/training/runs/two/data/data", "{\"text\":\"hi\"}\n");
        await Put("/amql/training/runs/two/persona/a.persona.json");
        await Put("/amql/training/runs/two/persona/b.persona.json");
        var (status, body) = await Send(HttpMethod.Post, "/amql/training/runs/two", """{ "container": "tiny" }""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("invalid_argument", Code(body));
    }

    // ── persona runs ────────────────────────────────────────────────────────

    [Fact]
    public async Task A_measure_runs_on_the_store_container_with_the_uploaded_spec_and_the_key_in_the_environment_only()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/m1/input/a.persona.json"));
        var (status, started) = await Send(HttpMethod.Post, "/amql/persona-runs/m1",
            """{ "command": "measure", "container": "tiny", "arguments": ["--steered", "--tolerance", "0.1"], "judge": "http://judge:8000:big", "judgeKey": "s3cret" }""");
        Assert.Equal(HttpStatusCode.Created, status);
        Assert.DoesNotContain("s3cret", started!.ToJsonString());
        var done = await WaitFor("/amql/persona-runs/m1", i => i["state"]!.GetValue<string>() is not "running");
        Assert.Equal("finished", done["state"]!.GetValue<string>());
        string dir = Path.Combine(Runs, PersonaRunRoutes.Folder, "m1");
        string args = File.ReadAllText(Path.Combine(dir, "args.txt")).Trim();
        Assert.StartsWith("persona measure " + Path.Combine(Store, "tiny"), args);
        Assert.Contains("--spec " + Path.Combine(dir, "input", "a.persona.json"), args);
        Assert.Contains("--save " + Path.Combine(dir, "result", "measure.json"), args);
        Assert.EndsWith("--judge http://judge:8000:big --steered --tolerance 0.1", args);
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
    [InlineData("""{ "command": "measure", "container": "..\\tiny" }""", "invalid_container_name")]
    [InlineData("""{ "command": "measure", "container": "tiny", "arguments": ["stray"] }""", "invalid_argument")]
    public async Task Persona_runs_take_only_their_allow_list(string body, string code)
    {
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/bad/input/a.persona.json"));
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
        Assert.Equal(HttpStatusCode.OK, await Put("/amql/persona-runs/nodata/input/a.persona.json"));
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
}
