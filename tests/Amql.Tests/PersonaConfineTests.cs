using Microsoft.Extensions.DependencyInjection;
using Microsoft.AspNetCore.Hosting;
using System.Text.Json.Nodes;
using Amql.Persona;

namespace Amql.Tests;

/// <summary>
/// <c>amql-cli persona … --confine &lt;dir&gt;</c> (what amql-server passes for every persona run on an uploaded spec) and
/// <see cref="PersonaPaths"/>: a spec, the paths it names and the path options stay inside the folder, or the command
/// refuses before it reads or writes anything. No model, no server.
/// </summary>
[Collection("classify-cli")]
public sealed class PersonaConfineTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-persona-confine-" + Guid.NewGuid().ToString("N")[..8]);

    public PersonaConfineTests() => Directory.CreateDirectory(Path.Combine(_dir, "run", "input"));

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (IOException)
        {
        }
    }

    private string Run => Path.Combine(_dir, "run");

    private string WriteSpec(string folder, Action<JsonObject>? change = null)
    {
        var o = JsonNode.Parse(PersonaSpecTests.Minimal)!.AsObject();
        change?.Invoke(o);
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, "a.persona.json");
        File.WriteAllText(path, o.ToJsonString());
        return path;
    }

    private static string Refusal(params string[] args)
    {
        var e = Assert.ThrowsAny<Exception>(() => ClassifyCli.Call("PersonaCommand", [typeof(string[])], [args]));
        var inner = e is System.Reflection.TargetInvocationException { InnerException: { } i } ? i : e;
        Assert.Equal("CliException", inner.GetType().Name);
        return inner.Message;
    }

    [Fact]
    public void A_spec_outside_the_folder_is_refused()
    {
        string spec = WriteSpec(Path.Combine(_dir, "elsewhere"));
        Assert.Contains("outside --confine", Refusal("check", "--spec", spec, "--confine", Run));
    }

    [Theory]
    [InlineData("neutral", "../../n.jsonl")]
    [InlineData("vectors", "C:/elsewhere/v.safetensors")]
    [InlineData("guard", "../g.json")]
    [InlineData("name", "../escape")]
    [InlineData("judge", "http://169.254.169.254")]
    public void A_spec_inside_that_names_something_outside_is_refused(string field, string value)
    {
        string spec = WriteSpec(Path.Combine(Run, "input"), o =>
        {
            switch (field)
            {
                case "neutral": o["neutral"] = value; break;
                case "vectors": o["vectors"] = new JsonObject { ["file"] = value }; break;
                case "guard": o["guard"] = new JsonObject { ["suite"] = value }; break;
                case "name": o["name"] = value; break;
                case "judge": o["judge"] = new JsonObject { ["server"] = value }; break;
            }
        });
        Assert.Contains("reaches outside --confine", Refusal("check", "--spec", spec, "--confine", Run));
    }

    [Theory]
    [InlineData("--save")]
    [InlineData("--out")]
    [InlineData("--baseline")]
    [InlineData("--guard")]
    [InlineData("--vectors")]
    public void A_path_option_outside_the_folder_is_refused_before_the_command_runs(string option)
    {
        string spec = WriteSpec(Path.Combine(Run, "input"));
        string message = Refusal("measure", Path.Combine(_dir, "no-model"), "--spec", spec, option, Path.Combine(_dir, "x.json"), "--confine", Run);
        Assert.Contains(option, message);
        Assert.Contains("outside --confine", message);
        Assert.False(File.Exists(Path.Combine(_dir, "x.json")));
    }

    [Fact]
    public void The_data_file_of_a_flag_is_held_too()
    {
        string spec = WriteSpec(Path.Combine(Run, "input"));
        string data = Path.Combine(_dir, "data.jsonl");
        File.WriteAllText(data, "{}\n");
        Assert.Contains("the data file", Refusal("flag", data, "--spec", spec, "--container", "c", "--confine", Run));
    }

    [Fact]
    public void Without_confine_a_later_command_is_not_held_by_an_earlier_one()
    {
        Refusal("check", "--spec", WriteSpec(Path.Combine(_dir, "elsewhere")), "--confine", Run);
        // The same spec, no --confine: whatever check says, it is not a confinement refusal.
        try
        {
            ClassifyCli.Call("PersonaCommand", [typeof(string[])], [new[] { "check", "--spec", Path.Combine(_dir, "elsewhere", "a.persona.json") }]);
        }
        catch (Exception e)
        {
            var inner = e is System.Reflection.TargetInvocationException { InnerException: { } i } ? i : e;
            Assert.DoesNotContain("--confine", inner.Message);
        }
    }

    [Theory]
    [InlineData("a.jsonl", null)]
    [InlineData("prompts/p.jsonl", null)]
    [InlineData("files/1-g.json", null)]
    [InlineData("../a.jsonl", "'..'")]
    [InlineData("a/../b", "'..'")]
    [InlineData("./a", "'..'")]
    [InlineData("a//b", "'..'")]
    [InlineData("/etc/passwd", "absolute")]
    [InlineData("C:/x", "drive")]
    [InlineData("C:x", "drive")]
    [InlineData("a\\b", "backslash")]
    [InlineData("", "empty")]
    [InlineData("CON", "reserves")]
    [InlineData("a/nul.jsonl", "reserves")]
    [InlineData("COM7.txt", "reserves")]
    [InlineData("LPT0", "reserves")]
    [InlineData("conin$", "reserves")]
    [InlineData("a./b", "reserves")]
    [InlineData("a/b ", "reserves")]
    [InlineData("console.txt", null)]
    [InlineData("com10.txt", null)]
    public void A_spec_path_is_plain_relative_or_says_why_not(string path, string? why)
    {
        string? problem = PersonaPaths.Problem(path);
        if (why is null)
        {
            Assert.Null(problem);
        }
        else
        {
            Assert.NotNull(problem);
            Assert.Contains(why, problem);
        }
    }

    [Theory]
    [InlineData("NUL", false)]
    [InlineData("aux.x", false)]
    [InlineData("name.", false)]
    [InlineData("plain-spoken", true)]
    public void A_spec_or_trait_name_is_not_a_reserved_one(string name, bool valid) =>
        Assert.Equal(valid, PersonaRules.IsValidName(name));

    // ── a guard suite's own files ───────────────────────────────────────────

    [Theory]
    [InlineData("C:/Windows/win.ini")]
    [InlineData("../../secret.txt")]
    [InlineData("p/../../../secret.txt")]
    public void A_guard_suite_naming_a_file_outside_is_refused_by_the_cli(string prompts)
    {
        string input = Path.Combine(Run, "input");
        Directory.CreateDirectory(Path.Combine(input, "g"));
        File.WriteAllText(Path.Combine(input, "g", "suite.json"),
            new JsonObject { ["checks"] = new JsonArray(new JsonObject { ["name"] = "a", ["kind"] = "drift", ["prompts"] = prompts }) }.ToJsonString());
        string spec = WriteSpec(input, o => o["guard"] = new JsonObject { ["suite"] = "g/suite.json" });
        string message = Refusal("check", "--spec", spec, "--confine", Run);
        Assert.Contains("guard suite", message);
        // And the suite reader itself, confined, refuses to open it.
        var e = Assert.Throws<FormatException>(() => Amql.Cli.CheckSuite.Load(Path.Combine(input, "g", "suite.json"), Run));
        Assert.Contains("prompts", e.Message);
    }

    [Fact]
    public void A_guard_suite_whose_files_stay_inside_reads_confined()
    {
        string input = Path.Combine(Run, "input");
        Directory.CreateDirectory(Path.Combine(input, "g", "p"));
        File.WriteAllText(Path.Combine(input, "g", "p", "prompts.txt"), "hello\nworld\n");
        File.WriteAllText(Path.Combine(input, "g", "suite.json"),
            """{ "checks": [ { "name": "a", "kind": "drift", "prompts": "p/prompts.txt" } ] }""");
        var suite = Amql.Cli.CheckSuite.Load(Path.Combine(input, "g", "suite.json"), Run);
        Assert.Equal(["hello", "world"], suite.Checks[0].Prompts);
        Assert.Throws<FormatException>(() => Amql.Cli.CheckSuite.Load(Path.Combine(input, "g", "suite.json"), Path.Combine(_dir, "elsewhere")));
        // Unconfined (a local amql-cli check), the same suite reads as before.
        Assert.Single(Amql.Cli.CheckSuite.Load(Path.Combine(input, "g", "suite.json")).Checks);
    }

    [Fact]
    public void A_non_string_guard_suite_is_a_refusal_not_a_crash()
    {
        string spec = WriteSpec(Path.Combine(Run, "input"), o => o["guard"] = new JsonObject { ["suite"] = 7 });
        Assert.Contains("guard.suite", Refusal("check", "--spec", spec, "--confine", Run));
    }

    // ── a judge reached through the confined client ─────────────────────────

    /// <summary>A judge on 127.0.0.1 (a random port): lists one model and answers every chat with a canned reply.</summary>
    private static async Task<(Microsoft.AspNetCore.Builder.WebApplication App, string Url)> Judge()
    {
        var builder = Microsoft.AspNetCore.Builder.WebApplication.CreateSlimBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        var app = builder.Build();
        Microsoft.AspNetCore.Builder.EndpointRouteBuilderExtensions.MapGet(app, "/v1/models",
            () => Microsoft.AspNetCore.Http.Results.Text("""{ "object": "list", "data": [ { "id": "judge-1b", "object": "model" } ] }""", "application/json"));
        Microsoft.AspNetCore.Builder.EndpointRouteBuilderExtensions.MapPost(app, "/v1/chat/completions",
            () => Microsoft.AspNetCore.Http.Results.Text("""{ "choices": [ { "message": { "role": "assistant", "content": "SCORE: 87" } } ] }""", "application/json"));
        await app.StartAsync();
        string url = app.Services.GetRequiredService<Microsoft.AspNetCore.Hosting.Server.IServer>()
            .Features.Get<Microsoft.AspNetCore.Hosting.Server.Features.IServerAddressesFeature>()!.Addresses.First();
        return (app, url);
    }

    [Fact]
    public async Task A_listed_judge_answers_through_the_confined_client_and_an_unlisted_one_is_refused()
    {
        var (app, url) = await Judge();
        bool quote = Amql.Cli.ServerChat.QuoteBodies;
        var hosts = Amql.Cli.ServerChat.Hosts;
        try
        {
            // As amql-cli persona … --confine <dir> --judge-hosts 127.0.0.0/8 sets them.
            Amql.Cli.ServerChat.QuoteBodies = false;
            Amql.Cli.ServerChat.Hosts = JudgeHosts.Parse("127.0.0.0/8");
            using (var http = Amql.Cli.ServerChat.NewHttp())
            {
                var chat = Amql.Cli.ServerChat.Connect(http, Amql.Cli.ServerChoice.Parse(url), null);
                Assert.Equal("judge-1b", chat.Identity.Model);
                Assert.Equal("SCORE: 87", chat.Complete([new Amql.Cli.ChatTurn("user", "rate this")], 16, 0, 1));
            }

            // The same judge, not listed: refused before any connection, and the output names no reason of its own.
            Amql.Cli.ServerChat.Hosts = JudgeHosts.Parse("10.0.0.0/8");
            using (var http = Amql.Cli.ServerChat.NewHttp())
            {
                var e = Assert.ThrowsAny<HttpRequestException>(() => Amql.Cli.ServerChat.Connect(http, Amql.Cli.ServerChoice.Parse(url), null));
                Assert.Contains("not one of", e.Message + e.InnerException?.Message);
            }
        }
        finally
        {
            Amql.Cli.ServerChat.QuoteBodies = quote;
            Amql.Cli.ServerChat.Hosts = hosts;
            await app.StopAsync();
            await app.DisposeAsync();
        }
    }
}
