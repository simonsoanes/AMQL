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
}
