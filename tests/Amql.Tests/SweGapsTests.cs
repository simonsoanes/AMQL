using System.Text.Json.Nodes;
using Amql.Cli;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

/// <summary>swe-bench gaps: the analyst's areas and probes are read, marked and classified; hidden files stay out.</summary>
public sealed class SweGapsTests : IDisposable
{
    private readonly TempDir _work = new();

    public void Dispose() => _work.Dispose();

    private const string Reply = """
        Here is what I found.
        {"areas": [
          {"id": "calendars", "name": "Calendar arithmetic", "kind": "knowledge", "summary": "weekday rules", "evidence": "skipped Saturdays only",
           "probes": [{"question": "Which ISO weekday number is Sunday?", "answer": "7", "key": ["7"]},
                      {"question": "no key here", "answer": "x", "key": []}]},
          {"id": "calendars", "name": "Testing", "kind": "practice", "summary": "did not run tests", "evidence": "no run_tests call",
           "probes": [{"question": "What does a regression test guard?", "answer": "old behaviour", "key": ["behaviour that worked", "stays working"]}]},
          {"name": "Nothing to ask", "probes": []}
        ]}
        """;

    [Fact]
    public void Areas_need_a_usable_probe_and_get_unique_ids()
    {
        var areas = SweGaps.ParseAreas(Reply, 6, 4);
        Assert.Equal(2, areas.Count);
        Assert.Equal(["calendars", "calendars-2"], areas.Select(a => a.Id));
        Assert.Equal(["knowledge", "practice"], areas.Select(a => a.Kind));
        Assert.Single(areas[0].Probes);
        Assert.Single(SweGaps.ParseAreas(Reply, 1, 4));
        Assert.Empty(SweGaps.ParseAreas("no json", 6, 4));
    }

    [Theory]
    [InlineData(0.0, 1.0, "gap")]
    [InlineData(0.5, 0.875, "gap")]
    [InlineData(0.75, 1.0, "known")]
    [InlineData(0.5, 0.75, "unclear")]
    [InlineData(0.0, 0.5, "bad-probe")]
    public void An_area_is_a_gap_only_when_the_control_knows_and_the_model_does_not(double student, double control, string verdict)
    {
        Assert.Equal(verdict, SweGaps.Classify(student, control));
    }

    [Fact]
    public void Marks_are_read_in_order_and_held_to_the_range()
    {
        Assert.Equal([1, 0.5], SweGaps.ParseMarks("ok {\"marks\": [3, 0.5]}", 2));
        Assert.Equal([1, 0], SweGaps.ParseMarks("{\"marks\": [1]}", 2));
        Assert.Equal([0, 0], SweGaps.ParseMarks("nothing", 2));
        string prompt = SweGaps.GradePrompt(new SweGaps.Probe("Q?", "A", ["fact one", "fact two"]), ["first", ""]);
        Assert.Contains("- fact two", prompt);
        Assert.Contains("Answer 2:\n(no answer)", prompt.Replace("\r\n", "\n"));
    }

    /// <summary>
    /// End to end against a scripted endpoint: the analyst (model "big") names two areas; the model under test ("small")
    /// answers one probe right and one wrong, the control answers both; one area comes out a gap and one known.
    /// What the analyst is shown has the issue and the attempt, and nothing from the hidden tests or the solution.
    /// </summary>
    [Fact]
    public async Task A_failed_attempt_is_diagnosed_probed_and_marked()
    {
        string tasks = FindUp(Path.Combine("benchmarks", "swe"));
        string attempt = Path.Combine(_work.Path, "attempt", "business-days");
        Directory.CreateDirectory(Path.Combine(attempt, "changed", "src"));
        File.WriteAllText(Path.Combine(attempt, "changed", "src", "BusinessDays.cs"), "// STUDENT-WORK");
        File.WriteAllText(Path.Combine(attempt, "messages.json"), new JsonArray(
            new JsonObject { ["role"] = "system", ["content"] = "s" }, new JsonObject { ["role"] = "user", ["content"] = "u" },
            new JsonObject { ["role"] = "assistant", ["content"] = "I think it is fine." }).ToJsonString());
        string? diagnosePrompt = null;
        var app = WebApplication.CreateBuilder().Build();
        app.MapPost("/v1/chat/completions", async (HttpContext ctx) =>
        {
            var body = (await JsonNode.ParseAsync(ctx.Request.Body))!.AsObject();
            string system = (string?)body["messages"]![0]!["content"] ?? "";
            string user = (string?)body["messages"]![1]!["content"] ?? "";
            string who = (string?)body["model"] ?? "";
            string content;
            if (system.StartsWith("You find out what a coding model does not know", StringComparison.Ordinal))
            {
                diagnosePrompt = user;
                content = """
                    {"areas": [
                      {"id": "weekdays", "name": "Weekday numbering", "kind": "knowledge", "summary": "s", "evidence": "e",
                       "probes": [{"question": "Q-WEEKDAY", "answer": "7", "key": ["7"]}]},
                      {"id": "leap", "name": "Leap years", "kind": "knowledge", "summary": "s", "evidence": "e",
                       "probes": [{"question": "Q-LEAP", "answer": "366", "key": ["366"]}]}]}
                    """;
            }
            else if (system.StartsWith("You mark answers", StringComparison.Ordinal))
            {
                // The model's answer first, the control's second.
                content = user.Contains("Q-WEEKDAY") ? "{\"marks\": [0, 1]}" : "{\"marks\": [1, 1]}";
                Assert.Contains("Answer 1:\nanswer of small", user.Replace("\r\n", "\n"));
                Assert.Contains("Answer 2:\nanswer of big", user.Replace("\r\n", "\n"));
            }
            else
            {
                Assert.StartsWith("Answer the question precisely", system);
                Assert.Null(body["tools"]);
                content = "answer of " + who;
            }
            return Results.Json(new JsonObject
            {
                ["choices"] = new JsonArray(new JsonObject
                {
                    ["index"] = 0, ["message"] = new JsonObject { ["role"] = "assistant", ["content"] = content }, ["finish_reason"] = "stop",
                }),
            });
        });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        try
        {
            string outDir = Path.Combine(_work.Path, "out");
            string[] args = ["--endpoint", url + "/v1", "--model", "small", "--analyst-endpoint", url + "/v1", "--analyst-model", "big",
                "--tasks", tasks, "--task", "business-days", "--attempt", Path.Combine(_work.Path, "attempt"), "--out", outDir];
            Assert.Equal(0, await Task.Run(() => SweGaps.Run(args, Option, Has)));
            var areas = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "gaps.json")))!["areas"]!.AsArray();
            Assert.Equal("gap", (string?)areas[0]!["verdict"]);
            Assert.Equal("known", (string?)areas[1]!["verdict"]);
            Assert.Equal("answer of small", (string?)areas[0]!["probes"]![0]!["model_answer"]);
            Assert.Contains("| Weekday numbering | knowledge | 0.00 | 1.00 | gap |", File.ReadAllText(Path.Combine(outDir, "gaps.md")));

            Assert.NotNull(diagnosePrompt);
            Assert.Contains("STUDENT-WORK", diagnosePrompt);
            Assert.Contains("I think it is fine.", diagnosePrompt);
            // Nothing of the hidden tests or the reference solution: neither folder's text reaches the analyst.
            string task = Path.Combine(tasks, "business-days");
            foreach (string f in Directory.EnumerateFiles(Path.Combine(task, "hidden"), "*.cs", SearchOption.AllDirectories)
                         .Concat(Directory.EnumerateFiles(Path.Combine(task, "solution"), "*.cs", SearchOption.AllDirectories)))
            {
                string repo = Path.Combine(task, "repo", Path.GetRelativePath(Path.Combine(task, f.Contains("hidden") ? "hidden" : "solution"), f));
                foreach (string line in File.ReadAllLines(f).Select(l => l.Trim()).Where(l => l.Length > 40))
                {
                    if (!File.Exists(repo) || !File.ReadAllText(repo).Contains(line))
                    {
                        Assert.DoesNotContain(line, diagnosePrompt);
                    }
                }
            }
        }
        finally
        {
            await app.StopAsync();
            await app.DisposeAsync();
        }
    }

    [Fact]
    public void An_attempt_is_required()
    {
        var e = Assert.ThrowsAny<Exception>(() => SweGaps.Run(["--tasks", FindUp(Path.Combine("benchmarks", "swe")), "--task", "business-days"], Option, Has));
        Assert.Contains("--attempt", e.Message);
    }

    private static string? Option(string[] args, string name)
    {
        int i = Array.IndexOf(args, name);
        return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
    }

    private static bool Has(string[] args, string name) => args.Contains(name);

    private static string FindUp(string relative)
    {
        for (var d = new DirectoryInfo(AppContext.BaseDirectory); d is not null; d = d.Parent)
        {
            string p = Path.Combine(d.FullName, relative);
            if (Directory.Exists(p))
            {
                return p;
            }
        }
        throw new DirectoryNotFoundException(relative);
    }
}
