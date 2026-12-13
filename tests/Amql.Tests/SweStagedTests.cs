using System.Text.Json.Nodes;
using Amql.Bench;
using Amql.Cli;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// Staged swe-bench attempts (docs/swe-bench.md, "Staged attempts"): the plan read from a survey's answer, the
/// harness's judgement of an item's work by the workspace's own tests, what an item's conversation is told, and an
/// attempt end to end against a scripted endpoint on a real task. On the CPU; no model.
/// </summary>
public sealed class SweStagedTests : IDisposable
{
    private readonly TempDir _work = new();

    public void Dispose() => _work.Dispose();

    [Fact]
    public void A_plan_is_read_from_the_surveys_answer_and_cut_to_the_most_items_allowed()
    {
        var plan = SweStaged.ParsePlan("""
            <think>{"items":[{"goal":"not this"}]}</think>Here is the plan:
            ```json
            {"items":[{"id":"gcd","goal":"Modular GCD","spec":"docs/SPEC.md 2","files":["src/Gcd.cs","src/Mod.cs"],"check":"tests"},
                      {"goal":"Roots"},{"id":"gcd","goal":"Again"},{"id":"empty","goal":" "},{"id":"late","goal":"Past the limit"}]}
            ```
            """, 3);
        Assert.Equal(["gcd", "item-2", "gcd-2"], plan.Select(p => p.Id));
        Assert.Equal("src/Gcd.cs, src/Mod.cs", plan[0].Files);
        Assert.Equal("later", plan[0].State);
        Assert.Empty(SweStaged.ParsePlan("I would start with the parser.", 12));
        Assert.Empty(SweStaged.ParsePlan("""{"items":"all of it"}""", 12));
    }

    [Fact]
    public void Work_is_thrown_away_when_it_does_not_build_or_fails_a_test_that_passed()
    {
        var before = new SweStaged.Judgement(true, null, ["A", "B"], [("C", "expected 1")]);
        Assert.Null(new SweStaged.Judgement(true, null, ["A", "B", "C"], []).Refusal(before));
        // A test that failed before may go on failing, and a new failing test is the item's own.
        Assert.Null(new SweStaged.Judgement(true, null, ["A", "B"], [("C", "expected 1"), ("D", "new")]).Refusal(before));
        Assert.Contains("B (expected 2", new SweStaged.Judgement(true, null, ["A", "C"], [("B", "expected 2")]).Refusal(before));
        Assert.Contains("B (removed)", new SweStaged.Judgement(true, null, ["A"], []).Refusal(before));
        Assert.Contains("not building: X.cs(1,1)", new SweStaged.Judgement(false, "X.cs(1,1): error", [], []).Refusal(before));
        Assert.Contains("2 of its tests pass, 1 fail:\n- C: expected 1", before.Describe());
    }

    [Fact]
    public void A_workspaces_own_tests_are_judged_in_the_sandbox()
    {
        var files = new VirtualFileSystem();
        files.Write("src/A.cs", "public static class A { public static int One() => 1; }");
        files.Write("tests/T.cs", """
            using Xunit;
            public class T
            {
                [Fact] public void Right() => Assert.Equal(1, A.One());
                [Fact] public void Wrong() => Assert.Equal(2, A.One());
            }
            """);
        var judged = SweStaged.Judge(files);
        Assert.True(judged.Built);
        Assert.Equal(["T.Right"], judged.Passed);
        Assert.Equal("T.Wrong", Assert.Single(judged.Failed).Name);
        files.Write("src/A.cs", "public static class A { public static int One() => ; }");
        Assert.False(SweStaged.Judge(files).Built);
    }

    [Fact]
    public void An_item_is_told_the_plan_its_place_the_state_and_what_earlier_items_handed_on()
    {
        var plan = new List<SweStaged.Item>
        {
            new("lex", "Tokens", null, null, null) { State = "done", Note = "Token is a record struct." },
            new("parse", "Parser", "docs/SPEC.md 3", "src/Parser.cs", "ParserTests"),
            new("eval", "Evaluator", null, null, null),
        };
        string prompt = SweStaged.ItemPrompt("Fix the calculator.", plan, 1, "The workspace builds; 4 of its tests pass, 0 fail.", "it left the workspace not building: x");
        Assert.StartsWith("Fix the calculator.", prompt);
        Assert.Contains("- [done] lex: Tokens", prompt);
        Assert.Contains("- [now] parse: Parser", prompt);
        Assert.Contains("- [later] eval: Evaluator", prompt);
        Assert.Contains("Specification: docs/SPEC.md 3", prompt);
        Assert.Contains("- lex (done): Token is a record struct.", prompt);
        Assert.Contains("thrown away because it left the workspace not building: x", prompt);
        Assert.Contains("4 of its tests pass", prompt);
    }

    private static string FindUp(string relative)
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (Directory.Exists(Path.Combine(dir.FullName, relative)))
            {
                return Path.Combine(dir.FullName, relative);
            }
        }
        throw new DirectoryNotFoundException(relative);
    }

    /// <summary>
    /// The model is scripted. Its survey first tries to write a file (refused: a survey changes nothing), then plans
    /// two items. The first item's work does not build, twice, and is thrown away; the second writes the reference
    /// fix on the untouched workspace and is kept. The hidden tests then pass.
    /// </summary>
    [Fact]
    public async Task A_staged_attempt_plans_throws_away_work_that_breaks_the_build_and_keeps_work_that_does_not()
    {
        string tasks = FindUp(Path.Combine("benchmarks", "swe"));
        string fix = File.ReadAllText(Path.Combine(tasks, "business-days", "solution", "src", "BusinessDays.cs"));
        var seen = new List<string>();
        string fixPrompt = "";
        static JsonObject Call(string name, JsonObject arguments) => new()
        {
            ["role"] = "assistant", ["content"] = "",
            ["tool_calls"] = new JsonArray(new JsonObject
            {
                ["id"] = "c" + Guid.NewGuid().ToString("N")[..6], ["type"] = "function",
                ["function"] = new JsonObject { ["name"] = name, ["arguments"] = arguments.ToJsonString() },
            }),
        };
        var app = WebApplication.CreateBuilder().Build();
        app.MapPost("/v1/chat/completions", async (HttpContext ctx) =>
        {
            var body = (await JsonNode.ParseAsync(ctx.Request.Body))!.AsObject();
            var messages = body["messages"]!.AsArray();
            string user = (string?)messages[1]!["content"] ?? "";
            var results = messages.Where(m => (string?)m!["role"] == "tool").Select(m => (string?)m!["content"] ?? "").ToList();
            JsonObject message;
            if (user.Contains("# This step: survey and plan"))
            {
                Assert.DoesNotContain(body["tools"]!.AsArray(), t => (string?)t!["function"]!["name"] is "create_file" or "edit_file" or "run_terminal");
                if (results.Count == 0)
                {
                    lock (seen) seen.Add("survey-write");
                    message = Call("create_file", new JsonObject { ["path"] = "src/Extra.cs", ["content"] = "class Extra {}" });
                }
                else
                {
                    Assert.Contains("not available in this step", results[0]);
                    lock (seen) seen.Add("plan");
                    message = new JsonObject
                    {
                        ["role"] = "assistant",
                        ["content"] = """{"items":[{"id":"break","goal":"Rework the counting."},{"id":"fix","goal":"Weekends, the end date and holidays."}]}""",
                    };
                }
            }
            else if (user.Contains("# Your item now: break") && results.Count == 0)
            {
                lock (seen) seen.Add(user.Contains("thrown away because") ? "break-again" : "break");
                message = Call("create_file", new JsonObject { ["path"] = "src/BusinessDays.cs", ["content"] = "this is not C#", ["overwrite"] = true });
            }
            else if (user.Contains("# Your item now: fix") && results.Count == 0)
            {
                lock (seen) seen.Add("fix");
                fixPrompt = user;
                message = Call("create_file", new JsonObject { ["path"] = "src/BusinessDays.cs", ["content"] = fix, ["overwrite"] = true });
            }
            else
            {
                message = new JsonObject { ["role"] = "assistant", ["content"] = "That is all." };
            }
            return Results.Json(new JsonObject
            {
                ["choices"] = new JsonArray(new JsonObject { ["index"] = 0, ["message"] = message, ["finish_reason"] = "stop" }),
                ["usage"] = new JsonObject { ["prompt_tokens"] = 1, ["completion_tokens"] = 1 },
            });
        });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        try
        {
            string outDir = Path.Combine(_work.Path, "out");
            string[] args = ["--endpoint", url + "/v1", "--model", "m", "--tasks", tasks, "--task", "business-days", "--rounds", "1",
                "--out", outDir, "--quiet", "--staged", "--item-turns", "6"];
            int exit = await Task.Run(() => SweImprove.Run(args, Option, Has));
            Assert.Equal(0, exit);
            Assert.Equal(["survey-write", "plan", "break", "break-again", "fix"], seen);
            // The item after a failed one starts from the workspace as it was, and is told what happened.
            Assert.Contains("- [failed] break: Rework the counting.", fixPrompt);
            Assert.Contains("- break (failed): thrown away: it left the workspace not building", fixPrompt);
            Assert.Contains("The workspace builds; 2 of its tests pass, 0 fail.", fixPrompt);

            var result = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "improve.json")))!["rounds"]![0]!["results"]![0]!;
            Assert.True((bool?)result["Resolved"]);
            Assert.Equal("Staged 1/2", (string?)result["Completion"]);
            Assert.Equal(["src/BusinessDays.cs"], result["ChangedFiles"]!.AsArray().Select(f => (string?)f));
            string kept = Path.Combine(outDir, "round-1", "business-days");
            var plan = JsonNode.Parse(File.ReadAllText(Path.Combine(kept, "plan.json")))!.AsArray();
            Assert.Equal(["failed", "done"], plan.Select(p => (string?)p!["State"]));
            Assert.True(File.Exists(Path.Combine(kept, "stage-00-survey.json")));
            Assert.True(File.Exists(Path.Combine(kept, "stage-01-break-again.json")));
            Assert.True(File.Exists(Path.Combine(kept, "stage-02-fix.json")));
        }
        finally
        {
            await app.StopAsync();
            await app.DisposeAsync();
        }
    }

    [Fact]
    public void An_item_option_without_staged_is_refused()
    {
        var e = Assert.ThrowsAny<Exception>(() => SweImprove.Run(["--candidates", "3", "--tasks", FindUp(Path.Combine("benchmarks", "swe"))], Option, Has));
        Assert.Contains("--staged", e.Message);
    }

    private static string? Option(string[] args, string name)
    {
        int i = Array.IndexOf(args, name);
        return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
    }

    private static bool Has(string[] args, string name) => args.Contains(name);
}
