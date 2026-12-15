using System.Text.Json.Nodes;
using Amql.Cli;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// <c>swe-bench improve</c> (docs/swe-bench.md, "Improving until every task passes"): the improver's reply read, a
/// failed attempt summarised for it, training lines cut from a passed attempt, and the loop end to end against a
/// scripted OpenAI-compatible endpoint on a real task: round 1 fails, the improver writes a playbook, round 2 runs
/// with it in the system prompt and passes the hidden tests. On the CPU; no model.
/// </summary>
public sealed class SweImproveTests : IDisposable
{
    private readonly TempDir _work = new();

    public void Dispose() => _work.Dispose();

    [Fact]
    public void The_improvers_reply_is_read_from_a_fence_after_its_reasoning()
    {
        var a = SweImprove.Parse("<think>{not this}</think>Here it is:\n```json\n{\"analysis\": \"it never ran the tests\", \"playbook\": \"Run the tests.\"}\n```");
        Assert.Null(a.Error);
        Assert.Equal("Run the tests.", a.Playbook);
        Assert.Equal("it never ran the tests", a.Analysis);
        Assert.Null(a.EntailProgram);

        var b = SweImprove.Parse("""{"analysis":"loops","playbook":"x {y} \"z\"","entail":"program p\nstate x\n"}""");
        Assert.Equal("x {y} \"z\"", b.Playbook);
        Assert.Equal("program p\nstate x\n", b.EntailProgram);

        Assert.NotNull(SweImprove.Parse("I would suggest running the tests more.").Error);
        Assert.NotNull(SweImprove.Parse("{\"something\": 1}").Error);
        Assert.Equal(SweImprove.MaxPlaybook, SweImprove.Parse(new JsonObject { ["playbook"] = new string('a', 9000) }.ToJsonString()).Playbook!.Length);
    }

    private static JsonArray Transcript() => new(
        new JsonObject { ["role"] = "system", ["content"] = "sys" },
        new JsonObject { ["role"] = "user", ["content"] = "issue" },
        new JsonObject
        {
            ["role"] = "assistant", ["content"] = "Reading.",
            ["tool_calls"] = new JsonArray(new JsonObject
            {
                ["id"] = "c1", ["type"] = "function", ["function"] = new JsonObject { ["name"] = "read_file", ["arguments"] = """{"path":"src/A.cs"}""" },
            }),
        },
        new JsonObject { ["role"] = "tool", ["tool_call_id"] = "c1", ["content"] = "L1:abc│class A {}" },
        new JsonObject { ["role"] = "assistant", ["content"] = "I am done." });

    [Fact]
    public void A_failed_attempt_is_summarised_and_a_passed_one_gives_a_line_a_reply_with_calls()
    {
        var (steps, last) = SweImprove.Summarise(Transcript());
        Assert.Contains("read_file({\"path\":\"src/A.cs\"}) -> L1:abc│class A {}", steps);
        Assert.Contains("(no call) I am done.", steps);
        Assert.Equal("I am done.", last);

        var tools = new JsonArray(new JsonObject { ["type"] = "function" });
        var lines = SweImprove.TrainingLines("t", Transcript(), tools);
        var line = Assert.Single(lines);   // the closing reply made no call
        Assert.Equal("t-2", (string?)line["id"]);
        Assert.Equal(3, line["messages"]!.AsArray().Count);
        Assert.Equal("assistant", (string?)line["messages"]![2]!["role"]);
        Assert.Single(line["tools"]!.AsArray());

        string prompt = SweImprove.ImproverPrompt("Old lesson.", 2, 3, 4,
            [new SweImprove.FailedAttempt("task-a", "Fix it.", "fail_to_pass 0/2, pass_to_pass 1/1", null, "Partial", steps, last)],
            ["The last revision lowered the score."]);
        Assert.Contains("Round 2: 3 of 4 tasks resolved.", prompt);
        Assert.Contains("Old lesson.", prompt);
        Assert.Contains("## Failed: task-a", prompt);
        Assert.Contains("lowered the score", prompt);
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
    /// The model under test is scripted: it writes the reference fix only when its system prompt carries the lesson
    /// the improver gives, and otherwise answers without a tool. The improver (the same endpoint, as by default) gives
    /// that lesson. So round 1 fails, round 2 passes, and the run ends there with every task resolved.
    /// </summary>
    [Fact]
    public async Task The_loop_runs_improves_and_runs_again_until_every_task_passes()
    {
        string tasks = FindUp(Path.Combine("benchmarks", "swe"));
        string fix = File.ReadAllText(Path.Combine(tasks, "business-days", "solution", "src", "BusinessDays.cs"));
        const string Lesson = "Write the whole fixed file with create_file.";
        var seen = new List<string>();
        var app = WebApplication.CreateBuilder().Build();
        app.MapPost("/v1/chat/completions", async (HttpContext ctx) =>
        {
            var body = (await JsonNode.ParseAsync(ctx.Request.Body))!.AsObject();
            var messages = body["messages"]!.AsArray();
            string system = (string?)messages[0]!["content"] ?? "";
            JsonObject message;
            if (system.StartsWith("You improve a coding agent", StringComparison.Ordinal))
            {
                lock (seen) seen.Add("improver");
                Assert.Contains("## Failed: business-days", (string?)messages[1]!["content"]);
                message = new JsonObject
                {
                    ["role"] = "assistant",
                    ["content"] = new JsonObject { ["analysis"] = "it never edited the code", ["playbook"] = Lesson }.ToJsonString(),
                };
            }
            else if (system.Contains(Lesson) && !messages.Any(m => (string?)m!["role"] == "tool"))
            {
                Assert.Contains("Lessons from earlier attempts", system);
                lock (seen) seen.Add("fix");
                message = new JsonObject
                {
                    ["role"] = "assistant", ["content"] = "",
                    ["tool_calls"] = new JsonArray(new JsonObject
                    {
                        ["id"] = "c1", ["type"] = "function",
                        ["function"] = new JsonObject
                        {
                            ["name"] = "create_file",
                            ["arguments"] = new JsonObject { ["path"] = "src/BusinessDays.cs", ["content"] = fix, ["overwrite"] = true }.ToJsonString(),
                        },
                    }),
                };
            }
            else
            {
                lock (seen) seen.Add("idle");
                message = new JsonObject { ["role"] = "assistant", ["content"] = "I think it is fine." };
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
            string[] args = ["--endpoint", url + "/v1", "--model", "m", "--tasks", tasks, "--task", "business-days", "--rounds", "3",
                "--out", outDir, "--quiet"];
            int exit = await Task.Run(() => SweImprove.Run(args, Option, Has));
            Assert.Equal(0, exit);
            var report = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "improve.json")))!;
            Assert.True((bool?)report["done"]);
            var rounds = report["rounds"]!.AsArray();
            Assert.Equal(2, rounds.Count);
            Assert.Equal(0, (int?)rounds[0]!["resolved"]);
            Assert.Equal("it never edited the code", (string?)rounds[0]!["improvement"]!["analysis"]);
            Assert.Equal(1, (int?)rounds[1]!["resolved"]);
            Assert.Equal(Lesson, (string?)rounds[1]!["playbook"]);
            Assert.Equal(Lesson, File.ReadAllText(Path.Combine(outDir, "playbook-best.md")));
            Assert.Equal(1, seen.Count(s => s == "improver"));
            Assert.True(File.Exists(Path.Combine(outDir, "round-2", "business-days", "messages.json")));
        }
        finally
        {
            await app.StopAsync();
            await app.DisposeAsync();
        }
    }

    /// <summary>
    /// A teacher: the model under test never edits; the teacher model resolves the task once, and its replies are
    /// what the LoRA run is given. The scripted server refuses the run itself, so no adapter is loaded.
    /// </summary>
    [Fact]
    public async Task A_teachers_passed_attempt_is_the_lora_runs_training_data()
    {
        string tasks = FindUp(Path.Combine("benchmarks", "swe"));
        string fix = File.ReadAllText(Path.Combine(tasks, "business-days", "solution", "src", "BusinessDays.cs"));
        int teacherConversations = 0;
        int streamed = 0;
        int reasoningReturned = 0;
        string? data = null;
        var app = WebApplication.CreateBuilder().Build();
        app.MapPut("/amql/adapter-runs/{name}/input/{file}", async (HttpContext ctx, string file) =>
        {
            using var reader = new StreamReader(ctx.Request.Body);
            string text = await reader.ReadToEndAsync();
            if (file == "data.jsonl") data = text;
            return Results.Ok();
        });
        app.MapPost("/amql/adapter-runs/{name}", () => Results.BadRequest("no training here"));
        app.MapPost("/v1/chat/completions", async (HttpContext ctx) =>
        {
            var body = (await JsonNode.ParseAsync(ctx.Request.Body))!.AsObject();
            var messages = body["messages"]!.AsArray();
            string system = (string?)messages[0]!["content"] ?? "";
            if ((string?)body["model"] == "teacher" && messages.Any(m => (string?)m!["reasoning_content"] == "I will write the file."))
            {
                Interlocked.Increment(ref reasoningReturned);
            }
            JsonObject message;
            if (system.StartsWith("You improve a coding agent", StringComparison.Ordinal))
            {
                message = new JsonObject { ["role"] = "assistant", ["content"] = new JsonObject { ["analysis"] = "none" }.ToJsonString() };
            }
            else if ((string?)body["model"] == "teacher" && !messages.Any(m => (string?)m!["role"] == "tool"))
            {
                Interlocked.Increment(ref teacherConversations);
                message = new JsonObject
                {
                    ["role"] = "assistant", ["content"] = "",
                    ["tool_calls"] = new JsonArray(new JsonObject
                    {
                        ["id"] = "c1", ["type"] = "function",
                        ["function"] = new JsonObject
                        {
                            ["name"] = "create_file",
                            ["arguments"] = new JsonObject { ["path"] = "src/BusinessDays.cs", ["content"] = fix, ["overwrite"] = true }.ToJsonString(),
                        },
                    }),
                };
            }
            else
            {
                message = new JsonObject { ["role"] = "assistant", ["content"] = "I think it is fine." };
            }
            if (body["stream"]?.GetValue<bool>() == true)
            {
                // The teacher is asked for a stream: the same message in pieces, a call's arguments split in two.
                Interlocked.Increment(ref streamed);
                var chunks = new List<JsonObject>();
                if (message["tool_calls"] is JsonArray calls)
                {
                    // A key written twice, as a model sometimes does: the last one counts.
                    string arguments = "{\"path\":\"src/Wrong.cs\"," + ((string)calls[0]!["function"]!["arguments"]!)[1..];
                    JsonObject Piece(string? id, string? name, string text) => new()
                    {
                        ["tool_calls"] = new JsonArray(new JsonObject
                        {
                            ["index"] = 0, ["id"] = id, ["function"] = new JsonObject { ["name"] = name, ["arguments"] = text },
                        }),
                    };
                    chunks.Add(new JsonObject { ["reasoning_content"] = "I will write the file." });
                    chunks.Add(Piece("c1", "create_file", arguments[..(arguments.Length / 2)]));
                    chunks.Add(Piece(null, null, arguments[(arguments.Length / 2)..]));
                }
                else
                {
                    chunks.Add(new JsonObject { ["content"] = (string?)message["content"] });
                }
                ctx.Response.ContentType = "text/event-stream";
                foreach (var delta in chunks)
                {
                    await ctx.Response.WriteAsync("data: " + new JsonObject
                    {
                        ["choices"] = new JsonArray(new JsonObject { ["index"] = 0, ["delta"] = delta }),
                    }.ToJsonString() + "\n\n");
                }
                await ctx.Response.WriteAsync("data: " + new JsonObject
                {
                    ["choices"] = new JsonArray(new JsonObject { ["index"] = 0, ["delta"] = new JsonObject(), ["finish_reason"] = "stop" }),
                    ["usage"] = new JsonObject { ["prompt_tokens"] = 1, ["completion_tokens"] = 1 },
                }.ToJsonString() + "\n\ndata: [DONE]\n\n");
                return Results.Empty;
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
            string[] args = ["--endpoint", url + "/v1", "--model", "m", "--tasks", tasks, "--task", "business-days", "--rounds", "3",
                "--improve", "playbook,lora", "--teacher-endpoint", url + "/v1", "--teacher-model", "teacher", "--out", outDir, "--quiet"];
            int exit = await Task.Run(() => SweImprove.Run(args, Option, Has));
            Assert.Equal(1, exit);
            var rounds = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "improve.json")))!["rounds"]!.AsArray();
            Assert.True((bool?)rounds[0]!["teacher"]![0]!["Resolved"] ?? (bool?)rounds[0]!["teacher"]![0]!["resolved"]);
            Assert.Null(rounds[1]!["teacher"]);
            Assert.Equal(1, teacherConversations);
            Assert.True(streamed >= 2, "the teacher is asked for streamed replies");
            Assert.NotNull(data);
            Assert.Contains("create_file", data);
            Assert.Contains("business-days", data);
            Assert.True(File.Exists(Path.Combine(outDir, "teacher", "business-days", "messages.json")));
            // The reasoning stays on the turn it came with: sent back on the next request, and kept in the transcript.
            Assert.True(reasoningReturned >= 1, "the reasoning goes back with its turn");
            Assert.Contains("I will write the file.", File.ReadAllText(Path.Combine(outDir, "teacher", "business-days", "messages.json")));
        }
        finally
        {
            await app.StopAsync();
            await app.DisposeAsync();
        }
    }

    [Fact]
    public void A_teacher_needs_a_model_and_the_lora_kind()
    {
        string tasks = FindUp(Path.Combine("benchmarks", "swe"));
        Assert.Contains("--teacher-model", Assert.ThrowsAny<Exception>(() =>
            SweImprove.Run(["--teacher-endpoint", "http://x/v1", "--tasks", tasks], Option, Has)).Message);
        Assert.Contains("lora", Assert.ThrowsAny<Exception>(() =>
            SweImprove.Run(["--teacher-endpoint", "http://x/v1", "--teacher-model", "t", "--tasks", tasks], Option, Has)).Message);
    }

    [Fact]
    public void An_unknown_improvement_kind_is_refused()
    {
        var e = Assert.ThrowsAny<Exception>(() => SweImprove.Run(["--improve", "playbook,magic", "--tasks", FindUp(Path.Combine("benchmarks", "swe"))], Option, Has));
        Assert.Contains("magic", e.Message);
    }

    private static string? Option(string[] args, string name)
    {
        int i = Array.IndexOf(args, name);
        return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
    }

    private static bool Has(string[] args, string name) => args.Contains(name);
}
