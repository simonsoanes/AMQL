using System.Text.Json.Nodes;
using Amql.Cli;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

public sealed class SweBenchTests : IDisposable
{
    private readonly TempDir _work = new();

    public void Dispose() => _work.Dispose();

    /// <summary>
    /// A server that keeps a conversation's state reuses it only while the next request starts with the last one.
    /// So every request must repeat the one before it message for message and add to its end: the system prompt
    /// stays as it is when the model writes a task list (the list goes on the newest tool result), and a turn's
    /// reasoning stays on it. The share of prompt tokens the server reused is in the report.
    /// </summary>
    [Fact]
    public async Task Each_request_repeats_the_last_and_adds_to_its_end()
    {
        string tasks = FindUp(Path.Combine("benchmarks", "swe"));
        var requests = new List<JsonArray>();
        var app = WebApplication.CreateBuilder().Build();
        app.MapPost("/v1/chat/completions", async (HttpContext ctx) =>
        {
            var body = (await JsonNode.ParseAsync(ctx.Request.Body))!.AsObject();
            if (((string?)body["messages"]![0]!["content"] ?? "").StartsWith("You improve a coding agent", StringComparison.Ordinal))
            {
                return Results.Json(new JsonObject
                {
                    ["choices"] = new JsonArray(new JsonObject
                    {
                        ["index"] = 0, ["finish_reason"] = "stop",
                        ["message"] = new JsonObject { ["role"] = "assistant", ["content"] = new JsonObject { ["analysis"] = "none" }.ToJsonString() },
                    }),
                    ["usage"] = new JsonObject { ["prompt_tokens"] = 1, ["completion_tokens"] = 1 },
                });
            }
            int turn;
            lock (requests)
            {
                requests.Add(body["messages"]!.DeepClone().AsArray());
                turn = requests.Count;
            }
            JsonObject Call(string name, JsonObject arguments) => new()
            {
                ["role"] = "assistant", ["content"] = "", ["reasoning_content"] = $"Thinking at turn {turn}.",
                ["tool_calls"] = new JsonArray(new JsonObject
                {
                    ["id"] = $"c{turn}", ["type"] = "function",
                    ["function"] = new JsonObject { ["name"] = name, ["arguments"] = arguments.ToJsonString() },
                }),
            };
            JsonObject Listed(string status) => new()
            {
                ["tasks"] = new JsonArray(new JsonObject { ["id"] = "1", ["content"] = "Read the code", ["status"] = status }),
            };
            var message = turn switch
            {
                1 => Call("update_task_list", Listed("in_progress")),
                2 => Call("list_directory", new JsonObject { ["path"] = "/repo" }),
                3 => Call("update_task_list", Listed("completed")),
                4 => Call("list_directory", new JsonObject { ["path"] = "/repo/src" }),
                _ => new JsonObject { ["role"] = "assistant", ["content"] = "Nothing more to do." },
            };
            return Results.Json(new JsonObject
            {
                ["choices"] = new JsonArray(new JsonObject { ["index"] = 0, ["message"] = message, ["finish_reason"] = "stop" }),
                ["usage"] = new JsonObject
                {
                    ["prompt_tokens"] = 100, ["completion_tokens"] = 1,
                    ["prompt_tokens_details"] = new JsonObject { ["cached_tokens"] = turn == 1 ? 0 : 90 },
                },
            });
        });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        try
        {
            string outDir = Path.Combine(_work.Path, "out");
            // The harness is reached through the improve loop, one round of it.
            string[] args = ["--endpoint", url + "/v1", "--model", "m", "--tasks", tasks, "--task", "business-days", "--rounds", "1", "--out", outDir, "--quiet"];
            await Task.Run(() => SweImprove.Run(args, Option, Has));
            Assert.True(requests.Count >= 5);
            for (int r = 1; r < requests.Count; r++)
            {
                var before = requests[r - 1];
                var now = requests[r];
                Assert.True(now.Count > before.Count, $"request {r + 1} adds to the conversation");
                for (int i = 0; i < before.Count; i++)
                {
                    Assert.True(JsonNode.DeepEquals(before[i], now[i]), $"request {r + 1} changed message {i}, which request {r} had sent");
                }
            }
            var last = requests[^1];
            Assert.DoesNotContain("Your task list", (string?)last[0]!["content"]);
            Assert.Contains(last, m => (string?)m!["role"] == "tool" && ((string?)m["content"])!.Contains("Your task list:\n- [in_progress] 1"));
            Assert.Contains(last, m => (string?)m!["role"] == "tool" && ((string?)m["content"])!.Contains("- [completed] 1"));
            Assert.Contains(last, m => (string?)m!["reasoning_content"] == "Thinking at turn 2.");
            var result = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "improve.json")))!["rounds"]![0]!["results"]![0]!;
            Assert.Equal(90L * (requests.Count - 1), (long)result["CachedTokens"]!);
        }
        finally
        {
            await app.StopAsync();
            await app.DisposeAsync();
        }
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

    private static string? Option(string[] args, string name)
    {
        int i = Array.IndexOf(args, name);
        return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
    }

    private static bool Has(string[] args, string name) => args.Contains(name);
}
