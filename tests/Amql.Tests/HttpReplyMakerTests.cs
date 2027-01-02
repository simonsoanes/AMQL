using System.Collections.Concurrent;
using System.Text.Json.Nodes;
using Amql.Cli;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// <c>drafter replies --server</c> (<see cref="HttpReplyMaker"/>): what it asks a running server, how it reads the answer
/// into exact tokens, and when it gives way to other traffic, against a made-up server on the loopback (CPU only).
/// </summary>
public sealed class HttpReplyMakerTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private static string Chat => Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny");

    private static readonly IReadOnlySet<int> Stops = DrafterJob.StopTokens(Chat);

    /// <summary>A server that renders the user message with the fixture's template, draws a reply from the request's
    /// seed, and answers as the chat route does with token ids; its status lists <see cref="Others"/> as in flight.</summary>
    private sealed class FakeServer : IAsyncDisposable
    {
        private readonly WebApplication _app;
        public ConcurrentQueue<(JsonObject Body, Dictionary<string, string> Headers, DateTime At)> Asked { get; } = new();
        public volatile int Others;
        public Func<int, int>? PromptCount { get; init; }
        /// <summary>How the stop token is answered: "counted" (given back and counted), "extra" (given back, not counted),
        /// "hidden" (neither).</summary>
        public string StopForm { get; init; } = "counted";
        public TaskCompletionSource? Hold { get; set; }
        public int Aborted;
        public string Url { get; }

        public FakeServer()
        {
            var builder = WebApplication.CreateSlimBuilder();
            builder.Logging.ClearProviders();
            _app = builder.Build();
            _app.Urls.Add("http://127.0.0.1:0");
            var render = DrafterJob.Prompter(Chat);
            _app.MapGet("/amql/status", () => Results.Json(new JsonObject
            {
                ["active"] = new JsonArray(Enumerable.Range(0, Others).Select(_ => (JsonNode?)new JsonObject
                {
                    ["method"] = "POST", ["path"] = "/v1/chat/completions", ["client_request_id"] = null,
                }).Append(new JsonObject { ["method"] = "GET", ["path"] = "/amql/status" }).ToArray()),
            }));
            _app.MapPost("/v1/chat/completions", async (HttpContext ctx) =>
            {
                var body = (await JsonNode.ParseAsync(ctx.Request.Body))!.AsObject();
                Asked.Enqueue((body, ctx.Request.Headers.ToDictionary(h => h.Key, h => h.Value.ToString(), StringComparer.OrdinalIgnoreCase), DateTime.UtcNow));
                if (Hold is { } hold)
                {
                    try
                    {
                        await hold.Task.WaitAsync(ctx.RequestAborted);
                    }
                    catch (OperationCanceledException)
                    {
                        Interlocked.Increment(ref Aborted);
                        return Results.Empty;
                    }
                }
                string user = body["messages"]![0]!["content"]!.GetValue<string>();
                int promptTokens = render(user).Length;
                var (ids, stopped) = Reply(body["seed"]!.GetValue<int>(), body["max_tokens"]!.GetValue<int>());
                var given = StopForm == "hidden" && stopped ? ids[..^1] : ids;
                int reported = StopForm == "extra" && stopped ? ids.Length - 1 : given.Length;
                return Results.Json(new JsonObject
                {
                    ["choices"] = new JsonArray(new JsonObject
                    {
                        ["message"] = new JsonObject { ["role"] = "assistant", ["content"] = "…" },
                        ["logprobs"] = new JsonObject
                        {
                            ["content"] = new JsonArray(given.Select(t => (JsonNode?)new JsonObject { ["token"] = $"token_id:{t}", ["logprob"] = 0.0 }).ToArray()),
                        },
                        ["finish_reason"] = stopped ? "stop" : "length",
                    }),
                    ["usage"] = new JsonObject { ["prompt_tokens"] = PromptCount?.Invoke(promptTokens) ?? promptTokens, ["completion_tokens"] = reported },
                });
            });
            _app.StartAsync().GetAwaiter().GetResult();
            Url = _app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        }

        /// <summary>The reply for a seed: up to the room, ending on the fixture's stop token when it ends short.</summary>
        public static (int[] Ids, bool Stopped) Reply(int seed, int room)
        {
            var rng = new Random(seed);
            int length = 1 + rng.Next(room);
            var ids = Enumerable.Range(0, length).Select(_ => 100 + rng.Next(100)).ToList();
            bool stopped = length < room;
            if (stopped)
            {
                ids.Add(Stops.Min());
            }
            return ([.. ids], stopped);
        }

        public async ValueTask DisposeAsync() => await _app.DisposeAsync();
    }

    private (string Data, string Held) Inputs()
    {
        string data = Path.Combine(_dir.Path, "data.jsonl"), held = Path.Combine(_dir.Path, "held.txt");
        File.WriteAllLines(data, Enumerable.Range(0, 10).Select(i => new JsonObject
        {
            ["messages"] = new JsonArray(
                new JsonObject { ["role"] = "user", ["content"] = $"question {i}: what is {i} plus {i + 2}?" },
                new JsonObject { ["role"] = "assistant", ["content"] = "an answer" }),
        }.ToJsonString()));
        File.WriteAllLines(held, ["question 4: what is 4 plus 6?"]);
        return (data, held);
    }

    private int Run(FakeServer server, string outPath, params string[] more)
    {
        var (data, held) = Inputs();
        return ReplyMaking.Run(["drafter", "replies", Chat, "--out", outPath, "--data", data, "--held-out", held, "--held", "1",
            "--batch", "2", "--temperatures", "0,0.8", "--max-tokens", "20", "--seed", "3", "--server", server.Url, "--model", "m", .. more]);
    }

    private static Dictionary<long, JsonObject> Rows(string path) => File.ReadLines(path)
        .Select(l => JsonNode.Parse(l)!.AsObject()).ToDictionary(o => o["index"]!.GetValue<long>());

    private static int[] Ints(JsonNode? a) => a!.AsArray().Select(x => x!.GetValue<int>()).ToArray();

    [Fact]
    public async Task Replies_Asked_Of_A_Server_Are_Written_With_Its_Exact_Tokens_And_Every_Extra_Off()
    {
        await using var server = new FakeServer();
        string outPath = Path.Combine(_dir.Path, "r", "replies.jsonl");
        string keyVariable = "AMQL_TEST_KEY_" + Guid.NewGuid().ToString("N")[..8];
        Environment.SetEnvironmentVariable(keyVariable, "secret-for-test");
        try
        {
            Assert.Equal(0, Run(server, outPath, "--api-key-env", keyVariable));
        }
        finally
        {
            Environment.SetEnvironmentVariable(keyVariable, null);
        }
        var rows = Rows(outPath);
        Assert.Equal(9, rows.Count);   // ten records less the one held out
        var render = DrafterJob.Prompter(Chat);
        foreach (var (index, row) in rows)
        {
            double temperature = index % 2 == 0 ? 0.0 : 0.8;
            string user = row["messages"]![0]!["content"]!.GetValue<string>();
            Assert.Equal(render(user), Ints(row[DrafterJob.PromptTokensField]));
            var (ids, stopped) = FakeServer.Reply(ReplyMaking.SeedFor(3, index, temperature), 20);
            Assert.Equal(ids, Ints(row[DrafterJob.ReplyTokensField]));
            Assert.Equal(stopped, row["stopped"]!.GetValue<bool>());
            Assert.Equal(temperature, row["temperature"]!.GetValue<double>());
        }
        Assert.Equal(9, server.Asked.Count);
        string? tag = null;
        foreach (var (body, headers, _) in server.Asked)
        {
            Assert.Equal("m", body["model"]!.GetValue<string>());
            Assert.Single(body["messages"]!.AsArray());
            Assert.Equal(1, body["top_p"]!.GetValue<double>());
            Assert.Equal(0, body["top_k"]!.GetValue<int>());
            Assert.True(body["logprobs"]!.GetValue<bool>());
            Assert.True(body["return_tokens_as_token_ids"]!.GetValue<bool>());
            Assert.Equal(0, body["chat_template_kwargs"]!["thinking_budget"]!.GetValue<int>());
            Assert.False(body["chat_template_kwargs"]!["enable_thinking"]!.GetValue<bool>());
            Assert.Empty(body["amql"]!["entail"]!.AsArray());
            Assert.False(body["amql"]!["keep_defaults"]!.GetValue<bool>());
            Assert.Equal("Bearer secret-for-test", headers["Authorization"]);
            tag ??= headers["X-Request-Id"];
            Assert.StartsWith("amql-drafter-replies-", tag);
            Assert.Equal(tag, headers["X-Request-Id"]);
            Assert.Equal(tag, headers["X-Session-Id"]);
        }
        Assert.Contains("server model m", File.ReadAllText(outPath + ".job.json"));
        // The next sitting asks for nothing already made.
        Assert.Equal(0, Run(server, outPath));
        Assert.Equal(9, server.Asked.Count);
    }

    [Fact]
    public async Task A_Server_That_Renders_The_Prompt_Otherwise_Stops_The_Job_And_Nothing_Is_Written()
    {
        await using var server = new FakeServer { PromptCount = n => n + 1 };
        string outPath = Path.Combine(_dir.Path, "other.jsonl");
        Assert.NotEqual(0, Run(server, outPath));
        Assert.False(File.Exists(outPath) && File.ReadLines(outPath).Any());
        // A local guard makes no sense beside --server.
        Assert.NotEqual(0, Run(server, Path.Combine(_dir.Path, "g.jsonl"), "--card-limit-gb", "27"));
    }

    [Theory]
    [InlineData("counted")]
    [InlineData("extra")]
    [InlineData("hidden")]
    public async Task The_Stop_Token_Is_Kept_However_The_Server_Counts_It(string form)
    {
        await using var server = new FakeServer { StopForm = form };
        string outPath = Path.Combine(_dir.Path, $"{form}.jsonl");
        Assert.Equal(0, Run(server, outPath));
        var rows = Rows(outPath);
        Assert.Equal(9, rows.Count);
        // The fixture has one stop token, so a reply that ended on it without giving it back still ends on it.
        Assert.Single(Stops);
        foreach (var (index, row) in rows)
        {
            var (ids, _) = FakeServer.Reply(ReplyMaking.SeedFor(3, index, index % 2 == 0 ? 0.0 : 0.8), 20);
            Assert.Equal(ids, Ints(row[DrafterJob.ReplyTokensField]));
        }
    }

    private static JsonObject Completion(int promptTokens, int[] ids, int reported, string finish) => new()
    {
        ["choices"] = new JsonArray(new JsonObject
        {
            ["logprobs"] = new JsonObject { ["content"] = new JsonArray(ids.Select(t => (JsonNode?)new JsonObject { ["token"] = $"token_id:{t}" }).ToArray()) },
            ["finish_reason"] = finish,
        }),
        ["usage"] = new JsonObject { ["prompt_tokens"] = promptTokens, ["completion_tokens"] = reported },
    };

    [Fact]
    public void A_Reply_Is_Taken_Only_When_Its_Tokens_Are_Known_Exactly()
    {
        var p = new ReplyPrompt(7, [1, 2, 3], 5, 0, "q");
        IReadOnlySet<int> one = new HashSet<int> { 9 }, two = new HashSet<int> { 9, 8 };
        Assert.Equal([4, 5, 9], HttpReplyMaker.Read(Completion(3, [4, 5, 9], 3, "stop"), p, one, out _)!.Value.Reply);
        Assert.Equal([4, 5, 9], HttpReplyMaker.Read(Completion(3, [4, 5, 9], 2, "stop"), p, one, out _)!.Value.Reply);
        Assert.Equal([4, 5, 9], HttpReplyMaker.Read(Completion(3, [4, 5], 2, "stop"), p, one, out _)!.Value.Reply);
        var full = HttpReplyMaker.Read(Completion(3, [4, 5, 6, 7, 1], 5, "length"), p, two, out _)!.Value;
        Assert.False(full.Stopped);
        // Dropped: a hidden stop where the model has two, ids short of the count, a finish that is neither.
        Assert.Null(HttpReplyMaker.Read(Completion(3, [4, 5], 2, "stop"), p, two, out string? why));
        Assert.Contains("more than one", why);
        Assert.Null(HttpReplyMaker.Read(Completion(3, [4, 5], 4, "length"), p, one, out why));
        Assert.Null(HttpReplyMaker.Read(Completion(3, [4, 5], 2, "tool_calls"), p, one, out _));
        // Refused: another prompt, no ids.
        Assert.Throws<InvalidDataException>(() => HttpReplyMaker.Read(Completion(4, [4], 1, "length"), p, one, out _));
        var bare = Completion(3, [4], 1, "length");
        bare["choices"]![0]!["logprobs"] = null;
        Assert.Throws<InvalidDataException>(() => HttpReplyMaker.Read(bare, p, one, out _));
    }

    [Fact]
    public void Only_Other_Clients_Posts_Count_As_Traffic()
    {
        var status = JsonNode.Parse("""
            {"active": [
              {"method": "GET", "path": "/amql/status"},
              {"method": "POST", "path": "/v1/chat/completions", "client_request_id": "mine"},
              {"method": "POST", "path": "/v1/chat/completions", "client_request_id": null},
              {"method": "POST", "path": "/v1/embeddings", "client_request_id": "someone"}
            ]}
            """);
        Assert.Equal(2, HttpReplyMaker.Others(status, "mine"));
        Assert.Equal(0, HttpReplyMaker.Others(JsonNode.Parse("""{"active": []}"""), "mine"));
    }

    private static List<ReplyPrompt> Prompts(int n)
    {
        var render = DrafterJob.Prompter(Chat);
        return Enumerable.Range(0, n).Select(i => new ReplyPrompt(i, render($"question {i}"), 8, 0, $"question {i}")).ToList();
    }

    private static HttpReplyMaker Maker(FakeServer server, bool cancelRunning) =>
        new([(server.Url, HttpReplyMaker.Client(server.Url, null))], "m", thinking: false, Stops,
            new HttpReplyOptions("mine", "mine", Yield: true, CancelRunning: cancelRunning, Poll: TimeSpan.FromMilliseconds(50)));

    [Fact]
    public async Task No_Reply_Is_Started_While_Another_Client_Is_Served()
    {
        await using var server = new FakeServer { Others = 1 };
        using var maker = Maker(server, cancelRunning: false);
        var freed = DateTime.MinValue;
        var release = Task.Run(async () =>
        {
            await Task.Delay(800);
            freed = DateTime.UtcNow;
            server.Others = 0;
        });
        var made = maker.Make(Prompts(4), 2, 1, CancellationToken.None).ToList();
        await release;
        Assert.Equal(4, made.Count);
        Assert.All(server.Asked, a => Assert.True(a.At >= freed, $"asked at {a.At:O}, freed at {freed:O}"));
    }

    [Fact]
    public async Task Replies_Broken_Off_For_Another_Client_Are_Asked_Again_Once_It_Has_Gone()
    {
        await using var server = new FakeServer { Hold = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously) };
        using var maker = Maker(server, cancelRunning: true);
        var traffic = Task.Run(async () =>
        {
            while (server.Asked.Count < 2)
            {
                await Task.Delay(20);
            }
            server.Others = 1;   // another client arrives while two replies run
            while (Volatile.Read(ref server.Aborted) < 2)
            {
                await Task.Delay(20);
            }
            server.Hold = null;
            server.Others = 0;
        });
        var made = maker.Make(Prompts(3), 2, 1, CancellationToken.None).ToList();
        await traffic;
        Assert.Equal([0L, 1L, 2L], made.Select(r => r.Index).Order());
        Assert.Equal(2, maker.Interrupted);
        foreach (var r in made)
        {
            Assert.Equal(FakeServer.Reply(ReplyMaking.SeedFor(1, r.Index, 0), 8).Ids, r.Reply);
        }
    }
}
