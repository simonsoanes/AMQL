using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Inference;
using Amql.Merge;
using Amql.Server;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// <c>drafter replies</c>: the job, resume and file code around the reply maker (CPU, a made-up maker through
/// <see cref="ReplyMaking.Open"/>); the served maker's seeds and batching (<see cref="ServedReplyMaker"/>, on the CPU
/// where there is no device, one reply at a time); and, with a CUDA device, greedy replies the same drafted and
/// undrafted, alone and several at once, on one container.
/// </summary>
[Collection("gpu")]
public sealed class DrafterRepliesTests(ITestOutputHelper output) : IDisposable
{
    private readonly Func<string, IReplyMaker>? _open = ReplyMaking.Open;
    private readonly TempDir _dir = new();

    public void Dispose()
    {
        ReplyMaking.Open = _open;
        _dir.Dispose();
    }

    /// <summary>Replies drawn from each prompt's own seed alone, given back in another order than asked, a batch at a
    /// time; <see cref="StopAfter"/> ends early as a stop does, with prompts taken and not answered.</summary>
    private sealed class Fake : IReplyMaker
    {
        public const int Stop = 349;
        public List<ReplyPrompt> Seen { get; } = [];
        public int Batch { get; private set; }
        public int? StopAfter { get; init; }
        public bool Disposed { get; private set; }
        public string Describe => "made up";

        public static int[] Reply(ReplyPrompt p, int seed)
        {
            var rng = new Random(ReplyMaking.SeedFor(seed, p.Index, p.Temperature));
            int length = 1 + rng.Next(p.MaxTokens);
            var tokens = Enumerable.Range(0, length).Select(_ => 100 + rng.Next(100)).ToArray();
            if (length < p.MaxTokens)
            {
                tokens[^1] = Stop;
            }
            return tokens;
        }

        public IEnumerable<MadeReply> Make(IEnumerable<ReplyPrompt> prompts, int batch, int seed, CancellationToken cancel)
        {
            Batch = batch;
            int given = 0;
            var held = new List<ReplyPrompt>();
            foreach (var p in prompts)
            {
                Seen.Add(p);
                held.Add(p);
                if (held.Count < batch)
                {
                    continue;
                }
                foreach (var q in Enumerable.Reverse(held))
                {
                    if (given++ == StopAfter)
                    {
                        yield break;
                    }
                    var r = Reply(q, seed);
                    yield return new MadeReply(q.Index, q.Prompt, r, r[^1] == Stop && r.Length < q.MaxTokens);
                }
                held.Clear();
            }
            foreach (var q in Enumerable.Reverse(held))
            {
                if (given++ == StopAfter)
                {
                    yield break;
                }
                var r = Reply(q, seed);
                yield return new MadeReply(q.Index, q.Prompt, r, r[^1] == Stop && r.Length < q.MaxTokens);
            }
        }

        public void Dispose() => Disposed = true;
    }

    private static string Chat => Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny");

    private (string Data, string Held) Inputs()
    {
        string data = Path.Combine(_dir.Path, "data.jsonl"), held = Path.Combine(_dir.Path, "held.txt");
        File.WriteAllLines(data, Enumerable.Range(0, 12).Select(i => new JsonObject
        {
            ["messages"] = new JsonArray(
                new JsonObject { ["role"] = "user", ["content"] = $"question {i}: what is {i} times {i + 1}?" },
                new JsonObject { ["role"] = "assistant", ["content"] = "an answer" }),
        }.ToJsonString()));
        File.WriteAllLines(held, ["question 3: what is 3 times 4?", "question 7: what is 7 times 8?"]);
        return (data, held);
    }

    private int Run(Fake? fake, string outPath, params string[] more)
    {
        ReplyMaking.Open = fake is null ? null : _ => fake;
        var (data, held) = Inputs();
        return ReplyMaking.Run(["drafter", "replies", Chat, "--out", outPath, "--data", data, "--held-out", held, "--held", "2",
            "--batch", "3", "--temperatures", "0,0.8", "--max-tokens", "20", .. more]);
    }

    private static Dictionary<long, JsonObject> Rows(string path) => File.ReadLines(path)
        .Select(l => JsonNode.Parse(l)!.AsObject()).ToDictionary(o => o["index"]!.GetValue<long>());

    private static int[] Ints(JsonNode? a) => a!.AsArray().Select(x => x!.GetValue<int>()).ToArray();

    [Fact]
    public void Replies_Are_Written_With_Their_Exact_Tokens_For_Every_Prompt_But_The_Held_Out_Ones()
    {
        string outPath = Path.Combine(_dir.Path, "r", "replies.jsonl");
        var fake = new Fake();
        Assert.Equal(0, Run(fake, outPath, "--seed", "5"));
        Assert.True(fake.Disposed);
        Assert.Equal(3, fake.Batch);
        var rows = Rows(outPath);
        Assert.Equal(10, rows.Count);   // twelve records less the two held out
        foreach (var p in fake.Seen)
        {
            var row = rows[p.Index];
            string user = row["messages"]![0]!["content"]!.GetValue<string>();
            Assert.DoesNotContain(user, File.ReadAllLines(Path.Combine(_dir.Path, "held.txt")));
            Assert.Equal(p.Prompt, Ints(row[DrafterJob.PromptTokensField]));
            Assert.Equal(Fake.Reply(p, 5), Ints(row[DrafterJob.ReplyTokensField]));
            Assert.Equal(p.Index % 2 == 0 ? 0.0 : 0.8, row["temperature"]!.GetValue<double>());
            Assert.Equal(p.Temperature, row["temperature"]!.GetValue<double>());
            Assert.Equal(row["stopped"]!.GetValue<bool>(), Ints(row[DrafterJob.ReplyTokensField])[^1] == Fake.Stop && Ints(row[DrafterJob.ReplyTokensField]).Length < 20);
            // drafter train --data reads the new file as it read the old.
            var made = DrafterJob.ReplyTokens(row.ToJsonString())!.Value;
            Assert.Equal(p.Prompt, made.Prompt);
        }
        Assert.Contains("served-pipeline", File.ReadAllText(outPath + ".job.json"));
    }

    [Fact]
    public void A_Stopped_Job_Carries_On_Where_It_Stopped_And_Makes_The_Same_Replies()
    {
        string whole = Path.Combine(_dir.Path, "whole.jsonl"), parts = Path.Combine(_dir.Path, "parts.jsonl");
        Assert.Equal(0, Run(new Fake(), whole));
        var first = new Fake { StopAfter = 4 };
        Assert.Equal(0, Run(first, parts));
        var firstMade = Rows(parts).Keys.ToHashSet();
        Assert.Equal(4, firstMade.Count);
        var second = new Fake();
        Assert.Equal(0, Run(second, parts));
        // The second sitting is asked only for what the first did not give back (taken but unanswered included).
        Assert.Equal(6, second.Seen.Count);
        Assert.DoesNotContain(second.Seen, p => firstMade.Contains(p.Index));
        var a = Rows(whole);
        var b = Rows(parts);
        Assert.Equal(a.Keys.Order(), b.Keys.Order());
        Assert.Equal(File.ReadLines(parts).Count(), b.Count);   // each record once
        foreach (var (index, row) in a)
        {
            Assert.Equal(Ints(row[DrafterJob.ReplyTokensField]), Ints(b[index][DrafterJob.ReplyTokensField]));
            Assert.Equal(Ints(row[DrafterJob.PromptTokensField]), Ints(b[index][DrafterJob.PromptTokensField]));
        }
        // Another seed is another job on the same file.
        Assert.NotEqual(0, Run(new Fake(), parts, "--seed", "2"));
    }

    [Fact]
    public void The_Held_Out_Replies_Are_The_Held_Out_Prompts_Greedy_Replies_In_Their_Order()
    {
        string outPath = Path.Combine(_dir.Path, "held-replies.jsonl");
        var fake = new Fake();
        ReplyMaking.Open = _ => fake;
        var (_, held) = Inputs();
        Assert.Equal(0, ReplyMaking.Run(["drafter", "replies", Chat, "--out", outPath, "--held-out", held, "--held", "2", "--held-out-only", "--max-tokens", "20"]));
        var rows = Rows(outPath);
        Assert.Equal([0L, 1L], rows.Keys.Order());
        Assert.Equal(File.ReadAllLines(held), rows.OrderBy(r => r.Key).Select(r => r.Value["messages"]![0]!["content"]!.GetValue<string>()));
        Assert.All(rows.Values, r => Assert.Equal(0.0, r["temperature"]!.GetValue<double>()));
        // Sampled held-out replies are refused.
        Assert.NotEqual(0, ReplyMaking.Run(["drafter", "replies", Chat, "--out", Path.Combine(_dir.Path, "x.jsonl"), "--held-out", held,
            "--held-out-only", "--temperature", "0.8"]));
    }

    [Fact]
    public void A_Token_Budget_Stops_Taking_Prompts_And_Plain_Amql_Cli_Makes_None()
    {
        string outPath = Path.Combine(_dir.Path, "budget.jsonl");
        var fake = new Fake();
        Assert.Equal(0, Run(fake, outPath, "--tokens", "1"));
        Assert.InRange(Rows(outPath).Count, 1, 3);   // the first batch was taken before any reply came back
        string none = Path.Combine(_dir.Path, "none.jsonl");
        Assert.NotEqual(0, Run(null, none));
        Assert.False(File.Exists(none) && new FileInfo(none).Length > 0);
    }

    [Fact]
    public void A_Prompts_Seed_Depends_On_The_Job_Seed_Its_Index_And_Its_Temperature_Alone()
    {
        int a = ReplyMaking.SeedFor(1, 42, 0.8);
        Assert.Equal(a, ReplyMaking.SeedFor(1, 42, 0.8));
        Assert.NotEqual(a, ReplyMaking.SeedFor(2, 42, 0.8));
        Assert.NotEqual(a, ReplyMaking.SeedFor(1, 43, 0.8));
        Assert.NotEqual(a, ReplyMaking.SeedFor(1, 42, 0.0));
        Assert.True(a >= 0);
    }

    private static List<ReplyPrompt> ServedPrompts(double temperature) => Enumerable.Range(0, 5)
        .Select(i => new ReplyPrompt(10 + i, Enumerable.Range(0, 4 + i).Select(k => 20 + (i * 7 + k * 5) % 200).ToArray(), 6 + i, temperature)).ToList();

    private static Dictionary<long, MadeReply> Served(IReplyMaker maker, IEnumerable<ReplyPrompt> prompts, int batch) =>
        maker.Make(prompts, batch, 3, CancellationToken.None).ToDictionary(r => r.Index);

    [Fact]
    public void The_Served_Maker_Gives_A_Reply_By_Its_Seed_Whatever_The_Batch_And_The_Order()
    {
        // On the CPU (no device): the model is not batched, so replies run one at a time; with a device, in the batch.
        using var model = new ServerClusterTests.ChatModel();
        using var maker = ServedReplyMaker.Open(model.Lm);
        output.WriteLine(maker.Describe);
        foreach (double t in new[] { 0.0, 0.8 })
        {
            var prompts = ServedPrompts(t);
            var alone = Served(maker, prompts, 1);
            var together = Served(maker, Enumerable.Reverse(prompts), 3);
            Assert.Equal(prompts.Count, alone.Count);
            foreach (var p in prompts)
            {
                Assert.Equal(p.Prompt, alone[p.Index].Prompt);
                Assert.InRange(alone[p.Index].Reply.Length, 1, p.MaxTokens + 1);
                if (t == 0 || !CudaShim.Enabled)
                {
                    Assert.Equal(alone[p.Index].Reply, together[p.Index].Reply);
                }
                else
                {
                    output.WriteLine($"t {t} prompt {p.Index}: {(alone[p.Index].Reply.SequenceEqual(together[p.Index].Reply) ? "same" : "differs")} alone and together");
                }
            }
        }
    }

    [Fact]
    public void Greedy_Replies_Are_The_Same_Drafted_And_Undrafted_Alone_And_Together()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled || !TextGenerator.BatchingEnabled)
        {
            output.WriteLine("skipped: no CUDA device or batching off");
            return;
        }
        using var model = new ServerClusterTests.ChatModel();
        string drafted = Path.Combine(_dir.Path, "drafted");
        CopyDirectory(model.Lm, drafted);
        output.WriteLine(string.Join("; ", Attach.BlockDrafterPlain(drafted, new BlockPlainOptions
        {
            Layers = 1, Heads = 2, KvHeads = 1, Block = 4, Window = 32, TargetLayers = [0, 1], MaskToken = 0,
        }).Notes));
        var runs = new Dictionary<string, Dictionary<long, MadeReply>>();
        string? was = Environment.GetEnvironmentVariable("AMQL_BLOCK_DRAFTER");
        try
        {
            foreach (bool draft in new[] { true, false })
            {
                Environment.SetEnvironmentVariable("AMQL_BLOCK_DRAFTER", draft ? null : "0");
                using var maker = ServedReplyMaker.Open(drafted);
                output.WriteLine($"{(draft ? "drafted" : "undrafted")}: {maker.Describe}");
                Assert.Equal(draft, maker.Describe.Contains("block drafter", StringComparison.Ordinal));
                foreach (double t in new[] { 0.0, 0.8 })
                {
                    foreach (int batch in new[] { 1, 4 })
                    {
                        runs[$"{(draft ? "drafted" : "undrafted")} t{t} b{batch}"] = Served(maker, ServedPrompts(t), batch);
                    }
                }
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("AMQL_BLOCK_DRAFTER", was);
        }
        foreach (double t in new[] { 0.0, 0.8 })
        {
            var reference = runs[$"undrafted t{t} b1"];
            foreach (var (name, made) in runs.Where(r => r.Key.Contains($" t{t} ", StringComparison.Ordinal)))
            {
                int same = reference.Count(r => r.Value.Reply.SequenceEqual(made[r.Key].Reply));
                output.WriteLine($"{name}: {same} of {reference.Count} replies as undrafted alone");
                if (t == 0)
                {
                    Assert.Equal(reference.Count, same);
                }
            }
        }
    }

    private static void CopyDirectory(string from, string to)
    {
        foreach (var file in Directory.EnumerateFiles(from, "*", SearchOption.AllDirectories))
        {
            string target = Path.Combine(to, Path.GetRelativePath(from, file));
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            File.Copy(file, target);
        }
    }

    [Fact]
    public void A_Made_Replys_Prompt_And_Reply_Tokens_Are_Read_Back_As_They_Were_Made()
    {
        string record = """{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"yo"}],"prompt_tokens":[1,2,3],"reply_tokens":[7,8,9]}""";
        var made = DrafterJob.ReplyTokens(record)!.Value;
        Assert.Equal([1, 2, 3], made.Prompt);
        Assert.Equal([7, 8, 9], made.Reply);
        Assert.Null(DrafterJob.ReplyTokens("""{"messages":[]}"""));   // a dataset's record: its text is read instead
        Assert.Null(DrafterJob.ReplyTokens("""{"prompt_tokens":[],"reply_tokens":[1]}"""));
    }
}
