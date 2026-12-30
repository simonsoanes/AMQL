using System.Text.Json;
using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Server;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

[Collection("gpu")]
public sealed class DecisionCacheTests(ServerClusterTests.ChatModel chat) : IClassFixture<ServerClusterTests.ChatModel>
{
    [Fact]
    public async Task Concurrent_prepare_and_large_requests_preserve_order_across_turns()
    {
        CudaShim.Reset();
        string layout = Path.Combine(chat.Lm, "decision.json");
        File.WriteAllText(layout, """{"renderer":"options","instruction":"Choose.","labels":["A","B"]}""");
        try
        {
            using var host = ModelHost.Load("reader", chat.Lm);
            var engine = Assert.IsAssignableFrom<ISharedDecisionEngine>(host.Decisions);
            var request = JsonSerializer.SerializeToElement(new
            {
                state = string.Concat(Enumerable.Repeat("the same history ", 24)),
                questions = Enumerable.Range(0, 17).ToDictionary(i => $"q{i}", i => new
                {
                    type = "choice", instructions = $"Is it {i}?",
                    criteria = (i % 2 == 0 ? new[] { "yes", "no" } : new[] { "no", "yes" })
                        .ToDictionary(key => key, key => key)
                })
            });
            var readers = await Task.WhenAll(Enumerable.Range(0, 4).Select(_ =>
                Task.Run(() => engine.Prepare(request))));
            Assert.All(readers, p => Assert.Equal(readers[0].Tokens, p.Tokens));
            host.Warm();
            if (engine.Independent) Assert.NotSame(ModelHost.DeviceGate, host.Gate);
            var turns = host.DecisionTurns!;
            var sizes = new List<int>();
            await readers[0].ReadInTurns(GpuEngine.MaxBatch, part =>
            {
                sizes.Add(part.Prompts.Count);
                return turns.Run(part, CancellationToken.None);
            });
            Assert.Equal(new[] { 8, 8, 1 }, sizes);
            Assert.True(readers[0].ForwardTime > TimeSpan.Zero);
            var answer = readers[0].Answer();
            Assert.Equal(request.GetProperty("questions").EnumerateObject().Select(q => q.Name),
                answer["answers"]!.AsObject().Select(kv => kv.Key));
            Assert.Equal(18, (int)answer["usage"]!["output_tokens"]!);
            using var cancel = new CancellationTokenSource();
            int taken = 0;
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
                readers[1].ReadInTurns(GpuEngine.MaxBatch, async part =>
                {
                    await turns.Run(part, cancel.Token);
                    taken++;
                    cancel.Cancel();
                }));
            Assert.Equal(1, taken);
            await readers[2].ReadInTurns(GpuEngine.MaxBatch, part => turns.Run(part, CancellationToken.None));
            foreach (var (id, value) in readers[2].Answer()["answers"]!.AsObject())
                Assert.Equal((string?)answer["answers"]![id]!["choice"], (string?)value!["choice"]);
        }
        finally { File.Delete(layout); }
    }

    [Fact]
    public void Shared_and_cached_states_keep_the_question_and_option_order_private()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled) return;
        using var container = Vindex3Container.Open(chat.Lm);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store).ForReading();
        var tokenizer = HfTokenizer.FromModelDir(chat.Lm);
        var template = ChatTemplate.Load(chat.Lm)!;
        var layout = DecisionLayout.Parse(JsonSerializer.SerializeToElement(
            new { renderer = "options", instruction = "Choose.", labels = new[] { "A", "B" } }))!;
        Tev1DecisionEngine Engine() => new(new DecodeSession(plan, store) { ExactGpuPrefill = true },
            tokenizer, template, 4096, "test", layout);
        using var cached = Engine();
        var common = string.Concat(Enumerable.Repeat("the same history ", 24));
        JsonElement Ask(string suffix, string stem, bool reverse = false)
        {
            var choices = new Dictionary<string, string>();
            foreach (var key in reverse ? new[] { "no", "yes" } : new[] { "yes", "no" })
                choices.Add(key, key);
            return JsonSerializer.SerializeToElement(new
            {
                state = common + suffix,
                questions = new { q = new { type = "choice", instructions = stem, criteria = choices } }
            });
        }
        var a = Ask("paid", "Is it paid?");
        var b = Ask("paid", "Is it overdue?");
        var c = Ask("unpaid", "Is it paid?");
        var d = Ask("paid", "Is it paid?", true);
        var e = Ask("pending", "Is it paid?");
        void Check(params JsonElement[] requests)
        {
            var prepared = requests.Select(cached.Prepare).ToList();
            cached.Read(prepared);
            for (int i = 0; i < requests.Length; i++)
            {
                using var fresh = Engine();
                var expected = fresh.Decide(requests[i])["answers"]!["q"]!;
                var got = prepared[i].Answer()["answers"]!["q"]!;
                Assert.Equal((string?)expected["choice"], (string?)got["choice"]);
                foreach (var key in new[] { "yes", "no" })
                    Assert.InRange(Math.Abs((double)expected["probabilities"]![key]! -
                        (double)got["probabilities"]![key]!), 0, 0.0001);
            }
        }
        Check(a, c, b);
        Check(d);
        Check(c, e, b, e);
        Check(a, b, d, a, b, d, b, a, d);
    }
}
