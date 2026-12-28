using System.Text.Json;
using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

[Collection("gpu")]
public sealed class DecisionCacheTests(ServerClusterTests.ChatModel chat) : IClassFixture<ServerClusterTests.ChatModel>
{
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
