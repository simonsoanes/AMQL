using System.Text.Json;
using Amql.Server;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Effort escalation without a server: what a request may ask for, and which replies each
/// signal sends again.
/// </summary>
public class EscalationTests
{
    private static JsonElement Body(string json) => JsonDocument.Parse(json).RootElement;

    [Fact]
    public void A_Request_Escalates_Only_When_It_Says_So()
    {
        Assert.Null(Escalation.Parse(Body("""{"messages": []}""")));
        Assert.Null(Escalation.Parse(Body("""{"amql": {"lora": "x"}}""")));
        Assert.Null(Escalation.Parse(Body("""{"amql": {"escalate": null}}""")));
        Assert.Null(Escalation.Parse(Body("""{"amql": {"escalate": false}}""")));
        var word = Escalation.Parse(Body("""{"amql": {"escalate": "high"}}"""));
        Assert.NotNull(word);
        Assert.Equal("high", word!.To);
        Assert.True(word.Unfinished && word.Looped && word.Unconfident);
        Assert.Equal(Escalation.DefaultEntropy, word.Entropy);
        Assert.Equal(Escalation.DefaultSay, word.Say);
        var silent = Escalation.Parse(Body("""{"amql": {"escalate": {"to": "high", "say": false}}}"""));
        Assert.Equal("", silent!.Say);
        var own = Escalation.Parse(Body("""{"amql": {"escalate": {"to": "high", "say": " wait "}}}"""));
        Assert.Equal(" wait ", own!.Say);
    }

    [Fact]
    public void An_Object_Names_The_Effort_And_May_Narrow_The_Signals()
    {
        var e = Escalation.Parse(Body("""{"amql": {"escalate": {"to": "xhigh", "on": ["unconfident"], "entropy": 0.9}}}"""));
        Assert.Equal("xhigh", e!.To);
        Assert.True(e.Unconfident);
        Assert.False(e.Unfinished);
        Assert.False(e.Looped);
        Assert.Equal(0.9f, e.Entropy, 3);
    }

    [Fact]
    public void An_Object_Without_An_Effort_Is_Refused()
    {
        var error = Assert.Throws<ApiException>(() => Escalation.Parse(Body("""{"amql": {"escalate": {"on": ["looped"]}}}""")));
        Assert.Equal(400, error.Status);
    }

    [Theory]
    [InlineData("\"on\": [\"unconfidant\"]")]
    [InlineData("\"on\": \"looped\"")]
    [InlineData("\"on\": []")]
    [InlineData("\"entropy\": 0")]
    [InlineData("\"entropy\": \"high\"")]
    public void A_Signal_That_Could_Never_Fire_Is_Refused(string field) =>
        Assert.Equal(400, Assert.Throws<ApiException>(() => Escalation.Parse(Body($"{{\"amql\": {{\"escalate\": {{\"to\": \"high\", {field}}}}}}}"))).Status);

    [Fact]
    public void A_Reply_That_Stood_Is_Metered_Once_And_An_Escalated_One_Twice()
    {
        var first = new GenerationResult("a", "length", 32, 60) { CachedTokens = 10 };
        var second = new GenerationResult("b", "stop", 32, 60) { CachedTokens = 26 };
        // No escalation: the same result is both, and must not be counted twice.
        var once = ServerApp.Metered(first, first, null);
        Assert.Equal((32, 60, 10), (once.PromptTokens, once.CompletionTokens, once.CachedTokens));
        // An escalation: the first reply was generated and sent, and the second replaced it.
        var twice = ServerApp.Metered(first, second, ("low", "unfinished (length)"));
        Assert.Equal((64, 120, 36), (twice.PromptTokens, twice.CompletionTokens, twice.CachedTokens));
    }

    [Fact]
    public void The_Signals_Send_A_Reply_Back_Only_On_Their_Own_Condition()
    {
        var all = Escalation.Parse(Body("""{"amql": {"escalate": "high"}}"""))!;
        var finished = new GenerationResult("done", "stop", 10, 5) { MeanEntropy = 0.4f };
        Assert.Null(all.Reason(finished));
        Assert.Equal("unfinished (length)", all.Reason(finished with { FinishReason = "length" }));
        Assert.Equal("looped", all.Reason(finished with { Looped = "once" }));
        Assert.StartsWith("unconfident", all.Reason(finished with { MeanEntropy = 2.5f }));
        Assert.Null(all.Reason(finished with { FinishReason = "cancelled" }));   // no one waits for it
        // A closed tool call is a finished reply, not an unfinished one.
        Assert.Null(all.Reason(finished with { FinishReason = "tool_calls" }));
        var onlyLow = Escalation.Parse(Body("""{"amql": {"escalate": {"to": "high", "on": ["unfinished"]}}}"""))!;
        Assert.Null(onlyLow.Reason(finished with { MeanEntropy = 9f, Looped = "x" }));
        Assert.NotNull(onlyLow.Reason(finished with { FinishReason = "length" }));
    }
}
