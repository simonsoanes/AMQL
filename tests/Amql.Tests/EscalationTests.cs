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

    [Fact]
    public void The_Signals_Send_A_Reply_Back_Only_On_Their_Own_Condition()
    {
        var all = Escalation.Parse(Body("""{"amql": {"escalate": "high"}}"""))!;
        var finished = new GenerationResult("done", "stop", 10, 5) { MeanEntropy = 0.4f };
        Assert.Null(all.Reason(finished));
        Assert.Equal("unfinished (length)", all.Reason(finished with { FinishReason = "length" }));
        Assert.Equal("looped", all.Reason(finished with { Looped = "once" }));
        Assert.StartsWith("unconfident", all.Reason(finished with { MeanEntropy = 2.5f }));
        // A closed tool call is a finished reply, not an unfinished one.
        Assert.Null(all.Reason(finished with { FinishReason = "tool_calls" }));
        var onlyLow = Escalation.Parse(Body("""{"amql": {"escalate": {"to": "high", "on": ["unfinished"]}}}"""))!;
        Assert.Null(onlyLow.Reason(finished with { MeanEntropy = 9f, Looped = "x" }));
        Assert.NotNull(onlyLow.Reason(finished with { FinishReason = "length" }));
    }
}
