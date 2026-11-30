using System.Text.Json;
using Amql.Cli;
using Amql.Inference;
using Amql.Server;
using Xunit;

namespace Amql.Tests;

/// <summary>Contrastive context decoding: the combination of the two sequences' logits, and the
/// prompt the second sequence runs.</summary>
public class ContextContrastTests
{
    // Token 0 is what the model would say anyway (more likely without the context); token 1 is what
    // the context makes likely; token 2 is implausible with the context but far less likely without
    // it (the junk a bare difference would promote); token 3 is plain unlikely.
    private static readonly float[] With = [2.0f, 1.8f, -3.0f, -1.0f];
    private static readonly float[] Without = [3.0f, 0.0f, -20.0f, -1.0f];

    [Fact]
    public void It_Boosts_The_Token_The_Context_Favours()
    {
        Assert.Equal(0, Sampler.ArgMax(With));
        var output = new float[4];
        var step = ContextContrast.Combine(With, Without, 0.5f, 0.1f, output);
        Assert.Equal(1, Sampler.ArgMax(output));
        Assert.Equal((0, 1), (step.TopWith, step.TopContrasted));
        Assert.True(step.Changed);
        Assert.Equal(1.5f * 2.0f - 0.5f * 3.0f, output[0], 5);
        Assert.Equal(1.5f * 1.8f, output[1], 5);
    }

    [Fact]
    public void It_Never_Picks_A_Token_Outside_The_Plausible_Set()
    {
        var output = new float[4];
        // Unrestricted, token 2's difference wins outright.
        ContextContrast.Combine(With, Without, 1f, 0f, output);
        Assert.Equal(2, Sampler.ArgMax(output));

        // e^-5 and e^-3 of the top token's probability are under 0.1 of it: neither may be chosen.
        var step = ContextContrast.Combine(With, Without, 1f, 0.1f, output);
        Assert.Equal(2, step.Plausible);
        Assert.True(float.IsNegativeInfinity(output[2]));
        Assert.True(float.IsNegativeInfinity(output[3]));
        var config = new SamplingConfig(Temperature: 1.5f);
        var rng = new Random(7);
        for (int i = 0; i < 2000; i++)
        {
            Assert.InRange(Sampler.Sample(output, config, rng), 0, 1);
        }
    }

    [Fact]
    public void Strength_Zero_Is_The_Identity()
    {
        var output = new float[4];
        var step = ContextContrast.Combine(With, Without, 0f, 0.1f, output);
        Assert.Equal(With, output);
        Assert.False(step.Changed);
        Assert.Equal(4, step.Plausible);
    }

    [Fact]
    public void A_Mask_Comes_First_And_Plausibility_Is_Measured_Within_It()
    {
        // A grammar that allows only tokens 2 and 3, both implausible against the vocabulary's top.
        bool[] allowed = [false, false, true, true];
        var output = new float[4];
        var step = ContextContrast.Combine(With, Without, 1f, 0.2f, output, allowed);
        Assert.True(float.IsNegativeInfinity(output[0]));
        Assert.True(float.IsNegativeInfinity(output[1]));
        // Token 3 is the best allowed; token 2 is e^-2 (0.14) of it, under 0.2: out.
        Assert.Equal(1, step.Plausible);
        Assert.Equal(3, Sampler.ArgMax(output));
        Assert.Equal(3, step.TopWith);

        // With a looser restriction both stay, and the contrast decides between them.
        ContextContrast.Combine(With, Without, 1f, 0.05f, output, allowed);
        Assert.Equal(2, Sampler.ArgMax(output));

        // Strength 0 under a mask is the mask alone.
        ContextContrast.Combine(With, Without, 0f, 0.1f, output, allowed);
        Assert.Equal(new[] { float.NegativeInfinity, float.NegativeInfinity, -3.0f, -1.0f }, output);
    }

    [Fact]
    public void A_Token_With_Nothing_To_Contrast_Keeps_Its_Logit()
    {
        float[] without = [3.0f, float.NegativeInfinity, -20f, -1f];
        var output = new float[4];
        ContextContrast.Combine(With, without, 0.5f, 0.1f, output);
        Assert.Equal(1.8f, output[1]);
        Assert.All(output, v => Assert.False(float.IsNaN(v) || float.IsPositiveInfinity(v)));
    }

    [Fact]
    public void Masked_Out_Tokens_With_No_Allowed_Token_Leave_Nothing()
    {
        var output = new float[4];
        var step = ContextContrast.Combine(With, Without, 0.5f, 0.1f, output, new bool[4]);
        Assert.Equal(0, step.Plausible);
        Assert.All(output, v => Assert.True(float.IsNegativeInfinity(v)));
    }

    // ── the prompt without the context ───────────────────────────────────

    private static readonly List<ChatMessage> Conversation =
    [
        new("system", "You are a coding agent."),
        new("user", "What is the class in the file called?"),
        new("assistant", "") { ToolCalls = [new ChatToolCall("read", JsonDocument.Parse("""{"path":"src/RecurrenceRule.cs"}""").RootElement.Clone())] },
        new("tool", "public sealed class RecurrenceRule { }") { Name = "read" },
        new("user", "Answer in one word."),
    ];

    [Fact]
    public void Selectors_Name_Roles_And_Indices()
    {
        Assert.Equal(new[] { 3 }, ContrastPrompt.Select(Conversation, ["tool"]));
        Assert.Equal(new[] { 1, 3, 4 }, ContrastPrompt.Select(Conversation, ["tool", "user"]));
        Assert.Equal(new[] { 0, 4 }, ContrastPrompt.Select(Conversation, ["developer", "-1"]));
        Assert.Throws<ArgumentException>(() => ContrastPrompt.Select(Conversation, ["5"]));
        Assert.Throws<ArgumentException>(() => ContrastPrompt.Select(Conversation, ["-6"]));
        Assert.Throws<ArgumentException>(() => ContrastPrompt.Select(Conversation, ["documents"]));
        Assert.Throws<ArgumentException>(() => ContrastPrompt.SelectorList("tool,nobody"));
        Assert.Equal(new[] { "tool", "0" }, ContrastPrompt.SelectorList(" tool , 0 "));
    }

    [Fact]
    public void Blanking_Keeps_The_Turn_And_Empties_It_Dropping_Leaves_It_Out()
    {
        var marked = ContrastPrompt.Mark(Conversation, ContrastPrompt.Select(Conversation, ["tool"]));
        var blank = ContrastPrompt.Without(marked, "blank");
        Assert.Equal(5, blank.Count);
        Assert.Equal(("tool", ""), (blank[3].Role, blank[3].Content));
        Assert.Equal("read", blank[3].Name);
        Assert.Equal(Conversation[1].Content, blank[1].Content);
        Assert.NotNull(blank[2].ToolCalls);

        var drop = ContrastPrompt.Without(marked, "drop");
        Assert.Equal(4, drop.Count);
        Assert.DoesNotContain(drop, m => m.Role == "tool");
        Assert.Equal("Answer in one word.", drop[^1].Content);
    }

    private static ChatTemplate Qwen() =>
        ChatTemplate.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen35_chat_template.jinja")), "", "");

    // The template's text, a char a token: enough to see what the second prompt holds.
    private static int[] Chars(string text) => text.Select(c => (int)c).ToArray();
    private static string Text(int[] ids) => new(ids.Select(i => (char)i).ToArray());

    [Fact]
    public void The_Second_Prompt_Is_The_Same_Render_Without_The_Context()
    {
        var template = Qwen();
        var marked = ContrastPrompt.Mark(Conversation, ContrastPrompt.Select(Conversation, ["tool"]));
        int[] Encode(IReadOnlyList<ChatMessage> m) => Chars(template.Apply(m, false));
        int[] prompt = Encode(marked);
        var logged = new List<string>();
        var plan = ContrastPrompt.Plan(new ContrastRequest(0.5f, ["tool"]), marked, prompt, false, Encode, logged.Add);

        Assert.NotNull(plan);
        Assert.Empty(logged);
        Assert.Same(prompt, plan.With);
        string with = Text(prompt), without = Text(plan.Without);
        Assert.Contains("RecurrenceRule {", with);
        Assert.DoesNotContain("RecurrenceRule {", without);
        // The call that asked for the file, and the question, are still there.
        Assert.Contains("src/RecurrenceRule.cs", without);
        Assert.Contains("Answer in one word.", without);
        // Everything before the result is the same, so the second sequence can reuse a kept prefix.
        int result = with.IndexOf("public sealed class", StringComparison.Ordinal);
        Assert.Equal(with[..result], without[..result]);
        Assert.Equal((0.5f, 0.1f, false), (plan.Alpha, plan.Plausibility, plan.InThinking));
        Assert.Contains("1 message blanked", plan.What);
    }

    [Fact]
    public void It_Runs_Plain_When_There_Is_Nothing_To_Take_Out()
    {
        var template = Qwen();
        int[] Encode(IReadOnlyList<ChatMessage> m) => Chars(template.Apply(m, false));
        var logged = new List<string>();
        var request = new ContrastRequest(0.5f, ["tool"]);

        // No request, no plan, nothing said.
        Assert.Null(ContrastPrompt.Plan(null, Conversation, Encode(Conversation), false, Encode, logged.Add));
        Assert.Empty(logged);

        // Nothing marked.
        var noTool = Conversation.Where(m => m.Role != "tool").ToList();
        var unmarked = ContrastPrompt.Mark(noTool, ContrastPrompt.Select(noTool, ["tool"]));
        Assert.Null(ContrastPrompt.Plan(request, unmarked, Encode(unmarked), false, Encode, logged.Add));
        Assert.Contains("no message is the context", logged[^1]);

        // A marked message that is already empty renders the same prompt.
        var empty = ContrastPrompt.Mark(Conversation.Select(m => m.Role == "tool" ? m with { Content = "" } : m).ToList(), new HashSet<int> { 3 });
        Assert.Null(ContrastPrompt.Plan(request, empty, Encode(empty), false, Encode, logged.Add));
        Assert.Contains("the same prompt", logged[^1]);

        // Images.
        var marked = ContrastPrompt.Mark(Conversation, new HashSet<int> { 3 });
        Assert.Null(ContrastPrompt.Plan(request, marked, Encode(marked), true, Encode, logged.Add));
        Assert.Contains("images", logged[^1]);
    }

    [Fact]
    public void A_Template_That_Refuses_The_Dropped_Turn_Gets_It_Blanked()
    {
        var marked = ContrastPrompt.Mark(Conversation, new HashSet<int> { 3 });
        int[] Encode(IReadOnlyList<ChatMessage> m) => m.Count < Conversation.Count
            ? throw new ChatTemplateException("a call with no result")
            : Chars(string.Join("|", m.Select(x => x.Content)));
        var logged = new List<string>();
        var plan = ContrastPrompt.Plan(new ContrastRequest(1f, ["tool"], Mode: "drop"), marked, Encode(marked), false, Encode, logged.Add);
        Assert.NotNull(plan);
        Assert.Contains("blanked", plan.What);
        Assert.Contains("blanking it instead", logged.Single());
    }

    [Fact]
    public void A_Prompt_That_Carries_On_Carries_The_Second_One_On_Too()
    {
        var plan = new ContrastPlan([1, 2, 3, 4], [1, 2, 4], 0.5f, 0.1f, false, "");
        Assert.Same(plan, plan.For([1, 2, 3, 4]));
        var longer = plan.For([1, 2, 3, 4, 7, 8])!;
        Assert.Equal(new[] { 1, 2, 4, 7, 8 }, longer.Without);
        Assert.Equal(new[] { 1, 2, 3, 4, 7, 8 }, longer.With);
        Assert.Null(plan.For([1, 2, 9, 4, 7]));
        Assert.Null(plan.For([1, 2, 3]));
    }

    private static ContrastRequest? Parse(string body, ContrastRequest? defaults = null) =>
        ContrastPrompt.Parse(JsonDocument.Parse(body).RootElement, defaults ?? new ContrastRequest(0, ["tool"]));

    [Fact]
    public void The_Request_Says_Whether_And_How()
    {
        Assert.Null(Parse("{}"));
        Assert.Null(Parse("""{"context_contrast": false}"""));
        Assert.Null(Parse("""{"context_contrast": 0}"""));
        var plain = Parse("""{"context_contrast": true}""")!;
        Assert.Equal((ContrastPrompt.DefaultAlpha, "blank", 0.1f, false), (plain.Alpha, plain.Mode, plain.Plausibility, plain.InThinking));
        Assert.Equal(new[] { "tool" }, plain.Messages);
        Assert.Equal(1f, Parse("""{"context_contrast": 1}""")!.Alpha);

        var r = Parse("""{"context_contrast": {"alpha": 0.8, "messages": ["user", -1], "mode": "drop", "plausibility": 0.2, "thinking": true}}""")!;
        Assert.Equal((0.8f, "drop", 0.2f, true), (r.Alpha, r.Mode, r.Plausibility, r.InThinking));
        Assert.Equal(new[] { "user", "-1" }, r.Messages);

        // The server's default holds where the request says nothing, and a request may turn it off.
        var on = new ContrastRequest(0.3f, ["2"], "blank", 0.1f, false);
        Assert.Same(on, Parse("{}", on));
        Assert.Null(Parse("""{"context_contrast": false}""", on));
        Assert.Equal(0.3f, Parse("""{"context_contrast": {"plausibility": 0.5}}""", on)!.Alpha);
        Assert.Equal(new[] { "2" }, Parse("""{"context_contrast": true}""", on)!.Messages);

        Assert.Throws<ArgumentException>(() => Parse("""{"context_contrast": "yes"}"""));
        Assert.Throws<ArgumentException>(() => Parse("""{"context_contrast": -1}"""));
        Assert.Throws<ArgumentException>(() => Parse("""{"context_contrast": {"mode": "hide"}}"""));
        Assert.Throws<ArgumentException>(() => Parse("""{"context_contrast": {"plausibility": 2}}"""));
        Assert.Throws<ArgumentException>(() => Parse("""{"context_contrast": {"strength": 1}}"""));
        Assert.Throws<ArgumentException>(() => Parse("""{"context_contrast": {"messages": [true]}}"""));
    }
}
