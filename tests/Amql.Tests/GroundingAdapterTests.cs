using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Hf;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The grounding guard without a model: a trie built from the conversation's own tokens, a lane
/// that opens on a record's start, the children it steers toward, a reverse record flagged, the
/// hard mode's allowance, and silence inside the thinking block.
/// </summary>
public class GroundingAdapterTests
{
    private static readonly string? Qwen4 = Directory.Exists(EntailTests.RepoFile("containers", "Qwen4-35B-A3B-nvfp4-gptq"))
        && File.Exists(EntailTests.RepoFile("containers", "Qwen4-35B-A3B-nvfp4-gptq", "tokenizer.json"))
        ? EntailTests.RepoFile("containers", "Qwen4-35B-A3B-nvfp4-gptq") : null;

    private static string AdapterDir(string root, string mode)
    {
        string dir = Path.Combine(root, "grounding-" + mode);
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, EntailGroundingAdapter.ConfigFile), new JsonObject
        {
            ["program"] = "grounding/test",
            ["tables"] = new JsonArray(new JsonObject { ["name"] = "roads", ["pattern"] = "[A-Z] to [A-Z] costs [0-9]+", ["key"] = "[A-Z] to [A-Z]" }),
            ["lanes"] = new JsonArray(new JsonObject { ["table"] = "roads", ["mode"] = mode, ["margin"] = 2.0, ["open"] = "[A-Z] to$" }),
        }.ToJsonString());
        return dir;
    }

    private const string Conversation = "Roads: A to B costs 5; B to C costs 7. Which road starts at B?";

    private static int[] Tokens(HfTokenizer tokenizer, string text) => tokenizer.EncodeToIds(text).ToArray();

    /// <summary>Steps the piece's tokens one at a time and returns the verdict on the last.</summary>
    private static EntailVerdict Step(EntailGroundingAdapter adapter, HfTokenizer tokenizer, string piece)
    {
        EntailVerdict last = EntailVerdict.Silence;
        foreach (int id in Tokens(tokenizer, piece))
        {
            last = adapter.Step(id);
        }
        return last;
    }

    [Fact]
    public void A_Record_In_Progress_Is_Steered_Toward_The_Conversation_s_Records()
    {
        if (Qwen4 is null) { return; }
        using var dir = new TempDir();
        var tokenizer = HfTokenizer.FromModelDir(Qwen4!);
        using var adapter = EntailGroundingAdapter.Open(AdapterDir(dir.Path, "prefer"), Qwen4!);

        adapter.Prefill(Tokens(tokenizer, Conversation));
        Assert.True(adapter.Manifest.Outputs.Count == 0);

        // " B" alone opens nothing; " to" opens the lane at " B", and the only road from B goes to C.
        Assert.True(Step(adapter, tokenizer, " B").Silent);
        var afterTo = Step(adapter, tokenizer, " to");
        Assert.Equal(Tokens(tokenizer, " C"), afterTo.Near.Select(n => n.Token).ToArray());
        Assert.Equal(2f, afterTo.Near[0].Margin);
        Assert.True(Step(adapter, tokenizer, " C").Silent);
        // The key "B to C" is whole: the cost and what follows it are the partner's own.
        Assert.True(Step(adapter, tokenizer, " costs").Silent);
        Assert.Empty(adapter.Ungrounded);
    }

    [Fact]
    public void A_Record_The_Conversation_Does_Not_Contain_Is_Left_Alone_And_Recorded()
    {
        if (Qwen4 is null) { return; }
        using var dir = new TempDir();
        var tokenizer = HfTokenizer.FromModelDir(Qwen4!);
        using var adapter = EntailGroundingAdapter.Open(AdapterDir(dir.Path, "prefer"), Qwen4!);

        adapter.Prefill(Tokens(tokenizer, Conversation));
        Step(adapter, tokenizer, " A");
        // A to exists (A to B): the destination is steered toward B, and C is not among the children.
        Assert.Equal(Tokens(tokenizer, " B"), Step(adapter, tokenizer, " to").Near.Select(n => n.Token).ToArray());
        Step(adapter, tokenizer, " C");
        // A to C exists in no direction: the span leaves the table at C and is flagged; nothing more is said.
        Assert.True(Step(adapter, tokenizer, " costs").Silent);
        var ungrounded = Assert.Single(adapter.Ungrounded);
        Assert.Equal(" A to C", ungrounded.Span);
        // The next record starts fresh.
        Assert.True(Step(adapter, tokenizer, " B").Silent);
        Assert.Equal(Tokens(tokenizer, " C"), Step(adapter, tokenizer, " to").Near.Select(n => n.Token).ToArray());
    }

    [Fact]
    public void The_Hard_Mode_Permits_The_Conversation_s_Continuations_And_The_Closers()
    {
        if (Qwen4 is null) { return; }
        using var dir = new TempDir();
        var tokenizer = HfTokenizer.FromModelDir(Qwen4!);
        using var adapter = EntailGroundingAdapter.Open(AdapterDir(dir.Path, "only"), Qwen4!);

        adapter.Prefill(Tokens(tokenizer, Conversation));
        Step(adapter, tokenizer, " B");
        var verdict = Step(adapter, tokenizer, " to");
        Assert.NotNull(verdict.Allowed);
        Assert.Contains(Tokens(tokenizer, " C")[0], verdict.Allowed!);
        Assert.Contains(Tokens(tokenizer, "\n")[0], verdict.Allowed!);
        Assert.DoesNotContain(Tokens(tokenizer, " A")[0], verdict.Allowed!);
    }

    [Fact]
    public void Nothing_Is_Said_Inside_The_Thinking_Block()
    {
        if (Qwen4 is null) { return; }
        using var dir = new TempDir();
        var tokenizer = HfTokenizer.FromModelDir(Qwen4!);
        using var adapter = EntailGroundingAdapter.Open(AdapterDir(dir.Path, "prefer"), Qwen4!);

        // Thinking on: the assistant turn is open and the block not yet closed.
        adapter.Prefill(Tokens(tokenizer, Conversation + "<|im_start|>assistant\n"));
        Assert.True(Step(adapter, tokenizer, " B to").Silent);
        // The block closes: the same record is steered from here on.
        Step(adapter, tokenizer, "```");
        Step(adapter, tokenizer, "\n\n");
        Assert.True(Step(adapter, tokenizer, " B").Silent);
        Assert.Equal(Tokens(tokenizer, " C"), Step(adapter, tokenizer, " to").Near.Select(n => n.Token).ToArray());
    }
}
