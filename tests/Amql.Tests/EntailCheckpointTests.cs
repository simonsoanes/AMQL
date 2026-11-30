using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Hf;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// <c>emit phrase</c> and text constants, and the checkpointed-reasoning program built on them
/// (<c>scripts/entail/reasoning/checkpoint.entail.txt</c>): every INTERVAL tokens of reasoning, at a
/// line break, the program writes NOTE and lets the model finish the line; once the budget is spent
/// it writes NOTE once more and closes the reasoning at the end of that line. Run on synthetic token
/// streams beside a character-level partner, with no model.
/// </summary>
public class EntailCheckpointTests
{
    /// <summary>A character-level partner tokenizer (printable ASCII) that also knows a line break
    /// and the reasoning markers <c>&lt;think&gt;</c> and <c>&lt;/think&gt;</c>.</summary>
    private static string Partner(string root)
    {
        string dir = Path.Combine(root, "partner");
        EntailWeights.WriteFresh(EntailCompiler.Compile("state a, b\ntoken \"x\" means a = 1\nentail b when a"), dir);
        string path = Path.Combine(dir, "tokenizer.json");
        var json = JsonNode.Parse(File.ReadAllText(path))!.AsObject();
        var vocab = json["model"]!["vocab"]!.AsObject();
        int next = vocab.Count;
        vocab["Ċ"] = next;
        foreach (var (text, id) in new[] { ("<think>", next + 1), ("</think>", next + 2) })
        {
            vocab[text] = id;
            json["added_tokens"]!.AsArray().Add(new JsonObject
            {
                ["id"] = id, ["content"] = text, ["single_word"] = false, ["lstrip"] = false, ["rstrip"] = false,
                ["normalized"] = false, ["special"] = true,
            });
        }
        File.WriteAllText(path, json.ToJsonString());
        return dir;
    }

    private static string Reasoning(string file, string constants) => EntailConstants.Set(
        File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "reasoning", file))
            .Replace("{mark:think_open}", "<think>", StringComparison.Ordinal)
            .Replace("{mark:think_close}", "</think>", StringComparison.Ordinal)
            .Replace("{mark:think_end}", "</think>", StringComparison.Ordinal),
        constants);

    private static EntailSparseAdapter Adapter(string root, string partner, string name, string source)
    {
        string dir = Path.Combine(root, name);
        EntailSparseAdapter.Write(source, partner, dir);
        return EntailSparseAdapter.Open(dir, partner);
    }

    /// <summary>
    /// Decodes beside the adapters, in order: a said token comes first (the first adapter's, as a
    /// server merges them); otherwise the "model" writes the next token of its own script. Each line
    /// of <paramref name="lines"/> is written whole after a line break, cycling, and a line the model
    /// is writing after a said NOTE continues with <paramref name="summary"/>. Stops when the
    /// reasoning closes or after <paramref name="limit"/> tokens. Returns the text written after the prompt.
    /// </summary>
    private static string Decode(HfTokenizer tokenizer, IReadOnlyList<IEntailAdapter> adapters, string[] lines,
        string summary = " x=1", int limit = 400)
    {
        int close = tokenizer.AddedTokenId("</think>")!.Value;
        var written = new List<int>();
        var pending = new Queue<int>();
        int line = 0;
        bool saidLast = false;
        var verdicts = adapters.Select(a => a.Prefill(tokenizer.EncodeToIds("q<think>").ToArray())).ToList();
        while (written.Count < limit)
        {
            var merged = EntailVerdict.Merge(verdicts);
            int token;
            if (merged.Say is { } say)
            {
                token = say;
                saidLast = true;
            }
            else
            {
                if (pending.Count == 0)
                {
                    // After a said phrase the model finishes that line; otherwise it writes its next line.
                    string text = (saidLast ? summary : lines[line++ % lines.Length]) + "\n";
                    foreach (int id in tokenizer.EncodeToIds(text))
                    {
                        pending.Enqueue(id);
                    }
                }
                token = pending.Dequeue();
                saidLast = false;
            }
            written.Add(token);
            if (token == close)
            {
                break;
            }
            verdicts = adapters.Select(a => a.Step(token)).ToList();
        }
        return tokenizer.Decode(written);
    }

    [Fact]
    public void Text_Constants_And_Phrases_Compile_And_Weights_Refuse_A_Phrase()
    {
        var p = EntailCompiler.Compile("""
            const NOTE = "So far, x:"
            state a
            token "x" means a = 1
            emit phrase "{NOTE}" when a
            emit "y" when a
            """);
        Assert.Equal(("So far, x:", p.Lanes.FindIndex(l => l.Name == "a")), p.Emits[0]);
        Assert.Equal([0], p.Phrases);
        // The interpreter says a phrase whole, as `entail run` shows it.
        Assert.Equal("So far, x:", EntailInterpreter.Output(p, EntailInterpreter.Run(p, ["x"])[^1]));
        using var dir = new TempDir();
        var e = Assert.Throws<EntailException>(() => EntailWeights.WriteFresh(p, Path.Combine(dir.Path, "w")));
        Assert.Contains("phrase", e.Message);
        // A const is a number or a text, whichever it was last; a phrase needs a text.
        Assert.Throws<EntailException>(() => EntailCompiler.Compile("const N = \"a\"\nstate s\nentail s when N >= 1"));
        Assert.Throws<EntailException>(() => EntailCompiler.Compile("state a\nemit phrase \"\" when a"));
        // `phrase` is still a name: a state may be called it, and `emit "phrase"` says that word.
        EntailCompiler.Compile("state phrase\nemit \"phrase\" when phrase");
    }

    [Fact]
    public void Constants_Set_Numbers_And_Texts_And_Keep_Commas_In_A_Text()
    {
        const string source = "const BUDGET = 1536   # tokens\nconst NOTE = \"Established so far:\"\n";
        string set = EntailConstants.Set(source, "BUDGET=4096,NOTE=So far, we have: \"x\"");
        Assert.Contains("const BUDGET = 4096   # tokens", set);
        Assert.Contains("const NOTE = \"So far, we have: \\qx\\q\"", set);
        Assert.Contains("const NOTE = \"Kept\"", EntailConstants.Set(source, "NOTE=\"Kept\""));
        Assert.Throws<EntailException>(() => EntailConstants.Set(source, "SPAN=3"));
        // The text compiles back to what was given.
        var p = EntailCompiler.Compile(set + "state a\ntoken \"x\" means a = 1\nemit phrase \"{NOTE}\" when a");
        Assert.Equal("So far, we have: \"x\"", p.Emits[0].Text);
    }

    [Fact]
    public void An_Adapter_Says_A_Phrase_Token_After_Token_And_Lets_Go_When_The_Text_Departs()
    {
        using var dir = new TempDir();
        string partner = Partner(dir.Path);
        var tokenizer = HfTokenizer.FromModelDir(partner);
        int Id(char c) => tokenizer.EncodeToIds(c.ToString())[0];
        using var adapter = Adapter(dir.Path, partner, "phrase", """
            state go
            token "x" means go = 1
            emit phrase "abc" when go
            """);
        Assert.Equal(new[] { Id('a'), Id('b'), Id('c') }, adapter.Manifest.Outputs[0].Tokens);

        Assert.Equal(Id('a'), adapter.Step(Id('x')).Say);
        Assert.Equal(Id('b'), adapter.Step(Id('a')).Say);
        // Taken back and read again, the phrase keeps its place.
        adapter.Rewind(1);
        Assert.Equal(Id('b'), adapter.Step(Id('a')).Say);
        Assert.Equal(Id('c'), adapter.Step(Id('b')).Say);
        Assert.True(adapter.Step(Id('c')).Silent);

        // Another adapter's token won: the phrase is dropped, not resumed.
        Assert.Equal(Id('a'), adapter.Step(Id('x')).Say);
        Assert.True(adapter.Step(Id('z')).Silent);
        Assert.True(adapter.Step(Id('b')).Silent);
        // A phrase reads like any text: its own tokens can fire the lane again.
        adapter.Reset();
        Assert.Equal(Id('a'), adapter.Prefill("qx".Select(Id).ToArray()).Say);
    }

    [Fact]
    public void Checkpoints_Come_At_Line_Starts_And_The_Budget_Closes_After_A_Summary_Line()
    {
        using var dir = new TempDir();
        string partner = Partner(dir.Path);
        var tokenizer = HfTokenizer.FromModelDir(partner);
        using var adapter = Adapter(dir.Path, partner, "checkpoint",
            Reasoning("checkpoint.entail.txt", "BUDGET=120,INTERVAL=40,LINE=30,NOTE=So far:"));

        // Lines of 7 tokens and a break: checkpoints after 40 tokens wait for the line to end.
        string text = Decode(tokenizer, [adapter], ["abcdefg", "hijklmn", "opqrstu"]);
        var lines = text.Split('\n');
        // Every NOTE starts a line, and the model finished that line itself.
        Assert.All(lines.Where(l => l.Contains("So far:")), l => Assert.Equal("So far: x=1", l));
        int notes = lines.Count(l => l.StartsWith("So far:", StringComparison.Ordinal));
        // 120 tokens at a NOTE per 40: two along the way and the last one at the budget.
        Assert.Equal(3, notes);
        // The reasoning closes right after the last NOTE's line, and not before the budget.
        Assert.EndsWith("So far: x=1\n</think>", text);
        Assert.True(tokenizer.EncodeToIds(text).Count >= 120);
        // The first NOTE came at the first line break after 40 tokens: five lines of 8.
        Assert.Equal(5, Array.FindIndex(lines, l => l.StartsWith("So far:", StringComparison.Ordinal)));
    }

    [Fact]
    public void A_Last_Line_That_Never_Ends_Is_Closed_After_LINE_Tokens()
    {
        using var dir = new TempDir();
        string partner = Partner(dir.Path);
        var tokenizer = HfTokenizer.FromModelDir(partner);
        using var adapter = Adapter(dir.Path, partner, "checkpoint",
            Reasoning("checkpoint.entail.txt", "BUDGET=20,INTERVAL=1000,LINE=12,NOTE=So far:"));
        string summary = " " + new string('y', 60);
        string text = Decode(tokenizer, [adapter], ["abcdefg"], summary);
        // NOTE is 7 tokens; once 12 have followed its first, the block closes, mid-line.
        Assert.EndsWith("So far: yyyyy</think>", text);
    }

    [Fact]
    public void Beside_Stop_Circling_A_Checkpoint_Listed_First_Is_Written_Before_The_Close()
    {
        using var dir = new TempDir();
        string partner = Partner(dir.Path);
        var tokenizer = HfTokenizer.FromModelDir(partner);
        // A budget the checkpoint program governs, and a circling rule that fires once an 8-token run
        // has been written three times before: the model writes the same line again and again. Both
        // fall due at the fourth line break (the checkpoint has counted 33 tokens there, from <think>).
        using var checkpoint = Adapter(dir.Path, partner, "checkpoint",
            Reasoning("checkpoint.entail.txt", "BUDGET=400,INTERVAL=30,LINE=30,NOTE=So far:"));
        using var circling = Adapter(dir.Path, partner, "circling",
            Reasoning("stop-circling.entail.txt", "SPAN=8,SEEN=3,BUDGET=4096"));
        string text = Decode(tokenizer, [checkpoint, circling], ["abcdefg"]);
        var lines = text.Split('\n');
        // Circling is seen in the fourth line (the run has been written three times before) and the
        // block closes at the next line break; the checkpoint due there is written first, and
        // stop-circling's latch closes the block at the end of its line.
        Assert.EndsWith("So far: x=1\n</think>", text);
        Assert.True(lines.Length < 10, text);

        // Listed the other way round, stop-circling's close wins the line break and no NOTE is written there.
        checkpoint.Reset();
        circling.Reset();
        string reversed = Decode(tokenizer, [circling, checkpoint], ["abcdefg"]);
        Assert.EndsWith("abcdefg\n</think>", reversed);
    }
}
