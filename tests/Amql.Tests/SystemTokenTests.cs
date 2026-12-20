using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Hf;
using Amql.Hf.TokenizerBuild;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// System tokens of the tokenizer generator (docs/tokenizer-generator.md): one id each at every level
/// wherever they appear, the settings that change the set, the ids they take, how the corpus counts them,
/// and the chat template made from their purposes, rendered with the repository's Jinja engine.
/// </summary>
public sealed class SystemTokenTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-systok-" + Guid.NewGuid().ToString("N")[..8]);

    public SystemTokenTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, true);
        }
        catch (IOException)
        {
        }
    }

    private const string Custom = "<|statement_end|>";

    private static readonly string[] Words = ["token", "tokens", "the", "model", "merge", "merges", "think", "tool", "call", "end", "café", "日本"];

    /// <summary>Text where system tokens sit against letters and inside words that would otherwise merge.</summary>
    private List<string> Corpus(IReadOnlyList<SystemToken> system)
    {
        var rng = new Random(5);
        var sb = new StringBuilder();
        for (int l = 0; l < 600; l++)
        {
            int n = 3 + rng.Next(10);
            for (int i = 0; i < n; i++)
            {
                string w = Words[(int)(Math.Pow(rng.NextDouble(), 2) * Words.Length)];
                if (i > 0) sb.Append(' ');
                if (rng.Next(6) == 0)
                {
                    // Inside a word: "mer" + token + "ges".
                    string t = system[rng.Next(system.Count)].Text;
                    int cut = 1 + rng.Next(w.Length - 1);
                    sb.Append(w[..cut]).Append(t).Append(w[cut..]);
                }
                else
                {
                    sb.Append(w);
                }
            }
            sb.Append('\n');
        }
        string path = Path.Combine(_dir, "corpus.txt");
        File.WriteAllText(path, sb.ToString(), new UTF8Encoding(false));
        return [path];
    }

    private static List<SystemToken> WithCustom()
    {
        var system = SystemTokens.Defaults();
        SystemTokens.Set(system, null, Custom);
        return system;
    }

    private string Generate(TokenizerSpec spec, List<string> data, string name)
    {
        string run = Path.Combine(_dir, name);
        TokenizerGenerator.Run(spec, data, null, new TokenizerRunOptions { RunDir = run, ControlSeconds = 0 });
        return run;
    }

    private static HfTokenizer Load(string dir) => HfTokenizer.FromTokenizerFile(Path.Combine(dir, "tokenizer.json"));

    private static int Occurrences(string text, string token)
    {
        int n = 0;
        for (int at = text.IndexOf(token, StringComparison.Ordinal); at >= 0; at = text.IndexOf(token, at + token.Length, StringComparison.Ordinal))
        {
            n++;
        }
        return n;
    }

    /// <summary>Every system token in <paramref name="text"/> is its own id, once per occurrence, and no
    /// other id's text contains it.</summary>
    private static void AssertOneIdEach(HfTokenizer tokenizer, IReadOnlyList<SystemToken> system, string text)
    {
        var ids = tokenizer.EncodeToIds(text);
        Assert.Equal(text, tokenizer.DecodeText(ids, skipSpecialTokens: false));
        for (int i = 0; i < system.Count; i++)
        {
            Assert.Equal(Occurrences(text, system[i].Text), ids.Count(id => id == i));
        }
        foreach (int id in ids.Where(id => id >= system.Count))
        {
            string piece = tokenizer.DecodeText([id], skipSpecialTokens: false);
            Assert.DoesNotContain(system, t => piece.Contains(t.Text, StringComparison.Ordinal));
        }
    }

    [Theory]
    [InlineData("bytes")]
    [InlineData("characters")]
    [InlineData("words")]
    [InlineData("phrases")]
    public void SystemToken_IsOneId_AtEveryLevel(string level)
    {
        var system = WithCustom();
        var data = Corpus(system);
        var spec = new TokenizerSpec { Level = TokenizerSpec.ParseLevel(level), Vocab = 700, SystemTokens = system };
        string run = Generate(spec, data, level);
        var tokenizer = Load(run);
        foreach (string text in new[]
        {
            "merg<|im_end|>es and to<think>kens",
            "<tool_call>{\"name\": \"x\"}</tool_call><tool_response>ok</tool_response>",
            "the<|statement_end|>the<|statement_end|><|statement_end|>",
            "<|im_start|><|assistant|>\n<think>\nhm\n</think>\n\nmodel<|im_end|>\n<|endoftext|>",
            "café<|developer|>日本<|tool|>end<|user|><|system|>",
            File.ReadAllText(data[0])[..4000],
        })
        {
            AssertOneIdEach(tokenizer, system, text);
        }
        // The corpus counts an occurrence as one token: the trainer agrees with the encoder.
        var corpus = TokenizerCorpus.Documents(data, null, spec.HardSplitters).ToList();
        var result = TokenizerBuilder.FromTokenizer(run, data, null);
        Assert.Equal(corpus.Sum(d => (long)tokenizer.EncodeToIds(d).Count), result.Trainer.Tokens);
    }

    [Fact]
    public void CorpusCounts_AnOccurrenceAsOneToken()
    {
        string path = Path.Combine(_dir, "small.txt");
        File.WriteAllText(path, string.Concat(Enumerable.Repeat("ab<think>cd\n", 50)), new UTF8Encoding(false));
        var spec = new TokenizerSpec { Level = TokenizerLevel.Bytes, Vocab = 400 };
        var builder = TokenizerBuilder.Open(spec, [path], null);
        Assert.Equal(50, builder.Corpus.AddedTokens);
        // 5 bytes of text a line ("ab", "cd", "\n") and one token for <think>.
        Assert.Equal(50 * 6, builder.Trainer.BaseTokens);
        var model = new TokenizerModelFacts(null, 64, true, 400_000, 400_000, 2048);
        var est = new TokenizerEstimator(model, builder.Trainer.BaseVocab, builder.Trainer.BaseTokens, builder.Trainer.Bytes);
        Assert.Equal(builder.Trainer.BaseTokens / (double)builder.Trainer.Bytes * (400_000 + builder.Trainer.BaseVocab * 64.0),
            est.Cost(builder.Trainer.BaseVocab, builder.Trainer.BaseTokens)!.Value, 6);
    }

    [Fact]
    public void Ids_SystemTokensFirstInOrder_SameAtBytesAndWords()
    {
        var system = WithCustom();
        var data = Corpus(system);
        string bytes = Generate(new TokenizerSpec { Level = TokenizerLevel.Bytes, Vocab = 600, SystemTokens = system }, data, "ids-bytes");
        string words = Generate(new TokenizerSpec { Level = TokenizerLevel.Words, Vocab = 600, SystemTokens = system }, data, "ids-words");
        JsonArray Added(string run) => JsonNode.Parse(File.ReadAllText(Path.Combine(run, "tokenizer.json")))!["added_tokens"]!.AsArray();
        var a = Added(bytes);
        var b = Added(words);
        Assert.Equal(a.ToJsonString(), b.ToJsonString());
        for (int i = 0; i < system.Count; i++)
        {
            Assert.Equal(i, (int)a[i]!["id"]!);
            Assert.Equal(system[i].Text, (string)a[i]!["content"]!);
            Assert.True((bool)a[i]!["special"]!);
        }
        Assert.Equal("<|reserved_0|>", (string)a[system.Count]!["content"]!);
        Assert.Equal(Custom, system[^1].Text);
        Assert.Null(system[^1].Purpose);
    }

    [Fact]
    public void Settings_Override_Custom_Groups_Remove()
    {
        var defaults = SystemTokens.Defaults();
        Assert.Equal(
            ["end_of_text", "turn_start", "turn_end", "role_system", "role_developer", "role_user", "role_assistant", "role_tool",
             "think_start", "think_end", "tool_call_start", "tool_call_end", "tool_response_start", "tool_response_end"],
            defaults.Select(t => t.Purpose!).ToArray());

        var list = SystemTokens.Defaults();
        SystemTokens.Set(list, SystemTokens.TurnEnd, "<|eot|>");
        Assert.Equal(2, list.FindIndex(t => t.Text == "<|eot|>"));
        SystemTokens.Set(list, null, Custom);
        Assert.Equal(Custom, list[^1].Text);

        SystemTokens.SetGroup(list, "vision", on: true);
        int image = list.FindIndex(t => t.Purpose == SystemTokens.Image);
        Assert.True(image > list.FindIndex(t => t.Purpose == SystemTokens.ToolResponseEnd) && image < list.Count - 1, "vision goes in its place, before the custom token");
        SystemTokens.SetGroup(list, "tools", on: false);
        Assert.DoesNotContain(list, t => t.Purpose is "tool_call_start" or "tool_call_end" or "tool_response_start" or "tool_response_end");
        SystemTokens.Remove(list, SystemTokens.RoleDeveloper);
        Assert.DoesNotContain(list, t => t.Purpose == SystemTokens.RoleDeveloper);

        Assert.Throws<TokenizerException>(() => SystemTokens.SetGroup(list, "core", on: false));
        Assert.Throws<TokenizerException>(() => SystemTokens.Remove(list, SystemTokens.EndOfText));
        Assert.Throws<TokenizerException>(() => SystemTokens.SetGroup(list, "video", on: true));
        Assert.Equal(["end_of_text"], SystemTokens.ForGroups([]).Select(t => t.Purpose!).ToArray());

        // A set without tools writes no tool-call or tool-response tokens and still a template.
        var spec = new TokenizerSpec { Level = TokenizerLevel.Bytes, Vocab = 300, SystemTokens = list };
        string run = Generate(spec, Corpus(list), "settings");
        var config = JsonNode.Parse(File.ReadAllText(Path.Combine(run, "tokenizer_config.json")))!;
        Assert.Equal("<|eot|>", (string)config["eos_token"]!);
        Assert.Contains("<|image|>", (string)config["chat_template"]!);
        var generation = JsonNode.Parse(File.ReadAllText(Path.Combine(run, "generation_config.json")))!;
        Assert.Equal([0, 2], generation["eos_token_id"]!.AsArray().Select(x => (int)x!).ToArray());
        Assert.Equal(0, (int)generation["pad_token_id"]!);
        var extra = config["additional_special_tokens"]!.AsArray().Select(x => (string)x!).ToList();
        Assert.Contains(Custom, extra);
        Assert.DoesNotContain("<|eot|>", extra);
    }

    [Fact]
    public void Pad_WhenGiven_IsThePadToken()
    {
        var list = SystemTokens.Defaults();
        SystemTokens.Set(list, SystemTokens.Pad, "<|pad|>");
        Assert.Equal(1, list.FindIndex(t => t.Purpose == SystemTokens.Pad));
        var spec = new TokenizerSpec { Level = TokenizerLevel.Bytes, Vocab = 300, SystemTokens = list };
        string run = Generate(spec, Corpus(list), "pad");
        var generation = JsonNode.Parse(File.ReadAllText(Path.Combine(run, "generation_config.json")))!;
        Assert.Equal(1, (int)generation["pad_token_id"]!);
        Assert.Equal([0, 3], generation["eos_token_id"]!.AsArray().Select(x => (int)x!).ToArray());
    }

    [Fact]
    public void FileForm_AndDuplicatesRefused()
    {
        var list = WithCustom();
        string asList = Path.Combine(_dir, "list.json");
        File.WriteAllText(asList, SystemTokens.ToJson(list).ToJsonString());
        string asObject = Path.Combine(_dir, "object.json");
        File.WriteAllText(asObject, new JsonObject { ["system_tokens"] = SystemTokens.ToJson(list) }.ToJsonString());
        Assert.Equal(list, SystemTokens.Load(asList));
        Assert.Equal(list, SystemTokens.Load(asObject));

        // The spec carries the list and reads it back.
        var spec = new TokenizerSpec { SystemTokens = list };
        Assert.Equal(list, TokenizerSpec.FromJson(spec.ToJson()).SystemTokens);

        var twiceText = SystemTokens.Defaults();
        twiceText.Add(new SystemToken(null, "<think>"));
        Assert.Contains("'<think>' is given twice", Assert.Throws<TokenizerException>(() => SystemTokens.Validate(twiceText)).Message);
        var twicePurpose = SystemTokens.Defaults();
        twicePurpose.Add(new SystemToken(SystemTokens.ThinkStart, "<reason>"));
        Assert.Contains("'think_start' is given twice", Assert.Throws<TokenizerException>(() => SystemTokens.Validate(twicePurpose)).Message);
        var noEnd = SystemTokens.Defaults().Where(t => t.Purpose != SystemTokens.EndOfText).ToList();
        Assert.Contains("end_of_text", Assert.Throws<TokenizerException>(() => SystemTokens.Validate(noEnd)).Message);
        Assert.Throws<TokenizerException>(() => new TokenizerSpec { SystemTokens = twiceText }.Validate());
        Assert.Throws<TokenizerException>(() => new TokenizerSpec { Tokens = ["<think>"] }.Validate());
    }

    [Theory]
    [InlineData("bytes")]
    [InlineData("words")]
    public void ChatTemplate_RendersWithTheRepositoryJinja_AndEachSystemTokenIsOneId(string level)
    {
        var system = SystemTokens.Defaults();
        var spec = new TokenizerSpec { Level = TokenizerSpec.ParseLevel(level), Vocab = 600, SystemTokens = system };
        string run = Generate(spec, Corpus(system), "template-" + level);
        var config = JsonNode.Parse(File.ReadAllText(Path.Combine(run, "tokenizer_config.json")))!;
        var template = ChatTemplate.Parse((string)config["chat_template"]!);

        var tools = JsonDocument.Parse("""
            [{"type": "function", "function": {"name": "read_file", "description": "Reads a file.",
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
            """).RootElement.EnumerateArray().ToList();
        var call = new ChatToolCall("read_file", JsonDocument.Parse("""{"path": "a.txt"}""").RootElement) { Id = "call1" };
        var messages = new List<ChatMessage>
        {
            new("system", "You are terse."),
            new("developer", "Answer in English."),
            new("user", "What is in a.txt?"),
            new("assistant", "") { Reasoning = "I should read it.", ToolCalls = [call] },
            new("tool", "hello") { CallId = "call1" },
            new("assistant", "It says hello."),
            new("user", "Thanks."),
        };
        string text = template.Render(messages, thinking: true, tools, generation: true);
        Assert.Equal(
            "<|im_start|><|system|>\nYou are terse.\n\n# Tools", text[..text.IndexOf("# Tools", StringComparison.Ordinal)] + "# Tools");
        Assert.Contains("<|im_start|><|developer|>\nAnswer in English.<|im_end|>\n", text);
        Assert.Contains("<|im_start|><|assistant|>\n<think>\nI should read it.\n</think>\n\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.txt\"}}\n</tool_call><|im_end|>\n", text);
        Assert.Contains("<|im_start|><|tool|>\n<tool_response>\nhello\n</tool_response><|im_end|>\n", text);
        Assert.EndsWith("<|im_start|><|assistant|>\n<think>\n", text);
        string off = template.Render(messages, thinking: false, tools, generation: true);
        Assert.EndsWith("<|im_start|><|assistant|>\n<think>\n\n</think>\n\n", off);

        var tokenizer = Load(run);
        AssertOneIdEach(tokenizer, system, text);
        foreach (var t in system.Where(t => t.Purpose is not (SystemTokens.EndOfText)))
        {
            Assert.Contains(t.Text, text);
        }

        // The server's probe reads this template: tools, calls and results are written, reasoning is marked.
        var dialect = template.Dialect;
        Assert.True(dialect.WritesTools);
        Assert.True(dialect.WritesCalls);
        Assert.True(dialect.WritesResults);
        Assert.Equal("<think>", dialect.ThinkOpenMark);
        string applied = template.Apply(messages.Where(m => m.Role != "developer").ToList(), enableThinking: true, tools);
        Assert.True(dialect.OpensThinking(applied));
    }

    [Fact]
    public void ChatTemplate_WithoutRoleTokens_WritesRoleNames()
    {
        var list = SystemTokens.Defaults().Where(t => t.Purpose is not { } p || !p.StartsWith("role_", StringComparison.Ordinal)).ToList();
        var template = ChatTemplate.Parse(TokenizerFiles.ChatTemplate(list)!);
        string text = template.Render([new ChatMessage("system", "S"), new ChatMessage("user", "U")], false, null, true);
        Assert.Equal("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", text);
        Assert.Null(TokenizerFiles.ChatTemplate(SystemTokens.ForGroups([])));
    }
}
