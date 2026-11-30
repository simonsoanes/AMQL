using System.Text.Json;
using Amql.Cli;
using Amql.Server;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The seen-value rule for tool calls (<c>"seen_values"</c>, <c>--seen-values</c>): an argument the client
/// names may only be a path made of names the conversation's user messages and tool results hold, so a
/// model cannot invent a file's path; every other argument, and every other tool, is held only as before.
/// </summary>
public sealed class SeenValueConstraintTests
{
    private static readonly List<JsonElement> Tools = JsonDocument.Parse("""
        [{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{
            "path":{"type":"string"},"start_line":{"type":"integer"}},"required":["path"]}}},
         {"type":"function","function":{"name":"create_file","parameters":{"type":"object","properties":{
            "path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}},
         {"type":"function","function":{"name":"edit_file","parameters":{"type":"object","properties":{
            "path":{"type":"string"},
            "edits":{"type":"array","items":{"type":"object","properties":{
                "op":{"type":"string","enum":["replace","delete"]},"anchor":{"type":"string"}},"required":["op","anchor"]}}},
            "required":["path","edits"]}}}]
        """).RootElement.EnumerateArray().Select(t => t.Clone()).ToList();

    private const string Listing = """{"success": true, "path": "/repo", "listing": "src/\n  Program.cs  1.0 KB\n  RecurrenceRule.cs  2.1 KB\nREADME.md  300 B"}""";

    private static readonly SeenArguments Held = new(SeenValueRule.Parse("read_file:path,edit_file:path"),
        SeenValues.Of(["Please fix the recurrence bug.", Listing]));

    private static readonly ToolGrammar Grammar = ToolGrammar.Compile(Tools).WithSeen(Held);

    [Fact]
    public void Words_Are_Unbroken_Runs_And_Json_Results_Are_Read_As_Their_Strings()
    {
        var words = SeenValues.Words("Listing: src/RecurrenceRule.cs, see **README.md**. Error at src/a.cs:12: bad (C:\\repo\\x.cs) http://h/x").ToList();
        Assert.Contains("src/RecurrenceRule.cs", words);
        Assert.Contains("README.md", words);
        Assert.Contains("src/a.cs", words);
        Assert.Contains("C:\\repo\\x.cs", words);
        Assert.Contains("http://h/x", words);
        Assert.DoesNotContain("src/a.cs:12", words);

        // The listing is JSON: its "\n" is a line break, so the tree's names are names, and a path of them is a value.
        var seen = Held.Values;
        Assert.Contains("RecurrenceRule.cs", seen.Values);
        Assert.Contains("src", seen.Values);
        Assert.True(seen.Admits("src/RecurrenceRule.cs"));
        Assert.True(seen.Admits("/repo/src/Program.cs"));
        Assert.False(seen.Admits("src/Recur-Ink.cs"));
        Assert.DoesNotContain(SeenValues.Of(["""{"listing": "src/\n  a.cs"}"""]).Values, v => v.Contains('\\'));
    }

    [Theory]
    [InlineData("src/RecurrenceRule.cs", true)]
    [InlineData("RecurrenceRule.cs", true)]
    [InlineData("src\\RecurrenceRule.cs", true)]
    [InlineData("/src/RecurrenceRule.cs", true)]
    [InlineData("src/", true)]
    [InlineData("src/Recur-Ink.cs", false)]       // a name never seen
    [InlineData("src/RecurrenceRule.c", false)]   // not a whole name
    [InlineData("src//RecurrenceRule.cs", false)]  // two separators in a row
    [InlineData("/", false)]
    [InlineData("", false)]
    public void A_Value_Is_A_Path_Of_Seen_Names(string value, bool admitted) =>
        Assert.Equal(admitted, Held.Values.Admits(value));

    [Fact]
    public void A_Name_That_Is_A_Prefix_Of_Another_Is_A_Value_And_So_Is_The_Longer()
    {
        var seen = SeenValues.Of(["Rule RuleSet"]);
        Assert.True(seen.Admits("Rule"));
        Assert.True(seen.Admits("RuleSet"));
        Assert.False(seen.Admits("Rul"));
        Assert.False(seen.Admits("RuleS"));

        // In JSON the closing quote may follow either, and not a part of one.
        var node = Path(seen);
        Assert.True(Json(node, """{"path": "Rule"}"""));
        Assert.True(Json(node, """{"path": "RuleSet"}"""));
        Assert.False(Json(node, """{"path": "Rul"}"""));
        Assert.False(Json(node, """{"path": "RuleSets"}"""));
    }

    [Fact]
    public void Escapes_In_A_Json_String_Stand_For_The_Characters_They_Write()
    {
        var node = Path(SeenValues.Of(["C:\\repo\\Rule.cs and src/Rule.cs, it's"]));
        Assert.True(Json(node, """{"path": "src\/Rule.cs"}"""));
        Assert.True(Json(node, """{"path": "C:\\repo\\Rule.cs"}"""));
        Assert.True(Json(node, """{"path": "\u0073rc/Rule.cs"}"""));
        Assert.True(Json(node, """{"path": "src/Rule\u002ecs"}"""));
        Assert.False(Json(node, """{"path": "it\u0027s"}"""));   // a quote cuts a word: "it's" is no name
        Assert.False(Json(node, """{"path": "src/Rule.cs\n"}"""));
        Assert.False(Json(node, """{"path": "src/R\u0075les.cs"}"""));
        Assert.False(Json(node, "{\"path\": \"src/\tRule.cs\"}"));
    }

    [Fact]
    public void Nothing_Seen_Or_Nothing_Named_Holds_Nothing()
    {
        var body = JsonDocument.Parse("""{"seen_values": {"read_file": ["path"]}}""").RootElement;
        Assert.Null(SeenValueRule.For(body, null, []));                    // nothing seen: an empty set would dead-end
        Assert.Null(SeenValueRule.For(body, null, ["...", "  "]));         // nothing that is a name
        var rule = SeenValueRule.For(body, null, ["see a.cs"]);
        Assert.NotNull(rule);
        Assert.True(rule!.Rule.Holds("read_file", "path"));
        Assert.False(rule.Rule.Holds("create_file", "path"));

        var fallback = SeenValueRule.Parse("read_file:path");
        Assert.NotNull(SeenValueRule.For(JsonDocument.Parse("{}").RootElement, fallback, ["a.cs"]));
        Assert.Null(SeenValueRule.For(JsonDocument.Parse("""{"seen_values": {}}""").RootElement, fallback, ["a.cs"]));
        Assert.Null(SeenValueRule.For(JsonDocument.Parse("""{"seen_values": null}""").RootElement, fallback, ["a.cs"]));
        Assert.Throws<ArgumentException>(() => SeenValueRule.For(JsonDocument.Parse("""{"seen_values": ["path"]}""").RootElement, null, ["a.cs"]));
        Assert.Throws<ArgumentException>(() => SeenValueRule.Parse("read_file"));

        var grammar = ToolGrammar.Compile(Tools);
        Assert.Same(grammar, grammar.WithSeen(null));
        Assert.Same(grammar, grammar.WithSeen(new SeenArguments(SeenValueRule.Parse("other:path"), Held.Values)));
    }

    [Fact]
    public void Beyond_The_Bound_The_Latest_Names_Are_Kept()
    {
        var seen = SeenValues.Of(["alpha beta", "gamma delta"], limit: 2);
        Assert.Equal(new[] { "delta", "gamma" }, seen.Values);
        Assert.True(seen.Truncated);
        Assert.False(seen.Admits("alpha"));
        Assert.False(SeenValues.Of(["alpha beta"]).Truncated);
        Assert.False(Held.Values.Admits(new string('a', SeenValues.MaxLength + 1)));
    }

    // ── the call's grammar, in the forms templates write ──

    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    public void Bare_Values_Between_Parameter_Marks_Are_Held_Only_Where_Named(int piece)
    {
        string Read(string path, string more = "") =>
            $"\n<function=read_file>\n<parameter=path>\n{path}\n</parameter>\n{more}</function>\n</tool_call>";
        Assert.True(Valid(Templates.QwenCalls, Read("src/RecurrenceRule.cs"), piece));
        Assert.True(Valid(Templates.QwenCalls, Read("src/RecurrenceRule.cs", "<parameter=start_line>\n3\n</parameter>\n"), piece));
        Assert.True(Valid(Templates.QwenCalls, "<function=read_file><parameter=path>README.md</parameter></function></tool_call>", piece));
        Assert.False(Valid(Templates.QwenCalls, Read("src/Recur-Ink.cs"), piece));
        Assert.False(Valid(Templates.QwenCalls, Read("src/RecurrenceRule.cs", "<parameter=start_line>\nthree\n</parameter>\n"), piece));
        // A tool that creates a file is free, and an edit's other arguments are held only to their schema.
        Assert.True(Valid(Templates.QwenCalls,
            "\n<function=create_file>\n<parameter=path>\nsrc/Recur-Ink.cs\n</parameter>\n<parameter=content>\nclass A {}\n</parameter>\n</function>\n</tool_call>", piece));
        Assert.True(Valid(Templates.QwenCalls,
            "\n<function=edit_file>\n<parameter=path>\nsrc/Program.cs\n</parameter>\n<parameter=edits>\n[{\"op\": \"replace\", \"anchor\": \"L4:new\"}]\n</parameter>\n</function>\n</tool_call>", piece));
        Assert.False(Valid(Templates.QwenCalls,
            "\n<function=edit_file>\n<parameter=path>\nsrc/Program.cs\n</parameter>\n<parameter=edits>\n[{\"op\": \"rename\"", piece));
        // Without the rule the invented path is a call like any other.
        Assert.True(Valid(Templates.QwenCalls, Read("src/Recur-Ink.cs"), piece, ToolGrammar.Compile(Tools)));
    }

    /// <summary>Templates that write the arguments as one JSON object, and as a Python call.</summary>
    private static readonly (string Name, string Calls)[] Forms =
    [
        ("hermes", "{% for c in m.tool_calls %}{{ '<tool_call>\\n{\"name\": \"' + c.function.name + '\", \"arguments\": ' + (c.function.arguments | tojson) + '}\\n</tool_call>' }}{% endfor %}"),
        ("python", "{{ '<|tool_call_start|>[' }}{% for c in m.tool_calls %}{{ c.function.name + '(' }}{% for k, v in c.function.arguments.items() %}{{ k + '=' + ('%r' % (v,)) }}{% if not loop.last %}{{ ', ' }}{% endif %}{% endfor %}{{ ')' }}{% endfor %}{{ ']<|tool_call_end|>' }}"),
    ];

    [Theory]
    [InlineData("hermes")]
    [InlineData("python")]
    public void Values_In_Json_Objects_And_Python_Calls_Are_Held_Too(string form)
    {
        var template = ChatTemplate.Parse(
            "{% for m in messages %}{{ '<|s|>' + m.role + '\\n' }}{{ m.content }}{% if m.tool_calls %}" + Forms.Single(f => f.Name == form).Calls +
            "{% endif %}{{ '<|e|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|s|>assistant\\n' }}{% endif %}");
        Assert.True(template.Dialect.Calls is not null, template.Dialect.CallsRefusal);
        var syntax = new CallSyntax(template.Dialect.Calls!);
        bool python = form == "python";
        string Call(string name, string arguments)
        {
            var calls = new List<ChatToolCall> { new(name, JsonDocument.Parse(arguments).RootElement.Clone()) { Id = "call00000" } };
            string text = template.Render([new ChatMessage("user", "QUESTION"), new ChatMessage("assistant", "") { ToolCalls = calls }], false, Tools, false);
            text = text[(text.IndexOf("QUESTION", StringComparison.Ordinal) + "QUESTION".Length)..];
            text = text[(text.IndexOf(syntax.Open, StringComparison.Ordinal) + syntax.Open.Length)..];
            text = text[..text.LastIndexOf("<|e|>", StringComparison.Ordinal)];
            // The Python form is fed through the call's close only: the grammar does not take this template's
            // section close (a separate, existing limit of the Python shape, not of the rule).
            return python ? text[..(text.LastIndexOf(')') + 1)] : text;
        }
        Assert.True(Valid(syntax, Call("read_file", """{"path": "src/RecurrenceRule.cs", "start_line": 3}"""), 1, done: !python));
        Assert.True(Valid(syntax, Call("read_file", """{"path": "src\\RecurrenceRule.cs"}"""), 3, done: !python));
        Assert.True(Valid(syntax, Call("create_file", """{"path": "src/Recur-Ink.cs", "content": "it's"}"""), 1, done: !python));
        Assert.True(Valid(syntax, Call("edit_file", """{"path": "README.md", "edits": [{"op": "delete", "anchor": "L1"}]}"""), 1, done: !python));
        Assert.False(Valid(syntax, Call("read_file", """{"path": "src/Recur-Ink.cs"}"""), 1, done: !python));
        Assert.False(Valid(syntax, Call("edit_file", """{"path": "src/RecurrenceRule", "edits": []}"""), 1, done: !python));
        // Without the rule the invented path is a call like any other.
        Assert.True(Valid(syntax, Call("read_file", """{"path": "src/Recur-Ink.cs"}"""), 1, ToolGrammar.Compile(Tools), done: !python));
    }

    private static JsonSchemaNode Path(SeenValues seen)
    {
        var node = JsonSchemaNode.Compile(JsonDocument.Parse("""{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}""").RootElement);
        var path = node.Properties![0].Node.Clone();
        path.Seen = seen;
        node.Properties[0] = ("path", path, true);
        return node;
    }

    private static bool Json(JsonSchemaNode node, string text)
    {
        var c = new JsonConstraint(node);
        foreach (char ch in text)
        {
            if (!c.Accepts(ch.ToString()))
            {
                return false;
            }
            c.Advance(ch.ToString());
        }
        return c.CanEnd;
    }

    /// <summary>The whole call accepted, fed in pieces of <paramref name="piece"/> characters, and the call done
    /// (what a template writes after the point the grammar is done, such as a section's close, is not fed).</summary>
    private static bool Valid(CallSyntax syntax, string call, int piece, ToolGrammar? grammar = null, bool done = true)
    {
        var c = syntax.Constraint(grammar ?? Grammar);
        for (int i = 0; i < call.Length && !c.Done; i += piece)
        {
            string part = call.Substring(i, Math.Min(piece, call.Length - i));
            if (!c.Accepts(part))
            {
                return false;
            }
            c.Advance(part);
        }
        return c.Done || !done;
    }
}
