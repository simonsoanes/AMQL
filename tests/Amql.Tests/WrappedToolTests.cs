using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Server;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Tools reached through one wrapper function (<see cref="WrappedTools"/>): the wrapper's <c>name</c> is one of theirs and comes
/// first, its <c>arguments</c> are then that tool's, in every form calls are written in, and a schema that is unclear leaves
/// what it describes free.
/// </summary>
public sealed class WrappedToolTests(ITestOutputHelper output)
{
    private const string Wrapper = """{"type":"function","function":{"name":"call_tool","description":"c","parameters":{"type":"object","required":["name"],"properties":{"name":{"type":"string"},"arguments":{"type":"object"}}}}}""";

    private static readonly List<JsonElement> Tools = JsonDocument.Parse($$$$"""
        [{{{{Wrapper}}}},{"type":"function","function":{"name":"read","description":"r","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}},"required":["path"]}}}]
        """).RootElement.EnumerateArray().Select(t => t.Clone()).ToList();

    private const string Inner = """
        [{"name":"send_mail","parameters":{"type":"object","properties":{"to":{"type":"string"},"urgent":{"type":"boolean"},"kind":{"type":"string","enum":["note","memo"]},
            "parts":{"type":"array","items":{"type":"object","properties":{"text":{"type":"string"},"n":{"type":"integer"}},"required":["text"]}}},"required":["to"]}},
         {"name":"send","parameters":{"type":"object","properties":{"all":{"type":"boolean"}}}},
         {"name":"now","parameters":{"type":"object","properties":{}}},
         {"name":"anything"},
         {"name":"read"}]
        """;

    private static (ToolGrammar Grammar, string Said) Compile(string tools, IReadOnlyList<JsonElement>? offered = null, SeenArguments? seen = null, string function = "call_tool")
    {
        using var doc = JsonDocument.Parse("{\"amql\":{\"call_tool\":{\"function\":\"" + function + "\",\"tools\":" + tools + "}}}");
        var (grammar, said) = WrappedTools.Read(doc.RootElement)!.For(offered ?? Tools, callsHeld: true);
        return (ToolGrammar.Compile(offered ?? Tools).WithWrapped(grammar, seen).WithSeen(seen), said);
    }

    public static IEnumerable<object[]> Forms() => ChatDialectTests.FormNames();

    /// <summary>How far a call as the template writes it is taken, and whether it ends there.</summary>
    private static (bool Whole, string Left) Takes(ChatTemplate template, ToolGrammar grammar, string tool, string arguments, int piece = 1)
    {
        var syntax = new CallSyntax(template.Dialect.Calls!);
        var call = new ChatToolCall(tool, JsonDocument.Parse(arguments).RootElement.Clone()) { Id = "call00000" };
        string text = template.Render([new ChatMessage("user", "QUESTION"), new ChatMessage("assistant", "") { ToolCalls = [call] }], false, Tools, false);
        int open = text.IndexOf(syntax.Open, text.LastIndexOf("QUESTION", StringComparison.Ordinal), StringComparison.Ordinal);
        return Takes(syntax, grammar, text[(open + syntax.Open.Length)..], piece);
    }

    private static (bool Whole, string Left) Takes(CallSyntax syntax, ToolGrammar grammar, string rest, int piece = 1)
    {
        var c = syntax.Constraint(grammar);
        while (!c.Done && rest.Length > 0)
        {
            string part = rest[..Math.Min(piece, rest.Length)];
            while (part.Length > 1 && !c.Accepts(part))
            {
                part = part[..^1];
            }
            if (!c.Accepts(part))
            {
                return (false, rest);
            }
            c.Advance(part);
            rest = rest[part.Length..];
        }
        return (c.Done, rest);
    }

    [Theory]
    [MemberData(nameof(Forms))]
    public void Calls_That_Fit_Are_Taken_In_Every_Form(string form) => Fit(ChatDialectTests.Template(form), form);

    [Fact]
    public void Calls_That_Fit_Are_Taken_As_Qwen_Writes_Them() => Fit(Templates.Qwen, "qwen");

    /// <summary>Gemma's template writes a call's arguments sorted, so "arguments" before "name"; its model is held to the name
    /// first all the same, as nothing could hold the arguments otherwise.</summary>
    [Theory]
    [InlineData("name:<|\"|>send_mail<|\"|>,arguments:{to:<|\"|>a b<|\"|>,parts:[{text:<|\"|><|\"|>}]}", true)]
    [InlineData("name:<|\"|>send<|\"|>,arguments:{}", true)]
    [InlineData("name:<|\"|>now<|\"|>", true)]
    [InlineData("name:<|\"|>anything<|\"|>,arguments:{made:{up:[1,null]}}", true)]
    [InlineData("name:<|\"|>send_mail<|\"|>", false)]
    [InlineData("name:<|\"|>send_mail<|\"|>,arguments:{to:<|\"|>a<|\"|>,cc:1}", false)]
    [InlineData("name:<|\"|>send<|\"|>,arguments:{to:<|\"|>a<|\"|>}", false)]
    [InlineData("name:<|\"|>delete<|\"|>", false)]
    [InlineData("arguments:{},name:<|\"|>send<|\"|>", false)]
    public void Gemma_Names_The_Tool_First(string inside, bool fits)
    {
        foreach (int piece in new[] { 1, 5 })
        {
            Assert.Equal(fits, Takes(Templates.GemmaCalls, Compile(Inner).Grammar, "call:call_tool{" + inside + "}<tool_call|>", piece).Whole);
        }
    }

    private static void Fit(ChatTemplate template, string form)
    {
        var grammar = Compile(Inner).Grammar;
        foreach (string call in new[]
        {
            """{"name":"send_mail","arguments":{"to":"a b"}}""",
            """{"name":"send_mail","arguments":{"parts":[{"text":"x","n":1},{"text":""}],"kind":"memo","to":"é","urgent":false}}""",
            """{"name":"send","arguments":{"all":true}}""",
            """{"name":"send","arguments":{}}""",
            """{"name":"send"}""",
            """{"name":"now"}""",
            """{"name":"now","arguments":{}}""",
            """{"name":"anything","arguments":{"made":{"up":[1,"two",null]}}}""",
            """{"name":"anything"}""",
            """{"name":"read","arguments":{"path":"a.cs","limit":3}}""",   // the request's own function, by its own schema
        })
        {
            foreach (int piece in new[] { 1, 4, 1000 })
            {
                var (whole, rest) = Takes(template, grammar, "call_tool", call, piece);
                Assert.True(whole, $"{form}: {call} refused at {rest}");
            }
        }
        // A function called as itself is held as before.
        Assert.True(Takes(template, grammar, "read", """{"path":"x"}""").Whole);
        Assert.False(Takes(template, grammar, "read", """{"limit":2}""").Whole);
    }

    [Theory]
    [MemberData(nameof(Forms))]
    public void Calls_That_Do_Not_Fit_Are_Refused_In_Every_Form(string form) => Misfit(ChatDialectTests.Template(form), form);

    [Fact]
    public void Calls_That_Do_Not_Fit_Are_Refused_As_Qwen_And_Gemma_Write_Them()
    {
        Misfit(Templates.Qwen, "qwen");
        Misfit(Templates.Gemma, "gemma");
    }

    private static void Misfit(ChatTemplate template, string form)
    {
        var grammar = Compile(Inner).Grammar;
        foreach (string call in new[]
        {
            """{"name":"delete","arguments":{}}""",                                   // no such tool
            """{"name":"call_tool","arguments":{}}""",                                // not through itself
            """{"name":"send_mai","arguments":{}}""",                                 // part of a name
            """{"arguments":{"to":"a"},"name":"send_mail"}""",                        // the name comes first
            """{"name":"send_mail"}""",                                               // arguments it requires
            """{"name":"send_mail","arguments":{}}""",
            """{"name":"send_mail","arguments":{"urgent":true}}""",
            """{"name":"send_mail","arguments":{"to":"a","cc":"b"}}""",               // not one of its arguments
            """{"name":"send_mail","arguments":{"to":"a","all":true}}""",             // another tool's
            """{"name":"send_mail","arguments":{"to":"a","urgent":"yes"}}""",
            """{"name":"send_mail","arguments":{"to":"a","kind":"letter"}}""",
            """{"name":"send_mail","arguments":{"to":"a","parts":[{"n":1}]}}""",
            """{"name":"now","arguments":{"zone":"utc"}}""",
            """{"name":"read","arguments":{"limit":3}}""",
            """{"name":"send","arguments":{"all":true},"note":"x"}""",                // not a parameter of the wrapper
        })
        {
            Assert.False(Takes(template, grammar, "call_tool", call).Whole, $"{form}: {call}");
        }
    }

    [Fact]
    public void Several_Calls_In_One_Section_Are_Each_Held()
    {
        var template = ChatDialectTests.Template("array in one section");
        var syntax = new CallSyntax(template.Dialect.Calls!);
        bool Both(string second)
        {
            string text = """[TOOL_CALLS][{"name": "call_tool", "arguments": {"name": "send_mail", "arguments": {"to": "a"}}}, {"name": "call_tool", "arguments": """ + second + "}]";
            return Takes(syntax, Compile(Inner).Grammar, text[(text.IndexOf(syntax.Open, StringComparison.Ordinal) + syntax.Open.Length)..]).Whole;
        }
        Assert.True(Both("""{"name": "send", "arguments": {"all": true}}"""));
        Assert.False(Both("""{"name": "send", "arguments": {"to": "a"}}"""));   // the first call's tool is forgotten
    }

    private static bool Writes(string schema, string arguments)
    {
        var (node, _) = OpenSchema.Arguments(JsonDocument.Parse(schema).RootElement);
        var c = new JsonConstraint(node);
        foreach (char ch in arguments)
        {
            if (!c.Accepts(ch.ToString()))
            {
                return false;
            }
            c.Advance(ch.ToString());
        }
        return c.CanEnd;
    }

    [Theory]
    // What a schema leaves open stays writable.
    [InlineData("""{"type":"object"}""", """{"a":{"b":1}}""", true)]
    [InlineData("""{}""", """{"a":1}""", true)]
    [InlineData("""true""", """{"a":1}""", true)]
    [InlineData("""{"properties":{"a":{"type":"integer"}}}""", """{"a":1}""", true)]                                                  // no type
    [InlineData("""{"properties":{"a":{"type":"integer"}}}""", """{"a":"x"}""", false)]
    [InlineData("""{"properties":{"a":{"description":"text"}}}""", """{"a":[1]}""", true)]
    [InlineData("""{"properties":{"a":{"type":"file"}}}""", """{"a":"x"}""", true)]                                                   // a type it does not know
    [InlineData("""{"properties":{"a":{"type":"string","enum":[]}}}""", """{"a":"x"}""", true)]
    [InlineData("""{"properties":{"a":{"type":"string","format":"date","pattern":"^x","minLength":9}}}""", """{"a":"y"}""", true)]   // not enforced
    [InlineData("""{"properties":{},"required":["a"]}""", """{}""", false)]                                                           // required, not described
    [InlineData("""{"properties":{},"required":["a"]}""", """{"a":[2]}""", true)]
    // additionalProperties.
    [InlineData("""{"properties":{"a":{"type":"integer"}},"required":["a"]}""", """{"a":1,"b":2}""", false)]
    [InlineData("""{"properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":true}""", """{"b":2,"a":1,"c":"x"}""", true)]
    [InlineData("""{"properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":true}""", """{"b":2}""", false)]
    [InlineData("""{"properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":true}""", """{"a":"x"}""", false)]
    [InlineData("""{"properties":{"h":{"type":"object","additionalProperties":{"type":"string"}}}}""", """{"h":{"x":"1"}}""", true)]
    [InlineData("""{"properties":{"h":{"type":"object","additionalProperties":{"type":"string"}}}}""", """{"h":{"x":1}}""", false)]
    [InlineData("""{"properties":{"a":{"type":"integer"}},"patternProperties":{"^x":{}},"additionalProperties":false}""", """{"xy":1}""", true)]
    // $ref and $defs, also to itself.
    [InlineData("""{"properties":{"a":{"$ref":"#/$defs/P"}},"$defs":{"P":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}}}""", """{"a":{"x":1}}""", true)]
    [InlineData("""{"properties":{"a":{"$ref":"#/$defs/P"}},"$defs":{"P":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}}}""", """{"a":{}}""", false)]
    [InlineData("""{"properties":{"t":{"$ref":"#/$defs/T"}},"$defs":{"T":{"type":"object","properties":{"v":{"type":"integer"},"l":{"$ref":"#/$defs/T"},"r":{"$ref":"#/$defs/T"}}}}}""", """{"t":{"l":{"l":{"v":1}},"r":{"v":2}}}""", true)]
    [InlineData("""{"properties":{"t":{"$ref":"#/$defs/T"}},"$defs":{"T":{"type":"object","properties":{"v":{"type":"integer"},"l":{"$ref":"#/$defs/T"},"r":{"$ref":"#/$defs/T"}}}}}""", """{"t":{"l":{"l":{"w":1}}}}""", false)]
    [InlineData("""{"properties":{"a":{"$ref":"#/$defs/A"}},"$defs":{"A":{"$ref":"#/$defs/A"}}}""", """{"a":[1]}""", true)]
    [InlineData("""{"properties":{"a":{"$ref":"#/$defs/A"}},"$defs":{"A":{"anyOf":[{"$ref":"#/$defs/A"},{"type":"null"}]}}}""", """{"a":[1]}""", true)]
    [InlineData("""{"properties":{"a":{"$ref":"#/$defs/none"},"b":{"$ref":"other.json"}}}""", """{"a":[1],"b":2}""", true)]
    // Unions.
    [InlineData("""{"properties":{"a":{"anyOf":[{"type":"string","enum":["x"]},{"type":"null"}]}}}""", """{"a":null}""", true)]
    [InlineData("""{"properties":{"a":{"anyOf":[{"type":"string","enum":["x"]},{"type":"null"}]}}}""", """{"a":"y"}""", false)]
    [InlineData("""{"properties":{"a":{"anyOf":[{"type":"string","enum":["x"]},{"type":"integer"}]}}}""", """{"a":"y"}""", true)]
    [InlineData("""{"properties":{"a":{"anyOf":[{"type":"string"},{"type":"integer"}]}}}""", """{"a":true}""", false)]
    [InlineData("""{"properties":{"a":{"oneOf":[{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]},{"type":"object","properties":{"x":{"type":"string"},"y":{}},"required":["y"]}]}}}""", """{"a":{"x":"s","y":1}}""", true)]
    [InlineData("""{"properties":{"a":{"anyOf":[{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]},{"type":"null"}]}}}""", """{"a":{}}""", false)]
    [InlineData("""{"properties":{"a":{"type":"string"},"b":{"type":"string"}},"anyOf":[{"required":["a"]},{"required":["b"]}]}""", """{"b":"x"}""", true)]
    [InlineData("""{"type":"object","oneOf":[{"properties":{"a":{}}},{"properties":{"b":{}}}]}""", """{"b":"x"}""", true)]
    [InlineData("""{"properties":{"a":{"allOf":[{"$ref":"#/$defs/E"}],"description":"d"}},"$defs":{"E":{"enum":["x"]}}}""", """{"a":"y"}""", false)]
    [InlineData("""{"properties":{"a":{"type":"string","nullable":true}}}""", """{"a":null}""", true)]
    [InlineData("""{"properties":{"a":{"$ref":"#/$defs/E","nullable":true},"b":{"$ref":"#/$defs/E"}},"$defs":{"E":{"enum":["x"]}}}""", """{"a":null,"b":"x"}""", true)]
    [InlineData("""{"properties":{"a":{"$ref":"#/$defs/E","nullable":true},"b":{"$ref":"#/$defs/E"}},"$defs":{"E":{"enum":["x"]}}}""", """{"a":"x","b":null}""", false)]
    [InlineData("""{"properties":{"a":{"type":"array"}}}""", """{"a":[1,{"b":[]}]}""", true)]
    [InlineData("""{"properties":{"a":{"type":"array","items":[{"type":"string"},{"type":"integer"}]}}}""", """{"a":["x",1]}""", true)]
    public void A_Schema_Holds_What_It_Says_And_Leaves_The_Rest_Free(string schema, string arguments, bool writes) =>
        Assert.Equal(writes, Writes(schema, arguments));

    [Fact]
    public void What_A_Descriptions_Words_Rule_Out_Is_Ruled_Out_Through_The_Wrapper()
    {
        const string schema = """
            {"type":"object","required":["op"],"properties":{"op":{"type":"string","enum":["replace","delete"]},
              "text":{"type":"string","description":"The new text (replace only)."},
              "a":{"type":"string","description":"Set 'a' or 'b', never both."},"b":{"type":"string"}}}
            """;
        Assert.True(Writes(schema, """{"op":"replace","text":"x","a":"1"}"""));
        Assert.False(Writes(schema, """{"op":"delete","text":"x"}"""));
        Assert.False(Writes(schema, """{"op":"delete","a":"1","b":"2"}"""));
    }

    [Fact]
    public void A_Long_Value_Is_Not_Cut_Where_The_Schema_Is_Free()
    {
        string text = new('x', 20000);
        Assert.True(Writes("""{"type":"object"}""", "{\"a\":{\"b\":[\"" + text + "\"]}}"));
    }

    [Theory]
    [MemberData(nameof(Forms))]
    public void Values_Held_To_Those_Seen_Are_Held_Through_The_Wrapper_Too(string form)
    {
        var rule = SeenValueRule.FromJson(JsonDocument.Parse("""{"send_mail":["to"],"read":["path"]}""").RootElement);
        var grammar = Compile(Inner, seen: new SeenArguments(rule, SeenValues.Of(["src/a.cs and bob"]))).Grammar;
        var template = ChatDialectTests.Template(form);
        Assert.True(Takes(template, grammar, "call_tool", """{"name":"send_mail","arguments":{"to":"bob"}}""").Whole);
        Assert.False(Takes(template, grammar, "call_tool", """{"name":"send_mail","arguments":{"to":"carol"}}""").Whole);
        Assert.False(Takes(template, grammar, "read", """{"path":"b.cs"}""").Whole);
    }

    [Fact]
    public void The_Header_Says_What_Is_Held()
    {
        Assert.Equal("call_tool: 5 tools; any arguments: anything", Compile(Inner).Said);
        Assert.Equal("ignored: no function other", Compile(Inner, function: "other").Said);
        Assert.Equal("ignored: read does not take name and arguments", Compile(Inner, function: "read").Said);
        using var doc = JsonDocument.Parse("{\"amql\":{\"call_tool\":{\"tools\":" + Inner + "}}}");
        var read = WrappedTools.Read(doc.RootElement)!;
        Assert.Equal("call_tool", read.Function);
        Assert.Equal("ignored: calls are not held to the tools", read.For(Tools, callsHeld: false).Said);
        Assert.Null(read.For(null, callsHeld: true).Grammar);
    }

    [Theory]
    [InlineData("""{}""", false)]
    [InlineData("""{"amql":{}}""", false)]
    [InlineData("""{"amql":{"call_tool":null}}""", false)]
    [InlineData("""{"amql":{"call_tool":{"tools":[]}}}""", false)]
    [InlineData("""{"amql":{"call_tool":[]}}""", true)]
    [InlineData("""{"amql":{"call_tool":{}}}""", true)]
    [InlineData("""{"amql":{"call_tool":{"tools":{}}}}""", true)]
    [InlineData("""{"amql":{"call_tool":{"tools":["x"]}}}""", true)]
    [InlineData("""{"amql":{"call_tool":{"tools":[{"parameters":{}}]}}}""", true)]
    [InlineData("""{"amql":{"call_tool":{"function":3,"tools":[{"name":"x"}]}}}""", true)]
    public void Only_The_Wrong_Shape_Is_Refused(string body, bool refused)
    {
        using var doc = JsonDocument.Parse(body);
        if (refused)
        {
            Assert.Equal(400, Assert.Throws<ApiException>(() => WrappedTools.Read(doc.RootElement)).Status);
        }
        else
        {
            Assert.Null(WrappedTools.Read(doc.RootElement));
        }
    }

    [Fact]
    public void Too_Many_Tools_Hold_Nothing_And_Say_So()
    {
        var many = new JsonArray(Enumerable.Range(0, WrappedTools.Most + 1).Select(i => (JsonNode)new JsonObject { ["name"] = $"t{i}" }).ToArray());
        Assert.Equal($"ignored: more than {WrappedTools.Most} tools", Compile(many.ToJsonString()).Said);
    }

    /// <summary>What a large catalogue costs a request (written to the test's output), loosely bounded.</summary>
    [Fact]
    public void A_Catalogue_Of_150_Tools_Costs_A_Request_Little()
    {
        var tools = new JsonArray(Enumerable.Range(0, 150).Select(i =>
        {
            var props = new JsonObject();
            for (int k = 0; k < 8; k++)
            {
                props[$"argument_{k}"] = JsonNode.Parse((k % 4) switch
                {
                    0 => """{"type":"string","description":"DESC"}""",
                    1 => """{"type":"integer","description":"DESC"}""",
                    2 => """{"type":"string","enum":["one","two","three"],"description":"DESC"}""",
                    _ => """{"type":"array","items":{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"number"}},"required":["a"]},"description":"DESC"}""",
                }).ToJsonString().Replace("DESC", string.Concat(Enumerable.Repeat($"what argument {k} of tool {i} is for and when to set it; ", 4))) is { } text ? JsonNode.Parse(text) : null;
            }
            return (JsonNode)new JsonObject
            {
                ["name"] = $"{(i % 3) switch { 0 => "get", 1 => "list", _ => "update" }}_thing_{i}",
                ["parameters"] = new JsonObject { ["type"] = "object", ["properties"] = props, ["required"] = new JsonArray("argument_0") },
            };
        }).ToArray());
        byte[] body = Encoding.UTF8.GetBytes(new JsonObject { ["amql"] = new JsonObject { ["call_tool"] = new JsonObject { ["tools"] = tools } } }.ToJsonString());
        // Uncached: every time other text.
        var fresh = new List<double>();
        for (int i = 0; i < 12; i++)
        {
            using var doc = JsonDocument.Parse(Encoding.UTF8.GetString(body).Replace("when to set it", "when to set it " + i));
            long t0 = Stopwatch.GetTimestamp();
            WrappedTools.Read(doc.RootElement)!.For(Tools, true);
            fresh.Add(Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
        }
        output.WriteLine($"never seen: {fresh.Skip(2).Order().ElementAt(5):F2} ms (first {fresh[0]:F1})");
        var ms = new double[3, 30];
        ToolGrammar grammar = null!;
        for (int i = 0; i < 30; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            using var doc = JsonDocument.Parse(body);
            long t1 = Stopwatch.GetTimestamp();
            var compiled = WrappedTools.Read(doc.RootElement)!.For(Tools, true).Grammar;
            long t2 = Stopwatch.GetTimestamp();
            grammar = ToolGrammar.Compile(Tools).WithWrapped(compiled);
            long t3 = Stopwatch.GetTimestamp();
            (ms[0, i], ms[1, i], ms[2, i]) = (Stopwatch.GetElapsedTime(t0, t1).TotalMilliseconds, Stopwatch.GetElapsedTime(t1, t2).TotalMilliseconds, Stopwatch.GetElapsedTime(t2, t3).TotalMilliseconds);
        }
        double Median(int row) => Enumerable.Range(5, 25).Select(i => ms[row, i]).Order().ElementAt(12);
        output.WriteLine($"{body.Length / 1024} KB: parse {Median(0):F2} ms (first {ms[0, 0]:F1}), compile {Median(1):F2} ms (first {ms[1, 0]:F1}), grammar {Median(2):F2} ms (first {ms[2, 0]:F1})");

        foreach (var (syntax, open) in new[]
        {
            (Templates.QwenCalls, "\n<function=call_tool>\n<parameter=name>\n"),
            (new CallSyntax(ChatDialectTests.Template("hermes").Dialect.Calls!), "\n{\"name\": \"call_tool\", \"arguments\": {\"name\": \""),
        })
        {
            var c = syntax.Constraint(grammar);
            c.Advance(open);
            string[] pieces = Enumerable.Range(0, 1000).Select(i => i % 5 == 0 ? "get_thing" : "word" + i).ToArray();
            long from = Stopwatch.GetTimestamp();
            int taken = Enumerable.Range(0, 20).Sum(_ => pieces.Count(c.Accepts));
            output.WriteLine($"at the name: {Stopwatch.GetElapsedTime(from).TotalMicroseconds / 20000:F2} us a candidate token ({taken} taken)");
        }
        Assert.True(Median(1) + Median(2) < 50);
    }
}
