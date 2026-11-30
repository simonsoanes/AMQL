using System.Text;
using System.Text.Json;
using Amql.Server;

namespace Amql.Tests;

/// <summary>
/// Which steps contrastive context decoding may change: free text and the values inside a call's
/// arguments, never the opening of a call or its structure (the tool's name, parameter names, markup),
/// which are decided on the model's own logits.
/// </summary>
public sealed class ContrastRuleTests
{
    private static readonly ToolGrammar Grammar = ToolGrammar.Compile(JsonDocument.Parse("""
        [{"type":"function","function":{"name":"create_file","parameters":{"type":"object","properties":{
            "path":{"type":"string"},"content":{"type":"string"},"overwrite":{"type":"boolean"}},"required":["path","content"]}}},
         {"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{
            "path":{"type":"string"}},"required":["path"]}}}]
        """).RootElement.EnumerateArray().Select(t => t.Clone()).ToList());

    /// <summary>The characters of a call a character at a time that the rule would contrast, were
    /// each the model's own first choice.</summary>
    private static string Contrasted(CallSyntax syntax, string call)
    {
        var c = syntax.Constraint(Grammar);
        var sb = new StringBuilder();
        foreach (char ch in call)
        {
            string piece = ch.ToString();
            if (ContrastRule.Contrasts(c, callMayOpen: false, syntax.Open, 0, piece, false))
            {
                sb.Append(ch);
            }
            Assert.True(c.Accepts(piece), $"'{piece}' refused");
            c.Advance(piece);
        }
        Assert.True(c.Done);
        return sb.ToString();
    }

    [Fact]
    public void In_A_Marked_Call_Only_The_Parameter_Values_Are_Contrasted()
    {
        string call = "\n<function=create_file>\n<parameter=path>\nsrc/a.cs\n</parameter>\n<parameter=content>\nclass A {}\n</parameter>\n</function>\n</tool_call>";
        string got = Contrasted(Templates.QwenCalls, call);
        Assert.DoesNotContain("create_file", got);
        Assert.DoesNotContain("parameter", got);
        Assert.DoesNotContain("function", got);
        Assert.Contains("src/a.cs", got);
        Assert.Contains("class A {}", got);
    }

    [Fact]
    public void In_An_Object_Call_Only_The_String_Values_Are_Contrasted()
    {
        string call = "call:create_file{content:<|\"|>if a:\n  x = 1\n<|\"|>,path:<|\"|>src/a.py<|\"|>,overwrite:true}<tool_call|>";
        string got = Contrasted(Templates.GemmaCalls, call);
        Assert.Equal("if a:\n  x = 1\nsrc/a.py", got);
    }

    [Fact]
    public void The_Token_That_Closes_A_Value_Is_The_Models_Own()
    {
        var c = Templates.QwenCalls.Constraint(Grammar);
        c.Advance("\n<function=read_file>\n<parameter=path>\nsrc/a");
        Assert.True(c.InValue);
        Assert.True(ContrastRule.Contrasts(c, false, Templates.QwenCalls.Open, 0, ".cs", false));
        Assert.False(ContrastRule.Contrasts(c, false, Templates.QwenCalls.Open, 0, "\n</parameter>", false));
        Assert.False(ContrastRule.Contrasts(c, false, Templates.QwenCalls.Open, 0, "</", false));
    }

    [Fact]
    public void Where_A_Call_May_Open_The_Models_Own_Choice_To_Open_One_Is_Not_Contrasted()
    {
        string open = Templates.QwenCalls.Open;
        Assert.False(ContrastRule.Contrasts(null, true, open, 0, open, false));            // the opener whole
        Assert.False(ContrastRule.Contrasts(null, true, open, 0, "\n" + open[..1], false)); // its first character
        Assert.False(ContrastRule.Contrasts(null, true, open, 2, "x", false));             // the opening under way
        Assert.False(ContrastRule.Contrasts(null, true, open, 0, "", true));               // the message ends before a call
        Assert.True(ContrastRule.Contrasts(null, true, open, 0, "Here is the file", false));
        Assert.True(ContrastRule.Contrasts(null, false, open, 0, open, false));            // no call may open: plain text
    }

    [Theory]
    [InlineData("<tool_call>", "<tool_call>", true)]
    [InlineData("<tool_call>", "\n<tool", true)]
    [InlineData("<tool_call>", "a <b", false)]
    [InlineData("<tool_call>", "x < y", false)]
    [InlineData("<tool_call>", "<tool_call>\n<function", true)]
    [InlineData("<tool_call>", "Hello", false)]
    [InlineData("", "<tool_call>", false)]
    public void A_Piece_Begins_A_Call_When_It_Writes_Or_Starts_The_Opening(string open, string piece, bool begins) =>
        Assert.Equal(begins, ContrastRule.BeginsCall(open, piece));
}
