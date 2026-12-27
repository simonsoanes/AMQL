using System.Text.Json;
using Amql.Cli;

namespace Amql.Tests;

/// <summary>The prompts <see cref="DecisionLayout"/> writes from a container's <c>decision.json</c>: every word but
/// the labels and separators comes from the file.</summary>
public sealed class DecisionLayoutTests
{
    private static JsonElement Json(string s) => JsonDocument.Parse(s).RootElement.Clone();
    private static readonly string[] Labels = ["A", "B", "C", "D"];

    private static List<string> Render(string layout, string state, string questions, string? template = null)
    {
        using var dir = new TempDir();
        File.WriteAllText(Path.Combine(dir.Path, "chat_template.jinja"), template ??
            "{% for m in messages %}<{{ m.role }}>{{ m.content }}</>\n{% endfor %}<assistant><think>\n\n</think>\n\n\n");
        File.WriteAllText(Path.Combine(dir.Path, "tokenizer_config.json"), "{}");
        return DecisionLayout.Parse(Json(layout))!.Render(Json(state),
            Json(questions).EnumerateObject().Select(p => (p.Name, p.Value)).ToList(), ChatTemplate.Load(dir.Path)!, Labels).Select(p => p.Text).ToList();
    }

    private const string Three = """
        {"a":{"type":"choice","instructions":"Pick.","criteria":{"x":"ex","y":null}},
         "b":{"type":"noul","instructions":"Is it?","criteria":{"true":"It is."}},
         "c":{"type":"score","instructions":"How much?","criteria":["low","high"]}}
        """;

    private const string OptionsLayout = """{"renderer":"options","instruction":"Judge it.","answer":"Answer:"}""";

    [Fact]
    public void Options_Layout_Flattens_The_State_And_Opens_The_Answer()
    {
        var prompts = Render(OptionsLayout, """{"id":7,"ok":true,"none":null,"text":"one\ntwo","tags":["p",{"q":1.5}]}""", Three);
        string before = "<user>id: 7\nok: True\nnone: None\ntext:\n  one\n  two\ntags:\n  - p\n  - q: 1.5</>\n<user>Judge it.\n\nQuestion: ";
        string after = "</>\n<assistant><think>\n\n</think>\n\nAnswer:";
        Assert.Equal(before + "Pick.\nOptions:\nA. x: ex\nB. y" + after, prompts[0]);
        Assert.Equal(before + "Is it?\nOptions:\nA. Yes: It is.\nB. No: no" + after, prompts[1]);
        Assert.Equal(before + "How much?\nOptions:\nA. 0: low\nB. 1: high" + after, prompts[2]);
    }

    [Fact]
    public void Options_Layout_Keeps_A_Conversation_As_Turns()
    {
        string turns = """[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"},{"role":"user","content":"bye"}]""";
        string q = """{"b":{"type":"noul","instructions":"Rude?"}}""";
        string ask = "Judge it.\n\nQuestion: Rude?\nOptions:\nA. Yes: yes\nB. No: no</>\n<assistant><think>\n\n</think>\n\nAnswer:";
        Assert.Equal("<user>hi</>\n<assistant>hello</>\n<user>bye</>\n<user>" + ask, Render(OptionsLayout, turns, q)[0]);
        Assert.Equal(Render(OptionsLayout, turns, q)[0], Render(OptionsLayout, $"{{\"messages\":{turns}}}", q)[0]);
        // A template that wants the turns to alternate gets the question in the last user turn.
        string strict = "{% for m in messages %}{% if not loop.first and m.role == messages[loop.index0 - 1].role %}{{ raise_exception('alternate') }}{% endif %}" +
            "<{{ m.role }}>{{ m.content }}</>\n{% endfor %}<assistant><think>\n\n</think>\n\n\n";
        Assert.Equal("<user>hi</>\n<assistant>hello</>\n<user>bye\n\n" + ask, Render(OptionsLayout, turns, q, strict)[0]);
        // Other roles are data, not turns.
        Assert.StartsWith("<user>-\n", Render(OptionsLayout, """[{"role":"customer","content":"hi"}]""", q)[0]);
    }

    [Fact]
    public void Record_Layout_Is_One_Json_Record_A_Question()
    {
        var prompts = Render("""{"renderer":"record","system":"S"}""", """{"n":"é","v":[1,true]}""", Three);
        string before = "<system>S</>\n<user>{\"state\": {\"n\": \"é\", \"v\": [1, true]}, \"question\": ";
        // The template engine, as Jinja does, drops a template's own last line break.
        Assert.StartsWith(before + "\"Pick.\", \"options\": [{\"label\": \"A\", \"key\": \"x\", \"description\": \"ex\"}, ", prompts[0]);
        Assert.Contains("[{\"label\": \"A\", \"key\": \"yes\", \"description\": \"It is.\"}, {\"label\": \"B\", \"key\": \"no\", ", prompts[1]);
        Assert.EndsWith("]}</>\n<assistant><think>\n\n</think>\n\n", prompts[2]);
    }

    [Fact]
    public void Text_Layout_Fills_Its_Places_Once()
    {
        string layout = """{"renderer":"text","system":"S","user":"State:\n{state}\n\nQ: {question}\n{options}\nEnd","option":"{label}) {text}","no":"nay","yes":"yea"}""";
        var prompts = Render(layout, "\"a {options} b\"", Three);
        string before = "<system>S</>\n<user>State:\na {options} b\n\nQ: ", after = "\nEnd</>\n<assistant><think>\n\n</think>\n\n";
        Assert.Equal(before + "Pick.\nA) x: ex\nB) y" + after, prompts[0]);
        Assert.Equal(before + "Is it?\nA) nay\nB) It is." + after, prompts[1]);
        Assert.Equal(before + "How much?\nA) low\nB) high" + after, prompts[2]);
    }

    [Theory]
    [InlineData("""{"instructions":"x?","type":"choice","criteria":{"a":null,"b":null,"c":null,"d":null,"e":null}}""")]
    [InlineData("""{"instructions":"x?","type":"choice","criteria":{"a":1,"b":null}}""")]
    [InlineData("""{"instructions":"x?","type":"choice","criteria":{"a":null}}""")]
    [InlineData("""{"instructions":"x?","type":"choice","criteria":["a","b"]}""")]
    [InlineData("""{"instructions":"x?","type":"score","criteria":["a",2]}""")]
    [InlineData("""{"instructions":"x?","type":"noul","criteria":{"true":null}}""")]
    public void Bad_Questions_Are_The_Callers_Error(string question) =>
        Assert.Throws<DecisionRequestException>(() => Render(OptionsLayout, "\"s\"", $"{{\"q\":{question}}}"));

    [Fact]
    public void An_Unknown_Renderer_Is_Not_A_Decision_Model()
    {
        Assert.Null(DecisionLayout.Parse(Json("""{"renderer":"other"}""")));
        Assert.Null(DecisionLayout.Parse(Json("[]")));
        Assert.Equal("tev1", DecisionLayout.Parse(Json("""{"renderer":"tev1"}"""))!.Renderer);
    }

    [Fact]
    public void Shared_Prefix_Leaves_Every_Prompt_A_Token()
    {
        Assert.Equal(2, Tev1DecisionEngine.SharedPrefix([[1, 2, 3], [1, 2, 4, 5]]));
        Assert.Equal(2, Tev1DecisionEngine.SharedPrefix([[1, 2, 3], [1, 2, 3]]));
        Assert.Equal(0, Tev1DecisionEngine.SharedPrefix([[1], [1, 2]]));
        Assert.Equal(0, Tev1DecisionEngine.SharedPrefix([[9, 2, 3], [1, 2, 3]]));
    }
}
