using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;

namespace Amql.Tests;

/// <summary>
/// The Tev1 generative-decision contract, emulated from Ollama's
/// <c>/v1/systemone</c>: the prompt rendering (Python-style JSON, option
/// labels and defaults), the request limits, and the answer math. The
/// confidence goldens are Ollama's own answers for the reference request,
/// so the formula is pinned to the implementation being emulated.
/// </summary>
public sealed class Tev1DecisionTests
{
    private static JsonElement Json(string s) => JsonDocument.Parse(s).RootElement.Clone();

    private static readonly JsonElement TicketState =
        Json("""{"ticket": "I was charged twice. Please refund the extra payment."}""");

    // ── rendering ───────────────────────────────────────────────────────

    private static JsonArray RefundSchema()
    {
        var q = Json("""{"type":"noul","instructions":"Is the customer requesting a refund?","criteria":{"false":"No refund is requested","true":"The customer requests a refund"}}""");
        var schema = new JsonArray();
        schema.Add(new JsonObject
        {
            ["name"] = "refund",
            ["description"] = "Is the customer requesting a refund?",
            ["choices"] = Tev1DecisionEngine.Compile("refund", q).SchemaChoices.DeepClone(),
        });
        return schema;
    }

    [Fact]
    public void UserPayload_Matches_Python_JsonDumps()
    {
        // The full state-and-schema payload, then the requested field —
        // the golden is Python json.dumps(ensure_ascii=False) of the same.
        string expected =
            "{\"context\": \"{\\\"ticket\\\": \\\"I was charged twice. Please refund the extra payment.\\\"}\", \"schema\": [{\"name\": \"refund\", \"description\": \"Is the customer requesting a refund?\", \"choices\": [{\"code\": \"A\", \"value\": false, \"description\": \"No refund is requested\"}, {\"code\": \"B\", \"value\": true, \"description\": \"The customer requests a refund\"}]}]}\n\nRequested field: \"refund\"";
        Assert.Equal(expected, Tev1DecisionEngine.UserPayload(TicketState, RefundSchema(), "refund"));
    }

    [Fact]
    public void UserPayload_String_State_Unicode_And_Delimiters()
    {
        var q = Json("""{"type":"noul","instructions":"greeting?"}""");
        var schema = new JsonArray();
        schema.Add(new JsonObject
        {
            ["name"] = "q",
            ["description"] = "greeting?",
            ["choices"] = Tev1DecisionEngine.Compile("q", q).SchemaChoices.DeepClone(),
        });
        // ensure_ascii=False keeps non-ASCII literal; < > become < >
        // in both the schema and the requested name; a criteria-less noul
        // describes its options No/Yes in the schema.
        string expected =
            "{\"context\": \"café \\\"hello\\\" \\u003cx\\u003e\", \"schema\": [{\"name\": \"q\", \"description\": \"greeting?\", \"choices\": [{\"code\": \"A\", \"value\": false, \"description\": \"No\"}, {\"code\": \"B\", \"value\": true, \"description\": \"Yes\"}]}]}\n\nRequested field: \"q\"";
        Assert.Equal(expected, Tev1DecisionEngine.UserPayload(Json("\"café \\\"hello\\\" <x>\""), schema, "q"));
    }

    [Fact]
    public void Choice_Null_Description_Omitted_From_Schema()
    {
        var q = Json("""{"type":"choice","instructions":"x?","criteria":{"allow":null,"deny":"refuse it"}}""");
        var compiled = Tev1DecisionEngine.Compile("q", q);
        Assert.False(compiled.SchemaChoices[0]!.AsObject().ContainsKey("description"));
        Assert.Equal("refuse it", compiled.SchemaChoices[1]!.AsObject()["description"]!.GetValue<string>());
        // the answer options still carry the effective description
        Assert.Equal("allow", compiled.Options[0].Description);
    }

    [Fact]
    public void Content_String_AsIs_Object_PythonStyle()
    {
        Assert.Equal("plain text", Tev1DecisionEngine.Content(Json("\"plain text\"")));
        Assert.Equal("""{"b": 1, "a": [true, null]}""",
            Tev1DecisionEngine.Content(Json("""{"b": 1, "a": [true, null]}""")));
    }

    // ── option compilation ──────────────────────────────────────────────

    [Fact]
    public void Noul_False_Is_Always_A_True_Always_B()
    {
        // criteria written true-first: the labels do not follow request order
        var q = Json("""{"type":"noul","instructions":"x?","criteria":{"true":"yes side","false":"no side"}}""");
        var options = Tev1DecisionEngine.CompileOptions("q", q);
        Assert.Equal(("A", "false", "no side"), (options[0].Label, options[0].Key, options[0].Description));
        Assert.Equal(("B", "true", "yes side"), (options[1].Label, options[1].Key, options[1].Description));
    }

    [Fact]
    public void Noul_Without_Criteria_Describes_No_Yes()
    {
        var q = Json("""{"type":"noul","instructions":"x?"}""");
        var options = Tev1DecisionEngine.CompileOptions("q", q);
        Assert.Equal("No", options[0].Description);
        Assert.Equal("Yes", options[1].Description);
    }

    [Fact]
    public void Choice_Null_Description_Becomes_The_Key()
    {
        var q = Json("""{"type":"choice","instructions":"x?","criteria":{"allow":null,"deny":"refuse it"}}""");
        var options = Tev1DecisionEngine.CompileOptions("q", q);
        Assert.Equal("allow", options[0].Description);
        Assert.Equal("refuse it", options[1].Description);
        Assert.Equal("A", options[0].Label);
        Assert.Equal("B", options[1].Label);
    }

    [Fact]
    public void Score_Levels_Are_Numbered_Keys()
    {
        var q = Json("""{"type":"score","instructions":"x?","criteria":["low","mid","high"]}""");
        var options = Tev1DecisionEngine.CompileOptions("q", q);
        Assert.Equal(new[] { "0", "1", "2" }, options.Select(o => o.Key));
        Assert.Equal(new[] { "A", "B", "C" }, options.Select(o => o.Label));
        Assert.Equal("mid", options[1].Description);
    }

    [Theory]
    [InlineData("""{"type":"choice","instructions":"x?","criteria":{"only":"one"}}""")]
    [InlineData("""{"type":"choice","instructions":"x?","criteria":{"a":""}}""")]
    [InlineData("""{"type":"noul","instructions":"x?","criteria":{"true":null}}""")]
    [InlineData("""{"type":"score","instructions":"x?","criteria":["only"]}""")]
    public void Bad_Criteria_Rejected(string question)
    {
        Assert.Throws<DecisionRequestException>(() => Tev1DecisionEngine.CompileOptions("q", Json(question)));
    }

    [Fact]
    public void Choice_Over_24_Options_Rejected()
    {
        var criteria = string.Join(",", Enumerable.Range(0, 25).Select(i => $"\"k{i}\":\"d{i}\""));
        var q = Json($"{{\"type\":\"choice\",\"instructions\":\"x?\",\"criteria\":{{{criteria}}}}}");
        Assert.Throws<DecisionRequestException>(() => Tev1DecisionEngine.CompileOptions("q", q));
    }

    // ── request limits ──────────────────────────────────────────────────

    [Fact]
    public void Questions_Over_64_Rejected()
    {
        var questions = string.Join(",", Enumerable.Range(0, 65)
            .Select(i => $"\"q{i}\":{{\"type\":\"noul\",\"instructions\":\"x?\"}}"));
        var req = Json($"{{\"state\":\"s\",\"questions\":{{{questions}}}}}");
        Assert.Throws<DecisionRequestException>(() => Tev1DecisionEngine.ValidateRequest(req));
    }

    [Theory]
    [InlineData("""{"state":"","questions":{"q":{"type":"noul","instructions":"x?"}}}""")]
    [InlineData("""{"questions":{"q":{"type":"noul","instructions":"x?"}}}""")]
    [InlineData("""{"state":"s","questions":{}}""")]
    [InlineData("""{"state":"s","questions":{"q":{"type":"pick","instructions":"x?"}}}""")]
    [InlineData("""{"state":"s","questions":{"q":{"type":"score","instructions":"x?","criteria":["a"]}}}""")]
    public void Bad_Requests_Rejected(string request)
    {
        Assert.Throws<DecisionRequestException>(() => Tev1DecisionEngine.ValidateRequest(Json(request)));
    }

    // ── answer math, pinned to Ollama's reference answers ───────────────

    [Fact]
    public void Softmax_PeakSubtracted()
    {
        var p = Tev1DecisionEngine.Softmax(new double[] { 1000, 1001, 999 });
        Assert.Equal(1.0, p.Sum(), 12);
        Assert.True(p[1] > p[0] && p[0] > p[2]);
        // shift-invariant
        var q = Tev1DecisionEngine.Softmax(new double[] { 0, 1, -1 });
        for (int i = 0; i < 3; i++)
        {
            Assert.Equal(p[i], q[i], 12);
        }
    }

    [Fact]
    public void Concentration_Matches_Ollama_Reference()
    {
        // Ollama's answers for the reference ticket request:
        // urgency confidence 0.37206789218679903, team 0.880854709252685.
        double urgency = Tev1DecisionEngine.Concentration(new[]
            { 0.16876442943421455, 0.7630032944049356, 0.06823227616084979 });
        Assert.Equal(0.37206789218679903, urgency, 12);
        double team = Tev1DecisionEngine.Concentration(new[]
            { 0.9751132708686112, 0.018279168853810035, 0.006607560277578781 });
        Assert.Equal(0.880854709252685, team, 12);
        // uniform → 0, certain → 1
        Assert.Equal(0.0, Tev1DecisionEngine.Concentration(new[] { 0.25, 0.25, 0.25, 0.25 }), 12);
        Assert.Equal(1.0, Tev1DecisionEngine.Concentration(new[] { 1.0, 0.0 }), 12);
    }

    [Fact]
    public void Score_Is_Expected_Level()
    {
        // Ollama's urgency score: Σ j·p[j] = 0.8994678467266353
        double[] p = { 0.16876442943421455, 0.7630032944049356, 0.06823227616084979 };
        double score = 0 * p[0] + 1 * p[1] + 2 * p[2];
        Assert.Equal(0.8994678467266353, score, 12);
    }
}
