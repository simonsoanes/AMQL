using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

/// <summary>Checked expressions on a server (<c>/amql/expressions</c>): no model, no GPU, no folders.</summary>
public sealed class ExpressionRoutesTests : IAsyncLifetime
{
    private WebApplication _app = null!;
    private ModelRegistry _registry = null!;
    private HttpClient _http = null!;

    public async Task InitializeAsync()
    {
        // A server with no model and no training folder: the routes need neither.
        _registry = new ModelRegistry(new LocalModelLoader(warm: false));
        _app = ServerApp.Build(_registry, new ServerSettings(ApiKey: "k", DefaultMaxTokens: 8));
        _app.Urls.Add("http://127.0.0.1:0");
        await _app.StartAsync();
        string url = _app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        _http = new HttpClient { BaseAddress = new Uri(url) };
        _http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", "k");
    }

    public async Task DisposeAsync()
    {
        _http.Dispose();
        await _app.StopAsync();
        await _app.DisposeAsync();
        await _registry.DisposeAsync();
    }

    private async Task<(HttpStatusCode Code, string Text, JsonObject Body)> Post(string path, string json, HttpClient? http = null)
    {
        using var res = await (http ?? _http).PostAsync(path, new StringContent(json, Encoding.UTF8, "application/json"));
        string text = await res.Content.ReadAsStringAsync();
        return (res.StatusCode, text, text.TrimStart().StartsWith('{') ? JsonNode.Parse(text)!.AsObject() : new JsonObject());
    }

    [Fact]
    public async Task Evaluate_answers_a_value_and_a_wrong_expression_is_an_answer_too()
    {
        var (code, text, body) = await Post("/amql/expressions/evaluate",
            """{"expression": "(price * qty) // 100 if qty >= 10 else price * qty", "inputs": {"price": 1250, "qty": 12}}""");
        Assert.Equal(HttpStatusCode.OK, code);
        Assert.Equal(150, (long)body["value"]!);
        Assert.Contains("(qty >= 10)", text);   // written as it is, not as \u003E

        (code, _, body) = await Post("/amql/expressions/evaluate", """{"expression": "price / 3", "inputs": {"price": 10}}""");
        Assert.Equal(HttpStatusCode.OK, code);
        Assert.False((bool)body["ok"]!);
        Assert.Equal("syntax", (string?)body["error"]!["kind"]);
        Assert.Equal(6, (int)body["error"]!["position"]!);
        Assert.Contains("use //", (string?)body["error"]!["message"]);
    }

    [Fact]
    public async Task Check_walks_every_tuple_and_answers_counterexamples()
    {
        const string inputs = """[{"name": "a", "type": "int", "min": 0, "max": 9}, {"name": "b", "type": "int", "min": 0, "max": 9}, {"name": "c", "type": "int", "min": 0, "max": 9}]""";
        var (code, _, body) = await Post("/amql/expressions/check",
            $$"""{"expression": "max(0, min(9, a + b - c))", "inputs": {{inputs}}, "cases": [{"inputs": {"a": 2, "b": 3, "c": 9}, "expected": 0}], "exhaustive": true}""");
        Assert.Equal(HttpStatusCode.OK, code);
        Assert.True((bool)body["passed"]!);
        Assert.Equal(1000, (int)body["exhaustive"]!["tuples"]!);

        (code, _, body) = await Post("/amql/expressions/check",
            $$"""{"expression": "min(a, b, c)", "inputs": {{inputs}}, "equals": "a + b + c - min(a, b, c) - max(a, b, c)"}""");
        Assert.Equal(HttpStatusCode.OK, code);
        Assert.False((bool)body["passed"]!);
        Assert.Equal(855, (int)body["exhaustive"]!["failed"]!);
        Assert.Equal("""{"a":0,"b":1,"c":1}""", body["counterexamples"]![0]!["inputs"]!.ToJsonString());
    }

    [Fact]
    public async Task A_misshapen_request_is_refused_as_the_servers_other_routes_refuse()
    {
        var (code, _, body) = await Post("/amql/expressions/evaluate", """{"expression": "a", "inputs": {"a": 1.5}}""");
        Assert.Equal(HttpStatusCode.BadRequest, code);
        Assert.Equal("invalid_argument", (string?)body["error"]!["code"]);
        Assert.Equal("inputs.a", (string?)body["error"]!["param"]);

        Assert.Equal(HttpStatusCode.BadRequest, (await Post("/amql/expressions/check", """{"expression": "1 + 1"}""")).Code);
        Assert.Equal(HttpStatusCode.BadRequest, (await Post("/amql/expressions/evaluate", "")).Code);
        Assert.Equal(HttpStatusCode.BadRequest, (await Post("/amql/expressions/evaluate", "[1]")).Code);

        using var anyone = new HttpClient { BaseAddress = _http.BaseAddress };
        Assert.Equal(HttpStatusCode.Unauthorized, (await Post("/amql/expressions/evaluate", """{"expression": "1 + 1"}""", anyone)).Code);
    }

    [Fact]
    public void The_routes_are_MCP_tools_a_model_is_told_how_to_use()
    {
        foreach (string name in new[] { "evaluate_expression", "check_expression" })
        {
            var op = McpCatalog.All.Single(o => o.Name == name);
            Assert.Equal("compute", op.Group);
            Assert.True(op.ReadOnly);
            Assert.Contains("Example: {\"expression\"", op.Description);
            Assert.True(McpCatalog.Schema(op).GetProperty("properties").GetProperty("body").GetProperty("properties").TryGetProperty("expression", out _));
        }
    }
}
