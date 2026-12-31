using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Effort escalation over HTTP, on the tiny model with a template that writes the effort into the prompt and
/// refuses one it does not know, as Qwen 4's does. A reply of a few tokens never finishes, so it always escalates.
/// </summary>
public sealed class EscalationServerTests : IClassFixture<EscalationServerTests.Host>
{
    /// <summary>An effort whose prompt is longer than the others', so a prompt's length says which was rendered.</summary>
    private const string Long = "higher than any other effort that there is";

    public sealed class Host : IAsyncLifetime
    {
        private readonly TempDir _dir = new();
        private readonly List<ModelHost> _models = new();
        private WebApplication _app = null!;
        public HttpClient Client { get; private set; } = null!;

        public async Task InitializeAsync()
        {
            string source = Path.Combine(_dir.Path, "src");
            Directory.CreateDirectory(source);
            foreach (string f in Directory.GetFiles(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny")))
            {
                File.Copy(f, Path.Combine(source, Path.GetFileName(f)));
            }
            string plain = Path.Combine(_dir.Path, "plain");
            ModelToContainer.Encode(source, plain, "qwen-lm-tiny");
            string template = Path.Combine(source, "chat_template.jinja");
            File.WriteAllText(template,
                "{%- if reasoning_effort is defined and reasoning_effort is not none and reasoning_effort != 'none' %}{%- if reasoning_effort not in ['low', 'high', '" + Long + "'] %}" +
                "{{- raise_exception('Unexpected reasoning effort') }}{%- endif %}" +
                "{{- '<|im_start|>system\\nEffort: ' ~ reasoning_effort ~ '<|im_end|>\\n' }}{%- endif %}" + File.ReadAllText(template));
            string effort = Path.Combine(_dir.Path, "effort");
            ModelToContainer.Encode(source, effort, "qwen-lm-tiny");
            _models.Add(ModelHost.Load("lm", effort));
            _models.Add(ModelHost.Load("no-effort", plain));   // its template reads no effort
            _app = ServerApp.Build(_models, new ServerSettings(DefaultMaxTokens: 8));
            _app.Urls.Add("http://127.0.0.1:0");
            await _app.StartAsync();
            Client = new HttpClient { BaseAddress = new Uri(_app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First()) };
        }

        public async Task DisposeAsync()
        {
            Client.Dispose();
            await _app.StopAsync();
            await _app.DisposeAsync();
            _models.ForEach(m => m.Dispose());
            _dir.Dispose();
        }
    }

    private readonly Host _h;

    public EscalationServerTests(Host h) => _h = h;

    private async Task<(HttpStatusCode Status, string Body)> Send(string path, string fields, string model = "lm")
    {
        string ask = path.EndsWith("responses") ? "\"input\":\"hello\",\"max_output_tokens\":4" : "\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"max_tokens\":4";
        var r = await _h.Client.PostAsync(path, new StringContent($"{{\"model\":\"{model}\",\"temperature\":0,{ask},{fields}}}", Encoding.UTF8, "application/json"));
        return (r.StatusCode, await r.Content.ReadAsStringAsync());
    }

    private async Task<JsonNode> Chat(string fields, string model = "lm")
    {
        var (status, body) = await Send("/v1/chat/completions", fields, model);
        Assert.True(status == HttpStatusCode.OK, body);
        return JsonNode.Parse(body)!;
    }

    private static List<JsonNode> Events(string body) =>
        body.Split('\n').Where(l => l.StartsWith("data: {")).Select(l => JsonNode.Parse(l[6..])!).ToList();

    private static int Prompt(JsonNode reply) => reply["usage"]!["prompt_tokens"]!.GetValue<int>();

    [Fact]
    public async Task The_Second_Reply_Is_Rendered_At_The_Effort_Escalated_To()
    {
        int low = Prompt(await Chat("\"reasoning_effort\":\"low\"")), high = Prompt(await Chat($"\"reasoning_effort\":\"{Long}\""));
        Assert.True(high > low);
        var reply = await Chat($"\"reasoning_effort\":\"low\",\"amql\":{{\"escalate\":\"{Long}\"}}");
        Assert.Equal("low", reply["amql"]!["escalated"]!["from"]!.GetValue<string>());
        Assert.Equal(Long, reply["amql"]!["escalated"]!["to"]!.GetValue<string>());
        Assert.Equal(low + high, Prompt(reply));
        Assert.Equal(8, reply["usage"]!["completion_tokens"]!.GetValue<int>());
    }

    [Fact]
    public async Task A_Request_That_Turned_Thinking_Off_Thinks_When_Escalated()
    {
        const string off = "\"chat_template_kwargs\":{\"enable_thinking\":false}";
        Assert.Null((await Chat(off))["choices"]![0]!["message"]!["reasoning_content"]);
        var reply = await Chat(off + ",\"amql\":{\"escalate\":\"high\"}");
        Assert.NotNull(reply["amql"]!["escalated"]);
        Assert.False(string.IsNullOrEmpty(reply["choices"]![0]!["message"]!["reasoning_content"]?.GetValue<string>()));
    }

    [Theory]
    [InlineData("\"reasoning_effort\":\"high\",\"amql\":{\"escalate\":\"high\"}", "lm")]   // at that effort already
    [InlineData("\"reasoning_effort\":\"low\",\"amql\":{\"escalate\":\"high\"}", "no-effort")]   // it would change nothing
    [InlineData("\"reasoning_effort\":\"low\",\"amql\":{\"escalate\":{\"to\":\"high\",\"on\":[\"looped\"]}}", "lm")]   // no signal
    [InlineData("\"response_format\":{\"type\":\"json_object\"},\"amql\":{\"escalate\":\"high\"}", "lm")]   // JSON does not reason
    public async Task A_Reply_That_Stands_Is_One_Reply(string fields, string model)
    {
        var reply = await Chat(fields, model);
        Assert.Null(reply["amql"]);
        Assert.True(reply["usage"]!["completion_tokens"]!.GetValue<int>() <= 4);
        Assert.Null(reply["choices"]![0]!["logprobs"]);   // read for the entropy, not asked for
    }

    [Theory]
    [InlineData("/v1/chat/completions")]
    [InlineData("/v1/responses")]
    public async Task An_Effort_The_Model_Does_Not_Take_Is_Refused_Before_Anything_Is_Written(string path)
    {
        var (status, body) = await Send(path, "\"stream\":true,\"amql\":{\"escalate\":\"medium\"}");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains("amql.escalate", body);
    }

    [Fact]
    public async Task A_Streamed_Chat_Reply_Is_Followed_By_Its_Marker_And_Its_Correction()
    {
        var (status, body) = await Send("/v1/chat/completions",
            "\"reasoning_effort\":\"low\",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"amql\":{\"escalate\":{\"to\":\"high\",\"say\":\"wait\"}}");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.EndsWith("data: [DONE]", body.TrimEnd());
        var events = Events(body);
        Assert.DoesNotContain(events, e => e["error"] is not null);
        int marker = events.FindIndex(e => e["amql"]?["escalated"] is not null);
        Assert.True(marker > 0);
        Assert.Empty(events[marker]["choices"]![0]!["delta"]!.AsObject());
        Assert.Equal("wait", events[marker + 1]["choices"]![0]!["delta"]!["content"]!.GetValue<string>());
        Assert.Contains(events.Skip(marker + 2), e => e["choices"]!.AsArray().Count > 0 && e["choices"]![0]!["delta"]!["reasoning_content"] is not null);
        Assert.Single(events, e => e["choices"]!.AsArray().Count > 0 && e["choices"]![0]!["finish_reason"] is not null);
        Assert.Equal(8, events[^1]["usage"]!["completion_tokens"]!.GetValue<int>());
    }

    [Fact]
    public async Task A_Streamed_Response_Numbers_The_Correction_On_And_Completes_With_It_Alone()
    {
        var (status, body) = await Send("/v1/responses", "\"stream\":true,\"amql\":{\"escalate\":{\"to\":\"high\",\"say\":\"wait\"}}");
        Assert.Equal(HttpStatusCode.OK, status);
        var events = Events(body);
        Assert.DoesNotContain(events, e => e["error"] is JsonObject);
        int marker = events.FindIndex(e => e["type"]!.GetValue<string>() == "response.escalated");
        Assert.True(marker > 0);
        // Each item has an index of its own, in order, and all the first reply's are closed before the marker.
        var added = events.Where(e => e["type"]!.GetValue<string>() == "response.output_item.added").Select(e => e["output_index"]!.GetValue<int>()).ToList();
        Assert.Equal(Enumerable.Range(0, added.Count), added);
        int Count(IEnumerable<JsonNode> of, string type) => of.Count(e => e["type"]!.GetValue<string>() == type);
        Assert.Equal(Count(events.Take(marker), "response.output_item.added"), Count(events.Take(marker), "response.output_item.done"));
        var final = events[^1]["response"]!;
        Assert.Equal("high", final["amql"]!["escalated"]!["to"]!.GetValue<string>());
        Assert.Equal(Count(events.Skip(marker), "response.output_item.done"), final["output"]!.AsArray().Count);
        Assert.DoesNotContain("wait", final["output"]!.ToJsonString());
        Assert.Equal(8, final["usage"]!["output_tokens"]!.GetValue<int>());
    }

    [Fact]
    public async Task A_Whole_Response_Escalates_With_The_Note()
    {
        var (status, body) = await Send("/v1/responses", "\"amql\":{\"escalate\":\"high\"}");
        Assert.True(status == HttpStatusCode.OK, body);
        var reply = JsonNode.Parse(body)!;
        Assert.Equal("high", reply["amql"]!["escalated"]!["to"]!.GetValue<string>());
        Assert.Equal(8, reply["usage"]!["output_tokens"]!.GetValue<int>());
    }
}
