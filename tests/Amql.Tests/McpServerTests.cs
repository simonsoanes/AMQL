using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Cli;
using Amql.Hf;
using Amql.Merge;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using ModelContextProtocol;
using ModelContextProtocol.Client;
using ModelContextProtocol.Protocol;

namespace Amql.Tests;

/// <summary>
/// The MCP endpoint (docs/server.md, "MCP") with the protocol's own client, over the wire: every route of the server is
/// a tool, a tool answers what its route answers, and what a route refuses a caller the tool refuses too.
/// On the CPU, with fixtures/qwen-lm-tiny.
/// </summary>
public sealed class McpServerTests : IClassFixture<McpServerTests.Host>
{
    /// <summary>Draws a pixel, or waits to be told to stop.</summary>
    private sealed class Painter : IImageBackend
    {
        public static readonly byte[] Png = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3];
        public TaskCompletionSource Started { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public TaskCompletionSource Stopped { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public string Id => "paint";
        public string Quantization => "none";

        public async Task<byte[]> GeneratePngAsync(ImageRequest request, CancellationToken cancel)
        {
            if (request.Prompt == "slow")
            {
                await Task.Delay(400, cancel);
            }
            if (request.Prompt == "forever")
            {
                Started.TrySetResult();
                try
                {
                    await Task.Delay(Timeout.Infinite, cancel);
                }
                catch (OperationCanceledException)
                {
                    Stopped.TrySetResult();
                    throw;
                }
            }
            return Png;
        }
    }

    public sealed class Host : IAsyncLifetime
    {
        private readonly TempDir _dir = new();
        private ModelHost _model = null!;
        public WebApplication App { get; private set; } = null!;
        public Uri Address { get; private set; } = null!;
        public McpClient Mcp { get; private set; } = null!;
        public HttpClient Http { get; private set; } = null!;
        internal IImageBackend Images { get; } = new Painter();

        public async Task InitializeAsync()
        {
            string path = Path.Combine(_dir.Path, "lm");
            ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny"), path, "qwen-lm-tiny");
            string served = Path.Combine(_dir.Path, "backup");
            Directory.CreateDirectory(served);
            File.WriteAllBytes(Path.Combine(served, "blob.bin"), [.. Enumerable.Range(0, 256).Select(i => (byte)i)]);
            _model = ModelHost.Load("lm", path);
            App = ServerApp.Build([_model], new ServerSettings(ApiKey: "sk-test", DefaultMaxTokens: 8)
            {
                ModelStore = Path.Combine(_dir.Path, "store"),
                VoiceStore = Path.Combine(_dir.Path, "voices"),
                TrainRuns = Path.Combine(_dir.Path, "runs"),
                ProvisionServe = served,
                Images = Images,
            });
            App.Urls.Add("http://127.0.0.1:0");
            await App.StartAsync();
            Address = new Uri(App.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First());
            Http = new HttpClient { BaseAddress = Address };
            Http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", "sk-test");
            Mcp = await Connect("");
        }

        public Task<McpClient> Connect(string query, string key = "sk-test") => McpClient.CreateAsync(new HttpClientTransport(new HttpClientTransportOptions
        {
            Endpoint = new Uri(Address, "/mcp" + query),
            TransportMode = HttpTransportMode.StreamableHttp,
            AdditionalHeaders = new Dictionary<string, string> { ["Authorization"] = $"Bearer {key}" },
        }));

        public async Task DisposeAsync()
        {
            await Mcp.DisposeAsync();
            Http.Dispose();
            await App.StopAsync();
            await App.DisposeAsync();
            _model.Dispose();
            _dir.Dispose();
        }
    }

    private readonly Host _h;

    public McpServerTests(Host h) => _h = h;

    private async Task<CallToolResult> Call(string tool, object? arguments = null, CancellationToken cancel = default) =>
        await _h.Mcp.CallToolAsync(new CallToolRequestParams
        {
            Name = tool,
            Arguments = JsonSerializer.SerializeToElement(arguments ?? new { }).EnumerateObject().ToDictionary(p => p.Name, p => p.Value.Clone()),
        }, cancel);

    private static string Text(CallToolResult r) => string.Join("\n", r.Content.OfType<TextContentBlock>().Select(t => t.Text));

    private async Task<JsonNode> Json(string tool, object? arguments = null)
    {
        var r = await Call(tool, arguments);
        Assert.False(r.IsError == true, Text(r));
        return JsonNode.Parse(r.Content.OfType<TextContentBlock>().First().Text)!;
    }

    private async Task Refused(string says, string tool, object? arguments = null)
    {
        var r = await Call(tool, arguments);
        Assert.True(r.IsError);
        Assert.Contains(says, Text(r));
    }

    // ── what is offered ─────────────────────────────────────────────────

    [Fact]
    public async Task Every_route_is_a_tool_the_catalogue_describes()
    {
        var routes = ((Microsoft.AspNetCore.Routing.IEndpointRouteBuilder)_h.App).DataSources.SelectMany(s => s.Endpoints)
            .OfType<Microsoft.AspNetCore.Routing.RouteEndpoint>()
            .SelectMany(e => (e.Metadata.GetMetadata<Microsoft.AspNetCore.Routing.IHttpMethodMetadata>()?.HttpMethods ?? []).Select(m => $"{m} /{e.RoutePattern.RawText!.Trim('/')}"))
            .Where(r => !r.EndsWith(" /mcp") && !McpCatalog.Sockets.Contains(r.Split(' ')[1])).Order().ToList();
        // A route added to the server needs its line in McpCatalog.All; one taken away takes its line with it.
        Assert.Equal(routes, McpCatalog.All.Select(o => $"{o.Method} {o.Route}").Order());

        var tools = await _h.Mcp.ListToolsAsync();
        Assert.Equal(McpCatalog.All.Select(o => o.Name), tools.Select(t => t.Name));
    }

    [Fact]
    public void The_catalogue_reads()
    {
        foreach (var op in McpCatalog.All)
        {
            Assert.Matches("^[a-z0-9_]{1,64}$", op.Name);
            Assert.Contains(op.Group, McpCatalog.Groups.Keys);
            var schema = McpCatalog.Schema(op);   // throws on an argument written wrong or named twice
            Assert.Equal("object", schema.GetProperty("type").GetString());
            foreach (Match m in McpCatalog.RouteValue().Matches(op.Route))
            {
                Assert.True(schema.GetProperty("properties").TryGetProperty(m.Groups["name"].Value, out _), op.Name);
            }
        }
        Assert.Equal(McpCatalog.All.Count, McpCatalog.All.Select(o => o.Name).Distinct().Count());
    }

    [Fact]
    public void A_route_nobody_described_is_still_a_tool()
    {
        var op = McpCatalog.Undescribed("POST", "/amql/new/{name}/thing");
        Assert.Equal("post_amql_new_name_thing", op.Name);
        var schema = McpCatalog.Schema(op).GetProperty("properties");
        Assert.All(new[] { "name", "query", "body", "content" }, p => Assert.True(schema.TryGetProperty(p, out _), p));
    }

    [Fact]
    public async Task A_connection_can_ask_for_fewer_tools()
    {
        await using var few = await _h.Connect("?groups=models,system&read_only=true");
        var names = (await few.ListToolsAsync()).Select(t => t.Name).ToList();
        Assert.Contains("list_models", names);
        Assert.Contains("get_status", names);
        Assert.DoesNotContain("chat_completion", names);
        Assert.DoesNotContain("delete_model", names);
        // Not offered is not callable either.
        await Assert.ThrowsAsync<McpProtocolException>(async () => await few.CallToolAsync("delete_model", new Dictionary<string, object?> { ["id"] = "lm" }));
        Assert.NotNull(await Json("get_model", new { id = "lm" }));
    }

    // ── what a tool answers ─────────────────────────────────────────────

    [Fact]
    public async Task A_chat_answers_as_its_route_does_and_lets_its_model_go()
    {
        var body = new { model = "lm", messages = new[] { new { role = "user", content = "hello" } }, temperature = 0, max_tokens = 6 };
        using var response = await _h.Http.PostAsync("/v1/chat/completions", new StringContent(JsonSerializer.Serialize(body), Encoding.UTF8, "application/json"));
        string expected = (string)JsonNode.Parse(await response.Content.ReadAsStringAsync())!["choices"]![0]!["message"]!["content"]!;

        Assert.Equal(expected, (string?)(await Json("chat_completion", new { body }))["choices"]![0]!["message"]!["content"]);
        // Asked to stream, it still gives one answer.
        var streamed = await Json("chat_completion", new { body = new { body.model, body.messages, body.temperature, body.max_tokens, stream = true } });
        Assert.Equal("chat.completion", (string?)streamed["object"]);
        // A request holds its model until it is done with: a call that did not end would hold it for good.
        Assert.Equal(0, (int?)(await Json("get_model", new { id = "lm" }))["in_flight"]);
    }

    [Fact]
    public async Task An_expression_is_computed_by_the_server_and_a_wrong_one_says_how()
    {
        var value = await Json("evaluate_expression", new { body = new { expression = "(price * qty) // 100 if qty >= 10 else price * qty", inputs = new { price = 1250, qty = 12 } } });
        Assert.Equal(150, (long)value["value"]!);
        // An expression that is wrong is an answer the model reads, not a failed call.
        var wrong = await Json("evaluate_expression", new { body = new { expression = "late + 1", inputs = new { late = true } } });
        Assert.False((bool)wrong["ok"]!);
        Assert.Contains("write int(late)", (string?)wrong["error"]!["message"]);

        var input = new[] { new { name = "a", type = "int", min = 0, max = 9 }, new { name = "b", type = "int", min = 0, max = 9 } };
        var check = await Json("check_expression", new { body = new { expression = "max(a, b)", inputs = input, equals = "a if a > b else b" } });
        Assert.True((bool)check["passed"]!);
        Assert.Equal(100, (int)check["exhaustive"]!["tuples"]!);
        await Refused("nothing to check", "check_expression", new { body = new { expression = "1 + 1" } });
    }

    [Fact]
    public async Task A_refusal_is_the_routes_own()
    {
        await Refused("HTTP 404", "get_model", new { id = "nobody" });
        await Refused("model_not_found", "chat_completion", new { body = new { model = "nobody", messages = new[] { new { role = "user", content = "x" } } } });
        await Refused("'messages' must be", "chat_completion", new { body = new { model = "lm" } });
    }

    [Fact]
    public async Task Arguments_that_make_no_request_are_refused()
    {
        await Refused("'id' is required", "get_model");
        await Refused("takes no 'colour'", "list_models", new { colour = "red" });
        await Refused("it goes inside 'body'", "chat_completion", new { messages = Array.Empty<object>(), body = new { } });
        await Refused("cannot be", "delete_container", new { name = "../lm" });
        await Refused("cannot be", "get_provision_file", new { path = "a/../../lm/index.json" });
        await Refused("whole number", "release_container_version", new { name = "lm", n = "two" });
        await Refused("not base64", "put_training_data", new { name = "r", which = "data", content_base64 = "?" });
        await Refused("give 'content'", "put_training_data", new { name = "r", which = "data" });
        await Assert.ThrowsAsync<McpProtocolException>(() => Call("no_such_tool"));
    }

    [Fact]
    public async Task Bytes_go_in_and_come_out()
    {
        // In as text and as base64, with a query.
        Assert.Equal(9, (int?)(await Json("put_training_data", new { name = "bytes", which = "data", ext = "txt", content = "some text" }))["bytes"]);
        Assert.Equal(3, (int?)(await Json("put_training_data", new { name = "bytes", which = "eval", ext = "txt", content_base64 = Convert.ToBase64String([1, 0, 255]) }))["bytes"]);
        Assert.Equal("bytes", (string?)(await Json("get_training_run", new { name = "bytes" }))["name"]);
        Assert.True((bool?)(await Json("delete_training_run", new { name = "bytes" }))["deleted"]);

        // Out whole, and a piece.
        var whole = await Call("get_provision_file", new { path = "blob.bin" });
        Assert.Equal(256, Assert.IsType<BlobResourceContents>(Assert.Single(whole.Content.OfType<EmbeddedResourceBlock>()).Resource).DecodedData.Length);
        var piece = await Call("get_provision_file", new { path = "blob.bin", offset = 200, length = 4 });
        Assert.Equal([200, 201, 202, 203], Assert.IsType<BlobResourceContents>(Assert.Single(piece.Content.OfType<EmbeddedResourceBlock>()).Resource).DecodedData.ToArray());
        Assert.Contains("bytes 200-203/256", Text(piece));
    }

    [Fact]
    public async Task A_form_and_its_file_arrive()
    {
        // Two seconds of a tone, 16-bit mono at 8 kHz.
        var pcm = Enumerable.Range(0, 16000).SelectMany(i => BitConverter.GetBytes((short)(8000 * Math.Sin(i * 0.3)))).ToArray();
        using var wav = new MemoryStream();
        using (var w = new BinaryWriter(wav, Encoding.ASCII, leaveOpen: true))
        {
            w.Write("RIFF"u8); w.Write(36 + pcm.Length); w.Write("WAVEfmt "u8); w.Write(16); w.Write((short)1); w.Write((short)1);
            w.Write(8000); w.Write(16000); w.Write((short)2); w.Write((short)16); w.Write("data"u8); w.Write(pcm.Length); w.Write(pcm);
        }
        var files = new[] { new { filename = "tone.wav", content_base64 = Convert.ToBase64String(wav.ToArray()) } };
        await Json("add_voice", new { form = new { name = "tone", speed = 1.5 }, files });
        var voice = Assert.Single((await Json("list_voices"))["data"]!.AsArray())!;
        Assert.Contains("tone", voice.ToJsonString());
        Assert.Equal(1.5, (double?)voice["speed"]);
        await Json("update_voice", new { name = "tone", body = new { speed = 2 } });   // PATCH
        await Json("delete_voice", new { name = "tone" });
    }

    // ── a call's life ───────────────────────────────────────────────────

    [Fact]
    public async Task An_image_comes_as_an_image_with_progress_on_the_way()
    {
        var before = McpRoutes.ProgressEvery;
        McpRoutes.ProgressEvery = TimeSpan.FromMilliseconds(50);
        try
        {
            var heard = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var r = await _h.Mcp.CallToolAsync("generate_image", new Dictionary<string, object?> { ["body"] = new { prompt = "slow" } },
                new Progress<ProgressNotificationValue>(_ => heard.TrySetResult()));
            Assert.Equal(Painter.Png, Assert.Single(r.Content.OfType<ImageContentBlock>()).DecodedData.ToArray());
            Assert.DoesNotContain("b64_json", Text(r));
            await heard.Task.WaitAsync(TimeSpan.FromSeconds(10));
        }
        finally
        {
            McpRoutes.ProgressEvery = before;
        }
    }

    [Fact]
    public async Task A_client_that_gives_up_ends_its_call()
    {
        var painter = (Painter)_h.Images;
        using var give = new CancellationTokenSource();
        var call = Call("generate_image", new { body = new { prompt = "forever" } }, give.Token);
        await painter.Started.Task.WaitAsync(TimeSpan.FromSeconds(30));
        give.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => call);
        await painter.Stopped.Task.WaitAsync(TimeSpan.FromSeconds(30));
    }

    // ── who may ─────────────────────────────────────────────────────────

    private static HttpRequestMessage List(Uri address, string? key = null, string? origin = null)
    {
        var m = new HttpRequestMessage(HttpMethod.Post, new Uri(address, "/mcp"))
        {
            Content = new StringContent("""{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}""", Encoding.UTF8, "application/json"),
        };
        m.Headers.Accept.ParseAdd("application/json");
        m.Headers.Accept.ParseAdd("text/event-stream");
        m.Headers.Add("MCP-Protocol-Version", "2025-06-18");
        if (key is not null)
        {
            m.Headers.Authorization = new AuthenticationHeaderValue("Bearer", key);
        }
        if (origin is not null)
        {
            m.Headers.Add("Origin", origin);
        }
        return m;
    }

    [Fact]
    public async Task The_key_is_asked_for()
    {
        using var http = new HttpClient();
        Assert.Equal(HttpStatusCode.Unauthorized, (await http.SendAsync(List(_h.Address))).StatusCode);
        Assert.Equal(HttpStatusCode.Unauthorized, (await http.SendAsync(List(_h.Address, "sk-other"))).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await http.SendAsync(List(_h.Address, "sk-test"))).StatusCode);
    }

    [Fact]
    public async Task Without_a_key_other_sites_and_other_machines_are_kept_out()
    {
        await using var app = ServerApp.Build(Array.Empty<ModelHost>(), new ServerSettings());
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        var address = new Uri(app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First());
        using var http = new HttpClient();
        Assert.Equal(HttpStatusCode.Forbidden, (await http.SendAsync(List(address, origin: "http://rebound.example"))).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await http.SendAsync(List(address, origin: "null"))).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await http.SendAsync(List(address, origin: "http://localhost:6274"))).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await http.SendAsync(List(address))).StatusCode);

        // What only this machine may do is refused a caller elsewhere: the call carries the caller's address.
        var tool = McpRoutes.Of(app).Tools.First(t => t.Operation.Name == "get_backup");
        foreach (var (from, refused) in new[] { ("10.0.0.9", true), ("127.0.0.1", false) })
        {
            var caller = new DefaultHttpContext();
            caller.Connection.RemoteIpAddress = IPAddress.Parse(from);
            var r = await McpRoutes.Of(app).RunAsync(caller, tool, null, CancellationToken.None);
            Assert.Equal(refused, r.IsError == true);
        }
        await app.StopAsync();
    }
}
