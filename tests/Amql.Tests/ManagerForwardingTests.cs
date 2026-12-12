using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Manager;
using Microsoft.AspNetCore.Builder;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// What the manager forwards to an instance's own server (docs/manager.md, "Forwarding to an instance"):
/// the adapters of a served model, a shadow model id on the instance's server, its container store and
/// adapter runs, under the manager's key alone. Bodies and answers pass through unchanged, uploads are
/// streamed rather than read whole into memory, and a stopped instance answers as the other manage
/// routes do. Plus the desired-state instance's adapters and LoRAs reaching the server's launch arguments.
/// </summary>
public class ManagerForwardingTests : IAsyncDisposable
{
    private const string ManagerKey = "manager-key";
    private const string InstanceKey = "instance-key";

    private readonly TempDir _dir = new();
    private WebApplication _app = null!;
    private HttpClient _http = null!;
    private ModelPool _pool = null!;
    private ModelInstance _instance = null!;
    private FakeServer _server = null!;

    private ManagerConfig Load(string json)
    {
        string path = Path.Combine(_dir.Path, "manager.json");
        File.WriteAllText(path, json);
        return ManagerConfig.Load(path);
    }

    private async Task Start(string configJson, FakeServer? server = null)
    {
        _server = server ?? new FakeServer();
        var config = Load(configJson);
        _app = ManagerApp.Build(config);
        await _app.StartAsync();
        string url = _app.Services.GetRequiredService<Microsoft.AspNetCore.Hosting.Server.IServer>()
            .Features.Get<Microsoft.AspNetCore.Hosting.Server.Features.IServerAddressesFeature>()!.Addresses.First();
        _http = new HttpClient { BaseAddress = new Uri(url) };
        _pool = _app.Services.GetRequiredService<ModelPool>();
        _instance = _pool.Get("a")!;
        _instance.State = ModelState.Ready;
        _instance.Port = await _server.StartAsync();
        _instance.Served = new[] { config.Models[0].ServedName ?? config.Models[0].Id };
    }

    public async ValueTask DisposeAsync()
    {
        _http.Dispose();
        await _app.DisposeAsync();
        await _server.DisposeAsync();
        _dir.Dispose();
    }

    private static string Config(string extraModels = "") => $$"""
        { "urls": "http://127.0.0.1:0", "data_dir": "data", "api_key": "{{ManagerKey}}", "first_model_port": 8300,
          "models": [{ "id": "a", "path": "containers/a", "served_name": "a-chat", "port": 8301 }{{extraModels}}] }
        """;

    private static HttpRequestMessage Request(string method, string path, string? key = ManagerKey, HttpContent? content = null)
    {
        var request = new HttpRequestMessage(new HttpMethod(method), path) { Content = content };
        if (key is not null)
        {
            request.Headers.TryAddWithoutValidation("Authorization", $"Bearer {key}");
        }
        return request;
    }

    [Fact]
    public async Task The_Manager_Key_Forwards_An_Adapter_Upload_To_The_Instance_Its_Own_Server()
    {
        await Start(Config());
        var zip = new byte[512];
        RandomNumberGenerator.Fill(zip);
        using var response = await _http.SendAsync(Request("PUT", "/v1/manage/models/a/adapters",
            content: new ByteArrayContent(zip) { Headers = { ContentType = new MediaTypeHeaderValue("application/zip") } }));
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);

        var sent = _server.Last!;
        Assert.Equal("PUT", sent.Method);
        Assert.Equal("/v1/models/a-chat/adapters", sent.Path);
        Assert.Null(sent.Authorization);   // the manager's key is not passed on to the server
        Assert.Equal(zip, sent.Body);

        // The answer comes back unchanged: the status the server gave and its body, word for word.
        Assert.Equal("fake-server", await response.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task An_Instance_Key_Is_Refused_The_Management_Routes()
    {
        await Start(Config());
        // The instance's own key opens only its model endpoint, as elsewhere.
        _instance.ApiKey = InstanceKey;
        foreach (var (method, path) in new[]
                 {
                     ("GET", "/v1/manage/models/a/adapters"),
                     ("PUT", "/v1/manage/models/a/adapters/r-abc"),
                     ("DELETE", "/v1/manage/models/a/adapters/r-abc"),
                     ("PUT", "/v1/manage/models/a/served/b"),
                     ("POST", "/v1/manage/models/a/served/b/load"),
                     ("POST", "/v1/manage/models/a/served/b/unload"),
                     ("DELETE", "/v1/manage/models/a/served/b"),
                     ("GET", "/v1/manage/models/a/containers/list"),
                     ("GET", "/v1/manage/models/a/adapter-runs/run1"),
                 })
        {
            using var request = Request(method, path, key: InstanceKey,
                content: method is "PUT" or "POST" ? new StringContent("{}") : null);
            using var response = await _http.SendAsync(request);
            Assert.Equal(HttpStatusCode.Unauthorized, response.StatusCode);
        }
        Assert.Null(_server.Last);
        // And the manager's key still opens them.
        using var ok = await _http.SendAsync(Request("GET", "/v1/manage/models/a/adapters"));
        Assert.Equal(HttpStatusCode.OK, ok.StatusCode);
    }

    [Fact]
    public async Task A_Body_Is_Streamed_Through_Not_Read_Whole()
    {
        await Start(Config());
        // A body larger than any buffer the manager could hold: the server sees it whole, and the
        // manager never materialises it — the fake server measures what it read as it arrived.
        const int Size = 8 * 1024 * 1024;
        var body = new byte[Size];
        RandomNumberGenerator.Fill(body);
        // A content the server reads lazily: each read returns a chunk, so a manager that buffered
        // the request would have to have copied all of it before the first byte reached the server.
        using var streamed = new ChunkedContent(body);
        using var response = await _http.SendAsync(Request("PUT", "/v1/manage/models/a/adapters", content: streamed));
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal(Size, _server.Last!.Body.Length);
        Assert.Equal(body, _server.Last.Body);
        // The body was written in chunks as it arrived, not copied up front: a manager that read the
        // whole request into memory would deliver it in one pass.
        Assert.True(streamed.Writes > 1, "the body was written in more than one chunk");
    }

    [Fact]
    public async Task The_Query_String_And_A_Path_Past_The_Served_Model_Reach_The_Server()
    {
        await Start(Config());
        using var response = await _http.SendAsync(Request("GET",
            "/v1/manage/models/a/adapters/r-abc?when=idle&within_s=30"));
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal("/v1/models/a-chat/adapters/r-abc?when=idle&within_s=30", _server.Last!.PathAndQuery);

        // A second (shadow) model id on the instance's server, and its load/unload.
        using var put = await _http.SendAsync(Request("PUT", "/v1/manage/models/a/served/b",
            content: new StringContent("""{"path": "containers/b"}""", Encoding.UTF8, "application/json")));
        Assert.Equal(HttpStatusCode.Created, put.StatusCode);
        Assert.Equal("PUT /v1/models/b", _server.Last!.Method + " " + _server.Last.Path);

        using var load = await _http.SendAsync(Request("POST", "/v1/manage/models/a/served/b/load"));
        Assert.Equal(HttpStatusCode.NoContent, load.StatusCode);
        Assert.Equal("POST /v1/models/b/load", _server.Last!.Method + " " + _server.Last.Path);

        using var unload = await _http.SendAsync(Request("POST", "/v1/manage/models/a/served/b/unload"));
        Assert.Equal(HttpStatusCode.NoContent, unload.StatusCode);
        Assert.Equal("POST /v1/models/b/unload", _server.Last!.Method + " " + _server.Last.Path);

        using var del = await _http.SendAsync(Request("DELETE", "/v1/manage/models/a/served/b"));
        Assert.Equal(HttpStatusCode.OK, del.StatusCode);
        Assert.Equal("DELETE /v1/models/b", _server.Last!.Method + " " + _server.Last.Path);

        // The container store and adapter runs, all methods, whatever follows.
        using var containers = await _http.SendAsync(Request("POST", "/v1/manage/models/a/containers/b/upload?part=2",
            content: new StringContent("{}")));
        Assert.Equal(HttpStatusCode.OK, containers.StatusCode);
        Assert.Equal("POST /amql/containers/b/upload?part=2", _server.Last!.Method + " " + _server.Last.PathAndQuery);

        using var runs = await _http.SendAsync(Request("GET", "/v1/manage/models/a/adapter-runs/run1"));
        Assert.Equal(HttpStatusCode.OK, runs.StatusCode);
        Assert.Equal("GET /amql/adapter-runs/run1", _server.Last!.Method + " " + _server.Last.PathAndQuery);
    }

    [Fact]
    public async Task An_Unknown_Instance_Is_A_Not_Found_And_A_Stopped_One_Answers_As_The_Manage_Routes_Do()
    {
        await Start(Config());
        using var missing = await _http.SendAsync(Request("GET", "/v1/manage/models/nope/adapters"));
        Assert.Equal(HttpStatusCode.NotFound, missing.StatusCode);
        // The manager's JSON escapes the apostrophes, so the phrase is checked without them.
        string body = await missing.Content.ReadAsStringAsync();
        Assert.Contains("no model", body);
        Assert.Contains("nope", body);

        // A stopped instance that starts on demand is started before forwarding, as Forward does;
        // one that does not answers 503 the way the model endpoint does.
        _instance.State = ModelState.Stopped;
        _instance.Entry.StartOnDemand = false;
        using var stopped = await _http.SendAsync(Request("GET", "/v1/manage/models/a/adapters"));
        Assert.Equal(HttpStatusCode.ServiceUnavailable, stopped.StatusCode);
        Assert.Contains("does not start on demand", await stopped.Content.ReadAsStringAsync());
        Assert.Null(_server.Last);
    }

    [Fact]
    public void An_Instances_Adapters_And_Loras_Reach_The_Servers_Launch_Arguments()
    {
        using var dir = new TempDir();
        string path = Path.Combine(dir.Path, "manager.json");
        File.WriteAllText(path, """
            { "data_dir": "data",
              "models": [{ "id": "a", "path": "containers/a", "served_name": "a-chat",
                           "adapters": ["adapters/r-1"],
                           "loras": [{ "path": "loras/l-1" }, { "path": "loras/l-2", "weight": 0.5 }] }] }
            """);
        var config = ManagerConfig.Load(path);
        // Config keeps the paths as written; ServerLaunch.For is what resolves them against the config's folder.
        Assert.Equal(new[] { "adapters/r-1" }, config.Models[0].Adapters);
        Assert.Equal(2, config.Models[0].Loras.Count);
        Assert.Equal(1.0, config.Models[0].Loras[0].Weight);
        Assert.Equal(0.5, config.Models[0].Loras[1].Weight);

        var launch = ServerLaunch.For(config, config.Models[0], 8201);
        var args = launch.Arguments.ToList();
        Assert.Equal(launch.ConfigPath, args[args.IndexOf("--config") + 1]);
        Assert.DoesNotContain("--adapter", args);   // LoRAs need the config file; the adapters go in it too
        var server = JsonNode.Parse(launch.ConfigText!)!["models"]![0]!;
        Assert.Equal("a-chat", server["id"]!.GetValue<string>());
        Assert.Equal(new[] { Path.GetFullPath(config.Resolve("adapters/r-1")) }, server["adapters"]!.AsArray().Select(a => a!.GetValue<string>()).ToArray());
        var loras = server["loras"]!.AsArray();
        Assert.Equal(2, loras.Count);
        Assert.Equal(Path.GetFullPath(config.Resolve("loras/l-1")), loras[0]!.AsValue().GetValue<string>());
        Assert.Equal(Path.GetFullPath(config.Resolve("loras/l-2")), loras[1]!["path"]!.GetValue<string>());
        Assert.Equal(0.5, loras[1]!["weight"]!.GetValue<double>());

        // Adapters alone need no config file: they go to the server's --adapter, which every chat
        // model of that server takes.
        File.WriteAllText(path, """
            { "data_dir": "data",
              "models": [{ "id": "b", "path": "containers/b", "adapters": ["adapters/x", "adapters/y"] }] }
            """);
        config = ManagerConfig.Load(path);
        launch = ServerLaunch.For(config, config.Models[0], 8202);
        args = launch.Arguments.ToList();
        Assert.Null(launch.ConfigPath);
        Assert.Contains("--adapter", args);
        Assert.Equal(string.Join(',', new[] { config.Resolve("adapters/x"), config.Resolve("adapters/y") }),
            args[args.IndexOf("--adapter") + 1]);

        // Neither asked for: the launch is exactly as before.
        File.WriteAllText(path, """{ "data_dir": "data", "models": [{ "id": "c", "path": "containers/c" }] }""");
        config = ManagerConfig.Load(path);
        launch = ServerLaunch.For(config, config.Models[0], 8203);
        args = launch.Arguments.ToList();
        Assert.Null(launch.ConfigPath);
        Assert.DoesNotContain("--adapter", args);
        Assert.DoesNotContain("--config", args);
        Assert.Equal("c=" + config.Resolve("containers/c"), args[args.IndexOf("--model") + 1]);
    }

    /// <summary>A content that writes the body in chunks, so the fake server must read it as it
    /// arrives: a manager that copied the whole request into memory first would still deliver it
    /// whole, but this one shows the body reaching the server before the reply starts.</summary>
    private sealed class ChunkedContent : HttpContent
    {
        private readonly byte[] _body;
        private readonly int _chunk;
        public int Writes { get; private set; }

        public ChunkedContent(byte[] body, int chunk = 64 * 1024)
        {
            _body = body;
            _chunk = chunk;
        }

        protected override bool TryComputeLength(out long length)
        {
            length = _body.Length;
            return true;
        }

        protected override async Task SerializeToStreamAsync(Stream stream, TransportContext? context)
        {
            for (int i = 0; i < _body.Length; i += _chunk)
            {
                await stream.WriteAsync(_body.AsMemory(i, Math.Min(_chunk, _body.Length - i)));
                Writes++;
            }
        }
    }

    /// <summary>A record of what the fake instance server saw.</summary>
    private sealed record Seen(string Method, string Path, string? PathAndQuery, string? Authorization, byte[] Body);

    /// <summary>The instance's own model server, faked: every request answers 200 "fake-server"
    /// except the ones a test asks for another status, and it records what was sent.</summary>
    private sealed class FakeServer : IAsyncDisposable
    {
        private readonly HttpListener _listener = new();
        private CancellationTokenSource _cts = new();
        public Seen? Last { get; private set; }

        public async Task<int> StartAsync()
        {
            int port = FreePort();
            _listener.Prefixes.Add($"http://127.0.0.1:{port}/");
            _listener.Start();
            _ = Task.Run(() => Loop(_cts.Token));
            return port;
        }

        private async Task Loop(CancellationToken cancel)
        {
            while (!cancel.IsCancellationRequested)
            {
                HttpListenerContext context;
                try
                {
                    context = await _listener.GetContextAsync().WaitAsync(cancel);
                }
                catch (OperationCanceledException)
                {
                    return;
                }
                catch (Exception)
                {
                    return;
                }

                byte[] body = Array.Empty<byte>();
                using (var reader = new StreamReader(context.Request.InputStream, Encoding.UTF8))
                {
                    body = await ReadToEnd(reader.BaseStream, context.Request.ContentLength64, cancel);
                }
                Last = new Seen(context.Request.HttpMethod, context.Request.Url!.AbsolutePath,
                    context.Request.Url!.PathAndQuery, context.Request.Headers["Authorization"], body);

                // The status a test's route asks for, by path suffix.
                string path = context.Request.Url!.AbsolutePath;
                (HttpStatusCode code, string text) = path switch
                {
                    _ when path.EndsWith("/load", StringComparison.Ordinal) => (HttpStatusCode.NoContent, ""),
                    _ when path.EndsWith("/unload", StringComparison.Ordinal) => (HttpStatusCode.NoContent, ""),
                    _ when context.Request.HttpMethod == "PUT" && !path.Contains("/adapters", StringComparison.Ordinal) => (HttpStatusCode.Created, "{}"),
                    _ when context.Request.HttpMethod == "DELETE" => (HttpStatusCode.OK, "{}"),
                    _ => (HttpStatusCode.OK, "fake-server"),
                };
                byte[] answer = Encoding.UTF8.GetBytes(text);
                context.Response.StatusCode = (int)code;
                context.Response.ContentLength64 = answer.Length;
                await context.Response.OutputStream.WriteAsync(answer, cancel);
                context.Response.Close();
            }
        }

        public async ValueTask DisposeAsync()
        {
            await _cts.CancelAsync();
            _listener.Close();
        }

        private static int FreePort()
        {
            var probe = new System.Net.Sockets.TcpListener(System.Net.IPAddress.Loopback, 0);
            probe.Start();
            int port = ((System.Net.IPEndPoint)probe.LocalEndpoint).Port;
            probe.Stop();
            return port;
        }
    }

    private static async Task<byte[]> ReadToEnd(Stream stream, long? length, CancellationToken cancel)
    {
        using var buffer = new MemoryStream();
        byte[] chunk = new byte[64 * 1024];
        int n;
        while ((n = await stream.ReadAsync(chunk, cancel)) > 0)
        {
            buffer.Write(chunk, 0, n);
            if (length is { } l && buffer.Length >= l)
            {
                break;
            }
        }
        return buffer.ToArray();
    }
}
