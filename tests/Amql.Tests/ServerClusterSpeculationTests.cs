using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Merge;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// amql-server serving a distributed model with a drafter (an MTP layer fitted to the chat
/// fixture): the model reports <c>speculation: true</c>, a reply running alone speculates (the
/// drafter on the coordinator, verify and accept across the nodes), and every greedy reply, alone
/// or batched with others, is the local server's. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class ServerClusterSpeculationTests : IClassFixture<ServerClusterTests.ChatModel>, IDisposable
{
    private readonly ServerClusterTests.ChatModel _c;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;

    public ServerClusterSpeculationTests(ServerClusterTests.ChatModel c)
    {
        _c = c;
        GpuEngine.RequestedKvFormat = "f32";
    }

    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    private sealed class Server : IAsyncDisposable
    {
        public required WebApplication App;
        public required HttpClient Client;
        public required ModelRegistry Registry;
        public required IClusterBackend Backend;

        public string Node => Backend.Listening!;

        public async ValueTask DisposeAsync()
        {
            Client.Dispose();
            await App.StopAsync();
            await App.DisposeAsync();
            await Registry.DisposeAsync();
            await Backend.DisposeAsync();
        }

        public async Task<(HttpStatusCode Status, JsonObject Body)> Send(HttpMethod method, string path, string? body = null)
        {
            using var request = new HttpRequestMessage(method, path);
            if (body is not null)
            {
                request.Content = new StringContent(body, Encoding.UTF8, "application/json");
            }
            using var response = await Client.SendAsync(request);
            string text = await response.Content.ReadAsStringAsync();
            return (response.StatusCode, text.Length == 0 ? new JsonObject() : JsonNode.Parse(text)!.AsObject());
        }

        public async Task<string> Chat(string model, string prompt, int tokens = 40)
        {
            var (status, body) = await Send(HttpMethod.Post, "/v1/chat/completions", JsonSerializer.Serialize(new
            {
                model, max_tokens = tokens, temperature = 0,
                messages = new[] { new { role = "user", content = prompt } },
            }));
            Assert.True(status == HttpStatusCode.OK, $"{model}: {status} {body.ToJsonString()}");
            return body["choices"]![0]!["message"]!["content"]!.GetValue<string>();
        }

        public (long Steps, long Drafted, long Kept) Speculation(string model) =>
            Registry.Find(model)!.Host!.Generator!.SpeculationCounts;
    }

    private static async Task<Server> Start(string? key, bool listen = true)
    {
        var keys = new ClusterKeyRing();
        if (key is not null)
        {
            keys.Set(new ClusterKey(ClusterKeyRing.DefaultName, key));
        }
        var backend = new TpClusterBackend();
        var registry = new ModelRegistry(new LocalModelLoader(warm: false), backend, keys);
        if (listen)
        {
            await backend.StartNodeAsync(new ClusterNodeOptions(new IPEndPoint(IPAddress.Loopback, 0), keys, null, registry, ModelHost.DeviceGate),
                CancellationToken.None);
        }
        var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 40));
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        return new Server
        {
            App = app, Client = new HttpClient { BaseAddress = new Uri(address), Timeout = TimeSpan.FromMinutes(5) }, Registry = registry,
            Backend = backend,
        };
    }

    private static string Put(string path, string extra = "") => $$"""{"path": {{JsonSerializer.Serialize(path)}}{{extra}}}""";

    private static readonly string[] Prompts = ["Hello there", "What is two plus two?", "Name a colour", "Tell me a story"];

    [Fact]
    public async Task A_Distributed_Model_With_A_Drafter_Speculates_And_Replies_As_A_Local_One()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled || !TpClusterBackend.EngineAvailable(out _))
        {
            return;
        }
        using var dir = new TempDir();
        string lm = Path.Combine(dir.Path, "lm-mtp");
        GenerateMtp.Transform(_c.Lm, lm, Array.Empty<int>());

        // The replies a local server gives, greedy (it speculates too: one reply at a time).
        await using var reference = await Start(null, listen: false);
        await reference.Send(HttpMethod.Put, "/v1/models/ref", Put(lm));
        var expected = new Dictionary<string, string>();
        foreach (var p in Prompts)
        {
            expected[p] = await reference.Chat("ref", p);
        }
        var local = reference.Speculation("ref");
        Assert.True(local.Steps > 0, "the local server speculated");

        await using var a = await Start("shared-secret");
        await using var b = await Start("shared-secret");
        string spread = $$"""{"nodes": [{{JsonSerializer.Serialize(b.Node)}}], "capacity": "1GiB", "context": 2048}""";
        Assert.Equal(HttpStatusCode.Created, (await a.Send(HttpMethod.Put, "/v1/models/x", Put(lm, $$""", "cluster": {{spread}}"""))).Status);
        Assert.Equal(HttpStatusCode.OK, (await a.Send(HttpMethod.Post, "/v1/models/x/load")).Status);
        var x = (await a.Send(HttpMethod.Get, "/v1/models/x")).Body;
        Assert.True(x["speculation"]!.GetValue<bool>(), x.ToJsonString());
        Assert.DoesNotContain("speculative", x["distributed"]!["not_supported"]!.ToJsonString());
        // The plan route shows the drafter among the coordinator's fixed pieces.
        var planned = (await a.Send(HttpMethod.Get, "/v1/models/x/cluster")).Body;
        Assert.Contains(", the drafter ", planned["plan_text"]!.GetValue<string>());
        Assert.True(planned["plan"]!.ToJsonString().Contains("DrafterBytes"), planned["plan"]!.ToJsonString());

        // One at a time: each reply runs alone and speculates.
        foreach (var p in Prompts)
        {
            string text = await a.Chat("x", p);
            Assert.True(expected[p] == text, $"'{p}' alone: '{text}' where a local server says '{expected[p]}'");
        }
        var alone = a.Speculation("x");
        Assert.True(alone.Steps > 0 && alone.Drafted > 0, "the distributed model speculated");

        // Several at once: batched, as a local model is; the same replies.
        var runs = new List<Task<(string Prompt, string Text)>>();
        for (int round = 0; round < 2; round++)
        {
            foreach (var p in Prompts)
            {
                runs.Add(Task.Run(async () => (p, await a.Chat("x", p))));
            }
        }
        var all = Task.WhenAll(runs);
        Assert.True(await Task.WhenAny(all, Task.Delay(TimeSpan.FromMinutes(3))) == all, "the server did not finish");
        foreach (var (prompt, text) in await all)
        {
            Assert.True(expected[prompt] == text, $"'{prompt}' batched: '{text}' where a local server says '{expected[prompt]}'");
        }
        Console.WriteLine($"speculation: local {local.Steps} steps, {local.Kept} of {local.Drafted} drafts kept; " +
            $"distributed alone {alone.Steps} steps, {alone.Kept} of {alone.Drafted} kept");
    }
}
