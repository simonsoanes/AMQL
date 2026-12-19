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
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// amql-server's scheduler with copy drafts and draft branches (BatchScheduler.Drafts.cs): every
/// greedy reply, alone or with others in the batch, is the reply plain steps give, on a model
/// without a drafter (copy drafts only, rival copies as branches) and with one (the drafter's
/// draft as the copy draft's rival). Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class ServerCopyDraftTests(ServerClusterTests.ChatModel c, ITestOutputHelper output)
    : IClassFixture<ServerClusterTests.ChatModel>, IDisposable
{
    private readonly string _kvFormat = Set(GpuEngine.RequestedKvFormat);
    private readonly (int Key, int Branches, double Gain, int? Drafts) _settings =
        (BatchScheduler.CopyDraftKey, BatchScheduler.DraftBranchCount, BatchScheduler.BranchMinGain, BatchScheduler.DraftsSet);

    private static string Set(string previous)
    {
        GpuEngine.RequestedKvFormat = "f32";
        return previous;
    }

    public void Dispose()
    {
        GpuEngine.RequestedKvFormat = _kvFormat;
        (BatchScheduler.CopyDraftKey, BatchScheduler.DraftBranchCount, BatchScheduler.BranchMinGain, BatchScheduler.DraftsSet) = _settings;
    }

    private sealed class Server : IAsyncDisposable
    {
        public required WebApplication App;
        public required HttpClient Client;
        public required ModelRegistry Registry;

        public async ValueTask DisposeAsync()
        {
            Client.Dispose();
            await App.StopAsync();
            await App.DisposeAsync();
            await Registry.DisposeAsync();
        }

        public async Task<string> Chat(string model, string prompt, int tokens = 64)
        {
            using var request = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions")
            {
                Content = new StringContent(JsonSerializer.Serialize(new
                {
                    model, max_tokens = tokens, temperature = 0,
                    messages = new[] { new { role = "user", content = prompt } },
                }), Encoding.UTF8, "application/json"),
            };
            using var response = await Client.SendAsync(request);
            string text = await response.Content.ReadAsStringAsync();
            Assert.True(response.StatusCode == HttpStatusCode.OK, $"{model}: {response.StatusCode} {text}");
            return JsonNode.Parse(text)!["choices"]![0]!["message"]!["content"]!.GetValue<string>();
        }

        public BatchScheduler Batch(string model) => Registry.Find(model)!.Host!.Generator!.Batch!;
    }

    private static async Task<Server> Start(string path)
    {
        var registry = new ModelRegistry(new LocalModelLoader(warm: false), new TpClusterBackend(), new ClusterKeyRing());
        var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 64));
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        var server = new Server
        {
            App = app, Client = new HttpClient { BaseAddress = new Uri(address), Timeout = TimeSpan.FromMinutes(5) }, Registry = registry,
        };
        using var put = new StringContent($$"""{"path": {{JsonSerializer.Serialize(path)}}}""", Encoding.UTF8, "application/json");
        Assert.True((await server.Client.PutAsync("/v1/models/m", put)).IsSuccessStatusCode);
        return server;
    }

    // Prompts that repeat themselves, so that copy drafts find earlier occurrences.
    private static readonly string[] Prompts =
    [
        "Copy this line exactly: the quick brown fox jumps over the lazy dog. the quick brown fox jumps over the lazy dog.",
        "Repeat after me: alpha beta gamma delta, alpha beta gamma delta, alpha beta gamma delta",
        "Tell me a story",
        "def add(a, b): return a + b\ndef add(a, b): return a + b\nPlease repeat the function.",
    ];

    private async Task<Dictionary<string, string>> Replies(string path, bool together)
    {
        await using var server = await Start(path);
        var replies = new Dictionary<string, string>();
        if (!together)
        {
            foreach (var p in Prompts)
            {
                replies[p] = await server.Chat("m", p);
            }
        }
        else
        {
            var runs = Prompts.Select(p => Task.Run(async () => (p, await server.Chat("m", p)))).ToList();
            var all = Task.WhenAll(runs);
            Assert.True(await Task.WhenAny(all, Task.Delay(TimeSpan.FromMinutes(3))) == all, "the server did not finish");
            foreach (var (p, text) in await all)
            {
                replies[p] = text;
            }
        }
        var batch = server.Batch("m");
        output.WriteLine($"{(together ? "together" : "alone")}, key {BatchScheduler.CopyDraftKey}, {BatchScheduler.DraftBranchCount} branches: " +
                         $"speculation {batch.SpeculationCounts}, copy {batch.CopyCounts}, branches {batch.BranchCounts}");
        _last = batch.CopyCounts.Steps;
        _lastBranches = batch.BranchCounts.Steps;
        return replies;
    }

    private long _last, _lastBranches;

    [Fact]
    public async Task ARewoundSequenceReusesItsCopyIndex()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled) return;
        BatchScheduler.CopyDraftKey = 2;
        await using var server = await Start(c.Lm);
        async Task<JsonNode> Ask()
        {
            string json = JsonSerializer.Serialize(new
            {
                model = "m", max_tokens = 32, temperature = 0,
                messages = new[] { new { role = "system", content = Prompts[0] }, new { role = "user", content = Prompts[1] } },
            });
            using var response = await server.Client.PostAsync("/v1/chat/completions", new StringContent(json, Encoding.UTF8, "application/json"));
            response.EnsureSuccessStatusCode();
            return JsonNode.Parse(await response.Content.ReadAsStringAsync())!;
        }
        var first = await Ask();
        var second = await Ask();
        var usage = second["usage"]!;
        int cached = usage["prompt_tokens_details"]!["cached_tokens"]!.GetValue<int>();
        Assert.True(cached > 0);
        Assert.Equal(cached, usage["amql"]!["copy_index_reused_tokens"]!.GetValue<int>());
        var metrics = usage["amql"]!;
        Assert.True(metrics["prompt_prepare_ms"]!.GetValue<double>() >= 0);
        Assert.True(metrics["copy_index_added_tokens"]!.GetValue<int>() > 0);
        Assert.True(metrics["drafted_tokens"]!.GetValue<int>() >= metrics["accepted_drafts"]!.GetValue<int>());
        Assert.Equal(0d, metrics["training_overlap_ms"]!.GetValue<double>());
        Assert.Equal(first["choices"]!.ToJsonString(), second["choices"]!.ToJsonString());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Copy_Drafts_And_Branches_Reply_As_Plain_Steps(bool drafter)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        using var dir = new TempDir();
        string path = c.Lm;
        if (drafter)
        {
            path = Path.Combine(dir.Path, "lm-mtp");
            GenerateMtp.Transform(c.Lm, path, Array.Empty<int>());
        }
        // Plain: no drafts of any kind.
        BatchScheduler.CopyDraftKey = 0;
        BatchScheduler.DraftBranchCount = 1;
        BatchScheduler.DraftsSet = 0;
        var plain = await Replies(path, together: false);

        BatchScheduler.CopyDraftKey = 2;
        BatchScheduler.DraftsSet = drafter ? null : 0;
        BatchScheduler.BranchMinGain = 0;   // never pause: every chance branches
        foreach (int branches in new[] { 1, 2 })
        {
            BatchScheduler.DraftBranchCount = branches;
            foreach (bool together in new[] { false, true })
            {
                var got = await Replies(path, together);
                foreach (var p in Prompts)
                {
                    Assert.True(plain[p] == got[p], $"'{p}' ({branches} branches, {(together ? "together" : "alone")}): '{got[p]}' where plain steps say '{plain[p]}'");
                }
                Assert.True(_last > 0, "copy drafts were verified");
                if (branches == 2 && !together && drafter)
                {
                    Assert.True(_lastBranches > 0, "a reply branched");
                }
            }
        }
    }
}
