using System.Net.Http.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Inference.Scheduling;
using Amql.Server;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>What the server tells the GPU governor (docs/gpu-governor.md) while it answers, on the GPU with a tiny
/// model. Skips without a CUDA device.</summary>
[Collection("gpu")]
public sealed class ServerGovernorTests(ServerClusterTests.ChatModel c, ITestOutputHelper output) : IClassFixture<ServerClusterTests.ChatModel>
{
    [Fact]
    public async Task Batch_work_beside_replies_is_paced_and_has_the_device_back_when_they_end()
    {
        if (!CudaShim.Enabled)
        {
            return;
        }
        var registry = new ModelRegistry(new LocalModelLoader(warm: false), new TpClusterBackend(), new ClusterKeyRing());
        await using var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 64));
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        var address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        using var http = new HttpClient { BaseAddress = new Uri(address), Timeout = TimeSpan.FromMinutes(2) };
        try
        {
            Assert.True((await http.PutAsJsonAsync("/v1/models/m", new { path = c.Lm })).IsSuccessStatusCode);
            var governor = GpuGovernor.Shared;
            Assert.Equal(GpuCondition.Idle, governor.Next().Condition);

            // Batch work of no cost, to see that replies are held against it and it against them.
            using var stop = new CancellationTokenSource();
            long points = 0;
            var batch = Task.Run(() =>
            {
                using var pacer = new GpuPacer(governor, stop.Token);
                while (!stop.IsCancellationRequested)
                {
                    Thread.Sleep(1);
                    pacer.Point(() => { });
                    Interlocked.Increment(ref points);
                }
                return pacer.WaitedSeconds;
            });
            var seen = new HashSet<GpuCondition>();
            var replies = Task.WhenAll(Enumerable.Range(0, 24).Select(async i =>
            {
                await Task.Delay(i * 20);
                using var reply = await http.PostAsJsonAsync("/v1/chat/completions", new
                {
                    model = "m", max_tokens = 64, temperature = 0, messages = new[] { new { role = "user", content = $"Tell me a story about {i}" } },
                });
                Assert.True(reply.IsSuccessStatusCode, await reply.Content.ReadAsStringAsync());
            }));
            bool answering = false;
            while (!replies.IsCompleted)
            {
                var status = governor.Status();
                seen.Add(status.Turn.Condition);
                answering |= status.Answering > 0;
                await Task.Delay(1);
            }
            await replies;
            var after = governor.Status();
            stop.Cancel();
            output.WriteLine($"saw {string.Join(", ", seen)}; batch work waited {await batch:F2} s over {points} points; {after}");
            Assert.True(answering, "no reply was seen answering");
            Assert.True(await batch > 0);
            Assert.True(seen.Overlaps([GpuCondition.Light, GpuCondition.LatencySensitive]));
            Assert.Equal((GpuCondition.Idle, 0, 0, 0L), (after.Turn.Condition, after.Waiting, after.Answering, after.FutureCacheBytes));
            Assert.True(after.FirstTokenMs > 0);

            var system = JsonNode.Parse(await http.GetStringAsync("/amql/system"))!;
            Assert.Equal("idle", (string?)system["gpu_governor"]!["condition"]);
        }
        finally
        {
            await app.StopAsync();
            await registry.DisposeAsync();
        }
    }
}
