using System.Diagnostics;
using System.Net.WebSockets;
using System.Text.Json.Nodes;
using Amql.MicroModel.Client;
using Amql.MicroModel.Engine;
using Amql.MicroModel.Hosting;
using Amql.MicroModel.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

namespace Amql.MicroModel.Tests;

/// <summary>The stream's frame-rate limit (backpressure) and its connection caps.</summary>
public sealed class StreamLimitTests
{
    private sealed class App : IAsyncDisposable
    {
        public readonly TempDir Dir = new();
        public readonly MicroModelHost Host = new(new MicroModelEngine(new MicroEngineOptions { Gpu = GpuMode.Off }));
        public FolderMicroModelCatalog Catalog = null!;
        public WebApplication Web = null!;
        public Uri Base = null!;

        public static async Task<App> StartAsync(MicroModelRouteOptions options)
        {
            var a = new App();
            a.Catalog = new FolderMicroModelCatalog(a.Dir.Path, a.Host);
            var builder = WebApplication.CreateSlimBuilder();
            builder.Logging.SetMinimumLevel(LogLevel.Warning);
            builder.WebHost.UseUrls("http://127.0.0.1:0");
            a.Web = builder.Build();
            a.Web.UseWebSockets();
            MicroModelRoutes.Map(a.Web, () => a.Catalog, options);
            await a.Web.StartAsync();
            a.Base = new Uri(a.Web.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First());
            return a;
        }

        public async ValueTask DisposeAsync()
        {
            await Web.StopAsync();
            await Web.DisposeAsync();
            Host.Dispose();
            Dir.Dispose();
        }
    }

    private static MicroModelSpec Spec() =>
        MicroModelSpec.Parse(JsonNode.Parse("""{"key": "m", "features": ["a", "b"], "outputs": ["u"], "hidden": [8]}""")!);

    [Fact]
    public async Task PastItsFrameRate_AConnectionIsSlowed_NotClosed()
    {
        await using var app = await App.StartAsync(new MicroModelRouteOptions { MaxFramesPerSecond = 10 });
        var spec = Spec();
        await app.Catalog.CreateAsync(spec, default);
        await using var stream = await MicroStreamClient.ConnectAsync(app.Base);
        var channel = await stream.BindAsync("m", spec.Schema.Hash);   // frame 1
        var y = new float[1];
        var clock = Stopwatch.StartNew();
        for (int i = 0; i < 24; i++)
        {
            await stream.PredictAsync(channel, new[] { 0.1f, 0.2f }, 1, y);   // frames 2-25: two waits for the next second
        }
        Assert.True(clock.Elapsed >= TimeSpan.FromSeconds(1.5), $"25 frames at 10 a second took {clock.Elapsed}");
        await stream.PredictAsync(channel, new[] { 0.1f, 0.2f }, 1, y);   // still open
    }

    [Theory]
    [InlineData(2, 64)]   // the server's cap
    [InlineData(1024, 2)]   // one client's cap
    public async Task PastTheConnectionCaps_ANewStreamIsRefused(int all, int perClient)
    {
        await using var app = await App.StartAsync(new MicroModelRouteOptions { MaxStreams = all, MaxStreamsPerClient = perClient });
        await using var a = await MicroStreamClient.ConnectAsync(app.Base);
        await using (var b = await MicroStreamClient.ConnectAsync(app.Base))
        {
            var e = await Assert.ThrowsAsync<WebSocketException>(() => MicroStreamClient.ConnectAsync(app.Base));
            Assert.Contains("429", e.Message);
        }
        // one closed, one more may open
        var until = DateTime.UtcNow.AddSeconds(5);
        while (true)
        {
            try
            {
                await using var c = await MicroStreamClient.ConnectAsync(app.Base);
                break;
            }
            catch (WebSocketException) when (DateTime.UtcNow < until)
            {
                await Task.Delay(50);   // the server notices the close a moment later
            }
        }
    }
}
