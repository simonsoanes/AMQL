using System.Diagnostics;
using Amql.MicroModel.Client;
using Amql.MicroModel.Engine;
using Amql.MicroModel.Hosting;
using Amql.MicroModel.Learning;
using Amql.MicroModel.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Xunit.Abstractions;

namespace Amql.MicroModel.Tests;

/// <summary>
/// Round trips over the binary WebSocket stream on loopback (Kestrel at 127.0.0.1:0), against the same
/// work in process. Runs only with AMQL_MICRO_BENCH=1, under a minute. Predictions alone use the
/// promoted (frozen) version; observe+predict uses the live model, which trains after each tick.
/// </summary>
public class StreamBench(ITestOutputHelper log)
{
    [Fact]
    public async Task StreamRoundTrip()
    {
        if (Environment.GetEnvironmentVariable("AMQL_MICRO_BENCH") != "1")
        {
            log.WriteLine("set AMQL_MICRO_BENCH=1 to run");
            return;
        }
        foreach (var gpu in new[] { GpuMode.Off, GpuMode.Auto })
        {
            using var dir = new TempDir();
            using var host = new MicroModelHost(new MicroModelEngine(new MicroEngineOptions { Gpu = gpu }));
            var catalog = new FolderMicroModelCatalog(dir.Path, host);
            var builder = WebApplication.CreateSlimBuilder();
            builder.Logging.SetMinimumLevel(LogLevel.Warning);
            builder.WebHost.UseUrls("http://127.0.0.1:0");
            await using var app = builder.Build();
            app.UseWebSockets();
            MicroModelRoutes.Map(app, () => catalog);
            await app.StartAsync();
            var server = new Uri(app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First());
            var spec = new MicroModelSpec
            {
                Key = "bench", Features = Enumerable.Range(0, 16).Select(i => $"f{i}").ToArray(), Outputs = ["a", "b", "c", "d"],
                Hidden = [64, 64], Device = gpu == GpuMode.Off ? MicroDevice.Cpu : MicroDevice.Auto,
                Learning = new LearnerOptions { StepsPerTick = 1 },
            };
            await catalog.CreateAsync(spec, default);
            host.Snapshot("bench", promote: true);   // predictions alone go to the frozen version: no training between them
            using var control = new MicroModelClient(server);
            await using var stream = await control.OpenStreamAsync();
            var ch = await stream.BindAsync("bench", spec.Schema.Hash);
            await using var local = new LocalMicroRunner(host);
            var lch = await local.BindAsync("bench", spec.Schema.Hash, MicroWire.Promoted);
            var fch = await stream.BindAsync("bench", spec.Schema.Hash, MicroWire.Promoted);
            foreach (int agents in new[] { 1, 64, 1024 })
            {
                var x = new float[agents * 16];
                for (int i = 0; i < x.Length; i++)
                {
                    x[i] = i % 7 / 7f;
                }
                var t = new float[agents * 4];
                var y = new float[agents * 4];
                foreach (var (name, run) in new (string, Func<Task>)[]
                {
                    ("stream predict", async () => await stream.PredictAsync(fch, x, agents, y)),
                    ("stream observe+predict (live)", async () => await stream.ObserveAndPredictAsync(ch, x, t, Math.Min(agents, 8), x, agents, y)),
                    ("in-process predict", async () => await local.PredictAsync(lch, x, agents, y)),
                })
                {
                    for (int i = 0; i < 300; i++)
                    {
                        await run();
                    }
                    var lat = new List<double>();
                    var clock = Stopwatch.StartNew();
                    while (clock.Elapsed.TotalSeconds < 0.5)
                    {
                        long t0 = Stopwatch.GetTimestamp();
                        await run();
                        lat.Add(Stopwatch.GetElapsedTime(t0).TotalMicroseconds);
                    }
                    lat.Sort();
                    log.WriteLine($"{(host.Engine.GpuAvailable && gpu != GpuMode.Off ? "GPU" : "CPU"),-4} {agents,5} agents {name,-31} p50 {lat[lat.Count / 2],8:F1} µs  p99 {lat[(int)(lat.Count * 0.99)],8:F1} µs  {lat.Count / clock.Elapsed.TotalSeconds,8:F0}/s");
                }
            }
            await app.StopAsync();
        }
    }
}
