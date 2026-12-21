using System.Diagnostics;
using Amql.MicroModel.Engine;
using Amql.MicroModel.Gpu;
using Amql.MicroModel.Learning;
using Amql.MicroModel.Runtimes;
using Xunit.Abstractions;

namespace Amql.MicroModel.Tests;

/// <summary>
/// Tick latency and throughput, CPU against GPU. Runs only with AMQL_MICRO_BENCH=1 (a benchmark, not a
/// test: it wants the machine to itself), about 30 seconds; prints a table.
/// </summary>
public class EngineBench(ITestOutputHelper log)
{
    [Fact]
    public void TickLatency()
    {
        if (Environment.GetEnvironmentVariable("AMQL_MICRO_BENCH") != "1")
        {
            log.WriteLine("set AMQL_MICRO_BENCH=1 to run");
            return;
        }
        int[] widths = Environment.GetEnvironmentVariable("AMQL_MICRO_BENCH_WIDTHS") is { } ws
            ? ws.Split('x').Select(int.Parse).ToArray() : [16, 64, 64, 4];
        double seconds = double.TryParse(Environment.GetEnvironmentVariable("AMQL_MICRO_BENCH_SECONDS"), out var s) ? s : 1.0;
        log.WriteLine($"network {string.Join('x', widths)}, ReLU, Adam; {seconds:F1} s per case");
        log.WriteLine($"{"device",-6} {"models",6} {"agents",7} {"mode",-14} {"p50 µs",9} {"p99 µs",9} {"ticks/s",9} {"rows/s",12}");
        var devices = MicroGpuNative.Available ? new[] { MicroDevice.Cpu, MicroDevice.Gpu } : [MicroDevice.Cpu];
        foreach (var (models, agents) in new[] { (1, 1), (1, 16), (1, 256), (1, 4096), (64, 64) })
        {
            foreach (var mode in new[] { "predict", "predict+train", "train@1kHz" })
            {
                foreach (var device in devices)
                {
                    Case(widths, models, agents, mode != "predict", mode == "train@1kHz", device, seconds);
                }
            }
        }
    }

    /// <param name="paced">Ticks every millisecond (a 1 kHz control loop) instead of back to back: the
    /// latency a loop sees when training has time to finish between ticks.</param>
    private void Case(int[] widths, int models, int agents, bool train, bool paced, MicroDevice device, double seconds)
    {
        using var engine = new MicroModelEngine(new MicroEngineOptions
        {
            Gpu = device == MicroDevice.Gpu ? GpuMode.Required : GpuMode.Off,
            GpuMemoryBudget = 1L << 30,
        });
        var o = new LearnerOptions { BatchSize = 32, ReplayCapacity = 4096, StepsPerTick = train ? 1 : 0 };
        var slots = Enumerable.Range(0, models)
            .Select(i => engine.AddLive(MlpNetwork.CreateRandom(widths[0], widths[1..^1], widths[^1], Activation.Relu, Activation.Linear, (ulong)i), o, device))
            .ToArray();
        int I = widths[0], O = widths[^1];
        var rng = new Random(1);
        var x = Enumerable.Range(0, agents * I).Select(_ => (float)rng.NextDouble()).ToArray();
        var t = Enumerable.Range(0, agents * O).Select(_ => (float)rng.NextDouble()).ToArray();
        var y = new float[models][];
        for (int m = 0; m < models; m++)
        {
            y[m] = new float[agents * O];
        }
        var tick = new MicroTick();
        void Fill()
        {
            tick.Clear();
            for (int m = 0; m < models; m++)
            {
                tick.Predict(slots[m], x, agents, y[m]);
                if (train)
                {
                    tick.Observe(slots[m], x, t, Math.Min(agents, 8));
                }
            }
        }
        for (int i = 0; i < 200; i++)
        {
            Fill();
            engine.Run(tick);
        }
        engine.Quiesce();
        var lat = new List<double>(100_000);
        var clock = Stopwatch.StartNew();
        long period = Stopwatch.Frequency / 1000, next = Stopwatch.GetTimestamp();
        while (clock.Elapsed.TotalSeconds < seconds)
        {
            if (paced)
            {
                next += period;
                while (Stopwatch.GetTimestamp() < next)
                {
                    Thread.SpinWait(20);
                }
            }
            Fill();
            long t0 = Stopwatch.GetTimestamp();
            engine.Run(tick);
            lat.Add(Stopwatch.GetElapsedTime(t0).TotalMicroseconds);
        }
        engine.Quiesce();
        double elapsed = clock.Elapsed.TotalSeconds;
        lat.Sort();
        double p50 = lat[lat.Count / 2], p99 = lat[(int)(lat.Count * 0.99)];
        double ticks = lat.Count / elapsed;
        log.WriteLine($"{device,-6} {models,6} {agents,7} {(paced ? "train@1kHz" : train ? "predict+train" : "predict"),-14} {p50,9:F1} {p99,9:F1} {ticks,9:F0} {ticks * models * agents,12:F0}");
    }
}
