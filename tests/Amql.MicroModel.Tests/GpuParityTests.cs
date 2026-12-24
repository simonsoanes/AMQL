using Amql.MicroModel.Engine;
using Amql.MicroModel.Gpu;
using Amql.MicroModel.Learning;
using Amql.MicroModel.Runtimes;
using Xunit.Abstractions;

namespace Amql.MicroModel.Tests;

/// <summary>
/// The GPU backend against the CPU reference. ReLU/linear networks must agree bit for bit (the two
/// share an arithmetic contract, see MlpNetwork); tanh/sigmoid within 1e-5 relative. Each test returns
/// early, passing, on a host without the native backend or a device.
/// </summary>
public class GpuParityTests(ITestOutputHelper log)
{
    private static readonly MicroEngineOptions GpuOptions = new()
    {
        Gpu = GpuMode.Required, GpuStagingBytes = 2 << 20, GpuOutputBytes = 1 << 20, GpuMemoryBudget = 256L << 20, MaxGpuModels = 64,
    };

    private static readonly MicroEngineOptions CpuOptions = new() { Gpu = GpuMode.Off, SynchronousTraining = true };

    private static float[] Rand(int n, ulong seed, float scale = 1f)
    {
        var rng = new DeterministicRandom(seed);
        var a = new float[n];
        for (int i = 0; i < n; i++)
        {
            a[i] = (float)((rng.NextDouble() * 2 - 1) * scale);
        }
        return a;
    }

    private static void Close(ReadOnlySpan<float> want, ReadOnlySpan<float> got, bool exact, string what)
    {
        Assert.Equal(want.Length, got.Length);
        for (int i = 0; i < want.Length; i++)
        {
            if (exact)
            {
                Assert.True(BitConverter.SingleToInt32Bits(want[i]) == BitConverter.SingleToInt32Bits(got[i]), $"{what}[{i}]: cpu {want[i]:R} gpu {got[i]:R}");
            }
            else
            {
                Assert.True(MathF.Abs(want[i] - got[i]) <= 1e-5f * (1 + MathF.Abs(want[i])), $"{what}[{i}]: cpu {want[i]:R} gpu {got[i]:R}");
            }
        }
    }

    public static TheoryData<int[], Activation, Activation> Shapes => new()
    {
        { [7, 32, 32, 3], Activation.Relu, Activation.Linear },
        { [3, 5, 1], Activation.Relu, Activation.Linear },
        { [16, 64, 64, 64, 8], Activation.Relu, Activation.Linear },
        { [5, 24, 2], Activation.Tanh, Activation.Sigmoid },
        { [5, 9, 13, 4], Activation.Sigmoid, Activation.Tanh },
        { [33, 300, 17], Activation.Relu, Activation.Linear },
    };

    private static bool Exact(Activation h, Activation o) => h is Activation.Relu or Activation.Linear && o is Activation.Relu or Activation.Linear;

    private static MlpNetwork Net(int[] widths, Activation h, Activation o, ulong seed) =>
        MlpNetwork.CreateRandom(widths[0], widths[1..^1], widths[^1], h, o, seed);

    [GpuTheory]
    [MemberData(nameof(Shapes))]
    public void Forward_MatchesTheCpu(int[] widths, Activation h, Activation o)
    {
        using var gpu = new MicroModelEngine(GpuOptions);
        var net = Net(widths, h, o, 3);
        var live = gpu.AddLive(net, new LearnerOptions(), MicroDevice.Gpu);
        var frozen = gpu.AddFrozen(new AdaptiveMlp(Descriptor(net), net), MicroDevice.Gpu);
        foreach (int rows in new[] { 1, 7, 64, 333 })
        {
            var x = Rand(rows * widths[0], (ulong)rows, 2f);
            var want = new float[rows * widths[^1]];
            net.ForwardBatch(x, rows, want);
            var y1 = new float[want.Length];
            var y2 = new float[want.Length];
            var tick = new MicroTick();
            tick.Predict(live, x, rows, y1);
            tick.Predict(frozen, x, rows, y2);
            gpu.Run(tick);
            Close(want, y1, Exact(h, o), $"live rows={rows}");
            Close(want, y2, Exact(h, o), $"frozen rows={rows}");
        }
    }

    [GpuFact]
    public void ManyModels_ManyAgents_OneLaunch()
    {
        using var gpu = new MicroModelEngine(GpuOptions);
        var nets = Enumerable.Range(0, 20).Select(i => Net([4 + i % 3, 16 + i, 2 + i % 4], Activation.Relu, Activation.Linear, (ulong)i)).ToArray();
        var slots = nets.Select(n => gpu.AddLive(n, new LearnerOptions(), MicroDevice.Gpu)).ToArray();
        var tick = new MicroTick();
        var want = new List<float[]>();
        var got = new List<float[]>();
        for (int i = 0; i < nets.Length; i++)
        {
            int rows = 1 + 13 * i;
            var x = Rand(rows * nets[i].InputCount, (ulong)(100 + i));
            var w = new float[rows * nets[i].OutputCount];
            nets[i].ForwardBatch(x, rows, w);
            var y = new float[w.Length];
            tick.Predict(slots[i], x, rows, y);
            want.Add(w);
            got.Add(y);
        }
        gpu.Run(tick);
        for (int i = 0; i < nets.Length; i++)
        {
            Close(want[i], got[i], true, $"model {i}");
        }
    }

    public static TheoryData<int[], Activation, Activation, Optimizer, int> Training => new()
    {
        { [6, 32, 32, 2], Activation.Relu, Activation.Linear, Optimizer.Adam, 32 },
        { [6, 32, 32, 2], Activation.Relu, Activation.Linear, Optimizer.Sgd, 32 },
        { [3, 8, 1], Activation.Relu, Activation.Linear, Optimizer.Adam, 5 },
        { [64, 512, 512, 4], Activation.Relu, Activation.Linear, Optimizer.Adam, 64 },   // several chunks per step
        { [5, 16, 16, 3], Activation.Tanh, Activation.Sigmoid, Optimizer.Adam, 16 },
    };

    /// <summary>
    /// The same observations, ticks and seed on both devices: the weights, the Adam moments and the
    /// recorded losses agree after many ticks of training (two steps a tick, minibatches from the replay
    /// buffer drawn by the shared counter-based sampler, weighted and rewarded rows mixed in).
    /// </summary>
    [GpuTheory]
    [MemberData(nameof(Training))]
    public void Training_MatchesTheCpu(int[] widths, Activation h, Activation o, Optimizer opt, int batch)
    {
        var options = new LearnerOptions
        {
            Optimizer = opt, LearningRate = opt == Optimizer.Sgd ? 0.02f : 2e-3f, BatchSize = batch, ReplayCapacity = 300,
            StepsPerTick = 2, Seed = 77,
        };
        var net = Net(widths, h, o, 5);
        using var cpu = new MicroModelEngine(CpuOptions);
        using var gpu = new MicroModelEngine(GpuOptions);
        var c = cpu.AddLive(net, options, MicroDevice.Cpu);
        var g = gpu.AddLive(net, options, MicroDevice.Gpu);
        int I = widths[0], O = widths[^1];
        for (int t = 0; t < 40; t++)
        {
            int rows = 1 + t % 9;
            var x = Rand(rows * I, (ulong)(1000 + t));
            var y = Rand(rows * O, (ulong)(2000 + t), 0.7f);
            var w = Rand(rows, (ulong)(3000 + t)).Select(v => MathF.Abs(v) + 0.1f).ToArray();
            var yc = new float[rows * O];
            var yg = new float[rows * O];
            foreach (var (engine, slot, outs) in new[] { (cpu, c, yc), (gpu, g, yg) })
            {
                var tick = new MicroTick();
                tick.Observe(slot, x, y, rows, t % 3 == 0 ? w : default, rewards: t % 6 == 0);
                tick.Predict(slot, x, rows, outs);
                engine.Run(tick);
            }
            Close(yc, yg, Exact(h, o), $"tick {t} predictions");
        }
        cpu.Quiesce();
        gpu.Quiesce();
        Close(cpu.ReadNetwork(c).Parameters, gpu.ReadNetwork(g).Parameters, Exact(h, o), "parameters");
        Assert.Equal(c.Book!.Steps, g.Book!.Steps);
        Assert.Equal(80, g.Book.Steps);
        Assert.Equal(c.Book.ErrorEma, g.Book.ErrorEma, Exact(h, o) ? 0 : 5);
        if (opt == Optimizer.Adam)
        {
            var (m, v) = gpu.ReadMoments(g);
            Assert.True(m.Any(e => e != 0) && v.Any(e => e != 0));
        }
        log.WriteLine($"{string.Join('x', widths)} {opt}: loss ema {g.Book.ErrorEma:G6}, {g.Book.Steps} steps");
    }

    [GpuFact]
    public void Growth_HappensAtTheSameStep_AndKeepsParity()
    {
        var options = new LearnerOptions
        {
            Seed = 4, StepsPerTick = 3, BatchSize = 8,
            Growth = new GrowthOptions { HighErrorThreshold = 1e-12, MaxHiddenLayers = 3, NeuronsPerNewLayer = 12, CheckEvery = 6, MinStepsBetween = 12 },
        };
        var net = Net([4, 10, 2], Activation.Relu, Activation.Linear, 2);
        using var cpu = new MicroModelEngine(CpuOptions);
        using var gpu = new MicroModelEngine(GpuOptions);
        var c = cpu.AddLive(net, options, MicroDevice.Cpu);
        var g = gpu.AddLive(net, options, MicroDevice.Gpu);
        for (int t = 0; t < 20; t++)
        {
            var x = Rand(8, (ulong)t);
            var y = Rand(4, (ulong)(50 + t));
            var yc = new float[4];
            var yg = new float[4];
            foreach (var (engine, slot, outs) in new[] { (cpu, c, yc), (gpu, g, yg) })
            {
                var tick = new MicroTick();
                tick.Observe(slot, x, y, 2);
                tick.Predict(slot, x, 2, outs);
                engine.Run(tick);
            }
            Close(yc, yg, true, $"tick {t}");
        }
        cpu.Quiesce();
        gpu.Quiesce();
        Assert.Equal(2, c.Book!.Growths);
        Assert.Equal(2, g.Book!.Growths);
        Assert.Equal(c.Widths, g.Widths);
        Close(cpu.ReadNetwork(c).Parameters, gpu.ReadNetwork(g).Parameters, true, "parameters");
    }

    /// <summary>
    /// The GPU's gradient checked directly against central differences: one SGD step with rate 1 moves
    /// each parameter by exactly its gradient (one fused multiply-add), which is compared with the
    /// double-precision numeric gradient of the same minibatch.
    /// </summary>
    [GpuFact]
    public void GpuGradient_MatchesCentralDifferences()
    {
        var net = Net([4, 6, 5, 2], Activation.Tanh, Activation.Sigmoid, 9);
        const int rows = 3;
        var options = new LearnerOptions { Optimizer = Optimizer.Sgd, LearningRate = 1f, BatchSize = rows, ReplayCapacity = rows, StepsPerTick = 1, Seed = 1 };
        using var gpu = new MicroModelEngine(GpuOptions);
        var g = gpu.AddLive(net, options, MicroDevice.Gpu);
        var x = Rand(rows * 4, 21);
        var t = Rand(rows * 2, 22, 0.8f);
        var tick = new MicroTick();
        tick.Observe(g, x, t, rows);
        gpu.Run(tick);
        var after = gpu.ReadNetwork(g).Parameters.ToArray();
        var before = net.Parameters.ToArray();

        // the rows the step drew, in its order
        var bx = new float[rows * 4];
        var bt = new float[rows * 2];
        for (int r = 0; r < rows; r++)
        {
            int idx = DeterministicRandom.ReplayIndex(1, 0, r, rows);
            Array.Copy(x, idx * 4, bx, r * 4, 4);
            Array.Copy(t, idx * 2, bt, r * 2, 2);
        }
        for (int i = 0; i < before.Length; i++)
        {
            double gpuGrad = (double)before[i] - after[i];
            var plus = before.Select(v => (double)v).ToArray();
            var minus = (double[])plus.Clone();
            plus[i] += 1e-3;
            minus[i] -= 1e-3;
            double num = (Loss(net, bx, bt, rows, plus) - Loss(net, bx, bt, rows, minus)) / 2e-3;
            Assert.True(Math.Abs(gpuGrad - num) <= 2e-4 + 2e-3 * Math.Abs(num), $"param {i}: gpu {gpuGrad} numeric {num}");
        }
    }

    private static double Loss(MlpNetwork net, float[] x, float[] t, int rows, double[] p)
    {
        double loss = 0;
        for (int r = 0; r < rows; r++)
        {
            double[] a = x.Skip(r * net.InputCount).Take(net.InputCount).Select(v => (double)v).ToArray();
            for (int q = 0; q < net.Layers; q++)
            {
                int inW = net.Widths[q], outW = net.Widths[q + 1];
                var b = new double[outW];
                for (int j = 0; j < outW; j++)
                {
                    double s = p[net.BiasOffset(q) + j];
                    for (int k = 0; k < inW; k++)
                    {
                        s += a[k] * p[net.WeightOffset(q) + k * outW + j];
                    }
                    b[j] = net.Activations[q] switch
                    {
                        Activation.Relu => Math.Max(0, s),
                        Activation.Tanh => Math.Tanh(s),
                        Activation.Sigmoid => 1 / (1 + Math.Exp(-s)),
                        _ => s,
                    };
                }
                a = b;
            }
            for (int j = 0; j < net.OutputCount; j++)
            {
                double e = a[j] - t[r * net.OutputCount + j];
                loss += 0.5 * e * e / rows;
            }
        }
        return loss;
    }

    [GpuFact]
    public void Rollback_ReplacesTheDeviceWeights()
    {
        using var gpu = new MicroModelEngine(GpuOptions);
        var net = Net([3, 8, 1], Activation.Relu, Activation.Linear, 1);
        var g = gpu.AddLive(net, new LearnerOptions(), MicroDevice.Gpu);
        var other = Net([3, 8, 1], Activation.Relu, Activation.Linear, 99);
        gpu.ResetNetwork(g, other);
        Assert.Equal(other.Parameters.ToArray(), gpu.ReadNetwork(g).Parameters.ToArray());
        gpu.Remove(g);
        Assert.Empty(gpu.Slots);
    }

    internal static MicroModelDescriptor Descriptor(MlpNetwork net) =>
        new("parity", 1, MicroModelRuntime.AdaptiveMlp, "s", "h", net.InputCount, net.OutputCount, MicroModelOutputKind.Continuous, null, null, 0, 0, null);

    [GpuFact]
    public void TheLibrarySpeaksThisBuildsInterfaceVersion() =>
        Assert.Equal(MicroGpuNative.AbiVersion, MicroGpuNative.amqm_abi_version());

    [GpuFact]
    public void ThePoolsStreamHasTheDevicesHighestPriority()
    {
        // The language models' streams are one level below (TrainPacingTests), so a tick's waiting blocks go first.
        nint pool = MicroGpuNative.amqm_create(1, 1024, 256);
        Assert.NotEqual(0, pool);
        try
        {
            Assert.Equal(0, MicroGpuNative.amqm_stream_priority(pool, out int priority, out int greatest));
            log.WriteLine($"priority {priority}, the device's highest {greatest}");
            Assert.Equal(greatest, priority);
        }
        finally
        {
            MicroGpuNative.amqm_destroy(pool);
        }
    }
}


/// <summary>A test that needs the GPU micromodel backend (amql_micro and a device): reported as skipped, not passed, without one.</summary>
public sealed class GpuFactAttribute : FactAttribute
{
    public GpuFactAttribute()
    {
        if (!MicroGpuNative.Available)
        {
            Skip = "no GPU micromodel backend here (native/amql_micro and a CUDA device)";
        }
    }
}

/// <summary>A theory that needs the GPU micromodel backend: reported as skipped without one.</summary>
public sealed class GpuTheoryAttribute : TheoryAttribute
{
    public GpuTheoryAttribute()
    {
        if (!MicroGpuNative.Available)
        {
            Skip = "no GPU micromodel backend here (native/amql_micro and a CUDA device)";
        }
    }
}
