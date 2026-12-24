using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Train;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Native NVFP4 training (<c>--nvfp4 native</c>) and the compact optimiser states (<c>--optimizer-state bf16|8bit</c>)
/// streamed (docs/training.md, "Streaming"): a native weight's parts are its codes, its block scales, its packed
/// moments and its residual; a dense weight's moments are packed as resident. Against the resident run of the same
/// options: the same losses, gradient norms, codes and weights, bit for bit, on the CPU with budgets small enough that
/// every part passes through every tier; a pause and resume ends on the same bytes; the streamed checkpoint exports the
/// resident checkpoint's patch.
/// </summary>
public sealed class TrainStreamNativeTests : IDisposable
{
    private readonly TempDir _dir = new();
    private readonly ITestOutputHelper _output;

    public TrainStreamNativeTests(ITestOutputHelper output) => _output = output;

    public void Dispose() => _dir.Dispose();

    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    /// <summary>A container quantised to NVFP4 (round to nearest): the small hybrid model, or a zoo family.</summary>
    private string Container(string family)
    {
        string f32 = Path.Combine(_dir.Path, family + "-f32");
        if (family == "hybrid")
        {
            f32 = TrainModelTests.WriteHybrid(Path.Combine(_dir.Path, "hybrid-src"));
        }
        else
        {
            ModelToContainer.Encode(Path.Combine(Zoo, family), f32, family,
                new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        }
        string quantised = Path.Combine(_dir.Path, family + "-nvfp4");
        QuantiseContainer.Transform(f32, quantised, new QuantiseOptions(Fp4Format.Nvfp4) { Rounding = Fp4Rounding.Nearest });
        return quantised;
    }

    private sealed class Opened : IDisposable
    {
        public Vindex3Container Container { get; }
        public OperandStore Store { get; }
        public ComponentOpPlan Plan { get; }

        public Opened(string path)
        {
            Container = Vindex3Container.Open(path);
            Store = Container.CreateOperandStore();
            Plan = Planner.Plan(Container, "target", Store);
        }

        public TrainableModel Model(IBackend b, bool streamed, Nvfp4NativeSettings? native) =>
            new(Plan, Store, b, new TrainSelection(), 32, nvfp4Native: native, streamed: streamed) { RecomputeLayers = true };

        public void Dispose()
        {
            Store.Dispose();
            Container.Dispose();
        }
    }

    private static List<TrainSequence> Sequences(int vocab, int count = 8, int length = 12)
    {
        var rng = new Random(9);
        return Enumerable.Range(0, count).Select(_ =>
        {
            var tokens = Enumerable.Range(0, length).Select(_ => 3 + rng.Next(Math.Min(100, vocab - 3))).ToArray();
            return new TrainSequence(tokens, tokens.Select((_, i) => i >= 2).ToArray());
        }).ToList();
    }

    private static TrainOptions Options(bool native, Nvfp4Residual residual, StateFormat format, int accumulate, double clip,
        int steps = 4, int batch = 2, int seqLen = 16) => new()
    {
        Steps = steps, LearningRate = 3e-2, MinLearningRate = 1e-3, WarmupSteps = 1, Batch = batch, Accumulate = accumulate,
        SeqLen = seqLen, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, ClipNorm = clip, Keep = 2, WeightDecay = 0.01,
        Nvfp4Native = native, Nvfp4Residual = residual, OptimizerState = format,
    };

    private static StreamOptions Tiny(string disk) => new()
    {
        DeviceBytes = 64 << 10, HostBytes = 32 << 10, DiskDirectory = disk, DiskBytes = 1L << 30,
    };

    private sealed record Result(List<StepRecord> History, Dictionary<string, byte[]> Weights)
    {
        public long DiskWrite, DiskRead, DeviceToHost, CatchUps, NativeUnreached;
        public int NativeTrained;
    }

    private static Nvfp4NativeSettings? Settings(TrainOptions o) =>
        o.Nvfp4Native ? new Nvfp4NativeSettings(o.Nvfp4Residual, Nvfp4Rounding.Stochastic) : null;

    private Result Run(Opened c, IBackend b, TrainOptions o, StreamOptions? stream, string outDir, string? resumeFrom = null,
        int stopAfter = int.MaxValue)
    {
        using var model = c.Model(b, stream is not null, Settings(o));
        using var s = stream is null ? null : new ParameterStream(model, stream, o);
        TrainState state;
        if (resumeFrom is not null)
        {
            state = Trainer.ReadState(resumeFrom);
            Trainer.Restore(model, resumeFrom, moments: true);
        }
        else
        {
            state = new TrainState { Model = "t", Options = o };
        }
        long write = 0, read = 0, down = 0, stepped = 0, steps = 0;
        var pause = new PauseControl();
        var done = new Trainer(model, state, Sequences(c.Plan.Output!.VocabSize), [], outDir, (kind, data) =>
        {
            if (kind == "stream")
            {
                var node = System.Text.Json.JsonSerializer.SerializeToNode(data)!;
                write += (long)node["diskWrite"]!;
                read += (long)node["diskRead"]!;
                down += (long)node["deviceToHost"]!;
            }
            else if (kind == "nvfp4-step")
            {
                stepped += (int)System.Text.Json.JsonSerializer.SerializeToNode(data)!["unitsStepped"]!;
                steps++;
            }
            else if (kind == "step" && state.Step >= stopAfter)
            {
                pause.Request("test");
            }
        }).Run(pause);
        Assert.Equal(stopAfter == int.MaxValue, done.Finished);
        long units = model.Parameters.Trainable.Sum(p => (long)(p.Native?.Units.Count ?? 0));
        return new Result(done.History.ToList(), Weights(model, s))
        {
            DiskWrite = write, DiskRead = read, DeviceToHost = down, CatchUps = s?.TotalCatchUpSteps ?? 0,
            // Resident: the units each step's log says it did not step; streamed: the stream's count.
            NativeUnreached = s?.TotalNativeUnreached ?? units * steps - stepped,
            NativeTrained = model.Parameters.Trainable.Count(p => p.Native is not null),
        };
    }

    /// <summary>Every trained weight's bytes: a native weight's codes, a dense weight's values.</summary>
    private static Dictionary<string, byte[]> Weights(TrainableModel model, ParameterStream? s)
    {
        if (s is not null)
        {
            return s.WeightEntries()
                .Where(e => !e.Name.StartsWith(Trainer.Nvfp4ScalesPrefix, StringComparison.Ordinal) &&
                            !e.Name.StartsWith(Trainer.Nvfp4GlobalPrefix, StringComparison.Ordinal))
                .ToDictionary(e => e.Name, e => e.Bytes is { } bytes ? bytes() : Nvfp4Codec.Bytes(e.Values()).ToArray());
        }
        return model.Parameters.Trainable.ToDictionary(p => p.Key, p => p.Native is { } n
            ? PackedBytes.Download(n.Units[0].Codes, n.Units[0].CodeBytes)
            : Nvfp4Codec.Bytes(p.Updated.ToArray()).ToArray());
    }

    private void AssertSame(Result resident, Result streamed)
    {
        Assert.Equal(resident.History.Count, streamed.History.Count);
        for (int i = 0; i < resident.History.Count; i++)
        {
            _output.WriteLine($"step {resident.History[i].Step}: loss {resident.History[i].Loss:R} / {streamed.History[i].Loss:R}, " +
                              $"|g| {resident.History[i].GradNorm:R} / {streamed.History[i].GradNorm:R}");
            Assert.Equal(resident.History[i].Loss, streamed.History[i].Loss);
            Assert.Equal(resident.History[i].GradNorm, streamed.History[i].GradNorm);
        }
        Assert.Equal(resident.Weights.Keys.OrderBy(k => k), streamed.Weights.Keys.OrderBy(k => k));
        foreach (var (key, want) in resident.Weights)
        {
            Assert.True(want.AsSpan().SequenceEqual(streamed.Weights[key]), $"'{key}': the streamed weight differs");
        }
    }

    public static TheoryData<string, bool, Nvfp4Residual, StateFormat, int, double> Cases() => new()
    {
        { "hybrid", true, Nvfp4Residual.None, StateFormat.F32, 1, 0.0 },
        { "hybrid", true, Nvfp4Residual.Bf16, StateFormat.Bf16, 2, 1.0 },
        { "hybrid", true, Nvfp4Residual.E4M3, StateFormat.Blockwise8, 2, 0.0 },
        { "qwen3_moe", true, Nvfp4Residual.E4M3, StateFormat.Blockwise8, 1, 0.5 },
        { "qwen3_moe", true, Nvfp4Residual.Bf16, StateFormat.F32, 2, 0.0 },
        // Compact moments on f32 weights (no native).
        { "qwen3_moe", false, Nvfp4Residual.None, StateFormat.Blockwise8, 2, 0.0 },
        { "hybrid", false, Nvfp4Residual.None, StateFormat.Bf16, 1, 1.0 },
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void Streamed_Native_And_Compact_Equal_Resident_On_The_Cpu(string family, bool native, Nvfp4Residual residual,
        StateFormat format, int accumulate, double clip)
    {
        using var c = new Opened(Container(family));
        var o = Options(native, residual, format, accumulate, clip);
        var resident = Run(c, new CpuBackend(2), o, null, Path.Combine(_dir.Path, "resident"));
        var streamed = Run(c, new CpuBackend(2), o, Tiny(Path.Combine(_dir.Path, "store")), Path.Combine(_dir.Path, "streamed"));
        _output.WriteLine($"{streamed.NativeTrained} native weights trained; device to host {streamed.DeviceToHost:N0} B, " +
                          $"disk written {streamed.DiskWrite:N0} B, read {streamed.DiskRead:N0} B");
        Assert.Equal(native, streamed.NativeTrained > 0);
        Assert.True(streamed.DeviceToHost > 0 && streamed.DiskWrite > 0 && streamed.DiskRead > 0, "a tier was not used");
        AssertSame(resident, streamed);
    }

    /// <summary>One short sequence per step: some experts go unchosen. A native unit no backward reached takes no
    /// step and no decay (resident and streamed), and a compact-state dense expert is caught up as resident steps it.</summary>
    [Theory]
    [InlineData(true, StateFormat.Blockwise8)]
    [InlineData(false, StateFormat.Bf16)]
    public void Unchosen_Experts_Match_Resident(bool native, StateFormat format)
    {
        using var c = new Opened(Container("qwen3_moe"));
        var o = Options(native, native ? Nvfp4Residual.E4M3 : Nvfp4Residual.None, format, 1, 0.0, steps: 6, batch: 1, seqLen: 3);
        var resident = Run(c, new CpuBackend(2), o, null, Path.Combine(_dir.Path, "resident"));
        var streamed = Run(c, new CpuBackend(2), o, Tiny(Path.Combine(_dir.Path, "store")), Path.Combine(_dir.Path, "streamed"));
        _output.WriteLine($"catch-up steps {streamed.CatchUps}; native units left unstepped: resident {resident.NativeUnreached}, " +
                          $"streamed {streamed.NativeUnreached}");
        if (!native)
        {
            Assert.True(streamed.CatchUps > 0, "no expert lagged: the case does not test catch-up");
        }
        else
        {
            // Some native unit went unreached in some step (and both runs agree how many), or the case tests nothing.
            Assert.True(resident.NativeUnreached > 0, "every native unit was reached every step: the case does not test an unreached unit");
            Assert.Equal(resident.NativeUnreached, streamed.NativeUnreached);
        }
        AssertSame(resident, streamed);
    }

    /// <summary>Paused after step 3, resumed from the step-2 checkpoint by a new model and stream over the same store:
    /// ends on the resident run's bytes, and its checkpoint exports the resident checkpoint's patch.</summary>
    [Theory]
    [InlineData("hybrid", true, Nvfp4Residual.E4M3, StateFormat.Blockwise8, 0.0)]
    [InlineData("qwen3_moe", true, Nvfp4Residual.Bf16, StateFormat.Bf16, 1.0)]
    [InlineData("qwen3_moe", false, Nvfp4Residual.None, StateFormat.Blockwise8, 0.0)]
    public void Paused_And_Resumed_Equals_Resident_And_Exports_Its_Patch(string family, bool native, Nvfp4Residual residual,
        StateFormat format, double clip)
    {
        using var c = new Opened(Container(family));
        var o = Options(native, residual, format, 2, clip, steps: 5);
        o.SaveEvery = 2;
        string residentDir = Path.Combine(_dir.Path, "resident");
        var resident = Run(c, new CpuBackend(2), o, null, residentDir);

        string store = Path.Combine(_dir.Path, "store"), outDir = Path.Combine(_dir.Path, "streamed");
        Run(c, new CpuBackend(2), o, Tiny(store), outDir, stopAfter: 3);
        string step2 = Path.Combine(outDir, Trainer.CheckpointDir, "step-0000002");
        Assert.True(Trainer.IsStreamed(step2));
        var resumed = Run(c, new CpuBackend(2), o, Tiny(store), outDir, resumeFrom: step2);
        AssertSame(resident, resumed);

        string a = Path.Combine(_dir.Path, "resident.safetensors"), b = Path.Combine(_dir.Path, "streamed.safetensors");
        Trainer.ExportPatch(Trainer.LatestCheckpoint(residentDir)!, c.Store, a, "t");
        Trainer.ExportPatch(Trainer.LatestCheckpoint(outDir)!, c.Store, b, "t");
        if (native)
        {
            var live = Trainer.ServingPatch(b, Trainer.LatestCheckpoint(outDir)!, c.Store);
            Assert.Contains(live.Entries, entry => entry.Native is not null);
            var exported = WeightPatch.Load(b).Entries.ToDictionary(e => e.Key);
            foreach (var entry in live.Entries)
                Assert.True(exported[entry.Key].Delta.AsSpan().SequenceEqual(entry.Delta), entry.Key);
        }
        var x = WeightPatch.Load(a).Entries.ToDictionary(e => e.Key);
        var y = WeightPatch.Load(b).Entries.ToDictionary(e => e.Key);
        Assert.Equal(x.Keys.OrderBy(k => k), y.Keys.OrderBy(k => k));
        int moved = 0;
        foreach (var (k, e) in x)
        {
            Assert.True(e.Delta.AsSpan().SequenceEqual(y[k].Delta), $"'{k}': the exported deltas differ");
            moved += e.Delta.Count(v => v != 0) > 0 ? 1 : 0;
        }
        Assert.True(moved > 0);
    }

    /// <summary>
    /// On the GPU: the native step's kernels give the host's bits, but the resident device run does not repeat itself
    /// (atomic adds in the gradient kernels), so the streamed run must sit within the resident runs' spread of the
    /// nearest of them (within 1.5x; see the assertion), with floors
    /// for runs that happen to agree: 1e-5 relative loss (as <see cref="TrainStreamTests"/>), and 1e-4 of the code bytes
    /// differing (a gradient a rounding apart moves a stochastic rounding draw only at a code boundary). Not the hybrid
    /// model with an E4M3 residual, 8-bit moments and two micro-batches: there CUDA runs, resident and streamed alike,
    /// land on one of two trajectories 1.35e-3 apart in loss by step 4 (the CPU's exact run is on the second), resident
    /// about one run in ten, streamed about half, so a spread from three resident runs does not bound it.
    /// </summary>
    [CudaTheory]
    [InlineData("qwen3_moe", Nvfp4Residual.E4M3, StateFormat.Blockwise8, 2, 0.0)]
    [InlineData("hybrid", Nvfp4Residual.None, StateFormat.F32, 1, 1.0)]
    [InlineData("qwen3_moe", Nvfp4Residual.Bf16, StateFormat.Bf16, 1, 0.5)]
    public void Streamed_Native_Matches_Resident_On_Cuda(string family, Nvfp4Residual residual, StateFormat format, int accumulate, double clip)
    {
        using var gpu = CudaBackend.TryCreate(out var why) ?? throw new InvalidOperationException($"no CUDA device: {why}");
        using var c = new Opened(Container(family));
        var o = Options(true, residual, format, accumulate, clip);
        // Three resident runs: two can land on the same side of a stochastic rounding draw and agree closely while a
        // third does not (seen: 4e-8 between one pair, 1.4e-3 between another), so the spread is the widest pair's.
        var resident = Enumerable.Range(0, 3).Select(i => Run(c, gpu, o, null, Path.Combine(_dir.Path, $"resident{i}"))).ToList();
        var streamed = Run(c, gpu, o, Tiny(Path.Combine(_dir.Path, "store")), Path.Combine(_dir.Path, "streamed"));
        var pairs = new[] { (0, 1), (0, 2), (1, 2) }.Select(p => Spread(resident[p.Item1], resident[p.Item2])).ToList();
        double noiseLoss = pairs.Max(p => p.Loss), noiseBytes = pairs.Max(p => p.Bytes);
        var near = resident.Select(r => Spread(r, streamed)).ToList();
        double gotLoss = near.Min(p => p.Loss), gotBytes = near.Min(p => p.Bytes);
        _output.WriteLine($"resident runs apart: loss {noiseLoss:G3}, bytes {noiseBytes:G3}; streamed from the nearest: loss {gotLoss:G3}, bytes {gotBytes:G3}");
        Assert.True(streamed.DiskWrite > 0 && streamed.DiskRead > 0, "the disk tier was not used");
        // 1.5x the resident runs' own spread: measured 2026-12-21 (RTX 5090), the streamed run sat at 0.50-0.65x of it in
        // loss and 0.94-1.07x in bytes (three resident runs sample the spread, so the streamed run can land a little
        // outside it); the floors are for runs that happen to agree.
        const double Slack = 1.5;
        Assert.True(gotLoss <= Math.Max(Slack * noiseLoss, 1e-5), $"loss differs by {gotLoss:G3}; two resident runs by {noiseLoss:G3}");
        Assert.True(gotBytes <= Math.Max(Slack * noiseBytes, 1e-4), $"{gotBytes:G3} of the weight bytes differ; two resident runs {noiseBytes:G3}");
    }

    /// <summary>The largest relative difference of two runs' losses, and the fraction of their weights' bytes that differ.</summary>
    private static (double Loss, double Bytes) Spread(Result a, Result b)
    {
        double loss = a.History.Zip(b.History).Max(p => Math.Abs(p.First.Loss - p.Second.Loss) / Math.Max(1e-12, Math.Abs(p.First.Loss)));
        long differ = 0, total = 0;
        foreach (var (key, x) in a.Weights)
        {
            var y = b.Weights[key];
            total += x.Length;
            for (int i = 0; i < x.Length; i++)
            {
                differ += x[i] != y[i] ? 1 : 0;
            }
        }
        return (loss, differ / (double)Math.Max(1, total));
    }

    /// <summary>The network tier: a head holding the store (built with the run's native and state options, computing
    /// nothing) and a worker reading every part from it. The worker's run equals the resident run bit for bit, it reads
    /// nothing from its own container, and the head's checkpoint exports the resident patch.</summary>
    [Fact]
    public void A_Native_Worker_Streaming_From_The_Head_Equals_Resident()
    {
        using var c = new Opened(Container("qwen3_moe"));
        var o = Options(true, Nvfp4Residual.Bf16, StateFormat.Blockwise8, 2, 0.0);
        o.SaveEvery = 2;
        string residentDir = Path.Combine(_dir.Path, "resident");
        var resident = Run(c, new CpuBackend(2), o, null, residentDir);

        var key = System.Security.Cryptography.RandomNumberGenerator.GetBytes(32);
        var link = new Amql.Cluster.Transport.LinkOptions { Transport = Amql.Cluster.Transport.TransportPreference.TcpOnly, Stripes = 2 };
        string headDir = Path.Combine(_dir.Path, "head");
        using var headModel = c.Model(new CpuBackend(1), true, Settings(o));
        using var headStream = new ParameterStream(headModel, new StreamOptions
        {
            DeviceBytes = 0, HostBytes = 64 << 10, DiskDirectory = Path.Combine(headDir, "store"), DiskBytes = 1L << 30,
        }, o);
        var server = new StreamStoreServer(headStream, Path.Combine(headDir, Trainer.CheckpointDir), key,
            new System.Net.IPEndPoint(System.Net.IPAddress.Loopback, 0), link);
        try
        {
            using var client = StreamRemoteClient.Connect(server.LocalEndPoint, key, "run-a", fresh: true, link);
            long sourceRead = 0;
            Result worker;
            using (var model = c.Model(new CpuBackend(2), true, Settings(o)))
            using (var s = new ParameterStream(model, new StreamOptions { DeviceBytes = 64 << 10, HostBytes = 32 << 10, Remote = client }, o))
            {
                var state = new TrainState { Model = "t", Options = o };
                var done = new Trainer(model, state, Sequences(c.Plan.Output!.VocabSize), [], Path.Combine(_dir.Path, "worker"), (kind, data) =>
                {
                    if (kind == "stream")
                    {
                        sourceRead += (long)System.Text.Json.JsonSerializer.SerializeToNode(data)!["sourceRead"]!;
                    }
                }).Run(new PauseControl());
                Assert.True(done.Finished);
                worker = new Result(done.History.ToList(), Weights(model, s));
            }
            _output.WriteLine($"worker: {client.Bytes.Received:N0} B from the head, {client.Bytes.Sent:N0} B to it; container reads {sourceRead}");
            Assert.Equal(0, sourceRead);
            AssertSame(resident, worker);

            string a = Path.Combine(_dir.Path, "resident.safetensors"), b = Path.Combine(_dir.Path, "head.safetensors");
            Trainer.ExportPatch(Trainer.LatestCheckpoint(residentDir)!, c.Store, a, "t");
            string headCheckpoint = Directory.GetDirectories(Path.Combine(headDir, Trainer.CheckpointDir)).OrderBy(d => d).Last();
            Assert.EndsWith("step-0000004", headCheckpoint);
            Trainer.ExportPatch(headCheckpoint, c.Store, b, "t");
            var x = WeightPatch.Load(a).Entries.ToDictionary(e => e.Key);
            var y = WeightPatch.Load(b).Entries.ToDictionary(e => e.Key);
            Assert.Equal(x.Keys.OrderBy(k => k), y.Keys.OrderBy(k => k));
            foreach (var (k, e) in x)
            {
                Assert.True(e.Delta.AsSpan().SequenceEqual(y[k].Delta), $"'{k}': the head's export differs");
            }
        }
        finally
        {
            server.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
        Assert.Null(server.Fault);
    }

    /// <summary>A streamed checkpoint keeps the form it was trained in: resuming it with another state format, or
    /// with native training turned on or off, is refused.</summary>
    [Fact]
    public void A_Streamed_Checkpoint_Resumes_Only_In_Its_Own_Form()
    {
        using var c = new Opened(Container("hybrid"));
        var o = Options(true, Nvfp4Residual.E4M3, StateFormat.Blockwise8, 1, 0.0, steps: 2);
        o.SaveEvery = 2;
        string store = Path.Combine(_dir.Path, "store"), outDir = Path.Combine(_dir.Path, "run");
        Run(c, new CpuBackend(2), o, Tiny(store), outDir);
        string checkpoint = Trainer.LatestCheckpoint(outDir)!;
        foreach (var other in new[]
                 {
                     Options(true, Nvfp4Residual.E4M3, StateFormat.Bf16, 1, 0.0),
                     Options(true, Nvfp4Residual.None, StateFormat.Blockwise8, 1, 0.0),
                     Options(false, Nvfp4Residual.None, StateFormat.Blockwise8, 1, 0.0),
                 })
        {
            using var model = c.Model(new CpuBackend(1), true, Settings(other));
            using var s = new ParameterStream(model, Tiny(store), other);
            var e = Assert.Throws<InvalidDataException>(() => Trainer.Restore(model, checkpoint, moments: true));
            _output.WriteLine(e.Message);
        }
    }

    /// <summary>What stays refused: the other optimisers with native or compact state when streamed.</summary>
    [Fact]
    public void Native_Streams_With_AdamW_Only()
    {
        using var c = new Opened(Container("hybrid"));
        var o = Options(true, Nvfp4Residual.None, StateFormat.F32, 1, 0.0);
        o.Optimizer = Optimizer.Rowan;
        using var model = c.Model(new CpuBackend(1), true, Settings(o));
        var e = Assert.Throws<NotSupportedException>(() => new ParameterStream(model, Tiny(Path.Combine(_dir.Path, "s")), o));
        Assert.Contains("AdamW only", e.Message);
    }
}
