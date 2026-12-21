using Amql.Inference.Distributed;
using Amql.Train;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Streamed data-parallel training (docs/training.md, "What runs together"): the head and every replica stream. Each
/// replica computes its share's gradients through its own stream and keeps them there; the head's stream takes each
/// weight's gradient whole after its own share, adds the gradients of the replicas whose shares reached the weight (node
/// order), steps every weight any share reached, and sends the weights it changed to every replica (f32 exact, each once).
/// Against one node's resident run: losses within 1e-5 relative and weights within 1e-4 of each weight's largest value,
/// the tolerances <see cref="TrainDataParallelTests"/> uses for step mode (the gradients are summed in another order).
/// Budgets tiny enough that every part passes through the disk on the head and the replicas.
/// </summary>
public sealed class TrainStreamDataParallelTests
{
    private readonly ITestOutputHelper _output;

    public TrainStreamDataParallelTests(ITestOutputHelper output) => _output = output;

    private static Func<IBackend> Cpu => () => new CpuBackend(2);

    private static StreamReplicaSettings Replica => new() { DeviceBytes = 64 << 10, HostBytes = 32 << 10 };

    private static StreamOptions Tiny(string disk) => new()
    {
        DeviceBytes = 64 << 10, HostBytes = 32 << 10, DiskDirectory = disk, DiskBytes = 1L << 30,
    };

    private static TrainOptions Options(bool native, StateFormat format, int accumulate, double clip, int steps = 4) =>
        new()
        {
            Steps = steps, LearningRate = native ? 3e-2 : 3e-3, MinLearningRate = 1e-4, WarmupSteps = 1, Batch = 2, Accumulate = accumulate,
            SeqLen = 16, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, ClipNorm = clip, Keep = 2, WeightDecay = 0.01,
            Optimizer = Optimizer.AdamW, Nvfp4Native = native, Nvfp4Residual = native ? Nvfp4Residual.E4M3 : Nvfp4Residual.None,
            OptimizerState = format, Recompute = true,
        };

    private static Nvfp4NativeSettings? Settings(TrainOptions o) =>
        o.Nvfp4Native ? new Nvfp4NativeSettings(o.Nvfp4Residual, o.Nvfp4Rounding) : null;

    private static TrainableModel Model(TrainDataParallelTests.Rig rig, TrainOptions o, bool streamed) =>
        new(rig.Plan, rig.Store, new CpuBackend(2), new TrainSelection(), o.SeqLen, nvfp4Native: Settings(o), streamed: streamed)
            { RecomputeLayers = true };

    /// <summary>Every trained weight's values (decoded, for a native weight) from a resident model or a stream's checkpoint entries.</summary>
    private static Dictionary<string, float[]> Weights(TrainableModel model, ParameterStream? s)
    {
        if (s is null)
        {
            return model.Parameters.Trainable.ToDictionary(p => p.Key, p => p.Native is { } n
                ? PackedBytes.Download(n.Units[0].Codes, n.Units[0].CodeBytes).Select(b => (float)b).ToArray()
                : p.Updated.ToArray());
        }
        return s.WeightEntries()
            .Where(e => !e.Name.StartsWith(Trainer.Nvfp4ScalesPrefix, StringComparison.Ordinal) &&
                        !e.Name.StartsWith(Trainer.Nvfp4GlobalPrefix, StringComparison.Ordinal))
            .ToDictionary(e => e.Name, e => e.Bytes is { } bytes ? bytes().Select(b => (float)b).ToArray() : e.Values());
    }

    private void Compare(TrainState one, Dictionary<string, float[]> oneWeights, TrainState got, Dictionary<string, float[]> gotWeights,
        double lossTolerance, double weightTolerance, double codeFraction)
    {
        Assert.Equal(one.History.Count, got.History.Count);
        for (int i = 0; i < one.History.Count; i++)
        {
            double rel = Math.Abs(one.History[i].Loss - got.History[i].Loss) / Math.Abs(one.History[i].Loss);
            _output.WriteLine($"step {i + 1}: loss {one.History[i].Loss:R} / {got.History[i].Loss:R} ({rel:G3})");
            Assert.True(rel <= lossTolerance, $"step {i + 1}: loss differs by {rel:G3}");
        }
        Assert.Equal(oneWeights.Keys.OrderBy(k => k), gotWeights.Keys.OrderBy(k => k));
        long codes = 0, codesDiffer = 0;
        double worst = 0;
        foreach (var (key, a) in oneWeights)
        {
            var b = gotWeights[key];
            Assert.Equal(a.Length, b.Length);
            if (key.Length > 0 && oneWeights.Count > 0 && IsCodes(key))
            {
                codes += a.Length;
                codesDiffer += a.Zip(b).Count(x => x.First != x.Second);
                continue;
            }
            double scale = Math.Max(1e-30, a.Max(v => Math.Abs((double)v)));
            double diff = a.Zip(b).Max(x => Math.Abs((double)x.First - x.Second));
            worst = Math.Max(worst, diff / scale);
            Assert.True(diff <= weightTolerance * scale + 1e-7, $"'{key}' differs by {diff:G3} of its largest {scale:G3}");
        }
        _output.WriteLine($"worst weight difference {worst:G3}; code bytes differing {codesDiffer} of {codes}");
        Assert.True(codesDiffer <= codeFraction * Math.Max(1, codes), $"{codesDiffer} of {codes} code bytes differ");
    }

    private HashSet<string> _codes = [];
    private bool IsCodes(string key) => _codes.Contains(key);

    private (TrainState State, Dictionary<string, float[]> Weights) OneNode(TrainDataParallelTests.Rig rig, TrainOptions o, string dir)
    {
        using var model = Model(rig, o, streamed: false);
        _codes = model.Parameters.Trainable.Where(p => p.Native is not null).Select(p => p.Key).ToHashSet();
        var state = TrainDataParallelTests.Train(model, dir, o, null, rig.Vocab);
        return (state, Weights(model, null));
    }

    public static TheoryData<string, bool, bool, StateFormat, int, double, int> Cases() => new()
    {
        // family, nvfp4 container, native, state, accumulate, clip, replicas besides the head
        { "qwen3", false, false, StateFormat.F32, 2, 0.0, 1 },
        { "qwen3_moe", false, false, StateFormat.F32, 2, 0.5, 2 },
        { "qwen3_moe", false, false, StateFormat.Blockwise8, 1, 0.0, 1 },
        { "qwen3_moe", true, true, StateFormat.Blockwise8, 2, 0.0, 2 },
        { "qwen3", true, true, StateFormat.Bf16, 1, 1.0, 1 },
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public async Task Streamed_Replicas_Match_One_Node(string family, bool nvfp4, bool native, StateFormat format, int accumulate, double clip,
        int workers)
    {
        await using var rig = new TrainDataParallelTests.Rig(family, nvfp4);
        var o = Options(native, format, accumulate, clip);
        var (one, oneWeights) = OneNode(rig, o, Path.Combine(rig.Scratch, "one"));

        var od = Options(native, format, accumulate, clip);
        od.DataParallel = new DataParallelSettings();
        var dp = await rig.Form(od, Enumerable.Repeat(Cpu, workers).ToList(), stream: Replica);
        using var head = Model(rig, od, streamed: true);
        using var stream = new ParameterStream(head, Tiny(Path.Combine(rig.Scratch, "store")), od);
        long diskWrite = 0, diskRead = 0;
        var state = TrainDataParallelTests.Train(head, Path.Combine(rig.Scratch, "dp"), od, dp, rig.Vocab, log: (kind, data) =>
        {
            if (kind == "stream")
            {
                var node = System.Text.Json.JsonSerializer.SerializeToNode(data)!;
                diskWrite += (long)node["diskWrite"]!;
                diskRead += (long)node["diskRead"]!;
            }
        });
        Assert.True(state.Finished);
        // A resident head sends every trained weight (f32) to every replica at the start and after every step.
        long resident = head.Parameters.TrainableElements * 4L * workers * (od.Steps + 1);
        _output.WriteLine($"head: disk written {diskWrite:N0} B, read {diskRead:N0} B; weights sent to the replicas {dp.StreamedWeightBytes:N0} B " +
                          $"(a resident head: {resident:N0} B)");
        _output.WriteLine($"replicas: disk written {dp.ReplicaDiskWrite:N0} B, read {dp.ReplicaDiskRead:N0} B; " +
                          $"{dp.WorkerOnlyUnits} native units reached by a worker and not the head");
        Assert.True(diskWrite > 0 && diskRead > 0);
        Assert.True(dp.ReplicaDiskWrite > 0 && dp.ReplicaDiskRead > 0, "the replicas' disk tier was not used");
        Assert.True(dp.StreamedWeightBytes > 0);
        // Codes: every native case lands on one node's codes exactly (measured; the resident data-parallel native tests
        // require the same): the gradients are summed in another order but no code lands on another side of a boundary.
        Compare(one, oneWeights, state, Weights(head, stream), 1e-5, 1e-4, 0);
    }

    /// <summary>One three-token sequence a share, so a share reaches few experts: some native unit is reached by a
    /// worker's share and not the head's (asserted), and the streamed run still ends on one node's losses and codes.</summary>
    [Fact]
    public async Task A_Native_Unit_Only_A_Worker_Reached_Is_Stepped_As_One_Node_Steps_It()
    {
        await using var rig = new TrainDataParallelTests.Rig("qwen3_moe", true);
        TrainOptions Short()
        {
            var o = Options(true, StateFormat.Blockwise8, 3, 0.0, steps: 6);
            (o.Batch, o.SeqLen) = (1, 3);
            return o;
        }
        var (one, oneWeights) = OneNode(rig, Short(), Path.Combine(rig.Scratch, "one"));
        var od = Short();
        od.DataParallel = new DataParallelSettings();
        var dp = await rig.Form(od, [Cpu, Cpu], stream: Replica);
        using var head = Model(rig, od, streamed: true);
        using var stream = new ParameterStream(head, Tiny(Path.Combine(rig.Scratch, "store")), od);
        var state = TrainDataParallelTests.Train(head, Path.Combine(rig.Scratch, "dp"), od, dp, rig.Vocab);
        Assert.True(state.Finished);
        _output.WriteLine($"{dp.WorkerOnlyUnits} native units reached by a worker and not the head over 6 steps");
        Assert.True(dp.WorkerOnlyUnits > 0, "no native unit was reached by a worker alone: the case does not test one");
        Compare(one, oneWeights, state, Weights(head, stream), 1e-5, 1e-4, 0);
    }

    /// <summary>Paused at a checkpoint and resumed by a new head on new replicas: ends as an unbroken streamed
    /// data-parallel run does, bit for bit (the same sums in the same order).</summary>
    [Theory]
    [InlineData("qwen3_moe", false, false, StateFormat.F32)]
    [InlineData("qwen3_moe", true, true, StateFormat.Blockwise8)]
    public async Task Paused_And_Resumed_Equals_Unbroken(string family, bool nvfp4, bool native, StateFormat format)
    {
        // Each run on its own rig (the same container, one replica): a rig's earlier nodes would join a later run.
        await using var keep = new TrainDataParallelTests.Rig(family, nvfp4);
        var o = Options(native, format, 2, 0.5, steps: 5);
        o.SaveEvery = 2;
        o.DataParallel = new DataParallelSettings();

        async Task<(TrainState State, Dictionary<string, float[]> Weights)> Run(string dir, string store, int stopAfter, string? resumeFrom)
        {
            await using var rig = new TrainDataParallelTests.Rig(family, nvfp4);
            var dp = await rig.Form(o, [Cpu], stream: Replica);
            using var head = Model(rig, o, streamed: true);
            using var stream = new ParameterStream(head, Tiny(store), o);
            TrainState? resume = null;
            if (resumeFrom is not null)
            {
                resume = Trainer.ReadState(resumeFrom);
                Trainer.Restore(head, resumeFrom, moments: true);
            }
            var pause = new PauseControl();
            var state = TrainDataParallelTests.Train(head, dir, o, dp, keep.Vocab, pause, resume, (kind, data) =>
            {
                if (kind == "step" && ((StepRecord)data).Step >= stopAfter) pause.Request("test");
            });
            return (state, Weights(head, stream));
        }

        var whole = await Run(Path.Combine(keep.Scratch, "whole"), Path.Combine(keep.Scratch, "store-whole"), int.MaxValue, null);
        Assert.True(whole.State.Finished);
        string dir = Path.Combine(keep.Scratch, "broken"), store = Path.Combine(keep.Scratch, "store-broken");
        await Run(dir, store, 3, null);
        string step2 = Path.Combine(dir, Trainer.CheckpointDir, "step-0000002");
        Assert.True(Trainer.IsStreamed(step2));
        var resumed = await Run(dir, store, int.MaxValue, step2);
        Assert.True(resumed.State.Finished);
        Assert.Equal(whole.State.History.Select(h => h.Loss), resumed.State.History.Select(h => h.Loss));
        foreach (var (key, a) in whole.Weights)
        {
            Assert.True(a.AsSpan().SequenceEqual(resumed.Weights[key]), $"'{key}' differs after the resume");
        }
    }

    /// <summary>A replica lost mid-run stops the run with the failure named; its last checkpoint resumes on one node, streamed.</summary>
    [Fact]
    public async Task A_Lost_Replica_Stops_The_Run_And_One_Node_Resumes_It()
    {
        await using var rig = new TrainDataParallelTests.Rig("qwen3_moe");
        var o = Options(false, StateFormat.F32, 2, 0.0, steps: 6);
        o.SaveEvery = 2;
        o.DataParallel = new DataParallelSettings();
        var dp = await rig.Form(o, [Cpu], stream: Replica);
        string run = Path.Combine(rig.Scratch, "run"), store = Path.Combine(rig.Scratch, "store");
        using (var head = Model(rig, o, streamed: true))
        using (new ParameterStream(head, Tiny(store), o))
        {
            var e = Assert.ThrowsAny<Exception>(() => TrainDataParallelTests.Train(head, run, o, dp, rig.Vocab, log: (kind, payload) =>
            {
                if (kind == "step" && ((StepRecord)payload).Step == 3) rig.StopNode(0).GetAwaiter().GetResult();
            }));
            _output.WriteLine($"{e.GetType().Name}: {e.Message}");
            Assert.IsType<TpException>(e);
        }
        string latest = Trainer.LatestCheckpoint(run)!;
        var state = Trainer.ReadState(latest);
        Assert.Equal(2, state.Step);
        state.Options.DataParallel = null;
        using var single = Model(rig, state.Options, streamed: true);
        using var s = new ParameterStream(single, Tiny(store), state.Options);
        Trainer.Restore(single, latest, moments: true);
        Assert.True(TrainDataParallelTests.Train(single, run, state.Options, null, rig.Vocab, resume: state).Finished);
    }

    /// <summary>A head streaming from another node's store (--stream-head) is refused by the run itself, not only by
    /// the command line: the head owns the step and the store the run checkpoints.</summary>
    [Fact]
    public async Task A_Head_Streaming_From_Another_Store_Is_Refused()
    {
        await using var rig = new TrainDataParallelTests.Rig("qwen3");
        var o = Options(false, StateFormat.F32, 1, 0.0);
        o.DataParallel = new DataParallelSettings();
        var dp = await rig.Form(o, [Cpu], stream: Replica);
        using var head = Model(rig, o, streamed: true);
        using var stream = new ParameterStream(head, Tiny(Path.Combine(rig.Scratch, "store")), o);
        stream.Options.Remote = new NoRemote();
        try
        {
            var e = Assert.ThrowsAny<Exception>(() => TrainDataParallelTests.Train(head, Path.Combine(rig.Scratch, "run"), o, dp, rig.Vocab));
            _output.WriteLine(e.Message);
            Assert.Contains("not another node's", e.Message);
        }
        finally
        {
            stream.Options.Remote = null;
        }
    }

    /// <summary>A replica sizes its own budgets unless given them, and spills under a root of its own where a directory
    /// a crashed replica left (its process gone) is removed when the next replica starts.</summary>
    [Fact]
    public void A_Replica_Sizes_Its_Own_Budgets_And_Clears_A_Crashed_Spill()
    {
        using var cpu = new CpuBackend(1);
        var own = new StreamReplicaSettings().Resolve(cpu);
        Assert.Equal(StreamOptions.DefaultDeviceBytes(cpu), own.Device);
        Assert.Equal(StreamOptions.DefaultHostBytes(), own.Host);
        Assert.Equal((5L << 20, 7L << 20), new StreamReplicaSettings { DeviceBytes = 5L << 20, HostBytes = 7L << 20 }.Resolve(cpu));

        // No process has the id int.MaxValue: its directory is a crashed replica's.
        string stale = Path.Combine(StreamReplicaSettings.SpillRoot, $"{int.MaxValue}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(stale);
        File.WriteAllBytes(Path.Combine(stale, "part"), new byte[16]);
        var notes = new List<string>();
        string fresh = StreamReplicaSettings.NewSpillDirectory(notes.Add);
        _output.WriteLine(string.Join("\n", notes));
        Assert.False(Directory.Exists(stale));
        Assert.StartsWith(StreamReplicaSettings.SpillRoot, fresh);
        Assert.StartsWith($"{Environment.ProcessId}-", Path.GetFileName(fresh));
        Assert.True(StreamReplicaSettings.SpillBytes(StreamReplicaSettings.SpillRoot) >= 1L << 30);
    }

    /// <summary>A weight of more values than an array holds is refused by name, not cut short by a cast.</summary>
    [Fact]
    public void A_Weight_Too_Large_To_Gather_Is_Refused_By_Name()
    {
        DataParallelRun.RefuseOversized([("small", 1024), ("edge", Array.MaxLength)]);
        var e = Assert.Throws<NotSupportedException>(() => DataParallelRun.RefuseOversized([("small", 1024), ("huge", (long)Array.MaxLength + 1)]));
        _output.WriteLine(e.Message);
        Assert.Contains("'huge'", e.Message);
    }

    /// <summary>A remote store that is never reached: the refusal comes before any read.</summary>
    private sealed class NoRemote : IStreamRemote
    {
        public RemotePartStatus Read(string key, StreamPart part, Span<float> into) => throw new InvalidOperationException("read");
        public void Write(string key, StreamPart part, ReadOnlySpan<float> values) => throw new InvalidOperationException("write");
        public void Checkpoint(string name, int step) => throw new InvalidOperationException("checkpoint");
        public int Restore(string name) => throw new InvalidOperationException("restore");
        public void Collect(IReadOnlyList<string> kept) => throw new InvalidOperationException("collect");
        public (long Received, long Sent) Bytes => (0, 0);
        public void Dispose() { }
    }

    /// <summary>Local SGD keeps a replica's own optimiser: streamed replicas are step mode only.</summary>
    [Fact]
    public async Task Streamed_Replicas_Are_Refused_Under_Local_Sgd()
    {
        await using var rig = new TrainDataParallelTests.Rig("qwen3");
        var o = Options(false, StateFormat.F32, 1, 0.0);
        o.DataParallel = new DataParallelSettings { LocalSteps = 2 };
        using var head = Model(rig, o, streamed: true);
        using var stream = new ParameterStream(head, Tiny(Path.Combine(rig.Scratch, "store")), o);
        var e = await Assert.ThrowsAnyAsync<Exception>(async () =>
        {
            var dp = await rig.Form(o, [Cpu], stream: Replica);
            TrainDataParallelTests.Train(head, Path.Combine(rig.Scratch, "run"), o, dp, rig.Vocab);
        });
        _output.WriteLine(e.Message);
        Assert.Contains("step mode only", e.Message);
    }
}
