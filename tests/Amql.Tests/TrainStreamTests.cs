using Amql.Hf;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Streamed training (<see cref="ParameterStream"/>; docs/training.md, "Streaming") against resident training: the same
/// losses, gradient norms and weights after several steps, bit for bit, with budgets small enough that every part
/// passes through every tier (device, host RAM, the disk store), with AdamW and Rowan, one micro-batch and two, the
/// fused step and the two-pass one (a clip), and across a pause and resume.
/// </summary>
public class TrainStreamTests
{
    private readonly ITestOutputHelper _output;

    public TrainStreamTests(ITestOutputHelper output) => _output = output;

    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");
    private static string LmTiny => Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny");

    private sealed class Fixture : IDisposable
    {
        private readonly TempDir _dir = new();
        public Vindex3Container Container { get; }
        public OperandStore Store { get; }
        public ComponentOpPlan Plan { get; }

        public Fixture(string family)
        {
            string path = Path.Combine(_dir.Path, "c");
            if (family == "qwen-lm-tiny")
            {
                ModelToContainer.Encode(LmTiny, path, family);
            }
            else
            {
                ModelToContainer.Encode(Path.Combine(Zoo, family), path, family,
                    new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
            }
            Container = Vindex3Container.Open(path);
            Store = Container.CreateOperandStore();
            Plan = Planner.Plan(Container, "target", Store);
        }

        public TrainableModel Model(IBackend backend, bool streamed, bool nvfp4Aware = false, WeightPatch? patch = null) =>
            new(Plan, Store, backend, new TrainSelection(), 64, patch, nvfp4Aware, streamed: streamed) { RecomputeLayers = true };

        public void Dispose()
        {
            Store.Dispose();
            Container.Dispose();
            _dir.Dispose();
        }
    }

    private static List<TrainSequence> Sequences(int vocab, int seed = 9, int count = 8)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ =>
        {
            var tokens = Enumerable.Range(0, 12).Select(_ => 3 + rng.Next(Math.Min(100, vocab - 3))).ToArray();
            return new TrainSequence(tokens, tokens.Select((_, i) => i >= 2).ToArray());
        }).ToList();
    }

    private static TrainOptions Options(Optimizer optimizer, int accumulate, double clip, int steps = 4, int batch = 2, int seqLen = 16) => new()
    {
        Steps = steps, LearningRate = 3e-3, MinLearningRate = 1e-4, WarmupSteps = 1, Batch = batch, Accumulate = accumulate,
        SeqLen = seqLen, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, ClipNorm = clip, Keep = 2, Optimizer = optimizer,
        WeightDecay = 0.01,
    };

    /// <summary>Budgets so small every part is evicted between uses: the device holds about one layer, host RAM a
    /// little, the rest goes to the disk store.</summary>
    private static StreamOptions Tiny(string disk, long device = 64 << 10, long host = 32 << 10) => new()
    {
        DeviceBytes = device, HostBytes = host, DiskDirectory = disk, DiskBytes = 1L << 30,
    };

    private sealed record RunResult(List<StepRecord> History, Dictionary<string, float[]> Weights, StreamTraffic? Traffic)
    {
        public long CatchUps { get; init; }
        public RunTotals Totals { get; init; } = new();
    }

    /// <summary>A run's stream traffic summed over every step, and its skipped steps.</summary>
    private sealed class RunTotals
    {
        public long DiskWrite, DiskRead, DeviceToHost;
        public bool Fused;
        public int Skips;
    }

    private RunResult Run(Fixture f, IBackend backend, TrainOptions o, StreamOptions? stream, string outDir, int vocab,
        bool nvfp4Aware = false, WeightPatch? patch = null)
    {
        using var model = f.Model(backend, stream is not null, nvfp4Aware, patch);
        using var s = stream is null ? null : new ParameterStream(model, stream, o);
        var state = new TrainState { Model = "t", Options = o };
        var total = new RunTotals();
        var done = new Trainer(model, state, Sequences(vocab), [], outDir, (kind, data) =>
        {
            if (kind == "stream")
            {
                var node = System.Text.Json.JsonSerializer.SerializeToNode(data)!;
                _output.WriteLine($"stream {node.ToJsonString()}");
                total.DiskWrite += (long)node["diskWrite"]!;
                total.DiskRead += (long)node["diskRead"]!;
                total.DeviceToHost += (long)node["deviceToHost"]!;
                total.Fused |= (bool)node["fused"]!;
            }
            else if (kind == "skip")
            {
                total.Skips++;
            }
        }).Run(new PauseControl());
        Assert.True(done.Finished);
        long catchUps = s?.TotalCatchUpSteps ?? 0;
        return new RunResult(done.History.ToList(), Weights(model, s), s?.Traffic) { CatchUps = catchUps, Totals = total };
    }

    private static Dictionary<string, float[]> Weights(TrainableModel model, ParameterStream? s) =>
        s is not null
            ? s.WeightEntries().ToDictionary(e => e.Name, e => e.Values())
            : model.Parameters.Trainable.ToDictionary(p => p.Key, p => p.Updated.ToArray());

    private void AssertSame(RunResult resident, RunResult streamed)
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
            var got = streamed.Weights[key];
            Assert.Equal(want.Length, got.Length);
            for (int i = 0; i < want.Length; i++)
            {
                if (BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(got[i]))
                {
                    Assert.Fail($"'{key}'[{i}]: resident {want[i]:R}, streamed {got[i]:R}");
                }
            }
        }
    }

    public static TheoryData<string, Optimizer, int, double> Cases() => new()
    {
        { "qwen-lm-tiny", Optimizer.AdamW, 1, 0.0 },
        { "qwen-lm-tiny", Optimizer.AdamW, 2, 1.0 },
        { "qwen-lm-tiny", Optimizer.Rowan, 2, 0.0 },
        { "qwen3_moe", Optimizer.AdamW, 1, 0.0 },
        { "qwen3_moe", Optimizer.Rowan, 2, 0.5 },
        { "mixtral", Optimizer.AdamW, 2, 0.0 },
        { "qwen4_exp-tiny", Optimizer.AdamW, 1, 0.5 },
        { "qwen4_exp-nvfp4-tiny", Optimizer.AdamW, 2, 0.0 },
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void Streamed_Equals_Resident_On_The_Cpu(string family, Optimizer optimizer, int accumulate, double clip)
    {
        using var f = new Fixture(family);
        using var dir = new TempDir();
        int vocab = f.Plan.Output!.VocabSize;
        var o = Options(optimizer, accumulate, clip);
        var resident = Run(f, new CpuBackend(2), o, null, Path.Combine(dir.Path, "resident"), vocab);
        var streamed = Run(f, new CpuBackend(2), o, Tiny(Path.Combine(dir.Path, "store")), Path.Combine(dir.Path, "streamed"), vocab);
        AssertSame(resident, streamed);
        // The budgets did push parts through every tier: evicted from the device, written to the disk store and read back.
        var t = streamed.Totals;
        _output.WriteLine($"over the run: device to host {t.DeviceToHost:N0} B, disk written {t.DiskWrite:N0} B, read {t.DiskRead:N0} B, fused {t.Fused}");
        Assert.True(t.DeviceToHost > 0 && t.DiskWrite > 0 && t.DiskRead > 0, "a tier was not used");
        // Without a clip the step is fused into the backward pass.
        Assert.Equal(clip == 0, t.Fused);
    }

    /// <summary>
    /// A compact <c>--optimizer-state bf16</c> under Rowan (docs/rowan.md, "Compact moments"): the stream steps the
    /// packed moment of a matrix weight with the same kernel the resident run does — qwen3 has matrices of 4096
    /// elements and more — so the two are bit for bit alike, and the stream's checkpoint round-trips the packed
    /// bytes through its parts unchanged.
    /// </summary>
    [Fact]
    public void Streamed_Equals_Resident_Under_A_Rowan_Bf16_Moment()
    {
        using var f = new Fixture("qwen3");
        using var dir = new TempDir();
        int vocab = f.Plan.Output!.VocabSize;
        var o = Options(Optimizer.Rowan, 2, 0.5);
        o.OptimizerState = StateFormat.Bf16;
        var resident = Run(f, new CpuBackend(2), o, null, Path.Combine(dir.Path, "resident"), vocab);
        var streamed = Run(f, new CpuBackend(2), o, Tiny(Path.Combine(dir.Path, "store")), Path.Combine(dir.Path, "streamed"), vocab);
        AssertSame(resident, streamed);
    }

    /// <summary>
    /// A packed expert stack read again (every expert's FFN reads its stack) is announced to the stream like any other
    /// weight, so a streamed run makes it resident (and catches it up) before the read. Only a looped plan has packed
    /// stacks today and streaming does not take one, so this checks the contract on the parameters themselves.
    /// </summary>
    [Fact]
    public void A_Packed_Stack_Read_Again_Is_Announced_To_The_Stream()
    {
        using var dir = new TempDir();
        string q = Path.Combine(dir.Path, "q"), dq = Path.Combine(dir.Path, "dq"), c = Path.Combine(dir.Path, "c");
        LoopedCheckpointTests.WriteCheckpoints(q, dq, nvfp4Only: true);
        ModelToContainer.Encode(dq, c, "inkling2-dq", new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(c);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var routed = plan.Layers.Select(l => l.Ffn?.Routed).First(r => r?.Packed is not null)!;
        using var model = new TrainableModel(plan, store, new CpuBackend(1), new TrainSelection(), 16);
        var used = new List<string>();
        model.Parameters.Use = p => used.Add(p.Key);
        int d = routed.HiddenSize, width = routed.ExpertIntermediateSize;
        model.Parameters.GetPacked(routed.Packed!.GateUp, routed.NumExperts, 2 * width, d);
        model.Parameters.GetPacked(routed.Packed.Down, routed.NumExperts, d, width);
        var e = routed.Packed.GateUp.Elements;
        var down = routed.Packed.Down.Elements;
        Assert.Equal([e.ObjectId + "/" + e.TensorName, down.ObjectId + "/" + down.TensorName], used);
    }

    /// <summary>One short sequence per step: some experts go unchosen for steps at a time, so their units lag and are
    /// caught up (zero-gradient replays) before they are read again, or before the end.</summary>
    [Theory]
    [InlineData("mixtral", Optimizer.AdamW)]
    [InlineData("qwen3_moe", Optimizer.Rowan)]
    public void Unchosen_Experts_Catch_Up_Exactly(string family, Optimizer optimizer)
    {
        using var f = new Fixture(family);
        using var dir = new TempDir();
        int vocab = f.Plan.Output!.VocabSize;
        var o = Options(optimizer, 1, 0.0, steps: 6, batch: 1, seqLen: 3);
        var resident = Run(f, new CpuBackend(2), o, null, Path.Combine(dir.Path, "resident"), vocab);
        var streamed = Run(f, new CpuBackend(2), o, Tiny(Path.Combine(dir.Path, "store")), Path.Combine(dir.Path, "streamed"), vocab);
        _output.WriteLine($"catch-up steps: {streamed.CatchUps}");
        Assert.True(streamed.CatchUps > 0, "no expert lagged: the case does not test catch-up");
        AssertSame(resident, streamed);
    }

    /// <summary>A streamed checkpoint keeps the optimiser it was trained with: resumed under the other one it is refused,
    /// and a manifest that names none (from before Rowan streamed) is AdamW's.</summary>
    [Theory]
    [InlineData(Optimizer.AdamW, Optimizer.Rowan)]
    [InlineData(Optimizer.Rowan, Optimizer.AdamW)]
    public void A_Streamed_Checkpoint_Resumes_Only_Under_Its_Own_Optimiser(Optimizer trained, Optimizer resumed)
    {
        using var f = new Fixture("qwen-lm-tiny");
        using var dir = new TempDir();
        int vocab = f.Plan.Output!.VocabSize;
        var o = Options(trained, 1, 0.0, steps: 2);
        o.SaveEvery = 2;
        string store = Path.Combine(dir.Path, "store"), outDir = Path.Combine(dir.Path, "streamed");
        Run(f, new CpuBackend(2), o, Tiny(store), outDir, vocab);
        string checkpoint = Trainer.LatestCheckpoint(outDir)!;
        using (var model = f.Model(new CpuBackend(1), streamed: true))
        using (var s = new ParameterStream(model, Tiny(store), Options(resumed, 1, 0.0)))
        {
            var e = Assert.Throws<InvalidDataException>(() => Trainer.Restore(model, checkpoint, moments: true));
            Assert.Contains("keeps the optimiser it started with", e.Message);
        }
        if (trained == Optimizer.AdamW)
        {
            // The same manifest without the field, as written before Rowan streamed: still AdamW's, so Rowan is refused
            // and AdamW restores.
            string manifest = Path.Combine(checkpoint, ParameterStream.ManifestFile);
            var root = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(manifest))!.AsObject();
            root.Remove("optimizer");
            File.WriteAllText(manifest, root.ToJsonString());
            using (var model = f.Model(new CpuBackend(1), streamed: true))
            using (var s = new ParameterStream(model, Tiny(store), Options(Optimizer.Rowan, 1, 0.0)))
            {
                Assert.Throws<InvalidDataException>(() => Trainer.Restore(model, checkpoint, moments: true));
            }
            using (var model = f.Model(new CpuBackend(1), streamed: true))
            using (var s = new ParameterStream(model, Tiny(store), Options(Optimizer.AdamW, 1, 0.0)))
            {
                Trainer.Restore(model, checkpoint, moments: true);
            }
        }
    }

    /// <summary>A streamed run paused at a checkpoint and resumed (a new process's model and stream over the same store)
    /// ends where an unbroken one does; its checkpoint exports the same patch as the resident run's.</summary>
    [Theory]
    [InlineData("qwen3_moe", Optimizer.AdamW, 0.0)]
    [InlineData("qwen-lm-tiny", Optimizer.Rowan, 1.0)]
    public void Paused_And_Resumed_Equals_Unbroken(string family, Optimizer optimizer, double clip)
    {
        using var f = new Fixture(family);
        using var dir = new TempDir();
        int vocab = f.Plan.Output!.VocabSize;
        var o = Options(optimizer, 2, clip, steps: 5);
        o.SaveEvery = 2;
        string residentDir = Path.Combine(dir.Path, "resident");
        var resident = Run(f, new CpuBackend(2), o, null, residentDir, vocab);

        string store = Path.Combine(dir.Path, "store");
        string outDir = Path.Combine(dir.Path, "streamed");
        // First process: stops after step 3 (its last checkpoint is step 2; step 3's changes are dropped on resume).
        using (var model = f.Model(new CpuBackend(2), streamed: true))
        using (var s = new ParameterStream(model, Tiny(store), o))
        {
            var state = new TrainState { Model = "t", Options = o };
            var pause = new PauseControl();
            new Trainer(model, state, Sequences(vocab), [], outDir, (kind, _) =>
            {
                if (kind == "step" && state.Step >= 3)
                {
                    pause.Request("test");
                }
            }).Run(pause);
        }
        // The pause saved step 3; resume from step 2 instead, as after a crash, to test that later files are dropped.
        string step2 = Path.Combine(outDir, Trainer.CheckpointDir, "step-0000002");
        Assert.True(Trainer.IsStreamed(step2));
        Assert.Empty(Directory.GetFiles(step2, "*.safetensors"));
        Dictionary<string, float[]> weights;
        List<StepRecord> history;
        using (var model = f.Model(new CpuBackend(2), streamed: true))
        using (var s = new ParameterStream(model, Tiny(store), o))
        {
            var state = Trainer.ReadState(step2);
            Trainer.Restore(model, step2, moments: true);
            var done = new Trainer(model, state, Sequences(vocab), [], outDir, (_, _) => { }).Run(new PauseControl());
            Assert.True(done.Finished);
            history = done.History.ToList();
            weights = Weights(model, s);
        }
        AssertSame(resident, new RunResult(history, weights, null));

        // Exports: the streamed checkpoint's patch equals the resident checkpoint's.
        string residentPatch = Path.Combine(dir.Path, "resident.safetensors"), streamedPatch = Path.Combine(dir.Path, "streamed.safetensors");
        Trainer.ExportPatch(Trainer.LatestCheckpoint(residentDir)!, f.Store, residentPatch, "t");
        Trainer.ExportPatch(Trainer.LatestCheckpoint(outDir)!, f.Store, streamedPatch, "t");
        var a = WeightPatch.Load(residentPatch).Entries.ToDictionary(e => e.Key);
        var b = WeightPatch.Load(streamedPatch).Entries.ToDictionary(e => e.Key);
        Assert.Equal(a.Keys.OrderBy(k => k), b.Keys.OrderBy(k => k));
        foreach (var (key, e) in a)
        {
            Assert.True(e.Delta.AsSpan().SequenceEqual(b[key].Delta), $"'{key}': the exported deltas differ");
        }
    }

    /// <summary>
    /// On the GPU: the same kernels on the same values. The resident device run does not repeat itself bit for bit
    /// (atomic adds in its gradient kernels sum in arrival order), so the test measures that spread with two resident
    /// runs and asks the streamed run to sit within it (with a floor for runs that happen to agree).
    /// </summary>
    [Theory]
    [InlineData("qwen2_moe", Optimizer.AdamW, 2, 0.0)]
    [InlineData("qwen3_moe", Optimizer.AdamW, 1, 0.5)]
    [InlineData("mixtral", Optimizer.Rowan, 2, 0.0)]
    public void Streamed_Matches_Resident_On_Cuda(string family, Optimizer optimizer, int accumulate, double clip)
    {
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            _output.WriteLine("no CUDA device: skipped");
            return;
        }
        using var f = new Fixture(family);
        using var dir = new TempDir();
        int vocab = f.Plan.Output!.VocabSize;
        var o = Options(optimizer, accumulate, clip);
        var resident = Run(f, gpu, o, null, Path.Combine(dir.Path, "resident"), vocab);
        var again = Run(f, gpu, o, null, Path.Combine(dir.Path, "again"), vocab);
        var streamed = Run(f, gpu, o, Tiny(Path.Combine(dir.Path, "store")), Path.Combine(dir.Path, "streamed"), vocab);
        var (noiseLoss, noiseWeight) = Spread(resident, again);
        var (gotLoss, gotWeight) = Spread(resident, streamed);
        _output.WriteLine($"resident vs resident: loss {noiseLoss:G3}, weight {noiseWeight:G3}; resident vs streamed: loss {gotLoss:G3}, weight {gotWeight:G3}");
        Assert.True(gotLoss <= Math.Max(10 * noiseLoss, 1e-5), $"loss differs by {gotLoss:G3}; two resident runs by {noiseLoss:G3}");
        Assert.True(gotWeight <= Math.Max(10 * noiseWeight, 1e-5), $"weights differ by {gotWeight:G3}; two resident runs by {noiseWeight:G3}");
    }

    /// <summary>The largest relative difference of two runs' losses, and the largest difference of their weights
    /// relative to the weight's largest value.</summary>
    private static (double Loss, double Weight) Spread(RunResult a, RunResult b)
    {
        double loss = a.History.Zip(b.History).Max(p => Math.Abs(p.First.Loss - p.Second.Loss) / Math.Max(1e-12, Math.Abs(p.First.Loss)));
        double weight = 0;
        foreach (var (key, x) in a.Weights)
        {
            var y = b.Weights[key];
            double scale = Math.Max(1e-12, x.Max(v => Math.Abs((double)v)));
            for (int i = 0; i < x.Length; i++)
            {
                weight = Math.Max(weight, Math.Abs((double)x[i] - y[i]) / scale);
            }
        }
        return (loss, weight);
    }

    /// <summary>
    /// The network tier over TCP on this machine: a head whose stream is the canonical store (built from the container,
    /// computing nothing) and a worker that trains with every part read from the head and every change written back
    /// to it. The worker reads no weight from its own container; its run equals a resident run bit for bit; the
    /// head's checkpoint exports the resident run's patch; a wrong cluster key is refused.
    /// </summary>
    [Theory]
    [InlineData("qwen3_moe", Optimizer.AdamW, 2, 0.0)]
    [InlineData("qwen4_exp-nvfp4-tiny", Optimizer.Rowan, 1, 0.5)]
    public void A_Worker_Streaming_From_The_Head_Equals_Resident(string family, Optimizer optimizer, int accumulate, double clip)
    {
        using var f = new Fixture(family);
        using var dir = new TempDir();
        int vocab = f.Plan.Output!.VocabSize;
        var o = Options(optimizer, accumulate, clip, steps: 4);
        o.SaveEvery = 2;
        string residentDir = Path.Combine(dir.Path, "resident");
        var resident = Run(f, new CpuBackend(2), o, null, residentDir, vocab);

        var key = System.Security.Cryptography.RandomNumberGenerator.GetBytes(32);
        var options = new Amql.Cluster.Transport.LinkOptions { Transport = Amql.Cluster.Transport.TransportPreference.TcpOnly, Stripes = 2 };
        string headDir = Path.Combine(dir.Path, "head");
        using var headModel = f.Model(new CpuBackend(1), streamed: true);
        using var headStream = new ParameterStream(headModel, Tiny(Path.Combine(headDir, "store"), device: 0, host: 64 << 10), o);
        var server = new StreamStoreServer(headStream, Path.Combine(headDir, Trainer.CheckpointDir), key,
            new System.Net.IPEndPoint(System.Net.IPAddress.Loopback, 0), options);
        try
        {
            Assert.ThrowsAny<Exception>(() => StreamRemoteClient.Connect(server.LocalEndPoint, new byte[32], "run-a", fresh: true, options).Dispose());

            using var client = StreamRemoteClient.Connect(server.LocalEndPoint, key, "run-a", fresh: true, options);
            long sourceRead = 0, netReceived = 0;
            Dictionary<string, float[]> weights;
            List<StepRecord> history;
            using (var model = f.Model(new CpuBackend(2), streamed: true))
            using (var s = new ParameterStream(model, new StreamOptions { DeviceBytes = 64 << 10, HostBytes = 32 << 10, Remote = client }, o))
            {
                var state = new TrainState { Model = "t", Options = o };
                var done = new Trainer(model, state, Sequences(vocab), [], Path.Combine(dir.Path, "worker"), (kind, data) =>
                {
                    if (kind == "stream")
                    {
                        var node = System.Text.Json.JsonSerializer.SerializeToNode(data)!;
                        sourceRead += (long)node["sourceRead"]!;
                    }
                }).Run(new PauseControl());
                Assert.True(done.Finished);
                history = done.History.ToList();
                weights = Weights(model, s);
                netReceived = s.Traffic.NetReceived;
            }
            _output.WriteLine($"worker: {client.Bytes.Received:N0} B from the head, {client.Bytes.Sent:N0} B to it; container reads {sourceRead}");
            Assert.Equal(0, sourceRead);
            Assert.True(client.Bytes.Received > 0 && client.Bytes.Sent > 0);
            AssertSame(resident, new RunResult(history, weights, null));

            string residentPatch = Path.Combine(dir.Path, "resident.safetensors"), headPatch = Path.Combine(dir.Path, "head.safetensors");
            Trainer.ExportPatch(Trainer.LatestCheckpoint(residentDir)!, f.Store, residentPatch, "t");
            string headCheckpoint = Directory.GetDirectories(Path.Combine(headDir, Trainer.CheckpointDir)).OrderBy(d => d).Last();
            Assert.EndsWith("step-0000004", headCheckpoint);
            Trainer.ExportPatch(headCheckpoint, f.Store, headPatch, "t");
            var a = WeightPatch.Load(residentPatch).Entries.ToDictionary(e => e.Key);
            var b = WeightPatch.Load(headPatch).Entries.ToDictionary(e => e.Key);
            Assert.Equal(a.Keys.OrderBy(k => k), b.Keys.OrderBy(k => k));
            foreach (var (k, e) in a)
            {
                Assert.True(e.Delta.AsSpan().SequenceEqual(b[k].Delta), $"'{k}': the head's export differs");
            }
        }
        finally
        {
            server.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
        Assert.Null(server.Fault);
    }

    /// <summary>A streamed run in its own model and stream (as a new process would be), fresh or resumed from a checkpoint.</summary>
    private RunResult RunStreamed(Fixture f, TrainOptions o, string store, string outDir, int vocab, string? resumeFrom = null,
        StreamOptions? options = null, int? stopAt = null)
    {
        using var model = f.Model(new CpuBackend(2), streamed: true);
        using var s = new ParameterStream(model, options ?? Tiny(store), o);
        var state = resumeFrom is null ? new TrainState { Model = "t", Options = o } : Trainer.ReadState(resumeFrom);
        if (stopAt is { } last)
        {
            state.Options.Steps = last;
        }
        if (resumeFrom is not null)
        {
            Trainer.Restore(model, resumeFrom, moments: true);
        }
        var done = new Trainer(model, state, Sequences(vocab), [], outDir, (_, _) => { }).Run(new PauseControl());
        Assert.True(done.Finished);
        return new RunResult(done.History.ToList(), Weights(model, s), null);
    }

    private static void AssertSamePatch(string a, string b)
    {
        var x = WeightPatch.Load(a).Entries.ToDictionary(e => e.Key);
        var y = WeightPatch.Load(b).Entries.ToDictionary(e => e.Key);
        Assert.Equal(x.Keys.OrderBy(k => k), y.Keys.OrderBy(k => k));
        foreach (var (k, e) in x)
        {
            Assert.True(e.Delta.AsSpan().SequenceEqual(y[k].Delta), $"'{k}': the exported deltas differ");
        }
    }

    /// <summary>Resumed twice from the same checkpoint (each a new stream over the store, as a new process), then
    /// exported from it: the second resume and the export still find the checkpoint's files intact (a later process
    /// never writes a file name a kept checkpoint uses).</summary>
    [Fact]
    public void Resuming_Twice_From_One_Checkpoint_Leaves_It_Intact()
    {
        using var f = new Fixture("qwen3_moe");
        using var dir = new TempDir();
        int vocab = f.Plan.Output!.VocabSize;
        var o = Options(Optimizer.AdamW, 2, 0.0, steps: 6);
        o.SaveEvery = 2;
        o.Keep = 10;
        string residentDir = Path.Combine(dir.Path, "resident");
        var resident = Run(f, new CpuBackend(2), o, null, residentDir, vocab);
        string store = Path.Combine(dir.Path, "store"), outDir = Path.Combine(dir.Path, "streamed");
        RunStreamed(f, o, store, outDir, vocab);
        string step2 = Path.Combine(outDir, Trainer.CheckpointDir, "step-0000002");
        for (int round = 0; round < 2; round++)
        {
            // A resumed run's history holds the steps before the checkpoint too (they are in its state).
            AssertSame(resident, RunStreamed(f, o, store, outDir, vocab, resumeFrom: step2));
        }
        string residentPatch = Path.Combine(dir.Path, "resident.safetensors"), streamedPatch = Path.Combine(dir.Path, "streamed.safetensors");
        Trainer.ExportPatch(Path.Combine(residentDir, Trainer.CheckpointDir, "step-0000002"), f.Store, residentPatch, "t");
        Trainer.ExportPatch(step2, f.Store, streamedPatch, "t");
        AssertSamePatch(residentPatch, streamedPatch);
    }

    private static void CopyDirectory(string from, string to)
    {
        Directory.CreateDirectory(to);
        foreach (var file in Directory.GetFiles(from))
        {
            File.Copy(file, Path.Combine(to, Path.GetFileName(file)), overwrite: true);
        }
    }

    /// <summary>A live head: a worker trains past a checkpoint and goes away; a new worker resumes from the checkpoint on
    /// the same head (which still caches the later values) and ends equal to an unbroken resident run.</summary>
    [Fact]
    public void A_Live_Head_Restored_To_An_Earlier_Checkpoint_Serves_Only_That_Checkpoint()
    {
        using var f = new Fixture("qwen3_moe");
        using var dir = new TempDir();
        int vocab = f.Plan.Output!.VocabSize;
        var o = Options(Optimizer.AdamW, 2, 0.0, steps: 5);
        o.SaveEvery = 2;
        o.Keep = 10;
        var resident = Run(f, new CpuBackend(2), o, null, Path.Combine(dir.Path, "resident"), vocab);

        var key = System.Security.Cryptography.RandomNumberGenerator.GetBytes(32);
        var link = new Amql.Cluster.Transport.LinkOptions { Transport = Amql.Cluster.Transport.TransportPreference.TcpOnly, Stripes = 2 };
        string headDir = Path.Combine(dir.Path, "head");
        using var headModel = f.Model(new CpuBackend(1), streamed: true);
        // A host cache large enough to hold everything the worker writes: the later values stay in the head's RAM.
        using var headStream = new ParameterStream(headModel, Tiny(Path.Combine(headDir, "store"), device: 0, host: 256L << 20), o);
        var server = new StreamStoreServer(headStream, Path.Combine(headDir, Trainer.CheckpointDir), key,
            new System.Net.IPEndPoint(System.Net.IPAddress.Loopback, 0), link);
        try
        {
            string worker = Path.Combine(dir.Path, "worker");
            using (var client = StreamRemoteClient.Connect(server.LocalEndPoint, key, "run-a", fresh: true, link))
            {
                RunStreamed(f, o, "", worker, vocab, options: new StreamOptions { DeviceBytes = 64 << 10, HostBytes = 32 << 10, Remote = client });
            }
            string step2 = Path.Combine(worker, Trainer.CheckpointDir, "step-0000002");
            using (var client = StreamRemoteClient.Connect(server.LocalEndPoint, key, "run-a", fresh: false, link))
            {
                var resumed = RunStreamed(f, o, "", worker, vocab, resumeFrom: step2,
                    options: new StreamOptions { DeviceBytes = 64 << 10, HostBytes = 32 << 10, Remote = client });
                AssertSame(resident, resumed);
            }
        }
        finally
        {
            server.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
    }

    private static Amql.Cluster.Transport.LinkOptions Loopback => new() { Transport = Amql.Cluster.Transport.TransportPreference.TcpOnly, Stripes = 2 };

    /// <summary>The store belongs to one run and one worker at a time: a fresh run is refused by a used store, a second
    /// worker while the first holds it, a resumed run of another id; a checkpoint torn by a crash is removed and
    /// reported at start, and a restore from it is refused with a reason; Collect leaves another run's checkpoints.</summary>
    [Fact]
    public void The_Head_Admits_One_Run_And_One_Worker()
    {
        using var f = new Fixture("qwen3_moe");
        using var dir = new TempDir();
        int vocab = f.Plan.Output!.VocabSize;
        var o = Options(Optimizer.AdamW, 1, 0.0, steps: 2);
        o.SaveEvery = 1;
        o.Keep = 1;
        var key = System.Security.Cryptography.RandomNumberGenerator.GetBytes(32);
        string headDir = Path.Combine(dir.Path, "head"), checkpoints = Path.Combine(headDir, Trainer.CheckpointDir);
        Directory.CreateDirectory(Path.Combine(checkpoints, "step-0000009.partial"));
        using var headModel = f.Model(new CpuBackend(1), streamed: true);
        using var headStream = new ParameterStream(headModel, Tiny(Path.Combine(headDir, "store"), device: 0), o);
        var notes = new List<string>();
        var server = new StreamStoreServer(headStream, checkpoints, key, new System.Net.IPEndPoint(System.Net.IPAddress.Loopback, 0), Loopback, notes.Add);
        try
        {
            Assert.Contains(notes, n => n.Contains("torn"));
            Assert.False(Directory.Exists(Path.Combine(checkpoints, "step-0000009.partial")));
            using (var a = StreamRemoteClient.Connect(server.LocalEndPoint, key, "run-a", fresh: true, Loopback))
            {
                var second = Assert.ThrowsAny<Exception>(() => StreamRemoteClient.Connect(server.LocalEndPoint, key, "run-a", fresh: false, Loopback));
                Assert.Contains("another worker", second.Message);
                // Another run's checkpoint in the same directory (put there by hand): never collected by this one.
                Directory.CreateDirectory(Path.Combine(checkpoints, "other-run"));
                File.WriteAllText(Path.Combine(checkpoints, "other-run", StreamStoreServer.RunFile), "{\"run\":\"run-z\"}");
                RunStreamed(f, o, "", Path.Combine(dir.Path, "w"), vocab, options: new StreamOptions { DeviceBytes = 64 << 10, HostBytes = 32 << 10, Remote = a });
                var torn = Assert.ThrowsAny<Exception>(() => a.Restore("step-0000009"));
                Assert.Contains("no complete checkpoint", torn.Message);
            }
            Assert.True(Directory.Exists(Path.Combine(checkpoints, "other-run")), "Collect deleted another run's checkpoint");
            Assert.True(Directory.Exists(Path.Combine(checkpoints, "step-0000002")));
            Assert.False(Directory.Exists(Path.Combine(checkpoints, "step-0000001")));
            var fresh = Assert.ThrowsAny<Exception>(() => StreamRemoteClient.Connect(server.LocalEndPoint, key, "run-b", fresh: true, Loopback));
            Assert.Contains("already holds run run-a", fresh.Message);
            var other = Assert.ThrowsAny<Exception>(() => StreamRemoteClient.Connect(server.LocalEndPoint, key, "run-b", fresh: false, Loopback));
            Assert.Contains("not run-b", other.Message);
            using (StreamRemoteClient.Connect(server.LocalEndPoint, key, "run-a", fresh: false, Loopback))
            {
            }
        }
        finally
        {
            server.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
    }

    /// <summary>The wire: a message under another key, a replayed message, and an oversized message before the
    /// handshake are all refused.</summary>
    [Fact]
    public async Task The_Wire_Refuses_Altered_Replayed_And_Oversized_Messages()
    {
        await using var listener = Amql.Cluster.Transport.LinkListener.Start(new System.Net.IPEndPoint(System.Net.IPAddress.Loopback, 0), Loopback);
        var connecting = Amql.Cluster.Transport.LinkFactory.ConnectAsync(listener.LocalEndPoint, Loopback);
        await using var b = await listener.AcceptAsync();
        await using var a = await connecting;
        using var bufA = Amql.Cluster.Memory.NativeBuffer.AllocateHost(StreamWire.Staging);
        using var bufB = Amql.Cluster.Memory.NativeBuffer.AllocateHost(StreamWire.Staging);
        var ea = new StreamWire.End(a, bufA, a.Register(bufA));
        var eb = new StreamWire.End(b, bufB, b.Register(bufB));

        // Before the handshake: at most PreAuthBytes.
        var big = StreamWire.SendAsync(ea, StreamWire.Op.Hello, 0, 0, "", new byte[StreamWire.PreAuthBytes * 2]);
        await Assert.ThrowsAnyAsync<Exception>(() => StreamWire.ReceiveAsync(eb));
    }

    [Fact]
    public async Task The_Wire_Refuses_Another_Key_And_A_Replay()
    {
        await using var listener = Amql.Cluster.Transport.LinkListener.Start(new System.Net.IPEndPoint(System.Net.IPAddress.Loopback, 0), Loopback);
        var connecting = Amql.Cluster.Transport.LinkFactory.ConnectAsync(listener.LocalEndPoint, Loopback);
        await using var b = await listener.AcceptAsync();
        await using var a = await connecting;
        using var bufA = Amql.Cluster.Memory.NativeBuffer.AllocateHost(StreamWire.Staging);
        using var bufB = Amql.Cluster.Memory.NativeBuffer.AllocateHost(StreamWire.Staging);
        var ea = new StreamWire.End(a, bufA, a.Register(bufA));
        var eb = new StreamWire.End(b, bufB, b.Register(bufB));
        var n1 = new byte[32];
        var n2 = new byte[32];
        n2[0] = 1;
        StreamWire.Authenticate(ea, new byte[32], n1, n2);
        StreamWire.Authenticate(eb, new byte[32], n1, n2);

        // A send completes only once the peer has posted its receive: each is started, then received.
        var send = StreamWire.SendAsync(ea, StreamWire.Op.Read, 1, 0, "w", new byte[] { 1, 2, 3 });
        Assert.Equal("w", (await StreamWire.ReceiveAsync(eb)).Text);
        await send;

        // A replay: the same message again (the sender's sequence number put back).
        ea.SendSeq--;
        send = StreamWire.SendAsync(ea, StreamWire.Op.Read, 1, 0, "w", new byte[] { 1, 2, 3 });
        await Assert.ThrowsAsync<InvalidDataException>(() => StreamWire.ReceiveAsync(eb));
        await send;

        // Another key.
        ea.Key = new byte[32];
        eb.ReceiveSeq = ea.SendSeq;
        send = StreamWire.SendAsync(ea, StreamWire.Op.Read, 1, 0, "w", new byte[] { 1, 2, 3 });
        await Assert.ThrowsAsync<InvalidDataException>(() => StreamWire.ReceiveAsync(eb));
        await send;
    }

    /// <summary>
    /// NVFP4-aware masters (the weight trained against its FP4 codes): bit-identical streamed and resident, with a
    /// starting patch that puts values outside their blocks' range (the first rounding clamps the master) and budgets
    /// that evict the master before its first step.
    /// </summary>
    [Theory]
    [InlineData(Optimizer.AdamW, 2, 0.0, 64)]
    [InlineData(Optimizer.Rowan, 1, 0.5, 64)]
    [InlineData(Optimizer.Rowan, 1, 0.0, 160)]
    [InlineData(Optimizer.Rowan, 2, 0.0, 256)]
    [InlineData(Optimizer.AdamW, 1, 0.0, 192)]
    public void Nvfp4_Aware_Masters_Stream_Exactly_With_Values_Out_Of_Range(Optimizer optimizer, int accumulate, double clip, int deviceKib)
    {
        using var f = new Fixture("qwen4_exp-nvfp4-tiny");
        using var dir = new TempDir();
        int vocab = f.Plan.Output!.VocabSize;
        // A patch on every NVFP4 weight: large deltas (beyond ±6 × the block scale) on every third value.
        WeightPatch patch;
        using (var probe = f.Model(new CpuBackend(1), streamed: false, nvfp4Aware: true))
        {
            var fp4 = probe.Parameters.Nvfp4.ToList();
            Assert.NotEmpty(fp4);
            patch = WeightPatch.FromEntries(fp4.Select(p =>
            {
                var delta = new float[p.Elements];
                for (int i = 0; i < delta.Length; i += 3)
                {
                    delta[i] = (i % 2 == 0 ? 1 : -1) * 40f;
                }
                return new WeightPatchEntry(p.Ref.ObjectId, p.Ref.TensorName, f.Store.ShapeOf(p.Ref.ObjectId, p.Ref.TensorName), delta);
            }).ToList());
        }
        var o = Options(optimizer, accumulate, clip);
        var resident = Run(f, new CpuBackend(2), o, null, Path.Combine(dir.Path, "resident"), vocab, nvfp4Aware: true, patch: patch);
        var streamed = Run(f, new CpuBackend(2), o, Tiny(Path.Combine(dir.Path, "store"), device: deviceKib << 10), Path.Combine(dir.Path, "streamed"), vocab,
            nvfp4Aware: true, patch: patch);
        AssertSame(resident, streamed);
    }

    /// <summary>The first rounding of an NVFP4-aware master clamps it to its blocks' range (as a resident load does);
    /// the clamped master is what a later read gets back after the master alone was evicted.</summary>
    [Fact]
    public void A_Clamped_Nvfp4_Master_Survives_Eviction()
    {
        using var f = new Fixture("qwen4_exp-nvfp4-tiny");
        using var dir = new TempDir();
        using var resident = f.Model(new CpuBackend(1), streamed: false, nvfp4Aware: true);
        var target = resident.Parameters.Nvfp4.First();
        var delta = new float[target.Elements];
        for (int i = 0; i < delta.Length; i += 3)
        {
            delta[i] = (i % 2 == 0 ? 1 : -1) * 40f;   // far outside ±6 × any block's scale
        }
        var patch = WeightPatch.FromEntries([new WeightPatchEntry(target.Ref.ObjectId, target.Ref.TensorName,
            f.Store.ShapeOf(target.Ref.ObjectId, target.Ref.TensorName), delta)]);
        using var residentPatched = f.Model(new CpuBackend(1), streamed: false, nvfp4Aware: true, patch: patch);
        var want = residentPatched.Parameters.Nvfp4.First(p => p.Key == target.Key).Master!.ToArray();

        var o = Options(Optimizer.AdamW, 1, 0.0);
        using var model = f.Model(new CpuBackend(1), streamed: true, nvfp4Aware: true, patch: patch);
        using var stream = new ParameterStream(model, Tiny(Path.Combine(dir.Path, "store"), device: 64L << 20, host: 64L << 20), o);
        var p = model.Parameters.Nvfp4.First(x => x.Key == target.Key);
        stream.TestTouch(p);                       // read: rounded, the master clamped
        stream.TestEvict(p, StreamPart.Weight);    // the master alone leaves the device (its rounded value stays)
        stream.TestTouch(p);
        var got = stream.TestRead(p, StreamPart.Weight);
        Assert.Equal(want.Length, got.Length);
        Assert.True(want.AsSpan().SequenceEqual(got), "the master read back is not the clamped one a resident load holds");
    }

    /// <summary>A streamed model is data-parallel in step mode only (TrainStreamDataParallelTests): local SGD
    /// (--dp-sync every:K) is refused.</summary>
    [Fact]
    public async Task Streamed_Training_Refuses_Local_Sgd()
    {
        await using var rig = new TrainDataParallelTests.Rig("qwen3_moe");
        using var dir = new TempDir();
        var o = TrainDataParallelTests.Options(Optimizer.AdamW, 1,
            new DataParallelSettings { LocalSteps = 2, Outer = "avg", OuterLearningRate = 1 }, steps: 2);
        var dp = await rig.Form(o, [() => new CpuBackend(1)]);
        using var model = new TrainableModel(rig.Plan, rig.Store, new CpuBackend(1), new TrainSelection(), 64, streamed: true) { RecomputeLayers = true };
        using var stream = new ParameterStream(model, Tiny(Path.Combine(dir.Path, "store")), o);
        var e = Assert.Throws<NotSupportedException>(() => TrainDataParallelTests.Train(model, Path.Combine(dir.Path, "run"), o, dp, rig.Vocab));
        Assert.Contains("step mode only", e.Message);
    }

    /// <summary>A checkpoint path given with a trailing separator resumes as without one, and the other kept
    /// checkpoints' store files survive the resume.</summary>
    [Fact]
    public void A_Checkpoint_Path_With_A_Trailing_Separator_Resumes_And_Spares_The_Others()
    {
        using var f = new Fixture("qwen3_moe");
        using var dir = new TempDir();
        int vocab = f.Plan.Output!.VocabSize;
        var o = Options(Optimizer.AdamW, 1, 0.0, steps: 4);
        o.SaveEvery = 2;
        o.Keep = 10;
        var resident = Run(f, new CpuBackend(2), o, null, Path.Combine(dir.Path, "resident"), vocab);
        string store = Path.Combine(dir.Path, "store"), outDir = Path.Combine(dir.Path, "streamed");
        RunStreamed(f, o, store, outDir, vocab);
        string step2 = Path.Combine(outDir, Trainer.CheckpointDir, "step-0000002");
        string step4 = Path.Combine(outDir, Trainer.CheckpointDir, "step-0000004");
        // Resumed from step 2 (the path ending in a separator) and run to step 3 only: step 4's checkpoint is not rewritten.
        var resumed = RunStreamed(f, o, store, outDir, vocab, resumeFrom: step2 + Path.DirectorySeparatorChar, stopAt: 3);
        AssertSame(new RunResult(resident.History.Take(3).ToList(), resumed.Weights, null), resumed);
        // The step-4 checkpoint's files are still there: an export from it reads every one (and checks each checksum).
        string a = Path.Combine(dir.Path, "a.safetensors"), b = Path.Combine(dir.Path, "b.safetensors");
        Trainer.ExportPatch(Path.Combine(dir.Path, "resident", Trainer.CheckpointDir, "step-0000004"), f.Store, a, "t");
        Trainer.ExportPatch(step4, f.Store, b, "t");
        AssertSamePatch(a, b);
    }

    /// <summary>A checkpoint before any step of a run with a starting patch exports the patch's values (as a resident
    /// export of the same weights does), not the container's.</summary>
    [Fact]
    public void A_Step_Zero_Checkpoint_Keeps_The_Starting_Patch()
    {
        using var f = new Fixture("qwen3_moe");
        using var dir = new TempDir();
        using var probe = f.Model(new CpuBackend(1), streamed: false);
        var target = probe.Parameters.Trainable.First(p => p.Elements > 64);
        var delta = Enumerable.Range(0, (int)target.Elements).Select(i => (i % 5) * 0.01f).ToArray();
        var patch = WeightPatch.FromEntries([new WeightPatchEntry(target.Ref.ObjectId, target.Ref.TensorName,
            f.Store.ShapeOf(target.Ref.ObjectId, target.Ref.TensorName), delta)]);
        var o = Options(Optimizer.AdamW, 1, 0.0);

        using var resident = f.Model(new CpuBackend(1), streamed: false, patch: patch);
        string a = Path.Combine(dir.Path, "a.safetensors"), b = Path.Combine(dir.Path, "b.safetensors");
        Trainer.ExportPatch(resident, f.Store, null, a, "t");

        using var model = f.Model(new CpuBackend(1), streamed: true, patch: patch);
        using var stream = new ParameterStream(model, Tiny(Path.Combine(dir.Path, "store")), o);
        string checkpoint = Path.Combine(dir.Path, "run", Trainer.CheckpointDir, "step-0000000");
        Directory.CreateDirectory(checkpoint);
        stream.Checkpoint(checkpoint, "step-0000000");
        Trainer.ExportPatch(checkpoint, f.Store, b, "t");
        var want = WeightPatch.Load(a).Entries.ToDictionary(e => e.Key);
        var got = WeightPatch.Load(b).Entries.ToDictionary(e => e.Key);
        Assert.True(got[target.Key].Delta.AsSpan().SequenceEqual(want[target.Key].Delta), "the starting patch is missing from the export");
    }

    /// <summary>A failed background read is reported in the next step's stream log line (and the run goes on).</summary>
    [Fact]
    public void A_Failed_Prefetch_Is_Reported()
    {
        using var f = new Fixture("qwen3_moe");
        using var dir = new TempDir();
        int vocab = f.Plan.Output!.VocabSize;
        var o = Options(Optimizer.AdamW, 1, 0.0, steps: 2);
        using var model = f.Model(new CpuBackend(2), streamed: true);
        using var s = new ParameterStream(model, Tiny(Path.Combine(dir.Path, "store"), host: 1L << 20), o);
        int faults = 0;
        s.TestPrefetchFault = _ => Interlocked.Increment(ref faults) == 1 ? new IOException("injected") : null;
        var reported = new List<string>();
        var state = new TrainState { Model = "t", Options = o };
        var done = new Trainer(model, state, Sequences(vocab), [], Path.Combine(dir.Path, "run"), (kind, data) =>
        {
            if (kind == "stream" && System.Text.Json.JsonSerializer.SerializeToNode(data)!["prefetchFailure"] is { } failure)
            {
                reported.Add(failure.GetValue<string>());
            }
        }).Run(new PauseControl());
        Assert.True(done.Finished);
        Assert.True(faults > 0, "nothing was prefetched: the case does not test the report");
        Assert.Contains("injected", reported);
    }

    /// <summary>
    /// A step whose loss is not finite is skipped as resident training skips it (its gradients dropped after partial
    /// accumulation, no unit stepped, the step counter moving on): one token's embedding row is NaN (a starting patch),
    /// and only the steps whose sequences hold that token are skipped.
    /// </summary>
    [Theory]
    [InlineData(0.0)]
    [InlineData(1.0)]
    public void A_Non_Finite_Step_Is_Skipped_As_Resident(double clip)
    {
        using var f = new Fixture("qwen3_moe");
        using var dir = new TempDir();
        int vocab = f.Plan.Output!.VocabSize;
        var data = Sequences(vocab);
        // A token in exactly one sequence (the third of eight: the second micro-batch of the second step).
        int token = data[2].Tokens.Distinct().First(t => data.Count(s => s.Tokens.Contains(t)) == 1);
        using var probe = f.Model(new CpuBackend(1), streamed: false);
        var embedding = probe.Parameters.Trainable.First(p => p.Value.Rows >= vocab && p.Key.Contains("embed"));
        var delta = new float[embedding.Elements];
        int cols = embedding.Value.Cols;
        Array.Fill(delta, float.NaN, token * cols, cols);
        var patch = WeightPatch.FromEntries([new WeightPatchEntry(embedding.Ref.ObjectId, embedding.Ref.TensorName,
            f.Store.ShapeOf(embedding.Ref.ObjectId, embedding.Ref.TensorName), delta)]);
        var o = Options(Optimizer.AdamW, 2, clip, steps: 4);
        o.Batch = 1;
        var resident = Run(f, new CpuBackend(2), o, null, Path.Combine(dir.Path, "resident"), vocab, patch: patch);
        var streamed = Run(f, new CpuBackend(2), o, Tiny(Path.Combine(dir.Path, "store")), Path.Combine(dir.Path, "streamed"), vocab, patch: patch);
        Assert.True(resident.Totals.Skips > 0, "no step was skipped: the case does not test the skip");
        Assert.Equal(resident.Totals.Skips, streamed.Totals.Skips);
        AssertSame(resident, streamed);
    }
}
