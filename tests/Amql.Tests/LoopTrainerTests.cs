using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// The loop adapter's training loop (src/Amql.Train/Loop/LoopTrainer.cs) over the loop-adapter-tiny fixture, on the CPU.
/// The data is written by the fixture's own looped model (the imported checkpoint at 3 passes, greedy), so a bridge
/// trained from zero gates has something the one-pass model lacks to find: its held-out loss at 3 passes must fall below
/// the one-pass loss. A run paused and resumed from its checkpoint ends where an uninterrupted run ends, bit for bit;
/// the abort rule stops a run whose gain is below its bar.
/// </summary>
public sealed class LoopTrainerTests : IDisposable
{
    private static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "loop-adapter-tiny");

    private readonly ITestOutputHelper _out;
    private readonly TempDir _dir = new();
    private readonly Vindex3Container _container;
    private readonly OperandStore _store;
    private readonly ComponentOpPlan _plan;
    private readonly LoopAdapter _adapter;

    public LoopTrainerTests(ITestOutputHelper output)
    {
        _out = output;
        string folder = Path.Combine(_dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Fixture, "model"), folder, "loop-tiny", new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        _adapter = LoopedCheckpointImport.Read(Path.Combine(Fixture, "ckpt.safetensors"));
        _container = Vindex3Container.Open(folder);
        _store = _container.CreateOperandStore();
        _plan = Planner.Plan(_container, "target", _store);
    }

    public void Dispose()
    {
        _store.Dispose();
        _container.Dispose();
        _dir.Dispose();
    }

    private const int SeqLen = 24;

    private TrainableModel Model(IBackend b) => new(_plan, _store, b, TrainSelection.From(["^$"], []), SeqLen);

    /// <summary>Sequences of a random 4-token start, then 20 tokens the imported looped model picks greedily at 3
    /// passes; only those are learned.</summary>
    private List<TrainSequence> LoopedText(TrainableModel model, int count, int seed)
    {
        var b = model.Backend;
        using var bridge = LoopAdapterFile.Bridge(b, _adapter);
        int vocab = _plan.Output!.VocabSize;
        var rng = new Random(seed);
        var list = new List<TrainSequence>();
        for (int s = 0; s < count; s++)
        {
            var tokens = Enumerable.Range(0, 4).Select(_ => 3 + rng.Next(vocab - 3)).ToList();
            while (tokens.Count < SeqLen + 1)
            {
                var ids = tokens.ToArray();
                var batch = new TokenBatch { Ids = ids, Targets = new int[ids.Length], Batch = 1, Seq = ids.Length };
                Tensor anchor;
                using (var t0 = new Tape(b) { Recording = false })
                {
                    var x = model.LoopPrelude(t0, batch, bridge.Shape.Start);
                    anchor = b.Alloc(x.Rows, x.Cols);
                    b.Copy(x.Value, anchor);
                }
                using (anchor)
                using (var first = LoopForward.FirstPass(model, bridge.Shape, anchor, batch))
                using (var tape = new Tape(b) { Recording = false })
                {
                    var hidden = LoopForward.Hidden(tape, model, bridge, batch, anchor, first, 3, 3);
                    var (head, multiplier, _) = model.LoopHead();
                    var last = Ops.Rows(tape, hidden, tape.Own(b.Indices([ids.Length - 1])));
                    var logits = Ops.Scale(tape, Ops.Linear(tape, last, head), multiplier).Value.ToArray();
                    tokens.Add(Array.IndexOf(logits, logits.Max()));
                }
            }
            list.Add(new TrainSequence(tokens.ToArray(), tokens.Select((_, i) => i >= 4).ToArray()));
        }
        return list;
    }

    private static LoopTrainOptions Options(int steps) => new()
    {
        Passes = [2, 3], Steps = steps, Accumulate = 2, EvalEvery = 10, AbortStep = 0, Seed = 7,
        Loss = new LoopLossOptions { TopK = 16, StopTokens = [2] },
    };

    private static LoopOptimizerOptions Rates => new() { LearningRate = 3e-3, WarmupSteps = 5 };

    private (LoopBoundaryCache Train, LoopBoundaryCache Held) Caches(TrainableModel model, LoopBridgeShape shape, LoopTrainOptions o,
        int train = 12, int held = 6)
    {
        var data = LoopedText(model, train + held, seed: 3);
        return (LoopBoundaryCache.Build(model, shape, data.Take(train).ToList(), SeqLen, o.Loss, Path.Combine(_dir.Path, "train.f32")),
            LoopBoundaryCache.Build(model, shape, data.Skip(train).ToList(), SeqLen, o.Loss, Path.Combine(_dir.Path, "held.f32")));
    }

    [Fact]
    public void A_Bridge_From_Zero_Learns_What_The_Looped_Model_Wrote()
    {
        var b = new CpuBackend();
        using var model = Model(b);
        var shape = LoopAdapterFile.ShapeOf(_adapter);
        var o = Options(160);
        var (train, held) = Caches(model, shape, o, train: 48, held: 8);
        using (train)
        using (held)
        {
            using (var imported = LoopAdapterFile.Bridge(b, _adapter))
            using (var none = new LoopOptimizer(imported, Rates))
            {
                var ceiling = new LoopTrainer(model, imported, none, train, held, o).HeldOut()!;
                _out.WriteLine($"the imported adapter on the held-out rows: 1 pass {ceiling.Nll1:F4}, 2 {ceiling.Nll2:F4}, 3 {ceiling.Nll3:F4}");
            }
            using var bridge = LoopBridge.Create(b, shape, seed: 11);
            using var optimizer = new LoopOptimizer(bridge, Rates);
            var trainer = new LoopTrainer(model, bridge, optimizer, train, held, o);
            var start = trainer.HeldOut()!;
            // Zero gates: every pass count is the model.
            Assert.Equal(start.Nll1, start.Nll2);
            Assert.Equal(start.Nll1, start.Nll3);
            LoopStepReport? last = null;
            for (int s = 0; s < o.Steps; s++)
            {
                last = trainer.TrainStep();
            }
            var end = trainer.HeldOut()!;
            _out.WriteLine($"held-out start {start.Nll1:F4}; after {last!.Step} steps 1 pass {end.Nll1:F4}, 2 {end.Nll2:F4}, 3 {end.Nll3:F4}; train loss {last.Loss:F4}");
            Assert.Equal(start.Nll1, end.Nll1);       // one pass is the model, whatever the bridge
            Assert.True(end.Gain3 > 0.05, $"gain at 3 passes {end.Gain3}");
            Assert.True(end.Gain2 > 0, $"gain at 2 passes {end.Gain2}");
        }
    }

    [Fact]
    public void A_Run_Resumed_From_Its_Checkpoint_Ends_Where_An_Uninterrupted_One_Does()
    {
        var b = new CpuBackend();
        using var model = Model(b);
        var shape = LoopAdapterFile.ShapeOf(_adapter);
        var o = Options(12);
        var (train, held) = Caches(model, shape, o);
        using (train)
        using (held)
        {
            Dictionary<string, float[]> Run(bool pause)
            {
                using var bridge = LoopBridge.Create(b, shape, seed: 11);
                using var optimizer = new LoopOptimizer(bridge, Rates);
                var trainer = new LoopTrainer(model, bridge, optimizer, train, held, o);
                while (trainer.Step < o.Steps)
                {
                    trainer.TrainStep();
                    if (pause && trainer.Step == 5)
                    {
                        string run = Path.Combine(_dir.Path, "run");
                        LoopCheckpoint.Save(run, bridge, optimizer, new System.Text.Json.Nodes.JsonObject { ["seed"] = o.Seed });
                        using var bridge2 = LoopBridge.Create(b, shape, seed: 99);
                        using var optimizer2 = new LoopOptimizer(bridge2, Rates);
                        Assert.Equal(5, LoopCheckpoint.Restore(run, bridge2, optimizer2));
                        var trainer2 = new LoopTrainer(model, bridge2, optimizer2, train, held, o);
                        while (trainer2.Step < o.Steps)
                        {
                            trainer2.TrainStep();
                        }
                        return bridge2.Values();
                    }
                }
                return bridge.Values();
            }
            var straight = Run(pause: false);
            var resumed = Run(pause: true);
            foreach (var (name, values) in straight)
            {
                Assert.Equal(values, resumed[name]);
            }
        }
    }

    [Fact]
    public void The_Abort_Rule_Stops_A_Run_Below_Its_Bar_At_Its_Step_Only()
    {
        var b = new CpuBackend();
        using var model = Model(b);
        var shape = LoopAdapterFile.ShapeOf(_adapter);
        var o = Options(6) with { AbortStep = 3, AbortGain = 10 };
        var (train, held) = Caches(model, shape, o);
        using (train)
        using (held)
        {
            using var bridge = LoopBridge.Create(b, shape, seed: 11);
            using var optimizer = new LoopOptimizer(bridge, Rates);
            var trainer = new LoopTrainer(model, bridge, optimizer, train, held, o);
            trainer.TrainStep();
            Assert.False(trainer.Aborts(trainer.HeldOut()!));     // not its step
            trainer.TrainStep();
            trainer.TrainStep();
            Assert.True(trainer.Aborts(trainer.HeldOut()!));      // step 3, a gain far below 10 nats
            Assert.False(new LoopTrainer(model, bridge, optimizer, train, held, o with { AbortGain = -10 }).Aborts(trainer.HeldOut()!));
        }
    }

    /// <summary>The CUDA backend, or null without a device (the test passes vacuously; AMQL_REQUIRE_GPU=1 fails).</summary>
    private static CudaBackend? Gpu()
    {
        var gpu = CudaBackend.TryCreate(out var why);
        if (gpu is null && Environment.GetEnvironmentVariable("AMQL_REQUIRE_GPU") == "1")
        {
            Assert.Fail($"AMQL_REQUIRE_GPU=1 but no CUDA backend: {why}");
        }
        return gpu;
    }

    private static float MaxAbs(float[] a) => a.Max(v => Math.Abs(v));

    /// <summary>
    /// The device run train-loop makes: anchors from the GPU inference engine (LoopEngine.WriteAnchors, every stream),
    /// a CUDA trainer loaded from the range's start only, the loss and teacher rows by the device kernels, the bridge's
    /// row scales broadcast. Checked against the CPU run of the same data: the anchors, the held-out losses before and
    /// after training, and the written adapter as the engine serves it (LoopEngine.Losses) against the trainer's numbers.
    /// </summary>
    [Fact]
    public void A_Device_Run_From_Engine_Anchors_Matches_The_Host_Run()
    {
        using var gpu = Gpu();
        if (gpu is null)
        {
            return;
        }
        var cpu = new CpuBackend();
        var shape = LoopAdapterFile.ShapeOf(_adapter);
        var o = Options(30);
        List<TrainSequence> data;
        using (var hostModel = Model(cpu))
        {
            data = LoopedText(hostModel, 18, seed: 3);
        }
        var train = data.Take(12).ToList();
        var held = data.Skip(12).ToList();

        // Host: the trainer's own anchors.
        using var hostModel2 = Model(cpu);
        using var hostTrain = LoopBoundaryCache.Build(hostModel2, shape, train, SeqLen, o.Loss, Path.Combine(_dir.Path, "h-train.f32"));
        using var hostHeld = LoopBoundaryCache.Build(hostModel2, shape, held, SeqLen, o.Loss, Path.Combine(_dir.Path, "h-held.f32"));

        // Device: the engine's anchors, then the trainer from layer Start.
        string dTrain = Path.Combine(_dir.Path, "d-train.f32"), dHeld = Path.Combine(_dir.Path, "d-held.f32");
        using (var session = new DecodeSession(_plan, _store))
        {
            var engine = session.DeviceEngine();
            Assert.True(engine is not null, $"no GPU engine: {session.GpuRefusal}");
            LoopEngine.WriteAnchors(engine!, shape, SeqLen, (train, dTrain), (held, dHeld));
        }
        using var deviceModel = new TrainableModel(_plan, _store, gpu, TrainSelection.From(["^$"], []), SeqLen, loadFrom: shape.Start);
        using var devTrain = LoopBoundaryCache.Build(deviceModel, shape, train, SeqLen, o.Loss, dTrain, anchorsWritten: true);
        using var devHeld = LoopBoundaryCache.Build(deviceModel, shape, held, SeqLen, o.Loss, dHeld, anchorsWritten: true);
        double worst = 0;
        for (int i = 0; i < train.Count; i++)
        {
            using var h = hostTrain.Anchor(cpu, i);
            using var d = devTrain.Anchor(gpu, i);
            var hv = h.ToArray();
            var dv = d.ToArray();
            worst = Math.Max(worst, hv.Zip(dv, (x, y) => Math.Abs(x - y)).Max() / Math.Max(1e-6, MaxAbs(hv)));
        }
        _out.WriteLine($"engine anchors against the trainer's: largest difference {worst:G3} of the largest value");
        Assert.True(worst < 1e-3, $"engine anchors differ by {worst:G3}");

        Dictionary<string, float[]> Run(IBackend b, TrainableModel model, LoopBoundaryCache tr, LoopBoundaryCache he, out LoopHeldOut start,
            out LoopHeldOut end, out LoopStepReport first)
        {
            using var bridge = LoopBridge.Create(b, shape, seed: 11);
            using var optimizer = new LoopOptimizer(bridge, Rates);
            var trainer = new LoopTrainer(model, bridge, optimizer, tr, he, o);
            start = trainer.HeldOut()!;
            first = trainer.TrainStep();
            while (trainer.Step < o.Steps)
            {
                trainer.TrainStep();
            }
            end = trainer.HeldOut()!;
            return bridge.Values();
        }
        var hostValues = Run(cpu, hostModel2, hostTrain, hostHeld, out var hs, out var he, out var hf);
        var devValues = Run(gpu, deviceModel, devTrain, devHeld, out var ds, out var de, out var df);
        _out.WriteLine($"step 1 loss host {hf.Loss:F6} (ce {hf.Ce:F6}, kl {hf.Kl:F6}, stop {hf.Stop:F6}), device {df.Loss:F6} " +
            $"(ce {df.Ce:F6}, kl {df.Kl:F6}, stop {df.Stop:F6}) at {hf.Passes}/{df.Passes} passes");
        Assert.Equal(hf.Passes, df.Passes);
        Assert.True(Math.Abs(hf.Loss - df.Loss) < 1e-3 * hf.Loss, $"step 1 loss: host {hf.Loss}, device {df.Loss}");
        Assert.True(Math.Abs(hf.Kl - df.Kl) < 1e-3 * Math.Max(1e-3, hf.Kl) + 1e-5, $"step 1 KL: host {hf.Kl}, device {df.Kl}");
        _out.WriteLine($"held-out host  start {hs.Nll1:F5}, end 1/2/3 {he.Nll1:F5} {he.Nll2:F5} {he.Nll3:F5}");
        _out.WriteLine($"held-out device start {ds.Nll1:F5}, end 1/2/3 {de.Nll1:F5} {de.Nll2:F5} {de.Nll3:F5}");
        Assert.True(Math.Abs(hs.Nll1 - ds.Nll1) < 1e-3, $"one pass: host {hs.Nll1}, device {ds.Nll1}");
        // After 30 steps the two runs are on paths of their own (Adam's early steps follow a gradient's sign, the top-k
        // sets have kinks): both must gain, not agree.
        Assert.True(he.Gain3 > 0 && de.Gain3 > 0, $"gains at 3 passes: host {he.Gain3}, device {de.Gain3}");
        double drift = hostValues.Max(kv => kv.Value.Zip(devValues[kv.Key], (x, y) => Math.Abs(x - y)).DefaultIfEmpty(0).Max() /
            Math.Max(1e-3, MaxAbs(kv.Value)));
        _out.WriteLine($"bridge after {o.Steps} steps, device against host: largest difference {drift:G3} of a tensor's largest value");

        // The device run's adapter as the engine serves it.
        string folder = Path.Combine(_dir.Path, "adapter");
        using (var bridge = LoopBridge.Create(gpu, shape, seed: 1))
        {
            foreach (var (name, values) in devValues)
            {
                gpu.Upload(bridge.Parameters.First(p => p.Name == name).Var.Value, values);
            }
            LoopAdapterFile.Adapter(bridge, "device", "test", 3, 3).Save(folder);
        }
        deviceModel.Dispose();
        gpu.Trim();
        using (var session = new DecodeSession(_plan, _store))
        {
            var served = LoopEngine.Losses(session.DeviceEngine()!, LoopAdapter.Load(folder), held, SeqLen);
            _out.WriteLine($"served by the engine 1/2/3 {served[0]:F5} {served[1]:F5} {served[2]:F5}");
            Assert.True(Math.Abs(served[0] - de.Nll1) < 2e-3, $"engine 1 pass {served[0]}, trainer {de.Nll1}");
            Assert.True(Math.Abs(served[2] - de.Nll3) < 5e-3, $"engine 3 passes {served[2]}, trainer {de.Nll3}");
        }
    }

    /// <summary>
    /// The frozen layers streamed (ParameterStream: a device budget far below the model, so layers are evicted and read
    /// again through host memory and the disk store), each loop layer made resident inside its scope for the forward
    /// and the recomputed backward: the anchors, the held-out losses and the bridge after training are the resident
    /// run's, bit for bit (the stream promises the resident arithmetic).
    /// </summary>
    [Theory]
    [InlineData("cpu")]
    [InlineData("cuda")]
    public void A_Streamed_Run_Is_The_Resident_Run(string backend)
    {
        using var gpu = backend == "cuda" ? Gpu() : null;
        if (backend == "cuda" && gpu is null)
        {
            return;
        }
        IBackend b = gpu is not null ? gpu : new CpuBackend();
        var shape = LoopAdapterFile.ShapeOf(_adapter);
        var o = Options(8);
        List<TrainSequence> data;
        using (var m = Model(new CpuBackend()))
        {
            data = LoopedText(m, 9, seed: 5);
        }
        (Dictionary<string, float[]> Values, LoopHeldOut Start, LoopHeldOut End, float[] Anchor) Run(bool streamed, string tag)
        {
            using var model = new TrainableModel(_plan, _store, b, TrainSelection.From(["^$"], []), SeqLen, streamed: streamed);
            using var stream = streamed
                ? new ParameterStream(model, new StreamOptions
                {
                    DeviceBytes = 64 << 10, HostBytes = 128 << 10, DiskDirectory = Path.Combine(_dir.Path, $"stream-{tag}"),
                }, new TrainOptions())
                : null;
            using var train = LoopBoundaryCache.Build(model, shape, data.Take(6).ToList(), SeqLen, o.Loss, Path.Combine(_dir.Path, $"{tag}-t.f32"));
            using var held = LoopBoundaryCache.Build(model, shape, data.Skip(6).ToList(), SeqLen, o.Loss, Path.Combine(_dir.Path, $"{tag}-h.f32"));
            using var bridge = LoopBridge.Create(b, shape, seed: 11);
            using var optimizer = new LoopOptimizer(bridge, Rates);
            var trainer = new LoopTrainer(model, bridge, optimizer, train, held, o);
            var start = trainer.HeldOut()!;
            while (trainer.Step < o.Steps)
            {
                trainer.TrainStep();
            }
            var end = trainer.HeldOut()!;
            using var a = train.Anchor(b, 0);
            if (stream is not null)
            {
                var t = stream.ResetTraffic();
                _out.WriteLine($"{backend} streamed: {t.SourceRead:N0} B read from the container, {t.HostToDevice:N0} B host to device, device peak {t.DevicePeak:N0} B");
            }
            return (bridge.Values(), start, end, a.ToArray());
        }
        var resident = Run(false, backend + "-r");
        var streamedRun = Run(true, backend + "-s");
        Assert.Equal(resident.Anchor, streamedRun.Anchor);
        Assert.Equal(resident.Start, streamedRun.Start);
        if (gpu is null)
        {
            Assert.Equal(resident.End, streamedRun.End);
            foreach (var (name, values) in resident.Values)
            {
                Assert.Equal(values, streamedRun.Values[name]);
            }
        }
        else
        {
            // On CUDA two resident runs already differ in the last bits after a few steps (gradients summed with atomic
            // adds in the existing device kernels), so the streamed run is held to that spread, not to the bit.
            var again = Run(false, backend + "-r2");
            double Spread(LoopHeldOut x, LoopHeldOut y) => Math.Max(Math.Abs(x.Nll2 - y.Nll2), Math.Abs(x.Nll3 - y.Nll3));
            double residentSpread = Spread(resident.End, again.End), streamedSpread = Spread(resident.End, streamedRun.End);
            _out.WriteLine($"cuda: held-out after {o.Steps} steps, resident against resident {residentSpread:G3}, streamed against resident {streamedSpread:G3}");
            Assert.Equal(resident.End.Nll1, streamedRun.End.Nll1);
            Assert.True(streamedSpread < 1e-6, $"streamed against resident {streamedSpread}");
        }
        _out.WriteLine($"{backend}: held-out after {o.Steps} steps 1/2/3 {resident.End.Nll1:F5} {resident.End.Nll2:F5} {resident.End.Nll3:F5}, the same streamed");
    }
}
