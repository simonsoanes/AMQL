using Amql.MicroModel.Client;
using Amql.MicroModel.Engine;
using Amql.MicroModel.Gpu;
using Amql.MicroModel.Hosting;
using Amql.MicroModel.Learning;
using Amql.MicroModel.Runtimes;

namespace Amql.MicroModel.Tests;

/// <summary>The risky paths an independent review named: whole-tick checks, failed launches, refused values, the reply cap,
/// pinning, training only on observations, fairness, shutdown, caps, checksums, bindings within a frame, the client's edges.</summary>
public class ReviewTests
{
    private static readonly MicroEngineOptions Cpu = new() { Gpu = GpuMode.Off, SynchronousTraining = true };

    private static MicroModelSpec Spec(string key = "m", int replay = 100, MicroDevice device = MicroDevice.Cpu, int inputs = 2, int outputs = 1) => new()
    {
        Key = key,
        Features = Enumerable.Range(0, inputs).Select(i => $"x{i}").ToArray(),
        Outputs = Enumerable.Range(0, outputs).Select(i => $"y{i}").ToArray(),
        Hidden = [8],
        Device = device,
        Learning = new LearnerOptions { LearningRate = 0.01f, BatchSize = 8, ReplayCapacity = replay, StepsPerTick = 1, Seed = 5 },
    };

    private static (MicroModelHost Host, MicroBinding Live) Open(TempDir dir, MicroEngineOptions options, MicroModelSpec spec, MicroHostOptions? hostOptions = null)
    {
        var host = new MicroModelHost(new MicroModelEngine(options), hostOptions);
        new FolderMicroModelCatalog(dir.Path, host).CreateAsync(spec, default).AsTask().GetAwaiter().GetResult();
        return (host, host.Bind(spec.Key, spec.Schema.Hash, MicroWire.Live));
    }

    private static MicroTick Observe(MicroSlot slot, int rows, int inputs = 2, int outputs = 1, float value = 0.5f)
    {
        var t = new MicroTick();
        t.Observe(slot, Enumerable.Repeat(value, rows * inputs).ToArray(), Enumerable.Repeat(value, rows * outputs).ToArray(), rows);
        return t;
    }

    // ── H1: a tick is checked whole before anything changes ────────────────────────────────────

    [Fact]
    public void ATickObservingMoreThanTheRing_IsRefused_AndNothingChanges()
    {
        using var dir = new TempDir();
        var (host, b) = Open(dir, Cpu, Spec(replay: 100));
        using (host)
        {
            var e = Assert.Throws<ArgumentException>(() => host.Engine.Run(Observe(b.Slot, 150)));
            Assert.Contains("replay capacity", e.Message);
            Assert.Equal(0, b.Slot.Book!.Observed);
            Assert.Equal(0, b.Slot.Book.Count);
            host.Engine.Run(Observe(b.Slot, 100));   // exactly the ring: fine
            Assert.Equal(100, b.Slot.Book.Observed);
        }
    }

    [Fact]
    public async Task CombinedCallersThatOverflowOneTick_AreSplit_EachAppliedOnce()
    {
        using var dir = new TempDir();
        var (host, b) = Open(dir, Cpu, Spec(replay: 100));
        using (host)
        {
            host.HoldCombiner(true);   // as if a tick were running: the callers queue up together
            var t1 = host.RunAsync(Observe(b.Slot, 60));
            var t2 = host.RunAsync(Observe(b.Slot, 60));
            var t3 = host.RunAsync(Observe(b.Slot, 30));
            Assert.False(t1.IsCompleted);
            host.HoldCombiner(false);
            await Task.WhenAll(t1, t2, t3);
            Assert.Equal(150, b.Slot.Book!.Observed);          // each row once: none dropped, none twice
            Assert.True(host.TickCounts.Ticks >= 2);           // 60 + 60 > 100: two ticks at least
            var big = await Assert.ThrowsAsync<ArgumentException>(() => host.RunAsync(Observe(b.Slot, 101)));
            Assert.Equal(150, b.Slot.Book.Observed);
        }
    }

    [GpuFact]
    public void A16MbObserve_IsRefusedBeforeTheBooksChange()
    {
        using var dir = new TempDir();
        var options = new MicroEngineOptions { Gpu = GpuMode.Required, GpuMemoryBudget = 512L << 20, MaxGpuModels = 8 };
        var (host, b) = Open(dir, options, Spec(replay: 1 << 21, device: MicroDevice.Gpu));
        using (host)
        {
            int rows = (16 << 20) / (4 * 4) + 1000;   // (2 inputs + 1 target + weight + ring slot) floats a row: over 16 MB
            var e = Assert.Throws<ArgumentException>(() => host.Engine.Run(Observe(b.Slot, rows)));
            Assert.Contains("staging", e.Message);
            Assert.Equal(0, b.Slot.Book!.Observed);
            Assert.Equal(0, b.Slot.Book.Head);
            host.Engine.Run(Observe(b.Slot, 1000));
            Assert.Equal(1000, b.Slot.Book.Observed);
        }
    }

    [GpuFact]
    public void ACombinedTickOverTheStagingArea_IsSplit()
    {
        using var dir = new TempDir();
        var options = new MicroEngineOptions { Gpu = GpuMode.Required, GpuStagingBytes = 2 << 20, GpuOutputBytes = 1 << 20, GpuMemoryBudget = 256L << 20, MaxGpuModels = 8 };
        var (host, b) = Open(dir, options, Spec(replay: 1 << 20, device: MicroDevice.Gpu));
        using (host)
        {
            var budget = host.Engine.NewBudget();
            var a = Observe(b.Slot, 60_000);   // 1.2 MB a caller, 2.4 MB together
            var c = Observe(b.Slot, 60_000);
            Assert.True(budget.TryAdd(a, out _));
            Assert.False(budget.TryAdd(c, out var why));
            Assert.Contains("staging", why);
            host.HoldCombiner(true);
            var ta = host.RunAsync(a);
            var tc = host.RunAsync(c);
            host.HoldCombiner(false);
            Task.WaitAll(ta, tc);
            host.Engine.Quiesce();
            Assert.Equal(120_000, b.Slot.Book!.Observed);
        }
    }

    [GpuFact]
    public void AFailedLaunch_PutsTheBooksBack_AndTheNextTickRuns()
    {
        using var dir = new TempDir();
        var options = new MicroEngineOptions { Gpu = GpuMode.Required, GpuStagingBytes = 2 << 20, GpuOutputBytes = 1 << 20, GpuMemoryBudget = 256L << 20, MaxGpuModels = 8 };
        var spec = Spec(replay: 1000, device: MicroDevice.Gpu) with { Learning = new LearnerOptions { BatchSize = 8, ReplayCapacity = 1000, StepsPerTick = 2, Seed = 5 } };
        var (host, b) = Open(dir, options, spec);
        using (host)
        {
            host.Engine.Run(Observe(b.Slot, 10));
            host.Engine.Quiesce();
            var book = b.Slot.Book!;
            var before = (book.Observed, book.Head, book.Count, book.Steps);
            var rewards = new MicroTick();
            rewards.Observe(b.Slot, new float[] { 1, 2, 3, 4 }, new float[] { 1, 0 }, 2, new float[] { 5, -5 }, rewards: true);
            bool fail = true;
            host.Engine.Gpu!.LaunchFault = () => fail;
            Assert.Throws<InvalidOperationException>(() => host.Engine.Run(rewards));
            Assert.Equal(before, (book.Observed, book.Head, book.Count, book.Steps));
            fail = false;
            host.Engine.Run(rewards);
            host.Engine.Quiesce();
            Assert.Equal(before.Observed + 2, book.Observed);
            Assert.Equal(before.Steps + 2, book.Steps);   // trained once (2 steps), not twice
        }
    }

    [GpuFact]
    public void AFailureAfterTheLaunch_KeepsTheBooksWithTheDevice_AndTheNextTickRuns()
    {
        using var dir = new TempDir();
        var options = new MicroEngineOptions { Gpu = GpuMode.Required, GpuStagingBytes = 2 << 20, GpuOutputBytes = 1 << 20, GpuMemoryBudget = 256L << 20, MaxGpuModels = 8 };
        var spec = Spec(replay: 1000, device: MicroDevice.Gpu) with { Learning = new LearnerOptions { BatchSize = 8, ReplayCapacity = 1000, StepsPerTick = 2, Seed = 5 } };
        var (host, b) = Open(dir, options, spec);
        using (host)
        {
            host.Engine.Run(Observe(b.Slot, 10));
            host.Engine.Quiesce();
            var book = b.Slot.Book!;
            var before = (book.Observed, book.Steps);
            bool fail = true;
            host.Engine.Gpu!.WaitFault = () => fail;
            Assert.Throws<InvalidOperationException>(() => host.Engine.Run(Observe(b.Slot, 2)));
            Assert.Equal(before.Observed + 2, book.Observed);   // the device has them: the books keep them
            fail = false;
            host.Engine.Run(Observe(b.Slot, 2));   // the other half; the failed tick's training completes first
            host.Engine.Quiesce();
            Assert.Equal(before.Observed + 4, book.Observed);
            Assert.Equal(before.Steps + 4, book.Steps);

            // a failure reported late, at the sync: the launched steps count, once, and the next tick runs
            host.Engine.Run(Observe(b.Slot, 2));
            var mid = book.Steps;
            host.Engine.Gpu.SyncFault = () => true;
            Assert.Throws<InvalidOperationException>(() => host.Engine.Run(Observe(b.Slot, 2)));
            host.Engine.Gpu.SyncFault = null;
            Assert.Equal(mid + 2, book.Steps);
            Assert.Contains("GPU training failed", b.Slot.LastError);
            host.Engine.Run(Observe(b.Slot, 2));
            host.Engine.Quiesce();
            Assert.Equal(mid + 4, book.Steps);
            var y = new float[1];
            var t = new MicroTick();
            t.Predict(b.Slot, new float[] { 0.1f, 0.2f }, 1, y);
            host.Engine.Run(t);
            Assert.True(float.IsFinite(y[0]));
        }
    }

    // ── the combiner's hand-off: no caller is left waiting ──────────────────────────────────────

    [Fact]
    public async Task ManyCallersAtOnce_EveryCallCompletes()
    {
        using var dir = new TempDir();
        var (host, b) = Open(dir, new MicroEngineOptions { Gpu = GpuMode.Off }, Spec());
        using (host)
        {
            const int threads = 16, calls = 3000;
            var all = Enumerable.Range(0, threads).Select(t => Task.Run(async () =>
            {
                var y = new float[1];
                for (int i = 0; i < calls; i++)
                {
                    var tick = new MicroTick();
                    tick.Predict(b.Slot, new float[] { t, i }, 1, y);
                    // a lost wake-up leaves a call waiting with no combiner to run it: it would time out here
                    await host.RunAsync(tick).WaitAsync(TimeSpan.FromSeconds(30));
                }
            })).ToArray();
            await Task.WhenAll(all);
            Assert.Equal(threads * calls, (int)b.Slot.Predictions);
        }
    }

    [Fact]
    public async Task AModelRemovedAfterTheBatchIsChecked_FailsOnlyItsCallers()
    {
        using var dir = new TempDir();
        using var host = new MicroModelHost(new MicroModelEngine(Cpu));
        var catalog = new FolderMicroModelCatalog(dir.Path, host);
        await catalog.CreateAsync(Spec("a"), default);
        await catalog.CreateAsync(Spec("b"), default);
        var a = host.Bind("a", Spec("a").Schema.Hash, MicroWire.Live);
        var bb = host.Bind("b", Spec("b").Schema.Hash, MicroWire.Live);
        host.HoldCombiner(true);
        var ya = new float[1];
        var ta = new MicroTick();
        ta.Predict(a.Slot, new float[] { 0.1f, 0.2f }, 1, ya);
        var tb = new MicroTick();
        tb.Predict(bb.Slot, new float[] { 0.1f, 0.2f }, 1, new float[1]);
        var fa = host.RunAsync(ta);
        var fb = host.RunAsync(tb);
        host.BeforeEngineRun = () =>
        {
            host.BeforeEngineRun = null;
            host.Close("b");   // removed between the batch's check and the engine
        };
        host.HoldCombiner(false);
        await fa;
        var e = await Assert.ThrowsAsync<MicroModelException>(() => fb);
        Assert.Equal("micromodel_gone", e.Code);
        var want = new float[1];
        host.Engine.ReadNetwork(a.Slot).ForwardBatch(new[] { 0.1f, 0.2f }, 1, want);
        Assert.Equal(want[0], ya[0]);
    }

    // ── checkpoints: periodic while it learns, and at once for a model never checkpointed ───────

    [Fact]
    public async Task AModelThatLearns_IsCheckpointedPeriodically_AndOnlyWhenItLearnt()
    {
        using var dir = new TempDir();
        string folder = Path.Combine(dir.Path, "m");
        MicroModelContainer.Create(folder, Spec("m"));
        Assert.False(File.Exists(Path.Combine(folder, MicroModelContainer.LiveFile)));
        using var host = new MicroModelHost(new MicroModelEngine(Cpu), new MicroHostOptions { CheckpointInterval = TimeSpan.Zero });
        host.Open("m", folder);
        Assert.True(File.Exists(Path.Combine(folder, MicroModelContainer.LiveFile)));   // never checkpointed: written on open
        Assert.Equal(0, host.CheckpointDirty());   // nothing learnt since
        var b = host.Bind("m", Spec("m").Schema.Hash, MicroWire.Live);
        for (int i = 0; i < 10; i++)
        {
            var t = new MicroTick();
            t.Observe(b.Slot, new[] { 0.1f * i, 0.2f }, new[] { 1f }, 1);
            await host.RunAsync(t);
        }
        Assert.Equal(1, host.CheckpointDirty());
        Assert.Equal(10, MicroModelContainer.ReadMeta(folder).Counters["observed"]!.GetValue<long>());
        Assert.Equal(0, host.CheckpointDirty());
    }

    [Fact]
    public async Task TheTimer_CheckpointsADirtyModel()
    {
        using var dir = new TempDir();
        string folder = Path.Combine(dir.Path, "m");
        MicroModelContainer.Create(folder, Spec("m"));
        using var host = new MicroModelHost(new MicroModelEngine(Cpu), new MicroHostOptions { CheckpointInterval = TimeSpan.FromMilliseconds(100) });
        host.Open("m", folder);
        var b = host.Bind("m", Spec("m").Schema.Hash, MicroWire.Live);
        var t = new MicroTick();
        t.Observe(b.Slot, new[] { 0.1f, 0.2f }, new[] { 1f }, 1);
        await host.RunAsync(t);
        var until = DateTime.UtcNow.AddSeconds(10);
        while (MicroModelContainer.ReadMeta(folder).Counters["observed"]?.GetValue<long>() != 1 && DateTime.UtcNow < until)
        {
            await Task.Delay(50);
        }
        Assert.Equal(1, MicroModelContainer.ReadMeta(folder).Counters["observed"]!.GetValue<long>());
    }

    [Fact]
    public async Task AHeldContainer_IsCheckpointed_AndNotWrittenUntilReleased()
    {
        using var dir = new TempDir();
        string folder = Path.Combine(dir.Path, "m");
        MicroModelContainer.Create(folder, Spec("m"));
        using var host = new MicroModelHost(new MicroModelEngine(Cpu), new MicroHostOptions { CheckpointInterval = TimeSpan.Zero });
        host.Open("m", folder);
        var b = host.Bind("m", Spec("m").Schema.Hash, MicroWire.Live);
        var t = new MicroTick();
        t.Observe(b.Slot, new[] { 0.1f, 0.2f }, new[] { 1f }, 1);
        await host.RunAsync(t);
        Assert.Null(host.HoldContainer(Path.Combine(dir.Path, "not-open")));
        var hold = host.HoldContainer(folder)!;
        Assert.Equal(1, MicroModelContainer.ReadMeta(folder).Counters["observed"]!.GetValue<long>());   // checkpointed first
        var t2 = new MicroTick();
        t2.Observe(b.Slot, new[] { 0.3f, 0.2f }, new[] { 1f }, 1);
        await host.RunAsync(t2);   // ticks go on
        var snapshot = Task.Run(() => host.Snapshot("m", promote: true));
        Assert.False(snapshot.Wait(300));   // a write waits for the copy
        Assert.Empty(MicroModelContainer.ReadMeta(folder).Versions);
        hold.Dispose();
        await snapshot;
        Assert.Single(MicroModelContainer.ReadMeta(folder).Versions);
    }

    // ── H3: values that are not finite, weights below zero ─────────────────────────────────────

    [Fact]
    public void NonFiniteValues_AndNegativeWeights_AreRefusedInProcess()
    {
        using var dir = new TempDir();
        var (host, b) = Open(dir, Cpu, Spec());
        using (host)
        {
            var t = new MicroTick();
            Assert.Throws<ArgumentException>(() => t.Observe(b.Slot, new[] { float.NaN, 0f }, new[] { 1f }, 1));
            Assert.Throws<ArgumentException>(() => t.Observe(b.Slot, new[] { 0f, 0f }, new[] { float.PositiveInfinity }, 1));
            Assert.Throws<ArgumentException>(() => t.Observe(b.Slot, new[] { 0f, 0f }, new[] { 1f }, 1, new[] { -1f }));
            Assert.Throws<ArgumentException>(() => t.Observe(b.Slot, new[] { 0f, 0f }, new[] { 1f }, 1, new[] { float.NaN }, rewards: true));
            t.Observe(b.Slot, new[] { 0f, 0f }, new[] { 1f }, 1, new[] { -3f }, rewards: true);   // a negative reward is a reward
            Assert.Empty(t.Observes.Where(o => o.Rows != 1));
        }
    }

    [Fact]
    public async Task Stream_RefusesNonFiniteObservations_AsAProtocolError()
    {
        using var dir = new TempDir();
        var (host, b) = Open(dir, Cpu, Spec());
        using (host)
        {
            var session = new MicroStreamSession(new FolderMicroModelCatalog(dir.Path, host));
            var w = new MicroFrameWriter();
            w.Begin(1, MicroWire.FrameAck);
            w.Bind(1, "m", Spec().Schema.Hash, MicroWire.Live);
            w.Observe(1, [float.NaN, 0], [1], 1);
            var reply = new MicroFrameWriter();
            Assert.True(await session.HandleAsync(w.Buffer, w.Length, reply));
            var sections = new List<MicroSection>();
            Assert.True(MicroFrameReader.TryParse(reply.Buffer.Bytes[..reply.Length], out _, out _, sections, out _));
            var err = sections.Single(s => s.Kind == MicroWire.Error);
            Assert.Equal((uint)MicroWireError.Shape, MicroFrameReader.ReadError(reply.Buffer.Bytes, err).Code);
            Assert.Equal(0, b.Slot.Book!.Observed);
        }
    }

    // ── H2: the reply's size is checked before anything is allocated or computed ───────────────

    [Fact]
    public async Task APredictionTooLargeForAReply_IsAProtocolError()
    {
        using var dir = new TempDir();
        var (host, _) = Open(dir, Cpu, Spec(inputs: 1, outputs: 64));
        using (host)
        {
            var session = new MicroStreamSession(new FolderMicroModelCatalog(dir.Path, host));
            int rows = 70_000;   // 280 KB of features asking for 17.9 MB of outputs
            var w = new MicroFrameWriter(1 << 20);
            w.Begin(1, MicroWire.FrameAck);
            w.Bind(1, "m", Spec(inputs: 1, outputs: 64).Schema.Hash, MicroWire.Live);
            w.Predict(1, new float[rows], rows);
            var reply = new MicroFrameWriter();
            Assert.True(await session.HandleAsync(w.Buffer, w.Length, reply));
            var sections = new List<MicroSection>();
            Assert.True(MicroFrameReader.TryParse(reply.Buffer.Bytes[..reply.Length], out _, out _, sections, out _));
            Assert.DoesNotContain(sections, s => s.Kind == MicroWire.Prediction);
            var err = sections.Single(s => s.Kind == MicroWire.Error);
            Assert.Equal((uint)MicroWireError.Shape, MicroFrameReader.ReadError(reply.Buffer.Bytes, err).Code);
            Assert.Equal(0, host.Engine.Slots.Single().Predictions);
        }
    }

    // ── L6: a PREDICT runs on the binding it was sent under ─────────────────────────────────────

    [Fact]
    public async Task ARebindLaterInTheFrame_DoesNotChangeAnEarlierPredict()
    {
        using var dir = new TempDir();
        using var host = new MicroModelHost(new MicroModelEngine(Cpu));
        var catalog = new FolderMicroModelCatalog(dir.Path, host);
        var one = Spec("one", outputs: 1);
        var three = Spec("three", outputs: 3);
        await catalog.CreateAsync(one, default);
        await catalog.CreateAsync(three, default);
        var session = new MicroStreamSession(catalog);
        var w = new MicroFrameWriter();
        w.Begin(1, MicroWire.FrameAck);
        w.Bind(1, "one", one.Schema.Hash, MicroWire.Live);
        w.Predict(1, [0.1f, 0.2f], 1);
        w.Bind(1, "three", three.Schema.Hash, MicroWire.Live);
        var reply = new MicroFrameWriter();
        Assert.True(await session.HandleAsync(w.Buffer, w.Length, reply));
        var sections = new List<MicroSection>();
        Assert.True(MicroFrameReader.TryParse(reply.Buffer.Bytes[..reply.Length], out _, out _, sections, out _));
        var p = sections.Single(s => s.Kind == MicroWire.Prediction);
        Assert.Equal(4, p.PayloadBytes);   // "one"'s single output, not "three"'s three
        var want = new float[1];
        host.Engine.ReadNetwork(host.Bind("one", one.Schema.Hash, MicroWire.Live).Slot).ForwardBatch(new[] { 0.1f, 0.2f }, 1, want);
        Assert.Equal(want[0], reply.Buffer.Floats[p.PayloadFloat]);
    }

    // ── M1: binding the live model needs management rights ─────────────────────────────────────

    [Fact]
    public async Task AStreamWithoutManagement_BindsFrozenVersionsOnly()
    {
        using var dir = new TempDir();
        var (host, _) = Open(dir, Cpu, Spec());
        using (host)
        {
            host.Snapshot("m", promote: true);
            var session = new MicroStreamSession(new FolderMicroModelCatalog(dir.Path, host), mayLearn: false);
            var w = new MicroFrameWriter();
            w.Begin(1, MicroWire.FrameAck);
            w.Bind(1, "m", Spec().Schema.Hash, MicroWire.Live);
            w.Bind(2, "m", Spec().Schema.Hash, MicroWire.Promoted);
            var reply = new MicroFrameWriter();
            Assert.True(await session.HandleAsync(w.Buffer, w.Length, reply));
            var sections = new List<MicroSection>();
            Assert.True(MicroFrameReader.TryParse(reply.Buffer.Bytes[..reply.Length], out _, out _, sections, out _));
            Assert.Equal((ushort)2, sections.Single(s => s.Kind == MicroWire.Bound).Channel);
            Assert.Equal((ushort)1, sections.Single(s => s.Kind == MicroWire.Error).Channel);
        }
    }

    // ── M2: predictions never train ─────────────────────────────────────────────────────────────

    [Fact]
    public void Predictions_NeverTrain_ObservationsAndExplicitTicksDo()
    {
        using var dir = new TempDir();
        var (host, b) = Open(dir, Cpu, Spec());
        using (host)
        {
            host.Engine.Run(Observe(b.Slot, 20));
            long steps = b.Slot.Book!.Steps;
            Assert.Equal(1, steps);
            var y = new float[1];
            for (int i = 0; i < 10; i++)
            {
                var t = new MicroTick();
                t.Predict(b.Slot, new float[] { 0.1f, 0.2f }, 1, y);
                host.Engine.Run(t);
            }
            Assert.Equal(steps, b.Slot.Book.Steps);
            var train = new MicroTick();
            train.Train(b.Slot);
            host.Engine.Run(train);
            Assert.Equal(steps + 1, b.Slot.Book.Steps);
            Assert.Equal(12, b.Slot.Ticks);
        }
    }

    // ── M3: one model's CPU training does not hold up another model's predictions ──────────────

    [Fact]
    public async Task AnotherModelsTraining_DoesNotBlockAPrediction()
    {
        using var dir = new TempDir();
        using var host = new MicroModelHost(new MicroModelEngine(new MicroEngineOptions { Gpu = GpuMode.Off }));
        var catalog = new FolderMicroModelCatalog(dir.Path, host);
        var heavy = Spec("heavy", replay: 4096, inputs: 64, outputs: 64) with
        {
            Hidden = [512, 512],
            Learning = new LearnerOptions { BatchSize = 256, ReplayCapacity = 4096, StepsPerTick = 64, Seed = 1 },
        };
        await catalog.CreateAsync(heavy, default);
        await catalog.CreateAsync(Spec("light"), default);
        var hb = host.Bind("heavy", heavy.Schema.Hash, MicroWire.Live);
        var lb = host.Bind("light", Spec("light").Schema.Hash, MicroWire.Live);
        await host.RunAsync(Observe(hb.Slot, 2048, 64, 64));   // queues 64 steps of 256 rows through 512-wide layers
        var training = hb.Slot.Training;
        var y = new float[1];
        var t = new MicroTick();
        t.Predict(lb.Slot, new float[] { 0.1f, 0.2f }, 1, y);
        await host.RunAsync(t);
        Assert.True(training is { IsCompleted: false }, "the light model's prediction returned before the heavy model's training ended");
        host.Engine.Quiesce();
        Assert.Equal(64, hb.Slot.Book!.Steps);
    }

    // ── M4: shutdown checkpoints the state after the last tick ─────────────────────────────────

    [Fact]
    public async Task Dispose_RunsTheQueuedWork_ThenCheckpoints()
    {
        using var dir = new TempDir();
        var spec = Spec();
        var (host, b) = Open(dir, new MicroEngineOptions { Gpu = GpuMode.Off }, spec);
        host.HoldCombiner(true);
        var queued = host.RunAsync(Observe(b.Slot, 40));
        Assert.False(queued.IsCompleted);
        var stop = Task.Run(host.Dispose);
        await Task.Delay(50);
        host.HoldCombiner(false);
        await stop;
        await queued;
        await Assert.ThrowsAsync<MicroModelException>(() => host.RunAsync(Observe(b.Slot, 1)));

        using var again = new MicroModelHost(new MicroModelEngine(Cpu));
        await new FolderMicroModelCatalog(dir.Path, again).EnsureOpenAsync("m", default);
        Assert.Equal(40, again.Describe("m")["live"]!["observed"]!.GetValue<long>());
        Assert.Equal(1, again.Describe("m")["live"]!["steps"]!.GetValue<long>());
    }

    // ── M6: caps ─────────────────────────────────────────────────────────────────────────────────

    [Fact]
    public async Task Caps_ModelsAndResidentFrozenVersions()
    {
        using var dir = new TempDir();
        using var host = new MicroModelHost(new MicroModelEngine(Cpu), new MicroHostOptions { MaxModels = 1, MaxFrozenPerModel = 1 });
        var catalog = new FolderMicroModelCatalog(dir.Path, host);
        await catalog.CreateAsync(Spec("a"), default);
        var full = await Assert.ThrowsAsync<MicroModelException>(async () => await catalog.CreateAsync(Spec("b"), default));
        Assert.Equal("too_many_micromodels", full.Code);
        Assert.False(Directory.Exists(Path.Combine(dir.Path, "b")));   // nothing left behind

        host.Snapshot("a");
        host.Snapshot("a");
        var v1 = host.Bind("a", Spec("a").Schema.Hash, 1);
        var v2 = host.Bind("a", Spec("a").Schema.Hash, 2);
        Assert.True(v1.Slot.Removed);    // let go: a channel bound to it is told it is stale
        Assert.False(v2.Slot.Removed);
        Assert.False(host.Bind("a", Spec("a").Schema.Hash, 1).Slot.Removed);   // binding again brings it back

        var huge = Spec("h") with
        {
            Features = Enumerable.Range(0, 100).Select(i => $"f{i}").ToArray(),
            Learning = new LearnerOptions { ReplayCapacity = 4_000_000 },
        };
        Assert.Equal(400, Assert.Throws<MicroModelException>(huge.Validate).Status);
    }

    // ── L4: a version is checked against its sha256 when it is loaded ──────────────────────────

    [Fact]
    public void ADamagedVersion_IsRefusedWhenBound()
    {
        using var dir = new TempDir();
        var (host, _) = Open(dir, Cpu, Spec());
        using (host)
        {
            host.Snapshot("m", promote: true);
            string file = Path.Combine(dir.Path, "m", "versions", "1.amm");
            var bytes = File.ReadAllBytes(file);
            bytes[^1] ^= 0x55;
            File.WriteAllBytes(file, bytes);
            var e = Assert.Throws<MicroModelException>(() => host.Bind("m", Spec().Schema.Hash, MicroWire.Promoted));
            Assert.Equal("artifact_checksum_fail", e.Code);
        }
    }

    // ── one container, one id; the id it is served under is the one it reports ─────────────────

    [Fact]
    public void AContainerOpenUnderOneId_IsRefusedUnderAnother_AndItsVersionsCarryTheServedId()
    {
        using var dir = new TempDir();
        string folder = Path.Combine(dir.Path, "made-as");
        MicroModelContainer.Create(folder, Spec("made-as"));
        using var host = new MicroModelHost(new MicroModelEngine(Cpu));
        host.Open("served-as", folder);
        var e = Assert.Throws<MicroModelException>(() => host.Open("other", folder));
        Assert.Equal("container_in_use", e.Code);
        var v = host.Snapshot("served-as", promote: true);
        var art = MicroModelArtifact.Read(host.ReadArtifact("served-as", v.Version, out _));
        Assert.Equal("served-as", art.Descriptor.ModelKey);
        var entry = host.Manifest()["models"]![0]!;
        Assert.Equal("served-as", entry["model_key"]!.GetValue<string>());
        Assert.Equal("/amql/micromodels/served-as/versions/1/artifact", entry["artifact_uri"]!.GetValue<string>());
        host.Checkpoint("served-as");
        Assert.Contains("/amql/micromodels/served-as/", File.ReadAllText(Path.Combine(folder, "model.json")));
    }

    // ── L3: the staleness a client may keep is the model's own setting ─────────────────────────

    [Fact]
    public void TheManifest_PublishesMaxStaleness()
    {
        using var dir = new TempDir();
        var (host, _) = Open(dir, Cpu, Spec() with { MaxStalenessHours = 6 });
        using (host)
        {
            host.Snapshot("m", promote: true);
            Assert.Equal(6, host.Manifest()["models"]![0]!["max_staleness_hours"]!.GetValue<int>());
        }
    }

    // ── M5: a GPU slot's network is replaced only when the new one fits ───────────────────────

    [GpuFact]
    public void ARollbackToANetworkThatDoesNotFit_IsRefused_AndTheSlotKeepsItsOwn()
    {
        using var dir = new TempDir();
        var options = new MicroEngineOptions { Gpu = GpuMode.Required, GpuStagingBytes = 2 << 20, GpuOutputBytes = 1 << 20, GpuMemoryBudget = 64L << 20, MaxGpuModels = 8 };
        var (host, b) = Open(dir, options, Spec(device: MicroDevice.Gpu));
        using (host)
        {
            var before = host.Engine.ReadNetwork(b.Slot);
            var wide = MlpNetwork.CreateRandom(2, [MlpNetwork.MaxLayerWidth, MlpNetwork.MaxLayerWidth, MlpNetwork.MaxLayerWidth], 1, Activation.Relu, Activation.Linear, 1);
            Assert.Throws<InvalidOperationException>(() => host.Engine.ResetNetwork(b.Slot, wide));
            Assert.Equal(before.ParameterArray, host.Engine.ReadNetwork(b.Slot).ParameterArray);
            host.Engine.Run(Observe(b.Slot, 10));   // still runs
        }
    }

    // ── L8: the client's edges ─────────────────────────────────────────────────────────────────

    [Fact]
    public void Client_KeepsTheBasePath_RefusesFloatOverflow()
    {
        Assert.Equal("http://h/prefix/", MicroModelClient.WithSlash(new Uri("http://h/prefix")).AbsoluteUri);
        Assert.Equal("http://h/prefix/amql/micromodels", new Uri(MicroModelClient.WithSlash(new Uri("http://h/prefix")), "amql/micromodels").AbsoluteUri);
        Assert.Null(ChatCompletionsTeacher.ParseLabel("[1e300]", 1));
        Assert.Equal([0.5f], ChatCompletionsTeacher.ParseLabel("the answer is [0.5]", 1));
    }
}
