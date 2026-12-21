using Amql.MicroModel.Gpu;
using Amql.MicroModel.Learning;
using Amql.MicroModel.Runtimes;

namespace Amql.MicroModel.Engine;

/// <summary>Whether the engine uses the GPU.</summary>
public enum GpuMode : byte
{
    /// <summary>When the native backend and a device are present.</summary>
    Auto = 0,
    Off = 1,

    /// <summary>Fail when there is no GPU.</summary>
    Required = 2,
}

/// <summary>Engine settings.</summary>
public sealed record MicroEngineOptions
{
    public GpuMode Gpu { get; init; } = GpuMode.Auto;

    /// <summary>Most models resident on the GPU at once.</summary>
    public int MaxGpuModels { get; init; } = 1024;

    /// <summary>Device bytes the engine may hold (weights, optimizer state, replay rings).</summary>
    public long GpuMemoryBudget { get; init; } = 1L << 30;

    /// <summary>Mapped pinned bytes per staging half (inputs of one tick).</summary>
    public long GpuStagingBytes { get; init; } = 16L << 20;

    /// <summary>Mapped pinned bytes per output half (outputs of one tick).</summary>
    public long GpuOutputBytes { get; init; } = 4L << 20;

    /// <summary>
    /// Train inside <see cref="MicroModelEngine.Run"/> before it returns instead of after (CPU models).
    /// Off by default: a tick returns with its predictions and CPU training continues on a worker
    /// while the next tick waits for it.
    /// </summary>
    public bool SynchronousTraining { get; init; }
}

/// <summary>
/// Runs any number of micromodels, live (learning) or frozen, on the CPU and the GPU, one tick at a
/// time. A tick's predictions for every model and agent run together (on the GPU in one launch), then
/// its observations are learned from. A live model trains (its steps per tick) after a tick that observed
/// for it, or one that asked for it (<see cref="MicroTick.Train"/>, <see cref="MicroTick.TrainAll"/>);
/// predictions never train. Training follows the predictions, so a prediction never waits for the
/// training of its own tick; the next tick that uses the model waits for that training and sees the
/// trained weights. A tick that uses other models does not wait for it. Ticks are serialised (any thread
/// may call <see cref="Run"/>).
/// <para>A tick is checked whole before anything changes (<see cref="MicroTickBudget"/>): one that does not
/// fit the GPU's staging or output areas, or observes more rows for a model than its replay ring holds,
/// is refused with <see cref="ArgumentException"/> and no model's state changes. A launch that fails puts
/// every learner's bookkeeping back as it was.</para>
/// </summary>
public sealed class MicroModelEngine : IDisposable
{
    private readonly MicroEngineOptions _o;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly object _slotsLock = new();
    private readonly List<MicroSlot> _slots = [];
    private readonly MicroGpuPool? _gpu;
    private int _nextId;
    private long _tickStamp;
    private bool _gpuPending;
    private volatile bool _disposed;
    private readonly List<(MicroSlot Slot, long Out, Memory<float> Dest, int Count)> _gpuReads = [];
    private readonly List<(MicroSlot Slot, LearnerBook.Mark Mark)> _marks = [];
    private readonly List<(MicroSlot Slot, TrainStepPlan[] Plans, int LossOffset)> _pending = [];
    private readonly List<MicroSlot> _cpuTrain = [];
    private float[] _wScratch = new float[64];

    public MicroModelEngine(MicroEngineOptions? options = null)
    {
        _o = options ?? new MicroEngineOptions();
        if (_o.Gpu != GpuMode.Off && MicroGpuNative.Available)
        {
            try
            {
                _gpu = new MicroGpuPool(_o.MaxGpuModels, _o.GpuStagingBytes, _o.GpuOutputBytes, _o.GpuMemoryBudget);
            }
            catch (Exception) when (_o.Gpu == GpuMode.Auto)
            {
                _gpu = null;
            }
        }
        if (_o.Gpu == GpuMode.Required && _gpu is null)
        {
            throw new InvalidOperationException("A GPU was required for micromodels and none is available (the amql_micro library, native/amql_micro/build-micro, and a device).");
        }
    }

    public MicroEngineOptions Options => _o;

    /// <summary>Whether this engine can place models on the GPU.</summary>
    public bool GpuAvailable => _gpu is not null;

    /// <summary>Device bytes in use.</summary>
    public long GpuBytes => _gpu?.DeviceBytes ?? 0;

    internal MicroGpuPool? Gpu => _gpu;

    public IReadOnlyList<MicroSlot> Slots
    {
        get
        {
            lock (_slotsLock)
            {
                return _slots.ToArray();
            }
        }
    }

    /// <summary>A budget for building one tick out of several callers' work (<see cref="MicroTickBudget.TryAdd"/>).</summary>
    public MicroTickBudget NewBudget() => new(this);

    /// <summary>Adds a live model that learns from what it observes.</summary>
    public MicroSlot AddLive(MlpNetwork network, LearnerOptions options, MicroDevice device = MicroDevice.Auto)
    {
        ArgumentNullException.ThrowIfNull(network);
        ArgumentNullException.ThrowIfNull(options);
        options.Validate();
        return WithGate(() =>
        {
            var where = Resolve(device, network, options.ReplayCapacity, options.BatchSize);
            var slot = new MicroSlot(Interlocked.Increment(ref _nextId), true, where, network.InputCount, network.OutputCount);
            if (where == MicroDevice.Gpu)
            {
                slot.GpuIndex = _gpu!.Allocate();
                try
                {
                    _gpu.Define(slot.GpuIndex, network, options.ReplayCapacity);
                }
                catch
                {
                    _gpu.Release(slot.GpuIndex);
                    throw;
                }
                slot.GpuBook = new LearnerBook(options);
                slot.GpuOptions = options;
                slot.GpuNetwork = network.Clone();
            }
            else
            {
                slot.Cpu = new OnlineLearner(network, options);
            }
            lock (_slotsLock)
            {
                _slots.Add(slot);
            }
            return slot;
        });
    }

    /// <summary>Adds a frozen version (predict only). RuleTables always run on the CPU.</summary>
    public MicroSlot AddFrozen(IMicroModelVector model, MicroDevice device = MicroDevice.Auto)
    {
        ArgumentNullException.ThrowIfNull(model);
        var d = model.Descriptor;
        if (model is not AdaptiveMlp && device == MicroDevice.Gpu)
        {
            throw new InvalidOperationException($"A {d.Runtime} model runs on the CPU only.");
        }
        return WithGate(() =>
        {
            MicroDevice where = model is AdaptiveMlp mlp ? Resolve(device, mlp.NetworkUnsafe, 0, 1) : MicroDevice.Cpu;
            var slot = new MicroSlot(Interlocked.Increment(ref _nextId), false, where, d.InputDimension, d.OutputDimension);
            if (where == MicroDevice.Gpu)
            {
                slot.GpuIndex = _gpu!.Allocate();
                slot.GpuNetwork = ((AdaptiveMlp)model).NetworkUnsafe.Clone();
                try
                {
                    _gpu.Define(slot.GpuIndex, slot.GpuNetwork, 0);
                }
                catch
                {
                    _gpu.Release(slot.GpuIndex);
                    throw;
                }
            }
            else
            {
                slot.Frozen = model;
            }
            lock (_slotsLock)
            {
                _slots.Add(slot);
            }
            return slot;
        });
    }

    private MicroDevice Resolve(MicroDevice device, MlpNetwork net, int replay, int batch)
    {
        bool fits = _gpu is not null && _gpu.Fits(net, replay, batch);
        return device switch
        {
            MicroDevice.Cpu => MicroDevice.Cpu,
            MicroDevice.Gpu when _gpu is null => throw new InvalidOperationException("No GPU is available for micromodels on this host."),
            MicroDevice.Gpu when !fits => throw new InvalidOperationException("The model does not fit the GPU (too wide for one block, or over the memory budget)."),
            MicroDevice.Gpu => MicroDevice.Gpu,
            _ => fits ? MicroDevice.Gpu : MicroDevice.Cpu,
        };
    }

    public void Remove(MicroSlot slot)
    {
        WithGate(() =>
        {
            if (slot.Removed)
            {
                return 0;
            }
            CompletePendingLocked();
            WaitTraining(slot);
            slot.Removed = true;
            if (slot.GpuIndex >= 0)
            {
                _gpu!.Free(slot.GpuIndex);
                slot.GpuIndex = -1;
            }
            lock (_slotsLock)
            {
                _slots.Remove(slot);
            }
            return 0;
        });
    }

    /// <summary>The live (or frozen) weights now, after any training in flight.</summary>
    public MlpNetwork ReadNetwork(MicroSlot slot) => WithGate(() => ReadNetworkLocked(slot));

    /// <summary>A live model's weights with the counters that go with them, read together at a tick boundary (no
    /// training in between), for a checkpoint whose weights and counters agree.</summary>
    public MicroSlotState ReadState(MicroSlot slot) => WithGate(() =>
    {
        var net = ReadNetworkLocked(slot);
        var b = slot.Book!;
        return new MicroSlotState(net, b.Observed, b.Steps, b.ErrorEma, b.Growths);
    });

    private MlpNetwork ReadNetworkLocked(MicroSlot slot)
    {
        CompletePendingLocked();
        WaitTraining(slot);
        if (slot.Cpu is { } l)
        {
            return l.Snapshot();
        }
        if (slot.GpuNetwork is { } shape)
        {
            var net = shape.Clone();
            _gpu!.Read(slot.GpuIndex, net);
            return net;
        }
        if (slot.Frozen is AdaptiveMlp m)
        {
            return m.Network;
        }
        throw new InvalidOperationException("This slot has no network (a RuleTable).");
    }

    /// <summary>Replaces a live model's weights (a rollback): the optimizer restarts, the replay buffer stays.</summary>
    public void ResetNetwork(MicroSlot slot, MlpNetwork network) => WithGate(() =>
    {
        if (!slot.IsLive)
        {
            throw new InvalidOperationException("Only a live model's weights can be replaced.");
        }
        if (network.InputCount != slot.InputCount || network.OutputCount != slot.OutputCount)
        {
            throw new ArgumentException("The network's inputs and outputs differ from the model's.");
        }
        CompletePendingLocked();
        WaitTraining(slot);
        if (slot.Cpu is { } l)
        {
            l.Reset(network);
        }
        else
        {
            if (!_gpu!.FitsReplacement(slot.GpuNetwork!, network, slot.GpuOptions!.BatchSize))
            {
                throw new InvalidOperationException("That network does not fit this model's place on the GPU (too wide for one block, or over the memory budget).");
            }
            _gpu.Define(slot.GpuIndex, network, -1);
            slot.GpuNetwork = network.Clone();
            slot.GpuBook!.ResetOptimizer();
        }
        return 0;
    });

    /// <summary>Reads a GPU slot's Adam moments (tests).</summary>
    internal (float[] M, float[] V) ReadMoments(MicroSlot slot) => WithGate(() =>
    {
        CompletePendingLocked();
        var m = new float[slot.GpuNetwork!.ParameterCount];
        var v = new float[m.Length];
        _gpu!.ReadMoments(slot.GpuIndex, m, v);
        return (m, v);
    });

    /// <summary>Waits until all training queued so far has finished (and its losses are recorded).</summary>
    public void Quiesce() => WithGate(() =>
    {
        CompletePendingLocked();
        foreach (var s in Slots)
        {
            WaitTraining(s);
        }
        return 0;
    });

    /// <summary>
    /// Runs one tick: checks it whole, ingests its observations, writes every prediction into the caller's
    /// buffers, and starts training (see the class). Returns when the predictions are written. Throws
    /// <see cref="ArgumentException"/> for a tick that cannot run (nothing changed then), and
    /// <see cref="InvalidOperationException"/> for a model removed from the engine.
    /// </summary>
    public void Run(MicroTick tick)
    {
        ArgumentNullException.ThrowIfNull(tick);
        ObjectDisposedException.ThrowIf(_disposed, this);
        _gate.Wait();
        try
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            CompletePendingLocked();
            var budget = new MicroTickBudget(this);
            if (!budget.TryAdd(tick, out string? why))
            {
                throw new ArgumentException(why);
            }
            long stamp = ++_tickStamp;

            // which live models train after this tick: those it observed for, those it names, or all
            foreach (var ob in tick.Observes)
            {
                ob.Slot.TrainStamp = stamp;
            }
            foreach (var s in tick.Trains)
            {
                s.TrainStamp = stamp;
            }
            foreach (var p in tick.Predicts)
            {
                Seen(p.Slot, stamp);
            }
            foreach (var ob in tick.Observes)
            {
                Seen(ob.Slot, stamp);
            }
            foreach (var s in tick.Trains)
            {
                Seen(s, stamp);
            }
            // a CPU model's training from an earlier tick finishes before this tick uses it
            foreach (var p in tick.Predicts)
            {
                WaitTraining(p.Slot);
            }
            foreach (var ob in tick.Observes)
            {
                WaitTraining(ob.Slot);
            }

            // GPU: pack and launch first, so the CPU work below overlaps the device's
            bool gpuLaunched = _gpu is not null && PackGpu(tick, stamp);
            try
            {
                // CPU
                foreach (var ob in tick.Observes)
                {
                    if (ob.Slot.Cpu is { } l)
                    {
                        ObserveCpu(l, ob);
                    }
                }
                foreach (var p in tick.Predicts)
                {
                    var s = p.Slot;
                    if (s.Device != MicroDevice.Cpu)
                    {
                        continue;
                    }
                    PredictCpu(s, p);
                    Interlocked.Add(ref s.PredictionCount, p.Rows);
                }

                if (gpuLaunched)
                {
                    foreach (var (slot, at, dest, count) in _gpuReads)
                    {
                        _gpu!.Outputs(at, count).CopyTo(dest.Span);
                        Interlocked.Add(ref slot.PredictionCount, count / slot.OutputCount);
                    }
                }
            }
            finally
            {
                // a launched tick's half is the device's until its training is done: whatever failed on the CPU side,
                // the next tick packs into the other half (and the training completes at the next tick, as usual)
                if (gpuLaunched)
                {
                    _gpu!.EndTick();
                }
            }

            // CPU training, after the predictions: each model on its own, off this thread
            _cpuTrain.Clear();
            lock (_slotsLock)
            {
                foreach (var s in _slots)
                {
                    if (s.Cpu is { } l && (s.TrainStamp == stamp || tick.TrainAll) && l.Options.StepsPerTick > 0 && l.Book.Count > 0)
                    {
                        WaitTraining(s);
                        _cpuTrain.Add(s);
                    }
                }
            }
            foreach (var s in _cpuTrain)
            {
                if (_o.SynchronousTraining)
                {
                    TrainCpu(s);
                }
                else
                {
                    var slot = s;
                    slot.Training = Task.Factory.StartNew(() => TrainCpu(slot), CancellationToken.None, TaskCreationOptions.DenyChildAttach, TaskScheduler.Default);
                }
            }
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>One model's training after a tick. A failure is recorded on the slot, never thrown: the slot keeps serving.</summary>
    private static void TrainCpu(MicroSlot s)
    {
        try
        {
            s.Cpu!.Train(s.Cpu.Options.StepsPerTick);
        }
        catch (Exception e)
        {
            s.LastError = $"training failed: {e.Message}";
        }
    }

    private static void Seen(MicroSlot s, long stamp)
    {
        if (s.SeenStamp != stamp)
        {
            s.SeenStamp = stamp;
            Interlocked.Increment(ref s.TickCount);
        }
    }

    private static void WaitTraining(MicroSlot s)
    {
        if (s.Training is { } t)
        {
            t.Wait();   // never faults (TrainCpu catches)
            s.Training = null;
        }
    }

    internal static void Check(MicroSlot s)
    {
        if (s.Removed)
        {
            throw new InvalidOperationException("The model was removed from the engine.");
        }
    }

    private void ObserveCpu(OnlineLearner l, MicroTick.ObserveItem ob)
    {
        int I = ob.Slot.InputCount, O = ob.Slot.OutputCount;
        var x = ob.Features.Span;
        var t = ob.Targets.Span;
        var w = ob.Weights.Span;
        for (int r = 0; r < ob.Rows; r++)
        {
            var xr = x.Slice(r * I, I);
            var tr = t.Slice(r * O, O);
            if (ob.Rewards)
            {
                l.ObserveReward(xr, tr, w[r]);
            }
            else
            {
                l.Observe(xr, tr, w.IsEmpty ? 1f : w[r]);
            }
        }
    }

    private static void PredictCpu(MicroSlot s, MicroTick.PredictItem p)
    {
        int I = s.InputCount, O = s.OutputCount;
        var x = p.Features.Span;
        var y = p.Outputs.Span;
        if (s.Cpu is { } l)
        {
            l.Network.ForwardBatch(x, p.Rows, y);
            return;
        }
        if (s.Frozen is AdaptiveMlp m)
        {
            m.NetworkUnsafe.ForwardBatch(x, p.Rows, y);
            return;
        }
        for (int r = 0; r < p.Rows; r++)
        {
            s.Frozen!.PredictInto(x.Slice(r * I, I), y.Slice(r * O, O));
        }
    }

    // ── GPU ─────────────────────────────────────────────────────────────────────────────────────

    /// <summary>
    /// Packs and launches the tick's GPU work. Transactional: the learners' bookkeeping it advances (ring
    /// slots, reward statistics) is put back if anything fails before the launch has run, and the training
    /// it plans is recorded only once the launch succeeded.
    /// </summary>
    private bool PackGpu(MicroTick tick, long stamp)
    {
        var gpu = _gpu!;
        _gpuReads.Clear();
        _marks.Clear();
        _pending.Clear();
        gpu.BeginTick();
        try
        {
            foreach (var ob in tick.Observes)
            {
                var s = ob.Slot;
                if (s.Device != MicroDevice.Gpu)
                {
                    continue;
                }
                var book = s.GpuBook!;
                if (!_marks.Exists(m => m.Slot == s))
                {
                    _marks.Add((s, book.Save()));
                }
                int rows = ob.Rows;
                if (_wScratch.Length < rows)
                {
                    _wScratch = new float[Math.Max(rows, _wScratch.Length * 2)];
                }
                var w = _wScratch.AsSpan(0, rows);
                var ring = new int[rows];
                var src = ob.Weights.Span;
                for (int r = 0; r < rows; r++)
                {
                    // the CPU learner's order exactly: the reward weight, then the slot
                    w[r] = ob.Rewards ? book.RewardWeight(src[r]) : src.IsEmpty ? 1f : src[r];
                    ring[r] = book.NextSlot();
                }
                gpu.AddObserve(s.GpuIndex, s.GpuNetwork!, ob.Features.Span, ob.Targets.Span, w, ring);
            }
            foreach (var p in tick.Predicts)
            {
                var s = p.Slot;
                if (s.Device != MicroDevice.Gpu)
                {
                    continue;
                }
                long at = gpu.AddPredict(s.GpuIndex, s.GpuNetwork!, p.Features.Span, p.Rows);
                _gpuReads.Add((s, at, p.Outputs, p.Rows * s.OutputCount));
            }
            lock (_slotsLock)
            {
                foreach (var s in _slots)
                {
                    if (s.Device != MicroDevice.Gpu || !s.IsLive || !(s.TrainStamp == stamp || tick.TrainAll))
                    {
                        continue;
                    }
                    var plans = s.GpuBook!.PlanTick(s.GpuOptions!.StepsPerTick);
                    if (plans.Length > 0)
                    {
                        _pending.Add((s, plans, (int)gpu.AddTrain(s.GpuIndex, s.GpuNetwork!, s.GpuOptions, plans)));
                    }
                }
            }
            if (!gpu.HasWork)
            {
                return false;
            }
            gpu.Launch();
        }
        catch (Exception e)
        {
            if (gpu.Launched)
            {
                // the device took the tick and its wait failed: what it observed is in its replay rings, so the books
                // keep it (no rollback); its training completes at the next tick as any launched tick's does, and the
                // half flips, exactly as after a tick that worked. Its predictions are lost (the tick fails).
                foreach (var (s, plans, lossOffset) in _pending)
                {
                    s.PendingPlans = plans;
                    s.PendingLossOffset = lossOffset;
                }
                _gpuPending = _pending.Count > 0;
                gpu.EndTick();
                foreach (var (s, _) in _marks)
                {
                    s.LastError = $"a GPU tick failed after launch: {e.Message}";
                }
            }
            else
            {
                foreach (var (s, mark) in _marks)
                {
                    s.GpuBook!.Rollback(mark);
                }
            }
            _gpuReads.Clear();
            _pending.Clear();
            throw;
        }
        foreach (var (s, plans, lossOffset) in _pending)
        {
            s.PendingPlans = plans;
            s.PendingLossOffset = lossOffset;
        }
        _gpuPending = _pending.Count > 0;
        return true;
    }

    /// <summary>
    /// Finishes the previous tick's GPU training: waits for it, records its losses, and grows any model
    /// the rule says should grow (the same decisions, at the same point, as the CPU learner).
    /// </summary>
    private void CompletePendingLocked()
    {
        if (!_gpuPending)
        {
            return;
        }
        _gpuPending = false;
        MicroSlot[] slots;
        lock (_slotsLock)
        {
            slots = _slots.ToArray();
        }
        try
        {
            _gpu!.Sync();
        }
        catch (Exception e)
        {
            // the training was launched and its steps were taken on the device (an error there is reported here, late):
            // the books count them as taken, with no losses, so the host's step and Adam counts stay the device's; no
            // growth is decided on them. The pending plans are cleared, so nothing completes them twice.
            foreach (var s in slots)
            {
                if (s.PendingPlans is { } plans)
                {
                    s.PendingPlans = null;
                    var nan = new float[plans.Length];
                    Array.Fill(nan, float.NaN);
                    s.GpuBook!.Complete(plans, nan, s.OutputCount);
                    s.LastError = $"GPU training failed: {e.Message}";
                }
            }
            throw;
        }
        foreach (var s in slots)
        {
            if (s.PendingPlans is not { } plans)
            {
                continue;
            }
            s.PendingPlans = null;
            var losses = _gpu.PreviousOutputs(s.PendingLossOffset, plans.Length).ToArray();
            var book = s.GpuBook!;
            if (book.Complete(plans, losses, s.OutputCount) && book.MayGrow(s.GpuNetwork!.HiddenLayerCount))
            {
                var g = s.GpuOptions!.Growth ?? new GrowthOptions();
                var live = s.GpuNetwork.Clone();
                _gpu.Read(s.GpuIndex, live);
                var grown = live.WithHiddenLayer(g.NeuronsPerNewLayer, g.Mode, book.GrowthSeed);
                if (!_gpu.FitsReplacement(s.GpuNetwork, grown, s.GpuOptions.BatchSize))
                {
                    s.LastError = "the network cannot grow further on the GPU (too wide for one block, or over the memory budget)";
                    continue;
                }
                try
                {
                    _gpu.Define(s.GpuIndex, grown, -1);
                    s.GpuNetwork = grown;
                    book.Grew();
                }
                catch (InvalidOperationException e)
                {
                    // the slot keeps its network (a failed define changes nothing)
                    s.LastError = $"growing failed: {e.Message}";
                }
            }
        }
    }

    private T WithGate<T>(Func<T> f)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _gate.Wait();
        try
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return f();
        }
        finally
        {
            _gate.Release();
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _gate.Wait();
        try
        {
            if (_disposed)
            {
                return;
            }
            foreach (var s in Slots)
            {
                WaitTraining(s);
            }
            _disposed = true;
            _gpu?.Dispose();
        }
        finally
        {
            _gate.Release();
        }
    }
}

/// <summary>
/// The room one engine tick has, filled by the work of one or more callers: every model must still be in
/// the engine, a live model may observe at most its replay ring's rows in one tick (a ring slot written
/// twice in one tick would make the GPU and the CPU keep different rows), and the GPU work must fit the
/// staging and output areas. <see cref="TryAdd"/> adds a caller's work only if all of it fits, so a host
/// can put together the largest tick that runs and leave the rest for the next.
/// </summary>
public sealed class MicroTickBudget
{
    private readonly MicroModelEngine _engine;
    private readonly MicroGpuPool? _gpu;
    private readonly Dictionary<MicroSlot, int> _ringRows = [];
    private readonly HashSet<MicroSlot> _trained = [];
    private readonly List<int> _predictRows = [];
    private bool _trainAll;
    private long _data;          // staged data bytes
    private long _outFloats;     // output floats
    private long _observes, _trainSteps, _tiles;
    private int _maxWidth = 1, _maxLayerParams, _tileRows = -1;

    internal MicroTickBudget(MicroModelEngine engine)
    {
        _engine = engine;
        _gpu = engine.Gpu;
    }

    /// <summary>Adds <paramref name="tick"/>'s work when all of it fits with what is already here; otherwise changes nothing.</summary>
    /// <exception cref="InvalidOperationException">A model of the tick was removed from the engine.</exception>
    public bool TryAdd(MicroTick tick, out string? why)
    {
        why = null;
        foreach (var p in tick.Predicts)
        {
            MicroModelEngine.Check(p.Slot);
        }
        foreach (var ob in tick.Observes)
        {
            MicroModelEngine.Check(ob.Slot);
        }
        foreach (var s in tick.Trains)
        {
            MicroModelEngine.Check(s);
        }

        // the replay rings
        var ring = new Dictionary<MicroSlot, int>();
        foreach (var ob in tick.Observes)
        {
            ring[ob.Slot] = ring.GetValueOrDefault(ob.Slot) + ob.Rows;
        }
        foreach (var (s, rows) in ring)
        {
            int cap = s.Book!.Capacity;
            if (_ringRows.GetValueOrDefault(s) + rows > cap)
            {
                why = $"one tick observes at most {cap} rows for a model (its replay capacity): send fewer rows per tick";
                return false;
            }
        }

        // the GPU's areas
        long data = _data, outFloats = _outFloats, observes = _observes, steps = _trainSteps;
        int maxWidth = _maxWidth, maxLayerParams = _maxLayerParams;
        var trained = new List<MicroSlot>();
        if (_gpu is not null)
        {
            foreach (var ob in tick.Observes)
            {
                if (ob.Slot.Device == MicroDevice.Gpu)
                {
                    data += 4L * ob.Rows * (ob.Slot.InputCount + ob.Slot.OutputCount + 2) + 4;
                    observes++;
                    trained.Add(ob.Slot);
                }
            }
            foreach (var s in tick.Trains)
            {
                if (s.Device == MicroDevice.Gpu)
                {
                    trained.Add(s);
                }
            }
            if (tick.TrainAll && !_trainAll)
            {
                foreach (var s in _engine.Slots)
                {
                    if (s.Device == MicroDevice.Gpu && s.IsLive)
                    {
                        trained.Add(s);
                    }
                }
            }
            foreach (var s in trained.Distinct())
            {
                if (!_trained.Contains(s))
                {
                    steps += s.GpuOptions!.StepsPerTick;
                }
            }
            foreach (var p in tick.Predicts)
            {
                if (p.Slot.Device == MicroDevice.Gpu)
                {
                    var shape = p.Slot.GpuNetwork!;
                    data += 4L * p.Rows * p.Slot.InputCount + 4;
                    outFloats += (long)p.Rows * p.Slot.OutputCount;
                    maxWidth = Math.Max(maxWidth, shape.MaxWidth);
                    maxLayerParams = Math.Max(maxLayerParams, MicroGpuPool.MaxLayerParams(shape));
                }
            }
            int tileRows = _gpu.TileRows(maxWidth, maxLayerParams);
            long tiles = 0;
            if (tileRows == _tileRows)
            {
                tiles = _tiles;
            }
            else
            {
                foreach (int rows in _predictRows)
                {
                    tiles += (rows + tileRows - 1) / tileRows;
                }
            }
            foreach (var p in tick.Predicts)
            {
                if (p.Slot.Device == MicroDevice.Gpu)
                {
                    tiles += (p.Rows + tileRows - 1) / tileRows;
                }
            }
            long trains = _trained.Count + trained.Distinct().Count(s => !_trained.Contains(s));
            long records = tiles * MicroGpuPool.TileBytes + observes * MicroGpuPool.ObserveBytes +
                           trains * (MicroGpuPool.TrainBytes + 8) + steps * MicroGpuPool.StepBytes + 64;
            if (data > _gpu.StagingDataBytes || data + records > _gpu.StagingBytes)
            {
                why = $"this tick does not fit the GPU staging area ({_gpu.StagingBytes >> 20} MB a tick): send fewer rows per tick";
                return false;
            }
            if (4 * (outFloats + steps) > _gpu.OutputBytes)
            {
                why = $"this tick's outputs do not fit the GPU output area ({_gpu.OutputBytes >> 20} MB a tick): ask for fewer rows per tick";
                return false;
            }
            // fits: commit the GPU side
            _data = data;
            _outFloats = outFloats;
            _observes = observes;
            _trainSteps = steps;
            _maxWidth = maxWidth;
            _maxLayerParams = maxLayerParams;
            _tileRows = tileRows;
            _tiles = tiles;
            foreach (var p in tick.Predicts)
            {
                if (p.Slot.Device == MicroDevice.Gpu)
                {
                    _predictRows.Add(p.Rows);
                }
            }
            foreach (var s in trained)
            {
                _trained.Add(s);
            }
        }
        foreach (var (s, rows) in ring)
        {
            _ringRows[s] = _ringRows.GetValueOrDefault(s) + rows;
        }
        _trainAll |= tick.TrainAll;
        return true;
    }
}

/// <summary>A live model's weights and counters read at one tick boundary.</summary>
public readonly record struct MicroSlotState(MlpNetwork Network, long Observed, long Steps, double ErrorEma, int Growths);
