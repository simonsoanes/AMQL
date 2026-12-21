using System.Runtime.CompilerServices;
using Amql.MicroModel.Learning;
using Amql.MicroModel.Runtimes;
using static Amql.MicroModel.Gpu.MicroGpuNative;

namespace Amql.MicroModel.Gpu;

/// <summary>
/// The managed side of the native pool: device slots, and the packing of one tick's jobs into the
/// mapped staging area (see amql_micro.cu). Not thread-safe; the engine serialises ticks.
/// </summary>
internal sealed unsafe class MicroGpuPool : IDisposable
{
    private nint _pool;
    private readonly byte*[] _staging = new byte*[2];
    private readonly float*[] _out = new float*[2];
    private readonly long _stagingBytes;
    private readonly long _outBytes;
    private readonly Stack<int> _free = new();
    private int _half;

    // the tick being packed
    private long _cursor;               // bytes used in the staging half (data)
    private long _outCursor;            // floats used in the output half
    private readonly List<PredictJob> _predicts = [];
    private readonly List<Observe> _observes = [];
    private readonly List<Train> _trains = [];
    private readonly List<Step[]> _plans = [];
    private int _maxPredictWidth;
    private int _maxLayerParams;
    private int _trainSmem;

    public MicroGpuPool(int maxModels, long stagingBytes, long outBytes, long memoryBudget)
    {
        _pool = amqm_create(maxModels, stagingBytes, outBytes);
        if (_pool == 0)
        {
            throw new InvalidOperationException("The micromodel GPU pool could not be created (no device, or out of pinned memory).");
        }
        for (int h = 0; h < 2; h++)
        {
            _staging[h] = (byte*)amqm_staging(_pool, h);
            _out[h] = (float*)amqm_output(_pool, h);
        }
        _stagingBytes = stagingBytes;
        _outBytes = outBytes;
        MemoryBudget = memoryBudget;
        SharedMemoryPerBlock = amqm_smem_optin(_pool);
        for (int i = maxModels - 1; i >= 0; i--)
        {
            _free.Push(i);
        }
    }

    public int SharedMemoryPerBlock { get; }
    public long MemoryBudget { get; }
    public long DeviceBytes => amqm_device_bytes(_pool);
    public long StagingBytes => _stagingBytes;
    public long OutputBytes => _outBytes;

    /// <summary>Data bytes a tick may stage (the rest of the half holds its job records).</summary>
    public long StagingDataBytes => _stagingBytes - 64 * 1024;

    internal static int TileBytes => sizeof(Tile);
    internal static int ObserveBytes => sizeof(Observe);
    internal static int TrainBytes => sizeof(Train);
    internal static int StepBytes => sizeof(Step);

    /// <summary>Tests: when set and returning true, the next launch fails before anything reaches the device.</summary>
    internal Func<bool>? LaunchFault { get; set; }

    /// <summary>Tests: when set and returning true, the wait after the launch fails (the device has the tick).</summary>
    internal Func<bool>? WaitFault { get; set; }

    /// <summary>Tests: when set and returning true, the next <see cref="Sync"/> fails (an asynchronous failure).</summary>
    internal Func<bool>? SyncFault { get; set; }

    /// <summary>Whether the tick being packed reached the device (its launch was accepted): from then on what it
    /// observes is in the device's replay rings, whatever fails after.</summary>
    public bool Launched { get; private set; }

    /// <summary>The prediction tile height a tick uses, from its widest model and widest layer (as <see cref="Launch"/> cuts them).</summary>
    public int TileRows(int maxWidth, int maxLayerParams)
    {
        int stage = 4 * maxLayerParams + 8 * maxWidth <= SharedMemoryPerBlock ? maxLayerParams : 0;
        return Math.Clamp((SharedMemoryPerBlock - 4 * stage) / (8 * maxWidth), 1, 64);
    }

    /// <summary>The widest layer's parameters ((in + 1) × out) of a network.</summary>
    public static int MaxLayerParams(MlpNetwork net)
    {
        int max = 0;
        for (int q = 0; q < net.Layers; q++)
        {
            max = Math.Max(max, (net.Widths[q] + 1) * net.Widths[q + 1]);
        }
        return max;
    }

    /// <summary>Whether a slot holding <paramref name="current"/> can take <paramref name="next"/> instead (a growth or a
    /// rollback, keeping its ring): one row of each kernel fits, and the extra bytes the budget.</summary>
    public bool FitsReplacement(MlpNetwork current, MlpNetwork next, int batch) =>
        8 * next.MaxWidth <= SharedMemoryPerBlock && TrainChunk(next, batch) >= 1 &&
        DeviceBytes + 16L * (next.ParameterCount - current.ParameterCount) <= MemoryBudget;

    /// <summary>Rows of one training chunk for a network, or 0 when even one row does not fit in shared memory.</summary>
    public int TrainChunk(MlpNetwork net, int batch)
    {
        // prefer a chunk that leaves room for the parameters in shared memory, if it is not much smaller
        int staged = (SharedMemoryPerBlock - 64 - 4 * net.ParameterCount) / (8 * net.SumWidths + 8);
        if (staged >= Math.Min(batch, 16))
        {
            return Math.Min(batch, staged);
        }
        return Math.Min(batch, (SharedMemoryPerBlock - 64) / (8 * net.SumWidths + 8));
    }

    /// <summary>Whether a network can run here: one prediction row and one training row fit in shared memory, and the bytes in the budget.</summary>
    public bool Fits(MlpNetwork net, int replayCapacity, int batch)
    {
        long bytes = 16L * net.ParameterCount + 4L * replayCapacity * (net.InputCount + net.OutputCount + 1);
        return 8 * net.MaxWidth <= SharedMemoryPerBlock && TrainChunk(net, batch) >= 1 && DeviceBytes + bytes <= MemoryBudget;
    }

    public int Allocate() => _free.Count > 0 ? _free.Pop() : throw new InvalidOperationException("The micromodel GPU pool is full.");

    /// <summary>Puts a network into a slot. replayCapacity: &gt; 0 a new empty ring, 0 none (frozen), −1 keep the slot's ring.</summary>
    public void Define(int slot, MlpNetwork net, int replayCapacity)
    {
        var widths = net.Widths.ToArray();
        var acts = net.Activations.Select(a => (int)a).ToArray();
        fixed (int* w = widths)
        fixed (int* a = acts)
        fixed (float* p = net.ParameterArray)
        {
            Check(amqm_define(_pool, slot, net.Layers, w, a, p, replayCapacity), "define");
        }
    }

    /// <summary>Returns a slot whose define failed (it holds nothing on the device: a failed define changes nothing).</summary>
    public void Release(int slot) => _free.Push(slot);

    public void Free(int slot)
    {
        Check(amqm_free(_pool, slot), "free");
        _free.Push(slot);
    }

    /// <summary>The slot's current parameters, written into <paramref name="net"/> (waits for queued work).</summary>
    public void Read(int slot, MlpNetwork net)
    {
        fixed (float* p = net.ParameterArray)
        {
            Check(amqm_read(_pool, slot, p), "read");
        }
    }

    public void ReadMoments(int slot, float[] m, float[] v)
    {
        fixed (float* pm = m)
        fixed (float* pv = v)
        {
            Check(amqm_read_moments(_pool, slot, pm, pv), "read moments");
        }
    }

    public void Sync()
    {
        if (SyncFault?.Invoke() == true)
        {
            throw new InvalidOperationException("injected GPU sync failure (tests)");
        }
        Check(amqm_sync(_pool), "sync");
    }

    // ── packing a tick ──────────────────────────────────────────────────────────────────────────

    public void BeginTick()
    {
        Launched = false;
        _cursor = 0;
        _outCursor = 0;
        _predicts.Clear();
        _observes.Clear();
        _trains.Clear();
        _plans.Clear();
        _maxPredictWidth = 1;
        _maxLayerParams = 0;
        _trainSmem = 0;
    }

    private long TakeFloats(long count)
    {
        long at = (_cursor + 3) / 4;
        _cursor = (at + count) * 4;
        if (_cursor > StagingDataBytes)
        {
            throw new InvalidOperationException($"This tick does not fit the GPU staging area ({_stagingBytes >> 20} MB): send fewer rows per tick.");
        }
        return at;
    }

    private float* Floats(long at) => (float*)_staging[_half] + at;

    /// <summary>Queues a prediction of <paramref name="rows"/> rows; returns where its outputs will be (a float index in the output area).</summary>
    public long AddPredict(int slot, MlpNetwork shape, ReadOnlySpan<float> x, int rows)
    {
        int I = shape.InputCount, O = shape.OutputCount;
        long xOff = TakeFloats((long)rows * I);
        x[..(rows * I)].CopyTo(new Span<float>(Floats(xOff), rows * I));
        long yOff = _outCursor;
        _outCursor += (long)rows * O;
        if (_outCursor * 4 > _outBytes)
        {
            throw new InvalidOperationException($"This tick's outputs do not fit the GPU output area ({_outBytes >> 20} MB): send fewer rows per tick.");
        }
        _maxPredictWidth = Math.Max(_maxPredictWidth, shape.MaxWidth);
        _maxLayerParams = Math.Max(_maxLayerParams, MaxLayerParams(shape));
        // tiles are cut when the tick is launched, once the widest model is known
        _predicts.Add(new PredictJob(slot, rows, xOff, yOff, I, O));
        return yOff;
    }

    /// <summary>Queues observations into the slot's replay ring at the given ring slots.</summary>
    public void AddObserve(int slot, MlpNetwork shape, ReadOnlySpan<float> x, ReadOnlySpan<float> t, ReadOnlySpan<float> w, ReadOnlySpan<int> ringSlots)
    {
        int rows = ringSlots.Length, I = shape.InputCount, O = shape.OutputCount;
        long xOff = TakeFloats((long)rows * I);
        x[..(rows * I)].CopyTo(new Span<float>(Floats(xOff), rows * I));
        long tOff = TakeFloats((long)rows * O);
        t[..(rows * O)].CopyTo(new Span<float>(Floats(tOff), rows * O));
        long wOff = TakeFloats(rows);
        w[..rows].CopyTo(new Span<float>(Floats(wOff), rows));
        long sOff = TakeFloats(rows);
        ringSlots.CopyTo(new Span<int>((int*)Floats(sOff), rows));
        _observes.Add(new Observe { Model = slot, Rows = rows, XOff = xOff, TOff = tOff, WOff = wOff, SlotsOff = sOff });
    }

    /// <summary>Queues a slot's planned training steps; returns where their losses will be (a float index in the output area).</summary>
    public long AddTrain(int slot, MlpNetwork shape, LearnerOptions o, ReadOnlySpan<TrainStepPlan> plans)
    {
        int chunk = TrainChunk(shape, o.BatchSize);
        if (chunk < 1)
        {
            throw new InvalidOperationException("The network is too wide to train in one GPU block.");
        }
        var steps = new Step[plans.Length];
        for (int s = 0; s < plans.Length; s++)
        {
            var p = plans[s];
            steps[s] = new Step
            {
                Index = p.Step, Rows = p.Rows, Count = p.Count, Update = p.Update ? 1 : 0, SgdRate = p.SgdRate,
                Beta1 = p.Adam.Beta1, OneMinusBeta1 = p.Adam.OneMinusBeta1, Beta2 = p.Adam.Beta2, OneMinusBeta2 = p.Adam.OneMinusBeta2,
                Epsilon = p.Adam.Epsilon, StepSize = p.Adam.Step, InvSqrtBc2 = p.Adam.InvSqrtBc2,
            };
        }
        long lossOff = _outCursor;
        _outCursor += plans.Length;
        _plans.Add(steps);
        _trains.Add(new Train { Model = slot, Steps = plans.Length, Seed = o.Seed, Optimizer = (int)o.Optimizer, Chunk = chunk, LossOff = lossOff });
        int bytes = 4 * (2 * chunk * shape.SumWidths + 2 * chunk);
        if (bytes + 4 * shape.ParameterCount <= SharedMemoryPerBlock)
        {
            bytes += 4 * shape.ParameterCount;   // the kernel keeps the parameters in shared memory
        }
        _trainSmem = Math.Max(_trainSmem, bytes);
        return lossOff;
    }

    public bool HasWork => _predicts.Count + _observes.Count + _trains.Count > 0;

    private readonly record struct PredictJob(int Model, int Rows, long XOff, long YOff, int I, int O);

    /// <summary>Launches the tick and waits for its predictions. Training continues on the device.</summary>
    public void Launch()
    {
        if (LaunchFault?.Invoke() == true)
        {
            throw new InvalidOperationException("injected GPU launch failure (tests)");
        }
        // the widest layer's parameters are staged in shared memory when that leaves room for a tile of rows
        int stage = 4 * _maxLayerParams + 8 * _maxPredictWidth <= SharedMemoryPerBlock ? _maxLayerParams : 0;
        int tileRows = TileRows(_maxPredictWidth, _maxLayerParams);
        // cut predictions into tiles of at most tileRows rows
        var tiles = new List<Tile>(_predicts.Count);
        foreach (var t in _predicts)
        {
            for (int r0 = 0; r0 < t.Rows; r0 += tileRows)
            {
                int rows = Math.Min(tileRows, t.Rows - r0);
                tiles.Add(new Tile { Model = t.Model, Rows = rows, XOff = t.XOff + (long)r0 * t.I, YOff = t.YOff + (long)r0 * t.O });
            }
        }
        long tilesOff = Records(tiles);
        long obsOff = Records(_observes);
        for (int i = 0; i < _trains.Count; i++)
        {
            long plansOff = Records(_plans[i]);
            var t = _trains[i];
            t.PlansOff = plansOff;
            _trains[i] = t;
        }
        long trainOff = Records(_trains);
        Check(amqm_tick(_pool, _half, tiles.Count, tileRows, _maxPredictWidth, stage, tilesOff, _observes.Count, obsOff, _trains.Count, trainOff, _trainSmem), "tick");
        Launched = true;
        if (WaitFault?.Invoke() == true)
        {
            throw new InvalidOperationException("injected GPU wait failure (tests)");
        }
        Check(amqm_wait(_pool), "wait");
    }

    /// <summary>The output area of the tick just launched.</summary>
    public ReadOnlySpan<float> Outputs(long at, int count) => new(_out[_half] + at, count);

    /// <summary>The output area of the previous tick (its training losses), valid once its training is done.</summary>
    public ReadOnlySpan<float> PreviousOutputs(long at, int count) => new(_out[_half ^ 1] + at, count);

    /// <summary>Switches staging halves: the next tick packs into the other one.</summary>
    public void EndTick() => _half ^= 1;

    private long Records<T>(IReadOnlyList<T> items) where T : unmanaged
    {
        long at = (_cursor + 7) & ~7L;
        long bytes = (long)items.Count * sizeof(T);
        _cursor = at + bytes;
        if (_cursor > _stagingBytes)
        {
            throw new InvalidOperationException("This tick does not fit the GPU staging area: send fewer rows per tick.");
        }
        var dst = new Span<T>(_staging[_half] + at, items.Count);
        for (int i = 0; i < items.Count; i++)
        {
            dst[i] = items[i];
        }
        return at;
    }

    public void Dispose()
    {
        if (_pool != 0)
        {
            amqm_destroy(_pool);
            _pool = 0;
        }
    }
}
