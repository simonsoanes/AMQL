using Amql.MicroModel.Learning;
using Amql.MicroModel.Runtimes;

namespace Amql.MicroModel.Engine;

/// <summary>Where a model runs. Numeric values are on the control plane.</summary>
public enum MicroDevice : byte
{
    /// <summary>The GPU when this host has one (and the model fits), else the CPU.</summary>
    Auto = 0,
    Cpu = 1,
    Gpu = 2,
}

/// <summary>
/// One model in a <see cref="MicroModelEngine"/>: a live (learning) network, or a frozen version
/// (an immutable <see cref="IMicroModelVector"/>, e.g. a pinned or promoted version).
/// </summary>
public sealed class MicroSlot
{
    internal MicroSlot(int id, bool live, MicroDevice device, int inputs, int outputs)
    {
        Id = id;
        IsLive = live;
        Device = device;
        InputCount = inputs;
        OutputCount = outputs;
    }

    public int Id { get; }
    public bool IsLive { get; }

    /// <summary>Where it runs (never Auto).</summary>
    public MicroDevice Device { get; }

    public int InputCount { get; }
    public int OutputCount { get; }

    /// <summary>The learner's bookkeeping (live slots); null for a frozen one.</summary>
    public LearnerBook? Book => Cpu?.Book ?? GpuBook;

    /// <summary>Rows predicted and observed since the slot was added.</summary>
    public long Predictions => Interlocked.Read(ref PredictionCount);
    public long Observations => Book?.Observed ?? 0;

    /// <summary>The current architecture (hidden layers change as it grows).</summary>
    public IReadOnlyList<int> Widths => (Cpu?.Network ?? GpuNetwork ?? (Frozen as AdaptiveMlp)?.NetworkUnsafe)?.Widths ?? [InputCount, OutputCount];

    /// <summary>The last training failure, if any (the slot keeps serving).</summary>
    public string? LastError { get; internal set; }

    public bool Removed { get; internal set; }

    // CPU
    internal OnlineLearner? Cpu;
    internal IMicroModelVector? Frozen;

    // GPU
    internal LearnerBook? GpuBook;
    internal LearnerOptions? GpuOptions;
    internal MlpNetwork? GpuNetwork;   // host mirror of the architecture (its weights are stale; the device holds the live ones)
    internal int GpuIndex = -1;
    internal TrainStepPlan[]? PendingPlans;
    internal int PendingLossOffset;

    internal long PredictionCount;

    /// <summary>Engine ticks that used it (predicted, observed or trained).</summary>
    public long Ticks => Interlocked.Read(ref TickCount);
    internal long TickCount;
    internal long SeenStamp;

    /// <summary>The tick that last chose it for training (the engine's tick counter).</summary>
    internal long TrainStamp;

    /// <summary>Its CPU training in flight (after a tick); a tick that uses the slot waits for it, others do not.</summary>
    internal Task? Training;
}
