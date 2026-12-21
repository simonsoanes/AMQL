namespace Amql.Train;

/// <summary>
/// How a streamed run (<see cref="ParameterStream"/>) places its weights, gradients and optimiser state: a byte budget
/// for each tier below the container (the device, host RAM, the disk store) and whether a unit's optimiser step is
/// fused into its backward pass. docs/training.md, "Streaming".
/// </summary>
public sealed class StreamOptions
{
    /// <summary>A node's device budget when none is given: half of --gpu-memory when that is set, 8 GiB on a GPU, a
    /// quarter of the free RAM (at least 1 GiB) on the CPU.</summary>
    public static long DefaultDeviceBytes(IBackend backend) =>
        Amql.Inference.ComputeBudget.GpuMemoryBytes is > 0 and long cap ? cap / 2
        : backend.Kind == DeviceKind.Cuda ? 8L << 30
        : Math.Max(1L << 30, FreeRam() / 4);

    /// <summary>A node's host budget when none is given: a third of the free RAM, from 1 to 64 GiB.</summary>
    public static long DefaultHostBytes() => Math.Clamp(FreeRam() / 3, 1L << 30, 64L << 30);

    private static long FreeRam()
    {
        var memory = GC.GetGCMemoryInfo();
        return Math.Max(1L << 30, memory.TotalAvailableMemoryBytes - memory.MemoryLoadBytes);
    }

    /// <summary>Bytes of weights, gradients and optimiser state the device may hold at once (activations are extra).</summary>
    public long DeviceBytes { get; set; } = 8L << 30;

    /// <summary>Bytes of copies host RAM may hold (pinned when the device is a GPU).</summary>
    public long HostBytes { get; set; } = 16L << 30;

    /// <summary>The directory of the disk store (the run's canonical copy of every unit it has changed).</summary>
    public string? DiskDirectory { get; set; }

    /// <summary>Bytes the disk store may hold.</summary>
    public long DiskBytes { get; set; } = 256L << 30;

    /// <summary>
    /// Fuse each unit's optimiser step into the backward pass of the step's last micro-batch: one pass over the units
    /// instead of two. Exact only without the global-norm clip (the norm is not known until every gradient is), so it
    /// is taken only when <see cref="TrainOptions.ClipNorm"/> is 0; otherwise the step is a second pass.
    /// </summary>
    public bool Fuse { get; set; } = true;

    /// <summary>Layers ahead of the one computing whose dense units are read into host RAM in the background.</summary>
    public int Prefetch { get; set; } = 2;

    /// <summary>
    /// The network tier: the head node's store (<see cref="StreamRemoteClient"/>). Set, every part is read from the
    /// head and every changed part written back to it; the worker reads no weight from its own container and keeps no
    /// disk store (host RAM caches the hot units within its budget).
    /// </summary>
    public IStreamRemote? Remote { get; set; }

    /// <summary>
    /// The data-parallel seam: called with each trained weight's whole gradient for the step (resident on this node's
    /// device), before its square is summed and before the weight is stepped. The head of a data-parallel run adds the
    /// replicas' gradients of the weight here (<see cref="DataParallelRun"/>), with <see cref="FinalizeAfterBackward"/>
    /// set so it is called after this node's backward pass, once every replica's share is done.
    /// </summary>
    public Action<Parameter, Tensor>? ReduceGradient { get; set; }

    /// <summary>
    /// Every unit's gradient is taken as whole after the step's last micro-batch (<see cref="ParameterStream.FinishGradients"/>),
    /// not in the backward pass as each unit's last use passes: data-parallel, where the units other replicas reached are
    /// known only then. Implies no fused step.
    /// </summary>
    public bool FinalizeAfterBackward { get; set; }

    public static string Gb(long bytes) => $"{bytes / (double)(1L << 30):F2} GB";
}
