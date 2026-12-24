using Amql.Cluster.Memory;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Inference;

// Routed experts in host memory when the device cannot hold the whole model.
//
// A mixture-of-experts layer reads only the experts its tokens pick, so its expert stacks are the
// one large weight that need not live on the device. Every other weight (attention, the router, the
// shared expert, norms, embedding and head) is built first; the expert stacks come last, each one
// on the device while it fits under the budget and otherwise in pinned host memory mapped into the
// device's address space. The expert kernels take the mapped address as they take a device one and
// read over the bus only the rows the routing picks: a decode step reads its few experts, a prompt
// chunk each picked expert once. The engine's scratch, caches and every hot buffer stay on the
// device.
//
// Without this, a model larger than the device was uploaded whole: on Windows the driver's system
// memory fallback then let the allocations succeed in host memory it pages over the bus, and both
// prompt and decode ran at a few tokens a second.
//
// The budget is --gpu-memory (ComputeBudget.GpuMemoryBytes: the weights the device may hold) when
// given, and in any case the device's free memory less ExpertReserveBytes for scratch and caches.
public sealed partial class GpuEngine
{
    /// <summary>Where expert stacks go: <c>"auto"</c> (the default: on the device while they fit,
    /// in host memory past that), <c>"device"</c> (always on the device, the old behaviour) or
    /// <c>"host"</c> (every routed expert stack in host memory). Also <c>AMQL_EXPERTS</c>.</summary>
    public static string ExpertPlacement { get; set; } =
        Environment.GetEnvironmentVariable("AMQL_EXPERTS")?.Trim().ToLowerInvariant() switch
        {
            "device" or "gpu" => "device",
            "host" or "cpu" => "host",
            _ => "auto",
        };

    /// <summary>Device memory left free past the weights for scratch, sequences' caches and the
    /// libraries' workspaces when deciding whether an expert stack fits: <c>AMQL_GPU_RESERVE_GB</c>,
    /// else the larger of 2.5 GiB and an eighth of the device.</summary>
    internal static long ExpertReserveBytes(long total) =>
        double.TryParse(Environment.GetEnvironmentVariable("AMQL_GPU_RESERVE_GB"), System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out double gb) && gb >= 0
            ? (long)(gb * (1L << 30))
            : Math.Max(5L << 29, total / 8);

    /// <summary>A layer's expert stack waiting for its place: built once every other weight is.</summary>
    private sealed record PendingStack(Func<MoeDevice> Moe, bool GateUp, WeightLoader Weights, int Cols,
        IReadOnlyList<(OperandRef Operand, int Rows)> Parts, bool Drafter);

    // Set while the model's own drafter layer uploads: its stacks are marked as the drafter's.
    private bool _uploadingDrafter;

    // While set, the format a stack stored at 16 bits is quantised to as it builds, in place of WeightFormat.
    private GpuWeightFormat? _stackFormat;

    /// <summary>The drafter's layer (its multi-token prediction block), its expert stacks marked so
    /// that <see cref="PlaceExpertStacks"/> places them first and, when the device is short, at four bits.</summary>
    private LayerDevice UploadDrafterLayer(WeightLoader weights, LayerPlan layer)
    {
        _uploadingDrafter = true;
        try
        {
            return UploadLayer(weights, layer);
        }
        finally
        {
            _uploadingDrafter = false;
        }
    }

    private List<PendingStack>? _pendingStacks;

    // While set, Alloc takes pinned, mapped host memory: an expert stack placed on the host.
    private bool _allocHost;

    // Bytes every weight allocation so far took, device and host: what a placed stack measured.
    private long _builtBytes;

    // Host memory holding weights: the mapped address the kernels use, the host address, the size.
    private readonly Dictionary<IntPtr, (IntPtr Host, long Bytes)> _hostWeights = new();

    /// <summary>Expert stacks on the device and in host memory, and their bytes.</summary>
    public (int DeviceStacks, long DeviceBytes, int HostStacks, long HostBytes) ExpertPlacementCounts { get; private set; }

    /// <summary>What the load placed where, for the load report; null when every expert stack is on the device.</summary>
    public string? ExpertPlacementReport
    {
        get
        {
            var c = ExpertPlacementCounts;
            return c.HostStacks == 0 ? null
                : $"{c.HostStacks} of {c.HostStacks + c.DeviceStacks} expert stacks in pinned host memory ({Gib(c.HostBytes)}), " +
                  $"{c.DeviceStacks} on the device ({Gib(c.DeviceBytes)})" +
                  (StagingBytes > 0 ? $", {Gib(StagingBytes)} of staging for prompt chunks" : "");
        }
    }

    private static string Gib(long bytes) => $"{bytes / (double)(1L << 30):0.00} GiB";

    /// <summary>Whether this build defers expert stacks: a local engine's (a distributed node's
    /// share is placed by the cluster's plan).</summary>
    private bool DefersExperts => _shard is null && _pendingStacks is not null;

    /// <summary>A routed layer's expert stack: built now, or (when deferring) a placeholder that
    /// <see cref="PlaceExpertStacks"/> fills once every other weight is built.</summary>
    private DeviceMatrix ExpertStack(Func<MoeDevice> moe, bool gateUp, WeightLoader weights, int cols,
        IReadOnlyList<(OperandRef Operand, int Rows)> parts)
    {
        if (!DefersExperts)
        {
            return Stack(weights, cols, parts);
        }
        _pendingStacks!.Add(new PendingStack(moe, gateUp, weights, cols, parts, _uploadingDrafter));
        return new DeviceMatrix { Ptr = IntPtr.Zero, Type = 0, Rows = parts.Sum(p => p.Rows), Cols = cols };
    }

    /// <summary>Builds every deferred expert stack, in the order the layers asked: on the device
    /// while it fits under the budget, in pinned host memory past it (see the file's comment).</summary>
    private void PlaceExpertStacks()
    {
        if (_pendingStacks is not { } pending)
        {
            return;
        }
        _pendingStacks = null;
        if (pending.Count == 0)
        {
            return;
        }
        // Reads in flight have their memory allocated already: the free memory below counts them.
        long? cap = ComputeBudget.GpuMemoryBytes;
        var (_, total) = DeviceMemory();
        long reserve = ExpertReserveBytes(total);
        bool unified = NgramNative.amqe_device_integrated() != 0;
        int devStacks = 0, hostStacks = 0;
        long devBytes = 0, hostBytes = 0;
        bool hostFull = false;
        // The drafter's stacks first: every draft step reads them, where a verify reads each trunk layer once.
        pending = pending.Where(p => p.Drafter).Concat(pending.Where(p => !p.Drafter)).ToList();
        // When some stacks will be on the host, room for one layer's pair of them on the device too:
        // the staging a prompt chunk copies them into (StagedStack).
        var needs = pending.Select(EstimateStackBytes).ToArray();
        // Beside the engine this generation was made from (GpuEngine.Generation.cs), a stack that engine holds on
        // its device takes only what differs: placed by its whole size it would go to host memory for want of room
        // the generation never needs, and be read from the container again.
        var twins = pending.Select((stack, i) => ParentStack(_scopes.Count + i, stack.Parts)).ToArray();
        var shared = new bool[pending.Count];
        for (int i = 0; i < pending.Count; i++)
        {
            if (twins[i] is { } twin && GenerationStackBytes(twin, pending[i].Weights) is { } own)
            {
                // Whether the generation as a whole has room is the caller's to say (EstimateGenerationBytes): the
                // reserve below is kept free of whole stacks, and the engine beside this one already fills it.
                needs[i] = own;
                shared[i] = true;
            }
        }
        long sum = needs.Sum();
        bool allFit = ExpertPlacement == "device" || unified || shared.All(x => x) ||
                      (ExpertPlacement != "host" && sum <= DeviceMemory().Free - reserve && (cap is not { } c0 || WeightBytes + sum <= c0));
        // Short of room, a drafter's stacks stored at 16 bits beside a trunk stored at 4 bits are
        // quantised to NVFP4 as they load (to nearest): a quarter of the memory and of the bus, and
        // what the drafter proposes is still checked by the trunk, so no output changes.
        bool quantiseDrafter = !allFit && QuantiseDrafter &&
                               pending.Any(p => !p.Drafter && FourBitStored(p)) && pending.Any(p => p.Drafter && !FourBitStored(p));
        if (quantiseDrafter)
        {
            for (int i = 0; i < pending.Count; i++)
            {
                if (pending[i].Drafter && !FourBitStored(pending[i]))
                {
                    needs[i] = FourBitBytes(pending[i]);
                }
            }
        }
        long staging = allFit || !StageExperts ? 0
            : StagingCap(needs, pending, true) + StagingCap(needs, pending, false) +
              2 * Math.Max(16, pending.Max(p => p.Moe().Op.NumExperts) * 4L);   // and the gather's slot maps
        for (int i = 0; i < pending.Count; i++)
        {
            var p = pending[i];
            long need = needs[i];
            bool onDevice = unified || ExpertPlacement == "device" || hostFull || shared[i];
            if (!onDevice && ExpertPlacement != "host")
            {
                long free = DeviceMemory().Free;
                onDevice = need + staging <= free - reserve && (cap is not { } c || WeightBytes + need + staging <= c);
            }
            if (!onDevice && ExpertPlacement != "host")
            {
                // Pinned memory is taken from the system for good: leave the host what the n-gram
                // placement leaves it, and past that put the rest on the device as before.
                var (hostFree, hostTotal) = HostMemory();
                if (need > hostFree - NgramHostReserve(hostTotal))
                {
                    Console.Error.WriteLine($"gpu: the host has {Gib(hostFree)} free; the remaining expert stacks go on the device and may not fit");
                    hostFull = true;
                    onDevice = true;
                }
            }
            DeviceMatrix built;
            long before = _builtBytes;
            _stackFormat = quantiseDrafter && p.Drafter && !FourBitStored(p) ? GpuWeightFormat.Nvfp4 : null;
            if (shared[i] && twins[i] is { } held)
            {
                _stackFormat = held.StackFormat;   // the form it is shared in
            }
            if (onDevice)
            {
                built = Stack(p.Weights, p.Cols, p.Parts);
            }
            else
            {
                try
                {
                    _allocHost = true;
                    built = Stack(p.Weights, p.Cols, p.Parts);
                }
                catch (CudaException ex)
                {
                    // The host would not pin more: the rest go to the device, as before.
                    Console.Error.WriteLine($"gpu: could not pin an expert stack in host memory ({ex.Message}); the rest go on the device");
                    hostFull = true;
                    _allocHost = false;
                    built = Stack(p.Weights, p.Cols, p.Parts);
                    onDevice = true;
                }
                finally
                {
                    _allocHost = false;
                }
            }
            _stackFormat = null;
            if (p.GateUp)
            {
                p.Moe().GateUp = built;
            }
            else
            {
                p.Moe().Down = built;
            }
            long took = _builtBytes - before;
            if (onDevice)
            {
                devStacks++;
                devBytes += took;
            }
            else
            {
                hostStacks++;
                hostBytes += took;
            }
        }
        ExpertPlacementCounts = (devStacks, devBytes, hostStacks, hostBytes);
        if (hostStacks > 0 && StageExperts)
        {
            AllocStaging(pending, needs);
        }
        if (ExpertPlacementReport is { } report)
        {
            Console.Error.WriteLine($"gpu: {report}" +
                (cap is { } cc ? $" (weights capped at {Gib(cc)})" : $" ({Gib(reserve)} of the device kept free)"));
        }
    }

    /// <summary>The bytes a stack takes once built, from its stored type alone (reading its form
    /// through the loader would count as a read outside the stack's own build): four bits and a
    /// scale per 16 for weights stored packed or converted to four bits at load, else two bytes.</summary>
    private long EstimateStackBytes(PendingStack p) =>
        ComputeBudget.GpuWeightFormat is GpuWeightFormat.Nvfp4 or GpuWeightFormat.Mxfp4 || FourBitStored(p)
            ? FourBitBytes(p)
            : p.Parts.Sum(x => (long)x.Rows) * p.Cols * 2;

    private static long FourBitBytes(PendingStack p)
    {
        long rows = p.Parts.Sum(x => x.Rows), elements = rows * p.Cols;
        return elements / 2 + elements / 16 + rows * 4;
    }

    private static bool FourBitStored(PendingStack p) => p.Weights.DtypeOf(p.Parts[0].Operand) is Dtype.U8 or Dtype.FP4;

    /// <summary>Whether a drafter's 16-bit experts are quantised to four bits when the device is
    /// short (on unless <c>AMQL_DRAFTER_FP4=0</c>).</summary>
    internal static bool QuantiseDrafter { get; set; } = Environment.GetEnvironmentVariable("AMQL_DRAFTER_FP4") is not "0";

    /// <summary>Pinned host memory mapped into the device's address space, as a weight allocation:
    /// the mapped address, which kernels and copies take as they take device memory.</summary>
    private IntPtr AllocHostWeight(long bytes)
    {
        _builtBytes += bytes;
        Check(NgramNative.amqe_host_alloc_mapped(out var host, out var device, (nuint)Math.Max(16, bytes)),
            $"pin {bytes} bytes of experts in host memory");
        _hostWeights[device] = (host, bytes);
        return device;
    }

    /// <summary>The host address of a host weight allocation, or zero when it is device memory.</summary>
    private IntPtr HostWeightAddress(IntPtr ptr) => _hostWeights.TryGetValue(ptr, out var h) ? h.Host : IntPtr.Zero;

    /// <summary>A storage-engine destination for a host weight allocation: the drive reads into it
    /// unbuffered, no copy engine in between.</summary>
    private NativeBuffer HostView(IntPtr host, long bytes) => NativeBuffer.Wrap(host, Math.Max(16, bytes), BufferKind.Host);

    /// <summary>Whether a prompt chunk copies each host stack to the device before its experts run
    /// (on unless <c>AMQL_EXPERT_STAGE=0</c>). A chunk whose tokens pick most of a layer's experts
    /// would read nearly all of the stack over the bus anyway, and one bulk copy runs at the bus's
    /// full rate where the kernels' scattered reads of mapped memory reach a fraction of it.</summary>
    internal static bool StageExperts { get; set; } = Environment.GetEnvironmentVariable("AMQL_EXPERT_STAGE") is not "0";

    // The device copy of one host stack of each kind: packed elements, block scales, row scales.
    private readonly record struct Stage(IntPtr Ptr, IntPtr Scales, IntPtr RowScale, long PtrBytes, long ScaleBytes, long RowScaleBytes);
    private Stage _stageGateUp, _stageDown;

    /// <summary>Device bytes the staging takes (counted with the weights).</summary>
    public long StagingBytes { get; private set; }

    private long HostPartBytes(IntPtr ptr) => ptr != IntPtr.Zero && _hostWeights.TryGetValue(ptr, out var h) ? h.Bytes : 0;

    /// <summary>The staging one kind of stack gets: room for the largest stack of that kind no more
    /// than twice the median. A stack far larger (a drafter's layer kept at 16 bits beside 4-bit
    /// layers, say) would make the staging take the room of several stacks; it is never staged, its
    /// experts read through the mapped address.</summary>
    private static long StagingCap(long[] needs, List<PendingStack> pending, bool gateUp)
    {
        var sizes = needs.Where((_, i) => pending[i].GateUp == gateUp).Order().ToArray();
        if (sizes.Length == 0)
        {
            return 0;
        }
        long median = sizes[sizes.Length / 2];
        return sizes.Where(x => x <= 2 * median).Max();
    }

    private void AllocStaging(List<PendingStack> pending, long[] needs)
    {
        Stage For(bool gateUp)
        {
            long limit = StagingCap(needs, pending, gateUp);
            var host = pending.Where((p, i) => p.GateUp == gateUp && needs[i] <= limit).Select(p => gateUp ? p.Moe().GateUp : p.Moe().Down)
                .Where(m => HostWeightAddress(m.Ptr) != IntPtr.Zero).ToList();
            if (host.Count == 0)
            {
                return default;
            }
            long a = host.Max(m => HostPartBytes(m.Ptr)), b = host.Max(m => HostPartBytes(m.Scales)), c = host.Max(m => HostPartBytes(m.RowScale));
            StagingBytes += a + b + c;
            return new Stage(Alloc(a), b > 0 ? Alloc(b) : IntPtr.Zero, c > 0 ? Alloc(c) : IntPtr.Zero, a, b, c);
        }
        _stageGateUp = For(true);
        _stageDown = For(false);
        if (_stageGateUp.Ptr != IntPtr.Zero || _stageDown.Ptr != IntPtr.Zero)
        {
            int most = pending.Max(p => p.Moe().Op.NumExperts);
            _gatherLocal = Alloc(most * 4L);
            _gatherSlots = Alloc(most * 4L);
            StagingBytes += 2 * Math.Max(16, most * 4L);
        }
    }

    /// <summary>Layer passes that ran on gathered experts (for tests).</summary>
    internal long GatheredPasses { get; private set; }

    // A gathered pass's pair-to-slot map and the expert each slot holds (amqe_moe_slots).
    private IntPtr _gatherLocal, _gatherSlots;

    /// <summary>Whether a short pass (a decode step, a verify) copies its picked experts from a host
    /// stack into the staging before they run (on unless <c>AMQL_EXPERT_GATHER=0</c>): the expert
    /// kernels then read device memory, where reading the mapped stack keeps too few loads in flight
    /// to fill the bus.</summary>
    internal static bool GatherExperts { get; set; } = Environment.GetEnvironmentVariable("AMQL_EXPERT_GATHER") is not "0";

    /// <summary>The stacks, routing and expert count a layer's experts run with for a pass of
    /// <paramref name="rows"/> rows: as placed when both stacks are on the device; a host stack
    /// copied whole to the staging when the pass picks at least as many pairs as there are experts;
    /// otherwise, with gathering on, both stacks' picked experts copied into the staging as a stack of
    /// one slot per pair, run with the pairs' slots in place of their experts.</summary>
    private (DeviceMatrix GateUp, DeviceMatrix Down, IntPtr Idx, int Experts) ExpertOperands(MoeDevice moe, RoutedFfnOp op, int rows, bool gram)
    {
        bool hostGu = HostWeightAddress(moe.GateUp.Ptr) != IntPtr.Zero, hostDn = HostWeightAddress(moe.Down.Ptr) != IntPtr.Zero;
        if (!hostGu && !hostDn)
        {
            return (moe.GateUp, moe.Down, _routeIdx, op.NumExperts);
        }
        int pairs = rows * op.TopK;
        if (pairs >= op.NumExperts || gram || !GatherExperts || _gatherLocal == IntPtr.Zero ||
            !FitsStage(moe.GateUp, _stageGateUp, op, pairs) || !FitsStage(moe.Down, _stageDown, op, pairs))
        {
            return (StagedStack(moe.GateUp, true, op, rows), StagedStack(moe.Down, false, op, rows), _routeIdx, op.NumExperts);
        }
        Check(Native.amqe_moe_slots(_engine, _routeIdx, pairs, _gatherLocal, _gatherSlots), "expert slots");
        GatheredPasses++;
        return (Gather(moe.GateUp, _stageGateUp, op, pairs), Gather(moe.Down, _stageDown, op, pairs), _gatherLocal, pairs);
    }

    /// <summary>The bytes one expert takes in each of a stack's parts: packed elements, block scales, row scales.</summary>
    private static (long Packed, long Scales, long RowScale) PerExpert(DeviceMatrix m, int experts)
    {
        long rows = m.Rows / experts, elements = rows * m.Cols;
        long packed = m.Type switch { BF16 => elements * 2, F32 => elements * 4, NVFP4 or MXFP4 => elements / 2, _ => elements };
        long scales = m.Scales == IntPtr.Zero ? 0 : m.Type == NVFP4 ? elements / 16 : elements / 32;
        return (packed, scales, m.RowScale == IntPtr.Zero ? 0 : rows * 4);
    }

    private static bool FitsStage(DeviceMatrix m, Stage stage, RoutedFfnOp op, int pairs)
    {
        var (a, b, c) = PerExpert(m, op.NumExperts);
        return stage.Ptr != IntPtr.Zero && a * pairs <= stage.PtrBytes && b * pairs <= stage.ScaleBytes && c * pairs <= stage.RowScaleBytes &&
               (b == 0 || stage.Scales != IntPtr.Zero) && (c == 0 || stage.RowScale != IntPtr.Zero);
    }

    private DeviceMatrix Gather(DeviceMatrix m, Stage stage, RoutedFfnOp op, int pairs)
    {
        var (a, b, c) = PerExpert(m, op.NumExperts);
        Check(Native.amqe_moe_gather(_engine, _gatherSlots, pairs, m.Ptr, stage.Ptr, a, m.Scales, stage.Scales, b,
            m.RowScale, stage.RowScale, c), "gather experts");
        return new DeviceMatrix
        {
            Ptr = stage.Ptr, Type = m.Type, Rows = (int)(m.Rows / op.NumExperts * pairs), Cols = m.Cols,
            Scales = b == 0 ? IntPtr.Zero : stage.Scales, RowScale = c == 0 ? IntPtr.Zero : stage.RowScale,
        };
    }

    /// <summary>The stack the experts read for a pass of <paramref name="rows"/> rows: a host stack
    /// copied to the staging when the pass picks enough pairs to touch most of the layer's experts,
    /// else the stack as placed (a device stack, or a host one the kernels read through its mapped
    /// address, the few picked rows alone).</summary>
    private DeviceMatrix StagedStack(DeviceMatrix m, bool gateUp, RoutedFfnOp op, int rows)
    {
        var stage = gateUp ? _stageGateUp : _stageDown;
        if (stage.Ptr == IntPtr.Zero || HostWeightAddress(m.Ptr) == IntPtr.Zero || (long)rows * op.TopK < op.NumExperts ||
            HostPartBytes(m.Ptr) > stage.PtrBytes || HostPartBytes(m.Scales) > stage.ScaleBytes || HostPartBytes(m.RowScale) > stage.RowScaleBytes)
        {
            return m;   // a decode step's few experts, or a stack larger than the staging: read through the mapped address
        }
        IntPtr Copy(IntPtr dst, IntPtr src)
        {
            long bytes = HostPartBytes(src);
            if (src == IntPtr.Zero || bytes == 0)
            {
                return src;
            }
            Check(Native.amqe_copy_async(_engine, dst, src, (nuint)bytes, CopyDefault), "stage experts");
            return dst;
        }
        return new DeviceMatrix
        {
            Ptr = Copy(stage.Ptr, m.Ptr), Type = m.Type, Rows = m.Rows, Cols = m.Cols,
            Scales = Copy(stage.Scales, m.Scales), RowScale = Copy(stage.RowScale, m.RowScale),
        };
    }

    private const int CopyDefault = 4;   // cudaMemcpyDefault: the addresses say which way

    private void FreeHostWeights()
    {
        foreach (var (_, h) in _hostWeights)
        {
            Native.amqe_host_free(h.Host);
        }
        _hostWeights.Clear();
    }
}
