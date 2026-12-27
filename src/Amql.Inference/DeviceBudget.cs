using System.Globalization;
using System.Runtime.InteropServices;

namespace Amql.Inference;

/// <summary>
/// The process's share of the GPU under <c>--gpu-memory</c> (<see cref="ComputeBudget.GpuMemoryBytes"/>).
///
/// The cap is the most device memory this process may hold: weights, the dense BF16 cache, every
/// sequence's KV cache, prompt scratch, the libraries' workspaces and whatever the runtime itself
/// takes. Every place that asks how much room the device has goes through
/// <see cref="GpuEngine.DeviceMemory"/>, which reports, under a cap, the smaller of the device's free
/// memory and what the cap leaves beside what the process holds now; so what is sized from free
/// memory (expert placement, the n-gram table, a prompt's borrowed chunks, the server's KV budgets,
/// staging beside the weights, draft branches) is sized to the cap too. What cannot be sized (the
/// weights the plan keeps on the device) is refused with a message naming the cap and the need.
///
/// What the process holds is measured where the driver can tell: under Windows' WDDM, the OS's own
/// count of the process's local video memory (native <c>amqe_process_memory</c>, the figure Task
/// Manager shows as dedicated GPU memory). Elsewhere, or with a native library older than that
/// export, it is estimated as the device memory in use now less what was in use when the process
/// first looked: right when nothing else on the device changes meanwhile, and marked as an estimate.
///
/// A cap of 0 is not a budget: it is the older "keep every weight on the host" request, and leaves
/// sizing as it was.
/// </summary>
public static class DeviceBudget
{
    private const long MiB = 1L << 20;

    /// <summary>The cap in force: <see cref="ComputeBudget.GpuMemoryBytes"/> when it is above zero.</summary>
    public static long? Cap => ComputeBudget.GpuMemoryBytes is > 0 and var cap ? cap : null;

    /// <summary>What the cap leaves for an allocation beside what the process holds, no more than the device has free.</summary>
    public static long Headroom(long cap, long held, long free) => Math.Max(0, Math.Min(free, cap - held));

    /// <summary>The device's free and total memory as a process under <paramref name="cap"/> may use them: free is
    /// <see cref="Headroom"/>, total no more than the cap. Unchanged without a cap.</summary>
    public static (long Free, long Total) Apply(long? cap, long held, long free, long total) =>
        cap is { } c ? (Headroom(c, held, free), Math.Min(total, c)) : (free, total);

    /// <summary>What a cap keeps free past the weights and the dense cache for what grows while the model runs:
    /// sequences' KV caches, a longer prompt chunk's scratch, cuBLAS workspaces and the runtime. A sixteenth of
    /// the cap, between 512 MiB and 2 GiB; <c>AMQL_GPU_RESERVE_GB</c> overrides it.</summary>
    public static long WorkingReserve(long cap)
    {
        if (double.TryParse(Environment.GetEnvironmentVariable("AMQL_GPU_RESERVE_GB"), NumberStyles.Float,
                CultureInfo.InvariantCulture, out double gb) && gb >= 0)
        {
            return (long)(gb * (1L << 30));
        }
        return Math.Clamp(cap / 16, 512 * MiB, 2048 * MiB);
    }

    /// <summary>How many bytes the dense BF16 cache may hold under a cap: what the cap leaves once the process's
    /// present holding and the working reserve are counted. Never negative.</summary>
    public static long DenseCacheCap(long cap, long held, long reserve) => Math.Max(0, cap - held - reserve);

    /// <summary>The refusal when the next weight buffer would take what the process holds past the cap; null
    /// while they fit. Weights are what the plan keeps on the device whatever the context or batch, so a run
    /// that cannot hold them under the cap is stopped before the device overfills.</summary>
    public static string? WeightsRefusal(long cap, long held, long weights, long next) =>
        held + next <= cap ? null
            : $"the model does not fit in --gpu-memory: {Gib(cap)} cap, {Gib(held)} held so far" +
              (held > weights
                  ? $" ({Gib(weights)} of it this model's weights; the rest is the CUDA runtime, library workspaces, scratch and any other model)"
                  : "") +
              $" and the next weight buffer needs {Gib(next)}. Raise --gpu-memory, keep the expert stacks in host " +
              "memory (AMQL_EXPERTS=host), or load the model in a smaller --gpu-format";

    /// <summary>The warning when, after loading, the process holds more than the cap; null while it fits. A warning,
    /// not a refusal: past the weights (refused before they overfill, <see cref="WeightsRefusal"/>) the rest is
    /// scratch and the runtime's own, and the native allocator refuses an allocation that would pass the cap where
    /// the OS counts the process's memory. An estimate can read another program's allocations as ours.</summary>
    public static string? OverCapWarning(long cap, long held, bool measured, long weights) =>
        held <= cap ? null
            : $"gpu: warning: this process holds {Gib(held)} of device memory{(measured ? "" : " (estimated)")}, past " +
              $"--gpu-memory's {Gib(cap)} ({Gib(weights)} of it weights; the rest is prompt scratch, caches and the CUDA " +
              "runtime's own). Raise --gpu-memory, lower --max-context, or keep the expert stacks in host memory (AMQL_EXPERTS=host)";

    /// <summary>The line logged after a load: the device memory the process holds, how it was told, and the cap.</summary>
    public static string Report(long held, bool measured, long? cap, long weights, long? osBudget)
    {
        string how = measured ? "" : " (estimated: device use since start)";
        string capText = cap is { } c ? $" of the {Gib(c)} --gpu-memory cap" : " (no --gpu-memory cap)";
        string os = osBudget is { } b ? $"; the OS lets this process have {Gib(b)} before it pages video memory to RAM" : "";
        return $"gpu: holding {Gib(held)}{how}{capText}, {Gib(weights)} of it weights{os}";
    }

    /// <summary>A warning when the cap is above what the OS lets the process keep in video memory (WDDM's budget):
    /// under the cap but past that budget, the OS pages the process's allocations to system memory.</summary>
    public static string? OsBudgetWarning(long? cap, long? osBudget) =>
        cap is { } c && osBudget is { } b && c > b
            ? $"gpu: --gpu-memory {Gib(c)} is more than the {Gib(b)} the OS lets this process keep in video memory now " +
              "(other programs hold the rest); past that the OS pages to system memory and the PC slows. A lower cap is safer"
            : null;

    /// <summary>What the process holds on the current device now, whether that figure was measured by the OS
    /// (else estimated from the device's free memory) and the OS's budget for it when the OS has one.</summary>
    public static (long Bytes, bool Measured, long? OsBudget) ProcessHeld()
    {
        if (CountWeightsOnly)
        {
            return (0, false, null);
        }
        if (Measure() is { } m)
        {
            return (m.Usage, true, m.Budget);
        }
        var (free, total) = GpuEngine.RawDeviceMemory();
        long used = total - free;
        long start = Interlocked.CompareExchange(ref s_startUsed, used, -1);
        return (Math.Max(0, used - (start < 0 ? used : start)), false, null);
    }

    /// <summary>Notes the device memory in use before this process allocates any of its own, the base the estimate
    /// counts from where the OS does not count per process. The first call wins.</summary>
    public static void NoteStart()
    {
        if (s_startUsed >= 0 || Measure() is not null)
        {
            return;
        }
        var (free, total) = GpuEngine.RawDeviceMemory();
        Interlocked.CompareExchange(ref s_startUsed, total - free, -1);
    }

    /// <summary>Sends the cap to the native library, whose allocations then refuse to take the process past it and
    /// whose dense cache keeps the working reserve beside it. Without a native library that knows the cap, the
    /// managed checks alone apply.</summary>
    /// <summary>For tests of placement against a budget of a few kilobytes, which the OS's count (in 2 MiB steps, the
    /// CUDA context and library workspaces included) cannot resolve: the cap counts only each engine's own weight
    /// buffers, as --gpu-memory did before it capped the whole process, and the native allocator is given no cap.</summary>
    internal static bool CountWeightsOnly { get; set; }

    public static void ShareCap()
    {
        long cap = CountWeightsOnly ? 0 : Cap ?? 0;
        if (Interlocked.Exchange(ref s_sharedCap, cap) == cap || s_noCapExport)
        {
            return;
        }
        try
        {
            Native.amqe_process_cap(cap, cap > 0 ? WorkingReserve(cap) : 0);
        }
        catch (EntryPointNotFoundException)
        {
            s_noCapExport = true;
        }
    }

    private static long s_startUsed = -1;
    private static long s_sharedCap = -1;
    private static bool s_noCapExport;
    private static bool s_noMeasureExport;

    private static (long Usage, long Budget)? Measure()
    {
        if (s_noMeasureExport)
        {
            return null;
        }
        try
        {
            return Native.amqe_process_memory(out nuint usage, out nuint budget) == 0 ? ((long)usage, (long)budget) : null;
        }
        catch (EntryPointNotFoundException)
        {
            s_noMeasureExport = true;   // a native library built before the export: the estimate stands in
            return null;
        }
    }

    internal static string Gib(long bytes) => $"{bytes / (double)(1L << 30):0.00} GiB";

    private static class Native
    {
        private const string Lib = "amql_cuda";

        [DllImport(Lib)] public static extern int amqe_process_memory(out nuint usage, out nuint budget);
        [DllImport(Lib)] public static extern int amqe_process_cap(long cap, long reserve);
    }
}

/// <summary>A GPU load that cannot fit under <c>--gpu-memory</c>. Not an <see cref="InvalidOperationException"/> on purpose:
/// <see cref="GpuEngine.TryCreate(ComponentOpPlan, WeightLoader, out string?)"/> turns those into a fall-back to the
/// managed runtime, and a model too big for the cap would then load whole into host memory instead of stopping.</summary>
public sealed class GpuMemoryCapException(string message) : Exception(message);
