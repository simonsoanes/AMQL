using System.Reflection;
using Amql.Cli;
using Amql.Inference;

namespace Amql.Tests;

/// <summary>
/// <c>--gpu-memory</c> as a cap on everything the process holds on the GPU (DeviceBudget.cs): the arithmetic that sizes
/// free memory, the dense cache and the working reserve under it, the refusal when the weights alone pass it, the line
/// logged after a load, and the option reaching <see cref="ComputeBudget.GpuMemoryBytes"/>. None needs a GPU.
/// In the "gpu" collection: the cap is process-wide, and the GPU tests set it too.
/// </summary>
[Collection("gpu")]
public sealed class DeviceBudgetTests
{
    private const long GiB = 1L << 30, MiB = 1L << 20;

    [Fact]
    public void Free_Memory_Under_A_Cap_Is_What_The_Cap_Leaves_Beside_What_The_Process_Holds()
    {
        // The reported case: a 32 GiB card with 5 GiB taken by the desktop, a 26 GiB cap, 21 GiB held after the weights.
        var (free, total) = DeviceBudget.Apply(26 * GiB, held: 21 * GiB, free: 6 * GiB, total: 32 * GiB);
        Assert.Equal(5 * GiB, free);   // the cap binds, not the device
        Assert.Equal(26 * GiB, total);
        // The device binds when it has less free than the cap leaves.
        Assert.Equal(2 * GiB, DeviceBudget.Apply(26 * GiB, 10 * GiB, 2 * GiB, 32 * GiB).Free);
        // Past the cap already: nothing, never negative.
        Assert.Equal(0, DeviceBudget.Apply(26 * GiB, 27 * GiB, 4 * GiB, 32 * GiB).Free);
        // No cap: the device's own figures.
        Assert.Equal((6 * GiB, 32 * GiB), DeviceBudget.Apply(null, 21 * GiB, 6 * GiB, 32 * GiB));
    }

    [Fact]
    public void The_Dense_Cache_Gets_What_The_Cap_Leaves_Past_What_Is_Held_And_The_Working_Reserve()
    {
        string? was = Environment.GetEnvironmentVariable("AMQL_GPU_RESERVE_GB");
        Environment.SetEnvironmentVariable("AMQL_GPU_RESERVE_GB", null);
        try
        {
            // A sixteenth of the cap, between 512 MiB and 2 GiB.
            Assert.Equal(26 * GiB / 16, DeviceBudget.WorkingReserve(26 * GiB));
            Assert.Equal(512 * MiB, DeviceBudget.WorkingReserve(4 * GiB));
            Assert.Equal(2 * GiB, DeviceBudget.WorkingReserve(80 * GiB));
            long reserve = DeviceBudget.WorkingReserve(26 * GiB);
            // Before: the cache was given cap - weights (5 GiB here) and everything else came on top of the cap.
            Assert.Equal(26 * GiB - 22 * GiB - reserve, DeviceBudget.DenseCacheCap(26 * GiB, held: 22 * GiB, reserve));
            Assert.Equal(0, DeviceBudget.DenseCacheCap(26 * GiB, held: 25 * GiB, reserve));
            Environment.SetEnvironmentVariable("AMQL_GPU_RESERVE_GB", "0.25");
            Assert.Equal(256 * MiB, DeviceBudget.WorkingReserve(26 * GiB));
        }
        finally
        {
            Environment.SetEnvironmentVariable("AMQL_GPU_RESERVE_GB", was);
        }
    }

    [Fact]
    public void Weights_That_Pass_The_Cap_Are_Refused_Naming_The_Cap_And_The_Need()
    {
        Assert.Null(DeviceBudget.WeightsRefusal(26 * GiB, held: 20 * GiB, weights: 20 * GiB, next: 6 * GiB));   // exactly at the cap fits
        string refusal = DeviceBudget.WeightsRefusal(26 * GiB, held: 25 * GiB, weights: 25 * GiB, next: 2 * GiB)!;
        Assert.Contains("--gpu-memory", refusal);
        Assert.Contains("26.00 GiB cap", refusal);
        Assert.Contains("25.00 GiB held so far", refusal);
        Assert.DoesNotContain("of it this model's weights", refusal);
        Assert.Contains("needs 2.00 GiB", refusal);
        Assert.Contains("AMQL_EXPERTS=host", refusal);
    }

    [Fact]
    public void A_Refusal_Says_How_Much_Of_What_Is_Held_Is_Not_The_Model()
    {
        // A small model under a tight cap: the CUDA context and the engine's workspaces fill it before the weights do.
        string refusal = DeviceBudget.WeightsRefusal(GiB, held: GiB + GiB / 4, weights: GiB / 4, next: 0)!;
        Assert.Contains("1.25 GiB held so far (0.25 GiB of it this model's weights; the rest is the CUDA runtime", refusal);
    }

    [Fact]
    public void Counting_Weights_Only_Reports_Nothing_Held()
    {
        DeviceBudget.CountWeightsOnly = true;
        try
        {
            Assert.Equal((0L, false, (long?)null), DeviceBudget.ProcessHeld());
        }
        finally
        {
            DeviceBudget.CountWeightsOnly = false;
        }
    }

    [Fact]
    public void A_Cap_Refusal_Is_Not_Taken_For_An_Engine_That_Cannot_Run_The_Plan()
    {
        // GpuEngine.TryCreate falls back to the managed runtime on an InvalidOperationException; a model too big for
        // the cap must stop instead of loading whole into host memory.
        Assert.False(typeof(InvalidOperationException).IsAssignableFrom(typeof(GpuMemoryCapException)));
        Assert.False(typeof(CudaException).IsAssignableFrom(typeof(GpuMemoryCapException)));
    }

    [Fact]
    public void After_A_Load_The_Line_Gives_What_Is_Held_Beside_The_Cap()
    {
        Assert.Equal("gpu: holding 24.50 GiB of the 26.00 GiB --gpu-memory cap, 20.00 GiB of it weights; " +
                     "the OS lets this process have 26.80 GiB before it pages video memory to RAM",
            DeviceBudget.Report((long)(24.5 * GiB), measured: true, 26 * GiB, 20 * GiB, (long)(26.8 * GiB)));
        Assert.Equal("gpu: holding 3.00 GiB (estimated: device use since start) (no --gpu-memory cap), 2.00 GiB of it weights",
            DeviceBudget.Report(3 * GiB, measured: false, null, 2 * GiB, null));
        Assert.Null(DeviceBudget.OverCapWarning(26 * GiB, 26 * GiB, measured: true, 20 * GiB));
        string over = DeviceBudget.OverCapWarning(26 * GiB, 27 * GiB, measured: false, 20 * GiB)!;
        Assert.Contains("27.00 GiB of device memory (estimated), past --gpu-memory's 26.00 GiB", over);
        Assert.Contains("--max-context", over);
    }

    [Fact]
    public void A_Cap_Past_What_The_OS_Lets_The_Process_Keep_Is_Warned_Of()
    {
        Assert.Contains("more than the 25.00 GiB the OS lets this process keep",
            DeviceBudget.OsBudgetWarning(26 * GiB, 25 * GiB));
        Assert.Null(DeviceBudget.OsBudgetWarning(20 * GiB, 25 * GiB));
        Assert.Null(DeviceBudget.OsBudgetWarning(null, 25 * GiB));
        Assert.Null(DeviceBudget.OsBudgetWarning(26 * GiB, null));
    }

    [Fact]
    public void A_Cap_Of_Zero_Is_Not_A_Budget()
    {
        long? was = ComputeBudget.GpuMemoryBytes;
        try
        {
            ComputeBudget.GpuMemoryBytes = 0;   // "keep every weight on the host", as before
            Assert.Null(DeviceBudget.Cap);
            ComputeBudget.GpuMemoryBytes = null;
            Assert.Null(DeviceBudget.Cap);
            ComputeBudget.GpuMemoryBytes = 26 * GiB;
            Assert.Equal(26 * GiB, DeviceBudget.Cap);
        }
        finally
        {
            ComputeBudget.GpuMemoryBytes = was;
        }
    }

    [Fact]
    public void The_Global_Option_Sets_The_Cap_For_Every_Command()
    {
        var main = typeof(CliHelp).Assembly.GetType("Amql.Cli.Program")!
            .GetMethod("Main", BindingFlags.NonPublic | BindingFlags.Static)!;
        long? was = ComputeBudget.GpuMemoryBytes;
        try
        {
            ComputeBudget.GpuMemoryBytes = null;
            // An inference command's help: the global options are read before any command runs.
            Assert.Equal(0, (int)main.Invoke(null, [new[] { "--gpu-memory", "26.5", "entail", "--help" }])!);
            Assert.Equal((long)(26.5 * GiB), ComputeBudget.GpuMemoryBytes);
            Assert.Equal((long)(26.5 * GiB), DeviceBudget.Cap);
            ComputeBudget.GpuMemoryBytes = null;
            Assert.NotEqual(0, (int)main.Invoke(null, [new[] { "--gpu-memory", "lots", "entail", "--help" }])!);
            Assert.Null(ComputeBudget.GpuMemoryBytes);
        }
        finally
        {
            ComputeBudget.GpuMemoryBytes = was;
        }
    }

    [Fact]
    public void The_Help_Says_The_Cap_Covers_Inference_Too()
    {
        Assert.Contains("--gpu-memory GB (AMQL_GPU_MEMORY_GB) caps all the device memory", CliHelp.Text);
        Assert.DoesNotContain("the most device memory training may hold", CliHelp.Text);
    }
}
