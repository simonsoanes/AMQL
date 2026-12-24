using System.Runtime.InteropServices;

namespace Amql.MicroModel.Gpu;

/// <summary>
/// The optional micromodel GPU library: native/amql_micro (amql_micro.dll / libamql_micro.so, built by
/// build-micro.cmd / build-micro.sh), its own small library apart from amql_cuda. Absent library, absent
/// exports or no device: <see cref="Available"/> is false and everything runs on the CPU.
/// </summary>
internal static unsafe partial class MicroGpuNative
{
    private const string Lib = "amql_micro";

    [StructLayout(LayoutKind.Sequential)]
    internal struct Tile
    {
        public int Model;
        public int Rows;
        public long XOff;
        public long YOff;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct Observe
    {
        public int Model;
        public int Rows;
        public long XOff;
        public long TOff;
        public long WOff;
        public long SlotsOff;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct Train
    {
        public int Model;
        public int Steps;
        public long PlansOff;
        public long LossOff;
        public ulong Seed;
        public int Optimizer;
        public int Chunk;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct Step
    {
        public long Index;
        public int Rows;
        public int Count;
        public int Update;
        public float SgdRate;
        public float Beta1, OneMinusBeta1, Beta2, OneMinusBeta2, Epsilon, StepSize, InvSqrtBc2;
        public int Pad;
    }

    [LibraryImport(Lib)] internal static partial int amqm_available();
    [LibraryImport(Lib)] internal static partial int amqm_abi_version();

    /// <summary>The native library's interface version this build speaks (amql_micro.cu's AMQM_ABI_VERSION).</summary>
    internal const int AbiVersion = 1;

    /// <summary>Why the GPU backend is not in use, when it is not (no library, another version, no device).</summary>
    public static string? Unavailable { get; private set; }
    [LibraryImport(Lib)] internal static partial nint amqm_create(int maxModels, long stagingBytes, long outBytes);
    [LibraryImport(Lib)] internal static partial void amqm_destroy(nint pool);
    [LibraryImport(Lib)] internal static partial nint amqm_staging(nint pool, int half);
    [LibraryImport(Lib)] internal static partial nint amqm_output(nint pool, int half);
    [LibraryImport(Lib)] internal static partial int amqm_smem_optin(nint pool);
    [LibraryImport(Lib)] internal static partial int amqm_stream_priority(nint pool, out int priority, out int greatest);
    [LibraryImport(Lib)] internal static partial long amqm_device_bytes(nint pool);
    [LibraryImport(Lib)] internal static partial int amqm_define(nint pool, int slot, int layers, int* widths, int* acts, float* parameters, int replayCap);
    [LibraryImport(Lib)] internal static partial int amqm_free(nint pool, int slot);
    [LibraryImport(Lib)] internal static partial int amqm_read(nint pool, int slot, float* parameters);
    [LibraryImport(Lib)] internal static partial int amqm_read_moments(nint pool, int slot, float* m, float* v);
    [LibraryImport(Lib)] internal static partial int amqm_tick(nint pool, int half, int nTiles, int tileRows, int smemW, int stageFloats, long tilesOff,
        int nObserve, long obsOff, int nTrain, long trainOff, int trainSmemBytes);
    [LibraryImport(Lib)] internal static partial int amqm_wait(nint pool);
    [LibraryImport(Lib)] internal static partial int amqm_sync(nint pool);

    private static readonly Lazy<bool> Probe = new(() =>
    {
        if (Environment.GetEnvironmentVariable("AMQL_GPU") is "0" or "off")
        {
            return false;
        }
        try
        {
            int abi;
            try
            {
                abi = amqm_abi_version();
            }
            catch (EntryPointNotFoundException)
            {
                abi = 0;   // a library from before the version existed
            }
            if (abi != AbiVersion)
            {
                // a stale library left by a failed build, or one from another checkout: its calls would not match ours
                Unavailable = $"{Lib} speaks interface version {abi}, this build {AbiVersion}: micromodels run on the CPU (rebuild native/amql_micro)";
                Console.Error.WriteLine($"micromodels: {Unavailable}");
                return false;
            }
            if (amqm_available() != 1)
            {
                Unavailable = "no CUDA device";
                return false;
            }
            return true;
        }
        catch (DllNotFoundException)
        {
            Unavailable = $"{Lib} not found";
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            Unavailable = $"{Lib} lacks an export this build needs";
            return false;
        }
        catch (BadImageFormatException)
        {
            return false;
        }
    });

    /// <summary>Whether the native micromodel backend is loaded and sees a device (AMQL_GPU=0 turns it off).</summary>
    public static bool Available => Probe.Value;

    internal static void Check(int rc, string what)
    {
        if (rc != 0)
        {
            throw new InvalidOperationException($"micromodel GPU {what} failed (code {rc}).");
        }
    }
}
