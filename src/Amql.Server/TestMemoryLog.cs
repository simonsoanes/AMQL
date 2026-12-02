using System.Diagnostics;
using System.Globalization;
using Amql.Cluster.Memory;

namespace Amql.Server;

/// <summary>
/// A test hook, not a setting: with <c>AMQL_TEST_MEMORY_LOG_SECONDS</c> set, the server writes one line to
/// standard error every that many seconds with what a leak test needs: the working set and private bytes, the
/// managed heap after a full collection (<see cref="GC.GetTotalMemory(bool)"/>, which forces one, so it is off
/// unless asked), the native buffers Amql.Cluster holds (link buffers and staging, by kind), threads and handles.
/// No route exposes it. Unset, nothing runs.
/// </summary>
internal static class TestMemoryLog
{
    public static IDisposable? Start()
    {
        if (!double.TryParse(Environment.GetEnvironmentVariable("AMQL_TEST_MEMORY_LOG_SECONDS"), NumberStyles.Float, CultureInfo.InvariantCulture,
                out double seconds) || seconds <= 0)
        {
            return null;
        }
        var every = TimeSpan.FromSeconds(seconds);
        return new Timer(_ =>
        {
            try
            {
                Console.Error.WriteLine(Line());
            }
            catch (Exception e)
            {
                Console.Error.WriteLine($"test-memory: {e.Message}");
            }
        }, null, every, every);
    }

    /// <summary>The figures, as one line.</summary>
    public static string Line()
    {
        long managed = GC.GetTotalMemory(forceFullCollection: true);
        using var self = Process.GetCurrentProcess();
        static string Mib(long bytes) => (bytes / (double)(1 << 20)).ToString("F1", CultureInfo.InvariantCulture);
        var (pinnedCount, pinnedBytes) = NativeBuffer.Live(BufferKind.Pinned);
        var (hostCount, hostBytes) = NativeBuffer.Live(BufferKind.Host);
        var (deviceCount, deviceBytes) = NativeBuffer.Live(BufferKind.Device);
        return string.Create(CultureInfo.InvariantCulture,
            $"test-memory: working set {Mib(self.WorkingSet64)} MiB, private {Mib(self.PrivateMemorySize64)} MiB, " +
            $"managed after GC {Mib(managed)} MiB, gen2 collections {GC.CollectionCount(2)}, " +
            $"native buffers pinned {pinnedCount} ({Mib(pinnedBytes)} MiB) host {hostCount} ({Mib(hostBytes)} MiB) device {deviceCount} ({Mib(deviceBytes)} MiB), " +
            $"threads {self.Threads.Count}, handles {self.HandleCount}");
    }
}
