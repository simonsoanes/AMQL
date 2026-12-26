using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Server;

/// <summary>
/// The machine the server runs on, for a monitor elsewhere (<c>GET /amql/system</c>): the host's CPU use and
/// memory, each NVIDIA GPU as nvidia-smi reports it, this process's share, and the model store's disk. A monitor
/// on another machine cannot run nvidia-smi here, so the server does it, at most once every two seconds whatever
/// the number of monitors; the CPU is measured between two calls (null on the first).
/// </summary>
internal static class HostSampler
{
    private static readonly SemaphoreSlim Gate = new(1, 1);
    private static readonly TimeSpan GpuEvery = TimeSpan.FromSeconds(2);
    private static (ulong Idle, ulong Total)? _lastCpu;
    private static double? _cpuPercent;
    private static DateTime _lastCpuAt;
    private static JsonArray? _gpus;
    private static long? _processGpuBytes;
    private static DateTime _gpusAt;
    private static bool _noSmi;

    public static async Task<JsonObject> SampleAsync(ServerSettings settings, CancellationToken cancel)
    {
        await Gate.WaitAsync(cancel);
        try
        {
            SampleCpu();
            if (!_noSmi && DateTime.UtcNow - _gpusAt >= GpuEvery)
            {
                _gpusAt = DateTime.UtcNow;
                (_gpus, _processGpuBytes) = await SampleGpusAsync(cancel);
                _noSmi = _gpus is null && !cancel.IsCancellationRequested;
            }
            var (total, available) = Memory();
            using var self = Process.GetCurrentProcess();
            var o = new JsonObject
            {
                ["host"] = Environment.MachineName,
                ["os"] = RuntimeInformation.OSDescription,
                ["architecture"] = RuntimeInformation.OSArchitecture.ToString().ToLowerInvariant(),
                ["processors"] = Environment.ProcessorCount,
                ["cpu_percent"] = _cpuPercent is { } c ? Math.Round(c, 1) : null,
                ["memory"] = new JsonObject { ["total_bytes"] = total, ["available_bytes"] = available },
                ["gpus"] = _gpus?.DeepClone() ?? new JsonArray(),
                ["process"] = new JsonObject
                {
                    ["pid"] = Environment.ProcessId,
                    ["working_set_bytes"] = self.WorkingSet64,
                    ["cpu_seconds"] = self.TotalProcessorTime.TotalSeconds,
                    ["gpu_bytes"] = _processGpuBytes,
                },
                ["uptime_seconds"] = (long)(DateTime.Now - self.StartTime).TotalSeconds,
            };
            o["gpu_governor"] = GovernorJson(Amql.Inference.Scheduling.GpuGovernor.Shared.Status());
            if (settings.ModelStore is { } store)
            {
                o["store"] = new JsonObject { ["path"] = store, ["free_bytes"] = ModelStoreRoutes.FreeBytes(store) };
            }
            return o;
        }
        finally
        {
            Gate.Release();
        }
    }

    // What the GPU is being used for, and what training may take of it (docs/gpu-governor.md).
    internal static JsonObject GovernorJson(Amql.Inference.Scheduling.GpuGovernorStatus s) => new()
    {
        ["condition"] = JsonNamingPolicy.SnakeCaseLower.ConvertName(s.Turn.Condition.ToString()),
        ["training_share"] = Math.Round(s.Turn.Share, 3),
        ["training_unit_ms"] = s.Turn.Unit.TotalMilliseconds,
        ["waiting"] = s.Waiting,
        ["answering"] = s.Answering,
        ["speech"] = s.Speech,
        ["future_cache_bytes"] = s.FutureCacheBytes,
        ["room_bytes"] = s.RoomBytes,
        ["held_bytes"] = new JsonObject(s.Held.Select(h => KeyValuePair.Create(JsonNamingPolicy.SnakeCaseLower.ConvertName(h.Key.ToString()), (JsonNode?)h.Value))),
        ["first_token_ms"] = Math.Round(s.FirstTokenMs, 1),
        ["token_slowdown"] = Math.Round(s.Slowdown, 3),
    };

    // ── CPU ─────────────────────────────────────────────────────────────────

    private static void SampleCpu()
    {
        if (DateTime.UtcNow - _lastCpuAt < TimeSpan.FromMilliseconds(500) && _cpuPercent is not null)
        {
            return;
        }
        var now = CpuTimes();
        if (now is { } n && _lastCpu is { } before && n.Total > before.Total)
        {
            double busy = 1 - (n.Idle - before.Idle) / (double)(n.Total - before.Total);
            _cpuPercent = Math.Clamp(busy * 100, 0, 100);
        }
        _lastCpu = now;
        _lastCpuAt = DateTime.UtcNow;
    }

    private static (ulong Idle, ulong Total)? CpuTimes()
    {
        try
        {
            if (OperatingSystem.IsWindows())
            {
                // Kernel time includes idle time.
                return GetSystemTimes(out ulong idle, out ulong kernel, out ulong user) ? (idle, kernel + user) : null;
            }
            if (OperatingSystem.IsLinux())
            {
                string? line = File.ReadLines("/proc/stat").FirstOrDefault(l => l.StartsWith("cpu ", StringComparison.Ordinal));
                if (line is null)
                {
                    return null;
                }
                var f = line.Split(' ', StringSplitOptions.RemoveEmptyEntries).Skip(1)
                    .Select(s => ulong.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out var v) ? v : 0).ToArray();
                // user nice system idle iowait irq softirq steal …: idle and iowait are idle.
                ulong idle = f.Length > 4 ? f[3] + f[4] : f.Length > 3 ? f[3] : 0;
                ulong total = 0;
                for (int i = 0; i < Math.Min(f.Length, 8); i++)
                {
                    total += f[i];
                }
                return (idle, total);
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
        return null;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetSystemTimes(out ulong idle, out ulong kernel, out ulong user);

    // ── memory ──────────────────────────────────────────────────────────────

    internal static (long? Total, long? Available) Memory()
    {
        try
        {
            if (OperatingSystem.IsWindows())
            {
                var status = new MemoryStatusEx { Length = (uint)Marshal.SizeOf<MemoryStatusEx>() };
                if (GlobalMemoryStatusEx(status))
                {
                    return ((long)status.TotalPhys, (long)status.AvailPhys);
                }
            }
            else if (OperatingSystem.IsLinux())
            {
                long total = 0, available = 0;
                foreach (var line in File.ReadLines("/proc/meminfo"))
                {
                    static long Kib(string l) => long.TryParse(l.Split(' ', StringSplitOptions.RemoveEmptyEntries)[1], NumberStyles.Integer,
                        CultureInfo.InvariantCulture, out var v) ? v << 10 : 0;
                    if (line.StartsWith("MemTotal:", StringComparison.Ordinal)) total = Kib(line);
                    else if (line.StartsWith("MemAvailable:", StringComparison.Ordinal)) available = Kib(line);
                }
                return (total, available);
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or IndexOutOfRangeException)
        {
        }
        return (GC.GetGCMemoryInfo().TotalAvailableMemoryBytes, null);
    }

    [StructLayout(LayoutKind.Sequential)]
    private sealed class MemoryStatusEx
    {
        public uint Length;
        public uint MemoryLoad;
        public ulong TotalPhys;
        public ulong AvailPhys;
        public ulong TotalPageFile;
        public ulong AvailPageFile;
        public ulong TotalVirtual;
        public ulong AvailVirtual;
        public ulong AvailExtendedVirtual;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GlobalMemoryStatusEx([In, Out] MemoryStatusEx buffer);

    // ── GPUs ────────────────────────────────────────────────────────────────

    /// <summary>Every GPU nvidia-smi lists, and this process's GPU memory where the driver reports it per process
    /// (not under WDDM); null without nvidia-smi.</summary>
    private static async Task<(JsonArray?, long?)> SampleGpusAsync(CancellationToken cancel)
    {
        var lines = await SmiAsync(cancel, "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits");
        if (lines is null)
        {
            return (null, null);
        }
        var gpus = new JsonArray();
        foreach (var line in lines)
        {
            var f = line.Split(',').Select(s => s.Trim()).ToArray();
            if (f.Length < 7)
            {
                continue;
            }
            long? total = Mib(f[2]), used = Mib(f[3]);
            bool unified = false;
            if (total is null && Memory() is { Total: { } t, Available: { } a })
            {
                // Unified memory (GB10 and the like): the GPU's own memory is "[N/A]"; it has the machine's.
                (total, used, unified) = (t, t - a, true);
            }
            gpus.Add(new JsonObject
            {
                ["index"] = Int(f[0]),
                ["name"] = f[1],
                ["memory_total_bytes"] = total,
                ["memory_used_bytes"] = used,
                ["utilization_percent"] = Int(f[4]),
                ["temperature_c"] = Int(f[5]),
                ["power_watts"] = double.TryParse(f[6], NumberStyles.Float, CultureInfo.InvariantCulture, out var w) ? Math.Round(w, 1) : null,
                ["unified"] = unified,
            });
        }
        long? mine = null;
        foreach (var line in await SmiAsync(cancel, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits") ?? [])
        {
            var f = line.Split(',').Select(s => s.Trim()).ToArray();
            if (f.Length == 2 && int.TryParse(f[0], out int pid) && pid == Environment.ProcessId && Mib(f[1]) is { } bytes)
            {
                mine = (mine ?? 0) + bytes;
            }
        }
        return (gpus, mine);

        static long? Mib(string s) => long.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out var v) ? v << 20 : null;
        static int? Int(string s) => int.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out var v) ? v : null;
    }

    private static async Task<List<string>?> SmiAsync(CancellationToken cancel, params string[] args)
    {
        try
        {
            var psi = new ProcessStartInfo("nvidia-smi")
            {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
            };
            foreach (var a in args)
            {
                psi.ArgumentList.Add(a);
            }
            using var p = Process.Start(psi);
            if (p is null)
            {
                return null;
            }
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancel);
            cts.CancelAfter(TimeSpan.FromSeconds(5));
            var output = p.StandardOutput.ReadToEndAsync(cts.Token);
            _ = p.StandardError.ReadToEndAsync(cts.Token);
            try
            {
                await p.WaitForExitAsync(cts.Token);
            }
            catch (OperationCanceledException)
            {
                try { p.Kill(); } catch (InvalidOperationException) { }
                return null;
            }
            return p.ExitCode == 0
                ? (await output).Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList()
                : null;
        }
        catch (Exception e) when (e is System.ComponentModel.Win32Exception or InvalidOperationException or IOException)
        {
            return null;
        }
    }
}
