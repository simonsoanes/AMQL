using System.Diagnostics;
using Amql.Inference;

namespace Amql.Cli;

/// <summary>
/// Keeps a drafter run inside the machine's memory (<c>drafter train --card-limit-gb N [--min-host-gb M]</c>): on
/// Windows the driver spills video memory into system memory instead of failing, and the whole machine slows to a
/// crawl. Before the run loads anything, <see cref="CheckBeforeLoad"/> refuses when another AMQL process is running,
/// when the card already holds more than the desktop's usual use (another model may be loaded), when what it holds plus
/// the run's <c>--gpu-memory</c> cap would pass the limit, or when the host has less free memory than the run needs.
/// While the run lives, the guard reads the whole card's and the host's memory every few seconds; past the card limit
/// or under the host floor it calls <see cref="Breach"/>: before training that ends the process (nothing to save),
/// once training runs the caller points it at the run's pause, which writes the state at the next step boundary.
/// </summary>
internal sealed class DrafterMemoryGuard : IDisposable
{
    /// <summary>What the card may hold before the run starts, others' use, as the driver counts it: an idle desktop with
    /// a browser and Studio open read 6.0 GB by nvidia-smi on 2027-01-01 (1.6 GB by the CUDA runtime's figure).</summary>
    public const double OthersMaxGb = 8;

    private readonly Timer _timer;
    private readonly long _cardLimit, _hostFloor;
    private readonly Action<string> _log;
    private int _breached;

    /// <summary>Called once, from the guard's timer, on the first breach.</summary>
    public Action Breach { get; set; }

    public DrafterMemoryGuard(double cardLimitGb, double hostFloorGb, Action<string> log, TimeSpan? every = null)
    {
        _cardLimit = Gb(cardLimitGb);
        _hostFloor = Gb(hostFloorGb);
        _log = log;
        Breach = () =>
        {
            log("guard:      stopping the process before training: nothing to save");
            Environment.Exit(3);
        };
        var period = every ?? TimeSpan.FromSeconds(5);
        _timer = new Timer(_ => Check(), null, period, period);
    }

    private static long Gb(double gb) => (long)(gb * (1L << 30));

    private static string G(long bytes) => $"{bytes / (double)(1L << 30):F1} GiB";

    /// <summary>The whole card's memory in use, whatever process holds it, and its size: the driver's figure (nvidia-smi,
    /// as Windows' own counters see it), or, where that cannot be read, the CUDA runtime's, which on 2027-01-01 read about
    /// 4.5 GB under it on the same card, so a limit against it is looser than it looks.</summary>
    private static (long Used, long Total, string By) Card()
    {
        if (Smi() is { } s)
        {
            return (s.Used, s.Total, "driver");
        }
        var (free, total) = GpuEngine.RawDeviceMemory();
        return (total - free, total, "CUDA");
    }

    /// <summary>nvidia-smi's used and total memory of the card the run uses (the first visible one), or null.</summary>
    private static (long Used, long Total)? Smi()
    {
        try
        {
            string index = (Environment.GetEnvironmentVariable("CUDA_VISIBLE_DEVICES") ?? "0").Split(',')[0].Trim();
            using var p = Process.Start(new ProcessStartInfo("nvidia-smi", $"--query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i {(index.Length > 0 ? index : "0")}")
            {
                RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true,
            });
            if (p is null)
            {
                return null;
            }
            string line = p.StandardOutput.ReadLine() ?? "";
            if (!p.WaitForExit(5000))
            {
                p.Kill();
                return null;
            }
            var parts = line.Split(',');
            return p.ExitCode == 0 && parts.Length == 2 && long.TryParse(parts[0].Trim(), out long used) && long.TryParse(parts[1].Trim(), out long total)
                ? (used << 20, total << 20)
                : null;
        }
        catch (Exception e) when (e is System.ComponentModel.Win32Exception or InvalidOperationException)
        {
            return null;   // no nvidia-smi on the path
        }
    }

    /// <summary>Other AMQL processes on this machine (a model each, perhaps), by id.</summary>
    public static IReadOnlyList<string> OtherAmqlProcesses()
    {
        int self = Environment.ProcessId;
        return [.. new[] { "amql-cli", "amql-server", "amql-gui" }
            .SelectMany(n => Process.GetProcessesByName(n))
            .Where(p => p.Id != self)
            .Select(p => $"{p.ProcessName} {p.Id}")];
    }

    /// <summary>Refuses (throws <see cref="CliException"/>) a run that would not fit; logs what it found. A GUI process
    /// is named but not refused: it holds no model unless one is opened in it, which the card's use shows.</summary>
    public static void CheckBeforeLoad(double cardLimitGb, double minHostGb, Action<string> log)
    {
        var (used, total, by) = Card();
        long hostFree = GpuEngine.HostMemoryAvailable();
        var others = OtherAmqlProcesses();
        long cap = DeviceBudget.Cap ?? throw new CliException("--card-limit-gb needs --gpu-memory: the run's own share of the card");
        log($"guard:      card {G(used)} of {G(total)} in use before loading (by the {by}'s count), cap {G(cap)}, limit {cardLimitGb} GiB; host {G(hostFree)} free, " +
            $"{minHostGb} GiB needed{(others.Count > 0 ? $"; other AMQL processes: {string.Join(", ", others)}" : "")}");
        var blocking = others.Where(o => !o.StartsWith("amql-gui", StringComparison.Ordinal)).ToList();
        if (blocking.Count > 0)
        {
            throw new CliException($"guard: another AMQL process is running ({string.Join(", ", blocking)}): one model load at a time");
        }
        if (used > Gb(OthersMaxGb))
        {
            throw new CliException($"guard: the card already holds {G(used)}, more than the desktop's {OthersMaxGb} GiB: another model may be loaded");
        }
        if (used + cap > Gb(cardLimitGb))
        {
            throw new CliException($"guard: {G(used)} in use and a {G(cap)} cap would pass the {cardLimitGb} GiB limit: lower --gpu-memory");
        }
        if (hostFree < Gb(minHostGb))
        {
            throw new CliException($"guard: the host has {G(hostFree)} free, less than the {minHostGb} GiB the run needs without paging");
        }
    }

    private void Check()
    {
        if (Volatile.Read(ref _breached) != 0)
        {
            return;
        }
        string? why = null;
        try
        {
            var (used, _, _) = Card();
            long host = GpuEngine.HostMemoryAvailable();
            if (used > _cardLimit)
            {
                why = $"the card holds {G(used)}, past the {G(_cardLimit)} limit";
            }
            else if (host > 0 && host < _hostFloor)
            {
                why = $"the host has {G(host)} free, under the {G(_hostFloor)} floor";
            }
        }
        catch (Exception e)
        {
            why = $"the memory could not be read ({e.Message})";
        }
        if (why is not null && Interlocked.Exchange(ref _breached, 1) == 0)
        {
            _log($"guard:      {why}{(OtherAmqlProcesses() is { Count: > 0 } o ? $" (other AMQL processes: {string.Join(", ", o)})" : "")}");
            Breach();
        }
    }

    public void Dispose() => _timer.Dispose();
}
