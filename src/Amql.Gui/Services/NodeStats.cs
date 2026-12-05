using System.Windows.Threading;

namespace Amql.Gui.Services;

/// <summary>
/// One server as the dashboard and the home page see it: this machine's own server or a remote one, sampled every
/// few seconds into a rolling hour of history. Requests are counted into one-minute buckets from the request ids the
/// server reports (so nothing is counted twice), topped up from its request total when more arrived than it lists.
/// Utilisation is the busiest GPU's, or the CPU's where there is no GPU.
/// </summary>
public sealed class NodeStats
{
    public const int WindowMinutes = 60;

    private readonly HashSet<long> _seen = new();
    private readonly long[] _perMinute = new long[WindowMinutes];
    private DateTime _bucketEnd;
    private readonly List<(DateTime At, double? Utilisation, double TokensPerSecond, int Active)> _samples = new();
    private long? _lastTokens;
    private long? _lastRequests;
    private double? _lastCpuSeconds;
    private DateTime _lastAt;

    internal NodeStats(string key, RemoteServer? remote)
    {
        Key = key;
        Remote = remote;
        _bucketEnd = MinuteOf(DateTime.UtcNow);
    }

    public string Key { get; }

    /// <summary>Null for this machine's server.</summary>
    public RemoteServer? Remote { get; }

    public bool IsLocal => Remote is null;

    public string Label => Remote?.Label ?? "This computer";

    public string Address => Remote?.Settings.Url ?? ServerController.Instance.BaseUrl;

    /// <summary>It answered the last poll.</summary>
    public bool Reachable { get; private set; }

    /// <summary>Why it did not answer, or that it is not running.</summary>
    public string? Problem { get; private set; }

    public ServerStatus? Status { get; private set; }

    public HostSystem? Host { get; private set; }

    /// <summary>Busiest GPU's use (or CPU use without a GPU), 0–100; null when unknown.</summary>
    public double? Utilisation { get; private set; }

    public string UtilisationSource { get; private set; } = "GPU";

    public double TokensPerSecond { get; private set; }

    public int Active => Status?.Active.Count ?? 0;

    public long? GpuUsedBytes { get; private set; }

    public long? GpuTotalBytes { get; private set; }

    public string? GpuName { get; private set; }

    public DateTime? LastSampled { get; private set; }

    /// <summary>Requests per minute, oldest first, ending with the current minute.</summary>
    public long[] RequestsPerMinute
    {
        get
        {
            Roll(DateTime.UtcNow);
            return (long[])_perMinute.Clone();
        }
    }

    public long RequestsLastHour => RequestsPerMinute.Sum();

    /// <summary>Means over the samples of the last <paramref name="span"/> (default: the whole hour).</summary>
    public (double? Utilisation, double TokensPerSecond, double Active) Averages(TimeSpan? span = null)
    {
        var since = DateTime.UtcNow - (span ?? TimeSpan.FromMinutes(WindowMinutes));
        var window = _samples.Where(s => s.At >= since).ToList();
        if (window.Count == 0)
        {
            return (null, 0, 0);
        }
        var util = window.Where(s => s.Utilisation is not null).Select(s => s.Utilisation!.Value).ToList();
        return (util.Count == 0 ? null : util.Average(), window.Average(s => s.TokensPerSecond), window.Average(s => s.Active));
    }

    internal async Task PollAsync(bool sampleHost)
    {
        var now = DateTime.UtcNow;
        ServerStatus? status;
        if (Remote is { } remote)
        {
            var client = remote.Client;
            status = await client.GetStatusAsync();
            if (sampleHost)
            {
                var system = await client.GetSystemAsync();
                Host = system.Ok ? system.Value : null;
            }
            Problem = status is null ? "no answer" : null;
        }
        else
        {
            var server = ServerController.Instance;
            status = server.IsRunning ? await ServerClient.ForRunningServer().GetStatusAsync() : null;
            Problem = server.IsRunning ? status is null ? "no status" : null : "not running";
            if (sampleHost)
            {
                var gpu = await SystemInfo.SampleGpuAsync();
                Host = new HostSystem(Environment.MachineName, "", Environment.ProcessorCount, null, (long)SystemInfo.TotalRamBytes, null,
                    gpu is null ? Array.Empty<HostGpu>() : new[] { new HostGpu(0, gpu.Name, gpu.TotalBytes, gpu.UsedBytes, gpu.UtilisationPercent, gpu.TemperatureC, null, gpu.Unified) },
                    server.ProcessId, null, null, null, null, null, null);
            }
        }

        Status = status;
        Reachable = status is not null;
        Roll(now);
        double seconds = (now - _lastAt).TotalSeconds;
        TokensPerSecond = 0;
        double? cpu = null;
        if (status is not null)
        {
            long tokens = status.Models.Sum(m => m.CompletionTokens) + status.Active.Sum(a => (long)a.CompletionTokens);
            if (_lastTokens is { } before && seconds > 0.2)
            {
                TokensPerSecond = Math.Max(0, (tokens - before) / seconds);
            }
            if (_lastCpuSeconds is { } cpuBefore && seconds > 0.2)
            {
                int processors = Host is { Processors: > 0 } h ? h.Processors : Environment.ProcessorCount;
                cpu = Math.Clamp((status.Process.CpuSeconds - cpuBefore) / seconds / processors * 100, 0, 100);
            }
            _lastTokens = tokens;
            _lastCpuSeconds = status.Process.CpuSeconds;

            int fresh = 0;
            foreach (var r in status.Recent.Concat(status.Active))
            {
                if (_seen.Add(r.Id))
                {
                    fresh++;
                    Count(r.Started.ToUniversalTime(), now);
                }
            }
            // More arrived than the server lists: the rest belong to this interval.
            if (_lastRequests is { } lastTotal && status.Totals.Requests - lastTotal > fresh)
            {
                _perMinute[^1] += status.Totals.Requests - lastTotal - fresh;
            }
            _lastRequests = status.Totals.Requests;
            if (_seen.Count > 4000)
            {
                _seen.IntersectWith(status.Recent.Concat(status.Active).Select(r => r.Id));
            }
        }
        else
        {
            _lastTokens = null;
            _lastCpuSeconds = null;
            _lastRequests = null;
        }
        _lastAt = now;

        var busiest = Host?.Gpus.Where(g => g.UtilisationPercent is not null).MaxBy(g => g.UtilisationPercent);
        GpuName = busiest?.Name;
        GpuUsedBytes = Host?.Gpus.Sum(g => g.UsedBytes ?? 0) is > 0 and var used ? used : null;
        GpuTotalBytes = Host?.Gpus.Sum(g => g.TotalBytes ?? 0) is > 0 and var total ? total : null;
        if (busiest is not null)
        {
            Utilisation = busiest.UtilisationPercent;
            UtilisationSource = Host!.Gpus.Count > 1 ? $"busiest of {Host.Gpus.Count} GPUs" : "GPU";
        }
        else
        {
            Utilisation = Host?.CpuPercent ?? cpu;
            UtilisationSource = Host?.CpuPercent is not null ? "host CPU" : "server CPU";
        }
        if (!Reachable && Remote is not null)
        {
            Utilisation = null;
        }
        LastSampled = now;
        _samples.Add((now, Utilisation, TokensPerSecond, Active));
        _samples.RemoveAll(s => now - s.At > TimeSpan.FromMinutes(WindowMinutes));
    }

    private void Count(DateTime startedUtc, DateTime now)
    {
        int index = WindowMinutes - 1 - (int)Math.Floor((MinuteOf(now) - MinuteOf(startedUtc)).TotalMinutes);
        if (index >= 0 && index < WindowMinutes)
        {
            _perMinute[index]++;
        }
    }

    /// <summary>Moves the buckets on so the last is the current minute.</summary>
    private void Roll(DateTime now)
    {
        int shift = (int)(MinuteOf(now) - _bucketEnd).TotalMinutes;
        if (shift <= 0)
        {
            return;
        }
        if (shift >= WindowMinutes)
        {
            Array.Clear(_perMinute);
        }
        else
        {
            Array.Copy(_perMinute, shift, _perMinute, 0, WindowMinutes - shift);
            Array.Clear(_perMinute, WindowMinutes - shift, shift);
        }
        _bucketEnd = MinuteOf(now);
    }

    private static DateTime MinuteOf(DateTime t) => new(t.Ticks - t.Ticks % TimeSpan.TicksPerMinute, DateTimeKind.Utc);
}

/// <summary>
/// Samples every server (this machine's and each remote one) every five seconds for the life of the app, so the
/// dashboard and the home page share one history. <see cref="Updated"/> fires on the UI thread after each round.
/// </summary>
public static class NodeStatsHub
{
    private static readonly Dictionary<string, NodeStats> Live = new(StringComparer.Ordinal);
    private static DispatcherTimer? _timer;
    private static bool _polling;
    private static int _round;

    public static event Action? Updated;

    public static TimeSpan Interval { get; } = TimeSpan.FromSeconds(5);

    /// <summary>This machine first, then the remote servers in their saved order.</summary>
    public static IReadOnlyList<NodeStats> Nodes
    {
        get
        {
            var keys = new List<NodeStats> { Get("local", null) };
            keys.AddRange(RemoteServers.All.Select(r => Get("remote:" + r.Settings.Id, r)));
            foreach (var stale in Live.Keys.Except(keys.Select(n => n.Key)).ToList())
            {
                Live.Remove(stale);
            }
            return keys;
        }
    }

    public static NodeStats? Find(RemoteServer server) => Live.GetValueOrDefault("remote:" + server.Settings.Id);

    /// <summary>Starts sampling (once); later calls do nothing.</summary>
    public static void Start()
    {
        if (_timer is not null)
        {
            return;
        }
        _timer = new DispatcherTimer { Interval = Interval };
        _timer.Tick += async (_, _) => await PollAsync();
        _timer.Start();
        _ = PollAsync();
    }

    public static async Task PollAsync()
    {
        if (_polling)
        {
            return;
        }
        _polling = true;
        try
        {
            // The host (GPU, CPU) every other round: nvidia-smi and /amql/system cost more than /amql/status.
            bool host = _round++ % 2 == 0;
            await Task.WhenAll(Nodes.Select(n => n.PollAsync(host)));
            Updated?.Invoke();
        }
        catch
        {
            // A failing node only shows as unreachable; never take the app down from a timer.
        }
        finally
        {
            _polling = false;
        }
    }

    private static NodeStats Get(string key, RemoteServer? remote)
    {
        if (!Live.TryGetValue(key, out var node) || !ReferenceEquals(node.Remote, remote))
        {
            node = new NodeStats(key, remote);
            Live[key] = node;
        }
        return node;
    }
}
