using System.Text.Json.Nodes;

namespace Amql.Server;

/// <summary>
/// The last hour, a minute at a time (<c>history</c> in <c>GET /amql/status</c>): requests finished, tokens written, and
/// the mean of what was sampled of the requests in flight and the GPU's and CPU's use. It is kept here, not in the page or the
/// app that shows it, so one opened later still has the hour before it.
/// </summary>
internal sealed class MinuteHistory
{
    public const int Minutes = 60;

    private struct Bucket
    {
        public long Minute;
        public int Requests, Failures;
        public long CompletionTokens;
        public Mean Active, Gpu, Cpu;
    }

    private struct Mean
    {
        private double _sum;
        private int _count;

        public void Add(double? value)
        {
            if (value is { } v)
            {
                _sum += v;
                _count++;
            }
        }

        public readonly double? Value => _count == 0 ? null : Math.Round(_sum / _count, 1);
    }

    private readonly Bucket[] _ring = new Bucket[Minutes];
    private readonly object _gate = new();

    public void Finished(DateTime utc, long completionTokens, bool failed)
    {
        lock (_gate)
        {
            ref var b = ref At(utc);
            b.Requests++;
            b.Failures += failed ? 1 : 0;
            b.CompletionTokens += completionTokens;
        }
    }

    public void Sampled(DateTime utc, int active, double? gpuPercent, double? cpuPercent)
    {
        lock (_gate)
        {
            ref var b = ref At(utc);
            b.Active.Add(active);
            b.Gpu.Add(gpuPercent);
            b.Cpu.Add(cpuPercent);
        }
    }

    // The bucket of a minute, emptied when it last held an earlier one.
    private ref Bucket At(DateTime utc)
    {
        long minute = utc.Ticks / TimeSpan.TicksPerMinute;
        ref var b = ref _ring[minute % Minutes];
        if (b.Minute < minute)
        {
            b = new Bucket { Minute = minute };
        }
        return ref b;
    }

    /// <summary>One array a figure, oldest minute first; the last entry is the minute <paramref name="utc"/> is in.
    /// Means are null for a minute in which nothing was sampled.</summary>
    public JsonObject ToJson(DateTime utc)
    {
        long last = utc.Ticks / TimeSpan.TicksPerMinute;
        var rows = new Bucket[Minutes];
        lock (_gate)
        {
            for (int i = 0; i < Minutes; i++)
            {
                long minute = last - (Minutes - 1) + i;
                var b = _ring[minute % Minutes];
                rows[i] = b.Minute == minute ? b : default;
            }
        }
        JsonArray Column(Func<Bucket, JsonNode?> pick) => new(rows.Select(pick).ToArray());
        return new JsonObject
        {
            ["minute"] = new DateTime(last * TimeSpan.TicksPerMinute, DateTimeKind.Utc).ToString("O"),
            ["requests"] = Column(b => b.Requests),
            ["failures"] = Column(b => b.Failures),
            ["completion_tokens"] = Column(b => b.CompletionTokens),
            ["active"] = Column(b => b.Active.Value),
            ["gpu_percent"] = Column(b => b.Gpu.Value),
            ["cpu_percent"] = Column(b => b.Cpu.Value),
        };
    }
}
