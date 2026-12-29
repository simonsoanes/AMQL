using System.Diagnostics;

namespace Amql.Inference.Scheduling;

// ── The GPU's resource governor (docs/gpu-governor.md) ────────────────────────────────────────────────────────
//
// Three kinds of work share a GPU: speech, where a pause is heard; replies, where someone is reading; and batch work
// (training), which only has to finish. The first two tell the governor what they are doing and what memory they will
// still need. Batch work asks it, at each of its execution boundaries, how much of the device it may use next. The
// governor decides and never touches the device: CUDA stream priority orders work that is waiting, but does not stop a
// kernel that has started, so what keeps the device responsive is that batch work queues a little at a time.

/// <summary>What a piece of foreground work is, by how much its latency matters.</summary>
public enum GpuWork { Speech, Interactive }

/// <summary>What the device is being used for, as batch work must adapt to it.</summary>
public enum GpuCondition { Idle, Light, LatencySensitive, LongPrompt, Speech, MemoryPressure, Publishing, Replies }

/// <summary>Memory set aside, or held, for something other than a request's KV cache.</summary>
public enum GpuHold { Publication, TrainingActivations, OptimizerState }

/// <summary>What batch work may do next.</summary>
/// <param name="Share">The share of the time it may keep the device busy; 0 is wait.</param>
/// <param name="Unit">The device time it may queue before it drains and asks again.</param>
/// <param name="ReleaseMemory">Hand back what can be handed back (cached blocks, state that can live on the host).</param>
public readonly record struct GpuTurn(GpuCondition Condition, double Share, TimeSpan Unit, bool ReleaseMemory)
{
    public bool Paused => Share <= 0;
}

/// <summary>The governor's limits.</summary>
public sealed record GpuGovernorOptions
{
    /// <summary>
    /// False (the default): batch work waits while any request is open, from its arrival to its last token, and goes on
    /// the moment the last one ends; <see cref="MaxPauseSeconds"/> does not apply. True: it runs beside them, taking
    /// up to <see cref="MaxShare"/> of the device's time.
    /// </summary>
    public bool ShareWithReplies { get; init; }

    /// <summary>The most of the device's time batch work takes while replies run, with <see cref="ShareWithReplies"/>.</summary>
    public double MaxShare { get; init; } = 0.5;

    /// <summary>The least it is cut to for latency.</summary>
    public double MinShare { get; init; } = 0.02;

    /// <summary>How much slower a token may come than with no batch work, before batch work is cut.</summary>
    public double Slowdown { get; init; } = 1.25;

    /// <summary>A bound on the time between a reply's tokens, in milliseconds; 0 is none (only <see cref="Slowdown"/>).</summary>
    public double TokenTargetMs { get; init; }

    /// <summary>A bound on the time to a short prompt's first token, in milliseconds; 0 is none.</summary>
    public double FirstTokenTargetMs { get; init; }

    /// <summary>A prompt with at least this many tokens to read stops batch work while it is read.</summary>
    public int LongPromptTokens { get; init; } = 4096;

    /// <summary>The longest a stream of long prompts or speech keeps batch work from one small unit; 0 is no limit.
    /// Memory pressure and publication are not subject to it.</summary>
    public double MaxPauseSeconds { get; init; } = 30;

    /// <summary>Device time queued at once with nothing else running: what an arriving request waits for at most.</summary>
    public double IdleUnitMs { get; init; } = 100;
    public double LightUnitMs { get; init; } = 40;
    public double SmallUnitMs { get; init; } = 10;

    /// <summary>How long after speech ends the device is still kept for it: the gap between two pieces of one reply.</summary>
    public double SpeechQuietSeconds { get; init; } = 0.3;
}

/// <summary>Decides how much of a GPU batch work may use, from what the foreground work on it needs. Thread-safe.</summary>
public sealed class GpuGovernor
{
    /// <summary>The process's governor (one GPU a process).</summary>
    public static GpuGovernor Shared { get; } = new();

    private readonly object _lock = new();
    private readonly Func<double> _now;   // seconds
    private readonly HashSet<GpuDemand> _demands = new();
    private readonly Dictionary<GpuHold, long> _holds = new();
    private readonly double[] _alone = new double[8], _overall = new double[8];   // seconds a token, by log2 of the rows
    private int _publishing, _batchRunning, _changes;
    private double _share = 0.1, _adjusted = double.NegativeInfinity, _batchEnded = double.NegativeInfinity, _speechEnded = double.NegativeInfinity;
    private double _freeAt = double.NegativeInfinity, _firstToken, _slowdown = 1;
    private long _free = long.MaxValue;
    private bool _pressed, _late;

    public GpuGovernor(Func<double>? seconds = null) => _now = seconds ?? (() => Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency);

    public GpuGovernorOptions Options { get; set; } = new();

    /// <summary>Device memory free now, and what must stay free for active work; null where memory is not limited.</summary>
    public Func<(long Free, long Floor)>? Memory { get; set; }

    /// <summary>Changes whenever batch work should ask again before its unit is up.</summary>
    internal int Changes => Volatile.Read(ref _changes);

    internal bool HasForegroundWork
    {
        get { lock (_lock) return _demands.Count != 0; }
    }

    // ── Foreground work ───────────────────────────────────────────────────────────────────────────────────────

    /// <summary>Foreground work arrives (it may still have to queue); disposed when it ends.</summary>
    public GpuDemand Open(GpuWork work, int promptTokens = 0, long memory = 0)
    {
        lock (_lock)
        {
            var demand = new GpuDemand(this, work) { Unread = promptTokens, Memory = memory, Opened = _now(), Long = promptTokens >= Options.LongPromptTokens };
            _demands.Add(demand);
            Changed();
            return demand;
        }
    }

    internal void Close(GpuDemand demand)
    {
        lock (_lock)
        {
            if (_demands.Remove(demand))
            {
                if (demand.Work == GpuWork.Speech)
                {
                    _speechEnded = _now();
                }
                Changed();
            }
        }
    }

    internal void Update(GpuDemand demand, int? unread = null, long? memory = null, bool answering = false)
    {
        lock (_lock)
        {
            demand.Unread = unread ?? demand.Unread;
            demand.Memory = memory ?? demand.Memory;
            if (answering && !demand.Answering)
            {
                demand.Answering = true;
                demand.Unread = 0;
                double took = _now() - demand.Opened;
                if (!demand.Long)
                {
                    _firstToken = _firstToken <= 0 ? took : 0.7 * _firstToken + 0.3 * took;
                    _late = Options.FirstTokenTargetMs > 0 && _firstToken * 1000 > Options.FirstTokenTargetMs;
                }
            }
            Changed();
        }
    }

    /// <summary>A batch of <paramref name="rows"/> replies got <paramref name="tokensPerRow"/> tokens each over the
    /// last <paramref name="seconds"/>. Compared with the same number of rows when no batch work ran beside them.</summary>
    public void Generated(int rows, double tokensPerRow, double seconds)
    {
        if (rows <= 0 || tokensPerRow <= 0 || seconds <= 0)
        {
            return;
        }
        lock (_lock)
        {
            int k = Math.Min(System.Numerics.BitOperations.Log2((uint)rows), _alone.Length - 1);
            double each = seconds / tokensPerRow, now = _now();
            bool alone = _batchRunning == 0 && _batchEnded <= now - seconds;
            Blend(ref _overall[k], each);
            if (alone)
            {
                Blend(ref _alone[k], each);
            }
            if (now - _adjusted < 0.25)
            {
                return;
            }
            _adjusted = now;
            _slowdown = _alone[k] > 0 ? _overall[k] / _alone[k] : 1;
            bool slow = _slowdown > Options.Slowdown || (Options.TokenTargetMs > 0 && _overall[k] * 1000 > Options.TokenTargetMs) || _late;
            // Cut at once, given back slowly. With nothing yet to compare with, the share stays as it is.
            _share = slow ? _share / 2 : _alone[k] > 0 ? _share + 0.02 : _share;
            _share = Math.Clamp(_share, Options.MinShare, Math.Max(Options.MinShare, Options.MaxShare));
        }
    }

    private static void Blend(ref double mean, double value) => mean = mean <= 0 ? value : 0.8 * mean + 0.2 * value;

    // ── Memory ────────────────────────────────────────────────────────────────────────────────────────────────

    /// <summary>Records memory held or set aside until the result is disposed. A publication also stops batch work.</summary>
    public IDisposable Hold(GpuHold kind, long bytes)
    {
        bytes = Math.Max(0, bytes);
        lock (_lock)
        {
            _holds[kind] = _holds.GetValueOrDefault(kind) + bytes;
            _publishing += kind == GpuHold.Publication ? 1 : 0;
            // Only a publication changes what batch work may do; training's own holds are reported for the status,
            // and waking batch work for them would drain it at every report.
            if (kind == GpuHold.Publication)
            {
                Changed();
            }
        }
        return new Held(() =>
        {
            lock (_lock)
            {
                _holds[kind] -= bytes;
                _publishing -= kind == GpuHold.Publication ? 1 : 0;
                if (kind == GpuHold.Publication)
                {
                    Changed();
                }
            }
        });
    }

    /// <summary>Memory set aside for weights about to be published: kept conversations leave for it too.</summary>
    public long PublicationBytes
    {
        get
        {
            lock (_lock)
            {
                return _holds.GetValueOrDefault(GpuHold.Publication);
            }
        }
    }

    /// <summary>Whether batch work may take <paramref name="bytes"/> more and leave what active work needs.</summary>
    public bool Fits(long bytes)
    {
        lock (_lock)
        {
            return Headroom(fresh: true) >= bytes;
        }
    }

    // Free, less what must stay free, the caches the open requests will still grow into, and a publication's buffers.
    private long Headroom(bool fresh = false)
    {
        if (Memory is null)
        {
            return long.MaxValue;
        }
        double now = _now();
        if (fresh || now - _freeAt > 0.1)
        {
            var (free, floor) = Memory();
            (_free, _freeAt) = (free == long.MaxValue ? free : free - floor, now);
        }
        return _free == long.MaxValue ? _free : _free - _demands.Sum(d => d.Memory) - _holds.GetValueOrDefault(GpuHold.Publication);
    }

    // ── Batch work ────────────────────────────────────────────────────────────────────────────────────────────

    /// <summary>What batch work may do now.</summary>
    public GpuTurn Next()
    {
        lock (_lock)
        {
            return Decide();
        }
    }

    private GpuTurn Decide()
    {
        var o = Options;
        static TimeSpan Ms(double ms) => TimeSpan.FromMilliseconds(ms);
        if (_publishing > 0)
        {
            return new(GpuCondition.Publishing, 0, Ms(o.SmallUnitMs), true);
        }
        // Kept conversations may fill an idle device: they leave when active work asks. Only active work is pressed.
        long room = _demands.Count == 0 ? long.MaxValue : Headroom();
        _pressed = room < (_pressed ? 256L << 20 : 0);
        if (_pressed)
        {
            return new(GpuCondition.MemoryPressure, 0, Ms(o.SmallUnitMs), true);
        }
        if (_now() - _speechEnded < o.SpeechQuietSeconds || _demands.Any(d => d.Work == GpuWork.Speech))
        {
            return new(GpuCondition.Speech, 0, Ms(o.SmallUnitMs), false);
        }
        if (_demands.Any(d => d.Unread >= o.LongPromptTokens))
        {
            return new(GpuCondition.LongPrompt, 0, Ms(o.SmallUnitMs), false);
        }
        if (_demands.Count == 0)
        {
            return new(GpuCondition.Idle, 1, Ms(o.IdleUnitMs), false);
        }
        if (!o.ShareWithReplies)
        {
            return new(GpuCondition.Replies, 0, Ms(o.SmallUnitMs), false);
        }
        // Someone waits for a first token, or tokens come late: less at a time.
        double share = Math.Min(_share, o.MaxShare);
        bool sensitive = _late || _slowdown > o.Slowdown || _demands.Any(d => !d.Answering);
        return new(sensitive ? GpuCondition.LatencySensitive : GpuCondition.Light, share, Ms(sensitive ? o.SmallUnitMs : o.LightUnitMs), false);
    }

    internal double Now => _now();

    internal void BatchStarted()
    {
        lock (_lock)
        {
            _batchRunning++;
        }
    }

    internal void BatchStopped()
    {
        lock (_lock)
        {
            _batchRunning--;
            _batchEnded = _now();
        }
    }

    /// <summary>Marks batch work paced elsewhere (a bake's turns), so tokens beside it are not taken for tokens alone.</summary>
    public IDisposable BatchRunning()
    {
        BatchStarted();
        return new Held(BatchStopped);
    }

    /// <summary>Waits until something changes, at most <paramref name="longest"/>.</summary>
    internal void Await(int seen, TimeSpan longest)
    {
        lock (_lock)
        {
            if (_changes == seen && longest > TimeSpan.Zero)
            {
                Monitor.Wait(_lock, longest);
            }
        }
    }

    private void Changed()
    {
        Interlocked.Increment(ref _changes);
        Monitor.PulseAll(_lock);
    }

    /// <summary>What the governor sees and decides, for a monitor.</summary>
    public GpuGovernorStatus Status()
    {
        lock (_lock)
        {
            long room = Headroom();
            return new GpuGovernorStatus(Decide(),
                _demands.Count(d => !d.Answering && d.Work == GpuWork.Interactive), _demands.Count(d => d.Answering && d.Work == GpuWork.Interactive),
                _demands.Count(d => d.Work == GpuWork.Speech), _demands.Sum(d => d.Memory), room == long.MaxValue ? null : room,
                new Dictionary<GpuHold, long>(_holds), _firstToken * 1000, _slowdown);
        }
    }

    private sealed class Held(Action release) : IDisposable
    {
        private Action? _release = release;
        public void Dispose() => Interlocked.Exchange(ref _release, null)?.Invoke();
    }
}

/// <summary>What the governor sees: requests waiting or being read, answering, speech, the memory their caches will
/// still take, what is left for batch work (null: not limited), and the latencies it steers by.</summary>
public sealed record GpuGovernorStatus(GpuTurn Turn, int Waiting, int Answering, int Speech, long FutureCacheBytes, long? RoomBytes,
    IReadOnlyDictionary<GpuHold, long> Held, double FirstTokenMs, double Slowdown);

/// <summary>One piece of foreground work, from its arrival to its end.</summary>
public sealed class GpuDemand : IDisposable
{
    private readonly GpuGovernor _governor;

    internal GpuDemand(GpuGovernor governor, GpuWork work) => (_governor, Work) = (governor, work);

    internal GpuWork Work { get; }
    internal int Unread;
    internal long Memory;
    internal double Opened;
    internal bool Answering, Long;

    /// <summary>Prompt tokens still to be read.</summary>
    public void Reading(int unread) => _governor.Update(this, unread: unread);

    /// <summary>Device memory it will still take beyond what it holds.</summary>
    public void Needs(long bytes) => _governor.Update(this, memory: Math.Max(0, bytes));

    /// <summary>Its first token is out.</summary>
    public void Answers() => _governor.Update(this, answering: true);

    public void Dispose() => _governor.Close(this);
}
