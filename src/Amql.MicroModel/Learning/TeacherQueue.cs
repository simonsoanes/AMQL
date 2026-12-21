using System.Diagnostics;
using System.Threading.Channels;

namespace Amql.MicroModel.Learning;

/// <summary>
/// A slower, larger model that can say what the micromodel should have output: a language model
/// served by AMQL, a planner, a human, a physics solver. Called off the fast loop.
/// </summary>
public interface IMicroModelTeacher
{
    /// <summary>The label for these features, or null when the teacher declines (the sample is skipped).</summary>
    ValueTask<float[]?> LabelAsync(ReadOnlyMemory<float> features, CancellationToken ct);
}

/// <summary>Limits on asking a teacher.</summary>
public sealed record TeacherOptions
{
    /// <summary>Most requests started per second (a token bucket).</summary>
    public double MaxPerSecond { get; init; } = 4;

    /// <summary>Most requests outstanding at once.</summary>
    public int MaxInFlight { get; init; } = 2;

    /// <summary>Features waiting for a teacher; the oldest are dropped when it is full (the newest states matter most).</summary>
    public int QueueCapacity { get; init; } = 64;

    /// <summary>Weight of a teacher's label in training.</summary>
    public float Weight { get; init; } = 1f;

    /// <summary>A label slower than this is still learned from (it describes the features it was asked about), but counted late.</summary>
    public TimeSpan Timeout { get; init; } = TimeSpan.FromSeconds(30);
}

/// <summary>
/// Asks a teacher about states the micromodel met, asynchronously and within a budget, and hands each
/// label back with the features it was asked about, so the micromodel learns to imitate the teacher
/// while the fast loop never waits for it (DAgger-style: the student acts, the teacher labels the states
/// the student visited). A late label is still correct for its features.
/// </summary>
public sealed class TeacherQueue : IAsyncDisposable
{
    private readonly IMicroModelTeacher _teacher;
    private readonly Action<float[], float[], float> _onLabel;
    private readonly TeacherOptions _o;
    private readonly Channel<float[]> _queue;
    private readonly CancellationTokenSource _stop = new();
    private readonly Task[] _workers;
    private readonly object _bucketGate = new();
    private double _tokens;
    private long _lastRefill = Stopwatch.GetTimestamp();
    private long _offered, _accepted, _labelled, _declined, _failed, _dropped;
    private readonly Queue<double> _latencies = new();

    /// <param name="onLabel">Called with (features, label, weight) from a worker thread.</param>
    public TeacherQueue(IMicroModelTeacher teacher, Action<float[], float[], float> onLabel, TeacherOptions? options = null)
    {
        _teacher = teacher ?? throw new ArgumentNullException(nameof(teacher));
        _onLabel = onLabel ?? throw new ArgumentNullException(nameof(onLabel));
        _o = options ?? new TeacherOptions();
        _tokens = Math.Max(1, _o.MaxPerSecond);
        _queue = Channel.CreateBounded<float[]>(new BoundedChannelOptions(Math.Max(1, _o.QueueCapacity))
        {
            FullMode = BoundedChannelFullMode.DropOldest,
            SingleReader = false,
            SingleWriter = false,
        }, _ => Interlocked.Increment(ref _dropped));
        _workers = Enumerable.Range(0, Math.Max(1, _o.MaxInFlight)).Select(_ => Task.Run(WorkAsync)).ToArray();
    }

    public TeacherOptions Options => _o;

    /// <summary>
    /// Offers a state to the teacher. Copies the features and returns true when the rate allows;
    /// otherwise returns false at once. Never blocks.
    /// </summary>
    public bool Offer(ReadOnlySpan<float> features)
    {
        Interlocked.Increment(ref _offered);
        lock (_bucketGate)
        {
            long now = Stopwatch.GetTimestamp();
            _tokens = Math.Min(Math.Max(1, _o.MaxPerSecond), _tokens + (now - _lastRefill) / (double)Stopwatch.Frequency * _o.MaxPerSecond);
            _lastRefill = now;
            if (_tokens < 1)
            {
                return false;
            }
            _tokens -= 1;
        }
        Interlocked.Increment(ref _accepted);
        return _queue.Writer.TryWrite(features.ToArray());
    }

    /// <summary>What has happened so far.</summary>
    public TeacherStats Stats
    {
        get
        {
            double p50 = double.NaN;
            lock (_latencies)
            {
                if (_latencies.Count > 0)
                {
                    var sorted = _latencies.Order().ToArray();
                    p50 = sorted[sorted.Length / 2];
                }
            }
            return new TeacherStats(Interlocked.Read(ref _offered), Interlocked.Read(ref _accepted), Interlocked.Read(ref _labelled),
                Interlocked.Read(ref _declined), Interlocked.Read(ref _failed), Interlocked.Read(ref _dropped), p50);
        }
    }

    private async Task WorkAsync()
    {
        try
        {
            await foreach (var features in _queue.Reader.ReadAllAsync(_stop.Token))
            {
                long start = Stopwatch.GetTimestamp();
                try
                {
                    using var timeout = CancellationTokenSource.CreateLinkedTokenSource(_stop.Token);
                    timeout.CancelAfter(_o.Timeout);
                    var label = await _teacher.LabelAsync(features, timeout.Token).ConfigureAwait(false);
                    if (label is null)
                    {
                        Interlocked.Increment(ref _declined);
                        continue;
                    }
                    double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    lock (_latencies)
                    {
                        _latencies.Enqueue(ms);
                        while (_latencies.Count > 256)
                        {
                            _latencies.Dequeue();
                        }
                    }
                    _onLabel(features, label, _o.Weight);
                    Interlocked.Increment(ref _labelled);
                }
                catch (OperationCanceledException) when (_stop.IsCancellationRequested)
                {
                    return;
                }
                catch (Exception)
                {
                    // a failed or malformed answer costs one sample, never the loop
                    Interlocked.Increment(ref _failed);
                }
            }
        }
        catch (OperationCanceledException)
        {
        }
    }

    public async ValueTask DisposeAsync()
    {
        _queue.Writer.TryComplete();
        _stop.Cancel();
        try
        {
            await Task.WhenAll(_workers).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
        }
        _stop.Dispose();
    }
}

/// <summary>Counts of a teacher queue.</summary>
public readonly record struct TeacherStats(long Offered, long Accepted, long Labelled, long Declined, long Failed, long Dropped, double LatencyP50Ms);
