namespace Amql.Inference.Scheduling;

/// <summary>
/// Keeps one piece of batch work inside what the <see cref="GpuGovernor"/> allows. The work calls <see cref="Point"/>
/// at every place it could stop (between two kernels, or two layers), on its own thread. Most calls return at once;
/// when the unit is up, or the foreground changes, the device is drained of this work and the thread waits for as long
/// as the governor says. How many points make a unit is learnt from what the last ones took on the device: queueing a
/// kernel takes the host microseconds whatever it costs the GPU.
/// </summary>
public sealed class GpuPacer : IDisposable
{
    private readonly GpuGovernor _governor;
    private readonly CancellationToken _stop;
    private int _points, _every = 1, _seen;
    private double _started;
    private bool _running, _disposed;

    public GpuPacer(GpuGovernor governor, CancellationToken stop = default)
    {
        (_governor, _stop) = (governor, stop);
        Start();
    }

    /// <summary>Called when memory is short, on the work's thread with its work drained: free what can be freed.</summary>
    public Action? ReleaseMemory { get; set; }

    /// <summary>How often a wait looks again with no change signalled (speech's quiet time, free memory); tests set it.</summary>
    internal double PollSeconds { get; init; } = 0.05;

    /// <summary>Seconds spent waiting for foreground work so far.</summary>
    public double WaitedSeconds { get; private set; }

    /// <summary>Times the device was drained, for tests and status.</summary>
    public long Drains { get; private set; }

    /// <summary>A place the work can stop. <paramref name="drain"/> waits for the work queued so far, and no other's.</summary>
    public void Point(Action drain)
    {
        // After the work has ended (a last free or copy), a point would mark batch work running again for good.
        if (_disposed || (++_points < _every && _governor.Changes == _seen))
        {
            return;
        }
        drain();
        Drains++;
        double took = Math.Max(1e-6, _governor.Now - _started);
        Stop();
        var turn = Wait(took);
        // At most double at a time: the next points may cost more than these did.
        _every = (int)Math.Clamp(_points * (turn.Unit.TotalSeconds / took), 1, Math.Max(2.0 * _points, 2));
        _points = 0;
        Start();
    }

    private GpuTurn Wait(double took)
    {
        double began = _governor.Now;
        bool released = false;
        while (true)
        {
            int seen = _governor.Changes;
            var turn = _governor.Next();
            _seen = seen;
            double waited = _governor.Now - began;
            if (turn.ReleaseMemory && !released)
            {
                released = true;
                ReleaseMemory?.Invoke();
                continue;
            }
            // Pressure that ends and comes back within one wait is asked for again.
            released &= turn.ReleaseMemory;
            double most = _governor.Options.MaxPauseSeconds;
            // Without sharing, a stream of long prompts or speech is waited out too, as any request is: inference
            // first, whatever it costs batch work.
            bool mustWait = turn.Condition is GpuCondition.MemoryPressure or GpuCondition.Publishing or GpuCondition.Replies ||
                            (turn.Paused && !_governor.Options.ShareWithReplies);
            double owed = !turn.Paused ? took * (1 - turn.Share) / turn.Share : mustWait || most <= 0 ? double.PositiveInfinity : most;
            if (waited >= owed || _stop.IsCancellationRequested)
            {
                WaitedSeconds += waited;
                return turn;
            }
            // Speech's quiet time and free memory change with no event: look again now and then.
            _governor.Await(seen, TimeSpan.FromSeconds(Math.Clamp(owed - waited, 0.001, PollSeconds)));
        }
    }

    private void Start()
    {
        _started = _governor.Now;
        _running = true;
        _governor.BatchStarted();
    }

    private void Stop()
    {
        if (_running)
        {
            _running = false;
            _governor.BatchStopped();
        }
    }

    /// <summary>The work has ended.</summary>
    public void Dispose()
    {
        _disposed = true;
        Stop();
    }
}
