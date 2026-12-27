namespace Amql.Inference.Distributed;

/// <summary>
/// The lock a host's engines take around their device work (amql-server's device gate), as
/// tensor parallelism uses it. A node's shard work takes it around each operation's device
/// calls, as a local model's scheduler does around each of its own; and every wait on a link
/// lets it go first and takes it back after (<see cref="Yield"/>), so that two hosts that each
/// coordinate a model the other is a member of never wait on each other while holding it.
/// <para>Only a thread that took the lock through this gate gives it up in a wait: one that
/// holds the semaphore some other way, or does not hold it at all (a heartbeat), waits as it
/// is. One gate a process, over the one semaphore.</para>
/// </summary>
public sealed class TpDeviceGate
{
    private readonly SemaphoreSlim _lock;
    private int _holder;   // the managed thread that entered through this gate; 0 for none

    public TpDeviceGate(SemaphoreSlim semaphore) => _lock = semaphore;

    /// <summary>The semaphore underneath (what non-batching models wait on directly).</summary>
    public SemaphoreSlim Semaphore => _lock;

    private int _urgent;        // waiters for whom the lock is a matter of latency (speech, transcription)
    private int _urgentHeld;    // such work holding the lock now
    private int _entering;      // threads waiting in Enter
    private long _lastExit;     // when a thread last gave it back through Exit (Stopwatch ticks)
    private long _lastUrgent;   // when such work last gave it back (Stopwatch ticks)

    /// <summary>Takes the lock for device work on this thread. While an urgent waiter is waiting
    /// (<see cref="EnterUrgentAsync"/>) it lets that one go first: a scheduler that gives the lock up
    /// between slices of a long prompt would otherwise take it straight back.</summary>
    public void Enter()
    {
        Interlocked.Increment(ref _entering);
        var since = System.Diagnostics.Stopwatch.GetTimestamp();
        while (Volatile.Read(ref _urgent) > 0 && System.Diagnostics.Stopwatch.GetElapsedTime(since).TotalSeconds < UrgentPatienceSeconds)
        {
            Thread.Sleep(1);
        }
        _lock.Wait();
        Interlocked.Decrement(ref _entering);
        Volatile.Write(ref _holder, Environment.CurrentManagedThreadId);
    }

    /// <summary>Whether a scheduler has the device, waits for it, or gave it back within the last <paramref name="seconds"/>
    /// (between two steps of a reply, that is).</summary>
    public bool ScheduledWithin(double seconds) =>
        Volatile.Read(ref _entering) > 0 || Volatile.Read(ref _holder) != 0 || (Volatile.Read(ref _lastExit) is var t and not 0 &&
            System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalSeconds < seconds);

    /// <summary>How long <see cref="Enter"/> stands aside for urgent waiters at most.</summary>
    public const double UrgentPatienceSeconds = 10;

    /// <summary>Takes the semaphore for work whose caller is waiting on its latency (speech, a
    /// transcript): <see cref="Enter"/> stands aside while it waits. Released on the semaphore
    /// itself, as a model that waits on it directly does.</summary>
    public async Task EnterUrgentAsync(CancellationToken cancel)
    {
        Interlocked.Increment(ref _urgent);
        try
        {
            await _lock.WaitAsync(cancel);
        }
        finally
        {
            Interlocked.Decrement(ref _urgent);
        }
        Interlocked.Increment(ref _urgentHeld);
    }

    /// <summary>Gives back the semaphore taken by <see cref="EnterUrgentAsync"/>.</summary>
    public void ExitUrgent()
    {
        Volatile.Write(ref _lastUrgent, System.Diagnostics.Stopwatch.GetTimestamp());
        Interlocked.Decrement(ref _urgentHeld);
        _lock.Release();
    }

    /// <summary>Whether urgent work is waiting, holds the lock, or gave it back within the last <paramref name="seconds"/>:
    /// while it does, a long prompt is read in shorter turns.</summary>
    public bool UrgentWithin(double seconds) =>
        Volatile.Read(ref _urgent) > 0 || Volatile.Read(ref _urgentHeld) > 0 || (Volatile.Read(ref _lastUrgent) is var t and not 0 &&
            System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalSeconds < seconds);

    /// <summary>Gives the lock back (the thread that entered).</summary>
    public void Exit()
    {
        Volatile.Write(ref _lastExit, System.Diagnostics.Stopwatch.GetTimestamp());
        Volatile.Write(ref _holder, 0);
        _lock.Release();
    }

    /// <summary>Whether this thread holds the lock through this gate.</summary>
    public bool HeldHere => Volatile.Read(ref _holder) == Environment.CurrentManagedThreadId;

    /// <summary>For a wait on a link: lets the lock go when this thread holds it, and takes it
    /// back when the result is disposed; nothing otherwise.</summary>
    public Yielded Yield()
    {
        if (!HeldHere)
        {
            return default;
        }
        Exit();
        return new Yielded(this);
    }

    /// <summary>A lock given up for a wait; disposing takes it back.</summary>
    public readonly struct Yielded(TpDeviceGate? gate) : IDisposable
    {
        public void Dispose() => gate?.Enter();
    }

    /// <summary>Runs device work under the lock.</summary>
    public T Run<T>(Func<T> work)
    {
        Enter();
        try
        {
            return work();
        }
        finally
        {
            Exit();
        }
    }
}
