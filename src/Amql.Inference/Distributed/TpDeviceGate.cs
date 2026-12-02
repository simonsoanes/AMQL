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

    /// <summary>Takes the lock for device work on this thread.</summary>
    public void Enter()
    {
        _lock.Wait();
        Volatile.Write(ref _holder, Environment.CurrentManagedThreadId);
    }

    /// <summary>Gives the lock back (the thread that entered).</summary>
    public void Exit()
    {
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
