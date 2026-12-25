using Amql.Inference;

namespace Amql.Server;

// ── Guest turns: device work of another kind (a bake's training) between the batch's iterations ──────────
//
// The batch thread takes the device gate around each of its device calls, and between two of them the engine may
// hold state the next one reads (a step's logits, a batch half built). Work of another owner on the same engine
// therefore never runs between two of those calls: it runs between two iterations of the batch loop, when the
// scheduler holds nothing on the device but its sequences. The loop holds the iteration lock for the whole of an
// iteration (not while it sleeps waiting for a request), and a guest takes the same lock, then the gate.
//
// Between two iterations the replies still read the last step in place: its logits (and a memory's hidden state) sit
// in the engine's host buffers until the next iteration samples from them, and a guest's own step writes the same
// buffers. So before a guest's work every reply the scheduler holds copies what it reads (GenerationRun.Detach), and
// its next token is chosen from exactly what its own step gave.
//
// Neither starves the other: when a guest is waiting, the batch thread lets it in before its next iteration; when
// the scheduler has work, a guest waits after its turn until the batch has run at least one more iteration and for
// long enough that the guest's share of the device time stays at most its share (GuestTurn's share; a bake's is
// --dynamic-bake-share, 0.2 by default): a turn of t seconds is followed by t × (1 − share) / share of the batch's.
// Idle, the guest runs back to back.

internal sealed partial class BatchScheduler
{
    // Held by the batch thread for each iteration, and by a guest for its turn.
    private readonly SemaphoreSlim _iteration = new(1, 1);
    private readonly object _turns = new();
    private int _guestsWaiting;
    private long _guestTurns, _iterations, _trainingTicks;
    private volatile bool _busy;
    private volatile int _iterationOwner;   // the thread that holds the iteration lock (0: none), so a turn inside a turn does not wait for itself
    private List<Job>? _running;   // the batch loop's active replies, read by a guest only while it holds the iteration lock

    /// <summary>The longest one side waits for the other before it goes on anyway (a guard, never the rule).</summary>
    internal static readonly TimeSpan TurnPatience = TimeSpan.FromSeconds(30);

    /// <summary>Guest turns run and batch iterations run since the start (for tests and status).</summary>
    internal (long Guest, long Iterations) TurnCounts => (Interlocked.Read(ref _guestTurns), Interlocked.Read(ref _iterations));

    /// <summary>
    /// Runs <paramref name="work"/> on the device between two of the batch's iterations, under the device gate, on
    /// the calling thread. When requests are running or waiting, returns only once the batch has run an iteration
    /// after it, so a caller that takes turn after turn gives the batch every other one. Throws
    /// <see cref="ObjectDisposedException"/> once the scheduler has stopped. Training's turns
    /// (<paramref name="training"/>) first wait while the GPU governor keeps batch work from the device (any request
    /// open, unless <c>--training-share</c> is set), and go on as soon as it lets it. <paramref name="stop"/> ends the
    /// wait and the turn runs: a stopped run's last turn frees its LoRA and scratch from the engine, and its other
    /// turns check the stop themselves before they ask for one.
    /// </summary>
    internal void GuestTurn(Action work, double share = 1.0, bool training = false, CancellationToken stop = default)
    {
        if (training)
        {
            WaitForReplies(stop);
        }
        GuestTurnNow(work, share);
    }

    private void WaitForReplies(CancellationToken stop)
    {
        if (Governor.Options.ShareWithReplies)
        {
            return;
        }
        // Every model's requests in the process count, as for any batch work; polled, as a guest holds no pacer.
        while (Governor.Next().Paused && !_waiting.IsAddingCompleted && !stop.IsCancellationRequested)
        {
            stop.WaitHandle.WaitOne(TimeSpan.FromMilliseconds(10));
        }
    }

    private void GuestTurnNow(Action work, double share) => Guest(() => Device(() =>
    {
        long start = System.Diagnostics.Stopwatch.GetTimestamp();
        using var beside = Governor.BatchRunning();   // tokens beside it are not the batch's own pace
        try
        {
            work();
            return 0;
        }
        finally
        {
            // The iteration lock also covers admission and release on the scheduler thread.
            _trainingTicks += System.Diagnostics.Stopwatch.GetTimestamp() - start;
        }
    }), share);

    /// <summary>
    /// Frees a LoRA loaded beside the weights once nothing runs it, between two of the batch's iterations: the kept
    /// sequences that ran it are released first (they are kept for the same LoRA only, so no later request takes
    /// them); a reply running or waiting with it, or any other sequence the engine holds with it, leaves it loaded and
    /// the answer false, to be asked again once that reply has ended. True when it is freed, or the scheduler has
    /// stopped (the engine goes with the model).
    /// </summary>
    internal bool UnloadLora(DeviceLora lora)
    {
        if (_waiting.IsAddingCompleted)
        {
            return true;
        }
        bool freed = false;
        try
        {
            Guest(() =>
            {
                foreach (var seq in _free.Where(s => ReferenceEquals(GpuEngine.LoraOf(s), lora)).ToList())
                {
                    Evict(seq, "its dynamic adapter is unloaded", page: false);
                }
                bool used = (_running ?? []).Concat(_awaitingRoom).Append(_deferred).Concat(_waiting)
                    .Any(j => j is not null && ReferenceEquals(j.Run.Lora, lora));
                if (!used)
                {
                    freed = Device(() =>
                    {
                        try
                        {
                            _engine.FreeLora(lora);
                            return true;
                        }
                        catch (InvalidOperationException)
                        {
                            return false;   // a sequence still runs it
                        }
                    });
                }
            }, 1.0);
        }
        catch (ObjectDisposedException)
        {
            return true;
        }
        return freed;
    }

    /// <summary>
    /// The turn in which new weights go into the engine: under the iteration lock as a guest's is, then the device
    /// gate. The gate alone keeps the batch thread's device calls out, but between two of them it goes on choosing
    /// kept sequences and returning finished ones, and a swap that landed there let a request just being admitted go
    /// on from a kept state of the old weights. Between two iterations nothing is being admitted or returned, and the
    /// batch thread drops what it kept (<see cref="DropAfterWeightSwap"/>) before it does either again. A caller that
    /// holds the iteration lock already (a guest's turn) runs it there; a scheduler that has stopped has no batch
    /// thread to keep out.
    /// </summary>
    private T WeightTurn<T>(Func<T> put)
    {
        if (_iterationOwner == Environment.CurrentManagedThreadId || _waiting.IsAddingCompleted)
        {
            return Device(put);
        }
        T result = default!;
        Guest(() => result = Device(put), 1.0);
        return result;
    }

    // A guest's turn: work (which takes the device gate itself, around each device call) under the iteration lock.
    private void Guest(Action work, double share)
    {
        if (_waiting.IsAddingCompleted)
        {
            throw new ObjectDisposedException(nameof(BatchScheduler), "the model's batch scheduler has stopped");
        }
        Interlocked.Increment(ref _guestsWaiting);
        bool entered = false;
        try
        {
            _iteration.Wait();
            entered = true;
        }
        finally
        {
            if (!entered)
            {
                Interlocked.Decrement(ref _guestsWaiting);
            }
        }
        var took = System.Diagnostics.Stopwatch.StartNew();
        try
        {
            _iterationOwner = Environment.CurrentManagedThreadId;
            DetachReplies();
            work();
        }
        finally
        {
            _iterationOwner = 0;
            _iteration.Release();
            lock (_turns)
            {
                Interlocked.Decrement(ref _guestsWaiting);
                Interlocked.Increment(ref _guestTurns);
                Monitor.PulseAll(_turns);
            }
        }
        // The batch's turn, when it has anything to run: one iteration at least, and the time the share leaves it.
        var owed = share >= 1.0 ? TimeSpan.Zero : took.Elapsed * ((1.0 - share) / Math.Max(share, 0.01));
        var since = System.Diagnostics.Stopwatch.StartNew();
        lock (_turns)
        {
            long seen = Interlocked.Read(ref _iterations);
            var patience = TurnPatience + owed;
            while (Busy && !_waiting.IsAddingCompleted && (Interlocked.Read(ref _iterations) == seen || since.Elapsed < owed))
            {
                var left = patience - since.Elapsed;
                if (left <= TimeSpan.Zero)
                {
                    break;
                }
                var wait = Interlocked.Read(ref _iterations) == seen ? left : owed - since.Elapsed;
                Monitor.Wait(_turns, wait < TimeSpan.FromMilliseconds(20) ? (wait > TimeSpan.Zero ? wait : TimeSpan.FromMilliseconds(1)) : TimeSpan.FromMilliseconds(20));
            }
        }
    }

    // Under the iteration lock: every reply the scheduler holds keeps its own copy of the step it has not yet read.
    private void DetachReplies()
    {
        TakeRows((_running ?? []).Concat(_awaitingRoom).Append(_deferred));
    }

    /// <summary>These replies take their own copies of the step they have not yet read: before a guest's work, and before a
    /// prompt is read, since some of an engine's prompt passes (the few rows at a prompt's end, a distributed model's) write
    /// where a step's rows are.</summary>
    private static void TakeRows(IEnumerable<Job?> jobs)
    {
        foreach (var job in jobs)
        {
            try
            {
                job?.Run.Detach();
            }
            catch (ArgumentOutOfRangeException)
            {
                // A row of a step since overwritten by the batch's own: the reply does not read it again.
            }
        }
    }

    // Whether requests are running or waiting.
    private bool Busy => _busy || _waiting.Count > 0;

    // The batch thread, before an iteration: a waiting guest goes first, then the iteration lock is taken.
    private void EnterIteration()
    {
        if (Volatile.Read(ref _guestsWaiting) > 0)
        {
            lock (_turns)
            {
                long seen = Interlocked.Read(ref _guestTurns);
                var until = DateTime.UtcNow + TurnPatience;
                while (Volatile.Read(ref _guestsWaiting) > 0 && Interlocked.Read(ref _guestTurns) == seen)
                {
                    var left = until - DateTime.UtcNow;
                    if (left <= TimeSpan.Zero)
                    {
                        break;
                    }
                    Monitor.Wait(_turns, left < TimeSpan.FromMilliseconds(100) ? left : TimeSpan.FromMilliseconds(100));
                }
            }
        }
        _iteration.Wait();
        _iterationOwner = Environment.CurrentManagedThreadId;
    }

    // The batch thread, after an iteration: whether it still has replies running; one more iteration counted.
    private void ExitIteration(bool running)
    {
        _busy = running;
        _iterationOwner = 0;
        _iteration.Release();
        lock (_turns)
        {
            Interlocked.Increment(ref _iterations);
            Monitor.PulseAll(_turns);
        }
    }

    // The batch thread, idle: waits for a request without holding the iteration lock, so a guest runs meanwhile.
    private bool TakeIdle(out Job job, int timeout)
    {
        _busy = false;
        _iterationOwner = 0;
        _iteration.Release();
        try
        {
            return _waiting.TryTake(out job!, timeout) && job.Claim();   // else it was given up while it waited
        }
        finally
        {
            EnterIteration();
        }
    }
}
