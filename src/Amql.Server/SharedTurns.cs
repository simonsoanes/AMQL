namespace Amql.Server;

/// <summary>
/// Work that costs little more for several requests than for one: whatever is waiting when the model's turn comes
/// goes through together, up to <paramref name="most"/> in <paramref name="size"/>'s measure (one item always
/// goes, however large). Items are taken in the order they came.
/// </summary>
/// <param name="enter">Takes the model's turn; cancelled when nobody is left waiting for it.</param>
/// <param name="exit">Gives the turn back.</param>
/// <param name="work">Does the work of the items taken, on one thread, inside the turn.</param>
internal sealed class SharedTurns<T>(Func<CancellationToken, Task> enter, Action exit, Action<IReadOnlyList<T>> work, Func<T, int> size, int most)
{
    private sealed record Waiting(T Item)
    {
        public TaskCompletionSource Done { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
    }

    private readonly LinkedList<Waiting> _queue = new();   // and the lock
    private CancellationTokenSource? _entering;
    private bool _running;

    /// <summary>Returns when the item's work is done. A caller that leaves while it waits is taken out of the
    /// queue; once the work has begun it is waited for, since the model must outlive it.</summary>
    public async Task Run(T item, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        var mine = new Waiting(item);
        lock (_queue)
        {
            _queue.AddLast(mine);
            if (!_running)
            {
                _running = true;
                using (ExecutionContext.SuppressFlow())   // the turns belong to no one request
                {
                    _ = Task.Run(Turns);
                }
            }
        }
        using var left = cancel.Register(() =>
        {
            lock (_queue)
            {
                if (!_queue.Remove(mine))
                {
                    return;
                }
                if (_queue.Count == 0)
                {
                    _entering?.Cancel();
                }
            }
            mine.Done.TrySetCanceled(cancel);
        });
        await mine.Done.Task;
    }

    private async Task Turns()
    {
        while (true)
        {
            using var entering = new CancellationTokenSource();
            lock (_queue)
            {
                if (_queue.Count == 0)
                {
                    _running = false;
                    return;
                }
                _entering = entering;
            }
            var turn = new List<Waiting>();
            Exception? failure = null;
            try
            {
                await enter(entering.Token);
                try
                {
                    Take(turn);
                    if (turn.Count > 0)
                    {
                        work(turn.ConvertAll(w => w.Item));
                    }
                }
                finally
                {
                    exit();
                }
            }
            catch (Exception e)
            {
                failure = e;
            }
            lock (_queue)
            {
                _entering = null;
                if (failure is not null && turn.Count == 0 && !entering.IsCancellationRequested)
                {
                    // The turn itself could not be had: nobody waiting would get one.
                    turn.AddRange(_queue);
                    _queue.Clear();
                }
            }
            // After the turn is given back: a caller told it is done may let the model go.
            foreach (var w in turn)
            {
                if (failure is null)
                {
                    w.Done.TrySetResult();
                }
                else
                {
                    w.Done.TrySetException(failure);
                }
            }
        }
    }

    private void Take(List<Waiting> turn)
    {
        lock (_queue)
        {
            _entering = null;
            int taken = 0;
            while (_queue.First is { } next && (turn.Count == 0 || taken + size(next.Value.Item) <= most))
            {
                taken += size(next.Value.Item);
                turn.Add(next.Value);
                _queue.RemoveFirst();
            }
        }
    }
}
