namespace Amql.Inference;

// A phase exclusively owns the pointers it borrows. Reclamation only detaches
// idle sets, never a pointer queued for a GEMM or a fused block.
internal sealed class ImageWeights(Action<Action> turn) : IDisposable
{
    internal readonly Dictionary<string, (nint Device, int Rows, int Cols, float Scale)> Packed = new();
    internal readonly Dictionary<string, (nint Ptr, int Rows, int Cols)> Dense = new();
    internal readonly Dictionary<string, float[]> Vectors = new();
    internal readonly Dictionary<string, bool> Biases = new();
    internal int Count => Packed.Count + Dense.Count;

    public void Dispose()
    {
        foreach (var w in Packed.Values)
            turn(() => CudaShim.FreeNvfp4(w.Device, w.Rows, w.Cols));
        Packed.Clear();
        foreach (var w in Dense.Values)
            turn(() => CudaShim.FreeActivation(w.Ptr));
        Dense.Clear();
        Vectors.Clear();
        Biases.Clear();
    }
}

internal sealed class ImageWeightCache(Action<Action> turn, Func<bool>? canKeep = null) : IDisposable
{
    private readonly object _sync = new();
    private readonly Dictionary<string, ImageWeights> _idle = new();
    private readonly ManualResetEventSlim _ready = new(true);
    private Task _drain = Task.CompletedTask;
    private int _foreground;
    private bool _disposed;

    // Keep extra headroom for activations and other models. If a phase gets
    // tight on memory, its normal streaming path still has the smaller reserve.
    private bool CanKeep() => canKeep?.Invoke() ??
        (CudaShim.TryMemoryInfo(out long free, out long total) && free > Math.Max(4L << 30, total / 4));

    public ImageWeights Rent(string component, CancellationToken cancel)
    {
        while (true)
        {
            _ready.Wait(cancel);
            Task drain;
            lock (_sync)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                if (_foreground != 0) continue;
                drain = _drain;
                if (drain.IsCompletedSuccessfully && _idle.Count == 0) return new(turn);
                if (drain.IsCompletedSuccessfully && CanKeep())
                {
                    if (!_idle.Remove(component, out var weights)) return new(turn);
                    if (Environment.GetEnvironmentVariable("AMQL_IMAGE_PROFILE") == "1")
                        Console.Error.WriteLine($"image {component}: reused {weights.Count} device weights");
                    return weights;
                }
            }
            if (!drain.IsCompletedSuccessfully) drain.WaitAsync(cancel).GetAwaiter().GetResult();
            else Trim();
        }
    }

    public void Return(string component, ImageWeights weights)
    {
        if (weights.Count > 0 && CanKeep())
        {
            lock (_sync)
                if (!_disposed && _foreground == 0 && _idle.TryAdd(component, weights)) return;
        }
        weights.Dispose();
    }

    // Only the borrowing inference thread may drop its live pointers. Check at
    // operator boundaries, never between gathering a block's pointers and launch.
    public void Yield(ImageWeights active, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        if (_ready.IsSet) return;
        active.Dispose();
        _ready.Wait(cancel);
        Volatile.Read(ref _drain).WaitAsync(cancel).GetAwaiter().GetResult();
    }

    public void Trim()
    {
        ImageWeights[] release;
        lock (_sync)
        {
            release = _idle.Values.ToArray();
            _idle.Clear();
        }
        // No cache lock across a device turn. Speech may acquire the gate between frees.
        foreach (var weights in release) weights.Dispose();
    }

    public IDisposable Suspend(bool background = false)
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (++_foreground == 1) _ready.Reset();
            // Server requests must not pay for hundreds of device frees. Detach
            // synchronously, then let cleanup compete as ordinary device work.
            if (background && _idle.Count != 0)
            {
                var release = _idle.Values.ToArray();
                _idle.Clear();
                var previous = _drain;
                _drain = Task.Run(async () =>
                {
                    try { await previous.ConfigureAwait(false); }
                    finally { foreach (var weights in release) weights.Dispose(); }
                });
            }
        }
        var lease = new Lease(this);
        try { if (!background) Trim(); return lease; }
        catch { lease.Dispose(); throw; }
    }

    private sealed class Lease(ImageWeightCache cache) : IDisposable
    {
        private int _released;
        public void Dispose()
        {
            if (Interlocked.Exchange(ref _released, 1) != 0) return;
            lock (cache._sync)
                if (--cache._foreground == 0) cache._ready.Set();
        }
    }

    public void Dispose()
    {
        lock (_sync)
        {
            _disposed = true;
            _ready.Set();
        }
        Trim();
        _drain.GetAwaiter().GetResult();
    }
}
