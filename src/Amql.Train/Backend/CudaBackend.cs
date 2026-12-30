using System.Runtime.InteropServices;

namespace Amql.Train;

/// <summary>P/Invoke surface of the training kernels in amql_cuda.dll (native/amql_cuda/amql_train.cu).</summary>
internal static class TrainNative
{
    private const string Lib = "amql_cuda";

    [DllImport(Lib)] public static extern int amqt_init();
    [DllImport(Lib)] public static extern int amqt_set_tf32(int on);
    [DllImport(Lib)] public static extern int amqt_malloc(out IntPtr p, long bytes);
    [DllImport(Lib)] public static extern int amqt_free(IntPtr p);
    [DllImport(Lib)] public static extern unsafe int amqt_upload(IntPtr dst, void* src, long bytes);
    [DllImport(Lib)] public static extern unsafe int amqt_download(void* dst, IntPtr src, long bytes);
    [DllImport(Lib)] public static extern int amqt_copy(IntPtr dst, IntPtr src, long bytes);
    [DllImport(Lib)] public static extern int amqt_sync();
    [DllImport(Lib)] public static extern int amqt_stream_priority(out int priority, out int least, out int greatest);
    [DllImport(Lib)] public static extern int amqt_mem_info(out long free, out long total);
    [DllImport(Lib)] public static extern int amqt_fill(IntPtr p, long n, float v);
    [DllImport(Lib)] public static extern int amqt_axpby(long n, float a, IntPtr x, float b, IntPtr y);
    [DllImport(Lib)] public static extern int amqt_mul(long n, IntPtr x, IntPtr z, IntPtr y, int acc);
    [DllImport(Lib)] public static extern int amqt_act(int kind, long n, IntPtr x, IntPtr y);
    [DllImport(Lib)] public static extern int amqt_act_bwd(int kind, long n, IntPtr x, IntPtr dy, IntPtr dx);
    [DllImport(Lib)] public static extern int amqt_glu(int kind, long n, IntPtr g, IntPtr u, IntPtr y);
    [DllImport(Lib)] public static extern int amqt_glu_bwd(int kind, long n, IntPtr g, IntPtr u, IntPtr dy, IntPtr dg, IntPtr du);
    [DllImport(Lib)] public static extern int amqt_softcap(long n, float cap, IntPtr x, IntPtr y);
    [DllImport(Lib)] public static extern int amqt_softcap_bwd(long n, float cap, IntPtr y, IntPtr dy, IntPtr dx);
    [DllImport(Lib)] public static extern int amqt_add_row_vector(long rows, int cols, IntPtr y, IntPtr v);
    [DllImport(Lib)] public static extern int amqt_sum_rows(long rows, int cols, IntPtr dy, IntPtr dv);
    [DllImport(Lib)] public static extern int amqt_gather_cols(long rows, int inCols, int outCols, IntPtr idx, IntPtr x, IntPtr y);
    [DllImport(Lib)] public static extern int amqt_scatter_cols_add(long rows, int inCols, int outCols, IntPtr idx, IntPtr dy, IntPtr dx);
    [DllImport(Lib)] public static extern int amqt_embedding(long n, int width, IntPtr table, IntPtr ids, IntPtr y);
    [DllImport(Lib)] public static extern int amqt_embedding_bwd(long n, int width, IntPtr ids, IntPtr dy, IntPtr dt);
    [DllImport(Lib)] public static extern int amqt_gemm(int transA, int transB, int m, int n, int k, float alpha,
        IntPtr a, int lda, IntPtr b, int ldb, float beta, IntPtr c, int ldc);
    [DllImport(Lib)] public static extern int amqt_gemm_bf16(int transA, int transB, int m, int n, int k, float alpha,
        IntPtr a, int lda, IntPtr b, int ldb, float beta, IntPtr c, int ldc);
    [DllImport(Lib)] public static extern int amqt_norm_fwd(int kind, long rows, int width, IntPtr x, IntPtr w, float offset, IntPtr bias,
        float eps, IntPtr y, IntPtr stats);
    [DllImport(Lib)] public static extern int amqt_norm_bwd(int kind, long rows, int width, IntPtr x, IntPtr w, float offset, IntPtr stats,
        IntPtr dy, IntPtr dx, IntPtr dw, IntPtr db);
    [DllImport(Lib)] public static extern int amqt_l2_fwd(long rows, int width, IntPtr x, float eps, IntPtr y, IntPtr stats);
    [DllImport(Lib)] public static extern int amqt_l2_bwd(long rows, int width, IntPtr y, IntPtr stats, IntPtr dy, IntPtr dx);
    [DllImport(Lib)] public static extern int amqt_grms_fwd(long rows, int width, IntPtr x, IntPtr z, IntPtr w, float eps, int sig, IntPtr y, IntPtr stats);
    [DllImport(Lib)] public static extern int amqt_grms_bwd(long rows, int width, IntPtr x, IntPtr z, IntPtr w, int sig, IntPtr stats,
        IntPtr dy, IntPtr dx, IntPtr dz, IntPtr dw);
    [DllImport(Lib)] public static extern int amqt_rope(long rows, int cols, int headDim, IntPtr x, IntPtr pos, IntPtr partner,
        IntPtr self, IntPtr other, IntPtr y, int transpose);
    [DllImport(Lib)] public static extern int amqt_attn_fwd(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
        int causal, int window, IntPtr q, IntPtr k, IntPtr v, IntPtr o, IntPtr probs, IntPtr capped);
    [DllImport(Lib)] public static extern int amqt_attn_fwd_bf16(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
        int causal, int window, IntPtr q, IntPtr k, IntPtr v, IntPtr o, IntPtr probs, IntPtr capped, IntPtr work);
    [DllImport(Lib)] public static extern int amqt_attn_bwd(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
        IntPtr q, IntPtr k, IntPtr v, IntPtr probs, IntPtr capped, IntPtr dOut, IntPtr dq, IntPtr dk, IntPtr dv, IntPtr scratch);
    [DllImport(Lib)] public static extern int amqt_attn_bwd_bf16(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
        IntPtr q, IntPtr k, IntPtr v, IntPtr probs, IntPtr capped, IntPtr dOut, IntPtr dq, IntPtr dk, IntPtr dv, IntPtr scratch, IntPtr work);
    [DllImport(Lib)] public static extern int amqt_attn_rect_fwd(int batch, int seq, int queries, int qHeads, int kvHeads, int headDim, float scale, float cap,
        int causal, int window, IntPtr q, IntPtr k, IntPtr v, IntPtr o, IntPtr probs, IntPtr capped);
    [DllImport(Lib)] public static extern int amqt_attn_rect_fwd_bf16(int batch, int seq, int queries, int qHeads, int kvHeads, int headDim, float scale, float cap,
        int causal, int window, IntPtr q, IntPtr k, IntPtr v, IntPtr o, IntPtr probs, IntPtr capped, IntPtr work);
    [DllImport(Lib)] public static extern int amqt_attn_rect_bwd(int batch, int seq, int queries, int qHeads, int kvHeads, int headDim, float scale, float cap,
        IntPtr q, IntPtr k, IntPtr v, IntPtr probs, IntPtr capped, IntPtr dOut, IntPtr dq, IntPtr dk, IntPtr dv, IntPtr scratch);
    [DllImport(Lib)] public static extern int amqt_attn_rect_bwd_bf16(int batch, int seq, int queries, int qHeads, int kvHeads, int headDim, float scale, float cap,
        IntPtr q, IntPtr k, IntPtr v, IntPtr probs, IntPtr capped, IntPtr dOut, IntPtr dq, IntPtr dk, IntPtr dv, IntPtr scratch, IntPtr work);
    [DllImport(Lib)] public static extern int amqt_row_argmax(long rows, int cols, IntPtr x, IntPtr best);
    [DllImport(Lib)] public static extern int amqt_conv_fwd(int batch, int seq, int ch, int kernel, IntPtr x, IntPtr w, IntPtr bias, int silu, IntPtr y, IntPtr pre);
    [DllImport(Lib)] public static extern int amqt_conv_bwd(int batch, int seq, int ch, int kernel, IntPtr x, IntPtr w, int silu, IntPtr pre,
        IntPtr dy, IntPtr dx, IntPtr dw, IntPtr db, IntPtr scratch);
    [DllImport(Lib)] public static extern int amqt_gates_fwd(long rows, int heads, IntPtr a, IntPtr b, IntPtr aLog, IntPtr dt, IntPtr g, IntPtr beta);
    [DllImport(Lib)] public static extern int amqt_gates_bwd(long rows, int heads, IntPtr a, IntPtr aLog, IntPtr dt, IntPtr g, IntPtr beta,
        IntPtr dg, IntPtr dBeta, IntPtr da, IntPtr db, IntPtr dLog, IntPtr dDt);
    [DllImport(Lib)] public static extern int amqt_delta_fwd(int batch, int seq, int heads, int k, int v, float scale, int chunk,
        IntPtr q, IntPtr kk, IntPtr vv, IntPtr g, IntPtr beta, IntPtr o, IntPtr cps);
    [DllImport(Lib)] public static extern long amqt_delta_bwd_scratch(int batch, int heads, int k, int v, int chunk);
    [DllImport(Lib)] public static extern int amqt_delta_bwd(int batch, int seq, int heads, int k, int v, float scale, int chunk,
        IntPtr q, IntPtr kk, IntPtr vv, IntPtr g, IntPtr beta, IntPtr cps, IntPtr dO,
        IntPtr dq, IntPtr dk, IntPtr dv, IntPtr dg, IntPtr dBeta, IntPtr scratch);
    [DllImport(Lib)] public static extern int amqt_cross_entropy(long rows, int vocab, IntPtr logits, IntPtr targets, IntPtr weight, IntPtr loss);
    [DllImport(Lib)] public static extern int amqt_reduce(long n, IntPtr x, int squares, out double result);
    [DllImport(Lib)] public static extern int amqt_adamw(long n, IntPtr p, IntPtr g, IntPtr m, IntPtr v, float lr, float b1, float b2,
        float eps, float wd, float bc1, float bc2);
}

/// <summary>
/// The device backend: every tensor in GPU memory, every kernel in
/// amql_train.cu, products through cuBLAS in f32 (TF32 only when asked).
/// Freed blocks are kept by size and reused, as the same shapes recur every step.
/// </summary>
public sealed partial class CudaBackend : IBackend
{
    private readonly Dictionary<long, Stack<IntPtr>> _free = new();
    private long _allocated;
    private long _cached;

    private CudaBackend()
    {
    }

    public DeviceKind Kind => DeviceKind.Cuda;
    public long AllocatedBytes => _allocated;

    /// <summary>Bytes of freed blocks kept for reuse.</summary>
    public long CachedBytes => _cached;

    /// <summary>The most bytes in use by tensors at once since the backend was made (or <see cref="ResetPeak"/>):
    /// what a run needs, apart from the blocks kept for reuse and cuBLAS's workspace.</summary>
    public long PeakBytes { get; private set; }

    public void ResetPeak() => PeakBytes = _allocated;

    /// <summary>Bytes of the device in use by every process (the driver's count), and the bytes this backend keeps
    /// for reuse.</summary>
    public (long DeviceUsed, long Cached) DeviceMemory()
    {
        TrainNative.amqt_mem_info(out long free, out long total);
        return (total - free, _cached);
    }

    /// <summary>The most device memory training may hold (tensors and kept blocks), or null for what the GPU has
    /// (<c>train --gpu-memory</c>). Kept blocks are handed back before a tensor would pass it; past it, the
    /// allocation fails as an out-of-memory would.</summary>
    public long? CapBytes { get; set; }

    /// <summary>The backend, or null with the reason when the device or the kernels are missing.</summary>
    public static CudaBackend? TryCreate(out string? why)
    {
        try
        {
            int rc = TrainNative.amqt_init();
            if (rc != 0)
            {
                why = rc == -1 ? "no GPU" : $"GPU initialisation failed ({rc})";
                return null;
            }
            why = null;
            return new CudaBackend();
        }
        catch (DllNotFoundException e)
        {
            why = Amql.Inference.GpuRuntime.Failure ?? e.Message;
        }
        catch (EntryPointNotFoundException)
        {
            why = Amql.Inference.GpuRuntime.Selected is { Vendor: Amql.Inference.GpuVendor.Amd }
                ? "amql_hip was built without the training kernels: rebuild it (native/amql_cuda/build-hip.cmd)"
                : "amql_cuda was built without the training kernels: rebuild it (native/amql_cuda/build-cuda.cmd)";
        }
        return null;
    }

    /// <summary>TF32 tensor cores for the products: faster, about 3 significant digits per product.</summary>
    public bool Tf32
    {
        set => TrainNative.amqt_set_tf32(value ? 1 : 0);
    }

    public string Describe()
    {
        TrainNative.amqt_mem_info(out long free, out long total);
        string name = Amql.Inference.GpuRuntime.Selected is { } gpu ? $"{gpu.Id} {gpu.Name}" : "gpu";
        return $"{name} ({total / (1L << 30)} GiB, {free / (1L << 30)} GiB free)";
    }

    private static bool s_profile;
    private static long s_last;
    private static readonly Dictionary<string, (long Ticks, long Calls, long Longest)> s_times = new();

    /// <summary>
    /// When set, the device is synchronised after every kernel and the time since
    /// the previous kernel is charged to it. Slows a run slightly; for measuring only.
    /// </summary>
    public static bool Profile
    {
        get => s_profile;
        set
        {
            s_profile = value;
            s_times.Clear();
            s_last = System.Diagnostics.Stopwatch.GetTimestamp();
        }
    }

    /// <summary>Seconds and calls by kernel since <see cref="Profile"/> was set, largest first.</summary>
    public static IReadOnlyList<(string Kernel, double Seconds, long Calls)> ProfileReport() =>
        s_times.Select(e => (e.Key, e.Value.Ticks / (double)System.Diagnostics.Stopwatch.Frequency, e.Value.Calls))
            .OrderByDescending(e => e.Item2).ToList();

    /// <summary>The longest single call of each kernel since <see cref="Profile"/> was set, in seconds, longest first.
    /// Measured as <see cref="Profile"/> measures: from the end of the previous call to the end of this one, so the
    /// host's time between the two (data, files) counts too and each is at most the call's.</summary>
    public static IReadOnlyList<(string Kernel, double Seconds)> ProfileLongest() =>
        s_times.Select(e => (e.Key, e.Value.Longest / (double)System.Diagnostics.Stopwatch.Frequency))
            .OrderByDescending(e => e.Item2).ToList();

    private void Check(int rc, string what)
    {
        if (rc != 0)
        {
            throw new InvalidOperationException($"CUDA {what} failed ({rc})");
        }
        if (s_profile)
        {
            TrainNative.amqt_sync();
            long now = System.Diagnostics.Stopwatch.GetTimestamp();
            s_times.TryGetValue(what, out var t);
            s_times[what] = (t.Ticks + now - s_last, t.Calls + 1, Math.Max(t.Longest, now - s_last));
            s_last = now;
        }
        Paced();
        if (s_profile)
        {
            // A stop's wait is not the next kernel's time.
            s_last = System.Diagnostics.Stopwatch.GetTimestamp();
        }
    }

    // ── pacing (docs/gpu-governor.md) ────────────────────────────────────

    private Amql.Inference.Scheduling.GpuPacer? _pacer;
    private int _pacedThread;
    private int _noStops;

    /// <summary>
    /// Batch work's pacer, when the run shares the GPU with serving: every kernel, copy and fill this backend queues
    /// is a place it may stop (<see cref="Amql.Inference.Scheduling.GpuPacer.Point"/>), where it waits for the work
    /// queued so far (the trainer's stream) and then for as long as the governor says. Only the thread that set it is
    /// paced. Waiting changes when work is queued, never what it computes. Null (the command line): never stops.
    /// </summary>
    public Amql.Inference.Scheduling.GpuPacer? Pacer
    {
        get => _pacer;
        set
        {
            _pacedThread = Environment.CurrentManagedThreadId;
            _pacer = value;
        }
    }

    /// <summary>Called after each drain of a paced run, with nothing of the run queued (for reporting its memory).</summary>
    public Action? Drained { get; set; }

    /// <summary>Asked before the backend takes more memory from the driver, with the bytes: false hands the cached
    /// blocks back first (<see cref="Amql.Inference.Scheduling.GpuGovernor.Fits"/>). Null: never asked.</summary>
    public Func<long, bool>? Room { get; set; }

    private void Drain()
    {
        int rc = TrainNative.amqt_sync();
        if (rc != 0)
        {
            throw new InvalidOperationException($"CUDA sync failed ({rc})");
        }
        Drained?.Invoke();
    }

    private Action? _drain;

    private void Paced()
    {
        // Not from inside a stop (what it frees may queue work of its own), not where a kernel's pointers are being
        // read (NoStops), and not from another thread's work.
        if (_pacer is not { } pacer || _noStops > 0 || Environment.CurrentManagedThreadId != _pacedThread)
        {
            return;
        }
        _noStops++;
        try
        {
            pacer.Point(_drain ??= Drain);
        }
        finally
        {
            _noStops--;
        }
    }

    private NoStop NoStops()
    {
        _noStops++;
        return new NoStop(this);
    }

    private readonly struct NoStop(CudaBackend backend) : IDisposable
    {
        public void Dispose() => backend._noStops--;
    }

    // ── optimiser state on the host (docs/gpu-governor.md) ──────────────

    /// <summary>Bytes of tensors moved to the host by <see cref="Park"/> and not yet read again.</summary>
    public long ParkedBytes { get; private set; }

    /// <summary>
    /// Moves <paramref name="t"/>'s values to the host and frees its device memory (to the driver, not the kept
    /// blocks); the first kernel or copy that reads it puts them back, at a new address. Only between kernels, with
    /// the device drained of the work that read it: a queued kernel would read freed memory. Answers the bytes freed:
    /// 0 for a view, a borrowed or packed tensor, or one already parked.
    /// </summary>
    public long Park(Tensor t)
    {
        if (t.IsView || t.Borrowed || t.Packed != IntPtr.Zero || t.Wide == IntPtr.Zero || t.Parked is not null || t.Disposed ||
            t.Length > Array.MaxLength)
        {
            return 0;
        }
        float[] values;
        try
        {
            values = new float[t.Length];
        }
        catch (OutOfMemoryException)
        {
            return 0;   // the host is short too: it stays
        }
        using (NoStops())
        {
            unsafe
            {
                fixed (float* dst = values)
                {
                    Check(TrainNative.amqt_download(dst, t.Wide, t.Length * 4), "park");
                }
            }
        }
        long size = SizeClass(t.Length * 4);
        TrainNative.amqt_free(t.Wide);
        _allocated -= size;
        t.Wide = IntPtr.Zero;
        t.Parked = values;
        ParkedBytes += size;
        return size;
    }

    internal IntPtr Unpark(Tensor t)
    {
        var values = t.Parked!;
        long size = SizeClass(t.Length * 4);
        var p = Raw(t.Length * 4);
        // Read inside a kernel's arguments, as Expand: no stop until it is back.
        using (NoStops())
        {
            try
            {
                unsafe
                {
                    fixed (float* src = values)
                    {
                        Check(TrainNative.amqt_upload(p, src, t.Length * 4), "unpark");
                    }
                }
            }
            catch
            {
                Return(p, t.Length * 4);
                throw;
            }
        }
        t.Wide = p;
        t.Parked = null;
        ParkedBytes -= size;
        return p;
    }

    private static IntPtr P(Tensor? t) => t is null ? IntPtr.Zero : t.Device;
    private static IntPtr P(Tensor t, long offset) => t.Device + (nint)(offset * 4);

    // ── storage ──────────────────────────────────────────────────────────

    private static long SizeClass(long bytes)
    {
        bytes = Math.Max(bytes, 256);
        long unit = bytes < (1L << 20) ? 256 : (2L << 20);
        return (bytes + unit - 1) / unit * unit;
    }

    private IntPtr Raw(long bytes)
    {
        long size = SizeClass(bytes);
        if (_free.TryGetValue(size, out var stack) && stack.Count > 0)
        {
            _cached -= size;
            _allocated += size;
            PeakBytes = Math.Max(PeakBytes, _allocated);
            return stack.Pop();
        }
        if (CapBytes is { } cap && _allocated + _cached + size > cap)
        {
            Trim();
            if (_allocated + size > cap)
            {
                throw new OutOfMemoryException(
                    $"training would hold {(_allocated + size) / (1 << 20)} MiB of the GPU, past --gpu-memory's {cap / (1 << 20)} MiB: " +
                    "use a shorter --seq-len, a smaller --batch, or train fewer weights");
            }
        }
        if (_cached > 0 && Room is { } room && !room(size))
        {
            // The server's active work needs the room: give back what is kept before taking more.
            Trim();
        }
        int rc = TrainNative.amqt_malloc(out var p, size);
        if (rc != 0)
        {
            // Out of memory: hand the cached blocks back and try once more.
            Trim();
            rc = TrainNative.amqt_malloc(out p, size);
            if (rc != 0)
            {
                TrainNative.amqt_mem_info(out long free, out long total);
                throw new OutOfMemoryException(
                    $"the GPU has no room for {size / (1 << 20)} MiB more ({_allocated / (1 << 20)} MiB in use by training, " +
                    $"{free / (1 << 20)} of {total / (1 << 20)} MiB free): use a shorter --seq-len, a smaller --batch, or train fewer weights");
            }
        }
        _allocated += size;
        PeakBytes = Math.Max(PeakBytes, _allocated);
        return p;
    }

    private void Return(IntPtr p, long bytes)
    {
        long size = SizeClass(bytes);
        _allocated -= size;
        _cached += size;
        if (!_free.TryGetValue(size, out var stack))
        {
            _free[size] = stack = new Stack<IntPtr>();
        }
        stack.Push(p);
    }

    /// <summary>Frees every cached block.</summary>
    public void Trim()
    {
        TrainNative.amqt_sync();
        foreach (var stack in _free.Values)
        {
            while (stack.Count > 0)
            {
                TrainNative.amqt_free(stack.Pop());
            }
        }
        _cached = 0;
    }

    public Tensor Alloc(int rows, int cols) => new(this, rows, cols, null, Raw((long)rows * cols * 4));

    public Tensor Zeros(int rows, int cols)
    {
        var t = Alloc(rows, cols);
        Fill(t, 0f);
        return t;
    }

    public unsafe IndexTensor Indices(ReadOnlySpan<int> values)
    {
        var p = Raw((long)values.Length * 4);
        fixed (int* src = values)
        {
            Check(TrainNative.amqt_upload(p, src, (long)values.Length * 4), "upload");
        }
        int min = int.MaxValue, max = int.MinValue;
        foreach (int v in values)
        {
            min = Math.Min(min, v);
            max = Math.Max(max, v);
        }
        return new IndexTensor(this, values.Length, null, p) { Range = values.Length > 0 ? (min, max) : null };
    }

    public void Release(Tensor t)
    {
        if (t.Parked is not null)
        {
            ParkedBytes -= SizeClass(t.Length * 4);
            t.Parked = null;
        }
        if (t.Borrowed)
        {
            if (t.Packed != IntPtr.Zero) ReleaseWide(t);
            t.Packed = t.Wide = IntPtr.Zero;
            return;
        }
        ReleaseWide(t);
        if (t.Packed != IntPtr.Zero)
        {
            Return(t.Packed, t.Length * 2);
            t.Packed = IntPtr.Zero;
        }
    }

    public void Release(IndexTensor t)
    {
        if (t.Device != IntPtr.Zero)
        {
            Return(t.Device, (long)t.Length * 4);
        }
    }

    public unsafe void Upload(Tensor t, ReadOnlySpan<float> source)
    {
        fixed (float* src = source)
        {
            Check(TrainNative.amqt_upload(t.Device, src, t.Length * 4), "upload");
        }
    }

    public unsafe void Download(Tensor t, Span<float> target)
    {
        if (!t.IsView && t.Parked is { } parked)
        {
            // A checkpoint of parked state reads it where it is, without bringing it back.
            parked.CopyTo(target);
            return;
        }
        fixed (float* dst = target)
        {
            Check(TrainNative.amqt_download(dst, t.Device, t.Length * 4), "download");
        }
    }

    public void Fill(Tensor t, float value) => Check(TrainNative.amqt_fill(t.Device, t.Length, value), "fill");
    public void Copy(Tensor source, Tensor target) => Check(TrainNative.amqt_copy(target.Device, source.Device, source.Length * 4), "copy");
    public void Synchronize() => Check(TrainNative.amqt_sync(), "sync");

    /// <summary>
    /// The priority of the trainer's stream, which every kernel and copy here is queued on, and the device's range
    /// (<paramref name="Least"/> is the lowest priority, the larger number).
    /// </summary>
    public (int Priority, int Least, int Greatest) StreamPriority()
    {
        Check(TrainNative.amqt_stream_priority(out int priority, out int least, out int greatest), "stream priority");
        return (priority, least, greatest);
    }

    // ── elementwise ──────────────────────────────────────────────────────

    public void Axpby(float a, Tensor x, float b, Tensor y) => Check(TrainNative.amqt_axpby(y.Length, a, x.Device, b, y.Device), "axpby");
    public void Mul(Tensor x, Tensor z, Tensor y, bool accumulate) => Check(TrainNative.amqt_mul(y.Length, x.Device, z.Device, y.Device, accumulate ? 1 : 0), "mul");
    public void Act(ActKind kind, Tensor x, Tensor y) => Check(TrainNative.amqt_act((int)kind, y.Length, x.Device, y.Device), "act");
    public void ActBackward(ActKind kind, Tensor x, Tensor dy, Tensor dx) => Check(TrainNative.amqt_act_bwd((int)kind, x.Length, x.Device, dy.Device, dx.Device), "act backward");
    public void Glu(ActKind kind, Tensor g, Tensor u, Tensor y) => Check(TrainNative.amqt_glu((int)kind, y.Length, g.Device, u.Device, y.Device), "glu");
    public void GluBackward(ActKind kind, Tensor g, Tensor u, Tensor dy, Tensor dg, Tensor du) =>
        Check(TrainNative.amqt_glu_bwd((int)kind, g.Length, g.Device, u.Device, dy.Device, dg.Device, du.Device), "glu backward");
    public void Softcap(float cap, Tensor x, Tensor y) => Check(TrainNative.amqt_softcap(y.Length, cap, x.Device, y.Device), "softcap");
    public void SoftcapBackward(float cap, Tensor y, Tensor dy, Tensor dx) => Check(TrainNative.amqt_softcap_bwd(y.Length, cap, y.Device, dy.Device, dx.Device), "softcap backward");

    // ── rows and columns ─────────────────────────────────────────────────

    public void AddRowVector(Tensor y, Tensor v) => Check(TrainNative.amqt_add_row_vector(y.Rows, y.Cols, y.Device, v.Device), "row add");
    public void SumRows(Tensor dy, Tensor dv) => Check(TrainNative.amqt_sum_rows(dy.Rows, dy.Cols, dy.Device, dv.Device), "row sum");
    public void GatherCols(Tensor x, IndexTensor idx, Tensor y) =>
        Check(TrainNative.amqt_gather_cols(y.Rows, x.Cols, y.Cols, idx.Device, x.Device, y.Device), "gather");
    public void ScatterColsAdd(Tensor dy, IndexTensor idx, Tensor dx) =>
        Check(TrainNative.amqt_scatter_cols_add(dy.Rows, dx.Cols, dy.Cols, idx.Device, dy.Device, dx.Device), "scatter");
    public void Embedding(Tensor table, IndexTensor ids, Tensor y) =>
        Check(TrainNative.amqt_embedding(ids.Length, table.Cols, table.Device, ids.Device, y.Device), "embedding");
    public void EmbeddingBackward(IndexTensor ids, Tensor dy, Tensor dtable) =>
        Check(TrainNative.amqt_embedding_bwd(ids.Length, dtable.Cols, ids.Device, dy.Device, dtable.Device), "embedding backward");

    public void Gemm(bool transA, bool transB, int m, int n, int k, float alpha,
        Tensor a, long aOffset, int lda, Tensor b, long bOffset, int ldb,
        float beta, Tensor c, long cOffset, int ldc)
    {
        // An operand held only as BF16 (packed) is read as it is, not widened whole to f32 for the product.
        bool packed = a.Storage is { Packed: not 0, Wide: 0 } || b.Storage is { Packed: not 0, Wide: 0 };
        if ((Bf16 || packed) && m != 0 && n != 0)
        {
            // Pack only the addressed rows, including any inter-row padding.
            using var left = ProductInput(a, aOffset, transA ? k : m, transA ? m : k, lda, out var pa);
            using var right = ProductInput(b, bOffset, transB ? n : k, transB ? k : n, ldb, out var pb);
            Check(TrainNative.amqt_gemm_bf16(transA ? 1 : 0, transB ? 1 : 0, m, n, k, alpha,
                pa, lda, pb, ldb, beta, P(c, cOffset), ldc), "bf16 gemm");
            return;
        }
        Check(TrainNative.amqt_gemm(transA ? 1 : 0, transB ? 1 : 0, m, n, k, alpha,
            P(a, aOffset), lda, P(b, bOffset), ldb, beta, P(c, cOffset), ldc), "gemm");
    }

    // ── norms ────────────────────────────────────────────────────────────

    public void NormForward(NormKind kind, int width, Tensor x, Tensor? w, float offset, Tensor? bias, float eps, Tensor y, Tensor stats) =>
        Check(TrainNative.amqt_norm_fwd((int)kind, x.Length / width, width, x.Device, P(w), offset, P(bias), eps, y.Device, stats.Device), "norm");

    public void NormBackward(NormKind kind, int width, Tensor x, Tensor? w, float offset, Tensor stats, Tensor dy,
        Tensor dx, Tensor? dw, Tensor? dbias) =>
        Check(TrainNative.amqt_norm_bwd((int)kind, x.Length / width, width, x.Device, P(w), offset, stats.Device, dy.Device, dx.Device,
            P(dw), P(dbias)), "norm backward");

    public void L2NormForward(int width, Tensor x, float eps, Tensor y, Tensor stats) =>
        Check(TrainNative.amqt_l2_fwd(x.Length / width, width, x.Device, eps, y.Device, stats.Device), "l2 norm");

    public void L2NormBackward(int width, Tensor y, Tensor stats, Tensor dy, Tensor dx) =>
        Check(TrainNative.amqt_l2_bwd(y.Length / width, width, y.Device, stats.Device, dy.Device, dx.Device), "l2 norm backward");

    public void GatedRmsNormForward(int width, Tensor x, Tensor z, Tensor w, float eps, bool sigmoidGate, Tensor y, Tensor stats) =>
        Check(TrainNative.amqt_grms_fwd(x.Length / width, width, x.Device, z.Device, w.Device, eps, sigmoidGate ? 1 : 0, y.Device, stats.Device), "gated norm");

    public void GatedRmsNormBackward(int width, Tensor x, Tensor z, Tensor w, bool sigmoidGate, Tensor stats, Tensor dy,
        Tensor dx, Tensor dz, Tensor dw) =>
        Check(TrainNative.amqt_grms_bwd(x.Length / width, width, x.Device, z.Device, w.Device, sigmoidGate ? 1 : 0, stats.Device,
            dy.Device, dx.Device, dz.Device, dw.Device), "gated norm backward");

    public void Rope(Tensor x, IndexTensor pos, IndexTensor partner, Tensor self, Tensor other, int heads, int headDim, Tensor y, bool transpose) =>
        Check(TrainNative.amqt_rope(x.Rows, x.Cols, headDim, x.Device, pos.Device, partner.Device, self.Device, other.Device, y.Device,
            transpose ? 1 : 0), "rope");

    // ── mixers ───────────────────────────────────────────────────────────

    public void AttentionForward(AttentionShape s, Tensor q, Tensor k, Tensor v, Tensor o, Tensor probs, Tensor? capped)
    {
        if (s.Queries > 0 && s.Queries != s.Seq)
        {
            // Only the last rows of each sequence are queries (a block against its context).
            if (Bf16)
            {
                using var w = AttentionWorkspace(s);
                Check(TrainNative.amqt_attn_rect_fwd_bf16(s.Batch, s.Seq, s.Queries, s.QHeads, s.KvHeads, s.HeadDim, s.Scale, s.Softcap, s.Causal ? 1 : 0,
                    s.Window, q.Device, k.Device, v.Device, o.Device, probs.Device, P(capped), w.Device), "attention");
                return;
            }
            Check(TrainNative.amqt_attn_rect_fwd(s.Batch, s.Seq, s.Queries, s.QHeads, s.KvHeads, s.HeadDim, s.Scale, s.Softcap, s.Causal ? 1 : 0, s.Window,
                q.Device, k.Device, v.Device, o.Device, probs.Device, P(capped)), "attention");
            return;
        }
        if (Bf16)
        {
            using var work = AttentionWorkspace(s);
            Check(TrainNative.amqt_attn_fwd_bf16(s.Batch, s.Seq, s.QHeads, s.KvHeads, s.HeadDim, s.Scale, s.Softcap, s.Causal ? 1 : 0, s.Window,
                q.Device, k.Device, v.Device, o.Device, probs.Device, P(capped), work.Device), "attention");
            return;
        }
        Check(TrainNative.amqt_attn_fwd(s.Batch, s.Seq, s.QHeads, s.KvHeads, s.HeadDim, s.Scale, s.Softcap, s.Causal ? 1 : 0, s.Window,
            q.Device, k.Device, v.Device, o.Device, probs.Device, P(capped)), "attention");
    }

    public void AttentionBackward(AttentionShape s, Tensor q, Tensor k, Tensor v, Tensor probs, Tensor? capped, Tensor dOut,
        Tensor dq, Tensor dk, Tensor dv)
    {
        using var scratch = Alloc(s.QHeads * s.QueryRows, s.Seq);
        if (s.Queries > 0 && s.Queries != s.Seq)
        {
            if (Bf16)
            {
                using var w = AttentionWorkspace(s);
                Check(TrainNative.amqt_attn_rect_bwd_bf16(s.Batch, s.Seq, s.Queries, s.QHeads, s.KvHeads, s.HeadDim, s.Scale, s.Softcap,
                    q.Device, k.Device, v.Device, probs.Device, P(capped), dOut.Device, dq.Device, dk.Device, dv.Device, scratch.Device, w.Device), "attention backward");
                return;
            }
            Check(TrainNative.amqt_attn_rect_bwd(s.Batch, s.Seq, s.Queries, s.QHeads, s.KvHeads, s.HeadDim, s.Scale, s.Softcap,
                q.Device, k.Device, v.Device, probs.Device, P(capped), dOut.Device, dq.Device, dk.Device, dv.Device, scratch.Device), "attention backward");
            return;
        }
        if (Bf16)
        {
            using var work = AttentionWorkspace(s);
            Check(TrainNative.amqt_attn_bwd_bf16(s.Batch, s.Seq, s.QHeads, s.KvHeads, s.HeadDim, s.Scale, s.Softcap,
                q.Device, k.Device, v.Device, probs.Device, P(capped), dOut.Device, dq.Device, dk.Device, dv.Device, scratch.Device, work.Device), "attention backward");
            return;
        }
        Check(TrainNative.amqt_attn_bwd(s.Batch, s.Seq, s.QHeads, s.KvHeads, s.HeadDim, s.Scale, s.Softcap,
            q.Device, k.Device, v.Device, probs.Device, P(capped), dOut.Device, dq.Device, dk.Device, dv.Device, scratch.Device), "attention backward");
    }

    public void CausalConvForward(int batch, int seq, int channels, int kernel, Tensor x, Tensor w, Tensor? bias, bool silu, Tensor y, Tensor? pre) =>
        Check(TrainNative.amqt_conv_fwd(batch, seq, channels, kernel, x.Device, w.Device, P(bias), silu ? 1 : 0, y.Device, P(pre)), "conv");

    public void CausalConvBackward(int batch, int seq, int channels, int kernel, Tensor x, Tensor w, bool silu, Tensor? pre, Tensor dy,
        Tensor dx, Tensor dw, Tensor? dbias)
    {
        using var scratch = Alloc(batch * seq, channels);
        Check(TrainNative.amqt_conv_bwd(batch, seq, channels, kernel, x.Device, w.Device, silu ? 1 : 0, P(pre), dy.Device,
            dx.Device, dw.Device, P(dbias), scratch.Device), "conv backward");
    }

    public void DeltaGatesForward(int heads, Tensor a, Tensor b, Tensor aLog, Tensor dtBias, Tensor g, Tensor beta) =>
        Check(TrainNative.amqt_gates_fwd(a.Length / heads, heads, a.Device, b.Device, aLog.Device, dtBias.Device, g.Device, beta.Device), "gates");

    public void DeltaGatesBackward(int heads, Tensor a, Tensor aLog, Tensor dtBias, Tensor g, Tensor beta, Tensor dg, Tensor dBeta,
        Tensor da, Tensor db, Tensor daLog, Tensor ddtBias) =>
        Check(TrainNative.amqt_gates_bwd(a.Length / heads, heads, a.Device, aLog.Device, dtBias.Device, g.Device, beta.Device,
            dg.Device, dBeta.Device, da.Device, db.Device, daLog.Device, ddtBias.Device), "gates backward");

    // The kernels give a warp to 32 value columns (amqt_delta_fwd/bwd return -2000 otherwise).
    public int DeltaValueMultiple => 32;

    public void DeltaForward(DeltaShape s, Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor o, Tensor checkpoints) =>
        Check(TrainNative.amqt_delta_fwd(s.Batch, s.Seq, s.Heads, s.KeyDim, s.ValueDim, s.Scale, s.Chunk,
            q.Device, k.Device, v.Device, g.Device, beta.Device, o.Device, checkpoints.Device), "delta rule");

    public void DeltaBackward(DeltaShape s, Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor checkpoints, Tensor dOut,
        Tensor dq, Tensor dk, Tensor dv, Tensor dg, Tensor dBeta)
    {
        long floats = TrainNative.amqt_delta_bwd_scratch(s.Batch, s.Heads, s.KeyDim, s.ValueDim, s.Chunk);
        using var scratch = Alloc(1, checked((int)floats));
        Check(TrainNative.amqt_delta_bwd(s.Batch, s.Seq, s.Heads, s.KeyDim, s.ValueDim, s.Scale, s.Chunk,
            q.Device, k.Device, v.Device, g.Device, beta.Device, checkpoints.Device, dOut.Device,
            dq.Device, dk.Device, dv.Device, dg.Device, dBeta.Device, scratch.Device), "delta rule backward");
    }

    // ── loss and optimiser ───────────────────────────────────────────────

    public void RowArgmax(Tensor x, Tensor best) =>
        Check(TrainNative.amqt_row_argmax(x.Rows, x.Cols, x.Device, best.Device), "row argmax");

    public void CrossEntropy(Tensor logits, IndexTensor targets, Tensor weight, Tensor loss) =>
        Check(TrainNative.amqt_cross_entropy(logits.Rows, logits.Cols, logits.Device, targets.Device, weight.Device, loss.Device), "cross entropy");

    public double SumSquares(Tensor x)
    {
        Check(TrainNative.amqt_reduce(x.Length, x.Device, 1, out double r), "reduce");
        return r;
    }

    public double Sum(Tensor x)
    {
        Check(TrainNative.amqt_reduce(x.Length, x.Device, 0, out double r), "reduce");
        return r;
    }

    public void AdamW(Tensor p, Tensor g, Tensor m, Tensor v, float lr, float beta1, float beta2, float eps, float weightDecay,
        float bias1, float bias2) =>
        Check(TrainNative.amqt_adamw(p.Length, p.Device, g.Device, m.Device, v.Device, lr, beta1, beta2, eps, weightDecay, bias1, bias2), "adamw");

    public void Dispose()
    {
        Trim();
    }
}
