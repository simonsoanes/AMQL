using System.Runtime.InteropServices;
using Amql.Inference.Audio;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Inference;

public sealed partial class GpuEngine
{
    private AudioPlan? _audioPlan;
    private OperandStore? _audioStore;

    /// <summary>The towers' weights on the device, by object and tensor name: matrices as stored (BF16 or f32),
    /// vectors, filters and derived tables in f32. Uploaded when first used and kept while the engine lives.</summary>
    private readonly Dictionary<string, (IntPtr Ptr, int Type)> _audioWeights = new(StringComparer.Ordinal);

    /// <summary>The front end's tables on the device, for the spec they were made from.</summary>
    private LogMelSpec? _melSpec;
    private IntPtr _melWindow, _melCos, _melSin, _melFilters;

    /// <summary>Whether the engine can turn audio into prompt rows.</summary>
    public bool HasAudio => _audioPlan is not null;

    /// <summary>Gives the engine the container's audio encoder.</summary>
    public void UseAudio(AudioPlan plan, OperandStore store)
    {
        RefuseDistributed("audio (a clip's rows attend within their window on every node)");
        _audioPlan = plan;
        _audioStore = store;
    }

    /// <summary>An engine with no model, for running signal programs (a speaker encoder, a codec
    /// decoder) alone; null without a GPU.</summary>
    public static GpuEngine? ForSignalPrograms() => ForRounding();

    private void FreeAudio()
    {
        foreach (var (ptr, _) in _audioWeights.Values)
        {
            Native.amqe_free(ptr);
        }
        _audioWeights.Clear();
        foreach (var ptr in new[] { _melWindow, _melCos, _melSin, _melFilters })
        {
            if (ptr != IntPtr.Zero)
            {
                Native.amqe_free(ptr);
            }
        }
        _melWindow = _melCos = _melSin = _melFilters = IntPtr.Zero;
        _melSpec = null;
    }

    private static class AudioNative
    {
        private const string Lib = "amql_cuda";

        [DllImport(Lib)]
        public static extern int amqe_log_mel_frames(IntPtr e, IntPtr clip, int samples, int length, int fft, int hop,
            IntPtr window, IntPtr cosTab, IntPtr sinTab, IntPtr filters, int bins, int frames, float floorV, int natural, int power1, IntPtr mel);

        [DllImport(Lib)]
        public static extern int amqe_log_mel_frames_at(IntPtr e, IntPtr clip, int samples, int length, int fft, int hop,
            IntPtr window, IntPtr cosTab, IntPtr sinTab, IntPtr filters, int bins, int frames, float floorV, int natural, int power1,
            int start, float specEps, IntPtr mel);

        [DllImport(Lib)]
        public static extern int amqe_log_mel_finish(IntPtr e, IntPtr mel, int bins, int computed, int frames, int total,
            float extra, int hasExtra, float range, float offset, float divisor, IntPtr output);

        [DllImport(Lib)]
        public static extern int amqe_im2col_nhwc(IntPtr e, IntPtr x, int n, int h, int w, int c, int kh, int kw, int stride, int pad,
            int ho, int wo, IntPtr cols);

        [DllImport(Lib)]
        public static extern int amqe_flatten_nhwc(IntPtr e, IntPtr x, int n, int h, int w, int c, IntPtr output);

        [DllImport(Lib)]
        public static extern int amqe_conv1d_im2col(IntPtr e, IntPtr x, int rows, int c, int k, int stride, int dilation, int left,
            int padMode, int row0, int outRows, IntPtr cols);

        [DllImport(Lib)]
        public static extern int amqe_conv1d_depthwise(IntPtr e, IntPtr x, int rows, int c, IntPtr w, IntPtr bias, int k, int dilation,
            int left, int padMode, int outRows, int act, IntPtr y);

        [DllImport(Lib)]
        public static extern int amqe_overlap_add(IntPtr e, IntPtr cols, int rows, int co, int k, int stride, int outRows, IntPtr bias,
            int act, IntPtr y);

        [DllImport(Lib)]
        public static extern int amqe_speech_elementwise(IntPtr e, IntPtr x, int xRows, int rows, int cols, int kind, int act,
            IntPtr a, IntPtr b, int bRows, float lo, float hi, IntPtr y);

        [DllImport(Lib)]
        public static extern int amqe_copy_cols(IntPtr e, IntPtr dst, int dld, int dcol, IntPtr src, int sld, int scol, int srcRows,
            int width, int rows);

        [DllImport(Lib)]
        public static extern int amqe_column_reduce(IntPtr e, IntPtr x, int rows, int cols, int kind, IntPtr w, float eps, IntPtr y);

        [DllImport(Lib)]
        public static extern int amqe_codebook_sum(IntPtr e, IntPtr codes, int ldc, int first, int count, IntPtr tables, int entries,
            int dim, int rows, IntPtr y);

        [DllImport(Lib)]
        public static extern int amqe_rope_rows(IntPtr e, IntPtr x, int rows, int width, int d, float theta, int pos0);
    }

    /// <summary>Device memory taken for one run, freed together at the end. Buffers released before
    /// then are kept for reuse by later requests of the same run (the stream orders them).</summary>
    private sealed class AudioScratch(GpuEngine engine) : IDisposable
    {
        private readonly List<IntPtr> _held = [];
        private readonly Dictionary<IntPtr, long> _sizes = [];
        private readonly List<(IntPtr Ptr, long Bytes)> _free = [];

        public IntPtr Take(long bytes)
        {
            bytes = Math.Max(16, bytes);
            // A released buffer at least this large and not more than twice it.
            int best = -1;
            for (int i = 0; i < _free.Count; i++)
            {
                if (_free[i].Bytes >= bytes && _free[i].Bytes <= 2 * bytes && (best < 0 || _free[i].Bytes < _free[best].Bytes))
                {
                    best = i;
                }
            }
            if (best >= 0)
            {
                var ptr0 = _free[best].Ptr;
                _free.RemoveAt(best);
                return ptr0;
            }
            Check(Native.amqe_alloc(out var ptr, (nuint)bytes), "audio memory");
            _held.Add(ptr);
            _sizes[ptr] = bytes;
            return ptr;
        }

        /// <summary>A buffer no later step reads: free for reuse.</summary>
        public void Release(IntPtr ptr)
        {
            if (_sizes.TryGetValue(ptr, out long bytes) && !_free.Any(f => f.Ptr == ptr))
            {
                _free.Add((ptr, bytes));
            }
        }

        public IntPtr Put<T>(T[] data) where T : unmanaged
        {
            var ptr = Take(data.LongLength * System.Runtime.CompilerServices.Unsafe.SizeOf<T>());
            engine.Upload(ptr, data);
            return ptr;
        }

        public void Dispose()
        {
            Native.amqe_sync(engine._engine);
            foreach (var ptr in _held)
            {
                Native.amqe_free(ptr);
            }
            _held.Clear();
            _sizes.Clear();
            _free.Clear();
        }
    }

    private float[] DownloadFloats(IntPtr device, long count)
    {
        var host = new float[count];
        var handle = GCHandle.Alloc(host, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_download(_engine, handle.AddrOfPinnedObject(), device, (nuint)(count * 4)), "audio download");
        }
        finally
        {
            handle.Free();
        }
        return host;
    }

    private void MelTables(LogMelSpec spec)
    {
        if (ReferenceEquals(_melSpec, spec))
        {
            return;
        }
        foreach (var ptr in new[] { _melWindow, _melCos, _melSin, _melFilters })
        {
            if (ptr != IntPtr.Zero)
            {
                Native.amqe_free(ptr);
            }
        }
        int n = spec.FftSize, freqs = n / 2 + 1;
        var cos = new float[freqs * n];
        var sin = new float[freqs * n];
        for (int k = 0; k < freqs; k++)
        {
            for (int j = 0; j < n; j++)
            {
                double a = 2.0 * Math.PI * ((long)k * j % n) / n;
                cos[k * n + j] = (float)Math.Cos(a);
                sin[k * n + j] = (float)Math.Sin(a);
            }
        }
        IntPtr Keep(float[] data)
        {
            Check(Native.amqe_alloc(out var ptr, (nuint)(data.LongLength * 4)), "audio front end");
            Upload(ptr, data);
            return ptr;
        }
        _melWindow = Keep(Audio.LogMel.Window(spec));
        _melCos = Keep(cos);
        _melSin = Keep(sin);
        _melFilters = Keep(Audio.LogMel.Filters(spec));
        _melSpec = spec;
    }

    /// <summary>A clip's log-mel features computed on the device, [bins × frames] there; returns the layout.</summary>
    private (IntPtr Features, LogMelLayout Layout) DeviceLogMel(float[] clip, LogMelSpec spec, AudioScratch scratch)
    {
        spec.Check();
        MelTables(spec);
        var layout = LogMelLayout.Of(spec, clip.Length);
        if (!spec.Center && spec.ReflectPad >= clip.Length && spec.ReflectPad > 0)
        {
            throw new ArgumentException($"a clip of {clip.Length} samples is too short to reflect {spec.ReflectPad} onto its ends");
        }
        IntPtr samples = scratch.Put(clip.Length == 0 ? new float[1] : clip);
        IntPtr mel = scratch.Take(4L * spec.MelBins * Math.Max(1, layout.MaxFrames));
        bool natural = spec.Log == "ln";
        if (spec.Center && spec.SpectrumEps == 0)
        {
            Check(AudioNative.amqe_log_mel_frames(_engine, samples, clip.Length, layout.Length, spec.FftSize, spec.Hop, _melWindow, _melCos, _melSin,
                _melFilters, spec.MelBins, layout.MaxFrames, (float)spec.Floor, natural ? 1 : 0, spec.Power == 1 ? 1 : 0, mel), "log-mel frames");
        }
        else
        {
            int start = spec.Center ? spec.FftSize / 2 : spec.ReflectPad;
            Check(AudioNative.amqe_log_mel_frames_at(_engine, samples, clip.Length, layout.Length, spec.FftSize, spec.Hop, _melWindow, _melCos,
                _melSin, _melFilters, spec.MelBins, layout.MaxFrames, (float)spec.Floor, natural ? 1 : 0, spec.Power == 1 ? 1 : 0, start,
                (float)spec.SpectrumEps, mel), "log-mel frames");
        }
        IntPtr features = scratch.Take(4L * spec.MelBins * Math.Max(1, layout.Frames));
        float extra = (float)(natural ? Math.Log(spec.Floor) : Math.Log10(spec.Floor));
        Check(AudioNative.amqe_log_mel_finish(_engine, mel, spec.MelBins, layout.MaxFrames, layout.Frames, layout.TotalFrames, extra,
            layout.HasSilentTail ? 1 : 0, (float)spec.DynamicRange, (float)spec.Offset, (float)spec.Divisor, features), "log-mel");
        return (features, layout);
    }

    /// <summary>A clip's log-mel features as the device computes them (the front end's own check).</summary>
    public LogMelFeatures LogMel(float[] clip, LogMelSpec spec)
    {
        using var scratch = new AudioScratch(this);
        var (features, layout) = DeviceLogMel(clip, spec, scratch);
        return new LogMelFeatures(spec.MelBins, layout.Frames, layout.ValidFrames, DownloadFloats(features, (long)spec.MelBins * layout.Frames));
    }

    // ── the towers' weights ────────────────────────────────────────────────

    /// <summary>Where a program's weights are: the store and the object holding them.</summary>
    private readonly record struct TowerSource(OperandStore Store, string Object)
    {
        public long[] Shape(string name) => Store.ShapeOf(Object, name);
        public bool Has(string name) => Store.ContainsTensor(Object, name);
        public float[] Widened(string name) => Store.ResolveWidened(Object, name, SegmentRead.Once).Values;
    }

    private (IntPtr Ptr, int Type)? CachedWeight(TowerSource src, string key) =>
        _audioWeights.TryGetValue(src.Object + "\n" + key, out var w) ? w : null;

    private (IntPtr Ptr, int Type) KeepWeight<T>(TowerSource src, string key, T[] data, int type) where T : unmanaged
    {
        Check(Native.amqe_alloc(out var ptr, (nuint)(data.LongLength * System.Runtime.CompilerServices.Unsafe.SizeOf<T>())), "audio weights");
        Upload(ptr, data);
        _audioWeights[src.Object + "\n" + key] = (ptr, type);
        return (ptr, type);
    }

    /// <summary>A matrix as stored: BF16 stays BF16, anything else goes up as f32.</summary>
    private (IntPtr Ptr, int Type) TowerMatrix(TowerSource src, string name)
    {
        if (CachedWeight(src, name) is { } w)
        {
            return w;
        }
        return src.Store.DtypeOf(src.Object, name) == Dtype.BF16
            ? KeepWeight(src, name, src.Store.ResolveBf16(src.Object, name, SegmentRead.Once).Bits, BF16)
            : KeepWeight(src, name, src.Widened(name), F32);
    }

    private IntPtr TowerVector(TowerSource src, string name) =>
        CachedWeight(src, name)?.Ptr ?? KeepWeight(src, name, src.Widened(name), F32).Ptr;

    private IntPtr TowerBias(TowerSource src, string stem) => src.Has(stem + ".bias") ? TowerVector(src, stem + ".bias") : IntPtr.Zero;

    private IntPtr AudioVector(string name) => TowerVector(new TowerSource(_audioStore!, AudioPlan.Tower), name);

    /// <summary>The engine's fused activation codes; null for one it does not fuse.</summary>
    private static int? FusedAct(string? fn) => fn switch
    {
        null => 0,
        "silu" => 1,
        "gelu_tanh" => 2,
        "relu" => 3,
        "sigmoid" => 4,
        "gelu_erf" => 5,
        _ => null,
    };

    /// <summary>The signal kernels' activation codes (amql_speech.cu).</summary>
    private static int SpeechAct(string? fn) => fn switch
    {
        null => 0,
        "silu" => 1,
        "gelu_tanh" => 2,
        "relu" => 3,
        "tanh" => 4,
        "gelu_erf" => 5,
        "sigmoid" => 6,
        "elu" => 7,
        _ => throw new UnsupportedOperatorException($"activation '{fn}'"),
    };

    /// <summary>y [rows × n] = act(x [rows × k] · Wᵀ + b), the activation fused where the engine can.</summary>
    private void TowerLinear((IntPtr Ptr, int Type) w, IntPtr bias, int n, int k, IntPtr x, int rows, IntPtr y, string? act, AudioScratch scratch,
        string what)
    {
        if (rows <= 0)
        {
            return;
        }
        IntPtr raw = scratch.Take(4L * rows * n);
        int fused = FusedAct(act) ?? 0;
        Check(Native.amqe_linear(_engine, w.Ptr, w.Type, n, k, x, k, rows, y, n, bias, IntPtr.Zero, n, 1f,
            fused, 0, raw, IntPtr.Zero, 0f, IntPtr.Zero, 0f, 0, IntPtr.Zero, IntPtr.Zero), what);
        scratch.Release(raw);
        if (FusedAct(act) is null)
        {
            Check(AudioNative.amqe_speech_elementwise(_engine, y, rows, rows, n, 0, SpeechAct(act), IntPtr.Zero, IntPtr.Zero, 0, 0f, 0f, y),
                what);
        }
    }

    private void AudioLinear(string stem, int n, int k, IntPtr x, int rows, IntPtr y, string? act, AudioScratch scratch)
    {
        var src = new TowerSource(_audioStore!, AudioPlan.Tower);
        TowerLinear(TowerMatrix(src, stem + ".weight"), TowerBias(src, stem), n, k, x, rows, y, act, scratch, $"audio '{stem}'");
    }

    /// <summary>Chunks of features a grid stage runs at once: as many as keep its largest buffer near 128 MB.</summary>
    private const long AudioGroupBytes = 128L << 20;

    /// <summary>The tower's output for a mono clip at the front end's rate, [rows × hidden].</summary>
    public float[] EncodeAudio(float[] clip, out int rows)
    {
        var plan = _audioPlan ?? throw new InvalidOperationException("the engine has no audio encoder");
        var store = _audioStore!;
        var steps = plan.Program.Flat().ToList();
        using var scratch = new AudioScratch(this);
        var (features, layout) = DeviceLogMel(clip, plan.FrontEnd, scratch);
        int bins = plan.FrontEnd.MelBins, frames = layout.Frames;

        // ── the grid stage: chunk, convolutions, flatten, run a group of chunks at a time ──
        int first = steps.FindIndex(s => s.Op == TowerStep.Ops.ChunkFrames);
        int flatten = steps.FindIndex(s => s.Op == TowerStep.Ops.FlattenChunks);
        if (first != 0 || flatten < 0 || steps.Take(flatten).Skip(1).Any(s => s.Op != TowerStep.Ops.Conv2d))
        {
            throw new UnsupportedOperatorException("the device runs a tower whose program chunks, convolves and flattens first");
        }
        int size = steps[0].Size, chunks = (frames + size - 1) / size;
        var heard = new int[chunks];
        for (int k = 0; k < chunks; k++)
        {
            heard[k] = Math.Clamp(layout.ValidFrames - k * size, 0, size);
        }
        // Shapes through the convolutions, for one chunk.
        var convs = steps.Skip(1).Take(flatten - 1).Select(s => (Step: s, Shape: store.ShapeOf(AudioPlan.Tower, s.Tensor + ".weight"))).ToList();
        int h = bins, w = size, c = 1;
        long largest = (long)h * w;
        foreach (var (s, shape) in convs)
        {
            int ho = TowerProgram.Convolved(h, (int)shape[2], s.Stride, s.Padding), wo = TowerProgram.Convolved(w, (int)shape[3], s.Stride, s.Padding);
            largest = Math.Max(largest, Math.Max((long)ho * wo * shape[1] * shape[2] * shape[3], (long)ho * wo * shape[0]));
            h = ho; w = wo; c = (int)shape[0];
            for (int k = 0; k < chunks; k++)
            {
                heard[k] = TowerProgram.Convolved(heard[k], (int)shape[3], s.Stride, s.Padding);
            }
        }
        int chunkRows = w, cols = c * h;
        int group = (int)Math.Clamp(AudioGroupBytes / (4L * largest), 1, chunks);
        IntPtr flat = scratch.Take(4L * chunks * chunkRows * cols);
        IntPtr bufA = scratch.Take(4L * group * largest), bufB = scratch.Take(4L * group * largest), colsBuf = scratch.Take(4L * group * largest);
        for (int g0 = 0; g0 < chunks; g0 += group)
        {
            int n = Math.Min(group, chunks - g0);
            // [n, bins, size, 1]: chunk k's frames, bin by bin; past the features, zero.
            Check(Native.amqe_memset(_engine, bufA, 0, (nuint)(4L * n * bins * size)), "audio chunks");
            for (int k = 0; k < n; k++)
            {
                int from = (g0 + k) * size, width = Math.Min(size, frames - from);
                if (width > 0)
                {
                    Check(Native.amqe_copy_rows(_engine, bufA + (nint)(4L * k * bins * size), (nuint)(4L * size),
                        features + (nint)(4L * from), (nuint)(4L * frames), (nuint)(4L * width), bins), "audio chunks");
                }
            }
            IntPtr x = bufA, y = bufB;
            int ch = 1, hh = bins, ww = size;
            foreach (var (s, shape) in convs)
            {
                int co = (int)shape[0], kh = (int)shape[2], kw = (int)shape[3];
                int ho = TowerProgram.Convolved(hh, kh, s.Stride, s.Padding), wo = TowerProgram.Convolved(ww, kw, s.Stride, s.Padding);
                Check(AudioNative.amqe_im2col_nhwc(_engine, x, n, hh, ww, ch, kh, kw, s.Stride, s.Padding, ho, wo, colsBuf), "audio im2col");
                AudioLinear(s.Tensor!, co, ch * kh * kw, colsBuf, n * ho * wo, y, s.Activation, scratch);
                (x, y) = (y, x);
                ch = co; hh = ho; ww = wo;
            }
            Check(AudioNative.amqe_flatten_nhwc(_engine, x, n, hh, ww, ch, flat + (nint)(4L * g0 * chunkRows * cols)), "audio flatten");
        }
        foreach (var buffer in new[] { bufA, bufB, colsBuf, features })
        {
            scratch.Release(buffer);
        }

        // ── the row stage, by the generic executor ──
        rows = chunks * chunkRows;
        var rowState = new RowState(flat, rows, cols) { PerChunk = Enumerable.Repeat(chunkRows, chunks).ToArray(), Heard = heard };
        var result = RunRowSteps(steps.Skip(flatten + 1), new TowerSource(store, AudioPlan.Tower), rowState, scratch, exact: false);
        rows = result.Rows;
        if (result.Cols != plan.Program.OutWidth)
        {
            throw new ContainerException($"the tower's program ends with {result.Cols} columns; the text model takes {plan.Program.OutWidth}");
        }
        return DownloadFloats(result.Ptr, (long)rows * result.Cols);
    }

    // ── the generic row executor ───────────────────────────────────────────

    /// <summary>The current tensor of a program over rows, and the chunk bookkeeping an encoder's rows carry.</summary>
    private sealed class RowState(IntPtr ptr, int rows, int cols)
    {
        public IntPtr Ptr = ptr;
        public int Rows = rows, Cols = cols;
        public int[]? PerChunk;
        public int[]? Heard;
    }

    /// <summary>Runs the steps of a program over rows on the device. With <paramref name="exact"/>, the
    /// products are plain f32 (no TF32, no BF16 activations, no FP16 attention).</summary>
    private RowState RunRowSteps(IEnumerable<TowerStep> steps, TowerSource src, RowState s, AudioScratch scratch, bool exact)
    {
        var saved = new Dictionary<string, (IntPtr Ptr, int Rows, int Cols)>(StringComparer.Ordinal);
        // Buffers the steps made, released once neither current nor in a register.
        var owned = new HashSet<IntPtr> { s.Ptr };
        bool wasExact = _exactPrefill;
        Check(Native.amqe_set_kv_format(_engine, 0), "audio");
        if (exact && !wasExact)
        {
            Check(Native.amqe_set_prefill_f32(_engine, 1), "audio precision");
        }
        IntPtr Out(long floats)
        {
            var ptr = scratch.Take(4L * Math.Max(1, floats));
            owned.Add(ptr);
            return ptr;
        }
        try
        {
            foreach (var step in steps)
            {
                int rows = s.Rows, cols = s.Cols;
                IntPtr cur = s.Ptr;
                switch (step.Op)
                {
                    case TowerStep.Ops.Linear:
                    {
                        var shape = src.Shape(step.Tensor + ".weight");
                        int n = (int)shape[0], k = (int)shape[1];
                        if (k != cols)
                        {
                            throw new ContainerException($"the tower's '{step.Tensor}' takes {k} columns; the step before gives {cols}");
                        }
                        IntPtr y = Out((long)rows * n);
                        TowerLinear(TowerMatrix(src, step.Tensor + ".weight"), TowerBias(src, step.Tensor!), n, k, cur, rows, y, step.Activation,
                            scratch, $"tower '{step.Tensor}'");
                        s.Ptr = y;
                        s.Cols = n;
                        break;
                    }
                    case TowerStep.Ops.Positions:
                    {
                        var table = new float[(long)rows * cols];
                        int r0 = 0;
                        foreach (int cr in s.PerChunk ?? throw new ContainerException("the tower adds positions to rows that are not chunked"))
                        {
                            for (int t = 0; t < cr; t++)
                            {
                                TowerProgram.Sinusoid(t, cols, step.MaxTimescale, table.AsSpan((r0 + t) * cols, cols));
                            }
                            r0 += cr;
                        }
                        IntPtr y = Out((long)rows * cols);
                        Check(Native.amqe_copy_async(_engine, y, cur, (nuint)(4L * rows * cols), 3), "audio positions");
                        IntPtr pe = scratch.Put(table);
                        Check(Native.amqe_add_scaled(_engine, y, pe, 1f, (long)rows * cols), "audio positions");
                        scratch.Release(pe);
                        s.Ptr = y;
                        break;
                    }
                    case TowerStep.Ops.KeepHeard:
                    {
                        var perChunk = s.PerChunk ?? throw new ContainerException("the tower keeps heard rows of rows that are not chunked");
                        var heard = s.Heard!;
                        int kept = perChunk.Select((cr, k) => Math.Min(cr, heard[k])).Sum();
                        IntPtr y = Out((long)kept * cols);
                        int r0 = 0, to = 0;
                        for (int k = 0; k < perChunk.Length; k++)
                        {
                            int take = Math.Min(perChunk[k], heard[k]);
                            if (take > 0)
                            {
                                Check(Native.amqe_copy_async(_engine, y + (nint)(4L * to * cols), cur + (nint)(4L * r0 * cols), (nuint)(4L * take * cols), 3), "audio rows");
                            }
                            r0 += perChunk[k];
                            to += take;
                            perChunk[k] = take;
                        }
                        s.Ptr = y;
                        s.Rows = kept;
                        break;
                    }
                    case TowerStep.Ops.LayerNorm:
                    case TowerStep.Ops.RmsNorm:
                    {
                        IntPtr y = Out((long)rows * cols);
                        bool layer = step.Op == TowerStep.Ops.LayerNorm;
                        Check(Native.amqe_norm(_engine, cur, cols, y, cols, rows, cols, TowerVector(src, step.Tensor + ".weight"), 0f,
                            layer ? TowerBias(src, step.Tensor!) : IntPtr.Zero, (float)step.Eps, layer ? 1 : 0), "tower norm");
                        s.Ptr = y;
                        break;
                    }
                    case TowerStep.Ops.Attention:
                        s.Ptr = TowerAttention(step, src, cur, rows, cols, scratch, Out, out int attnCols);
                        s.Cols = attnCols;
                        break;
                    case TowerStep.Ops.Save:
                        saved[step.Name!] = (cur, rows, cols);
                        break;
                    case TowerStep.Ops.Load:
                    {
                        var r = Register(saved, step.Name!);
                        (s.Ptr, s.Rows, s.Cols) = r;
                        break;
                    }
                    case TowerStep.Ops.Add:
                    {
                        var r = Register(saved, step.Name!);
                        if (r.Rows != rows || r.Cols != cols)
                        {
                            throw new ContainerException($"the tower adds '{step.Name}' [{r.Rows}×{r.Cols}] to [{rows}×{cols}]");
                        }
                        IntPtr y = Out((long)rows * cols);
                        Check(Native.amqe_copy_async(_engine, y, cur, (nuint)(4L * rows * cols), 3), "tower residual");
                        Check(Native.amqe_add_scaled(_engine, y, r.Ptr, 1f, (long)rows * cols), "tower residual");
                        s.Ptr = y;
                        break;
                    }
                    case TowerStep.Ops.Mul:
                    {
                        var r = Register(saved, step.Name!);
                        if (r.Cols != cols || (r.Rows != rows && r.Rows != 1 && rows != 1))
                        {
                            throw new ContainerException($"the tower multiplies [{rows}×{cols}] by '{step.Name}' [{r.Rows}×{r.Cols}]");
                        }
                        int outRows = Math.Max(rows, r.Rows);
                        IntPtr y = Out((long)outRows * cols);
                        Check(AudioNative.amqe_speech_elementwise(_engine, cur, rows, outRows, cols, 4, 0, IntPtr.Zero, r.Ptr, r.Rows, 0f, 0f, y), "tower mul");
                        s.Ptr = y;
                        s.Rows = outRows;
                        break;
                    }
                    case TowerStep.Ops.Conv1d:
                    {
                        s.Ptr = TowerConv1d(src, cur, rows, cols, step.Tensor!, step.Stride, step.Dilation, step.Groups, step.PadMode!, step.Activation,
                            scratch, Out, out int convRows, out int convCols);
                        s.Rows = convRows;
                        s.Cols = convCols;
                        break;
                    }
                    case TowerStep.Ops.ConvTranspose1d:
                    {
                        var shape = src.Shape(step.Tensor + ".weight");
                        if (shape.Length != 3 || shape[0] != cols)
                        {
                            throw new ContainerException($"the tower's '{step.Tensor}' does not take {cols} channels");
                        }
                        int co = (int)shape[1], kernel = (int)shape[2], stride = step.Stride;
                        int kept = Math.Max(0, (rows - 1) * stride + kernel - step.Trim);
                        int outRows = Math.Max(0, kept - step.TrimStart);
                        var w = TransposedTaps(src, step.Tensor + ".weight", cols, co, kernel);
                        IntPtr taps = scratch.Take(4L * rows * kernel * co);
                        TowerLinear(w, IntPtr.Zero, kernel * co, cols, cur, rows, taps, null, scratch, $"tower '{step.Tensor}'");
                        IntPtr y = Out((long)outRows * co);
                        if (step.TrimStart == 0)
                        {
                            Check(AudioNative.amqe_overlap_add(_engine, taps, rows, co, kernel, stride, outRows, TowerBias(src, step.Tensor!),
                                SpeechAct(step.Activation), y), "tower overlap-add");
                        }
                        else
                        {
                            // The rows from the start on, then the rows kept after the dropped ones.
                            IntPtr whole = scratch.Take(4L * Math.Max(1, kept) * co);
                            Check(AudioNative.amqe_overlap_add(_engine, taps, rows, co, kernel, stride, kept, TowerBias(src, step.Tensor!),
                                SpeechAct(step.Activation), whole), "tower overlap-add");
                            if (outRows > 0)
                            {
                                Check(Native.amqe_copy_rows(_engine, y, (nuint)(4L * co), whole + (nint)(4L * step.TrimStart * co), (nuint)(4L * co),
                                    (nuint)(4L * co), outRows), "tower trim");
                            }
                            scratch.Release(whole);
                        }
                        scratch.Release(taps);
                        s.Ptr = y;
                        s.Rows = outRows;
                        s.Cols = co;
                        break;
                    }
                    case TowerStep.Ops.ChainedSplitConv1d:
                    {
                        int parts = step.Parts, width = cols / parts;
                        if (cols % parts != 0)
                        {
                            throw new ContainerException($"the tower splits {cols} channels into {parts} parts");
                        }
                        IntPtr y = Out((long)rows * cols);
                        IntPtr slice = scratch.Take(4L * rows * width);
                        IntPtr previous = IntPtr.Zero;
                        for (int part = 0; part < parts; part++)
                        {
                            if (part == 0)
                            {
                                Check(AudioNative.amqe_copy_cols(_engine, y, cols, 0, cur, cols, 0, rows, width, rows), "tower split");
                                continue;
                            }
                            Check(AudioNative.amqe_copy_cols(_engine, slice, width, 0, cur, cols, part * width, rows, width, rows), "tower split");
                            if (part >= 2)
                            {
                                Check(Native.amqe_add_scaled(_engine, slice, previous, 1f, (long)rows * width), "tower split");
                            }
                            string stem = step.Tensor!.Replace("{k}", (part - 1).ToString(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
                            IntPtr output = TowerConv1d(src, slice, rows, width, stem, step.Stride, step.Dilation, 1, step.PadMode!, step.Activation,
                                scratch, bytes => scratch.Take(4L * Math.Max(1, bytes)), out int partRows, out int partCols);
                            if (partRows != rows || partCols != width)
                            {
                                throw new ContainerException($"the tower's '{stem}' changes the shape of its part");
                            }
                            Check(AudioNative.amqe_copy_cols(_engine, y, cols, part * width, output, width, 0, rows, width, rows), "tower split");
                            if (previous != IntPtr.Zero)
                            {
                                scratch.Release(previous);
                            }
                            previous = output;
                        }
                        if (previous != IntPtr.Zero)
                        {
                            scratch.Release(previous);
                        }
                        scratch.Release(slice);
                        s.Ptr = y;
                        break;
                    }
                    case TowerStep.Ops.Activate:
                    case TowerStep.Ops.SnakeBeta:
                    case TowerStep.Ops.Scale:
                    case TowerStep.Ops.Clamp:
                    {
                        IntPtr y = Out((long)rows * cols);
                        int kind = step.Op switch
                        {
                            TowerStep.Ops.Activate => 0,
                            TowerStep.Ops.SnakeBeta => 1,
                            TowerStep.Ops.Scale => 2,
                            _ => 3,
                        };
                        IntPtr a = step.Op switch
                        {
                            TowerStep.Ops.SnakeBeta => TowerVector(src, step.Tensor + ".alpha"),
                            TowerStep.Ops.Scale => TowerVector(src, step.Param!),
                            _ => IntPtr.Zero,
                        };
                        IntPtr b = step.Op == TowerStep.Ops.SnakeBeta ? TowerVector(src, step.Tensor + ".beta") : IntPtr.Zero;
                        float lo = step.Op == TowerStep.Ops.SnakeBeta ? (float)step.Eps : (float)step.Min;
                        Check(AudioNative.amqe_speech_elementwise(_engine, cur, rows, rows, cols, kind,
                            step.Op == TowerStep.Ops.Activate ? SpeechAct(step.Activation) : 0, a, b, 0, lo, (float)step.Max, y), $"tower {step.Op}");
                        s.Ptr = y;
                        break;
                    }
                    case TowerStep.Ops.SliceColumns:
                    {
                        if (step.Start + step.Width > cols)
                        {
                            throw new ContainerException($"the tower takes columns {step.Start}..{step.Start + step.Width - 1} of {cols}");
                        }
                        IntPtr y = Out((long)rows * step.Width);
                        Check(AudioNative.amqe_copy_cols(_engine, y, step.Width, 0, cur, cols, step.Start, rows, step.Width, rows), "tower slice");
                        s.Ptr = y;
                        s.Cols = step.Width;
                        break;
                    }
                    case TowerStep.Ops.ConcatColumns:
                    {
                        var parts = step.Names!.Select(n => Register(saved, n)).ToList();
                        int outRows = parts.Max(p => p.Rows), joinCols = parts.Sum(p => p.Cols);
                        if (parts.Any(p => p.Rows != outRows && p.Rows != 1))
                        {
                            throw new ContainerException("the tower joins registers of different row counts");
                        }
                        IntPtr y = Out((long)outRows * joinCols);
                        int at = 0;
                        foreach (var p in parts)
                        {
                            Check(AudioNative.amqe_copy_cols(_engine, y, joinCols, at, p.Ptr, p.Cols, 0, p.Rows, p.Cols, outRows), "tower join");
                            at += p.Cols;
                        }
                        s.Ptr = y;
                        s.Rows = outRows;
                        s.Cols = joinCols;
                        break;
                    }
                    case TowerStep.Ops.MeanRows:
                    case TowerStep.Ops.SoftmaxRows:
                    case TowerStep.Ops.PoolStats:
                    {
                        int kind = step.Op == TowerStep.Ops.MeanRows ? 0 : step.Op == TowerStep.Ops.SoftmaxRows ? 1 : 2;
                        IntPtr weights = IntPtr.Zero;
                        if (kind == 2 && step.Name is not null)
                        {
                            var r = Register(saved, step.Name);
                            if (r.Rows != rows || r.Cols != cols)
                            {
                                throw new ContainerException($"the tower pools [{rows}×{cols}] with weights '{step.Name}' of another shape");
                            }
                            weights = r.Ptr;
                        }
                        long size = kind == 0 ? cols : kind == 1 ? (long)rows * cols : 2L * cols;
                        IntPtr y = Out(size);
                        Check(AudioNative.amqe_column_reduce(_engine, cur, rows, cols, kind, weights, (float)step.Eps, y), $"tower {step.Op}");
                        s.Ptr = y;
                        if (kind != 1)
                        {
                            s.Rows = 1;
                        }
                        if (kind == 2)
                        {
                            s.Cols = 2 * cols;
                        }
                        break;
                    }
                    case TowerStep.Ops.CodeEmbedding:
                    {
                        if (step.First + step.Count > cols)
                        {
                            throw new ContainerException($"the tower reads codebooks {step.First}..{step.First + step.Count - 1} of {cols} columns of codes");
                        }
                        // The table's codebooks one after another, each a table of the codebook sum (scaled when averaged).
                        var (tables, dim) = CodeTable(src, step);
                        IntPtr y = Out((long)rows * dim);
                        Check(AudioNative.amqe_codebook_sum(_engine, cur, cols, step.First, step.Count, tables, step.Stride, dim, rows, y), "tower codes");
                        s.Ptr = y;
                        s.Cols = dim;
                        break;
                    }
                    case TowerStep.Ops.CodebookSum:
                    {
                        if (step.First + step.Count > cols)
                        {
                            throw new ContainerException($"the tower reads codebooks {step.First}..{step.First + step.Count - 1} of {cols} columns of codes");
                        }
                        var (tables, entries, dim) = CodebookTables(src, step);
                        IntPtr y = Out((long)rows * dim);
                        Check(AudioNative.amqe_codebook_sum(_engine, cur, cols, step.First, step.Count, tables, entries, dim, rows, y), "tower codebooks");
                        s.Ptr = y;
                        s.Cols = dim;
                        break;
                    }
                    default:
                        throw new UnsupportedOperatorException($"the device does not run tower step '{step.Op}' over rows");
                }
                // Release what neither the current tensor nor a register holds.
                if (s.Ptr != cur || step.Op is TowerStep.Ops.Load)
                {
                    var live = new HashSet<IntPtr>(saved.Values.Select(v => v.Ptr)) { s.Ptr };
                    owned.RemoveWhere(p =>
                    {
                        if (live.Contains(p))
                        {
                            return false;
                        }
                        scratch.Release(p);
                        return true;
                    });
                }
            }
        }
        finally
        {
            Native.amqe_set_reach(_engine, IntPtr.Zero);
            Native.amqe_set_kv_format(_engine, _kvFp4 ? 1 : 0);
            if (exact && !wasExact)
            {
                Native.amqe_set_prefill_f32(_engine, 0);
            }
        }
        return s;
    }

    private static (IntPtr Ptr, int Rows, int Cols) Register(Dictionary<string, (IntPtr Ptr, int Rows, int Cols)> saved, string name) =>
        saved.TryGetValue(name, out var r) ? r : throw new ContainerException($"the tower reads a register '{name}' it never saved");

    /// <summary>Rows of im2col made at a time: as many as keep it near 64 MB.</summary>
    private const long Im2ColBytes = 64L << 20;

    /// <summary>A conv1d over rows: depthwise by its own kernel, otherwise im2col and the engine's linear, a block of rows at a time.</summary>
    private IntPtr TowerConv1d(TowerSource src, IntPtr x, int rows, int cols, string stem, int stride, int dilation, int groups, string padMode,
        string? act, AudioScratch scratch, Func<long, IntPtr> output, out int outRows, out int outCols)
    {
        var shape = src.Shape(stem + ".weight");
        if (shape.Length != 3)
        {
            throw new ContainerException($"the tower's '{stem}' is not a conv1d weight");
        }
        int co = (int)shape[0], cig = (int)shape[1], kernel = (int)shape[2];
        stride = Math.Max(1, stride);
        dilation = Math.Max(1, dilation);
        groups = Math.Max(1, groups);
        if (cig * groups != cols || co % groups != 0)
        {
            throw new ContainerException($"the tower's '{stem}' takes {cig}×{groups} channels; the step before gives {cols}");
        }
        int effective = (kernel - 1) * dilation + 1, left, right;
        switch (padMode)
        {
            case "causal":
                (left, right) = TowerProgram.CausalPad(rows, kernel, stride, dilation);
                break;
            case "reflect_same":
                left = (effective - 1) / 2;
                right = effective - 1 - left;
                if ((left > 0 || right > 0) && Math.Max(left, right) >= rows)
                {
                    throw new ContainerException($"the tower reflects {Math.Max(left, right)} rows of a {rows}-row input");
                }
                break;
            default:
                left = right = 0;
                break;
        }
        int mode = padMode == "reflect_same" ? 1 : 0;
        int padded = rows + left + right;
        outRows = padded < effective ? 0 : (padded - effective) / stride + 1;
        outCols = co;
        IntPtr y = output((long)outRows * co);
        if (groups > 1)
        {
            if (cig != 1 || co != cols || stride != 1)
            {
                throw new UnsupportedOperatorException($"the device runs grouped conv1d '{stem}' only depthwise at stride 1");
            }
            Check(AudioNative.amqe_conv1d_depthwise(_engine, x, rows, cols, TowerVector(src, stem + ".weight"), TowerBias(src, stem), kernel,
                dilation, left, mode, outRows, SpeechAct(act), y), $"tower '{stem}'");
            return y;
        }
        var w = TowerMatrix(src, stem + ".weight");
        IntPtr bias = TowerBias(src, stem);
        int width = cols * kernel;
        if (kernel == 1 && stride == 1 && left == 0)
        {
            TowerLinear(w, bias, co, cols, x, outRows, y, act, scratch, $"tower '{stem}'");
            return y;
        }
        int block = (int)Math.Clamp(Im2ColBytes / (4L * width), 1, Math.Max(1, outRows));
        IntPtr colsBuf = scratch.Take(4L * block * width);
        for (int r0 = 0; r0 < outRows; r0 += block)
        {
            int n = Math.Min(block, outRows - r0);
            Check(AudioNative.amqe_conv1d_im2col(_engine, x, rows, cols, kernel, stride, dilation, left, mode, r0, n, colsBuf), $"tower '{stem}' im2col");
            TowerLinear(w, bias, co, width, colsBuf, n, y + (nint)(4L * r0 * co), act, scratch, $"tower '{stem}'");
        }
        scratch.Release(colsBuf);
        return y;
    }

    /// <summary>A transposed conv1d's [c × c' × k] weight as the matrix [k·c' × c] (row t·c' + o), kept in its stored precision.</summary>
    private (IntPtr Ptr, int Type) TransposedTaps(TowerSource src, string name, int ci, int co, int kernel)
    {
        string key = name + "#taps";
        if (CachedWeight(src, key) is { } w)
        {
            return w;
        }
        var weight = src.Widened(name);
        var taps = new float[(long)kernel * co * ci];
        for (int i = 0; i < ci; i++)
        {
            for (int o = 0; o < co; o++)
            {
                for (int t = 0; t < kernel; t++)
                {
                    taps[((long)t * co + o) * ci + i] = weight[((long)i * co + o) * kernel + t];
                }
            }
        }
        if (src.Store.DtypeOf(src.Object, name) == Dtype.BF16)
        {
            // Widened from BF16, so the narrowing is exact.
            return KeepWeight(src, key, Array.ConvertAll(taps, v => (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16)), BF16);
        }
        return KeepWeight(src, key, taps, F32);
    }

    /// <summary>A codebook step's tables, each divided row by row by its clamped usage, side by side: [count × entries × dim].</summary>
    private (IntPtr Tables, int Dim) CodeTable(TowerSource src, TowerStep step)
    {
        string key = $"{step.Tensor}#codes#{step.Count}#{step.Stride}#{step.Mean}";
        var shape = src.Shape(step.Tensor + ".weight");
        int dim = (int)shape[1];
        if (CachedWeight(src, key) is { } w)
        {
            return (w.Ptr, dim);
        }
        var table = src.Widened(step.Tensor + ".weight");
        long used = (long)step.Count * step.Stride * dim;
        var tables = new float[used];
        float scale = step.Mean ? 1f / step.Count : 1f;
        for (long i = 0; i < used; i++)
        {
            tables[i] = table[i] * scale;
        }
        return (KeepWeight(src, key, tables, F32).Ptr, dim);
    }

    private (IntPtr Tables, int Entries, int Dim) CodebookTables(TowerSource src, TowerStep step)
    {
        string key = $"{step.Tensor}#{step.Count}#{step.Eps}";
        var shape0 = src.Shape(step.Tensor!.Replace("{j}", "0", StringComparison.Ordinal) + ".embedding_sum");
        int entries = (int)shape0[0], dim = (int)shape0[1];
        if (CachedWeight(src, key) is { } w)
        {
            return (w.Ptr, entries, dim);
        }
        var tables = new float[(long)step.Count * entries * dim];
        for (int j = 0; j < step.Count; j++)
        {
            string stem = step.Tensor.Replace("{j}", j.ToString(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
            var sums = src.Widened(stem + ".embedding_sum");
            var usage = src.Widened(stem + ".cluster_usage");
            if (sums.Length != (long)entries * dim || usage.Length != entries)
            {
                throw new ContainerException($"the tower's codebook '{stem}' is not {entries} × {dim}");
            }
            for (int e = 0; e < entries; e++)
            {
                float n = MathF.Max(usage[e], (float)step.Eps);
                for (int d = 0; d < dim; d++)
                {
                    tables[((long)j * entries + e) * dim + d] = sums[(long)e * dim + d] / n;
                }
            }
        }
        return (KeepWeight(src, key, tables, F32).Ptr, entries, dim);
    }

    private IntPtr TowerAttention(TowerStep step, TowerSource src, IntPtr x, int rows, int cols, AudioScratch scratch, Func<long, IntPtr> output,
        out int outCols)
    {
        var qShape = src.Shape(step.Q + ".weight");
        var kShape = src.Shape(step.K + ".weight");
        var oShape = src.Shape(step.O + ".weight");
        int qWidth = (int)qShape[0], kWidth = (int)kShape[0], heads = step.Heads, d = qWidth / heads;
        if (qShape[1] != cols || qWidth % heads != 0 || kWidth % d != 0 || heads % (kWidth / d) != 0 || oShape[1] != qWidth)
        {
            throw new ContainerException($"the tower's attention '{step.Q}' does not fit {heads} heads over {cols} columns");
        }
        int kvHeads = kWidth / d;
        IntPtr q = scratch.Take(4L * rows * qWidth), k = scratch.Take(4L * rows * kWidth), v = scratch.Take(4L * rows * kWidth);
        void Project(string stem, int n, IntPtr y) =>
            TowerLinear(TowerMatrix(src, stem + ".weight"), TowerBias(src, stem), n, cols, x, rows, y, null, scratch, $"tower '{stem}'");
        Project(step.Q!, qWidth, q);
        Project(step.K!, kWidth, k);
        Project(step.V!, kWidth, v);
        if (step.RopeTheta > 0)
        {
            Check(AudioNative.amqe_rope_rows(_engine, q, rows, qWidth, d, (float)step.RopeTheta, 0), "tower rope");
            Check(AudioNative.amqe_rope_rows(_engine, k, rows, kWidth, d, (float)step.RopeTheta, 0), "tower rope");
        }
        IntPtr ctx = scratch.Take(4L * rows * qWidth);
        float scale = 1f / MathF.Sqrt(d);
        if (step.Causal)
        {
            // Each row sees itself and the rows before it, the last `window` of them with a window.
            Check(Native.amqe_set_reach(_engine, IntPtr.Zero), "tower attention");
            Check(Native.amqe_attention_rows(_engine, q, k, v, IntPtr.Zero, ctx, 0, rows, heads, kvHeads, d, scale, 0f, step.Window, 0),
                "tower attention");
        }
        else
        {
            var reaches = new Dictionary<int, IntPtr>();
            foreach (var (start, count) in TowerProgram.Windows(rows, step.Window))
            {
                if (!reaches.TryGetValue(count, out var reach))
                {
                    reach = scratch.Put(Enumerable.Range(0, count).Select(i => count - 1 - i).ToArray());
                    reaches[count] = reach;
                }
                Check(Native.amqe_set_reach(_engine, reach), "tower attention");
                Check(Native.amqe_attention_rows(_engine, q + (nint)(4L * start * qWidth), k + (nint)(4L * start * kWidth),
                    v + (nint)(4L * start * kWidth), IntPtr.Zero, ctx + (nint)(4L * start * qWidth), 0, count, heads, kvHeads, d, scale, 0f, 0, 0),
                    "tower attention");
            }
            Check(Native.amqe_set_reach(_engine, IntPtr.Zero), "tower attention");
        }
        outCols = (int)oShape[0];
        IntPtr y = output((long)rows * outCols);
        TowerLinear(TowerMatrix(src, step.O + ".weight"), TowerBias(src, step.O!), outCols, qWidth, ctx, rows, y, null, scratch, $"tower '{step.O}'");
        foreach (var buffer in new[] { q, k, v, ctx })
        {
            scratch.Release(buffer);
        }
        return y;
    }

    // ── signal programs: a speaker encoder, a codec decoder ────────────────

    private SpeakerEncoderPlan? _speakerPlan;
    private CodecDecoderPlan? _codecPlan;
    private OperandStore? _speechStore;

    /// <summary>Whether f32 products are kept exact while the signal programs run (default on: TF32 and
    /// BF16 activations cost a codec decoder's output tens of dB).</summary>
    public bool ExactSignalPrograms { get; set; } = true;

    /// <summary>Gives the engine a container's speaker encoder and/or codec decoder.</summary>
    public void UseSpeechModules(SpeakerEncoderPlan? speaker, CodecDecoderPlan? codec, OperandStore store)
    {
        RefuseDistributed("speech modules");
        _speakerPlan = speaker;
        _codecPlan = codec;
        _speechStore = store;
    }

    /// <summary>Runs any program over rows on the device (its weights under <paramref name="objectId"/>):
    /// input [rows × cols], row-major; returns the output and its shape.</summary>
    public float[] RunTowerRows(TowerProgram program, OperandStore store, string objectId, float[] input, int rows, int cols,
        out int outRows, out int outCols, bool exact = true)
    {
        if ((long)rows * cols != input.LongLength)
        {
            throw new ArgumentException($"{input.Length} values are not {rows} rows of {cols}");
        }
        using var scratch = new AudioScratch(this);
        var result = RunRowSteps(program.Flat(), new TowerSource(store, objectId), new RowState(scratch.Put(input), rows, cols), scratch, exact);
        outRows = result.Rows;
        outCols = result.Cols;
        return DownloadFloats(result.Ptr, (long)outRows * outCols);
    }

    /// <summary>The speaker embedding of a mono clip at the speaker encoder's rate, on the device.</summary>
    public float[] SpeakerEmbedding(float[] samples)
    {
        var plan = _speakerPlan ?? throw new InvalidOperationException("the engine has no speaker encoder");
        using var scratch = new AudioScratch(this);
        var (features, layout) = DeviceLogMel(samples, plan.FrontEnd, scratch);
        int bins = plan.FrontEnd.MelBins, frames = layout.Frames;
        if (frames == 0)
        {
            throw new ArgumentException($"a clip of {samples.Length} samples is too short for a speaker embedding");
        }
        // [bins × frames] → rows [frames × bins].
        IntPtr rowsPtr = scratch.Take(4L * frames * bins);
        for (int b = 0; b < bins; b++)
        {
            Check(AudioNative.amqe_copy_cols(_engine, rowsPtr, bins, b, features + (nint)(4L * b * frames), 1, 0, frames, 1, frames), "speaker rows");
        }
        scratch.Release(features);
        var result = RunRowSteps(plan.Program.Flat(), new TowerSource(_speechStore!, SpeakerEncoderPlan.Tower), new RowState(rowsPtr, frames, bins),
            scratch, ExactSignalPrograms);
        if (result.Rows != 1 || result.Cols != plan.Width)
        {
            throw new ContainerException($"the speaker encoder put out [{result.Rows}×{result.Cols}]; [1×{plan.Width}] was expected");
        }
        return DownloadFloats(result.Ptr, plan.Width);
    }

    /// <summary>Samples for codes [frames × codebooks] in one pass on the device (negative codes read as 0).</summary>
    public float[] DecodeCodes(int[] codes, int frames)
    {
        var plan = _codecPlan ?? throw new InvalidOperationException("the engine has no codec decoder");
        using var scratch = new AudioScratch(this);
        IntPtr y = DecodeOnDevice(plan, codes, 0, frames, scratch, out int samples);
        return DownloadFloats(y, samples);
    }

    /// <summary>As the reference decodes: chunks of <paramref name="chunkFrames"/> frames, each with up to
    /// <paramref name="leftContext"/> frames before it decoded and dropped (defaults: the container's).</summary>
    public float[] DecodeCodesChunked(int[] codes, int frames, int? chunkFrames = null, int? leftContext = null)
    {
        var plan = _codecPlan ?? throw new InvalidOperationException("the engine has no codec decoder");
        int size = chunkFrames ?? plan.ChunkFrames, context = leftContext ?? plan.LeftContext;
        if (size <= 0 || context < 0)
        {
            throw new ArgumentException("a chunk holds at least one frame and the left context is not negative");
        }
        var pcm = new List<float>(frames * plan.SamplesPerFrame);
        for (int start = 0; start < frames;)
        {
            int end = Math.Min(start + size, frames);
            int ctx = start - context > 0 ? context : start;
            using var scratch = new AudioScratch(this);
            IntPtr out0 = DecodeOnDevice(plan, codes, start - ctx, end - start + ctx, scratch, out int samples);
            pcm.AddRange(DownloadFloats(out0 + (nint)(4L * ctx * plan.SamplesPerFrame), samples - (long)ctx * plan.SamplesPerFrame));
            start = end;
        }
        return [.. pcm];
    }

    /// <summary>The samples of <paramref name="count"/> frames from <paramref name="from"/>, decoded alone, on the device.</summary>
    private IntPtr DecodeOnDevice(CodecDecoderPlan plan, int[] codes, int from, int count, AudioScratch scratch, out int samples)
    {
        int q = plan.Codebooks;
        if (codes.Length % q != 0 || (long)(from + count) * q > codes.Length)
        {
            throw new ArgumentException($"{codes.Length} codes do not hold frames {from}..{from + count - 1} of {q}");
        }
        var input = new float[(long)count * q];
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = Math.Max(0, codes[(long)from * q + i]);
        }
        var result = RunRowSteps(plan.Program.Flat(), new TowerSource(_speechStore!, CodecDecoderPlan.Tower), new RowState(scratch.Put(input), count, q),
            scratch, ExactSignalPrograms);
        samples = result.Rows;
        if (result.Cols != 1 || result.Rows > (long)count * plan.SamplesPerFrame || result.Rows <= (long)(count - 1) * plan.SamplesPerFrame)
        {
            throw new ContainerException($"the codec decoder put out [{result.Rows}×{result.Cols}] for {count} frames");
        }
        return result.Ptr;
    }
}
