using System.Runtime.InteropServices;
using Amql.Inference.Audio;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Inference;

public sealed partial class GpuEngine
{
    private AudioPlan? _audioPlan;
    private OperandStore? _audioStore;

    /// <summary>The tower's weights on the device, by tensor name: BF16 matrices, f32 vectors and filters.
    /// Uploaded when the first clip comes and kept while the engine lives (a speech model's tower is small).</summary>
    private readonly Dictionary<string, IntPtr> _audioWeights = new(StringComparer.Ordinal);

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

    private void FreeAudio()
    {
        foreach (var ptr in _audioWeights.Values)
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
        public static extern int amqe_log_mel_finish(IntPtr e, IntPtr mel, int bins, int computed, int frames, int total,
            float extra, int hasExtra, float range, float offset, float divisor, IntPtr output);

        [DllImport(Lib)]
        public static extern int amqe_im2col_nhwc(IntPtr e, IntPtr x, int n, int h, int w, int c, int kh, int kw, int stride, int pad,
            int ho, int wo, IntPtr cols);

        [DllImport(Lib)]
        public static extern int amqe_flatten_nhwc(IntPtr e, IntPtr x, int n, int h, int w, int c, IntPtr output);
    }

    /// <summary>Device memory taken for one clip, freed together.</summary>
    private sealed class AudioScratch(GpuEngine engine) : IDisposable
    {
        private readonly List<IntPtr> _held = [];

        public IntPtr Take(long bytes)
        {
            Check(Native.amqe_alloc(out var ptr, (nuint)Math.Max(16, bytes)), "audio memory");
            _held.Add(ptr);
            return ptr;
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
        IntPtr samples = scratch.Put(clip.Length == 0 ? new float[1] : clip);
        IntPtr mel = scratch.Take(4L * spec.MelBins * layout.MaxFrames);
        bool natural = spec.Log == "ln";
        Check(AudioNative.amqe_log_mel_frames(_engine, samples, clip.Length, layout.Length, spec.FftSize, spec.Hop, _melWindow, _melCos, _melSin,
            _melFilters, spec.MelBins, layout.MaxFrames, (float)spec.Floor, natural ? 1 : 0, spec.Power == 1 ? 1 : 0, mel), "log-mel frames");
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

    // ── the tower's weights ────────────────────────────────────────────────

    private IntPtr AudioMatrix(string name)
    {
        if (_audioWeights.TryGetValue(name, out var ptr))
        {
            return ptr;
        }
        var store = _audioStore!;
        ushort[] bits;
        if (store.DtypeOf(AudioPlan.Tower, name) == Dtype.BF16)
        {
            bits = store.ResolveBf16(AudioPlan.Tower, name, SegmentRead.Once).Bits;
        }
        else
        {
            bits = Array.ConvertAll(store.ResolveWidened(AudioPlan.Tower, name, SegmentRead.Once).Values, v =>
            {
                uint b = BitConverter.SingleToUInt32Bits(v), low = b & 0xFFFF, up = b >> 16;
                return (ushort)(low > 0x8000 || (low == 0x8000 && (up & 1) == 1) ? up + 1 : up);
            });
        }
        Check(Native.amqe_alloc(out ptr, (nuint)(bits.LongLength * 2)), "audio weights");
        Upload(ptr, bits);
        _audioWeights[name] = ptr;
        return ptr;
    }

    private IntPtr AudioVector(string name)
    {
        if (_audioWeights.TryGetValue(name, out var ptr))
        {
            return ptr;
        }
        var values = _audioStore!.ResolveWidened(AudioPlan.Tower, name, SegmentRead.Once).Values;
        Check(Native.amqe_alloc(out ptr, (nuint)(values.LongLength * 4)), "audio weights");
        Upload(ptr, values);
        _audioWeights[name] = ptr;
        return ptr;
    }

    private IntPtr AudioBias(string stem) =>
        _audioStore!.ContainsTensor(AudioPlan.Tower, stem + ".bias") ? AudioVector(stem + ".bias") : IntPtr.Zero;

    private static int ActCode(string? fn) => fn switch
    {
        null => 0,
        "silu" => 1,
        "gelu_tanh" => 2,
        "relu" => 3,
        "gelu_erf" => 5,
        _ => throw new UnsupportedOperatorException($"activation '{fn}'"),
    };

    /// <summary>y [rows × n] = act(x [rows × k] · Wᵀ + b).</summary>
    private void AudioLinear(string stem, int n, int k, IntPtr x, int rows, IntPtr y, string? act, AudioScratch scratch)
    {
        IntPtr raw = scratch.Take(4L * rows * n);
        Check(Native.amqe_linear(_engine, AudioMatrix(stem + ".weight"), BF16, n, k, x, k, rows, y, n, AudioBias(stem), IntPtr.Zero, n, 1f,
            ActCode(act), 0, raw, IntPtr.Zero, 0f, IntPtr.Zero, 0f, 0, IntPtr.Zero, IntPtr.Zero), $"audio '{stem}'");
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

        // ── the row stage ──
        rows = chunks * chunkRows;
        var perChunk = Enumerable.Repeat(chunkRows, chunks).ToArray();
        IntPtr cur = flat;
        var saved = new Dictionary<string, IntPtr>(StringComparer.Ordinal);
        Check(Native.amqe_set_kv_format(_engine, 0), "audio");
        try
        {
            foreach (var step in steps.Skip(flatten + 1))
            {
                switch (step.Op)
                {
                    case TowerStep.Ops.Linear:
                    {
                        var shape = store.ShapeOf(AudioPlan.Tower, step.Tensor + ".weight");
                        int n = (int)shape[0], k = (int)shape[1];
                        if (k != cols)
                        {
                            throw new ContainerException($"the tower's '{step.Tensor}' takes {k} columns; the step before gives {cols}");
                        }
                        IntPtr y = scratch.Take(4L * rows * n);
                        AudioLinear(step.Tensor!, n, k, cur, rows, y, step.Activation, scratch);
                        cur = y;
                        cols = n;
                        break;
                    }
                    case TowerStep.Ops.Positions:
                    {
                        var table = new float[(long)rows * cols];
                        int r0 = 0;
                        foreach (int cr in perChunk)
                        {
                            for (int t = 0; t < cr; t++)
                            {
                                TowerProgram.Sinusoid(t, cols, step.MaxTimescale, table.AsSpan((r0 + t) * cols, cols));
                            }
                            r0 += cr;
                        }
                        Check(Native.amqe_add_scaled(_engine, cur, scratch.Put(table), 1f, (long)rows * cols), "audio positions");
                        break;
                    }
                    case TowerStep.Ops.KeepHeard:
                    {
                        int kept = perChunk.Select((cr, k) => Math.Min(cr, heard[k])).Sum();
                        IntPtr y = scratch.Take(4L * Math.Max(1, kept) * cols);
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
                        cur = y;
                        rows = kept;
                        break;
                    }
                    case TowerStep.Ops.LayerNorm:
                    {
                        IntPtr y = scratch.Take(4L * rows * cols);
                        Check(Native.amqe_norm(_engine, cur, cols, y, cols, rows, cols, AudioVector(step.Tensor + ".weight"), 0f,
                            AudioBias(step.Tensor!), (float)step.Eps, 1), "audio norm");
                        cur = y;
                        break;
                    }
                    case TowerStep.Ops.Attention:
                        cur = AudioAttention(step, cur, rows, cols, scratch);
                        break;
                    case TowerStep.Ops.Save:
                        saved[step.Name!] = cur;
                        break;
                    case TowerStep.Ops.Add:
                    {
                        IntPtr y = scratch.Take(4L * rows * cols);
                        Check(Native.amqe_copy_async(_engine, y, cur, (nuint)(4L * rows * cols), 3), "audio residual");
                        Check(Native.amqe_add_scaled(_engine, y, saved[step.Name!], 1f, (long)rows * cols), "audio residual");
                        cur = y;
                        break;
                    }
                    default:
                        throw new UnsupportedOperatorException($"the device does not run tower step '{step.Op}' after the grid stage");
                }
            }
        }
        finally
        {
            Native.amqe_set_reach(_engine, IntPtr.Zero);
            Native.amqe_set_kv_format(_engine, _kvFp4 ? 1 : 0);
        }
        if (cols != plan.Program.OutWidth)
        {
            throw new ContainerException($"the tower's program ends with {cols} columns; the text model takes {plan.Program.OutWidth}");
        }
        return DownloadFloats(cur, (long)rows * cols);
    }

    private IntPtr AudioAttention(TowerStep step, IntPtr x, int rows, int cols, AudioScratch scratch)
    {
        int heads = step.Heads, d = cols / heads;
        IntPtr q = scratch.Take(4L * rows * cols), k = scratch.Take(4L * rows * cols), v = scratch.Take(4L * rows * cols);
        AudioLinear(step.Q!, cols, cols, x, rows, q, null, scratch);
        AudioLinear(step.K!, cols, cols, x, rows, k, null, scratch);
        AudioLinear(step.V!, cols, cols, x, rows, v, null, scratch);
        IntPtr ctx = scratch.Take(4L * rows * cols);
        var reaches = new Dictionary<int, IntPtr>();
        foreach (var (start, count) in TowerProgram.Windows(rows, step.Window))
        {
            if (!reaches.TryGetValue(count, out var reach))
            {
                reach = scratch.Put(Enumerable.Range(0, count).Select(i => count - 1 - i).ToArray());
                reaches[count] = reach;
            }
            nint at = (nint)(4L * start * cols);
            Check(Native.amqe_set_reach(_engine, reach), "audio attention");
            Check(Native.amqe_attention_rows(_engine, q + at, k + at, v + at, IntPtr.Zero, ctx + at, 0, count, heads, heads, d,
                1f / MathF.Sqrt(d), 0f, 0, 0), "audio attention");
        }
        Check(Native.amqe_set_reach(_engine, IntPtr.Zero), "audio attention");
        IntPtr y = scratch.Take(4L * rows * cols);
        AudioLinear(step.O!, cols, cols, ctx, rows, y, null, scratch);
        return y;
    }
}
