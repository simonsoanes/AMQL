using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>Row-major image operators. Only native calls hold the shared GPU gate.
/// A phase may borrow its weights from the owning model.</summary>
internal sealed partial class ImageOps(OperandStore store, string component, Action<Action> turn,
    CancellationToken cancel, ImageWeightCache? cache = null) : IDisposable
{
    private readonly ImageWeights _weights = cache?.Rent(component, cancel) ?? new(turn);
    private Dictionary<string, (nint Device, int Rows, int Cols, float Scale)> _packed => _weights.Packed;
    private Dictionary<string, float[]> _vectors => _weights.Vectors;
    private (nint Device, int Rows, int Cols, float Scale)? _transient;

    private void YieldToForeground() => cache?.Yield(_weights, cancel);

    private void ReleaseTransient()
    {
        if (_transient is { } t) turn(() => CudaShim.FreeNvfp4(t.Device, t.Rows, t.Cols));
        _transient = null;
    }

    public float[] Vector(string name)
    {
        if (!_vectors.TryGetValue(name, out var v))
            _vectors[name] = v = store.ResolveWidened(component, name).Values;
        return v;
    }

    private (nint Device, int Rows, int Cols, float Scale)? Packed(string name)
    {
        cancel.ThrowIfCancellationRequested();
        if (_packed.TryGetValue(name, out var w)) return w;
        if (!CudaShim.Enabled || store.ResolveRawFp4(component, name) is not { Mxfp4: false } scaled) return null;
        if (cache != null && !Affordable(CudaShim.Nvfp4DeviceBytes(scaled.Rows, scaled.Cols))) cache.Trim();
        nint ptr = 0;
        turn(() => ptr = CudaShim.UploadNvfp4(scaled.Elements, scaled.Scales, scaled.Rows, scaled.Cols));
        if (ptr == 0) throw new ImageException($"Cannot allocate NVFP4 projection {name}.");
        var packed = (ptr, scaled.Rows, scaled.Cols, scaled.Global);
        // Kept for the phase while free memory leaves the reserve; otherwise used once and freed.
        if (Affordable(CudaShim.Nvfp4DeviceBytes(scaled.Rows, scaled.Cols))) _packed[name] = packed;
        else
        {
            _transient = packed;
            cache?.Trim();
        }
        return packed;
    }

    /// <summary>Whether a projection carries a bias.</summary>
    public bool HasBias(string stem) => _weights.Biases.TryGetValue(stem, out bool found)
        ? found : _weights.Biases[stem] = store.ContainsTensor(component, stem + ".bias");

    public float[] Linear(float[] x, string stem)
    {
        YieldToForeground();
        var y = Project(x, stem);
        if (HasBias(stem))
        {
            var bias = Vector(stem + ".bias");
            if (y.Length % bias.Length != 0) throw new ImageException($"Invalid bias for {stem}.");
            for (int i = 0; i < y.Length; i++) y[i] += bias[i % bias.Length];
        }
        return y;
    }

    private float[] Project(float[] x, string stem)
    {
        cancel.ThrowIfCancellationRequested();
        string name = stem + ".weight";
        if (Packed(name) is not { } w)
        {
            if (_dense.TryGetValue(name, out var resident)) return Multiply(x, null, resident.Rows, resident.Cols, name);
            var tensor = store.ResolveWidened(component, name);
            return Multiply(x, tensor.Values, checked((int)tensor.Shape[0]), checked((int)tensor.Shape[1]), name);
        }
        if (x.Length % w.Cols != 0) throw new ImageException($"Invalid input for {name}.");
        float[]? y = null;
        try
        {
            turn(() =>
            {
                if (!CudaShim.TryGemmNvfp4(x, x.Length / w.Cols, w.Cols, w.Device, w.Rows, w.Scale, out y))
                    throw new ImageException($"NVFP4 projection failed at {name}.");
            });
        }
        finally { ReleaseTransient(); }
        return y!;
    }

    // Dense weights (convolutions, and projections not stored in NVFP4) keep the checkpoint
    // precision and use the same F16 GEMM as vision. A weight named by key is uploaded once per
    // phase and kept while free device memory leaves the reserve; otherwise it is uploaded for
    // the call and freed, as a weight too large to keep must be.
    private Dictionary<string, (nint Ptr, int Rows, int Cols)> _dense => _weights.Dense;

    internal bool IsResident(string key) => _dense.ContainsKey(key);

    private static bool Affordable(long bytes)
    {
        if (!CudaShim.TryMemoryInfo(out long free, out long total)) return false;
        long reserve = Math.Max(2L << 30, total / 10);
        return free - bytes > reserve;
    }

    private float[] Multiply(float[] x, float[]? weights, int rows, int cols, string? key = null)
    {
        int count = x.Length / cols;
        if (x.Length % cols != 0 || (weights != null && weights.Length != checked(rows * cols)))
            throw new ImageException("Invalid image projection dimensions.");
        float[]? result = null;
        if (CudaShim.Enabled)
        {
            turn(() =>
            {
                nint ptr;
                bool keep = false;
                if (key != null && _dense.TryGetValue(key, out var resident)) (ptr, keep) = (resident.Ptr, true);
                else
                {
                    ptr = CudaShim.UploadActivationF16(weights ?? throw new ImageException($"Weight {key} was released."), rows, cols);
                    if (ptr == 0) throw new ImageException("Image projection upload failed.");
                    if (key != null && Affordable(2L * rows * cols))
                    {
                        _dense[key] = (ptr, rows, cols);
                        keep = true;
                    }
                }
                try
                {
                    if (!CudaShim.TryGemmTransposedB(x, count, cols, ptr, rows, out result))
                        throw new ImageException("Image projection failed.");
                }
                finally { if (!keep) CudaShim.FreeActivation(ptr); }
            });
            return result!;
        }
        if (weights == null) throw new ImageException($"Weight {key} is not on the host.");
        var output = new float[checked(count * rows)];
        Parallel.For(0, count, new ParallelOptions { CancellationToken = cancel }, i =>
        {
            for (int j = 0; j < rows; j++)
                output[i * rows + j] = Dot(x, i * cols, weights, j * cols, cols);
        });
        return output;
    }

    private static float Dot(float[] a, int ai, float[] b, int bi, int n)
    {
        int i = 0, lanes = System.Numerics.Vector<float>.Count;
        float sum = 0;
        for (; i <= n - lanes; i += lanes)
            sum += System.Numerics.Vector.Dot(new System.Numerics.Vector<float>(a, ai + i),
                new System.Numerics.Vector<float>(b, bi + i));
        for (; i < n; i++) sum += a[ai + i] * b[bi + i];
        return sum;
    }

    // A causal prefix followed by a single bidirectional image block. Giving every
    // image query the final key position expresses that mask in the GQA kernel.
    public float[] Attention(float[] q, float[] k, float[] v, int heads, int kvHeads, int dim, int prefix)
    {
        cancel.ThrowIfCancellationRequested();
        int n = q.Length / (heads * dim);
        if (q.Length != n * heads * dim || k.Length != n * kvHeads * dim || v.Length != k.Length)
            throw new ImageException("Invalid image attention shape.");
        float scale = 1 / MathF.Sqrt(dim);
        var result = new float[q.Length];
        if (TryDeviceAttention(q, k, v, result, n, prefix, heads, kvHeads, dim)) return result;
        int[] keys = Enumerable.Range(0, n).ToArray();
        int[] queries = keys.Select(i => i < prefix ? i : n - 1).ToArray();
        // The shared GQA kernel is the fallback for a backend without the image entry; its
        // scratch is sized for chat lengths, and a failure there disables the device.
        if (CudaShim.Enabled && n <= 11000 && !_imageAttention)
        {
            bool done = false;
            turn(() => done = CudaShim.TryAttentionGqa(q, n, k, n, v, result, heads, kvHeads, dim,
                scale, 0, 0, null, queries, keys));
            if (done) return result;
        }
        Parallel.For(0, n * heads, new ParallelOptions { CancellationToken = cancel }, row =>
        {
            int start = row * dim, head = row % heads * kvHeads / heads;
            var scores = new float[queries[row / heads] + 1];
            float max = float.NegativeInfinity, total = 0;
            for (int j = 0; j < scores.Length; j++)
            {
                scores[j] = Dot(q, start, k, (j * kvHeads + head) * dim, dim) * scale;
                max = Math.Max(max, scores[j]);
            }
            for (int j = 0; j < scores.Length; j++) total += scores[j] = MathF.Exp(scores[j] - max);
            for (int j = 0; j < scores.Length; j++)
            {
                int offset = (j * kvHeads + head) * dim;
                float weight = scores[j] / total;
                for (int d = 0; d < dim; d++) result[start + d] += weight * v[offset + d];
            }
        });
        return result;
    }

    [System.Runtime.InteropServices.DllImport("amql_cuda")]
    private static extern int amql_image_attention(float[] q, float[] k, float[] v, [System.Runtime.InteropServices.Out] float[] output,
        int n, int prefix, int heads, int dim);

    private static bool _imageAttention;

    /// <summary>Attention calls served by the device entry, for tests and diagnostics.</summary>
    internal static int DeviceAttentionCalls;

    // Query-tiled device attention for any length: grouped K/V heads are shared out first.
    // A failure (memory short) leaves the device usable and takes the host path.
    private bool TryDeviceAttention(float[] q, float[] k, float[] v, float[] result, int n, int prefix,
        int heads, int kvHeads, int dim)
    {
        if (!CudaShim.Enabled || Environment.GetEnvironmentVariable("AMQL_IMAGE_REFERENCE") == "1") return false;
        if (kvHeads != heads)
        {
            if (heads % kvHeads != 0) return false;
            k = Share(k, n, heads, kvHeads, dim);
            v = Share(v, n, heads, kvHeads, dim);
        }
        int status = -1;
        try
        {
            turn(() => status = amql_image_attention(q, k, v, result, n, prefix, heads, dim));
            _imageAttention = true;
        }
        catch (EntryPointNotFoundException) { return false; }
        if (status != 0) Array.Clear(result);
        else Interlocked.Increment(ref DeviceAttentionCalls);
        return status == 0;
    }

    private static float[] Share(float[] x, int n, int heads, int kvHeads, int dim)
    {
        var y = new float[checked(n * heads * dim)];
        int group = heads / kvHeads;
        for (int row = 0; row < n; row++)
        for (int head = 0; head < heads; head++)
            Array.Copy(x, (row * kvHeads + head / group) * dim, y, (row * heads + head) * dim, dim);
        return y;
    }

    public static float Silu(float x) => x / (1 + MathF.Exp(-x));

    public float[] FeedForward(float[] x, string gate, string up, string down)
    {
        var g = Linear(x, gate);
        var u = Linear(x, up);
        for (int i = 0; i < g.Length; i++) g[i] = Silu(g[i]) * u[i];
        return Linear(g, down);
    }

    public static float[] Norm(float[] x, int cols, float eps, float[]? gains = null,
        bool center = false, float offset = 0)
    {
        if (x.Length % cols != 0 || (gains != null && gains.Length != cols))
            throw new ImageException("Invalid normalization shape.");
        var y = new float[x.Length];
        for (int start = 0; start < x.Length; start += cols)
        {
            float mean = 0, square = 0;
            if (center)
            {
                for (int i = 0; i < cols; i++) mean += x[start + i];
                mean /= cols;
            }
            for (int i = 0; i < cols; i++)
            {
                float value = x[start + i] - mean;
                square += value * value;
            }
            float inv = 1 / MathF.Sqrt(square / cols + eps);
            for (int i = 0; i < cols; i++)
                y[start + i] = (x[start + i] - mean) * inv * (gains == null ? 1 : gains[i] + offset);
        }
        return y;
    }

    public static float[] Add(float[] x, float[] delta)
    {
        if (x.Length != delta.Length) throw new ImageException("Invalid residual shape.");
        for (int i = 0; i < x.Length; i++) x[i] += delta[i];
        return x;
    }

    public void Dispose()
    {
        ReleaseTransient();
        if (cache != null && !cancel.IsCancellationRequested) cache.Return(component, _weights);
        else _weights.Dispose();
    }
}
