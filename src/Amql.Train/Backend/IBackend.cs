namespace Amql.Train;

/// <summary>Where a training run's tensors live and its kernels run.</summary>
public enum DeviceKind
{
    Cpu,
    Cuda,
}

public enum ActKind
{
    Silu = 1,
    GeluTanh = 2,
    Relu = 3,
    Sigmoid = 4,
    Identity = 5,
}

public enum NormKind
{
    Rms = 0,
    Layer = 1,
}

/// <summary>
/// A dense f32 matrix of <see cref="Rows"/> × <see cref="Cols"/>, row-major, held
/// by one backend: a managed array on the CPU, a device allocation under CUDA.
/// Every training tensor is two-dimensional; a vector is one row.
/// </summary>
public sealed class Tensor : IDisposable
{
    internal Tensor(IBackend backend, int rows, int cols, float[]? host, IntPtr device)
    {
        Backend = backend;
        Rows = rows;
        Cols = cols;
        Host = host;
        Device = device;
    }

    public IBackend Backend { get; }
    public int Rows { get; }
    public int Cols { get; }
    public long Length => (long)Rows * Cols;

    internal float[]? Host { get; set; }
    internal Tensor Storage => _owner ?? this;
    private Tensor? _owner;
    // The engine owns the weight. Only a temporary widened copy belongs to this backend.
    internal bool Borrowed { get; init; }
    internal IntPtr Packed;
    internal IntPtr Wide;
    // Moved to the host while the device is short (CudaBackend.Park): its values, until a kernel next reads it.
    internal float[]? Parked;
    internal IntPtr Device
    {
        get
        {
            var t = Storage;
            if (t.Wide != IntPtr.Zero)
            {
                return t.Wide;
            }
            if (t.Parked is not null)
            {
                return ((CudaBackend)Backend).Unpark(t);
            }
            return t.Packed == IntPtr.Zero ? t.Wide : ((CudaBackend)Backend).Expand(t);
        }
        set => Wide = value;
    }
    public bool Disposed { get; private set; }

    /// <summary>The same storage seen as another shape of the same length.</summary>
    public Tensor View(int rows, int cols)
    {
        if ((long)rows * cols != Length)
        {
            throw new ArgumentException($"a view of {rows}x{cols} over {Rows}x{Cols}");
        }
        return new Tensor(Backend, rows, cols, Host, IntPtr.Zero) { IsView = true, _owner = Storage };
    }

    internal Tensor PrefixRows(int rows)
    {
        if (rows < 1 || rows > Rows) throw new ArgumentOutOfRangeException(nameof(rows));
        return new Tensor(Backend, rows, Cols, Host, IntPtr.Zero) { IsView = true, _owner = Storage };
    }

    internal bool IsView { get; init; }

    public float[] ToArray()
    {
        var result = new float[Length];
        Backend.Download(this, result);
        return result;
    }

    public void Dispose()
    {
        if (Disposed)
        {
            return;
        }
        Disposed = true;
        if (!IsView)
        {
            Backend.Release(this);
        }
    }

    public override string ToString() => $"Tensor[{Rows}x{Cols}] on {Backend.Kind}";
}

/// <summary>Integer indices (token ids, column maps, positions) on a backend.</summary>
public sealed class IndexTensor : IDisposable
{
    internal IndexTensor(IBackend backend, int length, int[]? host, IntPtr device)
    {
        Backend = backend;
        Length = length;
        Host = host;
        Device = device;
    }

    public IBackend Backend { get; }
    public int Length { get; }
    internal int[]? Host { get; }
    internal IntPtr Device { get; }

    /// <summary>The lowest and highest index, noted at upload where the values pass through the host (a device
    /// backend keeps no host copy), so a kernel's caller can check a range without reading the device back.
    /// Null where the backend did not note them.</summary>
    internal (int Min, int Max)? Range { get; init; }
    private bool _disposed;

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        Backend.Release(this);
    }
}

/// <summary>The softmax attention of one batch of equal-length sequences.</summary>
public readonly record struct AttentionShape(
    int Batch, int Seq, int QHeads, int KvHeads, int HeadDim,
    float Scale, float Softcap, bool Causal, int Window)
{
    public int QDim => QHeads * HeadDim;
    public int KvDim => KvHeads * HeadDim;

    /// <summary>When positive, only the last this many rows of each sequence are queries: q and
    /// the output are [Batch·Queries, QDim], probabilities [Batch·QHeads·Queries, Seq], and query
    /// i stands at row Seq − Queries + i for the causal mask and the window. Zero: every row.</summary>
    public int Queries { get; init; }

    /// <summary>The query rows of each sequence.</summary>
    public int QueryRows => Queries > 0 ? Queries : Seq;
}

/// <summary>The gated delta-rule recurrence of one batch of equal-length sequences.</summary>
public readonly record struct DeltaShape(int Batch, int Seq, int Heads, int KeyDim, int ValueDim, float Scale, int Chunk)
{
    public int Chunks => (Seq + Chunk - 1) / Chunk;

    /// <summary>Floats of the per-chunk saved states.</summary>
    public long CheckpointLength => (long)Batch * Chunks * Heads * KeyDim * ValueDim;
}

/// <summary>
/// The kernels a training step needs, each with its exact backward. Two
/// implementations: <see cref="CpuBackend"/> (managed) and
/// <see cref="CudaBackend"/> (amql_cuda.dll). Every backward kernel ADDS into its
/// gradient outputs, so a tensor read by several ops collects all of them.
/// </summary>
public partial interface IBackend : IDisposable
{
    DeviceKind Kind { get; }
    string Describe();

    // ── storage ──
    Tensor Alloc(int rows, int cols);
    Tensor Zeros(int rows, int cols);
    IndexTensor Indices(ReadOnlySpan<int> values);
    void Release(Tensor t);
    void Release(IndexTensor t);
    void Upload(Tensor t, ReadOnlySpan<float> source);
    void Download(Tensor t, Span<float> target);
    void Fill(Tensor t, float value);
    void Copy(Tensor source, Tensor target);

    /// <summary>Bytes currently allocated (device or managed) by this backend.</summary>
    long AllocatedBytes { get; }

    // ── elementwise ──
    /// <summary>y = a·x + b·y (x and y the same length; y may be x).</summary>
    void Axpby(float a, Tensor x, float b, Tensor y);

    /// <summary>y = x ⊙ z, or y += x ⊙ z.</summary>
    void Mul(Tensor x, Tensor z, Tensor y, bool accumulate);

    /// <summary>y = act(x).</summary>
    void Act(ActKind kind, Tensor x, Tensor y);

    /// <summary>dx += dy ⊙ act'(x).</summary>
    void ActBackward(ActKind kind, Tensor x, Tensor dy, Tensor dx);

    /// <summary>y = act(g) ⊙ u.</summary>
    void Glu(ActKind kind, Tensor g, Tensor u, Tensor y);

    /// <summary>dg += dy ⊙ u ⊙ act'(g); du += dy ⊙ act(g).</summary>
    void GluBackward(ActKind kind, Tensor g, Tensor u, Tensor dy, Tensor dg, Tensor du);

    /// <summary>y = cap · tanh(x / cap).</summary>
    void Softcap(float cap, Tensor x, Tensor y);

    /// <summary>dx += dy ⊙ (1 − (y/cap)²), y the softcap's output.</summary>
    void SoftcapBackward(float cap, Tensor y, Tensor dy, Tensor dx);

    // ── rows and columns ──
    /// <summary>y[r, :] += v (v one row of y's width).</summary>
    void AddRowVector(Tensor y, Tensor v);

    /// <summary>dv += Σ_r dy[r, :].</summary>
    void SumRows(Tensor dy, Tensor dv);

    /// <summary>y[r, j] = x[r, idx[j]].</summary>
    void GatherCols(Tensor x, IndexTensor idx, Tensor y);

    /// <summary>dx[r, idx[j]] += dy[r, j].</summary>
    void ScatterColsAdd(Tensor dy, IndexTensor idx, Tensor dx);

    /// <summary>y[i, :] = table[ids[i], :].</summary>
    void Embedding(Tensor table, IndexTensor ids, Tensor y);

    /// <summary>dtable[ids[i], :] += dy[i, :].</summary>
    void EmbeddingBackward(IndexTensor ids, Tensor dy, Tensor dtable);

    // ── matrix products ──
    /// <summary>Row-major C = α·op(A)·op(B) + β·C over sub-matrices at the given
    /// offsets and leading dimensions: op(A) is m×k, op(B) k×n, C m×n.</summary>
    void Gemm(bool transA, bool transB, int m, int n, int k, float alpha,
        Tensor a, long aOffset, int lda, Tensor b, long bOffset, int ldb,
        float beta, Tensor c, long cOffset, int ldc);

    // ── norms ──
    /// <summary>Normalises each row of <paramref name="width"/> (rows = x.Length / width):
    /// y = norm(x)·(w + offset) + bias. <paramref name="stats"/> (rows × 2) keeps the
    /// inverse RMS (or σ) and the mean for the backward. A null weight is all ones.</summary>
    void NormForward(NormKind kind, int width, Tensor x, Tensor? w, float offset, Tensor? bias, float eps, Tensor y, Tensor stats);

    void NormBackward(NormKind kind, int width, Tensor x, Tensor? w, float offset, Tensor stats, Tensor dy,
        Tensor dx, Tensor? dw, Tensor? dbias);

    /// <summary>y = x / √(Σx² + eps) per row of <paramref name="width"/>; stats keeps the inverse.</summary>
    void L2NormForward(int width, Tensor x, float eps, Tensor y, Tensor stats);

    void L2NormBackward(int width, Tensor y, Tensor stats, Tensor dy, Tensor dx);

    /// <summary>y = rmsnorm(x)·w·gate(z) per row of <paramref name="width"/>, gate SiLU or sigmoid.</summary>
    void GatedRmsNormForward(int width, Tensor x, Tensor z, Tensor w, float eps, bool sigmoidGate, Tensor y, Tensor stats);

    void GatedRmsNormBackward(int width, Tensor x, Tensor z, Tensor w, bool sigmoidGate, Tensor stats, Tensor dy,
        Tensor dx, Tensor dz, Tensor dw);

    // ── position ──
    /// <summary>
    /// Rotary position as a fixed linear map per row: for each head and dim i,
    /// y[i] = self[p, i]·x[i] + other[p, i]·x[partner[i]] with p = pos[row]. The
    /// partner map is an involution (rotated pairs swap, unrotated dims map to
    /// themselves with other = 0). Backward (<paramref name="transpose"/>) adds
    /// the transposed map's result into y.
    /// </summary>
    void Rope(Tensor x, IndexTensor pos, IndexTensor partner, Tensor self, Tensor other, int heads, int headDim, Tensor y, bool transpose);

    // ── mixers ──
    /// <summary>Softmax attention; <paramref name="probs"/> ([Batch·QHeads·Seq, Seq])
    /// keeps the weights, <paramref name="capped"/> the capped scores when softcapped.</summary>
    void AttentionForward(AttentionShape s, Tensor q, Tensor k, Tensor v, Tensor o, Tensor probs, Tensor? capped);

    void AttentionBackward(AttentionShape s, Tensor q, Tensor k, Tensor v, Tensor probs, Tensor? capped, Tensor dOut,
        Tensor dq, Tensor dk, Tensor dv);

    /// <summary>Depthwise causal convolution over each sequence's rows:
    /// y[t, c] = act(Σ_j w[c, j]·x[t − (K−1) + j, c] + bias[c]); <paramref name="pre"/>
    /// keeps the pre-activation when act is SiLU.</summary>
    void CausalConvForward(int batch, int seq, int channels, int kernel, Tensor x, Tensor w, Tensor? bias, bool silu, Tensor y, Tensor? pre);

    void CausalConvBackward(int batch, int seq, int channels, int kernel, Tensor x, Tensor w, bool silu, Tensor? pre, Tensor dy,
        Tensor dx, Tensor dw, Tensor? dbias);

    /// <summary>g = −exp(aLog[h])·softplus(a + dtBias[h]); beta = sigmoid(b).</summary>
    void DeltaGatesForward(int heads, Tensor a, Tensor b, Tensor aLog, Tensor dtBias, Tensor g, Tensor beta);

    void DeltaGatesBackward(int heads, Tensor a, Tensor aLog, Tensor dtBias, Tensor g, Tensor beta, Tensor dg, Tensor dBeta,
        Tensor da, Tensor db, Tensor daLog, Tensor ddtBias);

    /// <summary>The gated delta rule over normalised q, k; the state at the start of
    /// every chunk is kept in <paramref name="checkpoints"/>.</summary>
    void DeltaForward(DeltaShape s, Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor o, Tensor checkpoints);

    /// <summary>The value head dim <see cref="DeltaForward"/> takes must be a multiple of this;
    /// <see cref="Ops.Delta"/> widens smaller heads to it.</summary>
    int DeltaValueMultiple { get; }

    void DeltaBackward(DeltaShape s, Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor checkpoints, Tensor dOut,
        Tensor dq, Tensor dk, Tensor dv, Tensor dg, Tensor dBeta);

    // ── loss and optimiser ──
    /// <summary>
    /// Per row: loss = logsumexp(logits) − logits[target]; then logits becomes
    /// (softmax − onehot)·weight[row]. A target below 0 is ignored (no loss, zero gradient).
    /// </summary>
    void CrossEntropy(Tensor logits, IndexTensor targets, Tensor weight, Tensor loss);

    /// <summary>Each row's largest value's column (the first of equal values) into best[row], as a float.</summary>
    void RowArgmax(Tensor x, Tensor best);

    /// <summary>Σ x².</summary>
    double SumSquares(Tensor x);

    double Sum(Tensor x);

    /// <summary>One AdamW step (decoupled weight decay) on p from g.</summary>
    void AdamW(Tensor p, Tensor g, Tensor m, Tensor v, float lr, float beta1, float beta2, float eps, float weightDecay,
        float bias1, float bias2);

    /// <summary>Blocks until every queued kernel has finished.</summary>
    void Synchronize();
}
