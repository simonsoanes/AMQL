namespace Amql.Train;

/// <summary>
/// The kernels of the operators beyond the plain decoder: depth mixes and routers
/// (a softmax over a row, a row normalised by its sum), the length clip of query,
/// key and bias heads, the residual convolutions with token-dependent taps, the
/// attention with a relative score bias and sink logits, and the n-gram
/// embedding's signed root and dilated convolution. Each backward ADDS into its
/// gradient outputs, as everywhere.
/// </summary>
public partial interface IBackend
{
    /// <summary>y = softmax of each row of x.</summary>
    void RowSoftmax(Tensor x, Tensor y);

    /// <summary>dx += y ⊙ (dy − Σ_row y·dy), y the softmax's output.</summary>
    void RowSoftmaxBackward(Tensor y, Tensor dy, Tensor dx);

    /// <summary>Per row of <paramref name="width"/>: y = x · min(1, threshold / (‖x‖ + 1e-6)).</summary>
    void ClipForward(int width, float threshold, Tensor x, Tensor y);

    void ClipBackward(int width, float threshold, Tensor x, Tensor dy, Tensor dx);

    /// <summary>Per row: y = x / (Σ_row x + eps).</summary>
    void SumNormalizeForward(float eps, Tensor x, Tensor y);

    void SumNormalizeBackward(float eps, Tensor x, Tensor dy, Tensor dx);

    /// <summary>
    /// A depthwise causal convolution whose taps depend on the token:
    /// y[t, c] = Σ_lag (taps[lag, c] + dyn[t, head(c)·K + lag]) · x[t − lag, c], lag 0
    /// the current token, nothing before a sequence's start; head(c) = c / (C / heads).
    /// </summary>
    void DynamicConvForward(int batch, int seq, int channels, int kernel, int heads, Tensor x, Tensor taps, Tensor dyn, Tensor y);

    void DynamicConvBackward(int batch, int seq, int channels, int kernel, int heads, Tensor x, Tensor taps, Tensor dyn, Tensor dy,
        Tensor dx, Tensor dTaps, Tensor dDyn);

    /// <summary>
    /// Softmax attention as <see cref="AttentionForward"/>, with two additions to the
    /// scores: <paramref name="profile"/> ([Batch·Seq, QHeads·extent]) adds
    /// profile[(b, i), h·extent + (i − j)] for 0 ≤ i − j &lt; extent, and
    /// <paramref name="sinks"/> ([Batch·Seq, QHeads]) is one more logit per row in
    /// the softmax's denominator that carries no value.
    /// </summary>
    void AttentionExForward(AttentionShape s, Tensor q, Tensor k, Tensor v, Tensor o, Tensor probs, Tensor? capped,
        Tensor? profile, int extent, Tensor? sinks);

    void AttentionExBackward(AttentionShape s, Tensor q, Tensor k, Tensor v, Tensor probs, Tensor? capped, Tensor dOut,
        Tensor dq, Tensor dk, Tensor dv, Tensor? dProfile, int extent, Tensor? dSinks);

    /// <summary>y = sign(x)·√max(|x|, floor).</summary>
    void SignedRoot(float floor, Tensor x, Tensor y);

    void SignedRootBackward(float floor, Tensor x, Tensor dy, Tensor dx);

    /// <summary>A depthwise causal convolution with dilation:
    /// y[t, c] = Σ_j w[c, j]·x[t − (K−1−j)·dilation, c], nothing before a sequence's start.</summary>
    void DilatedConvForward(int batch, int seq, int channels, int kernel, int dilation, Tensor x, Tensor w, Tensor y);

    void DilatedConvBackward(int batch, int seq, int channels, int kernel, int dilation, Tensor x, Tensor w, Tensor dy,
        Tensor dx, Tensor dw);

    /// <summary>NVFP4-aware training: clamps each <paramref name="master"/> value to its block's range
    /// (±6 × scale × global; a block is 16 consecutive values, <paramref name="scales"/> one per block) in place,
    /// and sets <paramref name="value"/> to the nearest FP4 code decoded, <c>(code × scale) × global</c>
    /// (<see cref="Amql.Safetensors.Nvfp4.RoundMaster"/>).</summary>
    void Nvfp4Round(Tensor master, Tensor scales, float global, Tensor value);

    /// <summary>Attention keys or values as an inference engine stores them (<see cref="KvRounding"/>):
    /// <paramref name="x"/> [rows, heads·headDim] rounded a head of a row at a time into <paramref name="y"/>.</summary>
    void KvRound(KvRounding format, int heads, int headDim, Tensor x, Tensor y);
}
