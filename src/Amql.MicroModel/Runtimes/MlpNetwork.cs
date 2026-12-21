using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Amql.MicroModel.Runtimes;

/// <summary>Activation of a layer. The numeric values are in artifacts and on the GPU.</summary>
public enum Activation : byte
{
    Linear = 0,
    Relu = 1,
    Tanh = 2,
    Sigmoid = 3,
}

/// <summary>How a hidden layer is added when the network grows.</summary>
public enum GrowthMode : byte
{
    /// <summary>
    /// The new layer starts as the identity on the previous (ReLU) layer's outputs, extra neurons get
    /// small random inputs and zero outputs: the network computes exactly the same function after it
    /// grows, and learning carries on from where it was. Needs ReLU hidden layers; otherwise
    /// <see cref="Reinitialise"/> is used.
    /// </summary>
    Preserve = 0,

    /// <summary>Ariadne's rule: a fresh random layer and a re-initialised output layer (what was learned in the output layer is lost).</summary>
    Reinitialise = 1,
}

/// <summary>
/// A small feed-forward network in float32: the numeric core of the AdaptiveMlp runtime, ported from
/// Ariadne's AdaptivePredictor (Research/Self-Learning-AI) and changed from double to float so the CPU
/// path is the bit-level reference for the GPU kernels (native/amql_micro/amql_micro.cu).
/// </summary>
/// <remarks>
/// <para>Layout: for each weight layer q (0-based), <c>W[k·out + j]</c> (input k → neuron j, Ariadne's
/// <c>Weights[i, j]</c>) then <c>b[j]</c>, all in one flat parameter array.</para>
/// <para>Arithmetic contract shared with the GPU (so the two agree bit for bit on ReLU/linear networks):
/// every <c>a·b + c</c> is one fused multiply-add, sums run in ascending index order starting from the
/// bias (forward) or zero (backward), and nothing else is contracted. The loss is
/// <c>Σ_r s_r · ½ Σ_j (y − t)²</c> with <c>s_r = w_r / B</c>, so one unweighted sample gives Ariadne's
/// per-sample delta <c>(y − t)·f′</c>.</para>
/// </remarks>
public sealed class MlpNetwork
{
    /// <summary>Most weight layers a network may have.</summary>
    public const int MaxLayers = 16;

    /// <summary>Widest layer allowed.</summary>
    public const int MaxLayerWidth = 4096;

    private readonly int[] _widths;
    private readonly Activation[] _acts;
    private readonly int[] _wOff;
    private readonly int[] _bOff;
    private readonly float[] _params;

    /// <param name="widths">Input, hidden…, output widths.</param>
    /// <param name="activations">One per weight layer (hidden layers, then the output layer).</param>
    /// <param name="parameters">Copied; zeros when null.</param>
    public MlpNetwork(IReadOnlyList<int> widths, IReadOnlyList<Activation> activations, ReadOnlySpan<float> parameters = default)
    {
        ArgumentNullException.ThrowIfNull(widths);
        ArgumentNullException.ThrowIfNull(activations);
        if (widths.Count < 2 || widths.Count - 1 > MaxLayers)
        {
            throw new ArgumentException($"A network has 1 to {MaxLayers} weight layers.", nameof(widths));
        }
        if (activations.Count != widths.Count - 1)
        {
            throw new ArgumentException("One activation per weight layer.", nameof(activations));
        }
        foreach (int w in widths)
        {
            if (w < 1 || w > MaxLayerWidth)
            {
                throw new ArgumentOutOfRangeException(nameof(widths), $"Layer widths are 1 to {MaxLayerWidth}.");
            }
        }
        foreach (var a in activations)
        {
            if (!Enum.IsDefined(a))
            {
                throw new ArgumentOutOfRangeException(nameof(activations), $"Unknown activation {a}.");
            }
        }
        _widths = widths.ToArray();
        _acts = activations.ToArray();
        _wOff = new int[_acts.Length];
        _bOff = new int[_acts.Length];
        int n = 0;
        for (int q = 0; q < _acts.Length; q++)
        {
            _wOff[q] = n;
            n += _widths[q] * _widths[q + 1];
            _bOff[q] = n;
            n += _widths[q + 1];
        }
        _params = new float[n];
        if (!parameters.IsEmpty)
        {
            if (parameters.Length != n)
            {
                throw new ArgumentException($"Expected {n} parameters, got {parameters.Length}.", nameof(parameters));
            }
            parameters.CopyTo(_params);
        }
        MaxWidth = _widths.Max();
        SumWidths = _widths.Sum();
    }

    public IReadOnlyList<int> Widths => _widths;
    public IReadOnlyList<Activation> Activations => _acts;

    /// <summary>Weight layers (hidden layers + the output layer).</summary>
    public int Layers => _acts.Length;

    public int HiddenLayerCount => _acts.Length - 1;
    public int InputCount => _widths[0];
    public int OutputCount => _widths[^1];
    public int MaxWidth { get; }
    public int SumWidths { get; }
    public int ParameterCount => _params.Length;

    /// <summary>The parameters, in place.</summary>
    public Span<float> Parameters => _params;

    internal float[] ParameterArray => _params;

    public int WeightOffset(int layer) => _wOff[layer];
    public int BiasOffset(int layer) => _bOff[layer];

    /// <summary>
    /// Ariadne's initialisation: every weight uniform in ±√(2 / (fan-in + fan-out)), every bias in
    /// ±0.05, drawn in layer order from a seeded generator.
    /// </summary>
    public static MlpNetwork CreateRandom(int inputCount, IReadOnlyList<int> hidden, int outputCount,
        Activation hiddenActivation, Activation outputActivation, ulong seed)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputCount);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(outputCount);
        var widths = new List<int> { inputCount };
        widths.AddRange(hidden);
        widths.Add(outputCount);
        var acts = Enumerable.Repeat(hiddenActivation, hidden.Count).Append(outputActivation).ToArray();
        var net = new MlpNetwork(widths, acts);
        var rng = new DeterministicRandom(seed);
        for (int q = 0; q < net.Layers; q++)
        {
            net.InitialiseLayer(q, ref rng);
        }
        return net;
    }

    private void InitialiseLayer(int q, ref DeterministicRandom rng)
    {
        int fanIn = _widths[q], fanOut = _widths[q + 1];
        double scale = Math.Sqrt(2.0 / (fanIn + fanOut));
        var w = _params.AsSpan(_wOff[q], fanIn * fanOut);
        for (int i = 0; i < w.Length; i++)
        {
            w[i] = (float)(rng.NextDouble() * 2 * scale - scale);
        }
        var b = _params.AsSpan(_bOff[q], fanOut);
        for (int i = 0; i < b.Length; i++)
        {
            b[i] = (float)(rng.NextDouble() * 0.1 - 0.05);
        }
    }

    public MlpNetwork Clone() => new(_widths, _acts, _params);

    /// <summary>Whether two networks have the same architecture (widths and activations).</summary>
    public bool SameShape(MlpNetwork other) =>
        _widths.AsSpan().SequenceEqual(other._widths) && _acts.AsSpan().SequenceEqual(other._acts);

    // ── forward ─────────────────────────────────────────────────────────────────────────────────

    /// <summary>Scratch floats <see cref="Forward(ReadOnlySpan{float}, Span{float}, Span{float})"/> needs.</summary>
    public int ForwardScratchLength => 2 * MaxWidth;

    /// <summary>One feature vector to one output vector. Pure; no allocation.</summary>
    public void Forward(ReadOnlySpan<float> x, Span<float> y, Span<float> scratch)
    {
        if (x.Length != InputCount)
        {
            throw new ArgumentException($"Expected {InputCount} features, got {x.Length}.", nameof(x));
        }
        if (y.Length < OutputCount)
        {
            throw new ArgumentException($"Expected room for {OutputCount} outputs.", nameof(y));
        }
        var a = scratch[..MaxWidth];
        var b = scratch.Slice(MaxWidth, MaxWidth);
        ReadOnlySpan<float> src = x;
        for (int q = 0; q < Layers; q++)
        {
            int outW = _widths[q + 1];
            Span<float> dst = q == Layers - 1 ? y[..outW] : (q % 2 == 0 ? a : b)[..outW];
            LayerForward(src, q, dst);
            src = dst;
        }
    }

    /// <summary>One feature vector to one output vector, with stack scratch.</summary>
    public void Forward(ReadOnlySpan<float> x, Span<float> y)
    {
        int n = ForwardScratchLength;
        Span<float> scratch = n <= 2048 ? stackalloc float[n] : new float[n];
        Forward(x, y, scratch);
    }

    /// <summary>Allocating convenience form.</summary>
    public float[] Forward(ReadOnlySpan<float> x)
    {
        var y = new float[OutputCount];
        Forward(x, y);
        return y;
    }

    /// <summary><paramref name="rows"/> feature vectors (row-major) to as many output vectors.</summary>
    public void ForwardBatch(ReadOnlySpan<float> x, int rows, Span<float> y)
    {
        int n = ForwardScratchLength;
        Span<float> scratch = n <= 2048 ? stackalloc float[n] : new float[n];
        int inW = InputCount, outW = OutputCount;
        for (int r = 0; r < rows; r++)
        {
            Forward(x.Slice(r * inW, inW), y.Slice(r * outW, outW), scratch);
        }
    }

    /// <summary>
    /// <c>dst[j] = act(b[j] + Σ_k src[k]·W[k·out + j])</c>, each step one fused multiply-add, k ascending.
    /// Vectorised across j, which leaves every output's own order of operations unchanged.
    /// </summary>
    private void LayerForward(ReadOnlySpan<float> src, int q, Span<float> dst)
    {
        int inW = _widths[q], outW = _widths[q + 1];
        var w = _params.AsSpan(_wOff[q], inW * outW);
        _params.AsSpan(_bOff[q], outW).CopyTo(dst);
        ref float d0 = ref MemoryMarshal.GetReference(dst);
        ref float w0 = ref MemoryMarshal.GetReference(w);
        for (int k = 0; k < inW; k++)
        {
            float xk = src[k];
            ref float wr = ref Unsafe.Add(ref w0, k * outW);
            int j = 0;
            if (Vector256.IsHardwareAccelerated && outW >= 8)
            {
                var xv = Vector256.Create(xk);
                for (; j <= outW - 8; j += 8)
                {
                    var acc = Vector256.LoadUnsafe(ref d0, (nuint)j);
                    var wv = Vector256.LoadUnsafe(ref wr, (nuint)j);
                    Vector256.FusedMultiplyAdd(xv, wv, acc).StoreUnsafe(ref d0, (nuint)j);
                }
            }
            for (; j < outW; j++)
            {
                Unsafe.Add(ref d0, j) = MathF.FusedMultiplyAdd(xk, Unsafe.Add(ref wr, j), Unsafe.Add(ref d0, j));
            }
        }
        var act = _acts[q];
        if (act != Activation.Linear)
        {
            for (int j = 0; j < outW; j++)
            {
                dst[j] = Activate(dst[j], act);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Activate(float v, Activation act) => act switch
    {
        Activation.Relu => v > 0f ? v : 0f,
        Activation.Tanh => MathF.Tanh(v),
        Activation.Sigmoid => 1f / (1f + MathF.Exp(-v)),
        _ => v,
    };

    /// <summary>The activation's derivative, from its output (ReLU: y &gt; 0 ⇔ pre-activation &gt; 0).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float DerivativeFromOutput(float y, Activation act) => act switch
    {
        Activation.Relu => y > 0f ? 1f : 0f,
        Activation.Tanh => 1f - y * y,
        Activation.Sigmoid => y * (1f - y),
        _ => 1f,
    };

    // ── gradient ────────────────────────────────────────────────────────────────────────────────

    /// <summary>Work floats <see cref="Gradient"/> needs for <paramref name="rows"/> rows.</summary>
    public int GradientWorkLength(int rows) => 2 * rows * SumWidths;

    /// <summary>
    /// The loss <c>Σ_r s_r · ½ Σ_j (y − t)²</c>, <c>s_r = w_r / rows</c> (w_r = 1 when
    /// <paramref name="weights"/> is empty), and its gradient with respect to every parameter, in the
    /// parameter layout. This is the reference the GPU kernel is checked against.
    /// </summary>
    public float Gradient(ReadOnlySpan<float> x, ReadOnlySpan<float> t, ReadOnlySpan<float> weights, int rows,
        Span<float> grad, Span<float> work)
    {
        int L = Layers;
        if (x.Length < rows * InputCount || t.Length < rows * OutputCount)
        {
            throw new ArgumentException("Too few features or targets for the rows.");
        }
        if (!weights.IsEmpty && weights.Length < rows)
        {
            throw new ArgumentException("One weight per row.", nameof(weights));
        }
        if (grad.Length < ParameterCount || work.Length < GradientWorkLength(rows))
        {
            throw new ArgumentException("grad or work too small.");
        }
        Span<int> pre = stackalloc int[L + 2];
        pre[0] = 0;
        for (int l = 0; l <= L; l++)
        {
            pre[l + 1] = pre[l] + _widths[l];
        }
        var acts = work[..(rows * SumWidths)];
        var dl = work.Slice(rows * SumWidths, rows * SumWidths);

        // forward, keeping every layer's outputs
        x[..(rows * InputCount)].CopyTo(acts);
        for (int l = 1; l <= L; l++)
        {
            int inW = _widths[l - 1], outW = _widths[l];
            for (int r = 0; r < rows; r++)
            {
                LayerForward(acts.Slice(pre[l - 1] * rows + r * inW, inW), l - 1, acts.Slice(pre[l] * rows + r * outW, outW));
            }
        }

        // output deltas and the loss
        float loss = 0f;
        int O = OutputCount;
        var outAct = _acts[L - 1];
        var yAll = acts.Slice(pre[L] * rows, rows * O);
        var dOut = dl.Slice(pre[L] * rows, rows * O);
        for (int r = 0; r < rows; r++)
        {
            float s = weights.IsEmpty ? 1f / rows : weights[r] / rows;
            float rowSq = 0f;
            for (int j = 0; j < O; j++)
            {
                float y = yAll[r * O + j];
                float e = y - t[r * O + j];
                rowSq = MathF.FusedMultiplyAdd(e, e, rowSq);
                dOut[r * O + j] = e * DerivativeFromOutput(y, outAct) * s;
            }
            loss = MathF.FusedMultiplyAdd(0.5f * s, rowSq, loss);
        }

        // hidden deltas, from the top
        for (int l = L - 1; l >= 1; l--)
        {
            int width = _widths[l], outW = _widths[l + 1];
            var w = _params.AsSpan(_wOff[l], width * outW);
            var act = _acts[l - 1];
            var a = acts.Slice(pre[l] * rows, rows * width);
            var dn = dl.Slice(pre[l + 1] * rows, rows * outW);
            var d = dl.Slice(pre[l] * rows, rows * width);
            for (int r = 0; r < rows; r++)
            {
                for (int i = 0; i < width; i++)
                {
                    float acc = 0f;
                    for (int j = 0; j < outW; j++)
                    {
                        acc = MathF.FusedMultiplyAdd(dn[r * outW + j], w[i * outW + j], acc);
                    }
                    d[r * width + i] = acc * DerivativeFromOutput(a[r * width + i], act);
                }
            }
        }

        // parameter gradients: each a sum over rows in ascending order
        grad[..ParameterCount].Clear();
        for (int l = 1; l <= L; l++)
        {
            int inW = _widths[l - 1], outW = _widths[l];
            var gW = grad.Slice(_wOff[l - 1], inW * outW);
            var gb = grad.Slice(_bOff[l - 1], outW);
            var aPrev = acts.Slice(pre[l - 1] * rows, rows * inW);
            var d = dl.Slice(pre[l] * rows, rows * outW);
            ref float g0 = ref MemoryMarshal.GetReference(gW);
            for (int r = 0; r < rows; r++)
            {
                ref float dr = ref MemoryMarshal.GetReference(d.Slice(r * outW, outW));
                for (int k = 0; k < inW; k++)
                {
                    float ak = aPrev[r * inW + k];
                    ref float gk = ref Unsafe.Add(ref g0, k * outW);
                    int j = 0;
                    if (Vector256.IsHardwareAccelerated && outW >= 8)
                    {
                        var av = Vector256.Create(ak);
                        for (; j <= outW - 8; j += 8)
                        {
                            var gv = Vector256.LoadUnsafe(ref gk, (nuint)j);
                            var dv = Vector256.LoadUnsafe(ref dr, (nuint)j);
                            Vector256.FusedMultiplyAdd(av, dv, gv).StoreUnsafe(ref gk, (nuint)j);
                        }
                    }
                    for (; j < outW; j++)
                    {
                        Unsafe.Add(ref gk, j) = MathF.FusedMultiplyAdd(ak, Unsafe.Add(ref dr, j), Unsafe.Add(ref gk, j));
                    }
                }
                for (int j = 0; j < outW; j++)
                {
                    gb[j] = gb[j] + d[r * outW + j];
                }
            }
        }
        return loss;
    }

    // ── updates ─────────────────────────────────────────────────────────────────────────────────

    /// <summary>Plain SGD: <c>θ ← θ − lr·g</c> (one fused multiply-add).</summary>
    public void SgdUpdate(ReadOnlySpan<float> grad, float learningRate)
    {
        float n = -learningRate;
        var p = _params.AsSpan();
        for (int i = 0; i < p.Length; i++)
        {
            p[i] = MathF.FusedMultiplyAdd(n, grad[i], p[i]);
        }
    }

    /// <summary>
    /// Adam with the bias corrections folded into <paramref name="c"/>: <c>m ← β1·m + (1−β1)·g</c>,
    /// <c>v ← β2·v + (1−β2)·g²</c>, <c>θ ← θ − step · m / (√v · invSqrtBc2 + ε)</c>.
    /// </summary>
    public void AdamUpdate(ReadOnlySpan<float> grad, Span<float> m, Span<float> v, in AdamStep c)
    {
        var p = _params.AsSpan();
        float nstep = -c.Step;
        for (int i = 0; i < p.Length; i++)
        {
            float g = grad[i];
            float mi = MathF.FusedMultiplyAdd(c.Beta1, m[i], c.OneMinusBeta1 * g);
            float vi = MathF.FusedMultiplyAdd(c.Beta2, v[i], c.OneMinusBeta2 * g * g);
            m[i] = mi;
            v[i] = vi;
            float denom = MathF.FusedMultiplyAdd(MathF.Sqrt(vi), c.InvSqrtBc2, c.Epsilon);
            p[i] = MathF.FusedMultiplyAdd(nstep, mi / denom, p[i]);
        }
    }

    // ── growth ──────────────────────────────────────────────────────────────────────────────────

    /// <summary>
    /// A network with one more hidden layer, inserted before the output layer (Ariadne's adaptive
    /// growth). See <see cref="GrowthMode"/> for what happens to what was learned.
    /// </summary>
    public MlpNetwork WithHiddenLayer(int neurons, GrowthMode mode, ulong seed)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(neurons);
        if (Layers >= MaxLayers)
        {
            throw new InvalidOperationException($"A network has at most {MaxLayers} weight layers.");
        }
        int L = Layers;
        int prevW = _widths[L - 1];
        var hiddenAct = L >= 2 ? _acts[L - 2] : Activation.Relu;
        bool preserve = mode == GrowthMode.Preserve && hiddenAct == Activation.Relu && L >= 2;
        int newW = preserve ? Math.Max(neurons, prevW) : neurons;

        var widths = _widths.Take(L).Append(newW).Append(OutputCount).ToArray();
        var acts = _acts.Take(L - 1).Append(hiddenAct).Append(_acts[L - 1]).ToArray();
        var grown = new MlpNetwork(widths, acts);
        // layers below the insertion point are unchanged
        for (int q = 0; q < L - 1; q++)
        {
            _params.AsSpan(_wOff[q], _widths[q] * _widths[q + 1]).CopyTo(grown._params.AsSpan(grown._wOff[q]));
            _params.AsSpan(_bOff[q], _widths[q + 1]).CopyTo(grown._params.AsSpan(grown._bOff[q]));
        }
        var rng = new DeterministicRandom(seed);
        int qNew = L - 1, qOut = L;
        if (preserve)
        {
            var w = grown._params.AsSpan(grown._wOff[qNew], prevW * newW);
            double scale = 0.01 * Math.Sqrt(2.0 / (prevW + newW));
            for (int k = 0; k < prevW; k++)
            {
                for (int j = 0; j < newW; j++)
                {
                    w[k * newW + j] = j < prevW ? (k == j ? 1f : 0f) : (float)(rng.NextDouble() * 2 * scale - scale);
                }
            }
            // biases zero; the output layer's rows for the copied neurons are the old output layer
            var oldOut = _params.AsSpan(_wOff[L - 1], prevW * OutputCount);
            var newOut = grown._params.AsSpan(grown._wOff[qOut], newW * OutputCount);
            newOut.Clear();
            oldOut.CopyTo(newOut);
            _params.AsSpan(_bOff[L - 1], OutputCount).CopyTo(grown._params.AsSpan(grown._bOff[qOut]));
        }
        else
        {
            grown.InitialiseLayer(qNew, ref rng);
            grown.InitialiseLayer(qOut, ref rng);
            // Ariadne keeps the output biases and re-draws only the output weights
            _params.AsSpan(_bOff[L - 1], OutputCount).CopyTo(grown._params.AsSpan(grown._bOff[qOut]));
        }
        return grown;
    }
}

/// <summary>One Adam step's constants: the same floats go to the CPU and the GPU.</summary>
public readonly record struct AdamStep(float Beta1, float OneMinusBeta1, float Beta2, float OneMinusBeta2,
    float Epsilon, float Step, float InvSqrtBc2)
{
    /// <summary>The constants of step <paramref name="t"/> (1-based), computed in double and rounded once.</summary>
    public static AdamStep For(long t, float learningRate, float beta1, float beta2, float epsilon)
    {
        double bc1 = 1.0 - Math.Pow(beta1, t);
        double bc2 = 1.0 - Math.Pow(beta2, t);
        return new AdamStep(beta1, (float)(1.0 - beta1), beta2, (float)(1.0 - beta2), epsilon,
            (float)(learningRate / bc1), (float)(1.0 / Math.Sqrt(bc2)));
    }
}
