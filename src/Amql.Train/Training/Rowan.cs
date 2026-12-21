namespace Amql.Train;

/// <summary>
/// Rowan — ROW-wise Adaptive Nesterov (docs/rowan.md), designed against this trainer's cost model: strictly less
/// state and per-element work than AdamW, with the convergence levers fused into the same passes.
///
/// <para><b>Which weights.</b> A trained weight whose stored shape has exactly two dimensions, each at least 2, held
/// whole, is a matrix weight (<see cref="IsMatrix"/>); every other trained weight is stepped with the AdamW kernel
/// exactly as the AdamW optimiser steps it (the SOAP-Muon split, without its side limit: there is no decomposition
/// to bound).</para>
///
/// <para><b>A matrix weight</b> W, m × n, gradient G (the step's, after the trainer's clip), step t. State: M (m × n,
/// the EMA of G), r (<see cref="Parameter.RowV"/>, 1 × m, the EMA of the row's mean squared G) and h
/// (<see cref="Parameter.RowW"/>, 1 × m, the row sums of squares of W, one step lagged — initialised from the weights
/// when null, then accumulated by the apply pass and checkpointed, so a resumed run's trust region is exact). Each
/// step, with bias1 = 1 − β₁ᵗ and bias2 = 1 − β₂ᵗ:
/// r_j ← β₂r_j + (1 − β₂)·mean_c(G_jc²); M ← β₁M + (1 − β₁)G; U = (β₁M + (1 − β₁)G)/bias1 (the Nesterov look-ahead,
/// kept per row; G is read only); denom_j = √(r_j/bias2) + ε; λ_j = min(1, τ·(√h_j + ω√n)/(lr·‖U_j‖/denom_j)) when τ &gt; 0 and
/// U_j ≠ 0, else 1; W_jc ← (1 − lr·wd)·W_jc − lr·λ_j·U_jc/denom_j; h_j ← Σ_c of the pre-update W_jc².
/// τ is <see cref="TrainOptions.RowanTrust"/>; ω is <see cref="RmsFloor"/>.</para>
///
/// <para>One fused kernel a matrix weight (<see cref="IBackend.RowanStep"/>): the moments and look-ahead, the row
/// second moment, the trust-capped scale and the apply, the look-ahead kept per row (shared memory on the device, a
/// rented buffer on the CPU) so it never reaches DRAM. Five array touches an element against AdamW's seven, no
/// per-element transcendentals, and no scratch tensors: the state belongs to the parameters.</para>
/// </summary>
public sealed class Rowan : IDisposable
{
    /// <summary>The metadata format of a Rowan run's optimizer.safetensors.</summary>
    public const string Format = "amql-train-rowan-v1";

    /// <summary>ω: the trust region's floor on a row's RMS, so a row of zero weights still moves (by at most τ·ω
    /// absolute RMS a step) instead of being frozen.</summary>
    public const float RmsFloor = 0.01f;

    private readonly IBackend _b;
    private readonly List<Matrix> _matrices = new();
    private readonly List<Parameter> _adamw = new();

    /// <summary>A weight stepped by Rowan, seen as m × n (views of its tensors).</summary>
    private sealed record Matrix(Parameter P, int M, int N, Tensor W, Tensor G, Tensor Mo);

    /// <summary>Whether Rowan steps <paramref name="p"/> itself: a stored shape of two dimensions, each at least 2,
    /// held whole.</summary>
    public static bool IsMatrix(Parameter p) =>
        p.Shape is [var m, var n] && m >= 2 && n >= 2 && p.Updated.Length == m * n;

    /// <summary>Sorts the trained weights into matrix weights and AdamW-stepped ones and makes each one's state:
    /// M for every trained weight, V for the AdamW ones, r and h for the matrix ones (h from the weights when the
    /// run starts fresh; a restored h is kept).</summary>
    public Rowan(IBackend b, IReadOnlyList<Parameter> trainable, TrainOptions o)
    {
        _b = b;
        foreach (var p in trainable)
        {
            p.M ??= b.Zeros(p.Value.Rows, p.Value.Cols);
            if (!IsMatrix(p))
            {
                p.V ??= b.Zeros(p.Value.Rows, p.Value.Cols);
                _adamw.Add(p);
                continue;
            }
            int m = (int)p.Shape[0], n = (int)p.Shape[1];
            p.RowV ??= b.Zeros(1, m);
            if (p.RowV.Rows != 1 || p.RowV.Cols != m || p.RowW is { } h && (h.Rows != 1 || h.Cols != m))
            {
                throw new InvalidDataException($"'{p.Key}': Rowan state of {p.RowV.Rows}x{p.RowV.Cols} for a {m}x{n} weight");
            }
            var w = As(p.Updated, m, n);
            if (p.RowW is null)
            {
                p.RowW = b.Alloc(1, m);
                b.RowSquares(w, p.RowW);
            }
            _matrices.Add(new Matrix(p, m, n, w, As(p.Grad!, m, n), As(p.M, m, n)));
        }
    }

    private static Tensor As(Tensor t, int rows, int cols) => t.Rows == rows && t.Cols == cols ? t : t.View(rows, cols);

    /// <summary>Weights stepped by Rowan.</summary>
    public int Matrices => _matrices.Count;

    /// <summary>Weights stepped by AdamW.</summary>
    public int AdamWWeights => _adamw.Count;

    /// <summary>Every byte of persistent optimiser state held: one moment a trained weight, a second for the AdamW
    /// ones, two rows of m floats a matrix weight. No scratch: the fused kernel keeps its working set per row.</summary>
    public long StateBytes =>
        _matrices.Sum(w => w.Mo.Length * 4 + 2L * w.M * 4) +
        _adamw.Sum(p => (p.M!.Length + p.V!.Length) * 4);

    /// <summary>
    /// One optimiser step from the gradients in place (clipped by the trainer): AdamW on the AdamW weights with the
    /// trainer's bias corrections, one fused kernel on each matrix weight. NVFP4-aware masters are rounded again
    /// after their update, as under AdamW. <paramref name="step"/> is the trainer's step number, for the look-ahead's
    /// bias correction: <see cref="TrainOptions.RowanUnitGain"/> divides by 1 − β₁^(t+1) (unit constant-gradient
    /// gain) instead of the standard 1 − β₁ᵗ.
    /// </summary>
    public void Step(TrainOptions o, int step, double lr, float bias1, float bias2)
    {
        foreach (var p in _adamw)
        {
            _b.AdamW(p.Updated, p.Grad!, p.M!, p.V!, (float)lr, (float)o.Beta1, (float)o.Beta2, (float)o.Epsilon,
                (float)o.WeightDecay, bias1, bias2);
            p.Round(_b);
        }
        float beta1 = (float)o.Beta1, beta2 = (float)o.Beta2;
        float rowanBias1 = o.RowanUnitGain ? (float)(1 - Math.Pow(o.Beta1, step + 1)) : bias1;
        float decay = (float)(1 - lr * o.WeightDecay);
        foreach (var w in _matrices)
        {
            _b.RowanStep(w.W, w.G, w.Mo, w.P.RowV!, w.P.RowW!, (float)lr, beta1, beta2, rowanBias1, bias2,
                (float)o.Epsilon, (float)o.RowanTrust, RmsFloor, decay);
            w.P.Round(_b);
        }
    }

    public void Dispose()
    {
    }
}