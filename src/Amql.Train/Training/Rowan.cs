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
///
/// <para><b>Compact moments</b> (<c>--optimizer-state bf16</c>): M packs by <see cref="ParameterSet.AllocateMoments"/>'s
/// rule (≥ <see cref="ParameterSet.CompactMinimum"/> elements and not <see cref="Parameter.FullMoments"/>), the
/// AdamW-stepped weights' M and V likewise — those step through <see cref="IBackend.AdamWCompact"/>, a matrix weight
/// through <see cref="IBackend.RowanStepBf16"/> (docs/rowan.md, "Compact moments"). The format a weight's state is
/// already in — made here, or restored from the checkpoint — decides the kernel; a run keeps the format it started
/// with.</para>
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

    /// <summary>A weight stepped by Rowan, seen as m × n (views of its tensors; Mo the packed moment when it is).</summary>
    private sealed record Matrix(Parameter P, int M, int N, Tensor W, Tensor G, Tensor Mo, bool Packed);

    /// <summary>Whether Rowan steps <paramref name="p"/> itself: a stored shape of two dimensions, each at least 2,
    /// held whole.</summary>
    public static bool IsMatrix(Parameter p) =>
        p.Shape is [var m, var n] && m >= 2 && n >= 2 && p.Updated.Length == m * n;

    /// <summary>Sorts the trained weights into matrix weights and AdamW-stepped ones and makes each one's state:
    /// M for every trained weight, V for the AdamW ones, r and h for the matrix ones (h from the weights when the
    /// run starts fresh; a restored h is kept). Under a compact <c>--optimizer-state</c> the moments are made packed
    /// by the AdamW rule; a restored moment keeps the format it was saved in.</summary>
    public Rowan(IBackend b, IReadOnlyList<Parameter> trainable, TrainOptions o)
    {
        _b = b;
        foreach (var p in trainable)
        {
            if (p.M is null && o.OptimizerState == StateFormat.Bf16 && Compact(p))
            {
                p.MomentFormat = StateFormat.Bf16;
                p.M = b.Zeros(1, checked((int)Nvfp4Codec.PackedFloats(StateFormat.Bf16, p.Elements)));
            }
            p.M ??= b.Zeros(p.Value.Rows, p.Value.Cols);
            if (!IsMatrix(p))
            {
                if (p.MomentFormat == StateFormat.Bf16 && p.V is null)
                {
                    p.V = b.Zeros(1, checked((int)Nvfp4Codec.PackedFloats(StateFormat.Bf16, p.Elements)));
                }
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
            bool packed = p.MomentFormat == StateFormat.Bf16;
            _matrices.Add(new Matrix(p, m, n, w, As(p.Grad!, m, n), packed ? p.M : As(p.M, m, n), packed));
        }
    }

    private static bool Compact(Parameter p) => p.Elements >= ParameterSet.CompactMinimum && !p.FullMoments;

    private static Tensor As(Tensor t, int rows, int cols) => t.Rows == rows && t.Cols == cols ? t : t.View(rows, cols);

    /// <summary>Weights stepped by Rowan.</summary>
    public int Matrices => _matrices.Count;

    /// <summary>Weights stepped by AdamW.</summary>
    public int AdamWWeights => _adamw.Count;

    /// <summary>Every byte of persistent optimiser state held: one moment a trained weight, a second for the AdamW
    /// ones, two rows of m floats a matrix weight (a packed moment's tensor holds the halves: its length is what it
    /// costs). No scratch: the fused kernel keeps its working set per row.</summary>
    public long StateBytes =>
        _matrices.Sum(w => w.Mo.Length * 4 + 2L * w.M * 4) +
        _adamw.Sum(p => (p.M!.Length + p.V!.Length) * 4);

    /// <summary>
    /// One optimiser step from the gradients in place (clipped by the trainer): AdamW on the AdamW weights with the
    /// trainer's bias corrections (the compact kernel when their moments are packed, <paramref name="maps"/> the
    /// run's code maps), one fused kernel on each matrix weight. NVFP4-aware masters are rounded again after their
    /// update, as under AdamW. <paramref name="step"/> is the trainer's step number, for the look-ahead's bias
    /// correction: <see cref="TrainOptions.RowanUnitGain"/> divides by 1 − β₁^(t+1) (unit constant-gradient gain)
    /// instead of the standard 1 − β₁ᵗ.
    /// </summary>
    public void Step(TrainOptions o, int step, double lr, float bias1, float bias2, Tensor? maps, RowUpdateMask? rowMask = null)
    {
        foreach (var p in _adamw)
        {
            float weightDecay = rowMask?.DecayBeforeStep(p, (float)lr, (float)o.WeightDecay) ?? (float)o.WeightDecay;
            if (p.MomentFormat != StateFormat.F32)
            {
                _b.AdamWCompact(p.Updated, p.Grad!, p.M!, p.V!, p.MomentFormat, maps!, (float)lr, (float)o.Beta1,
                    (float)o.Beta2, (float)o.Epsilon, weightDecay, bias1, bias2);
            }
            else
            {
                _b.AdamW(p.Updated, p.Grad!, p.M!, p.V!, (float)lr, (float)o.Beta1, (float)o.Beta2, (float)o.Epsilon,
                    weightDecay, bias1, bias2);
            }
            p.Round(_b);
        }
        float beta1 = (float)o.Beta1, beta2 = (float)o.Beta2;
        float rowanBias1 = o.RowanUnitGain ? (float)(1 - Math.Pow(o.Beta1, step + 1)) : bias1;
        float decay = (float)(1 - lr * o.WeightDecay);
        foreach (var w in _matrices)
        {
            if (w.Packed)
            {
                _b.RowanStepBf16(w.W, w.G, w.Mo, w.P.RowV!, w.P.RowW!, (float)lr, beta1, beta2, rowanBias1, bias2,
                    (float)o.Epsilon, (float)o.RowanTrust, RmsFloor, decay);
            }
            else
            {
                void StepRows(Range rows) =>
                    _b.RowanStep(w.W, w.G, w.Mo, w.P.RowV!, w.P.RowW!, (float)lr, beta1, beta2, rowanBias1, bias2,
                        (float)o.Epsilon, (float)o.RowanTrust, RmsFloor, decay, rows);

                if (rowMask?.RangesFor(w.P) is { } ranges)
                {
                    foreach (var range in ranges) StepRows(range);
                }
                else
                {
                    StepRows(Range.All);
                }
            }
            w.P.Round(_b);
        }
    }

    /// <summary>How concentrated a step's gradients are within each row, over every matrix weight: one entry a
    /// weight (in the split's order). <paramref name="top"/> is how many of the weight's rows to report, the most
    /// concentrated first; a row is never counted when its gradient is all zeros. Read-only: the step has already
    /// happened by the time the trainer asks (docs/rowan.md, "Within-row outliers": the shared row scale is only
    /// suppressed when one channel dominates its row, and this is what says whether it does).</summary>
    public IReadOnlyList<DiagWeight> Diagnose(int top = 3)
    {
        var result = new List<DiagWeight>(_matrices.Count);
        foreach (var w in _matrices)
        {
            result.Add(Diagnose(w, top));
        }
        return result;
    }

    /// <summary>One weight's share of <see cref="Diagnose"/>, in double, from the gradient as it was read.
    /// share is max|G_jc| / (√(Σ_c G_jc² / n)) — the row's largest element over its RMS; √n is uniform (every
    /// element equally large), n is one element carrying the whole row. A zero-gradient row is skipped.</summary>
    private static DiagWeight Diagnose(Matrix w, int top)
    {
        var g = w.G.ToArray();
        int m = w.M, n = w.N;
        int counted = 0, zeroed = 0;
        double shareSum = 0, shareMax = 0;
        // Every row's share, so the worst `top` can be reported without holding all of them twice over.
        var worst = new List<(double Share, int Row)>();
        for (int j = 0; j < m; j++)
        {
            long start = (long)j * n;
            double sumSq = 0, max = 0;
            for (int c = 0; c < n; c++)
            {
                double v = Math.Abs(g[start + c]);
                sumSq += v * v;
                max = Math.Max(max, v);
            }
            if (sumSq <= 0)
            {
                zeroed++;
                continue;
            }
            double share = max / Math.Sqrt(sumSq / n);
            counted++;
            shareSum += share;
            shareMax = Math.Max(shareMax, share);
            worst.Add((share, j));
        }
        worst.Sort((a, b) => b.Item1.CompareTo(a.Item1));
        int show = Math.Min(top, worst.Count);
        var rows = new List<DiagRow>(show);
        for (int i = 0; i < show; i++)
        {
            rows.Add(new DiagRow(worst[i].Item2, worst[i].Item1));
        }
        return new DiagWeight(w.P.Key, m, n, counted, zeroed, counted > 0 ? shareSum / counted : 0, shareMax, rows);
    }

    /// <summary>One matrix weight's gradient concentration, from <see cref="Diagnose"/>.</summary>
    /// <param name="Key">the weight's key.</param>
    /// <param name="Rows">the weight's row count (m).</param>
    /// <param name="Cols">the weight's column count (n).</param>
    /// <param name="Counted">rows with a non-zero gradient.</param>
    /// <param name="Zeroed">rows whose gradient was all zeros (never counted).</param>
    /// <param name="MeanShare">the mean share over the counted rows.</param>
    /// <param name="MaxShare">the largest share over the counted rows.</param>
    /// <param name="Worst">the most concentrated rows, each its index and share.</param>
    public sealed record DiagRow(int Index, double Share);

    public sealed record DiagWeight(string Key, int Rows, int Cols, int Counted, int Zeroed, double MeanShare, double MaxShare,
        IReadOnlyList<DiagRow> Worst);

    public void Dispose()
    {
    }
}