namespace Amql.Train;

/// <summary>
/// The kernels of the Rowan optimiser (<see cref="Rowan"/>, docs/rowan.md): the whole step fused into one pass pair
/// per row, the look-ahead kept per row (registers or shared memory on the device, a rented buffer on the CPU) so it
/// is never written to DRAM and back. The gradient is read only. Row tensors are 1 × rows. The same contract on every
/// backend; the CPU backend is the reference.
/// </summary>
public partial interface IBackend
{
    /// <summary>row[j] = Σ_c x[j,c]² (overwrite; x is rows × cols, row 1 × rows).</summary>
    void RowSquares(Tensor x, Tensor row);

    /// <summary>
    /// One whole Rowan step on a matrix weight. Per row j: m ← β₁·m + (1−β₁)·g; u = (β₁·m + (1−β₁)·g_old)/bias1
    /// (the Nesterov look-ahead, kept per row); rowV[j] ← β₂·rowV[j] + (1−β₂)·mean_c(g[j,c]²);
    /// denom = √(rowV[j]/bias2) + eps; λ = min(1, trust·(√rowW2[j] + floor·√cols)/(lr·‖u_j‖/denom)) when trust &gt; 0
    /// and ‖u_j‖ &gt; 0, else 1; s = lr·λ/denom (0 when denom is 0); p[j,c] ← decay·p[j,c] − s·u[j,c];
    /// rowW2[j] ← Σ_c of the pre-update p[j,c]² (the next step's trust norms, one step lagged).
    /// p, g and m are rows × cols; rowV and rowW2 1 × rows. g is not changed. Only the requested rows
    /// (default all) and their optimizer state are touched.
    /// </summary>
    void RowanStep(Tensor p, Tensor g, Tensor m, Tensor rowV, Tensor rowW2, float lr, float beta1, float beta2,
        float bias1, float bias2, float eps, float trust, float floor, float decay, Range? rows = null);

    /// <summary>
    /// <see cref="RowanStep"/> with the moment held packed BF16 (a 1 × ⌈elements/2⌉ f32 tensor of halves,
    /// <see cref="PackedBytes"/>): the state is the quantised M — m is updated in f32 and rounded to storage, and u
    /// is evaluated at the stored value, so the look-ahead, the trust cap's ‖u‖ and the applied update all see the
    /// same quantised arithmetic on every path (shared memory, the wide-row recompute, the rented buffer). All the
    /// other tensors and scalars are <see cref="RowanStep"/>'s.
    /// </summary>
    void RowanStepBf16(Tensor p, Tensor g, Tensor m, Tensor rowV, Tensor rowW2, float lr, float beta1, float beta2,
        float bias1, float bias2, float eps, float trust, float floor, float decay);
}