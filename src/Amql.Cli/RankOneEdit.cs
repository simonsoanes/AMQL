namespace Amql.Cli;

/// <summary>
/// The closed-form low-rank edit of a projection that writes into the residual (an attention or linear-attention
/// output projection), shared by <c>distil refuse</c> and <c>persona bake</c>. Given target rows whose key (the
/// projection's input) is k_c and whose output should move by s_c along a direction u, held rows k_a with weights w_a
/// that should not move, and the Gram G of n keep rows:
///
///     minimise  Σ_c (ΔW k_c − s_c u)² + Σ_a w_a (ΔW k_a)² + μ·(m/n)·Σ_keep (ΔW k)² + ρ‖ΔW‖²
///
/// Every target lies along u, so the solution is rank one, ΔW = u wᵀ, with
///
///     w = A⁻¹ Σ_c s_c k_c,   A = Σ_c k_c k_cᵀ + Σ_a w_a k_a k_aᵀ + μ(m/n)G + (ρ·tr(A)/k + 1e-8)·I
///
/// (m the number of target rows; the ridge is relative to the trace so it means the same at any scale). With several
/// directions d_i, each with its own amounts s_{c,i}, the same A serves them all: ΔW = Σ_i d_i w_iᵀ, w_i = A⁻¹ Σ_c s_{c,i} k_c
/// (<see cref="SolveColumns"/>; with u = d_1 alone it is the rank-one solve). An MEMIT-style edit (Meng et al., 2023):
/// docs/distillation.md, "Adding a refusal under safety conditions", and docs/persona-vectors.md, section 4 D.
/// </summary>
public static class RankOneEdit
{
    /// <summary>w for one projection with <paramref name="k"/> inputs (see the type's comment). <paramref name="gram"/>
    /// is k × k row-major over <paramref name="gramRows"/> rows, or null; <paramref name="keepWeight"/> is μ.</summary>
    public static double[] Solve(IReadOnlyList<float[]> keys, IReadOnlyList<double> amounts, IEnumerable<(float[] Key, double Weight)> held,
        float[]? gram, long gramRows, double keepWeight, double ridge, int k)
    {
        if (keys.Count != amounts.Count)
        {
            throw new ArgumentException("one amount a target row");
        }
        var a = System(keys, held, gram, gramRows, keepWeight, ridge, k);
        var b = new double[k];
        for (int c = 0; c < keys.Count; c++)
        {
            for (int i = 0; i < k; i++) b[i] += amounts[c] * keys[c][i];
        }
        return DirectionalAblation.SolveSymmetric(a, b, k);
    }

    /// <summary>w_i for each column of amounts (<paramref name="amounts"/>[i][c]: row c's amount along direction i), one A
    /// for all of them.</summary>
    public static double[][] SolveColumns(IReadOnlyList<float[]> keys, IReadOnlyList<double[]> amounts, IEnumerable<(float[] Key, double Weight)> held,
        float[]? gram, long gramRows, double keepWeight, double ridge, int k)
    {
        if (amounts.Any(s => s.Length != keys.Count))
        {
            throw new ArgumentException("one amount a target row in every column");
        }
        int columns = amounts.Count;
        var a = System(keys, held, gram, gramRows, keepWeight, ridge, k);
        var b = new double[(long)k * columns];
        for (int col = 0; col < columns; col++)
        {
            long at = (long)col * k;
            for (int c = 0; c < keys.Count; c++)
            {
                double s = amounts[col][c];
                if (s == 0) continue;
                for (int i = 0; i < k; i++) b[at + i] += s * keys[c][i];
            }
        }
        var x = DirectionalAblation.SolveSymmetric(a, b, k, columns);
        return Enumerable.Range(0, columns).Select(col => x.AsSpan(col * k, k).ToArray()).ToArray();
    }

    /// <summary>A = Σ_c k_c k_cᵀ + Σ_a w_a k_a k_aᵀ + μ(m/n)G + (ρ·tr/k + 1e-8)·I, k × k row-major.</summary>
    private static double[] System(IReadOnlyList<float[]> keys, IEnumerable<(float[] Key, double Weight)> held, float[]? gram, long gramRows,
        double keepWeight, double ridge, int k)
    {
        var a = new double[(long)k * k];
        void Add(float[] key, double w)
        {
            for (int i = 0; i < k; i++)
            {
                double ki = w * key[i];
                if (ki == 0) continue;
                long row = (long)i * k;
                for (int j = 0; j < k; j++) a[row + j] += ki * key[j];
            }
        }
        foreach (var key in keys) Add(key, 1);
        foreach (var (key, weight) in held) Add(key, weight);
        if (gram is not null && gramRows > 0)
        {
            double scale = keepWeight * keys.Count / gramRows;
            for (long i = 0; i < a.LongLength; i++) a[i] += scale * gram[i];
        }
        double trace = 0;
        for (int i = 0; i < k; i++) trace += a[(long)i * k + i];
        for (int i = 0; i < k; i++) a[(long)i * k + i] += ridge * trace / k + 1e-8;
        return a;
    }

    /// <summary>delta += u wᵀ for a [hidden × k] row-major weight delta (rows where u is 0 left alone).</summary>
    public static void AddOuter(float[] delta, ReadOnlySpan<float> u, ReadOnlySpan<double> w)
    {
        int k = w.Length;
        for (int o = 0; o < u.Length; o++)
        {
            if (u[o] == 0) continue;
            long row = (long)o * k;
            for (int j = 0; j < k; j++) delta[row + j] += (float)(u[o] * w[j]);
        }
    }

    /// <summary>delta += Σ_i d_i w_iᵀ, summed in double before the one rounding to f32.</summary>
    public static void AddOuters(float[] delta, IReadOnlyList<double[]> directions, IReadOnlyList<double[]> w)
    {
        if (directions.Count == 0) return;
        int hidden = directions[0].Length, k = w[0].Length;
        var row = new double[k];
        for (int o = 0; o < hidden; o++)
        {
            Array.Clear(row);
            bool any = false;
            for (int i = 0; i < directions.Count; i++)
            {
                double d = directions[i][o];
                if (d == 0) continue;
                any = true;
                var wi = w[i];
                for (int j = 0; j < k; j++) row[j] += d * wi[j];
            }
            if (!any) continue;
            long at = (long)o * k;
            for (int j = 0; j < k; j++) delta[at + j] += (float)row[j];
        }
    }

    /// <summary>gram += Σ k kᵀ over <paramref name="keys"/> (k × k row-major, in double).</summary>
    public static void AccumulateGram(double[] gram, IEnumerable<float[]> keys, int k)
    {
        foreach (var key in keys)
        {
            for (int i = 0; i < k; i++)
            {
                double ki = key[i];
                if (ki == 0) continue;
                long row = (long)i * k;
                for (int j = 0; j < k; j++) gram[row + j] += ki * key[j];
            }
        }
    }
}
