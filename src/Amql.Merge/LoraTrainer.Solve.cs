using System.Diagnostics;
using Amql.Inference;

namespace Amql.Merge;

// ── EXPERIMENT: a LoRA solved in closed form against a teacher (LoraTrainOptions.Solve) ──────────────────────────────
//
// A teacher run gives, on rows that line up one to one with the student's, the residual the student should have. Each
// row's tokens are the same in both runs; only what came before differs (the full prompt for the teacher, the shrunk
// prompt for the student, in the dynamic adapters' bake). A LoRA at layer l changes the residual leaving l by
//
//     δx_{r,s} = g_{r,s} · c_r · ΔW · a_r
//
// on row r, stream s: a_r the down-projection's input (rows × inter), c_r the shared expert's gate
// sigmoid(gate · FFN input) (1 for a dense FFN), g_{r,s} the FFN's write gate into stream s of a multi-stream residual
// (one stream and g = 1 otherwise). The same model as the gradient's (LoraTrainer.Sites.cs OutputGrad, LoraGrads). So
// the update that best moves the student's residual leaving l onto the teacher's, D_r = x^T_r − x^S_r (all streams),
// is weighted ridge regression:
//
//     J(ΔW) = Σ_r ω_r Σ_s ‖g_{r,s} c_r ΔW a_r − D_{r,s}‖² + λ‖ΔW‖²_F
//           = tr(ΔW M ΔWᵀ) − 2 tr(ΔW Cᵀ) + J0,   M = Σ_r ω_r c_r² q_r a_r a_rᵀ + λI,  C = Σ_r ω_r c_r v_r a_rᵀ,
//
// with q_r = Σ_s g_{r,s}², v_r = Σ_s g_{r,s} D_{r,s} (hidden) and J0 = Σ_r ω_r Σ_s ‖D_{r,s}‖² (expand the square and
// sum the streams). Its minimiser is ΔW* = C M⁻¹ (the normal equations ΔW* M = C; Hoerl & Kennard 1970 for ridge).
// With M = L Lᵀ (Cholesky), J(ΔW) = J(ΔW*) + ‖(ΔW − ΔW*) L‖²_F, since tr(X M Xᵀ) = ‖X L‖²_F. So the best update of rank
// r for the same J is ΔW_r = [Y]_r L⁻¹, Y = ΔW* L = C L⁻ᵀ, where [Y]_r keeps Y's top r singular triples
// (Eckart–Young–Mirsky: [Y]_r is the closest rank-r matrix to Y in the Frobenius norm; X ↦ X L is a bijection on
// rank-r matrices since L is invertible). This is reduced-rank ridge regression (Izenman 1975, "Reduced-rank regression
// for the multivariate linear model"; Mukherjee & Zhu 2011, "Reduced rank ridge regression and its kernel
// extensions"): optimal for the penalised, weighted objective J above, over the rows fitted, at this layer, with the
// inputs a_r held as the student pass gave them. Not for the loss after the head, nor for later layers' inputs, which
// the update itself changes. And J(ΔW*) = J0 − ‖Y‖²_F, J(ΔW_r) = J0 − Σ_{k≤r} σ_k²: the share of J0 removed, logged.
//
// Modes. "layers": layer by layer from the lowest, each layer's ΔW solved against the full gap leaving it, with the
// layers below already holding their (rank-r) solutions, so the student's inputs and gaps are read again after each
// solve: what a layer does not fix the next one sees. "local": one student pass with no update, each layer's ΔW solved
// against the gap that layer adds (the gap leaving it less the gap leaving the LoRA layer below it; the lowest takes
// its whole gap), so the layers' corrections sum to the last layer's gap where the layers act independently.
//
// The factors: Y = U Σ Vᵀ from the eigenvectors of YᵀY (Householder tridiagonalisation and implicit QL, as in
// EISPACK tred2/tql2), then for k < r: B[:,k] = Y v_k / sqrt(σ_k · scale) and A[k,:] = sqrt(σ_k / scale) · v_kᵀ L⁻¹,
// so scale · B · A = Σ_k u_k σ_k v_kᵀ L⁻¹ = [Y]_r L⁻¹ (u_k = Y v_k / σ_k). The split of σ_k between the two factors (its
// square root to each) is a choice: it changes nothing the adapter computes, only where gradient steps after it start.

/// <summary>EXPERIMENT: what <see cref="LoraTrainOptions.Solve"/> solves against and how.</summary>
public sealed record LoraSolveOptions
{
    /// <summary>The teacher's prompt for a training example, or null to leave the example out of the solve. Its
    /// completion is the example's; the rows line up from the end (the completion's, and with
    /// <see cref="SuffixRows"/> the prompts' common last tokens before it).</summary>
    public required Func<LoraExample, int[]?> Teacher { get; init; }

    /// <summary>"layers" (each layer against the whole gap leaving it, after the layers below are solved) or "local"
    /// (each against the gap it adds, from one pass).</summary>
    public string Mode { get; init; } = "layers";

    /// <summary>The ridge λ relative to the mean diagonal of the weighted input Gram matrix: λ = Lambda · tr(G) / inter.</summary>
    public double Lambda { get; init; } = 1e-3;

    /// <summary>Weight of a row the loss is taken on (the completion's rows) against the prompt rows fitted besides.</summary>
    public double ReplyWeight { get; init; } = 1.0;

    /// <summary>Fit the prompts' common last tokens before the completion too (the request after the prefix, where its
    /// tokens are the same in both), not only the completion's rows.</summary>
    public bool SuffixRows { get; init; }

    /// <summary>For tests: an adapter the teacher's sequence runs (a known update the solve should find).</summary>
    public IReadOnlyList<LoraTargetWeights>? TeacherAdapter { get; init; }

    /// <summary>How σ_k is split between the factors: false, its square root to each; true, A's rows of unit norm
    /// (about the norm the usual random start gives them) and the rest to B, so gradient steps after the solve move B
    /// by what they would from a zero start.</summary>
    public bool UnitA { get; init; }

    /// <summary>The most singular values logged per layer.</summary>
    public int LogSingularValues { get; init; } = 32;
}

/// <summary>The dense algebra of the solve, in double, on the host.</summary>
public static class LoraSolveMath
{
    /// <summary>The worker threads the accumulations use at most.</summary>
    public static int Threads { get; set; } = 8;

    /// <summary>acc (p × q) += Xᵀ Y, X n × p and Y n × q row-major.</summary>
    public static void AddAtB(double[] acc, double[] x, double[] y, int n, int p, int q)
    {
        Parallel.For(0, p, new ParallelOptions { MaxDegreeOfParallelism = Threads }, i =>
        {
            var row = acc.AsSpan(i * q, q);
            for (int r = 0; r < n; r++)
            {
                double xi = x[r * p + i];
                if (xi == 0)
                    continue;
                var yr = y.AsSpan(r * q, q);
                for (int j = 0; j < q; j++)
                    row[j] += xi * yr[j];
            }
        });
    }

    /// <summary>The lower Cholesky factor of the symmetric positive definite n × n matrix (row-major), or throws.</summary>
    public static double[] Cholesky(double[] m, int n)
    {
        var l = new double[n * n];
        for (int j = 0; j < n; j++)
        {
            double d = m[j * n + j];
            for (int k = 0; k < j; k++)
                d -= l[j * n + k] * l[j * n + k];
            if (!(d > 0))
                throw new MergeException($"the solve's matrix is not positive definite at {j} ({d}): raise the ridge");
            double ljj = Math.Sqrt(d);
            l[j * n + j] = ljj;
            Parallel.For(j + 1, n, new ParallelOptions { MaxDegreeOfParallelism = Threads }, i =>
            {
                double s = m[i * n + j];
                for (int k = 0; k < j; k++)
                    s -= l[i * n + k] * l[j * n + k];
                l[i * n + j] = s / ljj;
            });
        }
        return l;
    }

    /// <summary>Solves L z = b in place (L lower triangular, n × n row-major).</summary>
    public static void ForwardSolve(double[] l, int n, Span<double> b)
    {
        for (int i = 0; i < n; i++)
        {
            double s = b[i];
            for (int k = 0; k < i; k++)
                s -= l[i * n + k] * b[k];
            b[i] = s / l[i * n + i];
        }
    }

    /// <summary>Solves Lᵀ z = b in place.</summary>
    public static void BackSolveTransposed(double[] l, int n, Span<double> b)
    {
        for (int i = n - 1; i >= 0; i--)
        {
            double s = b[i];
            for (int k = i + 1; k < n; k++)
                s -= l[k * n + i] * b[k];
            b[i] = s / l[i * n + i];
        }
    }

    /// <summary>
    /// The eigenvalues (descending) and eigenvectors (columns of <c>V</c>, n × n row-major) of a symmetric matrix:
    /// Householder reduction to tridiagonal form and the implicit QL method, as EISPACK's tred2 and tql2 (here after
    /// the public-domain JAMA translation's structure).
    /// </summary>
    public static (double[] Values, double[] V) SymmetricEigen(double[] a, int n)
    {
        var v = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                v[i, j] = a[i * n + j];
        var d = new double[n];
        var e = new double[n];
        Tred2(v, d, e, n);
        Tql2(v, d, e, n);
        var order = Enumerable.Range(0, n).OrderByDescending(i => d[i]).ToArray();
        var values = order.Select(i => d[i]).ToArray();
        var vec = new double[n * n];
        for (int c = 0; c < n; c++)
            for (int r = 0; r < n; r++)
                vec[r * n + c] = v[r, order[c]];
        return (values, vec);
    }

    private static void Tred2(double[,] v, double[] d, double[] e, int n)
    {
        for (int j = 0; j < n; j++)
            d[j] = v[n - 1, j];
        for (int i = n - 1; i > 0; i--)
        {
            double scale = 0, h = 0;
            for (int k = 0; k < i; k++)
                scale += Math.Abs(d[k]);
            if (scale == 0)
            {
                e[i] = d[i - 1];
                for (int j = 0; j < i; j++)
                {
                    d[j] = v[i - 1, j];
                    v[i, j] = 0;
                    v[j, i] = 0;
                }
            }
            else
            {
                for (int k = 0; k < i; k++)
                {
                    d[k] /= scale;
                    h += d[k] * d[k];
                }
                double f = d[i - 1];
                double g = Math.Sqrt(h);
                if (f > 0)
                    g = -g;
                e[i] = scale * g;
                h -= f * g;
                d[i - 1] = f - g;
                for (int j = 0; j < i; j++)
                    e[j] = 0;
                for (int j = 0; j < i; j++)
                {
                    f = d[j];
                    v[j, i] = f;
                    g = e[j] + v[j, j] * f;
                    for (int k = j + 1; k <= i - 1; k++)
                    {
                        g += v[k, j] * d[k];
                        e[k] += v[k, j] * f;
                    }
                    e[j] = g;
                }
                f = 0;
                for (int j = 0; j < i; j++)
                {
                    e[j] /= h;
                    f += e[j] * d[j];
                }
                double hh = f / (h + h);
                for (int j = 0; j < i; j++)
                    e[j] -= hh * d[j];
                for (int j = 0; j < i; j++)
                {
                    f = d[j];
                    g = e[j];
                    for (int k = j; k <= i - 1; k++)
                        v[k, j] -= f * e[k] + g * d[k];
                    d[j] = v[i - 1, j];
                    v[i, j] = 0;
                }
            }
            d[i] = h;
        }
        for (int i = 0; i < n - 1; i++)
        {
            v[n - 1, i] = v[i, i];
            v[i, i] = 1;
            double h = d[i + 1];
            if (h != 0)
            {
                for (int k = 0; k <= i; k++)
                    d[k] = v[k, i + 1] / h;
                for (int j = 0; j <= i; j++)
                {
                    double g = 0;
                    for (int k = 0; k <= i; k++)
                        g += v[k, i + 1] * v[k, j];
                    for (int k = 0; k <= i; k++)
                        v[k, j] -= g * d[k];
                }
            }
            for (int k = 0; k <= i; k++)
                v[k, i + 1] = 0;
        }
        for (int j = 0; j < n; j++)
        {
            d[j] = v[n - 1, j];
            v[n - 1, j] = 0;
        }
        v[n - 1, n - 1] = 1;
        e[0] = 0;
    }

    private static void Tql2(double[,] v, double[] d, double[] e, int n)
    {
        for (int i = 1; i < n; i++)
            e[i - 1] = e[i];
        e[n - 1] = 0;
        double f = 0, tst1 = 0, eps = Math.Pow(2, -52);
        for (int l = 0; l < n; l++)
        {
            tst1 = Math.Max(tst1, Math.Abs(d[l]) + Math.Abs(e[l]));
            int m = l;
            while (m < n)
            {
                if (Math.Abs(e[m]) <= eps * tst1)
                    break;
                m++;
            }
            if (m > l)
            {
                int iter = 0;
                do
                {
                    if (++iter > 300)
                        throw new MergeException("the eigen solve did not converge");
                    double g = d[l];
                    double p = (d[l + 1] - g) / (2 * e[l]);
                    double r = Hypot(p, 1);
                    if (p < 0)
                        r = -r;
                    d[l] = e[l] / (p + r);
                    d[l + 1] = e[l] * (p + r);
                    double dl1 = d[l + 1];
                    double h = g - d[l];
                    for (int i = l + 2; i < n; i++)
                        d[i] -= h;
                    f += h;
                    p = d[m];
                    double c = 1, c2 = c, c3 = c, el1 = e[l + 1], s = 0, s2 = 0;
                    for (int i = m - 1; i >= l; i--)
                    {
                        c3 = c2;
                        c2 = c;
                        s2 = s;
                        g = c * e[i];
                        h = c * p;
                        r = Hypot(p, e[i]);
                        e[i + 1] = s * r;
                        s = e[i] / r;
                        c = p / r;
                        p = c * d[i] - s * g;
                        d[i + 1] = h + s * (c * g + s * d[i]);
                        for (int k = 0; k < n; k++)
                        {
                            h = v[k, i + 1];
                            v[k, i + 1] = s * v[k, i] + c * h;
                            v[k, i] = c * v[k, i] - s * h;
                        }
                    }
                    p = -s * s2 * c3 * el1 * e[l] / dl1;
                    e[l] = s * p;
                    d[l] = c * p;
                }
                while (Math.Abs(e[l]) > eps * tst1);
            }
            d[l] += f;
            e[l] = 0;
        }
    }

    private static double Hypot(double a, double b) => Math.Sqrt(a * a + b * b);

    /// <summary>What one site's solve gave: the factors at the rank asked, and how much of J0 the full solution and
    /// the rank-r one remove (with the ridge's penalty counted), the singular values of Y = ΔW* L, and λ.</summary>
    public sealed record Solved(float[] A, float[] B, double J0, double JFull, double JRank, double[] Singular, double Lambda, double[] Full);

    /// <summary>
    /// The reduced-rank ridge solve of one site from its accumulated <paramref name="g"/> = Σ ω c² q a aᵀ (inter ×
    /// inter) and <paramref name="c"/> = Σ ω c v aᵀ (hidden × inter), as the file's header derives it: λ = lambdaRel ·
    /// tr(G)/inter, M = G + λI = L Lᵀ, Y = C L⁻ᵀ, YᵀY = V Σ² Vᵀ, then B (hidden × rank) and A (rank × inter) with
    /// scale · B · A = [Y]_r L⁻¹. <c>Full</c> is ΔW* = C M⁻¹ itself (hidden × inter), for checks.
    /// </summary>
    public static Solved Solve(double[] g, double[] c, double j0, int hidden, int inter, int rank, double scale, double lambdaRel, bool unitA = false)
    {
        double trace = 0;
        for (int i = 0; i < inter; i++)
            trace += g[i * inter + i];
        double lambda = lambdaRel * trace / inter;
        var m = (double[])g.Clone();
        for (int i = 0; i < inter; i++)
            m[i * inter + i] += lambda;
        var l = Cholesky(m, inter);
        // Y = C L⁻ᵀ: each row y_h solves L y_hᵀ = c_hᵀ.
        var y = new double[(long)hidden * inter];
        Parallel.For(0, hidden, new ParallelOptions { MaxDegreeOfParallelism = Threads }, h =>
        {
            var row = y.AsSpan(h * inter, inter);
            c.AsSpan(h * inter, inter).CopyTo(row);
            ForwardSolve(l, inter, row);
        });
        // ΔW* = Y L⁻¹: each row solves Lᵀ wᵀ = yᵀ.
        var full = new double[(long)hidden * inter];
        Parallel.For(0, hidden, new ParallelOptions { MaxDegreeOfParallelism = Threads }, h =>
        {
            var row = full.AsSpan(h * inter, inter);
            y.AsSpan(h * inter, inter).CopyTo(row);
            BackSolveTransposed(l, inter, row);
        });
        var yty = new double[inter * inter];
        AddAtB(yty, y, y, hidden, inter, inter);
        var (values, v) = SymmetricEigen(yty, inter);
        var singular = values.Select(x => Math.Sqrt(Math.Max(0, x))).ToArray();
        double total = values.Sum(x => Math.Max(0, x));
        int r = Math.Min(rank, inter);
        double kept = values.Take(r).Sum(x => Math.Max(0, x));
        var a = new float[rank * inter];
        var b = new float[hidden * rank];
        var vk = new double[inter];
        for (int k = 0; k < r; k++)
        {
            double sigma = singular[k];
            if (sigma <= 0)
                continue;
            for (int i = 0; i < inter; i++)
                vk[i] = v[i * inter + k];
            // A[k,:] ∝ v_kᵀ L⁻¹: z solves Lᵀ z = v_k.
            var z = (double[])vk.Clone();
            BackSolveTransposed(l, inter, z);
            double zn = Math.Sqrt(z.Sum(x => x * x));
            // Balanced: B[:,k] = Y v_k / sqrt(σ scale), A[k,:] = sqrt(σ / scale) zᵀ. Unit A: A[k,:] = zᵀ / ‖z‖,
            // B[:,k] = Y v_k ‖z‖ / scale. Either way scale · B[:,k] A[k,:] = Y v_k zᵀ = u_k σ_k v_kᵀ L⁻¹.
            double bs = unitA ? zn / scale : 1 / Math.Sqrt(sigma * scale);
            double s2 = unitA ? 1 / zn : Math.Sqrt(sigma / scale);
            for (int h = 0; h < hidden; h++)
            {
                double s = 0;
                var yr = y.AsSpan(h * inter, inter);
                for (int i = 0; i < inter; i++)
                    s += yr[i] * vk[i];
                b[h * rank + k] = (float)(s * bs);
            }
            for (int i = 0; i < inter; i++)
                a[k * inter + i] = (float)(z[i] * s2);
        }
        return new Solved(a, b, j0, j0 - total, j0 - kept, singular, lambda, full);
    }
}

public static partial class LoraTrainer
{
    private sealed partial class DevicePasses
    {
        public override void Solve(IReadOnlyList<LoraExample> train, List<LoraLayer> loras, LoraSolveOptions so, Action<object> log)
        {
            if (so.Mode is not ("layers" or "local"))
                throw new MergeException($"unknown solve mode '{so.Mode}': layers or local");
            var sw = Stopwatch.StartNew();
            var order = loras.Select((l, i) => (l.Layer, i)).OrderBy(x => x.Layer).ToList();
            int[] layerIds = order.Select(x => x.Layer).ToArray();
            int hidden = loras[0].Hidden, width = _engine.ResidualWidth, streams = width / hidden;

            // The pairs: the student's rows and the teacher's that line up with them. Rows before the completion's are
            // the prompts' common last tokens, short of either side's shared prefix (read once, not captured).
            var withTeacher = train.Select(e => (e, so.Teacher(e))).Where(x => x.Item2 is { Length: > 0 }).ToList();
            if (withTeacher.Count == 0)
                throw new MergeException("the solve has no example with a teacher");
            var students = withTeacher.Select(x => x.e).ToList();
            var teacherExamples = withTeacher.Select(x => new LoraExample(x.e.Id, x.Item2!, x.e.Completion)).ToList();
            int[]? sShare = _engine.BatchRefusal is null ? SharedPrefix(students, _options.SharedPrefixMin) : null;
            int[]? tShare = _engine.BatchRefusal is null ? SharedPrefix(teacherExamples, _options.SharedPrefixMin) : null;
            var pairs = new List<(LoraExample Student, int[] Teacher, int Extra)>();
            foreach (var (e, tp) in withTeacher)
            {
                int extra = 0;
                if (so.SuffixRows)
                {
                    int common = 0;
                    while (common < Math.Min(e.Prompt.Length, tp!.Length) && e.Prompt[^(common + 1)] == tp[^(common + 1)])
                        common++;
                    int ps = sShare is not null && SharesPrefix(e.Prompt, sShare) ? sShare.Length : 0;
                    int pt = tShare is not null && SharesPrefix(tp, tShare) ? tShare.Length : 0;
                    // The last prompt row is the completion's first loss row already.
                    extra = Math.Max(0, Math.Min(common - 1, Math.Min(e.Prompt.Length - 1 - ps, tp.Length - 1 - pt)));
                }
                pairs.Add((e, tp!, extra));
            }
            var gates = Turn(() => layerIds.ToDictionary(l => l, l => _engine.SharedGateVector(l)));

            // The teacher: its residual leaving each LoRA layer on the rows, one pass an example after its shared prefix.
            GpuSequence? teach = null;
            DeviceLora? teacherLora = null;
            var target = new Dictionary<int, float[]>[pairs.Count];
            try
            {
                Turn(() =>
                {
                    teach = _engine.NewSequence();
                    if (so.TeacherAdapter is { } adapter)
                    {
                        teacherLora = _engine.LoadLora("lora-solve-teacher-" + Guid.NewGuid().ToString("N"), adapter);
                        _engine.SetLora(teach, teacherLora);
                    }
                    if (tShare is not null)
                    {
                        _engine.Prefill(teach, tShare);
                        _engine.Mark(teach);
                    }
                    return 0;
                });
                for (int i = 0; i < pairs.Count; i++)
                {
                    var (e, tp, extra) = pairs[i];
                    var tokens = Tokens(new LoraExample(e.Id, tp, e.Completion));
                    int pt = tShare is not null && SharesPrefix(tp, tShare) ? tShare.Length : 0;
                    int from = tp.Length - 1 - extra, rows = extra + e.Completion.Length;
                    var kept = Turn(() =>
                    {
                        if (pt > 0)
                            _engine.Rewind(teach!);
                        else
                            _engine.Reset(teach!);
                        return _engine.PrefillCapturing(teach!, tokens.AsSpan(pt), [], from - pt, rows, layerIds);
                    });
                    target[i] = kept.Leaving;
                }
            }
            finally
            {
                _lease.Turn(() =>
                {
                    if (teach is not null)
                    {
                        _engine.SetLora(teach, null);
                        _engine.Release(teach);
                    }
                    if (teacherLora is not null)
                        _engine.FreeLora(teacherLora);
                });
            }
            double teacherSeconds = sw.Elapsed.TotalSeconds;
            int rowsTotal = pairs.Sum(p => p.Extra + p.Student.Completion.Length);
            log(new { kind = "solve-teacher", examples = pairs.Count, rows = rowsTotal, suffixRows = pairs.Sum(p => p.Extra), sharedPrefix = tShare?.Length ?? 0, seconds = teacherSeconds });

            // The student's passes (one an example, with the factors as they are now, capturing what `capture` asks).
            FfnCaptured[] StudentPasses(int[] capture)
            {
                var kept = new FfnCaptured[pairs.Count];
                foreach (int i in Share(students))
                {
                    var (e, _, extra) = pairs[i];
                    var now = Factors();
                    int p = Prefix(e.Prompt, now);
                    var tokens = Tokens(e);
                    int from = e.Prompt.Length - 1 - extra, rows = extra + e.Completion.Length;
                    kept[i] = Turn(() =>
                    {
                        Sync(now);
                        if (p > 0)
                            _engine.Rewind(_seq!);
                        else
                            ResetSeq();
                        return _engine.PrefillCapturing(_seq!, tokens.AsSpan(p), capture, from - p, rows, capture);
                    });
                }
                return kept;
            }

            // One layer's accumulation over the pairs: G = Σ ω c² q a aᵀ, C = Σ ω c v aᵀ, J0 = Σ ω Σ_s ‖D_s‖², with the
            // gap D on each row from `gap` (rows × width).
            (double[] G, double[] C, double J0) Accumulate(LoraLayer lora, FfnCaptured[] kept, Func<int, float[]> gap)
            {
                int inter = lora.Inter, layer = lora.Layer;
                var g = new double[inter * inter];
                var c = new double[(long)hidden * inter];
                double j0 = 0;
                var gate = gates[layer];
                for (int i = 0; i < pairs.Count; i++)
                {
                    int rows = pairs[i].Extra + pairs[i].Student.Completion.Length;
                    var act = kept[i].Acts[layer];
                    var input = gate is null ? null : kept[i].Inputs[layer];
                    var wg = streams > 1 ? kept[i].WriteGates[layer] : null;
                    var d = gap(i);
                    var xs = new double[rows * inter];   // sqrt(ω c² q) a, for G
                    var xa = new double[rows * inter];   // a, for C
                    var vs = new double[rows * hidden];  // ω c v
                    for (int r = 0; r < rows; r++)
                    {
                        double w = r >= pairs[i].Extra ? so.ReplyWeight : 1.0;
                        double cr = gate is null ? 1.0 : GenericRuntime.SharedExpertScale(input!.AsSpan(r * hidden, hidden), gate);
                        double q = 0;
                        for (int s = 0; s < streams; s++)
                        {
                            double gs = wg is null ? 1.0 : wg[r * streams + s];
                            q += gs * gs;
                            for (int h = 0; h < hidden; h++)
                            {
                                double dv = d[(long)r * width + s * hidden + h];
                                vs[r * hidden + h] += w * cr * gs * dv;
                                j0 += w * dv * dv;
                            }
                        }
                        double sa = Math.Sqrt(w * cr * cr * q);
                        for (int k = 0; k < inter; k++)
                        {
                            double a = act[(long)r * inter + k];
                            xa[r * inter + k] = a;
                            xs[r * inter + k] = sa * a;
                        }
                    }
                    LoraSolveMath.AddAtB(g, xs, xs, rows, inter, inter);
                    LoraSolveMath.AddAtB(c, vs, xa, rows, hidden, inter);
                }
                return (g, c, j0);
            }

            float[] Gap(FfnCaptured[] kept, int i, int layer)
            {
                var t = target[i][layer];
                var s = kept[i].Leaving[layer];
                var d = new float[t.Length];
                for (int k = 0; k < d.Length; k++)
                    d[k] = t[k] - s[k];
                return d;
            }

            void Apply(LoraLayer lora, LoraSolveMath.Solved solved, double collect, double solve)
            {
                solved.A.CopyTo(lora.A, 0);
                solved.B.CopyTo(lora.B, 0);
                var sv = solved.Singular;
                double total = sv.Sum(x => x * x);
                log(new
                {
                    kind = "solve", layer = lora.Layer, mode = so.Mode, rank = lora.Rank, lambda = solved.Lambda,
                    j0 = solved.J0, fullRemoves = 1 - solved.JFull / solved.J0, rankRemoves = 1 - solved.JRank / solved.J0,
                    energyAtRank = total > 0 ? sv.Take(lora.Rank).Sum(x => x * x) / total : 0,
                    singular = sv.Take(so.LogSingularValues).ToArray(),
                    collectSeconds = collect, solveSeconds = solve,
                });
            }

            if (so.Mode == "layers")
            {
                foreach (var (layer, idx) in order)
                {
                    var lora = loras[idx];
                    var t0 = Stopwatch.GetTimestamp();
                    var kept = StudentPasses([layer]);
                    var (g, c, j0) = Accumulate(lora, kept, i => Gap(kept, i, layer));
                    double collect = Stopwatch.GetElapsedTime(t0).TotalSeconds;
                    t0 = Stopwatch.GetTimestamp();
                    var solved = LoraSolveMath.Solve(g, c, j0, hidden, lora.Inter, lora.Rank, lora.Scale, so.Lambda, so.UnitA);
                    Apply(lora, solved, collect, Stopwatch.GetElapsedTime(t0).TotalSeconds);
                }
            }
            else
            {
                var t0 = Stopwatch.GetTimestamp();
                var kept = StudentPasses(layerIds);
                double passes = Stopwatch.GetElapsedTime(t0).TotalSeconds;
                for (int o = 0; o < order.Count; o++)
                {
                    var (layer, idx) = order[o];
                    var lora = loras[idx];
                    t0 = Stopwatch.GetTimestamp();
                    int below = o > 0 ? order[o - 1].Layer : -1;
                    var (g, c, j0) = Accumulate(lora, kept, i =>
                    {
                        var d = Gap(kept, i, layer);
                        if (below >= 0)
                        {
                            var under = Gap(kept, i, below);
                            for (int k = 0; k < d.Length; k++)
                                d[k] -= under[k];
                        }
                        return d;
                    });
                    double collect = Stopwatch.GetElapsedTime(t0).TotalSeconds + (o == 0 ? passes : 0);
                    t0 = Stopwatch.GetTimestamp();
                    var solved = LoraSolveMath.Solve(g, c, j0, hidden, lora.Inter, lora.Rank, lora.Scale, so.Lambda, so.UnitA);
                    Apply(lora, solved, collect, Stopwatch.GetElapsedTime(t0).TotalSeconds);
                }
            }
            log(new { kind = "solve-done", seconds = sw.Elapsed.TotalSeconds, teacherSeconds });
        }
    }
}
