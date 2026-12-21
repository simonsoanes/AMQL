using System.Diagnostics;

namespace Amql.Train;

/// <summary>
/// SOAP-Muon: Vyas, Zhao, Morwani, Kwun and Kakade, "Improving SOAP using iterative whitening and Muon" (2025,
/// https://nikhilvyas.github.io/SOAP_Muon.pdf; code https://github.com/nikhilvyas/SOAP_Muon, nanogpt_optimizer.py and
/// olmo_optimimzer.py), which applies SOAP (Vyas et al., arXiv:2409.11321, https://github.com/nikhilvyas/SOAP, soap.py)
/// on a weight's smaller side and then Muon's Newton-Schulz iteration to the preconditioned gradient.
///
/// <para><b>Which weights.</b> A trained weight whose stored shape has exactly two dimensions, each at least 2 and at
/// most <see cref="TrainOptions.SoapMaxDim"/>, is a matrix weight (<see cref="IsMatrix"/>); every other trained
/// weight is stepped with the AdamW kernel exactly as the AdamW optimiser steps it (the note uses Adam for
/// non-matrix parameters and the first and last layers; here the shape alone decides).</para>
///
/// <para><b>A matrix weight</b> W, m × n, gradient G (the step's, after the trainer's clip), k = min(m, n). "Left" when
/// m ≤ n: project(X) = QᵀX, back(X) = QX, GGᵀ = G Gᵀ; else "right": project(X) = XQ, back(X) = XQᵀ, GGᵀ = GᵀG. State:
/// M (m × n, the average of G in the original space, as nanogpt_optimizer.py keeps it), V (m × n, the second moment
/// in the rotated space), GG and Q (k × k, <see cref="Parameter.Gram"/> and <see cref="Parameter.Basis"/>), and the
/// run's count t of updates (<see cref="TrainState.SoapSteps"/>). The first gradient only makes the basis: GG =
/// (1 − β_s)·GGᵀ, Q its eigenvectors with eigenvalues descending ("first step is skipped so that we never use the
/// current gradients in the projection"). After that, each step in nanogpt_optimizer.py's order:
/// gp = project(G); t += 1; M = β₁M + (1 − β₁)G; V = β₂V + (1 − β₂)gp²; X = project(M) / (√V + ε);
/// X = NewtonSchulz(X); X = sign(X)·√|X| (§2.1, <see cref="TrainOptions.SoapSqrt"/>); X ← X·√(mn)/‖X‖_F
/// (olmo_optimimzer.py's unit RMS); W ← W − lr·√(1 − β₂ᵗ)/(1 − β₁ᵗ)·back(X); W ← W − lr·wd·W; GG = β_sGG +
/// (1 − β_s)GGᵀ, β_s = β₂ (the published shampoo_beta = −1); and every <see cref="TrainOptions.SoapFrequency"/>-th t
/// the refresh of soap.py's get_orthogonal_matrix_QR: est = diag(QᵀGGQ), V's rotated axis and Q's columns put in
/// descending order of est, Q ← the Q of QR(GG·Q).</para>
///
/// <para>Scratch is made once per distinct weight shape for the run: three m × n and two k × k tensors and a row of
/// k. Released by <see cref="Dispose"/>; the state (M, V, GG, Q) belongs to the parameters.</para>
/// </summary>
public sealed class SoapMuon : IDisposable
{
    /// <summary>The metadata format of a SOAP-Muon run's optimizer.safetensors.</summary>
    public const string Format = "amql-train-soap-muon-v1";

    /// <summary>The quintic Newton-Schulz coefficients of nanogpt_optimizer.py (zeropower_via_newtonschulz5).</summary>
    public const float QuinticA = 3.4445f, QuinticB = -4.7750f, QuinticC = 2.0315f;

    /// <summary>Added to ‖X‖_F before Newton-Schulz divides by it (the published eps).</summary>
    public const float NewtonSchulzEpsilon = 1e-7f;

    private readonly IBackend _b;
    private readonly List<Matrix> _matrices = new();
    private readonly List<Parameter> _adamw = new();
    private readonly Dictionary<(int, int), Scratch> _scratch = new();

    /// <summary>A weight stepped by SOAP-Muon, seen as m × n (views of its tensors).</summary>
    private sealed record Matrix(Parameter P, int M, int N, Tensor W, Tensor G, Tensor Mo, Tensor V, Scratch S)
    {
        public int K => Math.Min(M, N);
        public bool Left => M <= N;
    }

    private sealed class Scratch : IDisposable
    {
        public Scratch(IBackend b, int m, int n)
        {
            int k = Math.Min(m, n);
            X = b.Alloc(m, n);
            B = b.Alloc(m, n);
            C = b.Alloc(m, n);
            A = b.Alloc(k, k);
            T = b.Alloc(k, k);
            Row = b.Alloc(1, k);
        }

        public Tensor X { get; }
        public Tensor B { get; }
        public Tensor C { get; }
        public Tensor A { get; }
        public Tensor T { get; }
        public Tensor Row { get; }
        public long Bytes => (X.Length + B.Length + C.Length + A.Length + T.Length + Row.Length) * 4;

        public void Dispose()
        {
            foreach (var t in new[] { X, B, C, A, T, Row })
            {
                t.Dispose();
            }
        }
    }

    /// <summary>Whether SOAP-Muon steps <paramref name="p"/>: a stored shape of two dimensions, each in [2,
    /// <paramref name="maxDim"/>], held whole.</summary>
    public static bool IsMatrix(Parameter p, int maxDim) =>
        p.Shape is [var m, var n] && m >= 2 && n >= 2 && m <= maxDim && n <= maxDim && p.Updated.Length == m * n;

    /// <summary>Sorts the trained weights into matrix weights and AdamW-stepped ones, makes each matrix weight's
    /// GG (zeros, unless restored) and the scratch. Every trained weight must have its moments
    /// (<see cref="ParameterSet.AllocateMoments"/>).</summary>
    public SoapMuon(IBackend b, IReadOnlyList<Parameter> trainable, TrainOptions o)
    {
        _b = b;
        foreach (var p in trainable)
        {
            if (!IsMatrix(p, o.SoapMaxDim))
            {
                _adamw.Add(p);
                continue;
            }
            int m = (int)p.Shape[0], n = (int)p.Shape[1];
            int k = Math.Min(m, n);
            if (!_scratch.TryGetValue((m, n), out var s))
            {
                _scratch[(m, n)] = s = new Scratch(b, m, n);
            }
            p.Gram ??= b.Zeros(k, k);
            if (p.Gram.Rows != k || p.Gram.Cols != k || p.Basis is { } q && (q.Rows != k || q.Cols != k))
            {
                throw new InvalidDataException($"'{p.Key}': SOAP-Muon state of {p.Gram.Rows}x{p.Gram.Cols} for a {m}x{n} weight");
            }
            _matrices.Add(new Matrix(p, m, n, As(p.Updated, m, n), As(p.Grad!, m, n), As(p.M!, m, n), As(p.V!, m, n), s));
        }
    }

    private static Tensor As(Tensor t, int rows, int cols) => t.Rows == rows && t.Cols == cols ? t : t.View(rows, cols);

    /// <summary>Weights stepped by SOAP-Muon.</summary>
    public int Matrices => _matrices.Count;

    /// <summary>Weights stepped by AdamW.</summary>
    public int AdamWWeights => _adamw.Count;

    /// <summary>The smallest and largest preconditioned side k (0, 0 with no matrix weight).</summary>
    public (int Min, int Max) SideRange => _matrices.Count == 0 ? (0, 0) : (_matrices.Min(w => w.K), _matrices.Max(w => w.K));

    /// <summary>Bytes held beyond AdamW's two moments: GG and Q of every matrix weight, and the scratch.</summary>
    public long ExtraBytes => _matrices.Sum(w => 2L * w.K * w.K * 4) + _scratch.Values.Sum(s => s.Bytes);

    /// <summary>What a step did: whether the bases were refreshed, and the seconds that took.</summary>
    public readonly record struct Outcome(bool Refreshed, double RefreshSeconds);

    /// <summary>
    /// One optimiser step from the gradients in place (clipped by the trainer). AdamW on the AdamW weights with the
    /// trainer's bias corrections; on the matrix weights the update of the class summary, or for a weight with no
    /// basis yet, the basis alone. <paramref name="state"/>'s t advances once when any matrix weight is updated.
    /// </summary>
    public Outcome Step(TrainOptions o, TrainState state, double lr, float bias1, float bias2)
    {
        foreach (var p in _adamw)
        {
            _b.AdamW(p.Updated, p.Grad!, p.M!, p.V!, (float)lr, (float)o.Beta1, (float)o.Beta2, (float)o.Epsilon,
                (float)o.WeightDecay, bias1, bias2);
            p.Round(_b);
        }
        float beta1 = (float)o.Beta1, beta2 = (float)o.Beta2;
        // shampoo_beta = −1 in the published defaults: the second-moment β.
        float betaS = beta2;
        var ready = _matrices.Where(w => w.P.Basis is not null).ToList();
        var fresh = _matrices.Where(w => w.P.Basis is null).ToList();
        int t = state.SoapSteps;
        if (ready.Count > 0)
        {
            t = ++state.SoapSteps;
            double scale = lr * Math.Sqrt(1 - Math.Pow(o.Beta2, t)) / (1 - Math.Pow(o.Beta1, t));
            foreach (var w in ready)
            {
                Update(w, o, beta1, beta2, lr, scale);
            }
        }
        foreach (var w in _matrices)
        {
            // GG = β_s·GG + (1 − β_s)·GGᵀ (from zeros for a fresh weight: (1 − β_s)·GGᵀ).
            if (w.Left)
            {
                _b.Gemm(false, true, w.K, w.K, w.N, 1 - betaS, w.G, 0, w.N, w.G, 0, w.N, betaS, w.P.Gram!, 0, w.K);
            }
            else
            {
                _b.Gemm(true, false, w.K, w.K, w.M, 1 - betaS, w.G, 0, w.N, w.G, 0, w.N, betaS, w.P.Gram!, 0, w.K);
            }
        }
        foreach (var w in fresh)
        {
            var q = _b.Alloc(w.K, w.K);
            _b.SymmetricEigen(w.P.Gram!, q, w.S.Row);
            w.P.Basis = q;
        }
        if (ready.Count == 0 || t % Math.Max(1, o.SoapFrequency) != 0)
        {
            return new Outcome(false, 0);
        }
        var sw = Stopwatch.StartNew();
        foreach (var w in ready)
        {
            Refresh(w);
        }
        _b.Synchronize();
        return new Outcome(true, sw.Elapsed.TotalSeconds);
    }

    /// <summary>Steps 1-8 of the class summary for one weight with a basis; <paramref name="scale"/> is
    /// lr·√(1 − β₂ᵗ)/(1 − β₁ᵗ).</summary>
    private void Update(Matrix w, TrainOptions o, float beta1, float beta2, double lr, double scale)
    {
        var s = w.S;
        var q = w.P.Basis!;
        Project(w, q, w.G, s.X);                               // gp
        _b.Axpby(1 - beta1, w.G, beta1, w.Mo);                 // M = β₁M + (1 − β₁)G
        _b.Mul(s.X, s.X, s.B, accumulate: false);
        _b.Axpby(1 - beta2, s.B, beta2, w.V);                  // V = β₂V + (1 − β₂)gp²
        Project(w, q, w.Mo, s.X);
        _b.DivideBySqrt(s.X, w.V, (float)o.SoapEpsilon, s.X);  // X = project(M) / (√V + ε)
        var x = NewtonSchulz(_b, s.X, s.C, s.B, s.A, o.SoapNewtonSchulzSteps);
        if (o.SoapSqrt)
        {
            _b.SignedRoot(0f, x, x);                           // sign(X)·√|X|
        }
        // Unit RMS: X·√(mn)/‖X‖_F, folded into the step's coefficient (a zero X moves nothing).
        double frob = Math.Sqrt(_b.SumSquares(x));
        double unit = frob > 0 ? Math.Sqrt((double)w.M * w.N) / frob : 0;
        var u = ReferenceEquals(x, s.X) ? s.C : s.X;
        Back(w, q, x, u);
        _b.Axpby((float)(-scale * unit), u, 1f, w.W);
        if (o.WeightDecay > 0)
        {
            _b.Axpby((float)(1 - lr * o.WeightDecay), w.W, 0f, w.W);   // decoupled, after the update, plain lr
        }
        // NVFP4-aware: the master moved (straight through); the forward pass reads it rounded again.
        w.P.Round(_b);
    }

    /// <summary>soap.py's get_orthogonal_matrix_QR for one weight (GG already updated).</summary>
    private void Refresh(Matrix w)
    {
        var s = w.S;
        var q = w.P.Basis!;
        var gg = w.P.Gram!;
        int k = w.K;
        // est_j = (Qᵀ GG Q)_jj = Σ_r Q[r, j]·(GG Q)[r, j].
        _b.Gemm(false, false, k, k, k, 1f, gg, 0, k, q, 0, k, 0f, s.A, 0, k);
        _b.Mul(q, s.A, s.T, accumulate: false);
        _b.Fill(s.Row, 0f);
        _b.SumRows(s.T, s.Row);
        var est = s.Row.ToArray();
        // Descending; equal estimates keep their order.
        var order = Enumerable.Range(0, k).OrderByDescending(j => est[j]).ThenBy(j => j).ToArray();
        using var idx = _b.Indices(order);
        _b.GatherCols(q, idx, s.T);                            // Q's columns in that order
        if (w.Left)
        {
            _b.Embedding(w.V, idx, s.B);                       // V's rows (the rotated axis of QᵀX)
        }
        else
        {
            _b.GatherCols(w.V, idx, s.B);                      // V's columns (the rotated axis of XQ)
        }
        _b.Copy(s.B, w.V);
        // One power step and its QR: Q ← orth(GG·Q).
        _b.Gemm(false, false, k, k, k, 1f, gg, 0, k, s.T, 0, k, 0f, s.A, 0, k);
        _b.QrOrthonormal(s.A, q);
    }

    private void Project(Matrix w, Tensor q, Tensor x, Tensor y)
    {
        if (w.Left)
        {
            _b.Gemm(true, false, w.K, w.N, w.K, 1f, q, 0, w.K, x, 0, w.N, 0f, y, 0, w.N);     // Qᵀ X
        }
        else
        {
            _b.Gemm(false, false, w.M, w.K, w.K, 1f, x, 0, w.N, q, 0, w.K, 0f, y, 0, w.N);    // X Q
        }
    }

    private void Back(Matrix w, Tensor q, Tensor x, Tensor y)
    {
        if (w.Left)
        {
            _b.Gemm(false, false, w.K, w.N, w.K, 1f, q, 0, w.K, x, 0, w.N, 0f, y, 0, w.N);    // Q X
        }
        else
        {
            _b.Gemm(false, true, w.M, w.K, w.K, 1f, x, 0, w.N, q, 0, w.K, 0f, y, 0, w.N);     // X Qᵀ
        }
    }

    /// <summary>
    /// nanogpt_optimizer.py's zeropower_via_newtonschulz5 on <paramref name="x"/> (r × c): X ← X/(‖X‖_F + 1e-7);
    /// <paramref name="steps"/> times X ← aX + b(XXᵀ)X + c(XXᵀ)²X with (a, b, c) = (3.4445, −4.7750, 2.0315); then twice
    /// X ← 1.5X − 0.5(XXᵀ)X. A tall X (r &gt; c) is iterated as its transpose is in the published code, written here
    /// with XᵀX on the right (the same products, transposed). <paramref name="spare"/> and <paramref name="work"/> are
    /// r × c, <paramref name="gram"/> min(r, c) square; the result is in <paramref name="x"/> or
    /// <paramref name="spare"/>, whichever is returned.
    /// </summary>
    public static Tensor NewtonSchulz(IBackend b, Tensor x, Tensor spare, Tensor work, Tensor gram, int steps)
    {
        int rows = x.Rows, cols = x.Cols;
        int k = Math.Min(rows, cols);
        bool tall = rows > cols;
        double frob = Math.Sqrt(b.SumSquares(x));
        b.Axpby((float)(1 / (frob + NewtonSchulzEpsilon)), x, 0f, x);
        // gram = XXᵀ (wide) or XᵀX (tall).
        void Gram(Tensor from)
        {
            if (tall)
            {
                b.Gemm(true, false, k, k, rows, 1f, from, 0, cols, from, 0, cols, 0f, gram, 0, k);
            }
            else
            {
                b.Gemm(false, true, k, k, cols, 1f, from, 0, cols, from, 0, cols, 0f, gram, 0, k);
            }
        }
        // into = alpha·(gram·from) (wide) or alpha·(from·gram) (tall).
        void Times(Tensor from, float alpha, Tensor into)
        {
            if (tall)
            {
                b.Gemm(false, false, rows, k, k, alpha, from, 0, cols, gram, 0, k, 0f, into, 0, cols);
            }
            else
            {
                b.Gemm(false, false, k, cols, k, alpha, gram, 0, k, from, 0, cols, 0f, into, 0, cols);
            }
        }
        for (int i = 0; i < steps; i++)
        {
            Gram(x);
            Times(x, 1f, work);              // B = A X
            Times(work, QuinticC, spare);    // c·A B
            b.Axpby(QuinticB, work, 1f, spare);
            b.Axpby(QuinticA, x, 1f, spare);
            (x, spare) = (spare, x);
        }
        for (int i = 0; i < 2; i++)
        {
            Gram(x);
            Times(x, -0.5f, spare);          // −0.5·(X Xᵀ) X
            b.Axpby(1.5f, x, 1f, spare);
            (x, spare) = (spare, x);
        }
        return x;
    }

    public void Dispose()
    {
        foreach (var s in _scratch.Values)
        {
            s.Dispose();
        }
        _scratch.Clear();
    }
}
