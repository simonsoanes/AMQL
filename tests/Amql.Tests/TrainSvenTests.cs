using System.Reflection;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Sven (arXiv:2604.01279) as an optimiser of <c>amql-cli train</c>: the host arithmetic (<see cref="Sven"/>) against
/// independent computations, the trainer's step against the same arithmetic on host copies of its gradients and
/// against the first-order prediction ℓ_α → (1 − η)·ℓ_α, pause and resume, option handling, and a short run.
/// </summary>
public class TrainSvenTests
{
    private readonly ITestOutputHelper _output;

    public TrainSvenTests(ITestOutputHelper output) => _output = output;

    // ── host arithmetic ──────────────────────────────────────────────────

    private static double[,] RandomMatrix(Random rng, int rows, int cols)
    {
        var m = new double[rows, cols];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                m[i, j] = rng.NextDouble() * 2 - 1;
            }
        }
        return m;
    }

    private static double[,] Gram(double[,] m)
    {
        int b = m.GetLength(0), p = m.GetLength(1);
        var g = new double[b, b];
        for (int i = 0; i < b; i++)
        {
            for (int j = 0; j < b; j++)
            {
                for (int k = 0; k < p; k++)
                {
                    g[i, j] += m[i, k] * m[j, k];
                }
            }
        }
        return g;
    }

    /// <summary>δ = −Mᵀw.</summary>
    private static double[] Update(double[,] m, double[] w)
    {
        int b = m.GetLength(0), p = m.GetLength(1);
        var d = new double[p];
        for (int k = 0; k < p; k++)
        {
            for (int i = 0; i < b; i++)
            {
                d[k] -= m[i, k] * w[i];
            }
        }
        return d;
    }

    /// <summary>A x = y by Gaussian elimination with partial pivoting (written here, not shared with the solver).</summary>
    private static double[] SolveLinear(double[,] a, double[] y)
    {
        int n = y.Length;
        var m = (double[,])a.Clone();
        var x = (double[])y.Clone();
        for (int c = 0; c < n; c++)
        {
            int pivot = c;
            for (int r = c + 1; r < n; r++)
            {
                if (Math.Abs(m[r, c]) > Math.Abs(m[pivot, c])) pivot = r;
            }
            for (int k = 0; k < n; k++)
            {
                (m[c, k], m[pivot, k]) = (m[pivot, k], m[c, k]);
            }
            (x[c], x[pivot]) = (x[pivot], x[c]);
            for (int r = c + 1; r < n; r++)
            {
                double f = m[r, c] / m[c, c];
                for (int k = c; k < n; k++) m[r, k] -= f * m[c, k];
                x[r] -= f * x[c];
            }
        }
        for (int c = n - 1; c >= 0; c--)
        {
            for (int k = c + 1; k < n; k++) x[c] -= m[c, k] * x[k];
            x[c] /= m[c, c];
        }
        return x;
    }

    private static double MaxAbs(IEnumerable<double> v) => v.Max(Math.Abs);

    [Fact]
    public void Jacobi_Reconstructs_Symmetric_Matrices_With_Orthonormal_Sorted_Eigenvectors()
    {
        var rng = new Random(11);
        var cases = new List<double[,]>();
        for (int n = 1; n <= 9; n++)
        {
            cases.Add(Gram(RandomMatrix(rng, n, n + 3)));     // positive definite
            cases.Add(Gram(RandomMatrix(rng, n, Math.Max(1, n / 2))));   // PSD, rank-deficient
        }
        cases.Add(new double[,] { { 2, 0, 0 }, { 0, 2, 0 }, { 0, 0, 1 } });   // a repeated eigenvalue, already diagonal
        foreach (var g in cases)
        {
            int n = g.GetLength(0);
            Sven.Eigen(g, out var values, out var u);
            double scale = Math.Max(1e-300, MaxAbs(g.Cast<double>()));
            for (int i = 0; i + 1 < n; i++)
            {
                Assert.True(values[i] >= values[i + 1], $"n={n}: eigenvalues not descending at {i}");
            }
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    double rec = 0, dot = 0;
                    for (int k = 0; k < n; k++)
                    {
                        rec += u[i, k] * values[k] * u[j, k];
                        dot += u[k, i] * u[k, j];
                    }
                    Assert.True(Math.Abs(rec - g[i, j]) <= 1e-12 * scale, $"n={n}: (U Λ Uᵀ)[{i},{j}] {rec} vs {g[i, j]}");
                    Assert.True(Math.Abs(dot - (i == j ? 1 : 0)) <= 1e-12, $"n={n}: (UᵀU)[{i},{j}] = {dot}");
                }
            }
        }
    }

    [Fact]
    public void Full_Rank_Update_Solves_M_Delta_Equals_Minus_R_At_Minimum_Norm()
    {
        var rng = new Random(5);
        foreach (var (b, p) in new[] { (1, 4), (3, 7), (5, 12), (8, 20) })
        {
            var m = RandomMatrix(rng, b, p);
            var r = Enumerable.Range(0, b).Select(_ => 0.5 + rng.NextDouble() * 3).ToArray();
            var g = Gram(m);
            var s = Sven.Solve(g, r, rank: 0, rtol: 0);
            Assert.NotNull(s.Weights);
            Assert.Equal(b, s.Rank);
            var delta = Update(m, s.Weights!);
            // M δ = −R.
            for (int i = 0; i < b; i++)
            {
                double md = 0;
                for (int k = 0; k < p; k++) md += m[i, k] * delta[k];
                Assert.True(Math.Abs(md + r[i]) <= 1e-9 * (1 + Math.Abs(r[i])), $"B={b}: (Mδ)[{i}] = {md}, −R = {-r[i]}");
            }
            // The minimum-norm solution, another way: −Mᵀ (M Mᵀ)⁻¹ R by elimination.
            var reference = Update(m, SolveLinear(g, r));
            for (int k = 0; k < p; k++)
            {
                Assert.True(Math.Abs(delta[k] - reference[k]) <= 1e-9 * (1 + MaxAbs(reference)), $"B={b}: δ[{k}] {delta[k]} vs {reference[k]}");
            }
            // ‖M⁺R‖ = √(wᵀGw) = |δ|.
            double norm = Math.Sqrt(delta.Sum(x => x * x));
            Assert.True(Math.Abs(s.UpdateNorm - norm) <= 1e-9 * norm, $"B={b}: update norm {s.UpdateNorm} vs |δ| {norm}");
        }
    }

    [Fact]
    public void A_Duplicated_Condition_Gives_The_Same_Update_As_One()
    {
        var rng = new Random(8);
        var two = RandomMatrix(rng, 2, 6);
        var three = new double[3, 6];
        for (int k = 0; k < 6; k++)
        {
            three[0, k] = two[0, k];
            three[1, k] = two[1, k];
            three[2, k] = two[0, k];
        }
        var s2 = Sven.Solve(Gram(two), [1.3, 0.7], 0, 1e-3);
        var s3 = Sven.Solve(Gram(three), [1.3, 0.7, 1.3], 0, 1e-3);
        Assert.Equal(2, s3.Rank);   // the third direction is the zero eigenvalue, dropped by rtol
        var d2 = Update(two, s2.Weights!);
        var d3 = Update(three, s3.Weights!);
        Assert.All(d3, x => Assert.True(double.IsFinite(x)));
        for (int k = 0; k < 6; k++)
        {
            Assert.True(Math.Abs(d2[k] - d3[k]) <= 1e-9 * (1 + MaxAbs(d2)), $"δ[{k}]: {d3[k]} vs {d2[k]}");
        }
    }

    /// <summary>Rows s_i·q_i over orthonormal q_i: singular values exactly s_i, so which directions the rank and rtol
    /// keep is known, and the update is −Σ_kept q_i R_i / s_i.</summary>
    [Theory]
    [InlineData(0, 0.0, 4)]
    [InlineData(2, 0.0, 2)]
    [InlineData(3, 0.0, 3)]
    [InlineData(0, 1e-3, 3)]        // σ 0.001 is not above 1e-3·4
    [InlineData(0, 0.2, 3)]         // σ 1 is above 0.8
    [InlineData(0, 0.3, 2)]         // σ 1 is not above 1.2
    [InlineData(1, 0.0, 1)]
    public void Rank_And_Rtol_Drop_Exactly_The_Expected_Directions(int rank, double rtol, int kept)
    {
        double[] sigma = [4, 2, 1, 0.001];
        int p = 7;
        var rng = new Random(3);
        var q = RandomMatrix(rng, sigma.Length, p);
        for (int i = 0; i < sigma.Length; i++)     // Gram-Schmidt
        {
            for (int j = 0; j < i; j++)
            {
                double d = 0;
                for (int k = 0; k < p; k++) d += q[i, k] * q[j, k];
                for (int k = 0; k < p; k++) q[i, k] -= d * q[j, k];
            }
            double n = Math.Sqrt(Enumerable.Range(0, p).Sum(k => q[i, k] * q[i, k]));
            for (int k = 0; k < p; k++) q[i, k] /= n;
        }
        // Rows in shuffled order, so the kept set is not simply the first rows.
        int[] order = [2, 0, 3, 1];
        var m = new double[4, p];
        double[] r = [0.9, 1.7, 0.4, 2.2];
        for (int a = 0; a < 4; a++)
        {
            for (int k = 0; k < p; k++) m[a, k] = sigma[order[a]] * q[order[a], k];
        }
        var s = Sven.Solve(Gram(m), r, rank, rtol);
        Assert.Equal(kept, s.Rank);
        Assert.Equal(4, s.Sigma1, 9);
        Assert.Equal(sigma[kept - 1], s.SigmaMin, 9);
        var expected = new double[p];
        for (int a = 0; a < 4; a++)
        {
            if (order[a] < kept)
            {
                for (int k = 0; k < p; k++) expected[k] -= q[order[a], k] * r[a] / sigma[order[a]];
            }
        }
        var delta = Update(m, s.Weights!);
        for (int k = 0; k < p; k++)
        {
            Assert.True(Math.Abs(delta[k] - expected[k]) <= 1e-9 * (1 + MaxAbs(expected)), $"δ[{k}] {delta[k]} vs {expected[k]}");
        }
    }

    [Fact]
    public void A_Zero_Or_Non_Finite_Gram_Matrix_Fails_The_Step()
    {
        Assert.Null(Sven.Solve(new double[2, 2], [1, 1], 0, 1e-3).Weights);
        Assert.Null(Sven.Solve(new double[,] { { double.NaN, 0 }, { 0, 1 } }, [1, 1], 0, 1e-3).Weights);
        Assert.Null(Sven.Solve(new double[,] { { 1, 0 }, { 0, 1 } }, [1, double.PositiveInfinity], 0, 1e-3).Weights);
        var identity = Sven.Solve(new double[,] { { 1, 0 }, { 0, 1 } }, [1, 1], 0, 1e-3);
        Assert.Null(identity.Failure);
        Assert.Equal([1.0, 1.0], identity.Weights!);
    }

    [Fact]
    public void Kappa_Scales_The_Row_And_Residual_As_Eq_8_And_The_Update_By_Two_Over_Kappa()
    {
        // κ = 1: R = √ℓ, ∂R/∂θ = ∇ℓ / (2√ℓ).
        var (r1, s1) = Sven.Condition(2.25, 1);
        Assert.Equal(1.5, r1, 15);
        Assert.Equal(1.0 / 3, s1, 15);
        var (r2, s2) = Sven.Condition(2.25, 2);
        Assert.Equal(2.25, r2);
        Assert.Equal(1.0, s2);
        var (r3, s3) = Sven.Condition(2.25, 3);
        Assert.Equal(Math.Pow(2.25, 1.5), r3, 12);
        Assert.Equal(1.5 * 1.5, s3, 12);

        // Appendix O: with full row rank and every direction kept, the κ update is 2/κ times the κ = 2 one.
        var rng = new Random(21);
        const int b = 4, p = 9;
        var grads = RandomMatrix(rng, b, p);
        var losses = Enumerable.Range(0, b).Select(_ => 0.3 + rng.NextDouble() * 4).ToArray();
        var d2 = Update(grads, Sven.Solve(Gram(grads), losses, 0, 0).Weights!);
        foreach (double kappa in new[] { 0.5, 1.0, 3.0, 4.0 })
        {
            var rows = new double[b, p];
            var residuals = new double[b];
            for (int a = 0; a < b; a++)
            {
                var (res, scale) = Sven.Condition(losses[a], kappa);
                residuals[a] = res;
                for (int k = 0; k < p; k++) rows[a, k] = scale * grads[a, k];
            }
            var dk = Update(rows, Sven.Solve(Gram(rows), residuals, 0, 0).Weights!);
            for (int k = 0; k < p; k++)
            {
                Assert.True(Math.Abs(dk[k] - 2 / kappa * d2[k]) <= 1e-9 * (1 + MaxAbs(d2)), $"κ={kappa}: δ[{k}] {dk[k]} vs {2 / kappa * d2[k]}");
            }
        }
    }

    // ── the trainer ──────────────────────────────────────────────────────

    private static List<TrainSequence> Sequences(int seed = 9, int count = 12)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ =>
        {
            int n = 6 + rng.Next(8);
            var tokens = Enumerable.Range(0, n).Select(_ => rng.Next(40)).ToArray();
            return new TrainSequence(tokens, tokens.Select((_, i) => i >= 2).ToArray());
        }).ToList();
    }

    private static TrainOptions SvenOptions(int steps, double lr, int accumulate) => new()
    {
        Optimizer = Optimizer.Sven, Steps = steps, LearningRate = lr, MinLearningRate = lr, WarmupSteps = 0,
        Schedule = LrSchedule.Constant, Batch = 1, Accumulate = accumulate, SeqLen = 16, SaveEvery = 0, SaveMinutes = 0,
        EvalEvery = 0, Keep = 1, SvenRank = 0, SvenRtol = 0,
    };

    private sealed class Loaded : IDisposable
    {
        public required Vindex3Container Container { get; init; }
        public required OperandStore Store { get; init; }
        public required TrainableModel Model { get; init; }

        public void Dispose()
        {
            Model.Dispose();
            Store.Dispose();
            Container.Dispose();
        }
    }

    private static Loaded Load(string container)
    {
        var c = Vindex3Container.Open(container);
        var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        return new Loaded { Container = c, Store = store, Model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32) };
    }

    /// <summary>The micro-batches of a run's first step, as the trainer takes them (epoch 0 from the start).</summary>
    private static List<TokenBatch> FirstStep(IReadOnlyList<TrainSequence> train, TrainOptions o)
    {
        var order = Trainer.EpochOrder(train.Count, o.Seed, 0, null);
        return Enumerable.Range(0, o.Accumulate).Select(m => Trainer.BatchOf(train, order.Skip(m * o.Batch).Take(o.Batch), o.SeqLen)).ToList();
    }

    private static double MeanLoss(TrainableModel model, TokenBatch batch) => model.Step(batch, 1f / batch.TargetCount, backward: false);

    /// <summary>
    /// One trainer step at learning rate η, against: (a) the same Sven arithmetic on host copies of each micro-batch's
    /// gradient (Gram in double over the f32 gradients, <see cref="Sven.Solve"/>, δ = −η Σ w_α g_α), and (b) the
    /// first-order prediction that every condition's loss becomes (1 − η)·ℓ_α (M δ = −ηR). Returns the largest
    /// relative departure from (b).
    /// </summary>
    private double OneStep(string container, double eta, out double updateError)
    {
        var train = Sequences();
        var options = SvenOptions(steps: 1, lr: eta, accumulate: 3);
        var batches = FirstStep(train, options);
        using var loaded = Load(container);
        var model = loaded.Model;
        var trainable = model.Parameters.Trainable.ToList();
        var before = trainable.Select(p => p.Value.ToArray()).ToList();
        var losses = new double[batches.Count];
        var grads = new List<List<float[]>>();
        foreach (var (batch, a) in batches.Select((b, a) => (b, a)))
        {
            model.Parameters.ZeroGrads();
            losses[a] = model.Step(batch, 1f / batch.TargetCount, backward: true);
            grads.Add(trainable.Select(p => p.Grad!.ToArray()).ToList());
        }
        int n = batches.Count;
        var gram = new double[n, n];
        for (int a = 0; a < n; a++)
        {
            for (int c = 0; c < n; c++)
            {
                for (int i = 0; i < trainable.Count; i++)
                {
                    for (int k = 0; k < grads[a][i].Length; k++) gram[a, c] += (double)grads[a][i][k] * grads[c][i][k];
                }
            }
        }
        var w = Sven.Solve(gram, losses, 0, 0).Weights!;

        using var dir = new TempDir();
        var state = new TrainState { Model = "synth-hybrid", Options = options };
        var logged = new List<string>();
        var done = new Trainer(model, state, train, [], dir.Path, (kind, _) => logged.Add(kind)).Run(new PauseControl());
        Assert.Equal(1, done.Step);
        Assert.Contains("sven", logged);
        Assert.DoesNotContain("skip", logged);
        // The reported loss is the token-weighted mean over the step's micro-batches, as under AdamW.
        double expectedLoss = losses.Select((l, a) => l * batches[a].TargetCount).Sum() / batches.Sum(b => b.TargetCount);
        Assert.Equal(expectedLoss, done.History[0].Loss, 12);

        // (a) The applied update against the host computation. The trainer's Gram sums f32 products in double where
        // this one multiplies in double, and the weights are f32: allow f32 rounding of the weight plus 1e-4 of the
        // largest update element.
        updateError = 0;
        double largest = 0;
        for (int i = 0; i < trainable.Count; i++)
        {
            var after = trainable[i].Value.ToArray();
            for (int k = 0; k < after.Length; k++)
            {
                double expected = 0;
                for (int a = 0; a < n; a++) expected -= eta * w[a] * grads[a][i][k];
                largest = Math.Max(largest, Math.Abs(expected));
                double err = Math.Abs(after[k] - before[i][k] - expected) - 2e-7 * Math.Abs(before[i][k]);
                updateError = Math.Max(updateError, err);
            }
        }
        Assert.True(largest > 0);
        updateError /= largest;
        Assert.True(updateError <= 1e-4, $"η={eta}: the applied update differs from the host computation by {updateError:G3} of its largest element");

        // (b) Each condition's loss afterwards.
        double worst = 0;
        for (int a = 0; a < n; a++)
        {
            double now = MeanLoss(model, batches[a]);
            double departure = Math.Abs(now - (1 - eta) * losses[a]) / losses[a];
            _output.WriteLine($"η={eta}: condition {a}: {losses[a]:F6} -> {now:F6}, predicted {(1 - eta) * losses[a]:F6}, departure {departure:G3} (of the change η = {eta})");
            worst = Math.Max(worst, departure);
        }
        return worst;
    }

    [Fact]
    public void One_Step_Is_The_Host_Update_And_Moves_Each_Loss_To_One_Minus_Eta_To_First_Order()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        double coarse = OneStep(container, 1e-2, out _);
        double fine = OneStep(container, 1e-3, out _);
        // M δ = −ηR exactly (three conditions, ~10⁵ parameters, k = B, rtol 0), so ℓ_α(θ + δ) − (1 − η)ℓ_α is the
        // second-order term, O(η²): relative to the first-order change η·ℓ_α it must be small, and shrink with η
        // quadratically: about 100× for 10× smaller η. 10× is asked, leaving room for the f32 rounding of the losses,
        // about 1e-7 of ℓ. Measured when written, the worst of the three conditions: 1.9e-4 at η = 1e-2, 2.2e-6 at 1e-3.
        Assert.True(coarse <= 0.1 * 1e-2, $"η=1e-2: departure {coarse:G3} is not small against η");
        Assert.True(fine <= 0.1 * 1e-3, $"η=1e-3: departure {fine:G3} is not small against η");
        Assert.True(fine < coarse / 10, $"the departure does not shrink with η²: {coarse:G3} at 1e-2, {fine:G3} at 1e-3");
    }

    private static TrainState RunTrainer(string container, string outDir, TrainOptions? fresh, int stopAfter, Action<Loaded>? end = null)
    {
        using var loaded = Load(container);
        TrainState state;
        if (fresh is null)
        {
            string latest = Trainer.LatestCheckpoint(outDir)!;
            state = Trainer.ReadState(latest);
            Trainer.Restore(loaded.Model, latest, moments: true);
        }
        else
        {
            state = new TrainState { Model = "synth-hybrid", Options = fresh };
        }
        var pause = new PauseControl();
        var trainer = new Trainer(loaded.Model, state, Sequences(), Sequences(seed: 4, count: 4), outDir, (kind, _) =>
        {
            if (kind == "step" && state.Step >= stopAfter)
            {
                pause.Request("test");
            }
        });
        var done = trainer.Run(pause);
        end?.Invoke(loaded);
        return done;
    }

    [Fact]
    public void A_Paused_And_Resumed_Sven_Run_Is_Bit_Identical_To_An_Unbroken_One()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        string straight = Path.Combine(dir.Path, "straight");
        string broken = Path.Combine(dir.Path, "broken");
        TrainOptions Options()
        {
            var o = SvenOptions(steps: 5, lr: 0.05, accumulate: 3);
            (o.SvenRtol, o.WeightDecay, o.EvalEvery, o.Schedule, o.WarmupSteps, o.MinLearningRate) = (1e-3, 0.01, 2, LrSchedule.Cosine, 1, 0.01);
            return o;
        }
        float[][]? a = null, b = null;
        var s1 = RunTrainer(container, straight, Options(), 99, l => a = l.Model.Parameters.Trainable.Select(p => p.Value.ToArray()).ToArray());
        Assert.True(s1.Finished);
        var p1 = RunTrainer(container, broken, Options(), 2);
        Assert.False(p1.Finished);
        Assert.Equal(2, p1.Step);
        var p2 = RunTrainer(container, broken, null, 99, l => b = l.Model.Parameters.Trainable.Select(p => p.Value.ToArray()).ToArray());
        Assert.True(p2.Finished);
        Assert.Equal(Optimizer.Sven, p2.Options.Optimizer);
        // The managed backend with two threads, every tensor of this model under its 16,384-element split: each
        // reduction is one ordered sum, so the two runs compute the same bits.
        Assert.Equal(s1.History.Select(h => h.Loss), p2.History.Select(h => h.Loss));
        Assert.Equal(s1.History.Select(h => h.GradNorm), p2.History.Select(h => h.GradNorm));
        Assert.Equal(s1.BestEval, p2.BestEval);
        Assert.Equal(a!.Length, b!.Length);
        for (int i = 0; i < a.Length; i++)
        {
            Assert.True(a[i].AsSpan().SequenceEqual(b[i]), $"weight {i} differs between the unbroken and the resumed run");
        }
        foreach (var run in new[] { straight, broken })
        {
            Assert.Empty(Directory.GetFiles(run, Trainer.OptimizerFile, SearchOption.AllDirectories));
        }
    }

    [Fact]
    public void A_Short_Sven_Run_Lowers_The_Training_Loss()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        var train = Sequences();
        var o = SvenOptions(steps: 30, lr: 0.1, accumulate: 4);
        o.SvenRtol = 1e-3;
        o.EvalEvery = 30;
        using var loaded = Load(container);
        var state = new TrainState { Model = "synth-hybrid", Options = o };
        var evals = new List<double>();
        int svenLines = 0;
        var done = new Trainer(loaded.Model, state, train, train, Path.Combine(dir.Path, "run"), (kind, payload) =>
        {
            if (kind == "eval") evals.Add((double)payload.GetType().GetProperty("loss")!.GetValue(payload)!);
            if (kind == "step" && ((StepRecord)payload).Eval is { } e) evals.Add(e);
            if (kind == "sven") svenLines++;
        }).Run(new PauseControl());
        Assert.True(done.Finished);
        Assert.Equal(30, svenLines);
        Assert.False(loaded.Model.Parameters.Trainable.Any(p => p.M is not null || p.V is not null), "Sven allocated AdamW moments");
        _output.WriteLine($"loss over the training sequences: {evals[0]:F4} at step 0, {evals[^1]:F4} at step 30; " +
                          $"step losses {string.Join(" ", done.History.Select(h => h.Loss.ToString("F3")))}");
        Assert.True(evals[^1] < 0.8 * evals[0], $"the training loss did not fall: {evals[0]:F4} -> {evals[^1]:F4}");
    }

    // ── refusals and options ─────────────────────────────────────────────

    private static TrainOptions FromCli(TrainOptions? saved, params string[] args)
    {
        var program = typeof(Amql.Cli.CliHelp).Assembly.GetType("Amql.Cli.Program")!;
        var method = program.GetMethod("TrainOptionsFrom", BindingFlags.NonPublic | BindingFlags.Static)!;
        try
        {
            return (TrainOptions)method.Invoke(null, [(string[])["container", .. args], saved])!;
        }
        catch (TargetInvocationException e) when (e.InnerException is not null)
        {
            throw e.InnerException;
        }
    }

    private static string Refused(TrainOptions? saved, params string[] args)
    {
        var e = Assert.ThrowsAny<Exception>(() => FromCli(saved, args));
        Assert.Equal("CliException", e.GetType().Name);
        return e.Message;
    }

    [Fact]
    public void The_Cli_Defaults_Validates_And_Refuses_Sven_Options()
    {
        // Rowan is the default (TrainRowanTests); AdamW keeps the trainer's rate as Rowan does.
        Assert.Equal((Optimizer.Rowan, 1e-5), (FromCli(null, "--steps", "3").Optimizer, FromCli(null, "--steps", "3").LearningRate));
        var adamw = FromCli(null, "--steps", "3", "--optimizer", "adamw");
        Assert.Equal(Optimizer.AdamW, adamw.Optimizer);
        Assert.Equal(1e-5, adamw.LearningRate);

        var sven = FromCli(null, "--steps", "3", "--optimizer", "sven", "--accumulate", "4");
        Assert.Equal(Optimizer.Sven, sven.Optimizer);
        Assert.Equal(0.1, sven.LearningRate);
        Assert.Equal(0.01, sven.MinLearningRate);
        Assert.Equal((0, 1e-3, 2.0), (sven.SvenRank, sven.SvenRtol, sven.SvenKappa));

        var given = FromCli(null, "--optimizer", "Sven", "--lr", "0.3", "--sven-rank", "2", "--sven-rtol", "0", "--sven-kappa", "1");
        // Without --min-lr, a tenth of the rate given.
        Assert.Equal((0.3, 0.3 / 10, 2, 0.0, 1.0), (given.LearningRate, given.MinLearningRate, given.SvenRank, given.SvenRtol, given.SvenKappa));

        Assert.Contains("adamw or sven", Refused(null, "--optimizer", "sgd"));
        Assert.Contains("--sven-rtol", Refused(null, "--optimizer", "sven", "--sven-rtol", "1"));
        Assert.Contains("--sven-rtol", Refused(null, "--optimizer", "sven", "--sven-rtol", "-0.1"));
        Assert.Contains("--sven-kappa", Refused(null, "--optimizer", "sven", "--sven-kappa", "0"));
        Assert.Contains("--sven-rank", Refused(null, "--optimizer", "sven", "--sven-rank", "-1"));
        Assert.Contains("--optimizer sven", Refused(null, "--sven-rank", "2"));
        Assert.Contains("tensor-parallel", Refused(null, "--optimizer", "sven", "--tp", "a:1"));
        Assert.Contains("tensor-parallel", Refused(null, "--optimizer", "sven", "--tp-local", "0,1"));
        Assert.Contains("--teacher", Refused(null, "--optimizer", "sven", "--teacher", "teacher-container"));

        // On resume: the optimiser is fixed; Sven's settings may change.
        Assert.Contains("cannot change on a resumed run", Refused(FromCli(null, "--steps", "3"), "--optimizer", "sven"));
        Assert.Contains("cannot change on a resumed run", Refused(FromCli(null, "--optimizer", "sven"), "--optimizer", "adamw"));
        var resumed = FromCli(FromCli(null, "--optimizer", "sven"), "--optimizer", "sven", "--sven-rtol", "0.01", "--sven-kappa", "1.5", "--sven-rank", "3");
        Assert.Equal((Optimizer.Sven, 0.01, 1.5, 3), (resumed.Optimizer, resumed.SvenRtol, resumed.SvenKappa, resumed.SvenRank));
        Assert.Equal(0.1, resumed.LearningRate);
    }

    [Fact]
    public void A_State_Saved_Before_Sven_Resumes_As_AdamW_And_Sven_Round_Trips()
    {
        var saved = JsonNode.Parse(JsonSerializer.Serialize(new TrainState { Options = new TrainOptions { Steps = 3 } }, Trainer.Json))!;
        var options = saved["options"]!.AsObject();
        Assert.Equal("adamW", options["optimizer"]!.GetValue<string>());
        foreach (var key in new[] { "optimizer", "svenRank", "svenRtol", "svenKappa" })
        {
            options.Remove(key);
        }
        var old = JsonSerializer.Deserialize<TrainState>(saved.ToJsonString(), Trainer.Json)!;
        Assert.Equal(Optimizer.AdamW, old.Options.Optimizer);
        Assert.Equal((0, 1e-3, 2.0), (old.Options.SvenRank, old.Options.SvenRtol, old.Options.SvenKappa));

        string json = JsonSerializer.Serialize(new TrainState { Options = new TrainOptions { Optimizer = Optimizer.Sven, SvenKappa = 1 } }, Trainer.Json);
        Assert.Contains("\"sven\"", json);
        var back = JsonSerializer.Deserialize<TrainState>(json, Trainer.Json)!;
        Assert.Equal((Optimizer.Sven, 1.0), (back.Options.Optimizer, back.Options.SvenKappa));
    }

    [Fact]
    public void The_Trainer_Refuses_Sven_With_On_Policy_Distillation()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        using var loaded = Load(container);
        var withTeacher = SvenOptions(1, 0.1, 2);
        withTeacher.Teacher = "teacher";
        Assert.Throws<NotSupportedException>(() =>
            new Trainer(loaded.Model, new TrainState { Options = withTeacher }, Sequences(), [], Path.Combine(dir.Path, "a"), (_, _) => { }));
        var trainer = new Trainer(loaded.Model, new TrainState { Options = SvenOptions(1, 0.1, 2) }, Sequences(), [], Path.Combine(dir.Path, "b"), (_, _) => { })
        {
            Batches = (_, micro) => micro.Select(ix => Trainer.BatchOf(Sequences(), ix, 16)).ToList(),
        };
        Assert.Throws<NotSupportedException>(() => trainer.Run(new PauseControl()));
    }
}
