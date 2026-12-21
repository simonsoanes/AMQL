using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Piece 3 of docs/persona-vectors.md: the activation loss as a side output at the taps, shift and absolute forms,
/// the aim band's dead zone, the floor and ceiling (F), and the pass that stops at its highest tap. References: a host
/// computation in double from the tap's values, central differences on the residual (element by element) and on the
/// weights (small hybrid and a looped arch-zoo model, with and without recomputation), CUDA against the CPU, and a
/// pass with data and persona rows against the two taken separately.
/// </summary>
public class TrainPersonaLossTests(ITestOutputHelper output)
{
    // ── the host maths ────────────────────────────────────────────────────

    /// <summary>The loss written out again, plainly, in double: the reference for <see cref="PersonaLoss.Evaluate"/>.</summary>
    private static double ReferenceLoss(PersonaTraitTerm[] traits, int[] rows, int[] seq, double[][] targets, double[][]? baseP,
        Func<int, int, double> p, double lambda, int n, int s)
    {
        double Dz(PersonaTraitTerm t, double e) => e > t.AboveAim ? e - t.AboveAim : e < -t.BelowAim ? e + t.BelowAim : 0;
        double loss = 0;
        for (int i = 0; i < traits.Length; i++)
        {
            var t = traits[i];
            if (baseP is not null)
            {
                for (int j = 0; j < rows.Length; j++)
                {
                    double d = Dz(t, (p(rows[j], i) - baseP[j][i]) / t.Gap - targets[j][i]);
                    loss += lambda / (2.0 * n) * t.Weight * d * d;
                }
            }
            else
            {
                foreach (var g in Enumerable.Range(0, rows.Length).GroupBy(j => seq[j]))
                {
                    double mean = g.Average(j => (p(rows[j], i) - t.BaseMean) / t.Gap);
                    double d = Dz(t, mean - targets[g.First()][i]);
                    loss += lambda / (2.0 * s) * t.Weight * d * d;
                }
            }
            for (int j = 0; j < rows.Length; j++)
            {
                double v = p(rows[j], i);
                if (t.Floor is { } lo && v < lo) loss += lambda / (2.0 * n) * t.Weight * (lo - v) * (lo - v) / (t.Gap * t.Gap);
                if (t.Ceiling is { } hi && v > hi) loss += lambda / (2.0 * n) * t.Weight * (v - hi) * (v - hi) / (t.Gap * t.Gap);
            }
        }
        return loss;
    }

    private static readonly PersonaTraitTerm[] Terms =
    [
        new(Gap: 0.8, Target: 0.6, Weight: 1, BelowAim: 0.1, AboveAim: 0.05, BaseMean: 0.2, Floor: -0.5),
        new(Gap: 1.3, Target: -0.3, Weight: 0.5, BelowAim: 0.02, AboveAim: double.PositiveInfinity, BaseMean: -0.1, Ceiling: 0.4),
        new(Gap: 0.6, Target: 0, Weight: 2, BelowAim: 0.08, AboveAim: 0.08, BaseMean: 0.05),
    ];

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void The_Loss_And_Its_Gradient_On_The_Residual_Match_Double_And_Central_Differences(bool shift)
    {
        const int passRows = 14, hidden = 10, k = 3;
        var rng = new Random(5);
        var dirs = Enumerable.Range(0, k).Select(i => Amql.Persona.PersonaMath.Unit(TrainPersonaTapTests.Random(hidden, 100 + i).Select(x => (double)x).ToArray())).ToArray();
        var h = Enumerable.Range(0, passRows * hidden).Select(_ => rng.NextDouble() * 2 - 1).ToArray();
        int[] rows = [1, 2, 3, 5, 8, 9, 10, 12, 13];
        int[] seq = rows.Select(r => r / 7).ToArray();
        var targets = rows.Select(r => Terms.Select(t => r < 7 ? t.Target : 0.0).ToArray()).ToArray();
        var baseP = shift ? rows.Select(_ => Enumerable.Range(0, k).Select(_ => rng.NextDouble() - 0.5).ToArray()).ToArray() : null;
        double P(double[] hv, int r, int i) => Enumerable.Range(0, hidden).Sum(c => hv[r * hidden + c] * dirs[i][c]);
        var personaRows = new PersonaRows { Rows = rows, Sequence = seq, Targets = targets, Base = baseP };
        const double lambda = 1.7;
        int n = rows.Length + 5, s = 4;   // the step's normalisers: this pass is part of a larger step

        var (figures, dp) = PersonaLoss.Evaluate(Terms, personaRows, (r, i) => P(h, r, i), passRows, lambda, n, s);
        double reference = ReferenceLoss(Terms, rows, seq, targets, baseP, (r, i) => P(h, r, i), lambda, n, s);
        Assert.True(reference > 0);
        Assert.Equal(reference, figures.Loss, 12);
        Assert.True(figures.Inside.Sum() < rows.Length * k, "some rows are outside the aim band");

        // ∂L/∂h = ∂L/∂P·V̂ against central differences in double, every element of every row.
        for (int r = 0; r < passRows; r++)
        {
            for (int c = 0; c < hidden; c++)
            {
                double analytic = Enumerable.Range(0, k).Sum(i => dp[r][i] * dirs[i][c]);
                var up = (double[])h.Clone();
                var down = (double[])h.Clone();
                const double step = 1e-6;
                up[r * hidden + c] += step;
                down[r * hidden + c] -= step;
                double numeric = (ReferenceLoss(Terms, rows, seq, targets, baseP, (rr, i) => P(up, rr, i), lambda, n, s) -
                                  ReferenceLoss(Terms, rows, seq, targets, baseP, (rr, i) => P(down, rr, i), lambda, n, s)) / (2 * step);
                Assert.True(Math.Abs(analytic - numeric) <= 1e-7 + 1e-6 * Math.Abs(numeric), $"h[{r},{c}]: analytic {analytic:G9}, numeric {numeric:G9}");
                if (!rows.Contains(r))
                {
                    Assert.Equal(0, analytic);   // nothing off the response rows
                }
            }
        }
    }

    [Fact]
    public void Inside_The_Aim_Band_And_Above_The_Floor_There_Is_No_Loss_And_No_Gradient()
    {
        var t = new PersonaTraitTerm(Gap: 1, Target: 0.5, Weight: 1, BelowAim: 0.2, AboveAim: 0.3, BaseMean: 0, Floor: -10);
        var rows = new PersonaRows { Rows = [0, 1, 2], Sequence = [0, 0, 0], Targets = [[0.5], [0.5], [0.5]], Base = [[0.0], [0.0], [0.0]] };
        double[] p = [0.31, 0.79, 0.5];   // e = −0.19, 0.29, 0: all inside [−0.2, 0.3]
        var (f, dp) = PersonaLoss.Evaluate([t], rows, (r, _) => p[r], 3, 1, 3, 1);
        Assert.Equal(0, f.Loss);
        Assert.All(dp, d => Assert.Equal(0, d[0]));
        Assert.Equal(3, f.Inside[0]);
        Assert.Equal(0, f.OutsideBound[0]);
    }

    /// <summary>A neutral row has its own band, ±d on both sides: a wanted trait whose accepted band is open above
    /// (no loss above its target on a persona row) is still pulled back when a neutral row drifts up past d, and
    /// down past −d; inside ±d nothing. Shift form and absolute form; loss and gradient by hand.</summary>
    [Fact]
    public void A_Neutral_Row_Is_Held_Within_The_Drift_Allowance_Even_Where_The_Traits_Band_Is_Open()
    {
        // Wanted, open above: τ⁺ = ∞.
        var t = new PersonaTraitTerm(Gap: 0.5, Target: 0, Weight: 2, BelowAim: 0.25, AboveAim: double.PositiveInfinity, BaseMean: 0.1);
        double[] p = [0.4, 0.4, 0.05, -0.3];   // shift form, base 0: z = 0.8, 0.8, 0.1, −0.6
        var persona = new PersonaRows { Rows = [0, 1, 2, 3], Sequence = [0, 1, 2, 3], Targets = [[0.0], [0.0], [0.0], [0.0]], Base = [[0.0], [0.0], [0.0], [0.0]] };
        var (fp, dpp) = PersonaLoss.Evaluate([t], persona, (r, _) => p[r], 4, 1.5, 4, 4);
        // On a persona row: up is free, down past −0.25 is not.
        Assert.Equal(1.5 / 4 * 2 * 0.35 * 0.35 * 0.5, fp.Loss, 12);
        Assert.Equal(0, dpp[0][0]);
        var neutral = new PersonaRows
        {
            Rows = [0, 1, 2, 3], Sequence = [0, 1, 2, 3], Targets = [[0.0], [0.0], [0.0], [0.0]], Base = [[0.0], [0.0], [0.0], [0.0]],
            Neutral = [true, false, true, true], NeutralAllowance = 0.25,
        };
        var (fn, dpn) = PersonaLoss.Evaluate([t], neutral, (r, _) => p[r], 4, 1.5, 4, 4);
        // Row 0 neutral at z 0.8: 0.55 past d, pulled down; row 1 a persona row: free; row 2 inside ±d; row 3 0.35 below.
        double expected = 1.5 / 4 * 2 * 0.5 * (0.55 * 0.55 + 0.35 * 0.35);
        Assert.Equal(expected, fn.Loss, 12);
        Assert.Equal(1.5 / 4 * 2 * 0.55 / 0.5, dpn[0][0], 12);
        Assert.Equal(0, dpn[1][0]);
        Assert.Equal(0, dpn[2][0]);
        Assert.Equal(-1.5 / 4 * 2 * 0.35 / 0.5, dpn[3][0], 12);
        // The shares are kept apart: the one persona row (z 0.8, open above) is inside; of three neutral rows one.
        Assert.Equal((1, 3, 1), (fn.Inside[0], fn.NeutralRows, fn.NeutralInside[0]));
        // The absolute form reads the same band for a neutral sequence (z = (p − b)/g, mean over its rows).
        var absolute = new PersonaRows { Rows = [0, 1], Sequence = [0, 0], Targets = [[0.0], [0.0]], Neutral = [true, true], NeutralAllowance = 0.25 };
        var (fa, dpa) = PersonaLoss.Evaluate([t], absolute, (r, _) => p[r], 2, 1, 2, 1);
        double zbar = (0.4 - 0.1) / 0.5;   // 0.6
        Assert.Equal(2 * 0.5 * (zbar - 0.25) * (zbar - 0.25), fa.Loss, 12);
        Assert.Equal(0.5 * 2 * (zbar - 0.25) / 0.5, dpa[0][0], 12);
    }

    /// <summary>A neutral row's allowance is aim·d, the aim a persona row's band is narrowed by (0 in raw units).</summary>
    [Fact]
    public void The_Neutral_Allowance_Is_The_Aim_Times_The_Drift_Allowance()
    {
        var v = TrainPersonaRunTests.Vectors(0.5, "humorous", "good");
        var spec = TrainPersonaRunTests.Spec();
        var plan = PersonaPlan.Build(spec, v, TrainPersonaRunTests.Taps, TrainPersonaRunTests.Hidden, PersonaHold.Both);
        Assert.Equal(spec.AimOrDefault * Amql.Persona.PersonaRules.DriftAllowance, plan.NeutralAllowance, 12);
        Assert.True(spec.AimOrDefault < 1);
    }

    // ── on a model ────────────────────────────────────────────────────────

    internal sealed class Setup : IDisposable
    {
        public required PersonaTaps Taps { get; init; }
        public required PersonaRows Rows { get; init; }
        public required double[][] Directions { get; init; }
        public double[][][]? Base { get; set; }

        public PersonaPass Pass(int passRows, double lambda, bool backward, bool absolute, bool capture = false) => new()
        {
            Rows = Rows, Base = absolute ? null : Base, PassRows = passRows, Lambda = lambda, NormRows = Rows.Rows.Length + 3,
            NormSequences = Rows.Sequence.Distinct().Count() + 1, Backward = backward, Capture = capture,
        };

        public TapHooks Hooks(TrainableModel model, PersonaPass pass, bool stop) =>
            new(model.TapCount) { Read = Taps.Reader(pass), StopAfter = stop ? Taps.TopTap : -1 };

        public void Dispose() => Taps.Dispose();
    }

    internal static Setup MakeSetup(TrainableModel model, IBackend backend, TokenBatch batch, int[] lossTaps, int k = 2, int firstResponse = 3)
    {
        int hidden = model.Plan.HiddenSize;
        var dirs = Enumerable.Range(0, k).Select(i => Amql.Persona.PersonaMath.Unit(TrainPersonaTapTests.Random(hidden, 200 + i).Select(x => (double)x).ToArray())).ToArray();
        var terms = Enumerable.Range(0, k).Select(i => Terms[i] with { Floor = null, Ceiling = null }).ToArray();
        var taps = new PersonaTaps(backend, model.TapCount, hidden, lossTaps.Select(t => new PersonaLossTap { Tap = t, Directions = dirs, Terms = terms }).ToArray());
        var rows = Enumerable.Range(0, batch.Ids.Length).Where(r => r % batch.Seq >= firstResponse).ToArray();
        return new Setup
        {
            Taps = taps, Directions = dirs,
            Rows = new PersonaRows
            {
                Rows = rows, Sequence = rows.Select(r => r / batch.Seq).ToArray(),
                Targets = rows.Select(r => terms.Select(t => r / batch.Seq == 0 ? t.Target : -t.Target).ToArray()).ToArray(),
            },
        };
    }

    private static TokenBatch Batch(int seqs, int seq, int vocab, int seed, bool targets = true)
    {
        var rng = new Random(seed);
        var ids = Enumerable.Range(0, seqs * seq).Select(_ => rng.Next(vocab)).ToArray();
        var t = ids.Select((_, i) => !targets || i % seq < 3 ? -1 : rng.Next(vocab)).ToArray();
        return new TokenBatch { Ids = ids, Targets = t, Batch = seqs, Seq = seq };
    }

    /// <summary>The base projections at θ₀ (a capture pass), as the shift form's q.</summary>
    internal static void TakeBase(TrainableModel model, Setup s, TokenBatch batch)
    {
        var pass = s.Pass(batch.Ids.Length, 0, false, absolute: false, capture: true);
        model.StepWith(batch, s.Hooks(model, pass, stop: true), 0, false);
        s.Base = pass.Captured;
    }

    [Fact]
    public void The_Loss_At_The_Taps_Matches_A_Host_Computation_In_Double_From_The_Taps_Values()
    {
        using var dir = new TempDir();
        string path = TrainModelTests.WriteHybrid(dir.Path);
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var cpu = new CpuBackend(2);
        using var model = new TrainableModel(plan, store, cpu, new TrainSelection(), 16);
        var batch = Batch(2, 10, 40, 12, targets: false);
        using var s = MakeSetup(model, cpu, batch, [0, 1]);
        // The base: shifted rows (a different batch's values stand in for θ₀'s).
        s.Base = s.Taps.Loss.Select(_ => s.Rows.Rows.Select((_, j) => new[] { 0.1 * j, -0.05 * j }).ToArray()).ToArray();
        foreach (bool absolute in new[] { false, true })
        {
            // The residual at each loss tap, read by a hook that only looks.
            var seen = new Dictionary<int, float[]>();
            var look = new TapHooks(model.TapCount) { Read = (tap, h, _) => { seen[tap] = h.ToArray(); return null; }, StopAfter = 1 };
            model.StepWith(batch, look, 0, false);
            var pass = s.Pass(batch.Ids.Length, 1.3, false, absolute);
            model.StepWith(batch, s.Hooks(model, pass, stop: true), 0, false);
            double expected = 0;
            int hidden = plan.HiddenSize;
            for (int slot = 0; slot < 2; slot++)
            {
                var hv = seen[s.Taps.Loss[slot].Tap];
                double P(int r, int i) => Enumerable.Range(0, hidden).Sum(c => (double)hv[r * hidden + c] * s.Directions[i][c]);
                expected += ReferenceLoss(s.Taps.Loss[slot].Terms, s.Rows.Rows, s.Rows.Sequence, s.Rows.Targets, absolute ? null : s.Base![slot], P,
                    1.3, pass.NormRows, pass.NormSequences);
            }
            Assert.True(expected > 1e-3);
            // P is one f32 product on the backend; the rest is double.
            Assert.True(Math.Abs(pass.Loss - expected) <= 1e-5 * expected, $"{(absolute ? "absolute" : "shift")}: loss {pass.Loss:G9}, host {expected:G9}");
        }
    }

    private static Dictionary<string, float[]> Grads(TrainableModel model, Action run)
    {
        model.Parameters.ZeroGrads();
        run();
        return model.Parameters.Trainable.ToDictionary(p => p.Key, p => p.Grad!.ToArray());
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    public void Weight_Gradients_Match_Central_Differences_On_The_Small_Hybrid(bool recompute, bool absolute)
    {
        using var dir = new TempDir();
        string path = TrainModelTests.WriteHybrid(dir.Path);
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var cpu = new CpuBackend(2);
        using var model = new TrainableModel(plan, store, cpu, new TrainSelection(), 16) { RecomputeLayers = recompute };
        var batch = Batch(2, 10, 40, 13, targets: false);
        using var s = MakeSetup(model, cpu, batch, [0, 1]);
        TakeBase(model, s, batch);
        const double lambda = 2.0;
        var grads = Grads(model, () =>
        {
            var pass = s.Pass(batch.Ids.Length, lambda, true, absolute);
            model.StepWith(batch, s.Hooks(model, pass, stop: true), 0, true);
            Assert.True(pass.Loss > 0);
        });
        double LossOnly()
        {
            var pass = s.Pass(batch.Ids.Length, lambda, false, absolute);
            model.StepWith(batch, s.Hooks(model, pass, stop: true), 0, false);
            return pass.Loss;
        }
        // Above the top tap (layer 2, the final norm, the head) nothing runs and nothing is learned.
        foreach (var (key, g) in grads.Where(kv => kv.Key.Contains("decoder_stack/2.") || kv.Key.Contains("final_norm")))
        {
            Assert.All(g, x => Assert.Equal(0f, x));
        }
        TrainPersonaTapTests.CheckAgainstCentralDifferences(model, cpu, LossOnly, grads,
            k => k.Contains("decoder_stack/0.") || k.Contains("decoder_stack/1.") || k.EndsWith("embedding/weight"), 1e-3, 2e-4, 3e-2, maxProbes: 14);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Weight_Gradients_Match_Central_Differences_On_A_Looped_Model(bool recompute)
    {
        using var f = new TrainArchTests.Fixture("inkling2_loop");
        var cpu = new CpuBackend(2);
        using var model = f.Model(cpu, recompute);
        var batch = Batch(2, 10, f.Plan.Output!.VocabSize, 14, targets: false);
        int last = model.TapCount - 1;
        using var s = MakeSetup(model, cpu, batch, [1, last - 1]);
        TakeBase(model, s, batch);
        const double lambda = 2.0;
        model.Choices = new TrainableModel.ChoiceLog();
        var grads = Grads(model, () =>
        {
            var pass = s.Pass(batch.Ids.Length, lambda, true, absolute: false);
            model.StepWith(batch, s.Hooks(model, pass, stop: true), 0, true);
        });
        model.Choices.Replay = true;
        double LossOnly()
        {
            var pass = s.Pass(batch.Ids.Length, lambda, false, absolute: false);
            model.StepWith(batch, s.Hooks(model, pass, stop: true), 0, false);
            return pass.Loss;
        }
        TrainPersonaTapTests.CheckAgainstCentralDifferences(model, cpu, LossOnly, grads, _ => true, 1e-3, 2e-4, 3e-2, maxProbes: 12);
    }

    [Fact]
    public void A_Pass_With_Data_And_Persona_Rows_Equals_The_Two_Taken_Separately()
    {
        using var dir = new TempDir();
        string path = TrainModelTests.WriteHybrid(dir.Path);
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var cpu = new CpuBackend(2);
        using var model = new TrainableModel(plan, store, cpu, new TrainSelection(), 16);
        var batch = Batch(2, 10, 40, 15);
        using var s = MakeSetup(model, cpu, batch, [0, 1]);
        TakeBase(model, s, batch);
        float w = 1f / batch.TargetCount;
        double lossPersona = 0;
        var together = Grads(model, () =>
        {
            var pass = s.Pass(batch.Ids.Length, 1.5, true, absolute: false);
            model.StepWith(batch, s.Hooks(model, pass, stop: false), w, true);
            lossPersona = pass.Loss;
        });
        var data = Grads(model, () => model.Step(batch, w, true));
        double lossPersona2 = 0;
        var persona = Grads(model, () =>
        {
            var pass = s.Pass(batch.Ids.Length, 1.5, true, absolute: false);
            model.StepWith(batch, s.Hooks(model, pass, stop: true), 0, true);
            lossPersona2 = pass.Loss;
        });
        Assert.Equal(lossPersona2, lossPersona, 12);
        foreach (var (key, g) in together)
        {
            var a = data[key];
            var b = persona[key];
            double scale = Math.Max(1e-6, g.Max(x => Math.Abs((double)x)));
            for (int i = 0; i < g.Length; i++)
            {
                // The same terms added in another order: f32 rounding of the sum only.
                Assert.True(Math.Abs(g[i] - (a[i] + b[i])) <= 2e-5 * scale + 1e-8, $"{key}[{i}]: together {g[i]:G8}, apart {a[i] + b[i]:G8}");
            }
        }
    }

    [Fact]
    public void The_Activation_Loss_On_Cuda_Matches_The_Cpu()
    {
        var gpu = CudaBackend.TryCreate(out string? why);
        if (gpu is null)
        {
            output.WriteLine($"no CUDA: {why}");
            return;
        }
        output.WriteLine($"CUDA: {gpu.Describe()}");
        using var dir = new TempDir();
        string path = TrainModelTests.WriteHybrid(dir.Path);
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var cpu = new CpuBackend(2);
        var batch = Batch(3, 10, 40, 16);
        float w = 1f / batch.TargetCount;
        using var onCpu = new TrainableModel(plan, store, cpu, new TrainSelection(), 16);
        using var onGpu = new TrainableModel(plan, store, gpu, new TrainSelection(), 16);
        using var sc = MakeSetup(onCpu, cpu, batch, [0, 2]);
        using var sg = MakeSetup(onGpu, gpu, batch, [0, 2]);
        TakeBase(onCpu, sc, batch);
        sg.Base = sc.Base;
        foreach (bool stop in new[] { true, false })
        {
            double lc = 0, lg = 0;
            var gc = Grads(onCpu, () => { var p = sc.Pass(batch.Ids.Length, 1, true, false); onCpu.StepWith(batch, sc.Hooks(onCpu, p, stop), w, true); lc = p.Loss; });
            var gg = Grads(onGpu, () => { var p = sg.Pass(batch.Ids.Length, 1, true, false); onGpu.StepWith(batch, sg.Hooks(onGpu, p, stop), w, true); lg = p.Loss; });
            Assert.True(Math.Abs(lc - lg) <= 1e-4 * Math.Max(lc, 1e-3), $"loss cpu {lc}, cuda {lg}");
            foreach (var (key, a) in gc)
            {
                var b = gg[key];
                double scale = Math.Max(1e-4, a.Max(v => Math.Abs((double)v)));
                for (int i = 0; i < a.Length; i++)
                {
                    Assert.True(Math.Abs(a[i] - b[i]) <= 3e-3 * scale + 1e-6, $"{key}[{i}]: cpu {a[i]:G6}, cuda {b[i]:G6}");
                }
            }
        }
        gpu.Dispose();
    }
}
