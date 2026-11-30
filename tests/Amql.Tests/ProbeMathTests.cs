using System.Text.Json;
using Amql.Cli;
using Xunit;

namespace Amql.Tests;

/// <summary>Named probes: the fit finds a planted direction, the held-out figures are the
/// statistics they name, a probe with nothing behind it is called unusable, the steering update
/// scales and clamps a projection as stated, and an old directions file still reads.</summary>
public class ProbeMathTests
{
    private const int Hidden = 24;

    private static float[] Gaussian(Random rng, int n, double scale = 1) =>
        Enumerable.Range(0, n).Select(_ => (float)(scale * Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()))).ToArray();

    private static float[] Unit(int seed) => DirectionalAblation.Normalised(Gaussian(new Random(seed), Hidden));

    /// <summary>Rows around a shared offset, the yes ones shifted by <paramref name="shift"/> along <paramref name="d"/>.</summary>
    private static List<float[]> Rows(int n, float[] d, double shift, int seed, double noise = 1)
    {
        var rng = new Random(seed);
        var offset = Gaussian(new Random(99), Hidden, 3);
        return Enumerable.Range(0, n).Select(_ =>
        {
            var x = Gaussian(rng, Hidden, noise);
            for (int i = 0; i < Hidden; i++) x[i] += offset[i] + (float)(shift * d[i]);
            return x;
        }).ToList();
    }

    [Fact]
    public void Fit_finds_a_planted_direction_and_separates_the_classes()
    {
        var d = Unit(1);
        var fit = ProbeMath.Fit(Rows(200, d, 4, 2), Rows(200, d, 0, 3), projected: false);
        Assert.True(DirectionalAblation.Dot(fit.Direction, d) > 0.9, "the direction is the planted one");
        Assert.True(fit.YesMean > fit.NoMean);
        Assert.InRange(fit.YesMean - fit.NoMean, 3.5, 4.5);
        Assert.True(fit.Separation > 3);
        Assert.InRange(fit.YesSpread, 0.7, 1.3);
    }

    [Fact]
    public void Projected_fit_is_orthogonal_to_the_no_mean()
    {
        var d = Unit(4);
        var no = Rows(50, d, 0, 5);
        var fit = ProbeMath.Fit(Rows(50, d, 3, 6), no, projected: true);
        Assert.Equal(0, DirectionalAblation.Dot(fit.Direction, DirectionalAblation.Normalised(ProbeMath.Mean(no))), 4);
        Assert.Equal(1, DirectionalAblation.Dot(fit.Direction, fit.Direction), 4);
    }

    [Theory]
    [InlineData(new[] { 3.0, 4 }, new[] { 1.0, 2 }, 1.0)]
    [InlineData(new[] { 1.0, 2 }, new[] { 3.0, 4 }, 0.0)]
    [InlineData(new[] { 1.0, 3 }, new[] { 2.0 }, 0.5)]
    [InlineData(new[] { 2.0, 2 }, new[] { 2.0, 2 }, 0.5)]
    [InlineData(new[] { 1.0, 2, 3 }, new[] { 0.0, 2, 5 }, 4.5 / 9)]
    public void Auc_is_the_share_of_yes_no_pairs_ordered_ties_half(double[] yes, double[] no, double expected) =>
        Assert.Equal(expected, ProbeMath.Auc(yes, no), 10);

    [Fact]
    public void Accuracy_reads_the_side_the_yes_mean_is_on()
    {
        double[] yes = [5, 6, -1], no = [0, 1, 4];
        double t = ProbeMath.Threshold(5, 1);
        Assert.Equal(3, t);
        Assert.Equal(4.0 / 6, ProbeMath.Accuracy(yes, no, t, 5, 1), 10);
        // The same data with the means swapped: yes now sits below.
        double[] yesLow = [-5, -6, 1], noHigh = [0, -1, -4];
        Assert.Equal(4.0 / 6, ProbeMath.Accuracy(yesLow, noHigh, -3, -5, -1), 10);
        Assert.True(ProbeMath.IsYes(-4, -3, -5, -1));
    }

    [Theory]
    [InlineData(0.5, 0)]
    [InlineData(0.975, 1.959963985)]
    [InlineData(0.001, -3.090232306)]
    [InlineData(0.9999, 3.719016485)]
    public void Normal_quantile_matches_the_tables(double p, double z) => Assert.Equal(z, ProbeMath.NormalQuantile(p), 6);

    [Fact]
    public void Null_auc_spread_is_mann_whitney()
    {
        Assert.Equal(Math.Sqrt(21.0 / 1200), ProbeMath.NullAucSpread(10, 10), 12);
    }

    private static (HeldOutScore Best, int Candidates) BestOf(int taps, int nTrain, int nHeld, double shift, int seed)
    {
        var scores = new List<HeldOutScore> { new(0, 0.5, 0.5) };
        for (int t = 1; t <= taps; t++)
        {
            var d = Unit(seed * 100 + t);
            var fit = ProbeMath.Fit(Rows(nTrain, d, shift, seed * 7 + t), Rows(nTrain, d, 0, seed * 11 + t), projected: true);
            scores.Add(ProbeMath.Score(fit, Rows(nHeld, d, shift, seed * 13 + t), Rows(nHeld, d, 0, seed * 17 + t)));
        }
        var ranked = ProbeMath.RankTaps(scores);
        return (scores[ranked[0]], ranked.Length);
    }

    [Fact]
    public void A_planted_behaviour_is_usable()
    {
        var (best, candidates) = BestOf(20, 40, 20, 3, 1);
        var verdict = ProbeMath.Judge(best, 20, 20, candidates, 0.8);
        Assert.True(verdict.Usable, verdict.Reason);
        Assert.True(best.Accuracy > 0.85);
    }

    [Fact]
    public void Noise_is_not_a_usable_probe_even_after_picking_the_best_tap()
    {
        for (int seed = 1; seed <= 5; seed++)
        {
            var (best, candidates) = BestOf(30, 20, 20, 0, seed);
            var verdict = ProbeMath.Judge(best, 20, 20, candidates, 0.8);
            Assert.False(verdict.Usable, $"seed {seed}: {verdict.Reason}");
        }
    }

    [Fact]
    public void Too_few_held_out_prompts_cannot_pass_and_say_so()
    {
        var verdict = ProbeMath.Judge(new HeldOutScore(9, 1, 1), 3, 3, 30, 0.8);
        Assert.False(verdict.Usable);
        Assert.Contains("more held-out", verdict.Reason);
        Assert.True(ProbeMath.ChanceAuc(3, 3, 30) > 1);
        Assert.True(ProbeMath.ChanceAuc(40, 40, 30) < 0.8);
    }

    [Fact]
    public void Swapped_classes_on_held_out_are_named()
    {
        var verdict = ProbeMath.Judge(new HeldOutScore(-2, 0.1, 0.1), 30, 30, 10, 0.8);
        Assert.False(verdict.Usable);
        Assert.Contains("swap", verdict.Reason);
    }

    [Fact]
    public void Rank_skips_the_embeddings_and_breaks_auc_ties_on_separation()
    {
        var scores = new[]
        {
            new HeldOutScore(9, 1, 1), new HeldOutScore(1, 0.8, 0.9), new HeldOutScore(2, 1, 1),
            new HeldOutScore(5, 1, 1), new HeldOutScore(3, 0.6, 0.7),
        };
        Assert.Equal(new[] { 3, 2, 1, 4 }, ProbeMath.RankTaps(scores));
    }

    [Theory]
    [InlineData(20, 0.25)]
    [InlineData(7, 0.3)]
    [InlineData(2, 0.1)]
    public void Split_is_seeded_disjoint_and_covers_everything(int n, double share)
    {
        var (train, held) = ProbeMath.Split(n, share, 5);
        Assert.Equal(Enumerable.Range(0, n), train.Concat(held).Order());
        Assert.InRange(held.Length, 1, n - 1);
        Assert.Equal(held, ProbeMath.Split(n, share, 5).HeldOut);
        Assert.Empty(ProbeMath.Split(n, 0, 5).HeldOut);
    }

    // ── steering ──

    private const int Cols = 9;

    private static double[] Along(float[] w, int rows, int cols, float[] u) =>
        Enumerable.Range(0, cols).Select(j => Enumerable.Range(0, rows).Sum(i => (double)u[i] * w[i * cols + j])).ToArray();

    private static float[] Plus(float[] a, float[] b) => a.Zip(b, (x, y) => x + y).ToArray();

    [Theory]
    [InlineData(-1.0)]
    [InlineData(1.0)]
    [InlineData(0.5)]
    [InlineData(-2.0)]
    public void Scale_multiplies_what_is_written_along_the_direction(double s)
    {
        var rng = new Random(3);
        var w = Gaussian(rng, Hidden * Cols);
        var u = Unit(8);
        var after = Plus(w, ProbeMath.ScaleDelta(w, Hidden, Cols, u, s));
        var before = Along(w, Hidden, Cols, u);
        var now = Along(after, Hidden, Cols, u);
        for (int j = 0; j < Cols; j++) Assert.Equal((1 + s) * before[j], now[j], 4);
    }

    [Fact]
    public void Scale_minus_one_is_distil_ablate()
    {
        var w = Gaussian(new Random(4), Hidden * Cols);
        var u = Unit(9);
        Assert.Equal(DirectionalAblation.Delta(w, Hidden, Cols, u, 1, "full"), ProbeMath.ScaleDelta(w, Hidden, Cols, u, -1, "full"));
    }

    /// <summary>A toy residual: h = Σ_l W_l x_l + b, read along r.</summary>
    private static double Read(List<float[]> ws, float[] b, List<float[]> xs, float[] r)
    {
        var h = (float[])b.Clone();
        for (int l = 0; l < ws.Count; l++)
        {
            for (int i = 0; i < Hidden; i++)
            {
                for (int j = 0; j < Cols; j++) h[i] += ws[l][i * Cols + j] * xs[l][j];
            }
        }
        return DirectionalAblation.Dot(h, r);
    }

    [Theory]
    [InlineData(1.0)]
    [InlineData(0.5)]
    public void Clamp_moves_every_projection_the_share_asked_towards_the_target(double s)
    {
        var rng = new Random(11);
        var ws = Enumerable.Range(0, 3).Select(_ => Gaussian(rng, Hidden * Cols)).ToList();
        var bias = Gaussian(rng, Hidden);
        var r = Unit(12);
        const double target = 7.5;
        var (scale, constant) = ProbeMath.Clamp(target, s);
        var patched = ws.Select(w => Plus(w, ProbeMath.ScaleDelta(w, Hidden, Cols, r, scale))).ToList();
        // The bias already there is a writer too: scaled with the matrices, then the constant added.
        var newBias = Plus(Plus(bias, ProbeMath.BiasDelta(r, scale * DirectionalAblation.Dot(bias, r))), ProbeMath.BiasDelta(r, constant));
        for (int k = 0; k < 5; k++)
        {
            var xs = Enumerable.Range(0, 3).Select(_ => Gaussian(rng, Cols)).ToList();
            double p = Read(ws, bias, xs, r), q = Read(patched, newBias, xs, r);
            Assert.Equal((1 - s) * p + s * target, q, 3);
        }
    }

    [Fact]
    public void Clamp_constant_is_shared_over_the_visits_of_a_looped_layer()
    {
        Assert.Equal(2.0, ProbeMath.Clamp(8, 0.5, 2).Constant, 12);
        Assert.Equal(-0.5, ProbeMath.Clamp(8, 0.5, 2).Scale, 12);
    }

    [Fact]
    public void Ratio_strength_takes_one_mean_onto_the_other()
    {
        Assert.Equal(2, ProbeMath.RatioStrength(6, 2)!.Value, 12);
        Assert.Equal(6, 2 * (1 + ProbeMath.RatioStrength(6, 2)!.Value), 12);
        Assert.Equal(-0.75, ProbeMath.RatioStrength(-1, -4)!.Value, 12);
        Assert.Null(ProbeMath.RatioStrength(3, -1));
        Assert.Null(ProbeMath.RatioStrength(3, 0));
    }

    // ── the file ──

    private const string OldDirections = """
        {"Hidden":2,"Taps":[-1,0,1],"TapLayers":[-1,0,1],"Directions":[[1,0],[0,1],[0.6,0.8]],"GoodMeans":[[0,0],[0,0],[0,0]],
         "Separation":[0.1,3,2],"Gap":[0.1,0.5,0.4],"Projected":true,"BadProjection":[0,4,9],"GoodProjection":[0,2,1]}
        """;

    [Fact]
    public void An_old_directions_file_reads_as_a_probe()
    {
        var p = ProbeFile.Parse(OldDirections, "refusal");
        Assert.Equal("refusal", p.Name);
        Assert.Equal(new[] { 0.0, 3, 5 }, p.Threshold);
        Assert.Equal(new[] { 1, 2 }, p.Best);
        Assert.Null(p.HeldOutAuc);
        Assert.True(p.IsYes(5.5, 2));
        Assert.False(p.IsYes(4.5, 2));
        // Spread recovered from d′: (4 − 2) / 3.
        Assert.Equal(2.0 / 3, p.YesSpread[1], 12);
        Assert.Equal(1.5, p.Margin(4, 1), 12);
        Assert.Equal(0.6 * 2 + 0.8 * 3, p.Project([2, 3], 2), 6);
    }

    [Fact]
    public void A_directions_file_without_projections_is_refused()
    {
        const string older = """{"Hidden":2,"Taps":[-1,0],"TapLayers":[-1,0],"Directions":[[1,0],[0,1]],"Separation":[0,1],"Gap":[0,1],"Projected":true}""";
        Assert.ThrowsAny<Exception>(() => ProbeFile.Parse(older, "old"));
    }

    [Fact]
    public void A_probe_round_trips_and_keeps_the_directions_file_fields()
    {
        var p = ProbeFile.Parse(OldDirections, "x") with { Name = "progress", Description = "making progress", HeldOutAuc = [0.5, 0.9, 0.95], Usable = false };
        string json = p.ToJson();
        using (var doc = JsonDocument.Parse(json))
        {
            // What distil ablate and distil refuse read from a directions file.
            foreach (var field in new[] { "Hidden", "Taps", "TapLayers", "Directions", "Separation", "Gap", "Projected", "BadProjection", "GoodProjection" })
            {
                Assert.True(doc.RootElement.TryGetProperty(field, out _), field);
            }
            Assert.Equal(9, doc.RootElement.GetProperty("BadProjection")[2].GetDouble());
        }
        var back = ProbeFile.Parse(json, "ignored");
        Assert.Equal("progress", back.Name);
        Assert.False(back.Usable);
        Assert.Equal(p.Threshold, back.Threshold);
        Assert.Equal(p.HeldOutAuc, back.HeldOutAuc);
        Assert.Equal(p.Directions[2], back.Directions[2]);
    }
}
