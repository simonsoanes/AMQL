using Amql.Train.Block;

namespace Amql.Tests;

/// <summary>
/// The block drafter's row weights and distributional losses (<see cref="BlockLosses"/>) against their
/// papers' formulas written out directly, and each loss's gradient against central differences.
/// </summary>
public class BlockLossTests
{
    private static float[] Logits(Random r, int v, double spread) => Enumerable.Range(0, v).Select(_ => (float)(spread * (r.NextDouble() * 2 - 1))).ToArray();

    private static double[] Softmax(float[] z)
    {
        double max = z.Max(), s = z.Sum(x => Math.Exp(x - max));
        return z.Select(x => Math.Exp(x - max) / s).ToArray();
    }

    [Theory]
    [InlineData(BlockTokenLoss.Kl)]
    [InlineData(BlockTokenLoss.Tv)]
    [InlineData(BlockTokenLoss.Lk)]
    [InlineData(BlockTokenLoss.LkAlpha)]
    [InlineData(BlockTokenLoss.Renyi)]
    public void Each_Loss_Is_Its_Formula_And_Its_Gradient_Matches_Central_Differences(BlockTokenLoss kind)
    {
        var r = new Random((int)kind + 5);
        const int v = 9;
        for (int trial = 0; trial < 4; trial++)
        {
            var z = Logits(r, v, 2.5);
            var t = Logits(r, v, 2.5);
            var grad = new float[v];
            double loss = BlockLosses.Row(kind, z, t, grad, 1f, 3.0, out double accepted);

            // The formulas, directly.
            var p = Softmax(t);
            var q = Softmax(z);
            double alpha = p.Zip(q, Math.Min).Sum();
            double tv = 0.5 * p.Zip(q, (a, b) => Math.Abs(a - b)).Sum();
            double kl = p.Zip(q, (a, b) => a * Math.Log(a / b)).Sum();
            double lambda = Math.Exp(-3.0 * alpha);
            double want = kind switch
            {
                BlockTokenLoss.Kl => kl,
                BlockTokenLoss.Tv => tv,
                BlockTokenLoss.Lk => lambda * kl + (1 - lambda) * tv,
                BlockTokenLoss.LkAlpha => -Math.Log(alpha),
                _ => -2 * Math.Log(p.Zip(q, (a, b) => Math.Sqrt(a * b)).Sum()),
            };
            Assert.Equal(alpha, accepted, 9);
            Assert.Equal(1 - tv, alpha, 9);
            Assert.Equal(want, loss, 9);

            // LK's λ is a constant to the gradient (sg[α]), so the differences hold it at this point's value.
            const double h = 1e-4;
            for (int i = 0; i < v; i++)
            {
                double At(double d)
                {
                    var zz = (float[])z.Clone();
                    zz[i] = (float)(zz[i] + d);
                    return BlockLosses.Row(kind, zz, t, Span<float>.Empty, 1f, 3.0, out _, kind == BlockTokenLoss.Lk ? lambda : null);
                }
                double numeric = (At(h) - At(-h)) / (2 * h);
                Assert.True(Math.Abs(numeric - grad[i]) < 2e-3 + 1e-2 * Math.Abs(numeric), $"{kind} trial {trial} [{i}]: analytic {grad[i]}, central difference {numeric}");
            }
        }
    }

    [Fact]
    public void Kl_Grad_Is_Scaled()
    {
        var r = new Random(2);
        var z = Logits(r, 7, 1);
        var t = Logits(r, 7, 1);
        var one = new float[7];
        var three = new float[7];
        BlockLosses.Row(BlockTokenLoss.Kl, z, t, one, 1f, 3, out _);
        BlockLosses.Row(BlockTokenLoss.Kl, z, t, three, 3f, 3, out _);
        for (int i = 0; i < 7; i++) Assert.Equal(3 * one[i], three[i], 5);
    }

    [Fact]
    public void Dpace_Weights_Are_The_Papers_Sums_Of_Products()
    {
        // w_j = Σ_{m ≥ j} Π_{i ≤ m} q̃_i, q̃ = (1 − α) q + α (arXiv 2605.18810, eq. 8).
        double[] q = [0.9, 0.4, 0.7, 0.2, 0.5];
        bool[] valid = [true, true, true, true, true];
        const double a = 0.5;
        var smooth = q.Select(x => (1 - a) * x + a).ToArray();
        double Prod(int to) => Enumerable.Range(0, to + 1).Aggregate(1.0, (acc, i) => acc * smooth[i]);
        var want = Enumerable.Range(0, q.Length).Select(j => Enumerable.Range(j, q.Length - j).Sum(Prod)).ToArray();
        var got = BlockLosses.PositionWeights(BlockWeighting.Dpace, q, valid, a, 7);
        for (int j = 0; j < q.Length; j++) Assert.Equal(want[j], got[j], 12);

        var cumulative = BlockLosses.PositionWeights(BlockWeighting.DpaceCumulative, q, valid, a, 7);
        var continuation = BlockLosses.PositionWeights(BlockWeighting.DpaceContinuation, q, valid, a, 7);
        for (int j = 0; j < q.Length; j++)
        {
            Assert.Equal(Prod(j), cumulative[j], 12);
            // 1 + Σ_{m > j} Π_{j < i ≤ m} q̃_i
            double f = 1 + Enumerable.Range(j + 1, q.Length - j - 1).Sum(m => Enumerable.Range(j + 1, m - j).Aggregate(1.0, (acc, i) => acc * smooth[i]));
            Assert.Equal(f, continuation[j], 12);
            // The weight is the product of its two factors.
            Assert.Equal(got[j], cumulative[j] * continuation[j], 12);
        }
    }

    [Fact]
    public void Rows_That_Are_Not_Valid_Weigh_Nothing_And_End_Nothing()
    {
        double[] q = [0.8, 0.3, 0.6, 0.9];
        var all = BlockLosses.PositionWeights(BlockWeighting.Dpace, q, [true, true, false, false], 0.5, 7);
        // With the last two rows gone the first two weigh what a two-row block would.
        var two = BlockLosses.PositionWeights(BlockWeighting.Dpace, q[..2], [true, true], 0.5, 7);
        Assert.Equal(two[0], all[0], 12);
        Assert.Equal(two[1], all[1], 12);
        Assert.Equal(0, all[2]);
        Assert.Equal(0, all[3]);
        var decay = BlockLosses.PositionWeights(BlockWeighting.Decay, q, [true, true, true, false], 0.5, 2);
        Assert.Equal([1, Math.Exp(-0.5), Math.Exp(-1), 0], decay);
    }

    [Fact]
    public void A_Hard_Target_Makes_LkAlpha_The_Cross_Entropy()
    {
        // p a point mass on token k: α = q_k, so −log α = −log q_k.
        var r = new Random(9);
        var z = Logits(r, 6, 2);
        var t = new float[6];
        Array.Fill(t, -200f);
        t[4] = 200f;
        double loss = BlockLosses.Row(BlockTokenLoss.LkAlpha, z, t, Span<float>.Empty, 1f, 3, out double accepted);
        var q = Softmax(z);
        Assert.Equal(q[4], accepted, 9);
        Assert.Equal(-Math.Log(q[4]), loss, 9);
    }
}
