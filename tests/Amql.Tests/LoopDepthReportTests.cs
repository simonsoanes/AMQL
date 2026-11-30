using Amql.Inference;
using Xunit;

namespace Amql.Tests;

/// <summary><see cref="LoopDepthReport"/>'s arithmetic on synthetic runs.</summary>
public sealed class LoopDepthReportTests
{
    /// <summary>Four positions, a loop trained for 3 passes, counts 1-4 run.
    /// Position 0 settles after pass 2 (change 0.01) and 2 passes choose as 3 do;
    /// position 1 settles after pass 2 too but 2 passes choose otherwise;
    /// position 2 never settles (0.3, then 0.2) and a fourth pass changes its choice;
    /// position 3 settles only after pass 3 (0.2, then 0.01).</summary>
    private static LoopDepthReport Synthetic()
    {
        double nan = double.NaN;
        return new LoopDepthReport
        {
            Trained = 3,
            Counts = [3, 1, 2, 4],
            Reference = [10, 11, 12, 13],
            ReferenceShare = [0.95f, 0.6f, 0.3f, 0.92f],
            Choices =
            [
                [10, 11, 12, 13],   // 3
                [0, 0, 0, 0],       // 1
                [10, 99, 12, 13],   // 2
                [10, 11, 77, 13],   // 4
            ],
            Kl =
            [
                [0, 0, 0, 0],
                [2, 2, 2, 2],
                [0.1, 1.0, 0.3, 0.2],
                [0.05, 0.05, 0.5, 0.05],
            ],
            Change =
            [
                [nan, nan, nan, nan],
                [nan, nan, nan, nan],       // pass 1: nothing before it
                [0.01, 0.01, 0.3, 0.2],     // pass 2
                [0.005, 0.004, 0.2, 0.01],  // pass 3
                [0.001, 0.001, 0.25, 0.002] // pass 4
            ],
            Cosine =
            [
                [nan, nan, nan, nan],
                [nan, nan, nan, nan],
                [0.9999, 0.9999, 0.9, 0.95],
                [0.99999, 0.99999, 0.95, 0.9999],
                [1, 1, 0.94, 1],
            ],
            Outside = 8,
            Core = 4,
        };
    }

    [Fact]
    public void By_Count_Agreement_Kl_And_Buckets()
    {
        var rows = Synthetic().ByCount();
        Assert.Equal(new[] { 1, 2, 3, 4 }, rows.Select(r => r.Passes));
        var two = rows[1];
        Assert.Equal(0.75, two.Agree, 12);
        Assert.Equal((0.1 + 1.0 + 0.3 + 0.2) / 4, two.MeanKl, 12);
        Assert.Equal((8 + 2 * 4) / 20.0, two.Visits, 12);
        // settled: positions 0 and 3 (both agree); leaning: 1 (does not); uncertain: 2 (agrees).
        Assert.Equal((1.0, 2), two.ByBucket[0]);
        Assert.Equal((0.0, 1), two.ByBucket[1]);
        Assert.Equal((1.0, 1), two.ByBucket[2]);
        Assert.Equal(1.0, rows[2].Agree);
        Assert.Equal(0, rows[2].MeanKl);
        Assert.Equal(0.0, rows[0].Agree);
        Assert.Equal(0.75, rows[3].Agree, 12);
    }

    [Fact]
    public void A_Threshold_Stops_At_The_First_Settled_Pass()
    {
        var report = Synthetic();
        var row = report.ByThreshold(0.05);
        // Positions 0 and 1 stop at 2; 2 and 3 run all 3 (3 settles only at its last pass).
        Assert.Equal(new[] { 0, 0.5, 0.5 }, row.StopShare);
        Assert.Equal(2.5, row.MeanPasses, 12);
        Assert.Equal((8 + 2.5 * 4) / 20.0, row.Visits, 12);
        Assert.Equal(2, row.Stopped);
        Assert.Equal(0.5, row.AgreeStopped, 12);
        Assert.Equal(0.75, row.Agree, 12);
        Assert.Equal((0.1 + 1.0 + 0 + 0) / 4, row.MeanKl, 12);
        // Unsettled at pass 3: only position 2 (0.2 ≥ 0.05), and the fourth pass changes its choice.
        Assert.Equal(0.25, row.Unsettled, 12);
        Assert.Equal(1.0, row.ExtraChanges, 12);
    }

    [Fact]
    public void Threshold_Zero_Never_Stops_And_A_Huge_One_Always_Stops_At_The_First_Allowed()
    {
        var report = Synthetic();
        var never = report.ByThreshold(0);
        Assert.Equal(0, never.Stopped);
        Assert.Equal(3, never.MeanPasses);
        Assert.Equal(1.0, never.Agree);
        Assert.Equal(1.0, never.Unsettled);
        var always = report.ByThreshold(double.PositiveInfinity);
        Assert.Equal(4, always.Stopped);
        Assert.Equal(new[] { 0, 1.0, 0 }, always.StopShare);
        // With at least 3 passes before a stop, nothing stops before the trained 3.
        Assert.Equal(0, report.ByThreshold(double.PositiveInfinity, minPasses: 3).Stopped);
    }

    [Fact]
    public void Cosine_Thresholds_Read_The_Other_Way()
    {
        var row = Synthetic().ByThreshold(0.999, cosine: true);
        Assert.Equal(2, row.Stopped);
        Assert.Equal(new[] { 0, 0.5, 0.5 }, row.StopShare);
    }

    [Fact]
    public void Extra_Changes_Is_Nan_Without_A_Run_Past_The_Trained_Count()
    {
        var full = Synthetic();
        var report = new LoopDepthReport
        {
            Trained = 3, Counts = [1, 2, 3], Reference = full.Reference, ReferenceShare = full.ReferenceShare,
            Choices = full.Choices[..3], Kl = full.Kl[..3], Change = full.Change[..4], Cosine = full.Cosine[..4],
            Outside = 8, Core = 4,
        };
        Assert.True(double.IsNaN(report.ByThreshold(0.05).ExtraChanges));
        Assert.Throws<InvalidOperationException>(() => new LoopDepthReport
        {
            Trained = 3, Counts = [3], Reference = full.Reference, ReferenceShare = full.ReferenceShare,
            Choices = full.Choices[..1], Kl = full.Kl[..1], Change = full.Change, Cosine = full.Cosine, Outside = 8, Core = 4,
        }.ByThreshold(0.05));
    }

    [Fact]
    public void Top_And_Truncated_Kl()
    {
        float[] p = [2f, 1f, 0f, -1f, 3f];
        float[] q = [1f, 1f, 1f, 1f, 1f];
        var (ids, logProbs) = LoopDepthReport.Top(p, 5);
        Assert.Equal(new[] { 4, 0, 1, 2, 3 }, ids);
        Assert.Equal(1.0, logProbs.Sum(x => Math.Exp(x)), 6);

        // The whole support: the exact KL.
        double lse = Math.Log(p.Sum(x => Math.Exp(x)));
        double exact = p.Sum(x => Math.Exp(x - lse) * ((x - lse) - Math.Log(0.2)));
        Assert.Equal(exact, LoopDepthReport.TruncatedKl(ids, logProbs, q), 6);
        Assert.Equal(0, LoopDepthReport.TruncatedKl(ids, logProbs, p), 6);

        // Two of five kept: a lower bound, the rest one outcome.
        var (two, twoLp) = LoopDepthReport.Top(p, 2);
        Assert.Equal(new[] { 4, 0 }, two);
        double bound = LoopDepthReport.TruncatedKl(two, twoLp, q);
        Assert.True(bound <= exact + 1e-9 && bound > 0);
        double pIn = twoLp.Sum(x => Math.Exp(x));
        double manual = twoLp.Sum(x => Math.Exp(x) * (x - Math.Log(0.2))) + (1 - pIn) * Math.Log((1 - pIn) / 0.6);
        Assert.Equal(manual, bound, 6);
    }
}
