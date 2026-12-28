using Amql.Train;
using Amql.Train.Block;

namespace Amql.Tests;

/// <summary>
/// The streamed block drafter's host side: each anchor drawn once, the oldest sequences first, the
/// size limit dropping the oldest; and a trainer's saved state resuming to the same weights as a run
/// that never stopped.
/// </summary>
public class BlockStreamTests
{
    private const int TapWidth = 6;

    private static BlockSequence Seq(int length, string source = "text") => new()
    {
        Tokens = Enumerable.Range(0, length).ToArray(),
        Taps = new ushort[length * TapWidth],
        Source = source,
    };

    [Fact]
    public void Anchors_Run_From_The_Start_To_The_Last_Full_Block_Each_Once()
    {
        var s = Seq(20).WithAnchors(5, 4, new Random(1));
        var drawn = new List<int>();
        while (true)
        {
            var ex = s.Take(3, TapWidth);
            if (ex.Anchors.Length == 0)
            {
                break;
            }
            Assert.Equal(ex.Anchors.OrderBy(a => a), ex.Anchors);
            drawn.AddRange(ex.Anchors);
        }
        Assert.Equal(Enumerable.Range(5, 12), drawn.Order());
    }

    [Fact]
    public void A_Share_Keeps_That_Many_Distinct_Anchors_In_Range()
    {
        var s = Seq(104).WithAnchors(1, 4, new Random(5), 0.25); // 100 positions
        var ex = s.Take(1000, TapWidth);
        Assert.Equal(25, ex.Anchors.Length);
        Assert.Equal(25, ex.Anchors.Distinct().Count());
        Assert.All(ex.Anchors, a => Assert.InRange(a, 1, 100));
    }

    [Fact]
    public void Draw_Takes_The_Oldest_First_At_Most_Per_Sequence_And_Drops_Used_Sequences()
    {
        var stream = new BlockStream(1L << 30, TapWidth);
        var rng = new Random(2);
        var a = Seq(14).WithAnchors(1, 4, rng); // anchors 1..10
        var b = Seq(14, "greedy").WithAnchors(1, 4, rng);
        stream.Add(a);
        stream.Add(b);
        Assert.Equal(20, stream.Waiting);
        Assert.Equal(14, stream.TokensBySource["greedy"]);

        var first = stream.Draw(12, 8);
        Assert.Equal([8, 4], first.Select(e => e.Anchors.Length));
        Assert.Equal(8, stream.Waiting);
        var second = stream.Draw(12, 8);
        // a's last 2, then b's next 6 (8 a sequence at most, 12 at most in all)
        Assert.Equal([2, 6], second.Select(e => e.Anchors.Length));
        Assert.Equal(0, stream.Waiting);
        Assert.Equal(20, stream.Drawn);
        Assert.Empty(stream.Draw(4, 8));
        Assert.Equal(0, stream.Bytes);
    }

    [Fact]
    public void The_Limit_Drops_The_Oldest_Sequence_Undrawn()
    {
        long one = Seq(14).Bytes;
        var stream = new BlockStream(one * 2, TapWidth);
        var rng = new Random(3);
        stream.Add(Seq(14).WithAnchors(1, 4, rng));
        stream.Add(Seq(14).WithAnchors(1, 4, rng));
        Assert.Equal(0, stream.Dropped);
        stream.Add(Seq(14).WithAnchors(1, 4, rng));
        Assert.Equal(10, stream.Dropped);
        Assert.Equal(20, stream.Waiting);
        Assert.Equal(one * 2, stream.Bytes);
    }

    [Fact]
    public void Taps_Widen_From_BF16()
    {
        var s = new BlockSequence { Tokens = [1, 2], Taps = [0x3F80, 0xC000, 0, 0x3F00, 0, 0, 0, 0, 0, 0, 0, 0], Source = "text" };
        var ex = s.With([1]);
        Assert.Equal([1f, -2f, 0f, 0.5f], ex.Taps.AsSpan(0, 4).ToArray());
    }

    [Fact]
    public void Hidden_Rows_Widen_From_BF16_And_Count_In_The_Bytes()
    {
        var plain = new BlockSequence { Tokens = [1, 2], Taps = new ushort[12], Source = "text" };
        var kept = new BlockSequence { Tokens = [1, 2], Taps = new ushort[12], Hidden = [0x3F80, 0x4000, 0xBF80, 0], Source = "text" };
        Assert.Null(plain.With([1]).Hidden);
        Assert.Equal([1f, 2f, -1f, 0f], kept.With([1]).Hidden);
        Assert.Equal(plain.Bytes + 8, kept.Bytes);
        kept.WithAnchors(1, 1, new Random(1));
        Assert.Equal([1f, 2f, -1f, 0f], kept.Take(1, 6).Hidden);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Saved_State_Resumes_To_The_Same_Weights(bool cuda)
    {
        IBackend? b = cuda ? CudaBackend.TryCreate(out _) : new CpuBackend();
        if (b is null)
        {
            return;
        }
        using var _b = b as IDisposable;
        var s = BlockDrafterTrainerTests.Setup_(gated: true, seed: 7);
        string dir = Path.Combine(Path.GetTempPath(), "amql-block-state-" + Guid.NewGuid().ToString("N"));
        try
        {
            using var straight = BlockDrafterTrainerTests.Trainer_(b, s);
            for (int i = 0; i < 3; i++)
            {
                straight.Run(s.Ex, backward: true);
                straight.Update(1e-2f);
                if (i == 0)
                {
                    straight.SaveState(dir);
                }
            }

            using var resumed = BlockDrafterTrainerTests.Trainer_(b, s);
            resumed.LoadState(dir);
            Assert.Equal(1, resumed.Steps);
            for (int i = 1; i < 3; i++)
            {
                resumed.Run(s.Ex, backward: true);
                resumed.Update(1e-2f);
            }
            var x = straight.Weights();
            var y = resumed.Weights();
            foreach (var (name, values) in x)
            {
                Assert.Equal(values, y[name]);
            }
        }
        finally
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, true);
            }
        }
    }

    [Fact]
    public void The_Selector_Waits_Then_Ramps_To_Its_Coefficient()
    {
        var o = new BlockRunOptions { SelectorCoefficient = 2.0, SelectorWarmup = 0.1, SelectorRamp = 0.2 };
        Assert.Equal(0, o.SelectorWeightAt(0.05));
        Assert.Equal(0, o.SelectorWeightAt(0.1), 12);
        Assert.Equal(1.0, o.SelectorWeightAt(0.2), 12);
        Assert.Equal(2.0, o.SelectorWeightAt(0.3), 12);
        Assert.Equal(2.0, o.SelectorWeightAt(1.0), 12);
        Assert.Equal(1.0, new BlockRunOptions().SelectorWeightAt(0));
    }
}
