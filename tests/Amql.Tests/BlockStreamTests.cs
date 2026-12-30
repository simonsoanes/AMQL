using Amql.Train.Block;

namespace Amql.Tests;

public class BlockStreamTests
{
    private const int Width = 2;

    // A sequence of n tokens (positions 1 … n − block are anchors), every anchor kept, in a fixed order.
    private static BlockSequence Seq(int n, int record, int block = 3) =>
        new BlockSequence { Tokens = Enumerable.Range(0, n).ToArray(), Taps = new ushort[n * Width], Source = record % 2 == 0 ? "greedy" : "text", Record = record }
            .WithAnchors(1, block, new Random(record));

    [Fact]
    public void Draw_Takes_At_Most_Per_Sequence_Anchors_From_Each_Sequence_Oldest_First()
    {
        var stream = new BlockStream(1L << 30, Width);
        stream.Add(Seq(10, 0));   // 7 anchors
        stream.Add(Seq(10, 1));
        stream.Add(Seq(10, 2));
        Assert.Equal(21, stream.Waiting);
        var drawn = stream.Draw(anchors: 8, perSequence: 3);
        Assert.Equal([3, 3, 2], drawn.Select(e => e.Anchors.Length));
        Assert.Equal(8, stream.Drawn);
        Assert.Equal(13, stream.Waiting);
        Assert.All(drawn, e => Assert.Equal(e.Anchors.Order(), e.Anchors));   // sorted within an example
        // Each anchor is drawn once: draw everything that is left and count.
        var rest = stream.Draw(anchors: 100, perSequence: 100);
        Assert.Equal(13, rest.Sum(e => e.Anchors.Length));
        Assert.Equal(0, stream.Held);
        Assert.Equal(0, stream.Bytes);
        var all = drawn.Concat(rest).GroupBy(e => e.Tokens).Select(g => g.SelectMany(e => e.Anchors).Order().ToArray()).ToList();
        Assert.All(all, a => Assert.Equal(Enumerable.Range(1, 7), a));
    }

    [Fact]
    public void The_Oldest_Sequence_Goes_Past_The_Limit_And_Its_Undrawn_Anchors_Count_As_Dropped()
    {
        long one = Seq(10, 0).Bytes;
        var stream = new BlockStream(2 * one, Width);
        stream.Add(Seq(10, 0));
        stream.Draw(anchors: 2, perSequence: 2);   // 5 left in the first
        stream.Add(Seq(10, 1));
        Assert.Equal(2, stream.Held);
        stream.Add(Seq(10, 2));                     // past the limit: the first goes
        Assert.Equal(2, stream.Held);
        Assert.Equal(5, stream.Dropped);
        Assert.Equal(14, stream.Waiting);
        Assert.Equal(2 * one, stream.Bytes);
        Assert.Equal(3, stream.Sequences);
        Assert.Equal(30, stream.Tokens);
        Assert.Equal(1, stream.HeldSince().Record);
        // One sequence alone over the limit is kept: the stream never empties itself.
        var tight = new BlockStream(one / 2, Width);
        tight.Add(Seq(10, 5));
        Assert.Equal(1, tight.Held);
        Assert.Equal(0, tight.Dropped);
    }

    [Fact]
    public void Draw_Sequences_Takes_Whole_Sequences_Oldest_First_And_Drops_Them()
    {
        var stream = new BlockStream(1L << 30, Width);
        stream.Add(Seq(10, 0));
        stream.Add(Seq(12, 1));
        stream.Add(Seq(8, 2));
        stream.Draw(anchors: 3, perSequence: 3);    // the first gives three anchors first
        var whole = stream.DrawSequences(2);
        Assert.Equal(2, whole.Count);
        Assert.Equal(4, whole[0].Anchors.Length);   // what the first had left
        Assert.Equal(10, whole[0].Tokens.Length);
        Assert.Equal(Enumerable.Range(1, 9), whole[1].Anchors);   // the second, every anchor, in order
        Assert.Equal(1, stream.Held);
        Assert.Equal(16, stream.Drawn);
        Assert.Equal(5, stream.Waiting);
        var (record, sequences, tokens, bySource) = stream.HeldSince();
        Assert.Equal((2L, 1L, 8L), (record, sequences, tokens));
        Assert.Equal(8, bySource["greedy"]);
        Assert.Equal(5, stream.DrawSequences(5).Single().Anchors.Length);
        Assert.Empty(stream.DrawSequences(1));
        Assert.Equal(-1, stream.HeldSince().Record);
    }

    [Fact]
    public void Anchor_Share_Keeps_That_Share_And_At_Least_One()
    {
        var s = new BlockSequence { Tokens = new int[43], Taps = new ushort[43 * Width], Source = "text" }.WithAnchors(1, 3, new Random(1), share: 0.25);
        Assert.Equal(10, s.AnchorsLeft);   // ⌈40 × 0.25⌉ of positions 1 … 40
        var tiny = new BlockSequence { Tokens = new int[5], Taps = new ushort[5 * Width], Source = "text" }.WithAnchors(1, 3, new Random(1), share: 0.01);
        Assert.Equal(1, tiny.AnchorsLeft);
    }
}
