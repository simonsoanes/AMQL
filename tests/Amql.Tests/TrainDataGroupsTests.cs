using Amql.Train;
using Xunit;

namespace Amql.Tests;

/// <summary>Several training files in sequence (--data repeated): the epoch order.</summary>
public class TrainDataGroupsTests
{
    /// <summary>The order before groups existed, written out independently of Trainer.</summary>
    private static int[] Reference(int count, int seed, int epoch)
    {
        var order = Enumerable.Range(0, count).ToArray();
        new Random(unchecked(seed * 7919 + epoch)).Shuffle(order);
        return order;
    }

    [Theory]
    [InlineData(1, 1234, 0)]
    [InlineData(57, 1234, 0)]
    [InlineData(57, 7, 3)]
    public void One_file_keeps_the_old_order(int count, int seed, int epoch)
    {
        Assert.Equal(Reference(count, seed, epoch), Trainer.EpochOrder(count, seed, epoch, null));
        Assert.Equal(Reference(count, seed, epoch), Trainer.EpochOrder(count, seed, epoch, [count]));
    }

    [Fact]
    public void Several_files_go_in_order_each_shuffled_within_itself()
    {
        int[] groups = [20, 5, 31];
        for (int epoch = 0; epoch < 3; epoch++)
        {
            var order = Trainer.EpochOrder(56, 1234, epoch, groups);
            Assert.Equal(Enumerable.Range(0, 20), order[..20].Order());
            Assert.Equal(Enumerable.Range(20, 5), order[20..25].Order());
            Assert.Equal(Enumerable.Range(25, 31), order[25..].Order());
            Assert.NotEqual(Enumerable.Range(0, 20), order[..20]);     // shuffled, not left as read
            Assert.Equal(order, Trainer.EpochOrder(56, 1234, epoch, groups));    // a resume sees the same order
        }
        Assert.NotEqual(Trainer.EpochOrder(56, 1234, 0, groups), Trainer.EpochOrder(56, 1234, 1, groups));
    }

    [Fact]
    public void An_empty_file_is_allowed()
    {
        var order = Trainer.EpochOrder(10, 1, 0, [4, 0, 6]);
        Assert.Equal(Enumerable.Range(0, 4), order[..4].Order());
        Assert.Equal(Enumerable.Range(4, 6), order[4..].Order());
    }
}
