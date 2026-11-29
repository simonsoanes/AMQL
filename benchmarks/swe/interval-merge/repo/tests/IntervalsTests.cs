using Xunit;

namespace Scheduling.Tests;

public class IntervalsTests
{
    [Fact]
    public void MergesOverlapping()
    {
        var merged = Intervals.Merge([new(1, 3), new(2, 5)]);
        Assert.Equal([new Interval(1, 5)], merged);
    }

    [Fact]
    public void KeepsDisjoint()
    {
        var merged = Intervals.Merge([new(1, 2), new(4, 5)]);
        Assert.Equal([new Interval(1, 2), new Interval(4, 5)], merged);
    }
}
