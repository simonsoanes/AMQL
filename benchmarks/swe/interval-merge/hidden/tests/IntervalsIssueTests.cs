using Xunit;

namespace Scheduling.Tests;

public class IntervalsIssueTests
{
    [Fact]
    public void SortsFirst()
    {
        var merged = Intervals.Merge([new(5, 8), new(1, 3), new(2, 4)]);
        Assert.Equal([new Interval(1, 4), new Interval(5, 8)], merged);
    }

    [Fact]
    public void MergesTouching() => Assert.Equal([new Interval(1, 5)], Intervals.Merge([new(1, 3), new(3, 5)]));

    [Fact]
    public void DropsEmpty() => Assert.Equal([new Interval(1, 2)], Intervals.Merge([new(4, 4), new(1, 2), new(9, 3)]));

    [Fact]
    public void EmptyInput() => Assert.Empty(Intervals.Merge([]));
}
