using Xunit;

namespace Calendar.Tests;

public class BusinessDaysIssueTests
{
    [Fact]
    public void SkipsSundays() => Assert.Equal(3, BusinessDays.Count(new DateOnly(2024, 1, 3), new DateOnly(2024, 1, 8)));

    [Fact]
    public void EndExclusive() => Assert.Equal(4, BusinessDays.Count(new DateOnly(2024, 1, 1), new DateOnly(2024, 1, 5)));

    [Fact]
    public void EmptyRange()
    {
        Assert.Equal(0, BusinessDays.Count(new DateOnly(2024, 1, 3), new DateOnly(2024, 1, 3)));
        Assert.Equal(0, BusinessDays.Count(new DateOnly(2024, 1, 9), new DateOnly(2024, 1, 3)));
    }

    [Fact]
    public void Holidays()
    {
        var holidays = new[] { new DateOnly(2024, 1, 2), new DateOnly(2024, 1, 2), new DateOnly(2024, 1, 6) };
        Assert.Equal(4, BusinessDays.Count(new DateOnly(2024, 1, 1), new DateOnly(2024, 1, 8), holidays));
    }

    [Fact]
    public void Fortnight() => Assert.Equal(10, BusinessDays.Count(new DateOnly(2024, 1, 1), new DateOnly(2024, 1, 15)));
}
