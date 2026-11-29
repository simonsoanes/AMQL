using Xunit;

namespace Planner.Tests;

public class RecurrenceTests
{
    private static List<DateOnly> Dates(params (int Y, int M, int D)[] dates) => dates.Select(d => new DateOnly(d.Y, d.M, d.D)).ToList();

    [Fact]
    public void Daily() =>
        Assert.Equal(Dates((2024, 1, 1), (2024, 1, 3), (2024, 1, 5)),
            Recurrence.Occurrences(new DateOnly(2024, 1, 1), new RecurrenceRule(Frequency.Daily, Interval: 2, Count: 3)).ToList());

    [Fact]
    public void WeeklyUntil() =>
        Assert.Equal(Dates((2024, 1, 3), (2024, 1, 17), (2024, 1, 31)),
            Recurrence.Occurrences(new DateOnly(2024, 1, 3), new RecurrenceRule(Frequency.Weekly, Interval: 2, Until: new DateOnly(2024, 2, 13))).ToList());

    [Fact]
    public void MonthlyMidMonth() =>
        Assert.Equal(Dates((2024, 1, 15), (2024, 2, 15), (2024, 3, 15)),
            Recurrence.Occurrences(new DateOnly(2024, 1, 15), new RecurrenceRule(Frequency.Monthly, Count: 3)).ToList());
}
