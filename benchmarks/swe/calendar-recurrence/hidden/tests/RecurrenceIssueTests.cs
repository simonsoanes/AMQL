using Xunit;

namespace Planner.Tests;

public class RecurrenceIssueTests
{
    private static List<DateOnly> Dates(params (int Y, int M, int D)[] dates) => dates.Select(d => new DateOnly(d.Y, d.M, d.D)).ToList();

    [Fact]
    public void MonthEndDoesNotDrift() =>
        Assert.Equal(Dates((2024, 1, 31), (2024, 2, 29), (2024, 3, 31), (2024, 4, 30)),
            Recurrence.Occurrences(new DateOnly(2024, 1, 31), new RecurrenceRule(Frequency.Monthly, Count: 4)).ToList());

    [Fact]
    public void MonthEndEveryTwoMonths() =>
        Assert.Equal(Dates((2023, 12, 31), (2024, 2, 29), (2024, 4, 30), (2024, 6, 30), (2024, 8, 31)),
            Recurrence.Occurrences(new DateOnly(2023, 12, 31), new RecurrenceRule(Frequency.Monthly, Interval: 2, Count: 5)).ToList());

    [Fact]
    public void IntervalMustBePositive() =>
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            Recurrence.Occurrences(new DateOnly(2024, 1, 1), new RecurrenceRule(Frequency.Daily, Interval: 0, Count: 2)).Take(5).ToList());

    [Fact]
    public void ExceptSkipsWithoutCounting() =>
        Assert.Equal(Dates((2024, 1, 1), (2024, 1, 3), (2024, 1, 4)),
            Recurrence.Occurrences(new DateOnly(2024, 1, 1),
                new RecurrenceRule(Frequency.Daily, Count: 3, Except: [new DateOnly(2024, 1, 2)])).ToList());

    [Fact]
    public void WeeklyDays() =>
        Assert.Equal(Dates((2024, 1, 5), (2024, 1, 15), (2024, 1, 19), (2024, 1, 29)),
            Recurrence.Occurrences(new DateOnly(2024, 1, 3),
                new RecurrenceRule(Frequency.Weekly, Interval: 2, Count: 4, Days: [DayOfWeek.Friday, DayOfWeek.Monday])).ToList());

    [Fact]
    public void WeeklyDaysIncludeStartAndUntil() =>
        Assert.Equal(Dates((2024, 1, 7), (2024, 1, 9), (2024, 1, 14), (2024, 1, 16)),
            Recurrence.Occurrences(new DateOnly(2024, 1, 7),
                new RecurrenceRule(Frequency.Weekly, Until: new DateOnly(2024, 1, 20), Days: [DayOfWeek.Tuesday, DayOfWeek.Sunday])).ToList());

    [Fact]
    public void WeeklyDaysWithExcept() =>
        Assert.Equal(Dates((2024, 1, 1), (2024, 1, 8), (2024, 1, 10)),
            Recurrence.Occurrences(new DateOnly(2024, 1, 1),
                new RecurrenceRule(Frequency.Weekly, Count: 3, Days: [DayOfWeek.Monday, DayOfWeek.Wednesday], Except: [new DateOnly(2024, 1, 3)])).ToList());
}
