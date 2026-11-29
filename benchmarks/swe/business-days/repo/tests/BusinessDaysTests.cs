using Xunit;

namespace Calendar.Tests;

public class BusinessDaysTests
{
    [Fact]
    public void WorkingWeek() => Assert.Equal(5, BusinessDays.Count(new DateOnly(2024, 1, 1), new DateOnly(2024, 1, 6)));

    [Fact]
    public void MidWeekToSaturday() => Assert.Equal(4, BusinessDays.Count(new DateOnly(2024, 1, 2), new DateOnly(2024, 1, 6)));
}
