namespace Calendar;

public static class BusinessDays
{
    /// <summary>Business days from start (inclusive) to end (exclusive).</summary>
    public static int Count(DateOnly start, DateOnly end, IEnumerable<DateOnly>? holidays = null)
    {
        var off = holidays?.ToHashSet() ?? [];
        int days = 0;
        for (var d = start; d < end; d = d.AddDays(1))
        {
            if (d.DayOfWeek is not (DayOfWeek.Saturday or DayOfWeek.Sunday) && !off.Contains(d))
            {
                days++;
            }
        }
        return days;
    }
}
