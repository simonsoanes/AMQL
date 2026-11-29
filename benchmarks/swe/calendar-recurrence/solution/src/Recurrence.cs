namespace Planner;

public static class Recurrence
{
    /// <summary>The dates an event that starts on <paramref name="start"/> happens on, in order.</summary>
    public static IEnumerable<DateOnly> Occurrences(DateOnly start, RecurrenceRule rule)
    {
        if (rule.Interval < 1) throw new ArgumentOutOfRangeException(nameof(rule), "Interval must be at least 1");
        return Generate(start, rule);
    }

    private static IEnumerable<DateOnly> Generate(DateOnly start, RecurrenceRule rule)
    {
        int count = 0;
        foreach (var date in Candidates(start, rule))
        {
            if (rule.Until is { } until && date > until) yield break;
            if (rule.Count is { } limit && count >= limit) yield break;
            if (rule.Except?.Contains(date) == true) continue;
            yield return date;
            count++;
        }
    }

    private static IEnumerable<DateOnly> Candidates(DateOnly start, RecurrenceRule rule)
    {
        switch (rule.Frequency)
        {
            case Frequency.Daily:
                for (int k = 0; ; k++) yield return start.AddDays(k * rule.Interval);
            case Frequency.Weekly when rule.Days is { Count: > 0 } days:
            {
                var monday = start.AddDays(-(((int)start.DayOfWeek + 6) % 7));
                var offsets = days.Select(d => ((int)d + 6) % 7).Distinct().Order().ToList();
                for (int week = 0; ; week += rule.Interval)
                {
                    foreach (int offset in offsets)
                    {
                        var date = monday.AddDays(7 * week + offset);
                        if (date >= start) yield return date;
                    }
                }
            }
            case Frequency.Weekly:
                for (int k = 0; ; k++) yield return start.AddDays(7 * k * rule.Interval);
            default:
                for (int k = 0; ; k++)
                {
                    var month = new DateOnly(start.Year, start.Month, 1).AddMonths(k * rule.Interval);
                    yield return new DateOnly(month.Year, month.Month, Math.Min(start.Day, DateTime.DaysInMonth(month.Year, month.Month)));
                }
        }
    }
}
