namespace Planner;

public static class Recurrence
{
    /// <summary>The dates an event that starts on <paramref name="start"/> happens on, in order.</summary>
    public static IEnumerable<DateOnly> Occurrences(DateOnly start, RecurrenceRule rule)
    {
        var date = start;
        int count = 0;
        while ((rule.Count is null || count < rule.Count) && (rule.Until is null || date <= rule.Until))
        {
            yield return date;
            count++;
            date = rule.Frequency switch
            {
                Frequency.Daily => date.AddDays(rule.Interval),
                Frequency.Weekly => date.AddDays(7 * rule.Interval),
                _ => date.AddMonths(rule.Interval),
            };
        }
    }
}
