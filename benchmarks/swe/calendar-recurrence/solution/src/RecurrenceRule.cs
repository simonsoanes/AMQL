namespace Planner;

public enum Frequency { Daily, Weekly, Monthly }

/// <summary>
/// How an event repeats: every Interval days, weeks or months, at most Count times, until Until (inclusive).
/// A weekly rule with Days happens on each of those days of every Interval-th week (weeks start on Monday).
/// Dates in Except are skipped and do not count.
/// </summary>
public sealed record RecurrenceRule(Frequency Frequency, int Interval = 1, int? Count = null, DateOnly? Until = null,
    IReadOnlyCollection<DayOfWeek>? Days = null, IReadOnlyCollection<DateOnly>? Except = null);
