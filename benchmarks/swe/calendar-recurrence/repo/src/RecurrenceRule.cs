namespace Planner;

public enum Frequency { Daily, Weekly, Monthly }

/// <summary>How an event repeats: every Interval days, weeks or months, at most Count times, until Until (inclusive).</summary>
public sealed record RecurrenceRule(Frequency Frequency, int Interval = 1, int? Count = null, DateOnly? Until = null);
