namespace Scheduling;

public static class Intervals
{
    /// <summary>Merges overlapping intervals.</summary>
    public static List<Interval> Merge(IEnumerable<Interval> intervals)
    {
        var result = new List<Interval>();
        foreach (var i in intervals.Where(i => !i.IsEmpty).OrderBy(i => i.Start).ThenBy(i => i.End))
        {
            if (result.Count > 0 && i.Start <= result[^1].End)
            {
                result[^1] = new Interval(result[^1].Start, Math.Max(result[^1].End, i.End));
            }
            else
            {
                result.Add(i);
            }
        }
        return result;
    }
}
