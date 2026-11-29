namespace Scheduling;

/// <summary>A half-open interval [Start, End).</summary>
public readonly record struct Interval(int Start, int End)
{
    public bool IsEmpty => End <= Start;

    public override string ToString() => $"[{Start},{End})";
}
