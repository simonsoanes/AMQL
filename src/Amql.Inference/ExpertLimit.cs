using System.Globalization;

namespace Amql.Inference;

/// <summary>
/// How many of a layer's experts a token runs, in place of the count the model was trained with (docs/expert-limits.md).
/// </summary>
/// <param name="Count">The most experts a token picks in each routed layer: 0 is the model's own count,
/// <see cref="All"/> every expert. A count past the layer's experts is all of them.</param>
/// <param name="Coverage">Above 0 and below 1: a token keeps the fewest of those picks, strongest first, that hold at
/// least this share of their weight together. Otherwise it keeps them all.</param>
public sealed record ExpertLimit(int Count = 0, float Coverage = 0)
{
    /// <summary>The count that means every expert.</summary>
    public const int All = -1;

    /// <summary>What <c>--expert-count</c> and <c>--expert-coverage</c> asked for: what every sequence of an engine, and the
    /// CPU runtime, runs unless told otherwise. Null: the model's own.</summary>
    public static ExpertLimit? Requested { get; set; }

    /// <summary>Why the two values are no limit, or null when they are.</summary>
    public static string? Refusal(int count, double coverage) =>
        count < All ? "the expert count is 1 or more, -1 for every expert, or 0 for the model's own"
        : !(coverage is >= 0 and <= 1) ? "the expert coverage is a share from 0 to 1 (0 or 1 keeps every expert picked)"
        : null;

    /// <summary><paramref name="to"/> with <c>--expert-count N</c> or <c>--expert-coverage S</c> read into it; the error to
    /// print, or null.</summary>
    public static string? SetOption(string name, string? value, ref ExpertLimit? to)
    {
        var was = to ?? new ExpertLimit();
        ExpertLimit read;
        if (name == "--expert-count")
        {
            if (!int.TryParse(value, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out int count))
            {
                return "--expert-count needs a whole number of experts (-1: every expert, 0: the model's own)";
            }
            read = was with { Count = count };
        }
        else
        {
            if (!float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out float coverage))
            {
                return "--expert-coverage needs a share from 0 to 1, e.g. 0.9";
            }
            read = was with { Coverage = coverage };
        }
        if (Refusal(read.Count, read.Coverage) is { } why)
        {
            return $"{name}: {why}";
        }
        to = read;
        return null;
    }

    /// <summary>The experts a token picks of a layer's <paramref name="experts"/>, trained with <paramref name="own"/>.</summary>
    public int Picks(int own, int experts) => Count switch { All => experts, <= 0 => own, _ => Math.Min(Count, experts) };
}
