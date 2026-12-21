using System.Runtime.InteropServices;

namespace Amql.Classify;

/// <summary>
/// An output's own settings applied to the rows the rules send it, in this order: <see cref="OutputSpec.Sample"/>
/// (keep a share, by a hash of the row's key), then <see cref="OutputSpec.Limit"/> (at most so many rows, counted with
/// the held-out twin), then <see cref="OutputSpec.HeldOut"/> (a share of the kept rows to the twin, by another hash of
/// the key). The key is the held-out <c>by</c> columns, else the dedupe fields (or template), else every column, each
/// after the dedupe normalisation, so the choice depends on the row's text only: not on the order of the rows, the
/// timing, or a resume. The limit is counted from <see cref="ClassifyCounts.Outputs"/>, which the manifest commits with
/// the position, so a resumed run counts on from where its manifest left off. Not thread-safe: the router uses it.
/// </summary>
public sealed class OutputGate
{
    /// <summary>The seeds of the two hashes, so sampling and the held-out split are chosen independently.</summary>
    private const uint SampleSeed = 0x53414D50, HeldOutSeed = 0x48454C44;

    private readonly Dictionary<string, (OutputSpec Spec, DedupeText Key)> _outputs = new(StringComparer.Ordinal);
    private readonly List<(string Output, string Twin, long Limit)> _limits = new();
    private readonly bool _allLimited;

    public OutputGate(ClassifyRules rules)
    {
        var normalise = rules.Dedupe?.Normalise ?? new DedupeNormalise();
        foreach (var (name, spec) in rules.Outputs)
        {
            if (spec.Sample is null && spec.Limit is null && spec.HeldOut is null)
            {
                continue;
            }
            var key = new DedupeSpec { Normalise = normalise };
            if (spec.HeldOut is { By.Count: > 0 } held)
            {
                key.Fields = held.By.ToList();
            }
            else if (rules.Dedupe is { } d)
            {
                key.Fields = d.Fields.ToList();
                key.Template = d.Template;
            }
            _outputs[name] = (spec, new DedupeText(key));
            if (spec.Limit is { } limit)
            {
                _limits.Add((name, OutputSpec.HeldOutName(name), limit));
            }
        }
        _allLimited = rules.Outputs.Count > 0 && rules.Outputs.Values.All(o => o.Limit is not null);
    }

    /// <summary>True when some output has a sample, a limit or a held-out split.</summary>
    public bool Active => _outputs.Count > 0;

    /// <summary>
    /// The row's match after its output's settings: unchanged when the output has none (or the row goes to no output,
    /// or to <c>failed/</c>); else sent to the held-out twin, or dropped as not sampled or over the limit, with
    /// <see cref="RuleMatch.Fate"/> and <see cref="RuleMatch.Intended"/> saying so. <paramref name="counts"/> are the
    /// rows counted so far (the limit's count).
    /// </summary>
    public RuleMatch Apply(Row row, RuleMatch match, ClassifyCounts counts)
    {
        if (match.Output is not { } output || match.Stage == RuleStage.Failed || !_outputs.TryGetValue(output, out var o))
        {
            return match;
        }
        string? key = null;
        if (o.Spec.Sample is { } share && share < 1 && Fraction(key ??= o.Key.Text(row), SampleSeed) >= share)
        {
            return match with { Output = null, Fate = OutputFate.Unsampled, Intended = output };
        }
        if (o.Spec.Limit is { } limit && Taken(counts, output) >= limit)
        {
            return match with { Output = null, Fate = OutputFate.OverLimit, Intended = output };
        }
        if (o.Spec.HeldOut is { } held && Fraction(key ??= o.Key.Text(row), HeldOutSeed) < held.Share)
        {
            return match with { Output = OutputSpec.HeldOutName(output), Fate = OutputFate.HeldOut, Intended = output };
        }
        return match;
    }

    /// <summary>
    /// True when every output has a limit and has reached it: nothing more would be written to any output (rows that
    /// fail would still go to <c>failed/</c>, which feeds nothing), so the run may finish without reading the rest.
    /// </summary>
    public bool AllFull(ClassifyCounts counts)
    {
        if (!_allLimited)
        {
            return false;
        }
        foreach (var (output, _, limit) in _limits)
        {
            if (Taken(counts, output) < limit)
            {
                return false;
            }
        }
        return true;
    }

    /// <summary>Rows an output has taken: its own and its held-out twin's.</summary>
    public static long Taken(ClassifyCounts counts, string output) =>
        counts.Outputs.GetValueOrDefault(output) + counts.Outputs.GetValueOrDefault(OutputSpec.HeldOutName(output));

    /// <summary>A key's place in [0, 1) under a seed: the top 53 bits of its 128-bit hash.</summary>
    public static double Fraction(string key, uint seed) =>
        (DedupeHash.Murmur3(MemoryMarshal.AsBytes(key.AsSpan()), seed).H1 >> 11) * (1.0 / (1UL << 53));
}
