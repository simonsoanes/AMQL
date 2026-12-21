using System.Diagnostics;

namespace Amql.MicroModel.Runtimes;

/// <summary>
/// The <c>RuleTable</c> runtime (ported from Ariadne.MicroModel): an exact-signature lookup table.
/// Deterministic and auditable: the same input always gives the same output.
/// </summary>
/// <remarks>
/// Rules are keyed by an FNV-1a hash over the raw IEEE-754 bits of the feature vector. Per-feature
/// thresholds gate a rule (every feature must meet its minimum); a decision threshold (the rule's own,
/// else the descriptor's for a BinaryGate) decides whether it fires. <see cref="Predict"/> enforces
/// the input-dimension interlock; <see cref="SchemaHashMatches"/> is the schema interlock.
/// </remarks>
public sealed class RuleTable : IMicroModelVector
{
    /// <summary>One rule.</summary>
    /// <param name="Score">The score a hit returns.</param>
    /// <param name="Scores">Scores kind: the output vector.</param>
    /// <param name="DecisionThreshold">Overrides the descriptor's threshold.</param>
    /// <param name="Thresholds">Optional per-feature minimums.</param>
    public readonly record struct RuleEntry(float Score, float[]? Scores, double? DecisionThreshold, float[]? Thresholds);

    private readonly Dictionary<string, RuleEntry> _rules;

    /// <summary>A table from feature signatures (hashed here, so lookups are O(1)). Later duplicates win.</summary>
    public RuleTable(MicroModelDescriptor descriptor, params (float[] Features, RuleEntry Entry)[] signatureRules)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        ArgumentNullException.ThrowIfNull(signatureRules);
        if (signatureRules.Length == 0)
        {
            throw new ArgumentException("At least one rule required.", nameof(signatureRules));
        }
        if (descriptor.Runtime != MicroModelRuntime.RuleTable)
        {
            throw new ArgumentException($"Descriptor runtime must be RuleTable, got {descriptor.Runtime}.", nameof(descriptor));
        }
        if (descriptor.ArtifactUri is not null)
        {
            throw new ArgumentException("RuleTable expects ArtifactUri to be null: the rules live in the table.", nameof(descriptor));
        }
        Descriptor = descriptor;
        _rules = new Dictionary<string, RuleEntry>(signatureRules.Length, StringComparer.Ordinal);
        foreach (var (features, entry) in signatureRules)
        {
            ArgumentNullException.ThrowIfNull(features);
            if (features.Length != descriptor.InputDimension)
            {
                throw new ArgumentException(
                    $"Rule signature has {features.Length} dimensions; descriptor declares {descriptor.InputDimension}.", nameof(signatureRules));
            }
            _rules[SignatureHash(features)] = entry;
        }
    }

    /// <summary>A table from precomputed hash keys (as <see cref="SignatureHash"/> gives them).</summary>
    public RuleTable(MicroModelDescriptor descriptor, params (string HashKey, RuleEntry Entry)[] hashRules)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        ArgumentNullException.ThrowIfNull(hashRules);
        if (descriptor.Runtime != MicroModelRuntime.RuleTable)
        {
            throw new ArgumentException($"Descriptor runtime must be RuleTable, got {descriptor.Runtime}.", nameof(descriptor));
        }
        Descriptor = descriptor;
        _rules = new Dictionary<string, RuleEntry>(hashRules.Length, StringComparer.Ordinal);
        foreach (var (key, entry) in hashRules)
        {
            _rules[key] = entry;
        }
    }

    public MicroModelDescriptor Descriptor { get; }

    /// <summary>The rules by signature hash (for writing an artifact).</summary>
    public IReadOnlyDictionary<string, RuleEntry> Rules => _rules;

    /// <summary>The schema interlock: ordinal equality of the caller's hash and the descriptor's.</summary>
    public bool SchemaHashMatches(string callerFeatureSchemaHash) =>
        string.Equals(Descriptor.FeatureSchemaHash, callerFeatureSchemaHash, StringComparison.Ordinal);

    /// <summary>Looks the signature up. No I/O, no allocation beyond the result.</summary>
    /// <exception cref="ArgumentException">Wrong feature count.</exception>
    public MicroModelPrediction Predict(ReadOnlySpan<float> features)
    {
        long start = Stopwatch.GetTimestamp();
        if (features.Length != Descriptor.InputDimension)
        {
            throw new ArgumentException($"Expected {Descriptor.InputDimension} features, got {features.Length}.", nameof(features));
        }
        if (_rules.TryGetValue(SignatureHash(features), out var entry))
        {
            bool thresholdOk = true;
            if (entry.Thresholds is { Length: > 0 })
            {
                int gateLen = Math.Min(features.Length, entry.Thresholds.Length);
                for (int i = 0; i < gateLen; i++)
                {
                    if (features[i] < entry.Thresholds[i])
                    {
                        thresholdOk = false;
                        break;
                    }
                }
            }
            double? threshold = entry.DecisionThreshold
                ?? (Descriptor.OutputKind == MicroModelOutputKind.BinaryGate ? Descriptor.DecisionThreshold : null);
            bool fired = thresholdOk && threshold.HasValue && entry.Score >= threshold.Value;
            return new MicroModelPrediction(
                Score: thresholdOk ? entry.Score : 0f,
                Scores: thresholdOk ? entry.Scores : null,
                Fired: fired,
                Confidence: thresholdOk ? 1f : 0f,
                ElapsedTicks: Stopwatch.GetTimestamp() - start);
        }
        return new MicroModelPrediction(0f, null, false, 0f, Stopwatch.GetTimestamp() - start);
    }

    /// <summary>The output vector: the rule's scores (or its score in slot 0), zeros on a miss or a failed gate.</summary>
    public void PredictInto(ReadOnlySpan<float> features, Span<float> outputs)
    {
        var p = Predict(features);
        outputs.Clear();
        if (p.Scores is { } scores)
        {
            scores.AsSpan(0, Math.Min(scores.Length, outputs.Length)).CopyTo(outputs);
        }
        else if (outputs.Length > 0)
        {
            outputs[0] = p.Score;
        }
    }

    /// <summary>FNV-1a (32-bit) over the raw IEEE-754 bits of a feature vector, as 8 lower-case hex digits.</summary>
    public static string SignatureHash(ReadOnlySpan<float> span)
    {
        const uint FnvPrime = 0x0100_0193;
        uint hash = 2166136261u;
        for (int i = 0; i < span.Length; i++)
        {
            hash ^= (uint)BitConverter.SingleToInt32Bits(span[i]);
            hash *= FnvPrime;
        }
        return hash.ToString("x8");
    }
}
