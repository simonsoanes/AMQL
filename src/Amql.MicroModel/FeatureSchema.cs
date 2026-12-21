using System.Security.Cryptography;
using System.Text;

namespace Amql.MicroModel;

// Ported from Ariadne.MicroModel (Claude-ResponsiveMicroAI.md §3.4).

/// <summary>
/// The ordered, named inputs of a micromodel. Order is part of the contract: callers never pad,
/// truncate or reorder; the <see cref="FeatureSchemaHash"/> they compute must equal the model's or
/// the model refuses to predict (<see cref="UnavailableReason.SchemaMismatch"/>).
/// </summary>
public sealed class FeatureSchema
{
    public FeatureSchema(string schemaId, params string[] featureNames)
        : this(schemaId, featureNames.Length, featureNames)
    {
    }

    public FeatureSchema(string schemaId, int inputDimension, IReadOnlyList<string> featureNames)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(schemaId);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputDimension);
        ArgumentNullException.ThrowIfNull(featureNames);
        if (featureNames.Count != inputDimension)
        {
            throw new ArgumentException($"FeatureNames.Count ({featureNames.Count}) must equal InputDimension ({inputDimension}).", nameof(featureNames));
        }
        for (int i = 0; i < featureNames.Count; i++)
        {
            if (string.IsNullOrWhiteSpace(featureNames[i]))
            {
                throw new ArgumentException($"Feature name at index {i} is null or blank.", nameof(featureNames));
            }
        }
        SchemaId = schemaId;
        InputDimension = inputDimension;
        FeatureNames = featureNames.ToArray();
    }

    public string SchemaId { get; }
    public int InputDimension { get; }
    public IReadOnlyList<string> FeatureNames { get; }

    /// <summary>This schema's fingerprint.</summary>
    public string Hash => FeatureSchemaHash.Compute(this);
}

/// <summary>
/// Deterministic, order-sensitive fingerprint of a <see cref="FeatureSchema"/>: the first 8 bytes of
/// SHA-256 over <c>id␟dimension␟name␟name␟…</c> (␟ = U+001F), as lower-case hex. Any drift between
/// a caller and a model — a renamed feature, a reorder, a new schema id — changes it.
/// </summary>
public static class FeatureSchemaHash
{
    /// <summary>Fingerprint length in hex characters (64 bits).</summary>
    public const int HexLength = 16;

    private const char FieldSeparator = '\u001f';

    public static string Compute(FeatureSchema schema)
    {
        ArgumentNullException.ThrowIfNull(schema);
        var sb = new StringBuilder();
        sb.Append(schema.SchemaId).Append(FieldSeparator);
        sb.Append(schema.InputDimension).Append(FieldSeparator);
        foreach (var name in schema.FeatureNames)
        {
            sb.Append(name).Append(FieldSeparator);
        }
        var hash = SHA256.HashData(Encoding.UTF8.GetBytes(sb.ToString()));
        return Convert.ToHexString(hash.AsSpan(0, HexLength / 2)).ToLowerInvariant();
    }

    /// <summary>The interlock: ordinal equality (a case variant is a mismatch, never coerced).</summary>
    public static bool Matches(string modelHash, string? callerHash) =>
        callerHash is not null && string.Equals(modelHash, callerHash, StringComparison.Ordinal);
}
