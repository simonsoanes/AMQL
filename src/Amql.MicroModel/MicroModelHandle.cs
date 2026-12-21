namespace Amql.MicroModel;

/// <summary>
/// A resolved micromodel or the reason there is none (ported from Ariadne.MicroModel).
/// </summary>
/// <remarks>
/// Illegal states are unrepresentable: a handle is either <see cref="Available"/> with a non-null
/// model, or <see cref="Unavailable"/> with a specific, non-None reason. A host must treat
/// Unavailable as "no model", never as "the model said no" (§3.2), and the reason is surfaced so the
/// failure can be debugged later.
/// </remarks>
public sealed class MicroModelHandle
{
    private MicroModelHandle(IMicroModel? model, UnavailableReason reason)
    {
        Model = model;
        Reason = reason;
        CreatedAtUtc = DateTime.UtcNow;
    }

    /// <summary>The resolved model, or null when unavailable.</summary>
    public IMicroModel? Model { get; }

    /// <summary>Why the model is unavailable; <see cref="UnavailableReason.None"/> only on an available handle.</summary>
    public UnavailableReason Reason { get; }

    /// <summary>When this handle was made (UTC).</summary>
    public DateTime CreatedAtUtc { get; }

    /// <summary>Whether this handle holds a usable model.</summary>
    public bool IsResolved => Model is not null;

    /// <summary>A resolved handle.</summary>
    public static MicroModelHandle Available(IMicroModel model)
    {
        ArgumentNullException.ThrowIfNull(model);
        return new MicroModelHandle(model, UnavailableReason.None);
    }

    /// <summary>An unavailable handle, which must say why.</summary>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="reason"/> is None.</exception>
    public static MicroModelHandle Unavailable(UnavailableReason reason)
    {
        if (reason == UnavailableReason.None)
        {
            throw new ArgumentOutOfRangeException(nameof(reason),
                "An unavailable handle must say why; None means 'not unavailable'.");
        }
        return new MicroModelHandle(null, reason);
    }
}

/// <summary>Why a micromodel could not be resolved. The numeric values are on the wire (docs/micromodels.md).</summary>
public enum UnavailableReason
{
    /// <summary>Not unavailable: reserved for <see cref="MicroModelHandle.Available"/>.</summary>
    None = 0,

    /// <summary>The caller's feature-schema hash differs from the model's (§3.4): never padded, truncated or reordered.</summary>
    SchemaMismatch = 1,

    /// <summary>No such model, version or cached artifact.</summary>
    ArtifactNotFound = 2,

    /// <summary>The artifact's SHA-256 did not match its content address.</summary>
    ArtifactChecksumFail = 3,

    /// <summary>The runtime the descriptor needs is not present here.</summary>
    RuntimeUnavailable = 4,

    /// <summary>The artifact could not be read.</summary>
    LoaderError = 5,

    /// <summary>The latency rules demanded local placement and no local model is usable: never a server fallback (§5.2).</summary>
    PlacementImpossible = 6,

    /// <summary>§6.4: the local copy is older than its staleness bound with no manifest contact.</summary>
    Stale = 7,
}
