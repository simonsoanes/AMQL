using System.Collections.Concurrent;

namespace Amql.MicroModel;

// Ported from Ariadne.MicroModel (Claude-ResponsiveMicroAI.md §5, §6.3, §6.4).

/// <summary>A source of micromodels by key.</summary>
public interface IMicroModelProvider
{
    /// <summary>A handle for the model (and version, when not -1): resolved, or Unavailable with a reason. Null only for a blank key.</summary>
    MicroModelHandle? TryGet(string modelKey, int version = -1);

    /// <summary>Drops the materialised handle and resolves the registered version again.</summary>
    bool EnsureLatest(string modelKey);
}

/// <summary>
/// Rebuilds a model from its descriptor and artifact bytes (null for a model with no artifact).
/// Throws on any parse or load failure; the provider reports that as <see cref="UnavailableReason.LoaderError"/>.
/// </summary>
public interface IMicroModelMaterializer
{
    IMicroModel Materialize(MicroModelDescriptor descriptor, byte[]? artifactBytes);
}

/// <summary>
/// The library-side model source: registers descriptors as manifests arrive, resolves them against the
/// content-addressed cache, materialises models and hands out immutable handles. It never falls back
/// across the latency boundary: a model that cannot be resolved locally is Unavailable, full stop.
/// </summary>
public sealed class MicroModelProvider : IMicroModelProvider
{
    private readonly ContentAddressedArtifactCache _cache;
    private readonly IMicroModelMaterializer _materializer;
    private readonly Func<DateTime> _utcNow;
    private readonly ConcurrentDictionary<string, MicroModelDescriptor> _catalog = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, MicroModelHandle> _active = new(StringComparer.Ordinal);
    private long _lastManifestContactTicks;

    public MicroModelProvider(ContentAddressedArtifactCache cache, IMicroModelMaterializer materializer, Func<DateTime>? utcNow = null)
    {
        _cache = cache ?? throw new ArgumentNullException(nameof(cache));
        _materializer = materializer ?? throw new ArgumentNullException(nameof(materializer));
        _utcNow = utcNow ?? (() => DateTime.UtcNow);
        _lastManifestContactTicks = _utcNow().Ticks;
    }

    /// <summary>UTC of the last successful manifest contact; drives the staleness bound.</summary>
    public DateTime LastManifestContactUtc => new(Interlocked.Read(ref _lastManifestContactTicks), DateTimeKind.Utc);

    /// <summary>The registered descriptors.</summary>
    public IReadOnlyCollection<MicroModelDescriptor> Registered => _catalog.Values.ToArray();

    /// <summary>
    /// Registers (or replaces) a descriptor. A manifest contact resets the staleness clock and drops the
    /// cached handle, so the next acquire picks up the new version (an atomic swap, never a mutation).
    /// </summary>
    public void Register(MicroModelDescriptor descriptor)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        _catalog[descriptor.ModelKey] = descriptor;
        _active.TryRemove(descriptor.ModelKey, out _);
        TouchManifest();
    }

    /// <summary>A successful manifest contact with nothing changed: resets the staleness clock only.</summary>
    public void TouchManifest() => Interlocked.Exchange(ref _lastManifestContactTicks, _utcNow().Ticks);

    public MicroModelHandle? TryGet(string modelKey, int version = -1)
    {
        if (string.IsNullOrWhiteSpace(modelKey))
        {
            return null;
        }
        if (!_catalog.TryGetValue(modelKey, out var descriptor))
        {
            return MicroModelHandle.Unavailable(UnavailableReason.ArtifactNotFound);
        }
        if (version >= 0 && descriptor.Version != version)
        {
            return MicroModelHandle.Unavailable(UnavailableReason.ArtifactNotFound);
        }
        if (IsStale(descriptor))
        {
            return MicroModelHandle.Unavailable(UnavailableReason.Stale);
        }
        if (_active.TryGetValue(modelKey, out var active) && active.IsResolved && active.Model!.Descriptor.Version == descriptor.Version)
        {
            return active;
        }

        byte[]? artifactBytes = null;
        if (!string.IsNullOrEmpty(descriptor.ArtifactSha256))
        {
            switch (_cache.TryRead(descriptor.ModelKey, descriptor.ArtifactSha256, out artifactBytes))
            {
                case CacheEntryStatus.Miss:
                    return MicroModelHandle.Unavailable(UnavailableReason.ArtifactNotFound);
                case CacheEntryStatus.ChecksumMismatch:
                    return MicroModelHandle.Unavailable(UnavailableReason.ArtifactChecksumFail);
            }
        }

        IMicroModel model;
        try
        {
            model = _materializer.Materialize(descriptor, artifactBytes);
        }
        catch
        {
            return MicroModelHandle.Unavailable(UnavailableReason.LoaderError);
        }
        var handle = MicroModelHandle.Available(model);
        _active[modelKey] = handle;
        return handle;
    }

    /// <summary>
    /// Like <see cref="TryGet"/>, and also applies the schema interlock: a caller whose schema hash
    /// differs gets <see cref="UnavailableReason.SchemaMismatch"/> (never an adapted model).
    /// </summary>
    public MicroModelHandle Acquire(string modelKey, string callerSchemaHash, int version = -1)
    {
        if (_catalog.TryGetValue(modelKey, out var d) && !FeatureSchemaHash.Matches(d.FeatureSchemaHash, callerSchemaHash))
        {
            return MicroModelHandle.Unavailable(UnavailableReason.SchemaMismatch);
        }
        return TryGet(modelKey, version) ?? MicroModelHandle.Unavailable(UnavailableReason.ArtifactNotFound);
    }

    public bool EnsureLatest(string modelKey)
    {
        if (string.IsNullOrWhiteSpace(modelKey) || !_catalog.TryGetValue(modelKey, out var descriptor))
        {
            return false;
        }
        _active.TryRemove(modelKey, out _);
        return TryGet(modelKey, descriptor.Version) is { IsResolved: true };
    }

    private bool IsStale(MicroModelDescriptor descriptor)
    {
        if (descriptor.MaxStalenessHours <= 0)
        {
            return false;
        }
        return (_utcNow() - LastManifestContactUtc).TotalHours > descriptor.MaxStalenessHours;
    }
}
