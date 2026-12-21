using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Amql.MicroModel;

// Ported from Ariadne.MicroModel (Claude-ResponsiveMicroAI.md §6.3).

/// <summary>Result of reading an artifact from the content-addressed cache.</summary>
public enum CacheEntryStatus
{
    /// <summary>Present and SHA-256 verified.</summary>
    Hit,

    /// <summary>Nothing at that content address.</summary>
    Miss,

    /// <summary>Present but the SHA-256 did not match: deleted and treated as absent.</summary>
    ChecksumMismatch,
}

/// <summary>
/// Content-addressed artifact cache on disk: <c>{root}/{modelKey}/{sha256}.bin</c> plus a small
/// per-model manifest of the active artifact. An artifact is admitted only after its SHA-256 matches;
/// a failed verification discards the bytes and keeps the previous version. Reads re-verify, so a file
/// altered after admission is deleted and reported rather than trusted.
/// </summary>
public sealed class ContentAddressedArtifactCache
{
    private readonly object _admissionGate = new();

    public ContentAddressedArtifactCache(string cacheRoot)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(cacheRoot);
        CacheRoot = Path.GetFullPath(cacheRoot);
        Directory.CreateDirectory(CacheRoot);
    }

    public string CacheRoot { get; }

    public string ArtifactPath(string modelKey, string sha256) =>
        Path.Combine(CacheRoot, SanitizeModelKey(modelKey), NormalizeSha256(sha256) + ".bin");

    public string ManifestPath(string modelKey) =>
        Path.Combine(CacheRoot, SanitizeModelKey(modelKey), "manifest.json");

    /// <summary>Reads by content address, re-verifying the digest; a mismatch deletes the file.</summary>
    public CacheEntryStatus TryRead(string modelKey, string sha256, out byte[] artifactBytes)
    {
        artifactBytes = [];
        string normalized = NormalizeSha256(sha256);
        string path = ArtifactPath(modelKey, normalized);
        if (!File.Exists(path))
        {
            return CacheEntryStatus.Miss;
        }
        artifactBytes = File.ReadAllBytes(path);
        if (ComputeSha256Hex(artifactBytes) != normalized)
        {
            try
            {
                File.Delete(path);
            }
            catch (IOException)
            {
                // best effort; the next read retries
            }
            artifactBytes = [];
            return CacheEntryStatus.ChecksumMismatch;
        }
        return CacheEntryStatus.Hit;
    }

    /// <summary>Whether an artifact is present at that address (not verified; <see cref="TryRead"/> verifies).</summary>
    public bool Contains(string modelKey, string sha256) => File.Exists(ArtifactPath(modelKey, sha256));

    /// <summary>
    /// Verifies the bytes against the expected digest <b>before</b> admission and installs them
    /// atomically. False on a mismatch: the bytes are discarded, the previous version kept.
    /// </summary>
    public bool Admit(string modelKey, string sha256, byte[] artifactBytes)
    {
        ArgumentNullException.ThrowIfNull(artifactBytes);
        if (artifactBytes.Length == 0)
        {
            throw new ArgumentException("An artifact cannot be empty.", nameof(artifactBytes));
        }
        string normalized = NormalizeSha256(sha256);
        if (ComputeSha256Hex(artifactBytes) != normalized)
        {
            return false;
        }
        string path = ArtifactPath(modelKey, normalized);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        string tmp = path + ".tmp-" + Guid.NewGuid().ToString("N");
        File.WriteAllBytes(tmp, artifactBytes);
        lock (_admissionGate)
        {
            File.Move(tmp, path, overwrite: true);
            WriteManifest(modelKey, normalized, artifactBytes.Length);
        }
        return true;
    }

    /// <summary>The per-model manifest of the active artifact, or null when absent or unreadable.</summary>
    public CacheManifest? ReadManifest(string modelKey)
    {
        string path = ManifestPath(modelKey);
        if (!File.Exists(path))
        {
            return null;
        }
        try
        {
            return JsonSerializer.Deserialize<CacheManifest>(File.ReadAllText(path));
        }
        catch (JsonException)
        {
            return null;
        }
    }

    public static string ComputeSha256Hex(ReadOnlySpan<byte> data) =>
        Convert.ToHexString(SHA256.HashData(data)).ToLowerInvariant();

    public static string ComputeSha256Hex(byte[] data) => ComputeSha256Hex((ReadOnlySpan<byte>)data);

    internal static string NormalizeSha256(string sha256)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sha256);
        try
        {
            return Convert.ToHexString(Convert.FromHexString(sha256)).ToLowerInvariant();
        }
        catch (FormatException ex)
        {
            throw new ArgumentException("Not a valid hex SHA-256 digest.", nameof(sha256), ex);
        }
    }

    /// <summary>Model keys become directory names: [A-Za-z0-9._-] kept, the rest mapped to _, dots stripped at the edges, so no key escapes the root.</summary>
    internal static string SanitizeModelKey(string modelKey)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelKey);
        var sb = new StringBuilder(modelKey.Length);
        foreach (char c in modelKey)
        {
            sb.Append(char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-' ? c : '_');
        }
        string sanitized = sb.ToString().Trim('.');
        if (sanitized.Length == 0)
        {
            throw new ArgumentException("Model key sanitises to nothing.", nameof(modelKey));
        }
        return sanitized;
    }

    private void WriteManifest(string modelKey, string sha256, long bytes)
    {
        var manifest = new CacheManifest(modelKey, sha256, bytes, DateTime.UtcNow);
        File.WriteAllText(ManifestPath(modelKey), JsonSerializer.Serialize(manifest));
    }

    /// <summary>Which content-addressed artifact is active for a model key.</summary>
    public sealed record CacheManifest(
        [property: JsonPropertyName("modelKey")] string ModelKey,
        [property: JsonPropertyName("sha256")] string Sha256,
        [property: JsonPropertyName("bytes")] long Bytes,
        [property: JsonPropertyName("admittedAtUtc")] DateTime AdmittedAtUtc);
}
