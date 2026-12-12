using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;

namespace Amql.Inference;

/// <summary>
/// An adapter folder's identity: SHA-256 (lowercase hex) over its files as loaded, sorted by relative path
/// (ordinal, <c>/</c> separators), each contributing its UTF-8 path, a 0 byte, its length as 8-byte little
/// endian, then its bytes. The root <c>revision.json</c> is left out: it is metadata a client keeps beside
/// the adapter, not what the model runs. Null when the folder is not there. A client can reproduce the hash
/// from this framing (docs/server.md, "Adapters at run time").
/// </summary>
public static class AdapterFiles
{
    /// <summary>The file a client keeps beside an adapter to name its revision; left out of the hash.</summary>
    public const string RevisionFile = "revision.json";

    public static string? Sha256Of(string dir)
    {
        if (!Directory.Exists(dir))
        {
            return null;
        }
        string root = Path.GetFullPath(dir);
        var files = Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories)
            .Select(f => (Rel: Path.GetRelativePath(root, f).Replace('\\', '/'), Full: f))
            .Where(f => f.Rel != RevisionFile)
            .OrderBy(f => f.Rel, StringComparer.Ordinal)
            .ToList();
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (var (rel, full) in files)
        {
            sha.AppendData(Encoding.UTF8.GetBytes(rel));
            sha.AppendData(new byte[] { 0 });
            byte[] data = File.ReadAllBytes(full);
            byte[] len = new byte[8];
            BinaryPrimitives.WriteInt64LittleEndian(len, data.LongLength);
            sha.AppendData(len);
            sha.AppendData(data);
        }
        return Convert.ToHexStringLower(sha.GetHashAndReset());
    }
}
