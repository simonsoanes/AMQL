using System.Security.Cryptography;
using System.Text.Json;

namespace Amql.Vindex3;

/// <summary>A file's hashes and the size and modified time it had when they were taken: they stand while it has both.</summary>
/// <param name="Blocks">The SHA-256 of each <see cref="ContainerHashes.BlockBytes"/> of it, in order.</param>
public sealed record FileHashes(long Bytes, DateTime Modified, string Sha256, IReadOnlyList<string> Blocks);

/// <summary>
/// The hashes a container keeps of its own files (<c>file-hashes.json</c> in its folder), so an update reads and hashes
/// only the files that changed. They are taken when a file is first sent or received, or the first time they are
/// wanted and missing, and are replaced with the file. A file whose size or modified time differs from its entry has
/// no hash here. The record describes the files on this disk, so it stays behind when the container is sent, backed up,
/// published or made into another (<see cref="ContainerState"/>).
/// </summary>
public sealed class ContainerHashes
{
    public const string FileName = "file-hashes.json";

    /// <summary>The block an update is compared in.</summary>
    public const int BlockBytes = 16 << 20;

    private const string Format = "amql-file-hashes-v1";

    private sealed record Stored(string? Format, int BlockBytes, Dictionary<string, FileHashes>? Files);

    private static readonly JsonSerializerOptions Json = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };

    // One read-change-write of a record at a time in this process.
    private static readonly object Writing = new();

    private readonly Dictionary<string, FileHashes> _files;

    private ContainerHashes(Dictionary<string, FileHashes> files) => _files = files;

    /// <summary>The record of the container in <paramref name="dir"/>.</summary>
    public static string PathIn(string dir) => Path.Combine(dir, FileName);

    /// <summary>Reads a record; one that is missing or cannot be read has no hashes.</summary>
    public static ContainerHashes Load(string record)
    {
        try
        {
            if (File.Exists(record) && JsonSerializer.Deserialize<Stored>(File.ReadAllBytes(record), Json) is
                    { Format: Format, BlockBytes: BlockBytes, Files: { } files })
            {
                return new ContainerHashes(new Dictionary<string, FileHashes>(
                    files.Where(f => f.Value is { Sha256.Length: 64, Blocks: not null } h && h.Blocks.Count == (h.Bytes + BlockBytes - 1) / BlockBytes),
                    StringComparer.Ordinal));
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException)
        {
            // As if there were none: the hashes are taken again.
        }
        return new ContainerHashes(new Dictionary<string, FileHashes>(StringComparer.Ordinal));
    }

    /// <summary>The stored hashes of the file at <paramref name="file"/>, known as <paramref name="relative"/> ('/'
    /// separated); null when there are none or the file has changed since.</summary>
    public FileHashes? Of(string relative, string file)
    {
        if (!_files.TryGetValue(relative, out var h))
        {
            return null;
        }
        var info = new FileInfo(file);
        return info.Exists && info.Length == h.Bytes && info.LastWriteTimeUtc == h.Modified.ToUniversalTime() ? h : null;
    }

    public void Set(string relative, FileHashes hashes) => _files[relative] = hashes;

    public bool Remove(string relative) => _files.Remove(relative);

    /// <summary>Writes the record whole, or leaves the old one.</summary>
    public void Save(string record)
    {
        string temp = record + "." + Guid.NewGuid().ToString("N")[..8] + ".tmp";
        try
        {
            File.WriteAllBytes(temp, JsonSerializer.SerializeToUtf8Bytes(new Stored(Format, BlockBytes, _files), Json));
            File.Move(temp, record, overwrite: true);
        }
        catch
        {
            try
            {
                File.Delete(temp);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
            throw;
        }
    }

    /// <summary>Changes one entry of a record (null removes it). False when the folder cannot be written: the hashes
    /// are then taken again next time.</summary>
    public static bool Store(string record, string relative, FileHashes? hashes)
    {
        lock (Writing)
        {
            var all = Load(record);
            if (hashes is null)
            {
                if (!all.Remove(relative))
                {
                    return true;
                }
            }
            else
            {
                all.Set(relative, hashes);
            }
            try
            {
                all.Save(record);
                return true;
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                return false;
            }
        }
    }

    /// <summary>The hashes of a container's file: the stored ones while they stand, else taken now and stored.</summary>
    public static async Task<FileHashes> OfFileAsync(string record, string relative, string file, CancellationToken cancel)
    {
        if (Load(record).Of(relative, file) is { } known)
        {
            return known;
        }
        var taken = await TakeAsync(file, cancel);
        Store(record, relative, taken);
        return taken;
    }

    /// <summary>Reads a file and hashes it. The modified time is the one before the read, so a file written meanwhile
    /// does not match what is returned.</summary>
    public static async Task<FileHashes> TakeAsync(string file, CancellationToken cancel)
    {
        var modified = File.GetLastWriteTimeUtc(file);
        using var hasher = new FileHasher();
        await using var stream = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 0, useAsync: true);
        var buffer = GC.AllocateUninitializedArray<byte>(4 << 20);
        int read;
        while ((read = await stream.ReadAsync(buffer, cancel)) > 0)
        {
            hasher.Append(buffer.AsSpan(0, read));
        }
        return hasher.Finish(modified);
    }
}

/// <summary>Hashes a file's bytes as they pass, in order: the whole and each block.</summary>
public sealed class FileHasher : IDisposable
{
    private readonly IncrementalHash _whole = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    private readonly IncrementalHash _block = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    private readonly List<string> _blocks = [];
    private int _inBlock;

    /// <summary>How many bytes have been hashed.</summary>
    public long Bytes { get; private set; }

    public void Append(ReadOnlySpan<byte> bytes)
    {
        _whole.AppendData(bytes);
        Bytes += bytes.Length;
        while (bytes.Length > 0)
        {
            int take = Math.Min(bytes.Length, ContainerHashes.BlockBytes - _inBlock);
            _block.AppendData(bytes[..take]);
            bytes = bytes[take..];
            _inBlock += take;
            if (_inBlock == ContainerHashes.BlockBytes)
            {
                EndBlock();
            }
        }
    }

    /// <summary>The hashes of what was appended, for a file modified at <paramref name="modified"/> (UTC).</summary>
    public FileHashes Finish(DateTime modified)
    {
        if (_inBlock > 0)
        {
            EndBlock();
        }
        return new FileHashes(Bytes, modified, Convert.ToHexStringLower(_whole.GetHashAndReset()), _blocks);
    }

    private void EndBlock()
    {
        _blocks.Add(Convert.ToHexStringLower(_block.GetHashAndReset()));
        _inBlock = 0;
    }

    public void Dispose()
    {
        _whole.Dispose();
        _block.Dispose();
    }
}
