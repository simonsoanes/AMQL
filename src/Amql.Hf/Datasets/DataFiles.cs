using System.IO.Compression;
using System.Text;

namespace Amql.Hf.Datasets;

/// <summary>
/// Inputs that are local files or files of a Hugging Face dataset, handled alike. An input naming a dataset expands
/// (<see cref="Expand"/>) to its files pinned to a commit (<c>hf://datasets/owner/name@sha/path</c>); every other
/// input is a local path and passes through. A pinned file opens as a seekable stream over range requests, so readers
/// written for files (seeking to resume, peeking at the first bytes) work on it unchanged and nothing is downloaded.
/// </summary>
public static class DataFiles
{
    /// <summary>Whether the input is (or names files of) a Hugging Face dataset.</summary>
    public static bool IsRemote(string? input) => HfDatasets.IsDataset(input);

    /// <summary>The files the inputs name, in order: local paths as given, datasets as their pinned files.
    /// <paramref name="note"/> hears what is worth saying about a dataset (its files and size, a Parquet export).</summary>
    public static List<string> Expand(IEnumerable<string> inputs, Action<string>? note = null, CancellationToken cancel = default)
    {
        var list = new List<string>();
        foreach (var raw in inputs)
        {
            string input = raw.Trim();
            if (input.Length == 0)
            {
                continue;
            }
            if (!IsRemote(input))
            {
                list.Add(input);
                continue;
            }
            var r = HfDatasets.Resolve(input, cancel);
            if (note is not null && !(r.Files.Count == 1 && r.Ref.IsPinned))
            {
                string what = r.Config is null ? "" : $" (config {r.Config}, {string.Join(", ", r.Splits)})";
                note($"{input}{what}: {r.Files.Count} file(s), {HfDownloader.FormatBytes(r.Bytes)} read from the Hub as they are used");
                foreach (var n in r.Notes)
                {
                    note($"{input}: {n}");
                }
            }
            list.AddRange(r.Files.Select(f => f.Id));
        }
        return list;
    }

    /// <summary>The input as recorded: a dataset's name as it is, a local path made absolute.</summary>
    public static string Full(string input) => IsRemote(input) ? input.Trim() : Path.GetFullPath(input);

    /// <summary>A local file that exists, or a dataset (whose files are checked when they are read).</summary>
    public static bool Exists(string input) => IsRemote(input) || File.Exists(input);

    /// <summary>The file's name: the last part of its path.</summary>
    public static string Name(string input)
    {
        string s = input.Trim();
        if (IsRemote(s))
        {
            s = s.Split('?')[0].TrimEnd('/');
            return s[(s.LastIndexOf('/') + 1)..];
        }
        return Path.GetFileName(s);
    }

    /// <summary>A short stem for naming a run after the input: a dataset's name, or the file's name without its extension.</summary>
    public static string Stem(string input)
    {
        if (HfDatasetRef.TryParse(input) is { } r && (r.Path is null || HfDatasets.HasGlob(r.Path)))
        {
            return r.Repo[(r.Repo.IndexOf('/') + 1)..] + (r.Split is { } split ? "-" + split : "");
        }
        string name = Name(input);
        if (name.EndsWith(".gz", StringComparison.OrdinalIgnoreCase))
        {
            name = name[..^3];
        }
        return Path.GetFileNameWithoutExtension(name);
    }

    /// <summary>How a data list shows the input: a dataset as <c>hf: owner/name…</c> (without its scheme), a local file by
    /// its name.</summary>
    public static string Display(string input) =>
        IsRemote(input) && input.Trim().StartsWith(HfDatasetRef.Scheme, StringComparison.OrdinalIgnoreCase)
            ? "hf: " + input.Trim()[HfDatasetRef.Scheme.Length..]
            : IsRemote(input) ? "hf: " + input.Trim() : Path.GetFileName(input);

    /// <summary>The pinned dataset file an input names, or null for a local path (or a dataset that is not one file).</summary>
    public static HfDataFile? PinnedFile(string input)
    {
        var r = HfDatasetRef.TryParse(input);
        if (r is null || !r.IsPinned || r.Path is null || HfDatasets.HasGlob(r.Path) || r.Config is not null || r.Split is not null)
        {
            return null;
        }
        return HfDatasets.Resolve(input).Files[0];
    }

    /// <summary>The file one input stands for: a local path, or a dataset's file (the first, when it names several).</summary>
    public static string Single(string input) =>
        IsRemote(input) && PinnedFile(input) is null ? HfDatasets.Resolve(input).Files.FirstOrDefault()?.Id
            ?? throw new HfDatasetException($"{input} names no file") : input;

    /// <summary>The file's size in bytes.</summary>
    public static long Length(string file)
    {
        if (IsRemote(file))
        {
            return HfDatasets.SizeOf(PinnedFile(Single(file))!);
        }
        return new FileInfo(file).Length;
    }

    /// <summary>The file's last write time (UTC); a dataset's file is fixed by its commit, so the epoch.</summary>
    public static DateTime Modified(string file) => IsRemote(file) ? DateTime.UnixEpoch : new FileInfo(file).LastWriteTimeUtc;

    /// <summary>Opens the file to read: a <see cref="FileStream"/>, or a <see cref="HttpRangeStream"/> for a dataset's file.</summary>
    public static Stream OpenRead(string file, int bufferSize = 1 << 16, FileOptions options = FileOptions.SequentialScan)
    {
        if (IsRemote(file))
        {
            var f = PinnedFile(Single(file))!;
            return new HttpRangeStream(f, HfDatasets.SizeOf(f));
        }
        return new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete, bufferSize, options);
    }

    /// <summary>Opens the file to read its text: decompressed when it is gzip (by its first bytes).</summary>
    public static Stream OpenText(string file)
    {
        var stream = OpenRead(file);
        try
        {
            int b0 = stream.ReadByte(), b1 = stream.ReadByte();
            stream.Position = 0;
            return b0 == 0x1f && b1 == 0x8b ? new GZipStream(stream, CompressionMode.Decompress) : stream;
        }
        catch
        {
            stream.Dispose();
            throw;
        }
    }

    /// <summary>The file's lines (UTF-8, gzip read through), streamed.</summary>
    public static IEnumerable<string> ReadLines(string file)
    {
        if (!IsRemote(file) && !file.EndsWith(".gz", StringComparison.OrdinalIgnoreCase))
        {
            foreach (var line in File.ReadLines(file))
            {
                yield return line;
            }
            yield break;
        }
        using var reader = new StreamReader(OpenText(file), Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
        while (reader.ReadLine() is { } line)
        {
            yield return line;
        }
    }

    /// <summary>The whole file as text.</summary>
    public static string ReadAllText(string file)
    {
        if (!IsRemote(file) && !file.EndsWith(".gz", StringComparison.OrdinalIgnoreCase))
        {
            return File.ReadAllText(file);
        }
        using var reader = new StreamReader(OpenText(file), Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
        return reader.ReadToEnd();
    }

    /// <summary>Whether the file is Parquet: by its extension, or for a local file by its first four bytes.</summary>
    public static bool IsParquet(string file)
    {
        string name = Name(file);
        if (name.EndsWith(".parquet", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }
        if (IsRemote(file) || !File.Exists(file))
        {
            return false;
        }
        using var f = File.OpenRead(file);
        Span<byte> head = stackalloc byte[4];
        return f.Read(head) == 4 && head.SequenceEqual("PAR1"u8);
    }

    /// <summary>Whether the file holds one JSON record per line or row: JSONL (<c>.jsonl</c>, <c>.ndjson</c>,
    /// <c>.json</c>, gzipped or not) or Parquet. Anything else is read as text.</summary>
    public static bool IsRecords(string file)
    {
        string name = Name(file);
        if (name.EndsWith(".gz", StringComparison.OrdinalIgnoreCase))
        {
            name = name[..^3];
        }
        return name.EndsWith(".jsonl", StringComparison.OrdinalIgnoreCase) || name.EndsWith(".ndjson", StringComparison.OrdinalIgnoreCase) ||
               name.EndsWith(".json", StringComparison.OrdinalIgnoreCase) || IsParquet(file);
    }

    /// <summary>The file's records as JSON text, one per item, streamed: a JSONL file's lines (blank ones included,
    /// so numbering matches the file), or each row of a Parquet file as a JSON object.</summary>
    public static IEnumerable<string> Records(string file)
    {
        if (!IsParquet(file))
        {
            foreach (var line in ReadLines(file))
            {
                yield return line;
            }
            yield break;
        }
        using var stream = OpenRead(file, 1 << 16, FileOptions.RandomAccess);
        using var parquet = Parquet.ParquetReader.Open(stream, Name(file));
        foreach (var (json, _) in parquet.Records())
        {
            yield return Encoding.UTF8.GetString(json.Span);
        }
    }

    /// <summary>A short hash of the files' content, for noticing that training data changed. A dataset's file is
    /// pinned to a commit, so its id and size stand for its bytes and nothing is downloaded to hash it.</summary>
    public static string Hash(IEnumerable<string?> files)
    {
        using var sha = System.Security.Cryptography.IncrementalHash.CreateHash(System.Security.Cryptography.HashAlgorithmName.SHA256);
        foreach (var f in files)
        {
            if (f is null)
            {
                continue;
            }
            if (IsRemote(f))
            {
                sha.AppendData(Encoding.UTF8.GetBytes($"{Full(f)}\n{Length(f)}\n"));
                continue;
            }
            using var stream = File.OpenRead(f);
            var buffer = new byte[1 << 20];
            int n;
            while ((n = stream.Read(buffer)) > 0)
            {
                sha.AppendData(buffer, 0, n);
            }
        }
        return Convert.ToHexString(sha.GetHashAndReset())[..16].ToLowerInvariant();
    }
}
