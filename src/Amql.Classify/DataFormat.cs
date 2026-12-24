using System.Globalization;
using System.IO.Compression;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf.Datasets;

namespace Amql.Classify;

/// <summary>A column as detection saw it: its name, a guessed kind (<c>text</c>, <c>number</c>, <c>boolean</c> or
/// <c>empty</c>) and the share of sampled rows in which it has a value (0 to 1).</summary>
public sealed record DetectedColumn(string Name, string Kind, double FillRate);

/// <summary>What <see cref="DataFormat.Detect"/> found in the start of a file.</summary>
public sealed class DetectedData
{
    public required string Path { get; init; }

    /// <summary><c>csv</c>, <c>tsv</c>, <c>jsonl</c>, <c>json</c> or <c>parquet</c>.</summary>
    public required string Format { get; init; }

    /// <summary>The delimiter of delimited text; null for JSON.</summary>
    public char? Delimiter { get; init; }

    /// <summary>Whether the first line of delimited text is a header (false for JSON).</summary>
    public bool Header { get; init; }

    /// <summary>For a JSON document whose records are not the top-level array: the path of their array.</summary>
    public string? RecordPath { get; init; }

    public bool Compressed { get; init; }

    /// <summary>The file's size in bytes.</summary>
    public long FileBytes { get; init; }

    /// <summary>True when detection read less than the whole file (it reads the first megabyte at most; of a Parquet
    /// file, the first rows).</summary>
    public bool Truncated { get; init; }

    public required IReadOnlyList<DetectedColumn> Columns { get; init; }

    /// <summary>The first rows (up to the number asked for).</summary>
    public required IReadOnlyList<Row> Sample { get; init; }

    /// <summary>The options that read the file as detected.</summary>
    public InputOptions Options => new()
    {
        Format = Format,
        Delimiter = Delimiter,
        Header = Format is "csv" or "tsv" ? Header : null,
        RecordPath = RecordPath,
    };

    /// <summary>The detection as JSON: what <c>amql-cli classify detect --json</c> prints.</summary>
    public JsonObject ToJson() => new()
    {
        ["path"] = Path,
        ["format"] = Format,
        ["delimiter"] = Delimiter is { } d ? d.ToString() : null,
        ["header"] = Header,
        ["recordPath"] = RecordPath,
        ["compressed"] = Compressed,
        ["fileBytes"] = FileBytes,
        ["truncated"] = Truncated,
        ["columns"] = new JsonArray(Columns.Select(c => (JsonNode?)new JsonObject
        {
            ["name"] = c.Name,
            ["kind"] = c.Kind,
            ["fillRate"] = Math.Round(c.FillRate, 4),
        }).ToArray()),
        ["sample"] = new JsonArray(Sample.Select(r =>
        {
            var o = new JsonObject();
            foreach (var (k, v) in r.Pairs())
            {
                o[k] = v;
            }
            return (JsonNode?)o;
        }).ToArray()),
    };
}

/// <summary>Detects how a file of plain data is laid out.</summary>
public static class DataFormat
{
    /// <summary>The most of a file detection reads: one megabyte (of the decompressed bytes for a .gz file).</summary>
    public const int DetectBytes = 1 << 20;

    private static readonly char[] Candidates = [',', '\t', ';', '|'];

    /// <summary>
    /// Reads the first megabyte at most and says what the file is. JSON when the first character is <c>[</c>, or
    /// <c>{</c> followed by a document that does not end on its first line; JSON lines when the first line is a
    /// whole JSON value and so is the next; otherwise delimited text, with the delimiter (comma, tab, semicolon,
    /// pipe) that gives the most lines the same number of fields, then the most fields. The first line is a header
    /// when its cells are all non-empty, non-numeric, distinct and short, and the later rows are not like that
    /// (a numeric column, cells much longer than the header's, or fewer than half of the rows that look like names).
    /// Parquet when the file starts with <c>PAR1</c> (or is named .parquet): its first rows, read through its footer.
    /// <paramref name="overrides"/> pins what the user set (format, delimiter, header, record path).
    /// <paramref name="path"/> is a local file or one of a Hugging Face dataset (the first, for a dataset that has several).
    /// </summary>
    public static DetectedData Detect(string path, int sampleRows = 50, InputOptions? overrides = null)
    {
        overrides ??= InputOptions.Auto;
        sampleRows = Math.Max(1, sampleRows);
        path = DataFiles.Single(path);
        long fileBytes = DataFiles.Length(path);
        byte[] head;
        bool compressed;
        bool truncated;
        string forced = RowReader.Normalise(overrides.Format);
        using (var file = DataFiles.OpenRead(path, 1 << 16, FileOptions.None))
        {
            if (forced == "parquet" || (forced == "auto" && LooksLikeParquet(path, file)))
            {
                return DetectParquet(path, file, sampleRows, fileBytes);
            }
            compressed = RowReader.IsGzip(file);
            using Stream stream = compressed ? new GZipStream(file, CompressionMode.Decompress, leaveOpen: true) : file;
            head = new byte[DetectBytes];
            int read = 0;
            while (read < head.Length)
            {
                int n = stream.Read(head, read, head.Length - read);
                if (n <= 0)
                {
                    break;
                }
                read += n;
            }
            truncated = read == head.Length && stream.ReadByte() >= 0;
            Array.Resize(ref head, read);
        }

        string format = RowReader.Normalise(overrides.Format);
        if (format == "auto")
        {
            format = Sniff(path, head);
        }
        return format switch
        {
            "json" or "jsonl" => DetectJson(path, head, format, overrides.RecordPath, sampleRows, compressed, fileBytes, truncated),
            "csv" or "tsv" => DetectDelimited(path, head, format, overrides, sampleRows, compressed, fileBytes, truncated),
            _ => throw new FormatException($"'{overrides.Format}' is not a format this reads: auto, csv, tsv, jsonl, json or parquet"),
        };
    }

    /// <summary>A Parquet file by its name, or by its first four bytes.</summary>
    private static bool LooksLikeParquet(string path, Stream file)
    {
        if (Extension(path).Equals(".parquet", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }
        Span<byte> magic = stackalloc byte[4];
        int n = file.Read(magic);
        file.Position = 0;
        return n == 4 && magic.SequenceEqual("PAR1"u8);
    }

    private static DetectedData DetectParquet(string path, Stream file, int sampleRows, long fileBytes)
    {
        var rows = new List<Row>();
        long total;
        using (var reader = RowReader.OverStream(path, file, "parquet", ',', false, null))
        {
            foreach (var row in reader)
            {
                rows.Add(row);
                if (rows.Count >= Math.Max(sampleRows, 200))
                {
                    break;
                }
            }
            total = reader.ParquetRows ?? rows.Count;
        }
        return new DetectedData
        {
            Path = path,
            Format = "parquet",
            FileBytes = fileBytes,
            Truncated = total > rows.Count,
            Columns = Describe(rows),
            Sample = rows.Take(sampleRows).ToList(),
        };
    }

    /// <summary>The format from the bytes, falling back on the file's extension for delimited text.</summary>
    private static string Sniff(string path, byte[] head)
    {
        int i = 0;
        if (head.Length >= 3 && head[0] == 0xEF && head[1] == 0xBB && head[2] == 0xBF)
        {
            i = 3;
        }
        while (i < head.Length && head[i] is (byte)' ' or (byte)'\t' or (byte)'\r' or (byte)'\n')
        {
            i++;
        }
        if (i < head.Length && head[i] == (byte)'[')
        {
            return "json";
        }
        if (i < head.Length && head[i] == (byte)'{')
        {
            // JSON lines when the first line is a whole value and the next non-blank line starts another.
            int nl = Array.IndexOf(head, (byte)'\n', i);
            if (nl < 0)
            {
                return IsWholeJson(head.AsSpan(i)) && !Extension(path).Equals(".json", StringComparison.OrdinalIgnoreCase) ? "jsonl" : "json";
            }
            if (!IsWholeJson(head.AsSpan(i, nl - i)))
            {
                return "json";
            }
            // A whole value on the first line with more after it cannot be one document.
            int j = nl + 1;
            while (j < head.Length && head[j] is (byte)' ' or (byte)'\t' or (byte)'\r' or (byte)'\n')
            {
                j++;
            }
            return j < head.Length || !Extension(path).Equals(".json", StringComparison.OrdinalIgnoreCase) ? "jsonl" : "json";
        }
        return Extension(path).ToLowerInvariant() switch
        {
            ".tsv" or ".tab" => "tsv",
            ".jsonl" or ".ndjson" => "jsonl",
            _ => "csv",
        };
    }

    /// <summary>The extension of the file, looking through a .gz.</summary>
    private static string Extension(string path)
    {
        string ext = System.IO.Path.GetExtension(path);
        if (ext.Equals(".gz", StringComparison.OrdinalIgnoreCase))
        {
            ext = System.IO.Path.GetExtension(System.IO.Path.GetFileNameWithoutExtension(path));
        }
        return ext;
    }

    private static bool IsWholeJson(ReadOnlySpan<byte> bytes)
    {
        try
        {
            var reader = new Utf8JsonReader(bytes, new JsonReaderOptions { AllowTrailingCommas = true });
            if (!reader.Read())
            {
                return false;
            }
            reader.Skip();
            return true;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private static DetectedData DetectJson(string path, byte[] head, string format, string? recordPath, int sampleRows,
        bool compressed, long fileBytes, bool truncated)
    {
        var rows = new List<Row>();
        string? foundPath = null;
        using (var reader = RowReader.OverStream(path, new MemoryStream(head, writable: false), format, ',', false, recordPath))
        {
            try
            {
                foreach (var row in reader)
                {
                    foundPath = reader.RecordPath;
                    if (row.Error is null)
                    {
                        rows.Add(row);
                    }
                    if (rows.Count >= Math.Max(sampleRows, 200))
                    {
                        break;
                    }
                }
                foundPath = reader.RecordPath;
            }
            catch (FormatException) when (truncated || rows.Count > 0)
            {
                // The prefix ends inside a record, or the document goes wrong after its first records.
            }
        }
        return new DetectedData
        {
            Path = path,
            Format = format,
            RecordPath = format == "json" ? foundPath : null,
            Compressed = compressed,
            FileBytes = fileBytes,
            Truncated = truncated,
            Columns = Describe(rows),
            Sample = rows.Take(sampleRows).ToList(),
        };
    }

    private static DetectedData DetectDelimited(string path, byte[] head, string format, InputOptions overrides, int sampleRows,
        bool compressed, long fileBytes, bool truncated)
    {
        char delimiter = overrides.Delimiter ?? (overrides.Format.Equals("tsv", StringComparison.OrdinalIgnoreCase) ? '\t' : BestDelimiter(head, format));
        var records = Records(head, delimiter, 201, truncated);
        bool header = overrides.Header ?? LooksLikeHeader(records);
        List<string> names;
        int first;
        if (header && records.Count > 0)
        {
            names = RowReader.HeaderNames(records[0]);
            first = 1;
        }
        else
        {
            int width = records.Count == 0 ? 0 : records.Max(r => r.Count);
            names = Enumerable.Range(1, width).Select(i => $"column{i}").ToList();
            first = 0;
        }
        var index = new ColumnIndex(names);
        var rows = new List<Row>();
        for (int i = first; i < records.Count; i++)
        {
            var values = new string?[names.Count];
            for (int k = 0; k < records[i].Count && k < names.Count; k++)
            {
                values[k] = records[i][k];
            }
            rows.Add(new Row(index, values, i - first, 0));
        }
        return new DetectedData
        {
            Path = path,
            Format = delimiter == '\t' ? "tsv" : "csv",
            Delimiter = delimiter,
            Header = header,
            Compressed = compressed,
            FileBytes = fileBytes,
            Truncated = truncated,
            Columns = Describe(rows, names),
            Sample = rows.Take(sampleRows).ToList(),
        };
    }

    /// <summary>The delimiter that gives the most records the same field count (of at least two), then the most fields.</summary>
    private static char BestDelimiter(byte[] head, string format)
    {
        char best = format == "tsv" ? '\t' : ',';
        double bestShare = -1;
        int bestWidth = 0;
        foreach (char d in Candidates)
        {
            var records = Records(head, d, 200, truncated: true);
            if (records.Count == 0)
            {
                continue;
            }
            var mode = records.GroupBy(r => r.Count).OrderByDescending(g => g.Count()).ThenByDescending(g => g.Key).First();
            if (mode.Key < 2)
            {
                continue;
            }
            double share = mode.Count() / (double)records.Count;
            if (share > bestShare + 1e-9 || (Math.Abs(share - bestShare) <= 1e-9 && mode.Key > bestWidth))
            {
                best = d;
                bestShare = share;
                bestWidth = mode.Key;
            }
        }
        return best;
    }

    /// <summary>Up to <paramref name="max"/> records of the prefix; the last is dropped when the prefix was cut short.</summary>
    private static List<List<string>> Records(byte[] head, char delimiter, int max, bool truncated)
    {
        var source = new ByteSource(new MemoryStream(head, writable: false));
        source.SkipBom();
        var parser = new DelimitedParser(source, (byte)delimiter);
        var records = new List<List<string>>();
        var fields = new List<string>();
        while (records.Count < max + 1 && parser.ReadRecord(fields))
        {
            records.Add(new List<string>(fields));
        }
        bool atEnd = source.Peek() < 0;
        if (truncated && atEnd && records.Count > 0)
        {
            records.RemoveAt(records.Count - 1);
        }
        if (records.Count > max)
        {
            records.RemoveAt(records.Count - 1);
        }
        return records;
    }

    private static bool LooksLikeNames(List<string> cells) =>
        cells.Count > 0 &&
        cells.All(c => c.Trim().Length is > 0 and <= 64 && !IsNumber(c) && !IsBoolean(c)) &&
        cells.Select(c => c.Trim()).Distinct(StringComparer.Ordinal).Count() == cells.Count;

    private static bool LooksLikeHeader(List<List<string>> records)
    {
        if (records.Count == 0 || !LooksLikeNames(records[0]))
        {
            return false;
        }
        var later = records.Skip(1).ToList();
        if (later.Count == 0)
        {
            return true;
        }
        var first = records[0];
        // A column whose later values are numbers or booleans under a name that is not.
        for (int c = 0; c < first.Count; c++)
        {
            var values = later.Where(r => c < r.Count && r[c].Trim().Length > 0).Select(r => r[c]).ToList();
            if (values.Count > 0 && (values.All(IsNumber) || values.All(IsBoolean)))
            {
                return true;
            }
        }
        // Cells much longer than the names over them, in at least half of the columns.
        int longer = 0;
        for (int c = 0; c < first.Count; c++)
        {
            var lengths = later.Where(r => c < r.Count).Select(r => r[c].Length).ToList();
            if (lengths.Count > 0 && lengths.Average() > 2.0 * first[c].Trim().Length)
            {
                longer++;
            }
        }
        if (longer * 2 >= first.Count)
        {
            return true;
        }
        // Rows that look like a header themselves are the data: then the first is not special.
        return later.Count(LooksLikeNames) * 2 < later.Count;
    }

    internal static bool IsNumber(string? s) =>
        s is not null && double.TryParse(s.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out _);

    internal static bool IsBoolean(string? s) =>
        s is not null && (s.Trim().Equals("true", StringComparison.OrdinalIgnoreCase) || s.Trim().Equals("false", StringComparison.OrdinalIgnoreCase));

    /// <summary>Each column's kind and fill rate over the rows; columns in order of first appearance.</summary>
    private static List<DetectedColumn> Describe(List<Row> rows, IReadOnlyList<string>? names = null)
    {
        var order = new List<string>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var n in names ?? [])
        {
            if (seen.Add(n))
            {
                order.Add(n);
            }
        }
        foreach (var row in rows)
        {
            foreach (var n in row.Columns)
            {
                if (seen.Add(n))
                {
                    order.Add(n);
                }
            }
        }
        var result = new List<DetectedColumn>(order.Count);
        foreach (var name in order)
        {
            var values = rows.Select(r => r[name]).Where(v => !string.IsNullOrWhiteSpace(v)).ToList();
            string kind = values.Count == 0 ? "empty"
                : values.All(IsNumber) ? "number"
                : values.All(IsBoolean) ? "boolean"
                : "text";
            result.Add(new DetectedColumn(name, kind, rows.Count == 0 ? 0 : values.Count / (double)rows.Count));
        }
        return result;
    }
}
