using System.Buffers;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;

namespace Amql.Classify;

/// <summary>A block of an output: its file relative to the run folder (<c>refusals/part-000000.jsonl</c>), rows and bytes.</summary>
public sealed record BlockInfo(string Output, string File, long Rows, long Bytes);

/// <summary>
/// Writes one output's rows in blocks: <c>part-000000.jsonl</c> (or <c>.csv</c>, each CSV block with its header),
/// numbered on. A block is written as <c>part-NNNNNN.ext.tmp</c> and only takes its name when it is closed, after it
/// was flushed and synced to disk, so a file without <c>.tmp</c> is always whole. A block closes at
/// <see cref="MaxRows"/> rows or <see cref="MaxBytes"/> bytes, whichever comes first.
/// <para>JSONL writes each record as an object of its fields in order, every value a string (or null). CSV takes its
/// columns from the first record the output gets and keeps them for every block; a later record's field that is
/// not among them is not written.</para>
/// </summary>
public sealed class BlockWriter : IDisposable
{
    private static readonly JsonWriterOptions JsonOptions = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        Indented = false,
        SkipValidation = true,
    };

    private readonly string _runFolder;
    private readonly ArrayBufferWriter<byte> _line = new(4096);
    private readonly Utf8JsonWriter _json;
    private FileStream? _file;
    private List<string>? _columns;

    /// <param name="runFolder">The run's folder; the blocks go in its subfolder named <paramref name="output"/>.</param>
    /// <param name="output">The output's name.</param>
    /// <param name="format"><c>jsonl</c> or <c>csv</c>.</param>
    /// <param name="maxRows">Rows that close a block.</param>
    /// <param name="maxBytes">Bytes that close a block.</param>
    /// <param name="nextIndex">The number of the next block (after those a resumed run already has).</param>
    /// <param name="columns">A CSV output's columns, when a resumed run already fixed them.</param>
    public BlockWriter(string runFolder, string output, string format, long maxRows, long maxBytes, int nextIndex = 0,
        IReadOnlyList<string>? columns = null)
    {
        _runFolder = runFolder;
        Output = output;
        Format = format == "csv" ? "csv" : "jsonl";
        MaxRows = Math.Max(1, maxRows);
        MaxBytes = Math.Max(1, maxBytes);
        NextIndex = nextIndex;
        _columns = columns?.ToList();
        _json = new Utf8JsonWriter(_line, JsonOptions);
    }

    public string Output { get; }
    public string Format { get; }
    public long MaxRows { get; }
    public long MaxBytes { get; }

    /// <summary>The number the next block opened will have.</summary>
    public int NextIndex { get; private set; }

    /// <summary>A CSV output's columns, once fixed.</summary>
    public IReadOnlyList<string>? Columns => _columns;

    /// <summary>The open block's final name (relative to the run folder), or null when none is open.</summary>
    public string? OpenFile { get; private set; }

    public long OpenRows { get; private set; }
    public long OpenBytes { get; private set; }

    /// <summary>The open block as the manifest records it: its final name, rows and bytes so far.</summary>
    public BlockInfo? Open => OpenFile is null ? null : new BlockInfo(Output, OpenFile, OpenRows, OpenBytes);

    /// <summary>True when the open block has reached its rows or bytes.</summary>
    public bool IsFull => OpenFile is not null && (OpenRows >= MaxRows || OpenBytes >= MaxBytes);

    /// <summary>The name of block <paramref name="index"/> of an output, relative to the run folder.</summary>
    public static string BlockName(string output, int index, string format) =>
        $"{output}/part-{index:D6}.{(format == "csv" ? "csv" : "jsonl")}";

    /// <summary>Appends a record, opening a block when none is open. Returns <see cref="IsFull"/>.</summary>
    public bool Write(IReadOnlyList<KeyValuePair<string, string?>> record)
    {
        if (_file is null)
        {
            OpenBlock();
        }
        if (Format == "csv")
        {
            if (_columns is null)
            {
                _columns = record.Select(kv => kv.Key).Distinct(StringComparer.Ordinal).ToList();
                if (OpenBytes == 0)
                {
                    WriteCsvLine(_columns.Select(c => (string?)c));
                }
            }
            var byName = new Dictionary<string, string?>(StringComparer.Ordinal);
            foreach (var (k, v) in record)
            {
                byName.TryAdd(k, v);
            }
            WriteCsvLine(_columns.Select(c => byName.TryGetValue(c, out var v) ? v : null));
        }
        else
        {
            _line.Clear();
            _json.Reset(_line);
            _json.WriteStartObject();
            foreach (var (k, v) in record)
            {
                if (v is null)
                {
                    _json.WriteNull(k);
                }
                else
                {
                    _json.WriteString(k, v);
                }
            }
            _json.WriteEndObject();
            _json.Flush();
            WriteLine(_line.WrittenSpan);
        }
        OpenRows++;
        return IsFull;
    }

    /// <summary>Flushes the open block to disk (synced), so the manifest can count what it holds.</summary>
    public void Flush() => _file?.Flush(flushToDisk: true);

    /// <summary>Flushes and syncs the open block and returns it as it will be named; the file keeps its
    /// <c>.tmp</c> name until <see cref="Commit"/>. Null when no block is open.</summary>
    public BlockInfo? Seal()
    {
        if (_file is null || OpenFile is null)
        {
            return null;
        }
        _file.Flush(flushToDisk: true);
        _file.Dispose();
        _file = null;
        var info = new BlockInfo(Output, OpenFile, OpenRows, OpenBytes);
        OpenFile = null;
        OpenRows = 0;
        OpenBytes = 0;
        return info;
    }

    /// <summary>Gives a sealed block its name (renames <c>.tmp</c> away).</summary>
    public static void Commit(string runFolder, BlockInfo block)
    {
        string final = Path.Combine(runFolder, block.File);
        string tmp = final + ".tmp";
        if (File.Exists(tmp))
        {
            File.Move(tmp, final, overwrite: true);
        }
    }

    /// <summary>Carries on with a block a run left open: its <c>.tmp</c> file is cut back to the bytes the manifest
    /// counted, dropping rows written after the last commit (a resume reads them again).</summary>
    public void Reopen(BlockInfo open)
    {
        string tmp = Path.Combine(_runFolder, open.File) + ".tmp";
        Directory.CreateDirectory(Path.GetDirectoryName(tmp)!);
        _file = new FileStream(tmp, FileMode.OpenOrCreate, FileAccess.Write, FileShare.Read, 1 << 20);
        if (_file.Length < open.Bytes)
        {
            long length = _file.Length;
            _file.Dispose();
            _file = null;
            throw new IOException($"the open block {open.File}.tmp holds {length} bytes, fewer than the {open.Bytes} the manifest counted");
        }
        _file.SetLength(open.Bytes);
        _file.Position = open.Bytes;
        OpenFile = open.File;
        OpenRows = open.Rows;
        OpenBytes = open.Bytes;
    }

    private void OpenBlock()
    {
        OpenFile = BlockName(Output, NextIndex, Format);
        NextIndex++;
        string tmp = Path.Combine(_runFolder, OpenFile) + ".tmp";
        Directory.CreateDirectory(Path.GetDirectoryName(tmp)!);
        _file = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.Read, 1 << 20);
        OpenRows = 0;
        OpenBytes = 0;
        if (Format == "csv" && _columns is not null)
        {
            WriteCsvLine(_columns.Select(c => (string?)c));
        }
    }

    private void WriteCsvLine(IEnumerable<string?> values)
    {
        var sb = new StringBuilder();
        bool first = true;
        foreach (var v in values)
        {
            if (!first)
            {
                sb.Append(',');
            }
            first = false;
            sb.Append(CsvField(v));
        }
        WriteLine(Encoding.UTF8.GetBytes(sb.ToString()));
    }

    /// <summary>A CSV field, quoted (quotes doubled) when it holds a comma, a quote, a line break or edge spaces.</summary>
    public static string CsvField(string? v)
    {
        if (string.IsNullOrEmpty(v))
        {
            return "";
        }
        bool quote = v.AsSpan().IndexOfAny(",\"\r\n") >= 0 || v[0] == ' ' || v[^1] == ' ';
        return quote ? "\"" + v.Replace("\"", "\"\"") + "\"" : v;
    }

    private void WriteLine(ReadOnlySpan<byte> bytes)
    {
        _file!.Write(bytes);
        _file.WriteByte((byte)'\n');
        OpenBytes += bytes.Length + 1;
    }

    /// <summary>Closes the open file without sealing it (it stays <c>.tmp</c>; the manifest says what of it counts).</summary>
    public void Dispose()
    {
        _file?.Dispose();
        _file = null;
        _json.Dispose();
    }
}
