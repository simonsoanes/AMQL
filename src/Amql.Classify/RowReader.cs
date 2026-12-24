using System.Buffers;
using System.IO.Compression;
using System.Text;
using System.Text.Json;
using Amql.Hf.Datasets;
using Amql.Hf.Parquet;

namespace Amql.Classify;

/// <summary>
/// How an input is read. <see cref="Format"/> is <c>auto</c>, <c>csv</c>, <c>tsv</c>, <c>jsonl</c>, <c>json</c> or <c>parquet</c>;
/// <c>auto</c> detects (<see cref="DataFormat.Detect"/>). <see cref="Delimiter"/> and <see cref="Header"/> override
/// detection for delimited text; <see cref="RecordPath"/> names the array of a JSON document (<c>data.items</c>)
/// when it is not the top-level value.
/// </summary>
public sealed record InputOptions
{
    public string Format { get; init; } = "auto";
    public char? Delimiter { get; init; }
    public bool? Header { get; init; }
    public string? RecordPath { get; init; }

    public static InputOptions Auto { get; } = new();
}

/// <summary>
/// Streams the rows of one input file: CSV and TSV (RFC 4180: quoted fields, doubled quotes, line breaks inside
/// quotes; a UTF-8 BOM skipped), JSONL (one JSON value a line) and JSON documents (the records of an array read one
/// at a time with <see cref="Utf8JsonReader"/> over a buffer that refills) and Parquet (a row group at a time, each
/// record as a JSON object: <see cref="ParquetReader"/>). A .gz input (by its first bytes) is read through
/// <see cref="GZipStream"/>. The input is a local file or a Hugging Face dataset's file (<see cref="DataFiles"/>), read
/// over range requests where it is. Nothing reads the whole file. Enumerate it once.
/// <para>A JSON object flattens one level: <c>{"a":{"b":1}}</c> gives the column <c>a.b</c>; anything deeper keeps
/// its JSON text. A record that is not an object is one column, <c>value</c>. Delimited text without a header names
/// its columns <c>column1</c>, <c>column2</c>…; a row with more fields than the header names the extra ones the same
/// way, and a row with fewer has nulls. Text is read as UTF-8.</para>
/// </summary>
public sealed class RowReader : IEnumerable<Row>, IDisposable
{
    private const int BufferSize = 1 << 16;

    private readonly Stream _file;
    private readonly Stream _stream;
    private readonly RowPosition? _start;
    private bool _enumerated;

    private RowReader(string path, Stream file, Stream stream, bool compressed, string format, char delimiter, bool header,
        string? recordPath, RowPosition? start)
    {
        Path = path;
        _file = file;
        _stream = stream;
        Compressed = compressed;
        Format = format;
        Delimiter = delimiter;
        Header = header;
        RecordPath = recordPath;
        _start = start;
    }

    public string Path { get; }

    /// <summary>The format read: <c>csv</c>, <c>tsv</c>, <c>jsonl</c>, <c>json</c> or <c>parquet</c>.</summary>
    public string Format { get; }

    public char Delimiter { get; }
    public bool Header { get; }
    public bool Compressed { get; }

    /// <summary>For a JSON document: the path of the array read (null for a top-level array). Known once reading starts.</summary>
    public string? RecordPath { get; private set; }

    /// <summary>The header's column names, once read (delimited text with a header only).</summary>
    public IReadOnlyList<string>? HeaderColumns { get; private set; }

    /// <summary>Bytes of the file read so far (of the compressed file for a .gz input): for time remaining.</summary>
    public long FileBytesRead => _parquet is { } pq ? pq.BytesRead : _file.CanSeek ? _file.Position : 0;

    private ParquetReader? _parquet;

    /// <summary>The file's length in bytes.</summary>
    public long FileLength => _file.CanSeek ? _file.Length : 0;

    /// <summary>Opens an input. With <paramref name="at"/> the reader carries on from a saved position: it seeks to
    /// the offset in a plain file, reads and skips rows up to the ordinal in a .gz file, and skips whole row groups
    /// (then rows) in a Parquet file.</summary>
    public static RowReader Open(string path, InputOptions? options = null, RowPosition? at = null)
    {
        options ??= InputOptions.Auto;
        string format = Normalise(options.Format);
        char? delimiter = options.Delimiter;
        bool? header = options.Header;
        string? recordPath = options.RecordPath;
        if (format == "auto" || ((format is "csv" or "tsv") && (header is null || delimiter is null)))
        {
            var found = DataFormat.Detect(path, 20, options);
            format = found.Format;
            delimiter ??= found.Delimiter;
            header ??= found.Header;
            recordPath ??= found.RecordPath;
        }
        delimiter ??= format == "tsv" ? '\t' : ',';
        var file = DataFiles.OpenRead(path, BufferSize);
        try
        {
            if (format == "parquet")
            {
                return new RowReader(path, file, file, false, format, ',', false, null, at);
            }
            bool gz = IsGzip(file);
            Stream stream = gz ? new GZipStream(file, CompressionMode.Decompress, leaveOpen: true) : file;
            return new RowReader(path, file, stream, gz, format, delimiter.Value, header ?? true, recordPath, at);
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    /// <summary>The rows of a Parquet file, once reading has started; null for other formats.</summary>
    public long? ParquetRows => _parquet?.RowCount;

    /// <summary>Reads rows from a stream already open (detection reads a prefix this way).</summary>
    internal static RowReader OverStream(string path, Stream stream, string format, char delimiter, bool header, string? recordPath) =>
        new(path, stream, stream, false, format, delimiter, header, recordPath, null);

    internal static string Normalise(string? format) => (format ?? "auto").Trim().ToLowerInvariant() switch
    {
        "" or "auto" => "auto",
        "ndjson" => "jsonl",
        var f => f,
    };

    internal static bool IsGzip(Stream file)
    {
        if (!file.CanSeek)
        {
            return false;
        }
        long at = file.Position;
        int b0 = file.ReadByte();
        int b1 = file.ReadByte();
        file.Position = at;
        return b0 == 0x1f && b1 == 0x8b;
    }

    public IEnumerator<Row> GetEnumerator()
    {
        if (_enumerated)
        {
            throw new InvalidOperationException("a RowReader is enumerated once");
        }
        _enumerated = true;
        var rows = Format switch
        {
            "csv" or "tsv" => ReadDelimited(),
            "jsonl" => ReadLines(),
            "json" => ReadDocument(),
            "parquet" => ReadParquet(),
            _ => throw new FormatException($"'{Format}' is not a format this reads: csv, tsv, jsonl, json or parquet"),
        };
        if (_start is { } start && Compressed)
        {
            rows = rows.SkipWhile(r => r.Ordinal < start.Ordinal);
        }
        return rows.GetEnumerator();
    }

    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();

    public void Dispose()
    {
        if (!ReferenceEquals(_stream, _file))
        {
            _stream.Dispose();
        }
        _file.Dispose();
    }

    /// <summary>Seeks a plain file to the saved offset; true when it did (a .gz input skips rows instead).</summary>
    private bool SeekToStart(ByteSource source)
    {
        if (_start is not { } start || Compressed || !_file.CanSeek)
        {
            return false;
        }
        source.Reset(start.Offset);
        _file.Position = start.Offset;
        return true;
    }

    // ── delimited ────────────────────────────────────────────────────────

    private IEnumerable<Row> ReadDelimited()
    {
        var source = new ByteSource(_stream);
        source.SkipBom();
        var parser = new DelimitedParser(source, (byte)Delimiter);
        var fields = new List<string>();
        ColumnIndex? index = null;
        if (Header)
        {
            if (!parser.ReadRecord(fields))
            {
                yield break;
            }
            var names = HeaderNames(fields);
            HeaderColumns = names;
            index = new ColumnIndex(names);
        }
        long ordinal = 0;
        if (SeekToStart(source))
        {
            ordinal = _start!.Value.Ordinal;
        }
        var wide = new Dictionary<int, ColumnIndex>();
        while (parser.ReadRecord(fields))
        {
            ColumnIndex rowIndex;
            if (index is not null && fields.Count <= index.Names.Count)
            {
                rowIndex = index;
            }
            else if (!wide.TryGetValue(fields.Count, out rowIndex!))
            {
                var names = new List<string>(fields.Count);
                for (int i = 0; i < fields.Count; i++)
                {
                    names.Add(index is not null && i < index.Names.Count ? index.Names[i] : $"column{i + 1}");
                }
                rowIndex = new ColumnIndex(names);
                wide[fields.Count] = rowIndex;
            }
            var values = new string?[rowIndex.Names.Count];
            for (int i = 0; i < fields.Count; i++)
            {
                values[i] = fields[i];
            }
            yield return new Row(rowIndex, values, ordinal++, source.Position);
        }
    }

    /// <summary>A header's names: an empty one becomes <c>columnN</c>, a repeated one gains <c>_2</c>, <c>_3</c>…</summary>
    internal static List<string> HeaderNames(IReadOnlyList<string> fields)
    {
        var names = new List<string>(fields.Count);
        var seen = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < fields.Count; i++)
        {
            string name = fields[i].Trim();
            if (name.Length == 0)
            {
                name = $"column{i + 1}";
            }
            string unique = name;
            for (int n = 2; !seen.Add(unique); n++)
            {
                unique = $"{name}_{n}";
            }
            names.Add(unique);
        }
        return names;
    }

    // ── JSON lines ───────────────────────────────────────────────────────

    private IEnumerable<Row> ReadLines()
    {
        var source = new ByteSource(_stream);
        source.SkipBom();
        long ordinal = 0;
        if (SeekToStart(source))
        {
            ordinal = _start!.Value.Ordinal;
        }
        var line = new ByteBuffer();
        var flat = new Flattener();
        while (source.ReadLine(line))
        {
            var bytes = line.Span;
            if (IsBlank(bytes))
            {
                continue;
            }
            Row row;
            try
            {
                using var doc = JsonDocument.Parse(line.Memory, DocumentOptions);
                row = flat.Row(doc.RootElement, ordinal, source.Position);
            }
            catch (JsonException e)
            {
                row = new Row(LineColumns, [Encoding.UTF8.GetString(bytes)], ordinal, source.Position,
                    $"row {ordinal + 1} is not valid JSON: {e.Message}");
            }
            ordinal++;
            yield return row;
        }
    }

    private static readonly ColumnIndex LineColumns = new(["line"]);

    private static readonly JsonDocumentOptions DocumentOptions = new()
    {
        AllowTrailingCommas = true,
        CommentHandling = JsonCommentHandling.Skip,
        MaxDepth = 256,
    };

    private static bool IsBlank(ReadOnlySpan<byte> bytes)
    {
        foreach (byte b in bytes)
        {
            if (b is not ((byte)' ' or (byte)'\t' or (byte)'\r' or (byte)'\n'))
            {
                return false;
            }
        }
        return true;
    }

    // ── JSON document ────────────────────────────────────────────────────

    private IEnumerable<Row> ReadDocument()
    {
        var doc = new JsonArrayStream(_stream);
        long ordinal = 0;
        if (_start is { } start && !Compressed && _file.CanSeek)
        {
            _file.Position = start.Offset;
            doc.StartInsideArray(start.Offset);
            ordinal = start.Ordinal;
        }
        else
        {
            RecordPath = doc.FindArray(RecordPath);
        }
        var flat = new Flattener();
        while (doc.NextElement(out var element, out long end))
        {
            Row row;
            using (var parsed = JsonDocument.Parse(element, DocumentOptions))
            {
                row = flat.Row(parsed.RootElement, ordinal, end);
            }
            ordinal++;
            yield return row;
        }
    }

    // ── Parquet ──────────────────────────────────────────────────────────

    private IEnumerable<Row> ReadParquet()
    {
        var parquet = _parquet = ParquetReader.Open(_file, Path);
        long start = _start?.Ordinal ?? 0;
        var flat = new Flattener();
        foreach (var (json, ordinal) in parquet.Records(start))
        {
            Row row;
            using (var doc = JsonDocument.Parse(json, DocumentOptions))
            {
                row = flat.Row(doc.RootElement, ordinal, parquet.BytesRead);
            }
            yield return row;
        }
    }

    /// <summary>Turns a JSON record into a row, reusing the previous row's columns when the keys are the same.</summary>
    private sealed class Flattener
    {
        private readonly List<string> _names = new();
        private readonly List<string?> _values = new();
        private ColumnIndex? _last;

        public Row Row(JsonElement root, long ordinal, long offset)
        {
            _names.Clear();
            _values.Clear();
            Flatten(root, _names, _values);
            if (_last is null || !_last.SameNames(_names))
            {
                _last = new ColumnIndex(_names.ToArray());
            }
            return new Row(_last, _values.ToArray(), ordinal, offset);
        }
    }

    /// <summary>A JSON record's columns: an object's properties, nested objects one level down as <c>a.b</c>;
    /// a record that is not an object is the one column <c>value</c>.</summary>
    internal static void Flatten(JsonElement root, List<string> names, List<string?> values)
    {
        if (root.ValueKind != JsonValueKind.Object)
        {
            names.Add("value");
            values.Add(Text(root));
            return;
        }
        foreach (var p in root.EnumerateObject())
        {
            if (p.Value.ValueKind == JsonValueKind.Object)
            {
                foreach (var inner in p.Value.EnumerateObject())
                {
                    names.Add(p.Name + "." + inner.Name);
                    values.Add(Text(inner.Value));
                }
            }
            else
            {
                names.Add(p.Name);
                values.Add(Text(p.Value));
            }
        }
    }

    internal static string? Text(JsonElement e) => e.ValueKind switch
    {
        JsonValueKind.String => e.GetString(),
        JsonValueKind.Null or JsonValueKind.Undefined => null,
        _ => e.GetRawText(),
    };
}

/// <summary>A growable byte array.</summary>
internal sealed class ByteBuffer
{
    private byte[] _bytes = new byte[256];

    public int Length { get; private set; }
    public ReadOnlySpan<byte> Span => _bytes.AsSpan(0, Length);
    public ReadOnlyMemory<byte> Memory => _bytes.AsMemory(0, Length);

    public void Clear() => Length = 0;

    public void DropLast() => Length--;

    public void Add(byte b)
    {
        if (Length == _bytes.Length)
        {
            Array.Resize(ref _bytes, _bytes.Length * 2);
        }
        _bytes[Length++] = b;
    }

    public void Add(ReadOnlySpan<byte> bytes)
    {
        if (Length + bytes.Length > _bytes.Length)
        {
            Array.Resize(ref _bytes, Math.Max(_bytes.Length * 2, Length + bytes.Length));
        }
        bytes.CopyTo(_bytes.AsSpan(Length));
        Length += bytes.Length;
    }

    public string Text() => Encoding.UTF8.GetString(_bytes, 0, Length);
}

/// <summary>Bytes of a stream through a buffer, with the absolute position of the next byte.</summary>
internal sealed class ByteSource
{
    private readonly Stream _stream;
    private readonly byte[] _buffer = new byte[1 << 16];
    private int _pos;
    private int _len;
    private long _base;
    private bool _eof;

    public ByteSource(Stream stream) => _stream = stream;

    /// <summary>The absolute offset of the next byte.</summary>
    public long Position => _base + _pos;

    /// <summary>Forgets the buffer: the stream has been moved to <paramref name="offset"/>.</summary>
    public void Reset(long offset)
    {
        _base = offset;
        _pos = 0;
        _len = 0;
        _eof = false;
    }

    public void SkipBom()
    {
        if (Position == 0 && Fill(3) && _len - _pos >= 3 && _buffer[_pos] == 0xEF && _buffer[_pos + 1] == 0xBB && _buffer[_pos + 2] == 0xBF)
        {
            _pos += 3;
        }
    }

    public int Next()
    {
        if (_pos >= _len && !Fill(1))
        {
            return -1;
        }
        return _buffer[_pos++];
    }

    public int Peek()
    {
        if (_pos >= _len && !Fill(1))
        {
            return -1;
        }
        return _buffer[_pos];
    }

    /// <summary>Reads up to the next line feed (dropped, with a carriage return before it). False at the end.</summary>
    public bool ReadLine(ByteBuffer line)
    {
        line.Clear();
        bool any = false;
        while (true)
        {
            if (_pos >= _len && !Fill(1))
            {
                return any;
            }
            any = true;
            var span = _buffer.AsSpan(_pos, _len - _pos);
            int nl = span.IndexOf((byte)'\n');
            if (nl < 0)
            {
                line.Add(span);
                _pos = _len;
                continue;
            }
            line.Add(span[..nl]);
            _pos += nl + 1;
            if (line.Length > 0 && line.Span[^1] == (byte)'\r')
            {
                line.DropLast();
            }
            return true;
        }
    }

    /// <summary>Makes at least <paramref name="need"/> bytes available if the stream has them.</summary>
    private bool Fill(int need)
    {
        if (_len - _pos >= need)
        {
            return true;
        }
        if (_eof)
        {
            return _len - _pos > 0;
        }
        if (_pos > 0)
        {
            Buffer.BlockCopy(_buffer, _pos, _buffer, 0, _len - _pos);
            _base += _pos;
            _len -= _pos;
            _pos = 0;
        }
        while (_len < need && !_eof)
        {
            int n = _stream.Read(_buffer, _len, _buffer.Length - _len);
            if (n <= 0)
            {
                _eof = true;
            }
            _len += Math.Max(n, 0);
        }
        return _len - _pos > 0;
    }
}

/// <summary>RFC 4180 records over bytes: quoted fields, doubled quotes, line breaks inside quotes; CRLF, LF or a lone CR
/// ends a record; an empty line is skipped. Text after a closing quote is kept, and a quote that never closes runs to
/// the end of the input.</summary>
internal sealed class DelimitedParser
{
    private readonly ByteSource _source;
    private readonly byte _delimiter;
    private readonly ByteBuffer _field = new();

    public DelimitedParser(ByteSource source, byte delimiter)
    {
        _source = source;
        _delimiter = delimiter;
    }

    public bool ReadRecord(List<string> fields)
    {
        fields.Clear();
        int c;
        // Empty lines between records are skipped.
        while ((c = _source.Peek()) is '\r' or '\n')
        {
            _source.Next();
        }
        if (c < 0)
        {
            return false;
        }
        _field.Clear();
        bool fieldStart = true;
        while (true)
        {
            c = _source.Next();
            if (c < 0)
            {
                fields.Add(_field.Text());
                return true;
            }
            if (fieldStart && c == '"')
            {
                fieldStart = false;
                ReadQuoted();
                continue;
            }
            fieldStart = false;
            if (c == _delimiter)
            {
                fields.Add(_field.Text());
                _field.Clear();
                fieldStart = true;
            }
            else if (c == '\n')
            {
                fields.Add(_field.Text());
                return true;
            }
            else if (c == '\r')
            {
                if (_source.Peek() == '\n')
                {
                    _source.Next();
                }
                fields.Add(_field.Text());
                return true;
            }
            else
            {
                _field.Add((byte)c);
            }
        }
    }

    private void ReadQuoted()
    {
        while (true)
        {
            int c = _source.Next();
            if (c < 0)
            {
                return;
            }
            if (c == '"')
            {
                if (_source.Peek() == '"')
                {
                    _source.Next();
                    _field.Add((byte)'"');
                    continue;
                }
                return;
            }
            _field.Add((byte)c);
        }
    }
}

/// <summary>
/// The records of an array inside a JSON document, one at a time: <see cref="Utf8JsonReader"/> over a buffer that
/// refills (and grows to hold the largest record), so the document is never read whole.
/// </summary>
internal sealed class JsonArrayStream
{
    private static readonly JsonReaderOptions Options = new()
    {
        AllowTrailingCommas = true,
        CommentHandling = JsonCommentHandling.Skip,
        MaxDepth = 256,
    };

    private readonly Stream _stream;
    private byte[] _buffer = new byte[1 << 16];
    private int _pos;
    private int _len;
    private long _base;
    private bool _eof;
    private bool _done;

    public JsonArrayStream(Stream stream) => _stream = stream;

    /// <summary>The stream has been moved inside the array, just after a record.</summary>
    public void StartInsideArray(long offset)
    {
        _base = offset;
        _pos = 0;
        _len = 0;
    }

    /// <summary>Reads up to the start of the records' array and returns its path. With <paramref name="recordPath"/>
    /// null, the top-level array, or for an object the first array reached through objects only.</summary>
    public string? FindArray(string? recordPath)
    {
        string? wanted = string.IsNullOrWhiteSpace(recordPath) ? null : recordPath.Trim();
        var frames = new List<(bool IsObject, string? Name)>();
        string? pendingName = null;
        var state = new JsonReaderState(Options);
        // A BOM before the document.
        Fill();
        if (_len >= 3 && _buffer[0] == 0xEF && _buffer[1] == 0xBB && _buffer[2] == 0xBF)
        {
            _pos = 3;
        }
        while (true)
        {
            var reader = new Utf8JsonReader(_buffer.AsSpan(_pos, _len - _pos), _eof, state);
            while (reader.Read())
            {
                switch (reader.TokenType)
                {
                    case JsonTokenType.PropertyName:
                        pendingName = reader.GetString();
                        break;
                    case JsonTokenType.StartArray:
                    {
                        bool throughObjects = frames.All(f => f.IsObject);
                        string path = string.Join(".", frames.Skip(1).Select(f => f.Name).Append(pendingName).Where(n => n is not null));
                        if (throughObjects && (wanted is null ? true : path == wanted))
                        {
                            _pos += (int)reader.BytesConsumed;
                            return path.Length == 0 ? null : path;
                        }
                        frames.Add((false, pendingName));
                        pendingName = null;
                        break;
                    }
                    case JsonTokenType.StartObject:
                        frames.Add((true, pendingName));
                        pendingName = null;
                        break;
                    case JsonTokenType.EndObject or JsonTokenType.EndArray:
                        frames.RemoveAt(frames.Count - 1);
                        break;
                    default:
                        pendingName = null;
                        break;
                }
                if (frames.Count == 0 && reader.TokenType is JsonTokenType.EndObject or JsonTokenType.EndArray
                    or JsonTokenType.String or JsonTokenType.Number or JsonTokenType.True or JsonTokenType.False or JsonTokenType.Null)
                {
                    throw new FormatException(wanted is null
                        ? "the JSON document holds no array of records"
                        : $"the JSON document has no array at '{wanted}'");
                }
            }
            _pos += (int)reader.BytesConsumed;
            state = reader.CurrentState;
            if (_eof)
            {
                throw new FormatException(wanted is null
                    ? "the JSON document holds no array of records"
                    : $"the JSON document has no array at '{wanted}'");
            }
            Fill();
        }
    }

    /// <summary>The next record's bytes and the absolute offset just after it; false after the array's end.</summary>
    public bool NextElement(out ReadOnlyMemory<byte> element, out long end)
    {
        element = default;
        end = 0;
        if (_done)
        {
            return false;
        }
        while (true)
        {
            while (_pos < _len && _buffer[_pos] is (byte)' ' or (byte)'\t' or (byte)'\r' or (byte)'\n' or (byte)',')
            {
                _pos++;
            }
            if (_pos >= _len)
            {
                if (_eof)
                {
                    throw new FormatException("the JSON document ends before its array is closed");
                }
                Fill();
                continue;
            }
            if (_buffer[_pos] == (byte)']')
            {
                _done = true;
                return false;
            }
            if (TryValue(out int length))
            {
                element = _buffer.AsMemory(_pos, length);
                _pos += length;
                end = _base + _pos;
                return true;
            }
            if (_eof)
            {
                throw new FormatException($"the JSON document ends inside a record (at byte {_base + _pos})");
            }
            Fill();
        }
    }

    private bool TryValue(out int length)
    {
        var reader = new Utf8JsonReader(_buffer.AsSpan(_pos, _len - _pos), _eof, new JsonReaderState(Options));
        length = 0;
        try
        {
            if (!reader.Read())
            {
                return false;
            }
            if (reader.TokenType is JsonTokenType.StartObject or JsonTokenType.StartArray && !reader.TrySkip())
            {
                return false;
            }
        }
        catch (JsonException e)
        {
            throw new FormatException($"the JSON document is not valid near byte {_base + _pos}: {e.Message}", e);
        }
        length = (int)reader.BytesConsumed;
        return true;
    }

    /// <summary>Moves what is left to the start of the buffer (growing it when full) and reads more.</summary>
    private void Fill()
    {
        if (_eof)
        {
            return;
        }
        if (_pos > 0)
        {
            Buffer.BlockCopy(_buffer, _pos, _buffer, 0, _len - _pos);
            _base += _pos;
            _len -= _pos;
            _pos = 0;
        }
        if (_len == _buffer.Length)
        {
            Array.Resize(ref _buffer, _buffer.Length * 2);
        }
        int n = _stream.Read(_buffer, _len, _buffer.Length - _len);
        if (n <= 0)
        {
            _eof = true;
        }
        else
        {
            _len += n;
        }
    }
}
