using System.Buffers;
using System.Buffers.Binary;
using System.Globalization;
using System.Numerics;
using System.Text;
using System.Text.Json;
using Amql.Hf.Datasets;

namespace Amql.Hf.Parquet;

/// <summary>
/// Reads the records of a Parquet file one at a time, as JSON objects, from any seekable stream: a local file or a
/// dataset's file on the Hub (<see cref="HttpRangeStream"/>, where the footer and then each row group are fetched with
/// one range request apiece). At most one row group's compressed column chunks and one decompressed page per column
/// are held at once; nothing is written to disk.
/// <para>Every column is read, nested ones too: a struct is a JSON object, a list (and a bare repeated field) an array,
/// a map an array of <c>{"key","value"}</c>. Strings are strings, binary that is not UTF-8 is base64, dates and
/// timestamps are ISO 8601, decimals are numbers. Codecs: uncompressed, Snappy, gzip, Brotli, zstd, LZ4. Encodings:
/// plain, dictionary, RLE, delta (binary packed, length and byte array) and byte stream split; data pages v1 and v2.</para>
/// </summary>
public sealed class ParquetReader : IDisposable
{
    private const int Required = 0, Optional = 1, Repeated = 2;

    private readonly Stream _stream;
    private readonly string _name;
    private readonly SchemaNode _root;
    private readonly List<SchemaNode> _leaves = new();
    private readonly List<RowGroupMeta> _rowGroups = new();
    private long _bytesRead;

    private ParquetReader(Stream stream, string name)
    {
        _stream = stream;
        _name = name;
        long length = stream.Length;
        if (length < 12)
        {
            throw new FormatException($"{name} is too short to be a Parquet file");
        }
        int tailLength = (int)Math.Min(length, 64 << 10);
        byte[] tail = ReadAt(length - tailLength, tailLength);
        if (!tail.AsSpan(tailLength - 4).SequenceEqual("PAR1"u8))
        {
            throw new FormatException(tail.AsSpan(tailLength - 4).SequenceEqual("PARE"u8)
                ? $"{name} is an encrypted Parquet file, which this does not read"
                : $"{name} is not a Parquet file (it does not end with PAR1)");
        }
        int metaLength = BinaryPrimitives.ReadInt32LittleEndian(tail.AsSpan(tailLength - 8, 4));
        if (metaLength <= 0 || metaLength > length - 8)
        {
            throw new FormatException($"{name}: the Parquet footer's length ({metaLength}) does not fit the file");
        }
        byte[] meta = metaLength + 8 <= tailLength
            ? tail.AsSpan(tailLength - 8 - metaLength, metaLength).ToArray()
            : ReadAt(length - 8 - metaLength, metaLength);
        var file = new ThriftReader(meta).ReadStruct();
        var elements = file.List(2).OfType<TStruct>().ToList();
        if (elements.Count == 0)
        {
            throw new FormatException($"{name}: the Parquet file has no schema");
        }
        int index = 0;
        _root = Build(elements, ref index, null);
        RowCount = file.Long(3);
        foreach (var rg in file.List(4).OfType<TStruct>())
        {
            var columns = rg.List(1).OfType<TStruct>().Select(c =>
            {
                var m = c.Struct(3) ?? throw new FormatException($"{name}: a column chunk has no metadata");
                if (c.String(1) is { Length: > 0 } path)
                {
                    throw new FormatException($"{name}: its columns are in another file ({path}), which this does not read");
                }
                long data = m.Long(9);
                long? dict = m.LongOrNull(11);
                long start = dict is > 0 && dict < data ? dict.Value : data;
                return new ColumnMeta((int)m.Long(1), (int)m.Long(4), m.Long(5), start, m.Long(7),
                    m.List(3).OfType<byte[]>().Select(b => Encoding.UTF8.GetString(b)).ToList());
            }).ToList();
            if (columns.Count != _leaves.Count)
            {
                throw new FormatException($"{name}: a row group has {columns.Count} columns; the schema has {_leaves.Count}");
            }
            _rowGroups.Add(new RowGroupMeta(rg.Long(3), columns));
        }
        Columns = _root.Children.Select(c => c.Name).ToList();
    }

    /// <summary>Opens a Parquet file from a seekable stream (the stream stays the caller's).</summary>
    public static ParquetReader Open(Stream stream, string name) => new(stream, name);

    /// <summary>Rows in the file.</summary>
    public long RowCount { get; }

    public int RowGroups => _rowGroups.Count;

    /// <summary>Rows in row group <paramref name="group"/>.</summary>
    public long RowGroupRows(int group) => _rowGroups[group].Rows;

    /// <summary>The top-level columns, in order.</summary>
    public IReadOnlyList<string> Columns { get; }

    /// <summary>Bytes of the file read so far (the footer, and the row groups up to the one being read).</summary>
    public long BytesRead => Interlocked.Read(ref _bytesRead);

    /// <summary>
    /// The records from <paramref name="start"/> on (whole row groups before it are not read), each a UTF-8 JSON object,
    /// with its ordinal. The bytes are valid until the next record is asked for.
    /// <paramref name="everyNthRowGroup"/> reads one row group in that many (for sampling).
    /// </summary>
    public IEnumerable<(ReadOnlyMemory<byte> Json, long Ordinal)> Records(long start = 0, int everyNthRowGroup = 1)
    {
        var buffer = new ArrayBufferWriter<byte>(1 << 12);
        var options = new JsonWriterOptions { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping, SkipValidation = true };
        using var writer = new Utf8JsonWriter(buffer, options);
        long first = 0;
        for (int g = 0; g < _rowGroups.Count; g++)
        {
            var rg = _rowGroups[g];
            long groupStart = first;
            first += rg.Rows;
            if (first <= start || (everyNthRowGroup > 1 && g % everyNthRowGroup != 0))
            {
                continue;
            }
            var readers = OpenRowGroup(rg);
            var assembler = new Assembler(readers, writer);
            for (long r = 0; r < rg.Rows; r++)
            {
                buffer.Clear();
                writer.Reset(buffer);
                assembler.Record(_root);
                writer.Flush();
                long ordinal = groupStart + r;
                if (ordinal < start)
                {
                    continue;
                }
                yield return (buffer.WrittenMemory, ordinal);
            }
        }
    }

    private ColumnReader[] OpenRowGroup(RowGroupMeta rg)
    {
        long from = rg.Columns.Min(c => c.Start);
        long to = rg.Columns.Max(c => c.Start + c.Compressed);
        var readers = new ColumnReader[rg.Columns.Count];
        if (to - from <= 512L << 20)
        {
            // The row group's chunks in one read: one request for a file on the Hub.
            byte[] all = ReadAt(from, checked((int)(to - from)));
            for (int i = 0; i < readers.Length; i++)
            {
                var c = rg.Columns[i];
                readers[i] = new ColumnReader(all, (int)(c.Start - from), (int)c.Compressed, c, _leaves[i], _name);
            }
        }
        else
        {
            for (int i = 0; i < readers.Length; i++)
            {
                var c = rg.Columns[i];
                readers[i] = new ColumnReader(ReadAt(c.Start, checked((int)c.Compressed)), 0, (int)c.Compressed, c, _leaves[i], _name);
            }
        }
        Interlocked.Exchange(ref _bytesRead, Math.Max(_bytesRead, to));
        return readers;
    }

    private byte[] ReadAt(long offset, int count)
    {
        byte[] bytes;
        switch (_stream)
        {
            case HttpRangeStream http:
                bytes = http.ReadAt(offset, count);
                break;
            case FileStream file:
                bytes = new byte[count];
                int total = 0;
                while (total < count)
                {
                    int n = RandomAccess.Read(file.SafeFileHandle, bytes.AsSpan(total), offset + total);
                    if (n <= 0)
                    {
                        throw new EndOfStreamException($"{_name} ends before byte {offset + count:N0}");
                    }
                    total += n;
                }
                break;
            default:
                lock (_stream)
                {
                    _stream.Position = offset;
                    bytes = new byte[count];
                    _stream.ReadExactly(bytes);
                }
                break;
        }
        return bytes;
    }

    public void Dispose()
    {
    }

    // ── schema ───────────────────────────────────────────────────────────

    private SchemaNode Build(List<TStruct> elements, ref int index, SchemaNode? parent)
    {
        var e = elements[index++];
        var node = new SchemaNode
        {
            Name = e.String(4) ?? "",
            Repetition = parent is null ? Required : (int)e.Long(3, Required),
            Type = e.LongOrNull(1) is { } t ? (int)t : null,
            TypeLength = (int)e.Long(2),
            Converted = e.LongOrNull(6) is { } ct ? (int)ct : null,
            Scale = (int)e.Long(7),
            Logical = e.Struct(10),
            Parent = parent,
        };
        node.MaxDef = (parent?.MaxDef ?? 0) + (parent is not null && node.Repetition != Required ? 1 : 0);
        node.MaxRep = (parent?.MaxRep ?? 0) + (node.Repetition == Repeated ? 1 : 0);
        int children = (int)e.Long(5);
        if (children == 0 && node.Type is not null)
        {
            node.LeafIndex = _leaves.Count;
            node.Leaves.Add(node.LeafIndex);
            node.Format = new LeafFormat(node);
            _leaves.Add(node);
            return node;
        }
        for (int i = 0; i < children; i++)
        {
            if (index >= elements.Count)
            {
                throw new FormatException($"{_name}: the Parquet schema ends early");
            }
            var child = Build(elements, ref index, node);
            node.Children.Add(child);
            node.Leaves.AddRange(child.Leaves);
        }
        if (node.Leaves.Count == 0 && parent is not null)
        {
            throw new FormatException($"{_name}: the Parquet group '{node.Name}' has no columns");
        }
        return node;
    }

    internal sealed class SchemaNode
    {
        public string Name = "";
        public int Repetition;
        public int? Type;
        public int TypeLength;
        public int? Converted;
        public int Scale;
        public TStruct? Logical;
        public SchemaNode? Parent;
        public int MaxDef, MaxRep;
        public int LeafIndex = -1;
        public readonly List<SchemaNode> Children = new();
        public readonly List<int> Leaves = new();
        public LeafFormat? Format;

        public bool IsLeaf => LeafIndex >= 0;
        public bool IsList => Converted == 3 || Logical?.Has(3) == true;
        public bool IsMap => Converted is 1 or 2 || Logical?.Has(2) == true;
    }

    private sealed record ColumnMeta(int Type, int Codec, long Values, long Start, long Compressed, List<string> Path);

    private sealed record RowGroupMeta(long Rows, List<ColumnMeta> Columns);

    // ── record assembly ──────────────────────────────────────────────────

    /// <summary>Puts a record back together from its columns' repetition and definition levels (Dremel).</summary>
    private sealed class Assembler(ColumnReader[] columns, Utf8JsonWriter w)
    {
        public void Record(SchemaNode root)
        {
            w.WriteStartObject();
            foreach (var child in root.Children)
            {
                w.WritePropertyName(child.Name);
                Field(child);
            }
            w.WriteEndObject();
        }

        private void Field(SchemaNode n)
        {
            if (n.Repetition == Repeated)
            {
                RepeatedField(n, () =>
                {
                    if (n.IsLeaf)
                    {
                        Leaf(n);
                    }
                    else
                    {
                        Struct(n);
                    }
                });
            }
            else
            {
                Value(n);
            }
        }

        private void Value(SchemaNode n)
        {
            if (n.Repetition == Optional && First(n).Def < n.MaxDef)
            {
                SkipAll(n);
                w.WriteNullValue();
                return;
            }
            if (n.IsLeaf)
            {
                Leaf(n);
            }
            else if ((n.IsList || n.IsMap) && n.Children.Count == 1 && n.Children[0].Repetition == Repeated)
            {
                var rep = n.Children[0];
                if (n.IsMap || rep.IsLeaf || rep.Children.Count > 1 || rep.Name == "array" || rep.Name == n.Name + "_tuple")
                {
                    // The repeated node is the element (a legacy two-level list, or a map's key_value).
                    RepeatedField(rep, () =>
                    {
                        if (rep.IsLeaf)
                        {
                            Leaf(rep);
                        }
                        else
                        {
                            Struct(rep);
                        }
                    });
                }
                else
                {
                    RepeatedField(rep, () => Field(rep.Children[0]));
                }
            }
            else
            {
                Struct(n);
            }
        }

        private void Struct(SchemaNode n)
        {
            w.WriteStartObject();
            foreach (var child in n.Children)
            {
                w.WritePropertyName(child.Name);
                Field(child);
            }
            w.WriteEndObject();
        }

        private void RepeatedField(SchemaNode rep, Action element)
        {
            if (First(rep).Def < rep.MaxDef)
            {
                SkipAll(rep);
                w.WriteStartArray();
                w.WriteEndArray();
                return;
            }
            w.WriteStartArray();
            while (true)
            {
                element();
                var next = columns[rep.Leaves[0]];
                if (!next.TryPeek(out int r, out _) || r != rep.MaxRep)
                {
                    break;
                }
            }
            w.WriteEndArray();
        }

        private void Leaf(SchemaNode n)
        {
            var c = columns[n.LeafIndex];
            c.Peek(out _, out int def);
            if (def == n.MaxDef)
            {
                c.WriteValue(w);
            }
            else
            {
                w.WriteNullValue();
            }
            c.Advance();
        }

        private (int Rep, int Def) First(SchemaNode n)
        {
            columns[n.Leaves[0]].Peek(out int rep, out int def);
            return (rep, def);
        }

        private void SkipAll(SchemaNode n)
        {
            foreach (int leaf in n.Leaves)
            {
                var c = columns[leaf];
                c.Peek(out _, out _);
                c.Advance();
            }
        }
    }

    // ── a column chunk ───────────────────────────────────────────────────

    private sealed class ColumnReader
    {
        private readonly byte[] _chunk;
        private readonly int _end;
        private readonly ColumnMeta _meta;
        private readonly SchemaNode _leaf;
        private readonly string _name;
        private int _pos;
        private long _valuesLeft;
        private Values? _dictionary;
        private int[] _rep = [];
        private int[] _def = [];
        private int _count;
        private int _at;
        private Values? _values;
        private int _valueAt;

        public ColumnReader(byte[] chunk, int offset, int length, ColumnMeta meta, SchemaNode leaf, string name)
        {
            _chunk = chunk;
            _pos = offset;
            _end = offset + length;
            _meta = meta;
            _leaf = leaf;
            _name = name;
            _valuesLeft = meta.Values;
        }

        public bool TryPeek(out int rep, out int def)
        {
            if (_at >= _count && !LoadPage())
            {
                rep = def = 0;
                return false;
            }
            rep = _leaf.MaxRep > 0 ? _rep[_at] : 0;
            def = _leaf.MaxDef > 0 ? _def[_at] : 0;
            return true;
        }

        public void Peek(out int rep, out int def)
        {
            if (!TryPeek(out rep, out def))
            {
                throw new FormatException($"{_name}: the column {string.Join('.', _meta.Path)} ends before its row group does");
            }
        }

        public void WriteValue(Utf8JsonWriter w) => _leaf.Format!.Write(w, _values!, _valueAt);

        public void Advance()
        {
            int def = _leaf.MaxDef > 0 ? _def[_at] : 0;
            if (def == _leaf.MaxDef)
            {
                _valueAt++;
            }
            _at++;
        }

        private bool LoadPage()
        {
            while (_valuesLeft > 0 && _pos < _end)
            {
                var reader = new ThriftReader(_chunk.AsSpan(0, _end), _pos);
                var header = reader.ReadStruct();
                _pos = reader.Position;
                int type = (int)header.Long(1);
                int uncompressed = (int)header.Long(2);
                int compressed = (int)header.Long(3);
                if (compressed < 0 || _pos + compressed > _end)
                {
                    throw new FormatException($"{_name}: a page of {string.Join('.', _meta.Path)} runs past its column chunk");
                }
                var payload = _chunk.AsSpan(_pos, compressed);
                _pos += compressed;
                switch (type)
                {
                    case 2:
                    {
                        var dh = header.Struct(7) ?? throw new FormatException($"{_name}: a dictionary page has no header");
                        var data = ParquetCodecs.Decompress(_meta.Codec, payload, uncompressed);
                        _dictionary = Encodings.Plain(_meta.Type, data, (int)dh.Long(1), _leaf.TypeLength, out _);
                        continue;
                    }
                    case 0:
                    {
                        var dh = header.Struct(5) ?? throw new FormatException($"{_name}: a data page has no header");
                        int n = (int)dh.Long(1);
                        var data = ParquetCodecs.Decompress(_meta.Codec, payload, uncompressed);
                        int p = 0;
                        _rep = Levels(data, ref p, _leaf.MaxRep, n, prefixed: true);
                        _def = Levels(data, ref p, _leaf.MaxDef, n, prefixed: true);
                        Start(n, (int)dh.Long(2), data.AsSpan(p));
                        return true;
                    }
                    case 3:
                    {
                        var dh = header.Struct(8) ?? throw new FormatException($"{_name}: a data page has no header");
                        int n = (int)dh.Long(1);
                        int defLength = (int)dh.Long(5), repLength = (int)dh.Long(6);
                        int p = 0;
                        _rep = _leaf.MaxRep > 0 ? Encodings.Hybrid(payload[..repLength], BitWidth(_leaf.MaxRep), n) : [];
                        _def = _leaf.MaxDef > 0 ? Encodings.Hybrid(payload.Slice(repLength, defLength), BitWidth(_leaf.MaxDef), n) : [];
                        p = repLength + defLength;
                        var values = payload[p..];
                        byte[] data = dh.Bool(7, true) && _meta.Codec != ParquetCodecs.Uncompressed
                            ? ParquetCodecs.Decompress(_meta.Codec, values, uncompressed - p)
                            : values.ToArray();
                        Start(n, (int)dh.Long(4), data);
                        return true;
                    }
                    default:
                        continue;   // an index page
                }
            }
            return false;
        }

        private void Start(int n, int encoding, ReadOnlySpan<byte> data)
        {
            int present = n;
            if (_leaf.MaxDef > 0)
            {
                present = 0;
                for (int i = 0; i < n; i++)
                {
                    if (_def[i] == _leaf.MaxDef)
                    {
                        present++;
                    }
                }
            }
            _values = encoding switch
            {
                2 or 8 => Dictionary(data, present),
                _ => Encodings.Decode(encoding, _meta.Type, data, present, _leaf.TypeLength),
            };
            _count = n;
            _at = 0;
            _valueAt = 0;
            _valuesLeft -= n;
        }

        private Values Dictionary(ReadOnlySpan<byte> data, int present)
        {
            var dict = _dictionary ?? throw new FormatException($"{_name}: {string.Join('.', _meta.Path)} uses a dictionary it does not have");
            if (present == 0)
            {
                return new DictionaryValues(dict, []);
            }
            int width = data[0];
            var indices = Encodings.Hybrid(data[1..], width, present);
            foreach (int i in indices)
            {
                if ((uint)i >= (uint)dict.Count)
                {
                    throw new FormatException($"{_name}: {string.Join('.', _meta.Path)} indexes past its dictionary");
                }
            }
            return new DictionaryValues(dict, indices);
        }

        private int[] Levels(byte[] data, ref int p, int max, int n, bool prefixed)
        {
            if (max == 0)
            {
                return [];
            }
            int length = prefixed ? BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(p, 4)) : data.Length - p;
            if (prefixed)
            {
                p += 4;
            }
            var levels = Encodings.Hybrid(data.AsSpan(p, length), BitWidth(max), n);
            p += length;
            return levels;
        }

        private static int BitWidth(int max) => 32 - BitOperations.LeadingZeroCount((uint)max);
    }
}

// ── values ───────────────────────────────────────────────────────────────

/// <summary>A page's (or a dictionary's) values, held as integers, floating-point numbers or byte strings.</summary>
internal abstract class Values
{
    public abstract int Count { get; }
    public virtual long Long(int i) => throw new InvalidOperationException();
    public virtual double Double(int i) => throw new InvalidOperationException();
    public virtual ReadOnlySpan<byte> Bytes(int i) => throw new InvalidOperationException();
}

internal sealed class LongValues(long[] values) : Values
{
    public override int Count => values.Length;
    public override long Long(int i) => values[i];
}

internal sealed class DoubleValues(double[] values) : Values
{
    public override int Count => values.Length;
    public override double Double(int i) => values[i];
}

internal sealed class BytesValues(byte[] data, int[] starts, int[] lengths) : Values
{
    public override int Count => starts.Length;
    public override ReadOnlySpan<byte> Bytes(int i) => data.AsSpan(starts[i], lengths[i]);
}

internal sealed class DictionaryValues(Values dictionary, int[] indices) : Values
{
    public override int Count => indices.Length;
    public override long Long(int i) => dictionary.Long(indices[i]);
    public override double Double(int i) => dictionary.Double(indices[i]);
    public override ReadOnlySpan<byte> Bytes(int i) => dictionary.Bytes(indices[i]);
}

/// <summary>How one leaf column's values are written as JSON, from its physical and logical types.</summary>
internal sealed class LeafFormat
{
    private enum Kind { Bool, Int, UInt32, UInt64, Float, Text, Binary, Decimal, DecimalBytes, Date, Time, Timestamp, Int96, Uuid, Float16 }

    private readonly Kind _kind;
    private readonly int _scale;
    private long _ticksPer = 1;
    private long _divide = 1;
    private readonly bool _utc;

    internal LeafFormat(ParquetReader.SchemaNode n)
    {
        var logical = n.Logical;
        int? converted = n.Converted;
        _scale = logical?.Struct(5) is { } dec ? (int)dec.Long(1) : n.Scale;
        bool isDecimal = converted == 5 || logical?.Has(5) == true;
        switch (n.Type)
        {
            case 0:
                _kind = Kind.Bool;
                break;
            case 1:
            case 2:
                if (isDecimal)
                {
                    _kind = Kind.Decimal;
                }
                else if (converted == 6 || logical?.Has(6) == true)
                {
                    _kind = Kind.Date;
                }
                else if (logical?.Struct(8) is { } ts || converted is 9 or 10)
                {
                    _kind = Kind.Timestamp;
                    SetUnit(logical?.Struct(8)?.Struct(2), converted == 9 ? 1 : 2);
                    _utc = logical?.Struct(8)?.Bool(1, true) ?? true;
                }
                else if (logical?.Struct(7) is not null || converted is 7 or 8)
                {
                    _kind = Kind.Time;
                    SetUnit(logical?.Struct(7)?.Struct(2), converted == 7 ? 1 : 2);
                }
                else if (converted is 11 or 12 or 13 || (logical?.Struct(10) is { } it1 && !it1.Bool(2, true) && n.Type == 1))
                {
                    _kind = Kind.UInt32;
                }
                else if (converted == 14 || (logical?.Struct(10) is { } it2 && !it2.Bool(2, true) && n.Type == 2))
                {
                    _kind = Kind.UInt64;
                }
                else
                {
                    _kind = Kind.Int;
                }
                break;
            case 3:
                _kind = Kind.Int96;
                break;
            case 4:
            case 5:
                _kind = Kind.Float;
                break;
            case 6:
                _kind = isDecimal ? Kind.DecimalBytes
                    : converted is 0 or 4 or 19 || logical?.Has(1) == true || logical?.Has(4) == true || logical?.Has(12) == true ? Kind.Text
                    : Kind.Binary;
                break;
            default:
                _kind = isDecimal ? Kind.DecimalBytes
                    : logical?.Has(14) == true && n.TypeLength == 16 ? Kind.Uuid
                    : logical?.Has(15) == true && n.TypeLength == 2 ? Kind.Float16
                    : Kind.Binary;
                break;
        }
    }

    /// <summary>A time unit: millis (ticks ×10,000), micros (×10) or nanos (÷100).</summary>
    private void SetUnit(TStruct? unit, int fallback)
    {
        int u = unit is null ? fallback : unit.Has(1) ? 1 : unit.Has(2) ? 2 : 3;
        if (u == 1)
        {
            _ticksPer = 10_000;
        }
        else if (u == 2)
        {
            _ticksPer = 10;
        }
        else
        {
            _divide = 100;
        }
    }

    public void Write(Utf8JsonWriter w, Values v, int i)
    {
        switch (_kind)
        {
            case Kind.Bool:
                w.WriteBooleanValue(v.Long(i) != 0);
                break;
            case Kind.Int:
                w.WriteNumberValue(v.Long(i));
                break;
            case Kind.UInt32:
                w.WriteNumberValue((uint)v.Long(i));
                break;
            case Kind.UInt64:
                w.WriteNumberValue((ulong)v.Long(i));
                break;
            case Kind.Float:
                double d = v.Double(i);
                if (double.IsFinite(d))
                {
                    w.WriteNumberValue(d);
                }
                else
                {
                    w.WriteStringValue(d.ToString(CultureInfo.InvariantCulture));
                }
                break;
            case Kind.Text:
                Text(w, v.Bytes(i));
                break;
            case Kind.Binary:
                var bytes = v.Bytes(i);
                if (System.Text.Unicode.Utf8.IsValid(bytes))
                {
                    w.WriteStringValue(bytes);
                }
                else
                {
                    w.WriteBase64StringValue(bytes);
                }
                break;
            case Kind.Decimal:
                w.WriteRawValue(DecimalText(new BigInteger(v.Long(i)), _scale), skipInputValidation: true);
                break;
            case Kind.DecimalBytes:
                w.WriteRawValue(DecimalText(new BigInteger(v.Bytes(i), isUnsigned: false, isBigEndian: true), _scale), skipInputValidation: true);
                break;
            case Kind.Date:
                long days = v.Long(i);
                if (days is > -719_162 and < 2_932_896)
                {
                    w.WriteStringValue(DateTime.UnixEpoch.AddDays(days).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture));
                }
                else
                {
                    w.WriteNumberValue(days);
                }
                break;
            case Kind.Time:
                long t = v.Long(i) * _ticksPer / _divide;
                w.WriteStringValue(t is >= 0 and < TimeSpan.TicksPerDay
                    ? new TimeSpan(t).ToString(@"hh\:mm\:ss\.FFFFFFF", CultureInfo.InvariantCulture).TrimEnd('.')
                    : t.ToString(CultureInfo.InvariantCulture));
                break;
            case Kind.Timestamp:
                Timestamp(w, v.Long(i), _utc);
                break;
            case Kind.Int96:
            {
                var b = v.Bytes(i);
                long nanos = BinaryPrimitives.ReadInt64LittleEndian(b[..8]);
                int julian = BinaryPrimitives.ReadInt32LittleEndian(b.Slice(8, 4));
                long ticks = (julian - 2_440_588L) * TimeSpan.TicksPerDay + nanos / 100;
                WriteTicks(w, ticks, utc: true, raw: nanos);
                break;
            }
            case Kind.Uuid:
                w.WriteStringValue(new Guid(v.Bytes(i), bigEndian: true).ToString());
                break;
            case Kind.Float16:
                w.WriteNumberValue((double)BinaryPrimitives.ReadHalfLittleEndian(v.Bytes(i)));
                break;
        }
    }

    private void Timestamp(Utf8JsonWriter w, long value, bool utc)
    {
        long ticks;
        try
        {
            ticks = _divide > 1 ? value / _divide : checked(value * _ticksPer);
        }
        catch (OverflowException)
        {
            w.WriteNumberValue(value);
            return;
        }
        WriteTicks(w, ticks, utc, value);
    }

    private static void WriteTicks(Utf8JsonWriter w, long unixTicks, bool utc, long raw)
    {
        long ticks = DateTime.UnixEpoch.Ticks + unixTicks;
        if (ticks < DateTime.MinValue.Ticks || ticks > DateTime.MaxValue.Ticks)
        {
            w.WriteNumberValue(raw);
            return;
        }
        w.WriteStringValue(new DateTime(ticks, DateTimeKind.Utc).ToString("yyyy-MM-ddTHH:mm:ss.FFFFFFF", CultureInfo.InvariantCulture).TrimEnd('.') + (utc ? "Z" : ""));
    }

    private static void Text(Utf8JsonWriter w, ReadOnlySpan<byte> bytes)
    {
        if (System.Text.Unicode.Utf8.IsValid(bytes))
        {
            w.WriteStringValue(bytes);
        }
        else
        {
            w.WriteStringValue(Encoding.UTF8.GetString(bytes));
        }
    }

    internal static string DecimalText(BigInteger unscaled, int scale)
    {
        bool negative = unscaled.Sign < 0;
        string digits = BigInteger.Abs(unscaled).ToString(CultureInfo.InvariantCulture);
        if (scale > 0)
        {
            digits = digits.PadLeft(scale + 1, '0');
            digits = digits[..^scale] + "." + digits[^scale..];
        }
        else if (scale < 0)
        {
            digits += new string('0', -scale);
        }
        return negative ? "-" + digits : digits;
    }
}

// ── encodings ────────────────────────────────────────────────────────────

internal static class Encodings
{
    private const int Boolean = 0, Int32 = 1, Int64 = 2, Int96 = 3, Float = 4, Double = 5, ByteArray = 6, Fixed = 7;

    public static Values Decode(int encoding, int type, ReadOnlySpan<byte> data, int count, int typeLength) => encoding switch
    {
        0 => Plain(type, data, count, typeLength, out _),
        3 when type == Boolean => Booleans(data, count),
        5 => DeltaNumbers(type, data, count),
        6 => DeltaLengthByteArray(data, count, out _),
        7 => DeltaByteArray(data, count),
        9 => ByteStreamSplit(type, data, count, typeLength),
        _ => throw new NotSupportedException($"Parquet encoding {encoding} is not one this reads"),
    };

    public static Values Plain(int type, ReadOnlySpan<byte> data, int count, int typeLength, out int consumed)
    {
        switch (type)
        {
            case Boolean:
            {
                var v = new long[count];
                for (int i = 0; i < count; i++)
                {
                    v[i] = (data[i >> 3] >> (i & 7)) & 1;
                }
                consumed = (count + 7) / 8;
                return new LongValues(v);
            }
            case Int32:
            {
                Need(data, count * 4L);
                var v = new long[count];
                for (int i = 0; i < count; i++)
                {
                    v[i] = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(i * 4, 4));
                }
                consumed = count * 4;
                return new LongValues(v);
            }
            case Int64:
            {
                Need(data, count * 8L);
                var v = new long[count];
                for (int i = 0; i < count; i++)
                {
                    v[i] = BinaryPrimitives.ReadInt64LittleEndian(data.Slice(i * 8, 8));
                }
                consumed = count * 8;
                return new LongValues(v);
            }
            case Float:
            {
                Need(data, count * 4L);
                var v = new double[count];
                for (int i = 0; i < count; i++)
                {
                    v[i] = BinaryPrimitives.ReadSingleLittleEndian(data.Slice(i * 4, 4));
                }
                consumed = count * 4;
                return new DoubleValues(v);
            }
            case Double:
            {
                Need(data, count * 8L);
                var v = new double[count];
                for (int i = 0; i < count; i++)
                {
                    v[i] = BinaryPrimitives.ReadDoubleLittleEndian(data.Slice(i * 8, 8));
                }
                consumed = count * 8;
                return new DoubleValues(v);
            }
            case Int96:
            case Fixed:
            {
                int width = type == Int96 ? 12 : typeLength;
                Need(data, (long)count * width);
                var starts = new int[count];
                var lengths = new int[count];
                for (int i = 0; i < count; i++)
                {
                    starts[i] = i * width;
                    lengths[i] = width;
                }
                consumed = count * width;
                return new BytesValues(data[..consumed].ToArray(), starts, lengths);
            }
            case ByteArray:
            {
                var starts = new int[count];
                var lengths = new int[count];
                int p = 0;
                for (int i = 0; i < count; i++)
                {
                    Need(data, p + 4L);
                    int len = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(p, 4));
                    p += 4;
                    if (len < 0)
                    {
                        throw new FormatException("a Parquet byte array has a negative length");
                    }
                    Need(data, (long)p + len);
                    starts[i] = p;
                    lengths[i] = len;
                    p += len;
                }
                consumed = p;
                return new BytesValues(data[..p].ToArray(), starts, lengths);
            }
            default:
                throw new FormatException($"Parquet physical type {type} is not one this reads");
        }
    }

    private static void Need(ReadOnlySpan<byte> data, long bytes)
    {
        if (bytes > data.Length)
        {
            throw new FormatException("a Parquet page holds fewer values than it says");
        }
    }

    private static Values Booleans(ReadOnlySpan<byte> data, int count)
    {
        int length = BinaryPrimitives.ReadInt32LittleEndian(data[..4]);
        var bits = Hybrid(data.Slice(4, length), 1, count);
        return new LongValues(bits.Select(b => (long)b).ToArray());
    }

    /// <summary>The RLE / bit-packing hybrid: <paramref name="count"/> values of <paramref name="width"/> bits.</summary>
    public static int[] Hybrid(ReadOnlySpan<byte> data, int width, int count)
    {
        var output = new int[count];
        if (width == 0 || count == 0)
        {
            return output;
        }
        int bytesWide = (width + 7) / 8;
        int pos = 0, o = 0;
        while (o < count)
        {
            if (pos >= data.Length)
            {
                throw new FormatException("Parquet levels or indices end early");
            }
            uint header = (uint)Varint(data, ref pos);
            if ((header & 1) == 0)
            {
                int run = (int)(header >> 1);
                int value = 0;
                for (int b = 0; b < bytesWide; b++)
                {
                    value |= data[pos++] << (8 * b);
                }
                int n = Math.Min(run, count - o);
                output.AsSpan(o, n).Fill(value);
                o += n;
            }
            else
            {
                int values = (int)(header >> 1) * 8;
                int bytes = (int)(header >> 1) * width;
                var group = data.Slice(pos, Math.Min(bytes, data.Length - pos));
                int n = Math.Min(values, count - o);
                for (int i = 0; i < n; i++)
                {
                    output[o + i] = (int)ReadBits(group, (long)i * width, width);
                }
                o += n;
                pos += bytes;
            }
        }
        return output;
    }

    private static ulong ReadBits(ReadOnlySpan<byte> data, long bit, int width)
    {
        ulong value = 0;
        int got = 0;
        while (got < width)
        {
            long index = bit >> 3;
            int offset = (int)(bit & 7);
            int take = Math.Min(8 - offset, width - got);
            ulong b = index < data.Length ? data[(int)index] : 0UL;
            value |= ((b >> offset) & ((1UL << take) - 1)) << got;
            got += take;
            bit += take;
        }
        return value;
    }

    private static ulong Varint(ReadOnlySpan<byte> data, ref int pos)
    {
        ulong result = 0;
        for (int shift = 0; shift < 64; shift += 7)
        {
            byte b = data[pos++];
            result |= (ulong)(b & 0x7f) << shift;
            if ((b & 0x80) == 0)
            {
                return result;
            }
        }
        throw new FormatException("a Parquet varint runs past 64 bits");
    }

    private static long ZigZag(ReadOnlySpan<byte> data, ref int pos)
    {
        ulong v = Varint(data, ref pos);
        return (long)(v >> 1) ^ -(long)(v & 1);
    }

    /// <summary>DELTA_BINARY_PACKED: the values, and where the encoding ends.</summary>
    private static long[] Delta(ReadOnlySpan<byte> data, ref int pos)
    {
        int blockSize = (int)Varint(data, ref pos);
        int miniblocks = (int)Varint(data, ref pos);
        int total = (int)Varint(data, ref pos);
        long value = ZigZag(data, ref pos);
        var values = new long[total];
        if (total == 0)
        {
            return values;
        }
        if (miniblocks <= 0 || blockSize % miniblocks != 0)
        {
            throw new FormatException("a Parquet delta encoding is damaged");
        }
        int perMini = blockSize / miniblocks;
        values[0] = value;
        int n = 1;
        while (n < total)
        {
            long minDelta = ZigZag(data, ref pos);
            var widths = data.Slice(pos, miniblocks);
            pos += miniblocks;
            for (int m = 0; m < miniblocks && n < total; m++)
            {
                int width = widths[m];
                var mini = data.Slice(pos, Math.Min(perMini * width / 8, data.Length - pos));
                for (int i = 0; i < perMini && n < total; i++)
                {
                    value = unchecked(value + minDelta + (long)ReadBits(mini, (long)i * width, width));
                    values[n++] = value;
                }
                pos += perMini * width / 8;
            }
        }
        return values;
    }

    private static Values DeltaNumbers(int type, ReadOnlySpan<byte> data, int count)
    {
        int pos = 0;
        var v = Delta(data, ref pos);
        if (type == Int32)
        {
            for (int i = 0; i < v.Length; i++)
            {
                v[i] = (int)v[i];
            }
        }
        return new LongValues(v.Length == count ? v : v[..Math.Min(count, v.Length)]);
    }

    private static Values DeltaLengthByteArray(ReadOnlySpan<byte> data, int count, out int consumed)
    {
        int pos = 0;
        var lengths = Delta(data, ref pos);
        var starts = new int[lengths.Length];
        var lens = new int[lengths.Length];
        int p = pos;
        for (int i = 0; i < lengths.Length; i++)
        {
            starts[i] = p - pos;
            lens[i] = (int)lengths[i];
            p += lens[i];
        }
        Need(data, p);
        consumed = p;
        return new BytesValues(data[pos..p].ToArray(), starts, lens);
    }

    private static Values DeltaByteArray(ReadOnlySpan<byte> data, int count)
    {
        int pos = 0;
        var prefixes = Delta(data, ref pos);
        var suffixes = (BytesValues)DeltaLengthByteArray(data[pos..], count, out _);
        var output = new MemoryStream();
        var starts = new int[prefixes.Length];
        var lengths = new int[prefixes.Length];
        byte[] previous = [];
        for (int i = 0; i < prefixes.Length; i++)
        {
            int prefix = (int)prefixes[i];
            var suffix = suffixes.Bytes(i);
            var value = new byte[prefix + suffix.Length];
            previous.AsSpan(0, prefix).CopyTo(value);
            suffix.CopyTo(value.AsSpan(prefix));
            starts[i] = (int)output.Length;
            lengths[i] = value.Length;
            output.Write(value);
            previous = value;
        }
        return new BytesValues(output.ToArray(), starts, lengths);
    }

    private static Values ByteStreamSplit(int type, ReadOnlySpan<byte> data, int count, int typeLength)
    {
        int width = type switch { Float or Int32 => 4, Double or Int64 => 8, _ => typeLength };
        Need(data, (long)width * count);
        var joined = new byte[width * count];
        for (int i = 0; i < count; i++)
        {
            for (int b = 0; b < width; b++)
            {
                joined[i * width + b] = data[b * count + i];
            }
        }
        return Plain(type, joined, count, typeLength, out _);
    }
}
