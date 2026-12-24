using System.Buffers.Binary;
using System.Text;

namespace Amql.Hf.Parquet;

/// <summary>A Thrift struct read with the compact protocol: its fields by id. Values are <see cref="bool"/>,
/// <see cref="long"/> (every integer width), <see cref="double"/>, <see cref="byte"/>[] (binary and strings),
/// <see cref="List{T}"/> of values, or another <see cref="TStruct"/>.</summary>
internal sealed class TStruct
{
    public Dictionary<short, object> Fields { get; } = new();

    public bool Has(short id) => Fields.ContainsKey(id);

    public long Long(short id, long fallback = 0) => Fields.TryGetValue(id, out var v) && v is long l ? l : fallback;

    public long? LongOrNull(short id) => Fields.TryGetValue(id, out var v) && v is long l ? l : null;

    public bool Bool(short id, bool fallback = false) => Fields.TryGetValue(id, out var v) && v is bool b ? b : fallback;

    public string? String(short id) => Fields.TryGetValue(id, out var v) && v is byte[] b ? Encoding.UTF8.GetString(b) : null;

    public TStruct? Struct(short id) => Fields.TryGetValue(id, out var v) ? v as TStruct : null;

    public List<object> List(short id) => Fields.TryGetValue(id, out var v) && v is List<object> l ? l : [];
}

/// <summary>Reads Thrift's compact protocol from a buffer (Parquet's footer and page headers).</summary>
internal ref struct ThriftReader
{
    private readonly ReadOnlySpan<byte> _data;

    public ThriftReader(ReadOnlySpan<byte> data, int position = 0)
    {
        _data = data;
        Position = position;
    }

    public int Position { get; private set; }

    private byte Byte()
    {
        if (Position >= _data.Length)
        {
            throw new FormatException("the Parquet metadata ends in the middle of a value");
        }
        return _data[Position++];
    }

    private ulong Varint()
    {
        ulong result = 0;
        for (int shift = 0; shift < 64; shift += 7)
        {
            byte b = Byte();
            result |= (ulong)(b & 0x7f) << shift;
            if ((b & 0x80) == 0)
            {
                return result;
            }
        }
        throw new FormatException("a Parquet varint runs past 64 bits");
    }

    private long ZigZag()
    {
        ulong v = Varint();
        return (long)(v >> 1) ^ -(long)(v & 1);
    }

    public TStruct ReadStruct(int depth = 0)
    {
        if (depth > 64)
        {
            throw new FormatException("the Parquet metadata nests too deeply");
        }
        var s = new TStruct();
        short last = 0;
        while (true)
        {
            byte header = Byte();
            if (header == 0)
            {
                return s;
            }
            int type = header & 0x0f;
            int delta = header >> 4;
            short id = delta == 0 ? (short)ZigZag() : (short)(last + delta);
            last = id;
            s.Fields[id] = type switch
            {
                1 => true,
                2 => false,
                _ => Value(type, depth),
            };
        }
    }

    private object Value(int type, int depth)
    {
        switch (type)
        {
            case 1:
                return true;
            case 2:
                return false;
            case 3:
                return (long)(sbyte)Byte();
            case 4:
            case 5:
            case 6:
                return ZigZag();
            case 7:
                if (Position + 8 > _data.Length)
                {
                    throw new FormatException("the Parquet metadata ends in the middle of a value");
                }
                double d = BinaryPrimitives.ReadDoubleLittleEndian(_data.Slice(Position, 8));
                Position += 8;
                return d;
            case 8:
                int length = checked((int)Varint());
                if (Position + length > _data.Length)
                {
                    throw new FormatException("the Parquet metadata ends in the middle of a value");
                }
                var bytes = _data.Slice(Position, length).ToArray();
                Position += length;
                return bytes;
            case 9:
            case 10:
            {
                byte h = Byte();
                int size = h >> 4;
                int element = h & 0x0f;
                if (size == 15)
                {
                    size = checked((int)Varint());
                }
                var list = new List<object>(Math.Min(size, 1 << 16));
                for (int i = 0; i < size; i++)
                {
                    // In a list a boolean is a byte of its own.
                    list.Add(element is 1 or 2 ? Byte() == 1 : Value(element, depth + 1));
                }
                return list;
            }
            case 11:
            {
                int size = checked((int)Varint());
                var list = new List<object>();
                if (size > 0)
                {
                    byte kv = Byte();
                    for (int i = 0; i < size; i++)
                    {
                        list.Add(Value(kv >> 4, depth + 1));
                        list.Add(Value(kv & 0x0f, depth + 1));
                    }
                }
                return list;
            }
            case 12:
                return ReadStruct(depth + 1);
            default:
                throw new FormatException($"the Parquet metadata holds an unknown Thrift type {type}");
        }
    }
}
