using System.Buffers.Binary;
using System.IO.Compression;

namespace Amql.Hf.Parquet;

/// <summary>Parquet's compression codecs, decompressing a page whose decompressed size the page header gives.</summary>
internal static class ParquetCodecs
{
    public const int Uncompressed = 0, Snappy = 1, Gzip = 2, Lzo = 3, Brotli = 4, Lz4 = 5, Zstd = 6, Lz4Raw = 7;

    public static string Name(int codec) => codec switch
    {
        Uncompressed => "uncompressed",
        Snappy => "snappy",
        Gzip => "gzip",
        Lzo => "lzo",
        Brotli => "brotli",
        Lz4 => "lz4 (hadoop)",
        Zstd => "zstd",
        Lz4Raw => "lz4",
        _ => $"codec {codec}",
    };

    public static byte[] Decompress(int codec, ReadOnlySpan<byte> source, int size)
    {
        switch (codec)
        {
            case Uncompressed:
                return source.ToArray();
            case Snappy:
                return SnappyDecompress(source, size);
            case Gzip:
                return ReadAll(new GZipStream(new MemoryStream(source.ToArray()), CompressionMode.Decompress), size);
            case Brotli:
            {
                var output = new byte[size];
                if (!BrotliDecoder.TryDecompress(source, output, out int written) || written != size)
                {
                    throw new InvalidDataException("a Brotli page of the Parquet file does not decompress");
                }
                return output;
            }
            case Zstd:
                return ReadAll(new ZstandardStream(new MemoryStream(source.ToArray()), CompressionMode.Decompress), size);
            case Lz4Raw:
                return Lz4Decompress(source, size);
            case Lz4:
                return Lz4Hadoop(source, size);
            default:
                throw new NotSupportedException($"the Parquet file is compressed with {Name(codec)}, which this does not read");
        }
    }

    private static byte[] ReadAll(Stream stream, int size)
    {
        using (stream)
        {
            var output = new byte[size];
            int total = 0;
            while (total < size)
            {
                int n = stream.Read(output, total, size - total);
                if (n <= 0)
                {
                    break;
                }
                total += n;
            }
            if (total != size)
            {
                throw new InvalidDataException($"a page of the Parquet file decompresses to {total} bytes, not {size}");
            }
            return output;
        }
    }

    /// <summary>Snappy's raw format: the length, then literals and copies.</summary>
    internal static byte[] SnappyDecompress(ReadOnlySpan<byte> src, int size)
    {
        int pos = 0;
        ulong length = 0;
        for (int shift = 0; ; shift += 7)
        {
            if (pos >= src.Length || shift > 35)
            {
                throw new InvalidDataException("a Snappy page of the Parquet file is damaged");
            }
            byte b = src[pos++];
            length |= (ulong)(b & 0x7f) << shift;
            if ((b & 0x80) == 0)
            {
                break;
            }
        }
        if ((long)length != size && size >= 0)
        {
            throw new InvalidDataException($"a Snappy page of the Parquet file holds {length} bytes, not {size}");
        }
        var dst = new byte[length];
        int d = 0;
        while (pos < src.Length)
        {
            byte tag = src[pos++];
            int kind = tag & 3;
            if (kind == 0)
            {
                int len = tag >> 2;
                if (len >= 60)
                {
                    int extra = len - 59;
                    len = 0;
                    for (int i = 0; i < extra; i++)
                    {
                        len |= src[pos++] << (8 * i);
                    }
                }
                len++;
                if (pos + len > src.Length || d + len > dst.Length)
                {
                    throw new InvalidDataException("a Snappy page of the Parquet file is damaged");
                }
                src.Slice(pos, len).CopyTo(dst.AsSpan(d));
                pos += len;
                d += len;
                continue;
            }
            int copyLen, offset;
            if (kind == 1)
            {
                copyLen = ((tag >> 2) & 7) + 4;
                offset = ((tag >> 5) << 8) | src[pos++];
            }
            else if (kind == 2)
            {
                copyLen = (tag >> 2) + 1;
                offset = BinaryPrimitives.ReadUInt16LittleEndian(src.Slice(pos, 2));
                pos += 2;
            }
            else
            {
                copyLen = (tag >> 2) + 1;
                offset = BinaryPrimitives.ReadInt32LittleEndian(src.Slice(pos, 4));
                pos += 4;
            }
            Copy(dst, ref d, offset, copyLen, "Snappy");
        }
        if (d != dst.Length)
        {
            throw new InvalidDataException("a Snappy page of the Parquet file is shorter than it says");
        }
        return dst;
    }

    private static void Copy(byte[] dst, ref int d, int offset, int length, string codec)
    {
        if (offset <= 0 || offset > d || d + length > dst.Length)
        {
            throw new InvalidDataException($"a {codec} page of the Parquet file is damaged");
        }
        int from = d - offset;
        // Overlapping copies repeat what was just written.
        for (int i = 0; i < length; i++)
        {
            dst[d++] = dst[from + i];
        }
    }

    /// <summary>An LZ4 block.</summary>
    internal static byte[] Lz4Decompress(ReadOnlySpan<byte> src, int size)
    {
        var dst = new byte[size];
        int d = Lz4Block(src, dst, 0);
        if (d != size)
        {
            throw new InvalidDataException($"an LZ4 page of the Parquet file decompresses to {d} bytes, not {size}");
        }
        return dst;
    }

    private static int Lz4Block(ReadOnlySpan<byte> src, byte[] dst, int d)
    {
        int pos = 0;
        while (pos < src.Length)
        {
            byte token = src[pos++];
            int literal = token >> 4;
            if (literal == 15)
            {
                byte b;
                do
                {
                    b = src[pos++];
                    literal += b;
                }
                while (b == 255);
            }
            if (pos + literal > src.Length || d + literal > dst.Length)
            {
                throw new InvalidDataException("an LZ4 page of the Parquet file is damaged");
            }
            src.Slice(pos, literal).CopyTo(dst.AsSpan(d));
            pos += literal;
            d += literal;
            if (pos >= src.Length)
            {
                break;  // the last sequence has no match
            }
            int offset = src[pos] | (src[pos + 1] << 8);
            pos += 2;
            int match = token & 15;
            if (match == 15)
            {
                byte b;
                do
                {
                    b = src[pos++];
                    match += b;
                }
                while (b == 255);
            }
            Copy(dst, ref d, offset, match + 4, "LZ4");
        }
        return d;
    }

    /// <summary>The old LZ4 codec: Hadoop's framing (big-endian sizes) around LZ4 blocks, or a bare block.</summary>
    private static byte[] Lz4Hadoop(ReadOnlySpan<byte> src, int size)
    {
        var dst = new byte[size];
        int pos = 0, d = 0;
        try
        {
            while (pos + 8 <= src.Length && d < size)
            {
                int raw = BinaryPrimitives.ReadInt32BigEndian(src.Slice(pos, 4));
                int compressed = BinaryPrimitives.ReadInt32BigEndian(src.Slice(pos + 4, 4));
                pos += 8;
                if (raw < 0 || compressed < 0 || pos + compressed > src.Length)
                {
                    throw new InvalidDataException("not hadoop framing");
                }
                int end = Lz4Block(src.Slice(pos, compressed), dst, d);
                if (end - d != raw)
                {
                    throw new InvalidDataException("not hadoop framing");
                }
                d = end;
                pos += compressed;
            }
            if (d == size && pos == src.Length)
            {
                return dst;
            }
        }
        catch (Exception e) when (e is InvalidDataException or IndexOutOfRangeException or ArgumentOutOfRangeException)
        {
        }
        return Lz4Decompress(src, size);
    }
}
