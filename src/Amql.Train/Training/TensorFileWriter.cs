using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Train;

/// <summary>
/// Writes an F32 safetensors file one tensor at a time, so a checkpoint of
/// several GiB never has to sit in memory whole: the header is written from the
/// names and shapes first, then each tensor's values as they are fetched.
/// </summary>
public static class TensorFileWriter
{
    public sealed record Entry(string Name, long[] Shape, Func<float[]> Values)
    {
        /// <summary>Raw bytes instead of f32 values (dtype U8, the shape their count): packed state such as NVFP4 codes
        /// or compact moments.</summary>
        public Func<byte[]>? Bytes { get; init; }

        public static Entry U8(string name, long bytes, Func<byte[]> values) => new(name, [bytes], () => []) { Bytes = values };
    }

    public static void Write(string path, IReadOnlyList<Entry> entries, IReadOnlyDictionary<string, string>? metadata = null)
    {
        using var file = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
        Emit(entries, metadata, file.Write);
        file.Flush(flushToDisk: true);
    }

    internal delegate void WriteBytes(ReadOnlySpan<byte> bytes);

    internal static void Emit(IReadOnlyList<Entry> entries, IReadOnlyDictionary<string, string>? metadata, WriteBytes write)
    {
        var header = new JsonObject();
        if (metadata is not null)
        {
            var meta = new JsonObject();
            foreach (var (k, v) in metadata)
            {
                meta[k] = v;
            }
            header["__metadata__"] = meta;
        }
        long offset = 0;
        foreach (var e in entries)
        {
            long elements = e.Shape.Aggregate(1L, (a, b) => a * b);
            int width = e.Bytes is null ? 4 : 1;
            header[e.Name] = new JsonObject
            {
                ["dtype"] = e.Bytes is null ? "F32" : "U8",
                ["shape"] = new JsonArray(e.Shape.Select(s => (JsonNode)s).ToArray()),
                ["data_offsets"] = new JsonArray(offset, offset + elements * width),
            };
            offset += elements * width;
        }
        var json = Encoding.UTF8.GetBytes(header.ToJsonString(new JsonSerializerOptions { WriteIndented = false }));
        int padded = (json.Length + 7) / 8 * 8;
        write(BitConverter.GetBytes((long)padded));
        write(json);
        if (padded > json.Length) write(Encoding.UTF8.GetBytes(new string(' ', padded - json.Length)));
        foreach (var e in entries)
        {
            if (e.Bytes is { } bytes)
            {
                var raw = bytes();
                if (raw.LongLength != e.Shape[0])
                {
                    throw new InvalidOperationException($"'{e.Name}' has {raw.LongLength} bytes for [{e.Shape[0]}]");
                }
                write(raw);
                continue;
            }
            var values = e.Values();
            long elements = e.Shape.Aggregate(1L, (a, b) => a * b);
            if (values.LongLength != elements)
            {
                throw new InvalidOperationException($"'{e.Name}' has {values.LongLength} values for shape [{string.Join(", ", e.Shape)}]");
            }
            write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()));
        }
    }
}
