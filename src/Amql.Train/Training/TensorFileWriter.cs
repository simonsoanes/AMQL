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
    public sealed record Entry(string Name, long[] Shape, Func<float[]> Values);

    public static void Write(string path, IReadOnlyList<Entry> entries, IReadOnlyDictionary<string, string>? metadata = null)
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
            header[e.Name] = new JsonObject
            {
                ["dtype"] = "F32",
                ["shape"] = new JsonArray(e.Shape.Select(s => (JsonNode)s).ToArray()),
                ["data_offsets"] = new JsonArray(offset, offset + elements * 4),
            };
            offset += elements * 4;
        }
        var json = Encoding.UTF8.GetBytes(header.ToJsonString(new JsonSerializerOptions { WriteIndented = false }));
        int padded = (json.Length + 7) / 8 * 8;
        using var file = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
        file.Write(BitConverter.GetBytes((long)padded));
        file.Write(json);
        for (int i = json.Length; i < padded; i++)
        {
            file.WriteByte((byte)' ');
        }
        foreach (var e in entries)
        {
            var values = e.Values();
            long elements = e.Shape.Aggregate(1L, (a, b) => a * b);
            if (values.LongLength != elements)
            {
                throw new InvalidOperationException($"'{e.Name}' has {values.LongLength} values for shape [{string.Join(", ", e.Shape)}]");
            }
            file.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()));
        }
        file.Flush(flushToDisk: true);
    }
}
