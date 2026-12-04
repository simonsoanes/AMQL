using System.Globalization;
using System.Text;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Cli;

// ── weights: read any tensor of a container, a slice at a time ─────────────────
//
// `weights <container>` lists every object's tensors (dtype, shape, bytes) from the
// segment headers alone. `weights <container> stats|show|dump <object> <tensor>`
// reads one tensor in chunks of rows (16 MiB by default), so a table larger than
// memory is summarised, printed in part or written to .npy without ever being held
// whole: memory stays at one chunk whatever the tensor's size. Values are decoded
// from F32, F16, BF16, F8 (E4M3, E5M2, E8M0) and the integer types as stored; a
// 4-bit tensor (or one with block scales) is read as its stored bytes (--raw).

internal static partial class Program
{
    private const long WeightChunkBytes = 16L << 20;

    private static int Weights(string[] args)
    {
        var positional = Positionals(args, "--object", "--match", "--rows", "--count", "--out", "--chunk-mb");
        string dir = positional.ElementAtOrDefault(0)
            ?? throw new CliException("weights <container> [list|stats|show|dump] [object] [tensor] (see --help)");
        string sub = positional.ElementAtOrDefault(1) ?? "list";
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        if (sub == "list")
        {
            return WeightsList(container, store, OptionValue(args, "--object"), OptionValue(args, "--match"));
        }
        string obj = positional.ElementAtOrDefault(2) ?? throw new CliException($"weights {sub} needs an object id (weights <container> lists them)");
        string tensor = positional.ElementAtOrDefault(3) ?? throw new CliException($"weights {sub} needs a tensor name");
        if (!store.ContainsTensor(obj, tensor))
        {
            var near = store.TensorNames(obj).Where(n => n.Contains(tensor, StringComparison.OrdinalIgnoreCase)).Take(5).ToList();
            throw new CliException($"'{obj}' has no tensor '{tensor}'" + (near.Count > 0 ? $"; similar: {string.Join(", ", near)}" : ""));
        }
        long chunk = OptionValue(args, "--chunk-mb") is { } mb ? long.Parse(mb, CultureInfo.InvariantCulture) << 20 : WeightChunkBytes;
        var reader = new WeightReader(store, obj, tensor, chunk, HasOption(args, "--raw"));
        var (first, last) = reader.Rows(OptionValue(args, "--rows"));
        return sub switch
        {
            "stats" => WeightsStats(reader, first, last),
            "show" => WeightsShow(reader, first, last, OptionValue(args, "--count") is { } c ? int.Parse(c, CultureInfo.InvariantCulture) : 16),
            "dump" => WeightsDump(reader, first, last, OptionValue(args, "--out") ?? throw new CliException("weights dump needs --out <file.npy>")),
            _ => throw new CliException($"unknown weights subcommand '{sub}' (list, stats, show, dump)"),
        };
    }

    private static int WeightsList(Vindex3Container container, OperandStore store, string? only, string? match)
    {
        long total = 0;
        foreach (var o in container.Graph?.Objects ?? [])
        {
            if ((only is not null && o.Id != only) || store.SegmentPathFor(o.Id) is null)
            {
                continue;
            }
            var names = store.TensorNames(o.Id).Where(n => match is null || n.Contains(match, StringComparison.OrdinalIgnoreCase)).ToList();
            if (names.Count == 0)
            {
                continue;
            }
            long bytes = 0;
            var lines = new StringBuilder();
            foreach (var n in names)
            {
                var info = store.TensorInfo(o.Id, n);
                bytes += info.Bytes;
                lines.AppendLine($"  {n}  {info.Dtype}  [{string.Join(", ", info.Shape)}]  {Size(info.Bytes)}");
            }
            total += bytes;
            Console.WriteLine($"{o.Id}  ({names.Count} tensors, {Size(bytes)})");
            Console.Write(lines);
        }
        Console.WriteLine($"total {Size(total)}");
        return 0;
    }

    private static int WeightsStats(WeightReader r, long first, long last)
    {
        double sum = 0, squares = 0;
        float min = float.PositiveInfinity, max = float.NegativeInfinity;
        long count = 0, nan = 0, inf = 0, zero = 0;
        r.Each(first, last, values =>
        {
            foreach (float v in values)
            {
                if (float.IsNaN(v)) { nan++; continue; }
                if (float.IsInfinity(v)) { inf++; continue; }
                if (v == 0) zero++;
                min = Math.Min(min, v);
                max = Math.Max(max, v);
                sum += v;
                squares += (double)v * v;
                count++;
            }
        });
        Console.WriteLine($"{r.Object} {r.Tensor}  {r.Dtype} [{string.Join(", ", r.Shape)}]  rows {first}..{last - 1}");
        if (count == 0)
        {
            Console.WriteLine($"no finite values (nan {nan}, inf {inf})");
            return 0;
        }
        double mean = sum / count;
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"count {count}  min {min:G6}  max {max:G6}  mean {mean:G6}  std {Math.Sqrt(Math.Max(0, squares / count - mean * mean)):G6}  rms {Math.Sqrt(squares / count):G6}  zeros {zero}  nan {nan}  inf {inf}"));
        return 0;
    }

    private static int WeightsShow(WeightReader r, long first, long last, int count)
    {
        Console.WriteLine($"{r.Object} {r.Tensor}  {r.Dtype} [{string.Join(", ", r.Shape)}]");
        r.Each(first, last, (row, values) =>
        {
            var shown = values.Take(count).Select(v => v.ToString("G6", CultureInfo.InvariantCulture));
            Console.WriteLine($"[{row}] {string.Join(" ", shown)}{(values.Length > count ? $" … ({values.Length})" : "")}");
        });
        return 0;
    }

    private static int WeightsDump(WeightReader r, long first, long last, string path)
    {
        var shape = r.Shape.Length == 0 ? new long[] { 1 } : (long[])r.Shape.Clone();
        shape[0] = last - first;
        string descr = r.Raw ? "|u1" : "<f4";
        if (r.Raw)
        {
            shape = [last - first, r.RowBytes];
        }
        using var file = File.Create(path);
        string header = $"{{'descr': '{descr}', 'fortran_order': False, 'shape': ({string.Join(", ", shape)}{(shape.Length == 1 ? "," : "")}), }}";
        int pad = 16 - (10 + header.Length + 1) % 16;
        var head = Encoding.ASCII.GetBytes(header + new string(' ', pad % 16) + "\n");
        file.Write([0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 1, 0, (byte)(head.Length & 0xFF), (byte)(head.Length >> 8)]);
        file.Write(head);
        if (r.Raw)
        {
            r.EachRaw(first, last, bytes => file.Write(bytes));
        }
        else
        {
            r.Each(first, last, values => file.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan())));
        }
        Console.WriteLine($"wrote {path}: [{string.Join(", ", shape)}] {(r.Raw ? "stored bytes" : "f32")}, {Size(file.Length)}");
        return 0;
    }

    private static string Size(long bytes) => bytes switch
    {
        >= 1L << 30 => (bytes / (double)(1L << 30)).ToString("F2", CultureInfo.InvariantCulture) + " GiB",
        >= 1L << 20 => (bytes / (double)(1L << 20)).ToString("F1", CultureInfo.InvariantCulture) + " MiB",
        >= 1L << 10 => (bytes / (double)(1L << 10)).ToString("F1", CultureInfo.InvariantCulture) + " KiB",
        _ => bytes + " B",
    };

    /// <summary>One tensor read a chunk of rows at a time: the first dimension is the row (a 1-D tensor is one row
    /// per element), every other dimension is within a row.</summary>
    private sealed class WeightReader
    {
        private readonly OperandStore _store;
        private readonly long _chunk;

        public WeightReader(OperandStore store, string obj, string tensor, long chunk, bool raw)
        {
            _store = store;
            Object = obj;
            Tensor = tensor;
            var info = store.TensorInfo(obj, tensor);
            Dtype = info.Dtype;
            Shape = info.Shape;
            Total = info.Bytes;
            RowCount = Shape.Length == 0 ? 1 : Shape[0];
            RowBytes = RowCount == 0 ? 0 : Total / RowCount;
            bool decodable = Dtype is not Dtype.FP4 && !store.ContainsTensor(obj, tensor + "_scale");
            Raw = raw || !decodable;
            if (!raw && !decodable)
            {
                Console.Error.WriteLine($"{tensor} is stored {(Dtype == Dtype.FP4 ? "at 4 bits" : "with block scales")}: reading its stored bytes");
            }
            _chunk = Math.Max(RowBytes, chunk);
        }

        public string Object { get; }
        public string Tensor { get; }
        public Dtype Dtype { get; }
        public long[] Shape { get; }
        public long Total { get; }
        public long RowCount { get; }
        public long RowBytes { get; }
        public bool Raw { get; }

        private int Width => Dtype.ElementSize();

        /// <summary>"a:b", "a:" or "a" (one row) against the rows; all of them when null.</summary>
        public (long First, long Last) Rows(string? spec)
        {
            if (spec is null)
            {
                return (0, RowCount);
            }
            var parts = spec.Split(':');
            long a = parts[0].Length == 0 ? 0 : long.Parse(parts[0], CultureInfo.InvariantCulture);
            long b = parts.Length == 1 ? a + 1 : parts[1].Length == 0 ? RowCount : long.Parse(parts[1], CultureInfo.InvariantCulture);
            if (a < 0 || b > RowCount || a >= b)
            {
                throw new CliException($"--rows {spec} is outside the tensor's {RowCount} rows");
            }
            return (a, b);
        }

        public void EachRaw(long first, long last, Action<byte[]> take)
        {
            long rowsPerChunk = Math.Max(1, _chunk / Math.Max(1, RowBytes));
            for (long row = first; row < last; row += rowsPerChunk)
            {
                long n = Math.Min(rowsPerChunk, last - row);
                take(_store.ReadStoredRange(Object, Tensor, row * RowBytes, checked((int)(n * RowBytes))));
            }
        }

        public void Each(long first, long last, Action<float[]> take) => Each(first, last, (_, v) => take(v), rowWise: false);

        public void Each(long first, long last, Action<long, float[]> take) => Each(first, last, take, rowWise: true);

        private void Each(long first, long last, Action<long, float[]> take, bool rowWise)
        {
            if (Raw)
            {
                EachRaw(first, last, bytes => take(first, Array.ConvertAll(bytes, b => (float)b)));
                return;
            }
            long rowsPerChunk = Math.Max(1, _chunk / Math.Max(1, RowBytes));
            for (long row = first; row < last; row += rowsPerChunk)
            {
                long n = Math.Min(rowsPerChunk, last - row);
                var bytes = _store.ReadStoredRange(Object, Tensor, row * RowBytes, checked((int)(n * RowBytes)));
                var values = Decode(bytes);
                if (!rowWise)
                {
                    take(row, values);
                    continue;
                }
                long perRow = RowBytes / Width;
                for (long i = 0; i < n; i++)
                {
                    take(row + i, values.AsSpan((int)(i * perRow), (int)perRow).ToArray());
                }
            }
        }

        private float[]? _decoded;

        /// <summary>The chunk's values in a buffer reused from chunk to chunk (sized exactly, so a caller may keep
        /// using it as the chunk's array until the next chunk is read).</summary>
        private float[] Decode(byte[] b)
        {
            int n = b.Length / Width;
            var v = _decoded is { } held && held.Length == n ? held : _decoded = new float[n];
            switch (Dtype)
            {
                case Dtype.F32: Buffer.BlockCopy(b, 0, v, 0, n * 4); break;
                case Dtype.F64: for (int i = 0; i < n; i++) v[i] = (float)BitConverter.ToDouble(b, 8 * i); break;
                case Dtype.F16: for (int i = 0; i < n; i++) v[i] = BitPattern.DecodeF16(BitConverter.ToUInt16(b, 2 * i)); break;
                case Dtype.BF16: for (int i = 0; i < n; i++) v[i] = BitPattern.DecodeBf16(BitConverter.ToUInt16(b, 2 * i)); break;
                case Dtype.F8_E4M3: for (int i = 0; i < n; i++) v[i] = BitPattern.DecodeF8E4M3(b[i]); break;
                case Dtype.F8_E5M2: for (int i = 0; i < n; i++) v[i] = BitPattern.DecodeF8E5M2(b[i]); break;
                case Dtype.F8_E8M0: for (int i = 0; i < n; i++) v[i] = BitPattern.DecodeF8E8M0(b[i]); break;
                case Dtype.I64: for (int i = 0; i < n; i++) v[i] = BitConverter.ToInt64(b, 8 * i); break;
                case Dtype.I32: for (int i = 0; i < n; i++) v[i] = BitConverter.ToInt32(b, 4 * i); break;
                case Dtype.I16: for (int i = 0; i < n; i++) v[i] = BitConverter.ToInt16(b, 2 * i); break;
                case Dtype.I8: for (int i = 0; i < n; i++) v[i] = (sbyte)b[i]; break;
                case Dtype.U8 or Dtype.BOOL: for (int i = 0; i < n; i++) v[i] = b[i]; break;
                default: throw new CliException($"{Dtype} cannot be decoded here: use --raw");
            }
            return v;
        }
    }
}
