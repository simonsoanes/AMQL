using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf.Datasets;
using Amql.Hf.Parquet;

namespace Amql.Hf.TokenizerBuild;

/// <summary>Distinct units (pieces, or the runs between hard splitters) as byte-level strings, with
/// how often each occurs.</summary>
public sealed class BpeUnits
{
    public BpeUnits(string[] text, long[] count)
    {
        Text = text;
        Count = count;
    }

    public string[] Text { get; }
    public long[] Count { get; }

    /// <summary>Bytes the units stand for, counted with their repeats.</summary>
    public long Bytes
    {
        get
        {
            long total = 0;
            for (int i = 0; i < Text.Length; i++)
            {
                total += Text[i].Length * Count[i];
            }
            return total;
        }
    }

    /// <summary>Units counted with their repeats.</summary>
    public long Occurrences => Count.Sum();

    /// <summary>Bytes the distinct units hold (what the trainer keeps in memory per byte).</summary>
    public long DistinctBytes => Text.Sum(t => (long)t.Length);

    /// <summary>The units in a fixed order (ordinal by text), so the trainer's state does not depend
    /// on the order the corpus was read in.</summary>
    public static BpeUnits FromCounts(Dictionary<string, long> counts)
    {
        var keys = counts.Keys.ToArray();
        Array.Sort(keys, StringComparer.Ordinal);
        return new BpeUnits(keys, keys.Select(k => counts[k]).ToArray());
    }
}

/// <summary>What the corpus is, counted with one split.</summary>
public sealed class CorpusCounts
{
    public required BpeUnits Units { get; init; }
    public required int Files { get; init; }
    public required long Documents { get; init; }

    /// <summary>UTF-8 bytes of the (normalised) text, the added tokens' text included.</summary>
    public required long Bytes { get; init; }

    /// <summary>Pieces of the split (units counted with their repeats).</summary>
    public required long Pieces { get; init; }

    /// <summary>Added tokens found in the text (each is one token at any size).</summary>
    public required long AddedTokens { get; init; }
    public required string Hash { get; init; }

    public JsonObject ToJson() => new()
    {
        ["files"] = Files,
        ["documents"] = Documents,
        ["bytes"] = Bytes,
        ["pieces"] = Pieces,
        ["distinct_pieces"] = Units.Text.Length,
        ["added_tokens"] = AddedTokens,
        ["hash"] = Hash,
    };
}

/// <summary>
/// Reads training data as documents, streaming: plain text in chunks cut after a run of hard
/// splitters, JSONL lines or Parquet rows of <c>{"text"}</c> or <c>{"prompt","completion"}</c> (both fields
/// count, as <c>train</c> reads them). <c>--sample-bytes</c> reads windows spread evenly over the files (row
/// groups spread evenly over a Parquet file). A Hugging Face dataset (<c>hf://datasets/...</c>) stands for its
/// files, which are streamed from the Hub as they are read and never saved.
/// </summary>
public static class TokenizerCorpus
{
    private const int ChunkChars = 1 << 20;
    private const int MaxChunkChars = 8 << 20;
    private const int WindowBytes = 64 << 10;

    public static bool IsJsonl(string path) =>
        path.EndsWith(".jsonl", StringComparison.OrdinalIgnoreCase) || path.EndsWith(".json", StringComparison.OrdinalIgnoreCase);

    /// <summary>The files the inputs name: local paths as given, each dataset as its files pinned to a commit.</summary>
    public static List<string> Files(IEnumerable<string> inputs)
    {
        try
        {
            return DataFiles.Expand(inputs);
        }
        catch (HfDatasetException e)
        {
            throw new TokenizerException(e.Message);
        }
    }

    /// <summary>The documents of the files, in order. A plain-text document is a chunk of about 1 MiB
    /// ending after a run of hard splitters (so no piece is cut), or the whole file when it is smaller.</summary>
    public static IEnumerable<string> Documents(IReadOnlyList<string> inputs, long? sampleBytes, IReadOnlyList<string> hardSplitters)
    {
        var files = Files(inputs);
        foreach (var f in files)
        {
            if (!DataFiles.Exists(f))
            {
                throw new TokenizerException($"data file '{f}' does not exist");
            }
        }
        long total = files.Sum(DataFiles.Length);
        bool sample = sampleBytes is { } s && s < total;
        foreach (var file in files)
        {
            IEnumerable<string> texts;
            bool parquet = DataFiles.IsParquet(file);
            bool gzip = DataFiles.Name(file).EndsWith(".gz", StringComparison.OrdinalIgnoreCase);
            bool records = parquet || IsJsonl(gzip ? DataFiles.Name(file)[..^3] : DataFiles.Name(file));
            if (sample)
            {
                long size = DataFiles.Length(file);
                long budget = Math.Max(1, (long)((double)sampleBytes!.Value * size / Math.Max(1, total)));
                if (parquet)
                {
                    // Row groups spread evenly over the file, about the budget's share of them.
                    texts = JsonlDocuments(ParquetRows(file, (int)Math.Clamp((size + budget - 1) / budget, 1, int.MaxValue)), file);
                }
                else if (gzip)
                {
                    // A compressed file cannot be entered part way: its start, up to the budget.
                    texts = Budgeted(records ? JsonlDocuments(DataFiles.ReadLines(file), file) : TextChunks(file, hardSplitters), budget);
                }
                else
                {
                    texts = Windows(file, size, budget);
                    if (records)
                    {
                        texts = texts.SelectMany(w => JsonlDocuments(w.Split('\n'), file));
                    }
                }
            }
            else
            {
                texts = records ? JsonlDocuments(DataFiles.Records(file), file) : TextChunks(file, hardSplitters);
            }
            foreach (var text in texts)
            {
                yield return text;
            }
        }
    }

    /// <summary>A Parquet file's rows as JSON objects, from every <paramref name="everyNth"/>th row group.</summary>
    private static IEnumerable<string> ParquetRows(string file, int everyNth)
    {
        using var stream = DataFiles.OpenRead(file, 1 << 16, FileOptions.RandomAccess);
        using var reader = ParquetReader.Open(stream, DataFiles.Name(file));
        foreach (var (json, _) in reader.Records(0, everyNth))
        {
            yield return Encoding.UTF8.GetString(json.Span);
        }
    }

    /// <summary>Documents until about <paramref name="budget"/> UTF-8 bytes have been taken.</summary>
    private static IEnumerable<string> Budgeted(IEnumerable<string> documents, long budget)
    {
        long taken = 0;
        foreach (var doc in documents)
        {
            yield return doc;
            taken += Encoding.UTF8.GetByteCount(doc);
            if (taken >= budget)
            {
                yield break;
            }
        }
    }

    private static IEnumerable<string> JsonlDocuments(IEnumerable<string> lines, string file)
    {
        int line = 0;
        foreach (var raw in lines)
        {
            line++;
            if (raw.Trim().Length == 0)
            {
                continue;
            }
            JsonObject o;
            try
            {
                o = JsonNode.Parse(raw)!.AsObject();
            }
            catch (Exception e) when (e is JsonException or InvalidOperationException)
            {
                throw new TokenizerException($"{file}:{line}: not a JSON object ({e.Message})");
            }
            if (o["text"] is JsonValue text)
            {
                yield return (string)text!;
                continue;
            }
            if (o["prompt"] is null || o["completion"] is null)
            {
                throw new TokenizerException($"{file}:{line}: each line needs \"text\", or \"prompt\" and \"completion\"");
            }
            yield return (string)o["prompt"]!;
            yield return (string)o["completion"]!;
        }
    }

    private static IEnumerable<string> TextChunks(string file, IReadOnlyList<string> hardSplitters)
    {
        var hard = new HashSet<char>(hardSplitters.Where(h => h.Length > 0).Select(h => h[^1]));
        var hardStart = new HashSet<char>(hardSplitters.Where(h => h.Length > 0).Select(h => h[0]));
        using var reader = new StreamReader(DataFiles.OpenText(file), Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
        var buffer = new char[64 << 10];
        var sb = new StringBuilder();
        int read;
        while ((read = reader.Read(buffer, 0, buffer.Length)) > 0)
        {
            sb.Append(buffer, 0, read);
            while (sb.Length >= ChunkChars)
            {
                int cut = CutPoint(sb, hard, hardStart);
                if (cut < 0)
                {
                    if (sb.Length < MaxChunkChars)
                    {
                        break;
                    }
                    // No hard splitter in 8 MiB: cut anyway, between two characters.
                    cut = sb.Length;
                    if (char.IsHighSurrogate(sb[cut - 1]))
                    {
                        cut--;
                    }
                }
                yield return sb.ToString(0, cut);
                sb.Remove(0, cut);
            }
        }
        if (sb.Length > 0)
        {
            yield return sb.ToString();
        }
    }

    /// <summary>The last place after a hard splitter that is not followed by another, in the second
    /// half of the buffer; -1 when there is none.</summary>
    private static int CutPoint(StringBuilder sb, HashSet<char> hardEnd, HashSet<char> hardStart)
    {
        if (hardEnd.Count == 0)
        {
            return -1;
        }
        for (int i = sb.Length - 1; i > sb.Length / 2; i--)
        {
            if (hardEnd.Contains(sb[i - 1]) && !hardStart.Contains(sb[i]))
            {
                return i;
            }
        }
        return -1;
    }

    /// <summary>Windows of about <paramref name="budget"/> bytes in all, spread evenly over the file,
    /// each starting after a line break and running to the end of its last line.</summary>
    private static IEnumerable<string> Windows(string file, long size, long budget)
    {
        int count = (int)Math.Clamp(budget / WindowBytes, 1, 4096);
        long length = Math.Max(1, budget / count);
        using var stream = DataFiles.OpenRead(file, 1 << 16, FileOptions.RandomAccess);
        long lastEnd = 0;
        for (int w = 0; w < count; w++)
        {
            long start = Math.Max(lastEnd, size * w / count);
            if (start >= size)
            {
                break;
            }
            stream.Position = start;
            var bytes = new List<byte>((int)Math.Min(length + 256, int.MaxValue / 2));
            int b;
            if (start > 0)
            {
                stream.Position = start - 1;
                // Skip to the start of the next line (unless the window starts on one).
                while ((b = stream.ReadByte()) >= 0 && b != '\n')
                {
                }
                if (b < 0)
                {
                    break;
                }
            }
            long taken = 0;
            while ((b = stream.ReadByte()) >= 0)
            {
                bytes.Add((byte)b);
                taken++;
                if (taken >= length && b == '\n')
                {
                    break;
                }
            }
            lastEnd = stream.Position;
            if (bytes.Count > 0)
            {
                yield return Encoding.UTF8.GetString(bytes.ToArray());
            }
        }
    }

    /// <summary>Counts the corpus with a pre-tokenizer: distinct pieces with their counts, bytes,
    /// added tokens, and a hash of the text read.</summary>
    public static CorpusCounts Count(IReadOnlyList<string> files, long? sampleBytes, IReadOnlyList<string> hardSplitters,
        HfTokenizer preTokenizer, Action<long>? progress = null)
    {
        var counts = new Dictionary<string, long>(StringComparer.Ordinal);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        long bytes = 0, pieces = 0, added = 0, documents = 0;
        var list = new List<HfTokenizer.PreToken>();
        var zero = new byte[1];
        foreach (var doc in Documents(files, sampleBytes, hardSplitters))
        {
            documents++;
            hash.AppendData(Encoding.UTF8.GetBytes(doc));
            hash.AppendData(zero);
            list.Clear();
            preTokenizer.PreTokenize(doc, list);
            foreach (var p in list)
            {
                if (p.Added is { } a)
                {
                    added++;
                    bytes += Encoding.UTF8.GetByteCount(a.Content);
                    continue;
                }
                string piece = p.ByteLevelPiece!;
                pieces++;
                bytes += piece.Length;
                System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrAddDefault(counts, piece, out _)++;
            }
            progress?.Invoke(bytes);
        }
        return new CorpusCounts
        {
            Units = BpeUnits.FromCounts(counts),
            Files = Files(files).Count,
            Documents = documents,
            Bytes = bytes,
            Pieces = pieces,
            AddedTokens = added,
            Hash = Convert.ToHexString(hash.GetHashAndReset())[..16].ToLowerInvariant(),
        };
    }
}
