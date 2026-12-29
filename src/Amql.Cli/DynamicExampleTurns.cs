using System.Text.Json;
using Amql.Classify;
using Amql.Hf.Datasets;
using Amql.Hf.Parquet;

namespace Amql.Cli;

/// <summary>
/// Opening user turns from a public post-training set (Tulu 3 by default), for a bake from samples: the general half of
/// what the model answers with a prefix's full prompt, beside the tool requests it writes for that prefix. The source
/// is a Hugging Face dataset (<c>hf://datasets/owner/name</c>, its files read over range requests as they are used) or a
/// local file or folder (Parquet, JSONL, JSON, CSV); it is streamed, never downloaded whole. Each record's first user
/// message is taken from a chat column (<c>messages</c>, <c>conversations</c>, <c>conversation</c>: OpenAI
/// <c>role</c>/<c>content</c> or ShareGPT <c>from</c>/<c>value</c>) or a text column (<c>prompt</c>, <c>instruction</c>,
/// <c>question</c>, <c>input</c>, <c>text</c>).
/// </summary>
public static class DynamicExampleTurns
{
    /// <summary>The source used when a model and the server name none.</summary>
    public const string DefaultSource = "hf://datasets/allenai/tulu-3-sft-mixture";

    /// <summary>The value that turns the general turns off.</summary>
    public const string None = "none";

    /// <summary>The shortest and longest turn kept, in characters.</summary>
    public const int MinChars = 8, MaxChars = 4000;

    private static readonly string[] ChatColumns = ["messages", "conversations", "conversation"];
    private static readonly string[] TextColumns = ["prompt", "instruction", "question", "input", "text"];

    /// <summary>
    /// Reads a pool of opening turns from <paramref name="source"/>: up to <paramref name="scan"/> records, read in
    /// stretches of <paramref name="stretch"/> from random places in its files (Parquet skips to them by row group), the
    /// distinct turns of a usable length kept, at most <paramref name="keep"/> of them by reservoir. Throws when the
    /// source cannot be read; an empty list when it holds no usable turn.
    /// </summary>
    public static List<string> Load(string source, int scan, int keep, int seed, Action<string>? note = null, CancellationToken cancel = default,
        int stretch = 2000)
    {
        var files = Files(source, note, cancel);
        if (files.Count == 0)
        {
            throw new FileNotFoundException($"no data file in {source}");
        }
        var random = new Random(seed);
        var rowsOf = new Dictionary<string, long>(StringComparer.Ordinal);   // from each Parquet file's footer, once
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var pool = new List<string>();
        int read = 0, usable = 0;
        // Parquet files are read a stretch at a time from random places, as many stretches as the scan needs (and a
        // few more for stretches that end early); any other file is read once from its start.
        int stretches = Math.Max(1, (int)Math.Ceiling(scan / (double)Math.Max(1, stretch))) * 2;
        for (int k = 0; read < scan && files.Count > 0 && k < stretches + files.Count; k++)
        {
            cancel.ThrowIfCancellationRequested();
            string file = files[random.Next(files.Count)];
            bool parquet;
            RowReader reader;
            try
            {
                parquet = DataFiles.IsParquet(file);
                long start = 0;
                if (parquet)
                {
                    if (!rowsOf.TryGetValue(file, out long rows))
                    {
                        using var stream = DataFiles.OpenRead(file);
                        using var footer = ParquetReader.Open(stream, file);
                        rowsOf[file] = rows = footer.RowCount;
                    }
                    start = rows > stretch ? random.NextInt64(rows - stretch) : 0;
                }
                reader = RowReader.Open(file, null, start > 0 ? new RowPosition(start, 0) : null);
            }
            catch (Exception e) when (e is IOException or InvalidDataException or FormatException or JsonException or NotSupportedException or HttpRequestException)
            {
                // A file that is not data this reads (a stray text file in a folder, say) is left out, not the source.
                note?.Invoke($"{source}: {DataFiles.Name(file)} left out ({e.Message})");
                files.Remove(file);
                continue;
            }
            using var _ = reader;
            int taken = 0, limit = parquet ? stretch : int.MaxValue;
            foreach (var row in reader)
            {
                cancel.ThrowIfCancellationRequested();
                if (taken++ >= limit || read >= scan)
                {
                    break;
                }
                read++;
                if (FirstUserTurn(row) is not { } turn || !seen.Add(turn))
                {
                    continue;
                }
                usable++;
                if (pool.Count < keep)
                {
                    pool.Add(turn);
                }
                else if (random.Next(usable) is var j && j < keep)
                {
                    pool[j] = turn;
                }
            }
            if (!parquet)
            {
                files.Remove(file);
            }
        }
        note?.Invoke($"{source}: {read} records read, {usable} usable opening turns, {pool.Count} kept");
        return pool;
    }

    /// <summary><paramref name="count"/> turns drawn from <paramref name="pool"/> without repeats (all of them when it
    /// holds fewer).</summary>
    public static List<string> Draw(IReadOnlyList<string> pool, int count, Random random) =>
        pool.OrderBy(_ => random.Next()).Take(Math.Max(0, count)).ToList();

    /// <summary>The files a source names: a dataset's, a folder's data files (recursively, by name), or the file itself.</summary>
    public static List<string> Files(string source, Action<string>? note = null, CancellationToken cancel = default)
    {
        string s = source.Trim();
        if (!DataFiles.IsRemote(s) && !Directory.Exists(s) && !File.Exists(s))
        {
            throw new FileNotFoundException($"no file or folder at {s}");
        }
        if (!DataFiles.IsRemote(s) && Directory.Exists(s))
        {
            return Directory.EnumerateFiles(s, "*", SearchOption.AllDirectories).Where(f => HfDatasets.IsDataFile(f.Replace('\\', '/')))
                .Order(StringComparer.Ordinal).ToList();
        }
        return DataFiles.Expand([s], note, cancel);
    }

    /// <summary>A record's first user message, trimmed, when it is text of a usable length; else null.</summary>
    public static string? FirstUserTurn(Row row)
    {
        foreach (string column in ChatColumns)
        {
            if (row.Has(column) && row[column] is { Length: > 0 } json && FromChat(json) is { } turn)
            {
                return Usable(turn);
            }
        }
        foreach (string column in TextColumns)
        {
            if (row.Has(column) && row[column] is { Length: > 0 } text)
            {
                return Usable(text);
            }
        }
        return null;
    }

    private static string? Usable(string text)
    {
        string t = text.Trim();
        return t.Length is >= MinChars and <= MaxChars ? t : null;
    }

    // The first user message of a chat held as JSON text (an array of turns), or null.
    private static string? FromChat(string json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json);
            if (doc.RootElement.ValueKind != JsonValueKind.Array)
            {
                return null;
            }
            foreach (var turn in doc.RootElement.EnumerateArray())
            {
                if (turn.ValueKind != JsonValueKind.Object)
                {
                    continue;
                }
                string? role = Str(turn, "role") ?? Str(turn, "from");
                if (role is "user" or "human")
                {
                    return Str(turn, "content") ?? Str(turn, "value");
                }
            }
            return null;
        }
        catch (JsonException)
        {
            return null;
        }

        static string? Str(JsonElement o, string name) => o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
    }
}
