using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Train;

namespace Amql.Cli;

/// <summary>
/// The training sequences of <c>train --classify</c>, on disk in <c>&lt;run&gt;/classified/sequences/</c>, by position
/// in the order the rows arrived. Two append-only files and an index:
/// <list type="bullet">
/// <item><c>sequences.bin</c>: each sequence as its token count (int32), its tokens (int32 each) and a byte a token
/// (1: learned);</item>
/// <item><c>offsets.bin</c>: where each sequence starts in <c>sequences.bin</c> (int64 each), so position <c>p</c> is
/// found at <c>8p</c> without a search;</item>
/// <item><c>index.json</c>: how many sequences and bytes are committed, the rows seen and how each was routed, the
/// input and ordinal of the last row seen, and whether the inputs were read to their end. Rewritten through a temporary
/// file and a rename.</item>
/// </list>
/// <para><see cref="Commit"/> syncs both files, then rewrites the index; only committed sequences can be read
/// (<see cref="Durable"/>). Opening a store cuts both files back to what the index committed, so a crash loses only
/// what came after the last commit. Reads go through a few cached pages of <see cref="PageSequences"/> sequences, so
/// memory does not grow with the data.</para>
/// </summary>
public sealed class SequenceStore : IDisposable
{
    public const string FolderName = "sequences";
    public const string IndexFile = "index.json";
    public const string DataFile = "sequences.bin";
    public const string OffsetsFile = "offsets.bin";

    private readonly string _dir;
    private readonly FileStream _data;
    private readonly FileStream _offsets;
    private readonly FileStream _read;
    private readonly FileStream _readOffsets;
    private readonly LinkedList<(long Page, TrainSequence[] Items)> _pages = new();
    private long _dataBytes;
    private long _durableBytes;

    private SequenceStore(string dir)
    {
        _dir = dir;
        Directory.CreateDirectory(dir);
        _data = new FileStream(Path.Combine(dir, DataFile), FileMode.OpenOrCreate, FileAccess.Write, FileShare.Read, 1 << 16);
        _offsets = new FileStream(Path.Combine(dir, OffsetsFile), FileMode.OpenOrCreate, FileAccess.Write, FileShare.Read, 1 << 14);
        _read = new FileStream(Path.Combine(dir, DataFile), FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1 << 16);
        _readOffsets = new FileStream(Path.Combine(dir, OffsetsFile), FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1 << 14);
    }

    /// <summary>Sequences a page holds; a read of any of them loads the page.</summary>
    public int PageSequences { get; init; } = 256;

    /// <summary>Pages kept in memory at once.</summary>
    public int MaxPages { get; init; } = 8;

    /// <summary>Pages read from disk so far (for the tests of the cache).</summary>
    public long PageLoads { get; private set; }

    /// <summary>Pages in memory now.</summary>
    public int CachedPages => _pages.Count;

    /// <summary>Sequences appended (committed or not).</summary>
    public long Count { get; private set; }

    /// <summary>Sequences committed: what can be read, and what a crash keeps.</summary>
    public long Durable { get; private set; }

    /// <summary>Rows the classifier routed that the store has seen, whatever became of them.</summary>
    public long RowsSeen { get; private set; }

    /// <summary>Rows that gave training sequences.</summary>
    public long Kept { get; private set; }

    /// <summary>Rows sent to no output.</summary>
    public long Dropped { get; private set; }

    /// <summary>Rows that could not be read or decided (they went to <c>failed/</c>).</summary>
    public long Failed { get; private set; }

    /// <summary>Rows written to an output that does not train.</summary>
    public long Other { get; private set; }

    /// <summary>Rows of a training output that gave no sequence (an empty completion, or one longer than a sequence).</summary>
    public long Unusable { get; private set; }

    /// <summary>Rows that repeat an earlier row exactly / nearly (each also counted as dropped or other).</summary>
    public long ExactDuplicates { get; private set; }

    public long FuzzyDuplicates { get; private set; }

    /// <summary>The input (by index) and ordinal of the last row seen; null before the first.</summary>
    public (int Input, long Ordinal)? Last { get; private set; }

    /// <summary>The inputs were read to their end: <see cref="Count"/> is every sequence there will be.</summary>
    public bool Finished { get; private set; }

    /// <summary>Opens the store in <paramref name="dir"/> (made when missing), cut back to its last commit.</summary>
    public static SequenceStore Open(string dir, int pageSequences = 256, int maxPages = 8)
    {
        Directory.CreateDirectory(dir);
        string index = Path.Combine(dir, IndexFile);
        JsonObject? saved = File.Exists(index) ? JsonNode.Parse(File.ReadAllText(index))?.AsObject() : null;
        var store = new SequenceStore(dir) { PageSequences = Math.Max(1, pageSequences), MaxPages = Math.Max(1, maxPages) };
        if (saved is not null)
        {
            store.Count = store.Durable = (long)saved["sequences"]!;
            store._dataBytes = (long)saved["dataBytes"]!;
            store.RowsSeen = (long)saved["rows"]!;
            store.Kept = (long)saved["kept"]!;
            store.Dropped = (long)saved["dropped"]!;
            store.Failed = (long)saved["failed"]!;
            store.Other = (long)saved["other"]!;
            store.Unusable = (long)saved["unusable"]!;
            store.ExactDuplicates = (long?)saved["exactDuplicates"] ?? 0;
            store.FuzzyDuplicates = (long?)saved["fuzzyDuplicates"] ?? 0;
            store.Finished = (bool?)saved["finished"] ?? false;
            if (saved["last"] is JsonObject last)
            {
                store.Last = ((int)last["input"]!, (long)last["ordinal"]!);
            }
        }
        // What came after the last commit is not part of the store.
        if (store._data.Length < store._dataBytes || store._offsets.Length < store.Count * 8)
        {
            store.Dispose();
            throw new InvalidDataException($"{dir}: the sequence files are shorter than the index says ({IndexFile} counts {store.Count} sequences): the store is damaged");
        }
        store._durableBytes = store._dataBytes;
        store._data.SetLength(store._dataBytes);
        store._offsets.SetLength(store.Count * 8);
        store._data.Seek(0, SeekOrigin.End);
        store._offsets.Seek(0, SeekOrigin.End);
        return store;
    }

    /// <summary>Counts a routed row that gave no sequence; <paramref name="duplicate"/> when it repeats an earlier row.</summary>
    public void SkipRow(int input, long ordinal, StoreRow kind, Amql.Classify.DedupeKind duplicate = Amql.Classify.DedupeKind.New)
    {
        RowsSeen++;
        Last = (input, ordinal);
        if (duplicate == Amql.Classify.DedupeKind.Exact)
        {
            ExactDuplicates++;
        }
        else if (duplicate == Amql.Classify.DedupeKind.Fuzzy)
        {
            FuzzyDuplicates++;
        }
        switch (kind)
        {
            case StoreRow.Dropped: Dropped++; break;
            case StoreRow.Failed: Failed++; break;
            case StoreRow.Unusable: Unusable++; break;
            default: Other++; break;
        }
    }

    /// <summary>Appends a row's sequences (one, or the windows of a long text) at the next positions.</summary>
    public void AddRow(int input, long ordinal, IReadOnlyList<TrainSequence> sequences)
    {
        foreach (var s in sequences)
        {
            Append(s);
        }
        RowsSeen++;
        Kept++;
        Last = (input, ordinal);
    }

    private void Append(TrainSequence s)
    {
        Span<byte> offset = stackalloc byte[8];
        BinaryPrimitives.WriteInt64LittleEndian(offset, _dataBytes);
        _offsets.Write(offset);
        int n = s.Tokens.Length;
        var bytes = new byte[4 + n * 5];
        BinaryPrimitives.WriteInt32LittleEndian(bytes, n);
        for (int i = 0; i < n; i++)
        {
            BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(4 + i * 4), s.Tokens[i]);
            bytes[4 + n * 4 + i] = s.Learn[i] ? (byte)1 : (byte)0;
        }
        _data.Write(bytes);
        _dataBytes += bytes.Length;
        Count++;
    }

    /// <summary>Syncs both files to disk, then rewrites the index: everything appended is committed.</summary>
    public void Commit() => Commit(Finished);

    /// <summary>Commits and records that the inputs were read to their end.</summary>
    public void Finish() => Commit(true);

    private void Commit(bool finished)
    {
        _data.Flush(flushToDisk: true);
        _offsets.Flush(flushToDisk: true);
        var o = new JsonObject
        {
            ["version"] = 1,
            ["sequences"] = Count,
            ["dataBytes"] = _dataBytes,
            ["rows"] = RowsSeen,
            ["kept"] = Kept,
            ["dropped"] = Dropped,
            ["failed"] = Failed,
            ["other"] = Other,
            ["unusable"] = Unusable,
            ["exactDuplicates"] = ExactDuplicates,
            ["fuzzyDuplicates"] = FuzzyDuplicates,
            ["last"] = Last is { } last ? new JsonObject { ["input"] = last.Input, ["ordinal"] = last.Ordinal } : null,
            ["finished"] = finished,
            ["updated"] = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
        };
        string path = Path.Combine(_dir, IndexFile);
        string tmp = path + ".tmp";
        using (var f = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None))
        {
            f.Write(Encoding.UTF8.GetBytes(o.ToJsonString(new System.Text.Json.JsonSerializerOptions { WriteIndented = true }) + "\n"));
            f.Flush(flushToDisk: true);
        }
        File.Move(tmp, path, overwrite: true);
        Durable = Count;
        _durableBytes = _dataBytes;
        Finished = finished;
    }

    /// <summary>The sequence at a committed position.</summary>
    public TrainSequence Read(long position)
    {
        if (position < 0 || position >= Durable)
        {
            throw new ArgumentOutOfRangeException(nameof(position), $"position {position}: the store holds {Durable} committed sequences");
        }
        long page = position / PageSequences;
        int at = (int)(position - page * PageSequences);
        for (var node = _pages.First; node is not null; node = node.Next)
        {
            if (node.Value.Page == page && at < node.Value.Items.Length)
            {
                _pages.Remove(node);
                _pages.AddFirst(node);
                return node.Value.Items[at];
            }
        }
        var items = LoadPage(page);
        for (var node = _pages.First; node is not null; node = node.Next)
        {
            if (node.Value.Page == page)
            {
                _pages.Remove(node);    // a partly filled page read again once longer
                break;
            }
        }
        _pages.AddFirst((page, items));
        while (_pages.Count > MaxPages)
        {
            _pages.RemoveLast();
        }
        return items[at];
    }

    private TrainSequence[] LoadPage(long page)
    {
        PageLoads++;
        long first = page * PageSequences;
        int count = (int)Math.Min(PageSequences, Durable - first);
        var offsets = new byte[count * 8];
        RandomAccess.Read(_readOffsets.SafeFileHandle, offsets, first * 8);
        long start = BinaryPrimitives.ReadInt64LittleEndian(offsets);
        long end = first + count < Durable ? ReadOffset(first + count) : DurableBytes();
        var bytes = new byte[end - start];
        int got = 0;
        while (got < bytes.Length)
        {
            int n = RandomAccess.Read(_read.SafeFileHandle, bytes.AsSpan(got), start + got);
            if (n <= 0)
            {
                throw new InvalidDataException($"{_dir}: {DataFile} ends before sequence {first + count}");
            }
            got += n;
        }
        var items = new TrainSequence[count];
        for (int i = 0; i < count; i++)
        {
            int pos = (int)(BinaryPrimitives.ReadInt64LittleEndian(offsets.AsSpan(i * 8)) - start);
            int n = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(pos));
            var tokens = new int[n];
            var learn = new bool[n];
            for (int t = 0; t < n; t++)
            {
                tokens[t] = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(pos + 4 + t * 4));
                learn[t] = bytes[pos + 4 + n * 4 + t] != 0;
            }
            items[i] = new TrainSequence(tokens, learn);
        }
        return items;
    }

    private long ReadOffset(long position)
    {
        Span<byte> b = stackalloc byte[8];
        RandomAccess.Read(_readOffsets.SafeFileHandle, b, position * 8);
        return BinaryPrimitives.ReadInt64LittleEndian(b);
    }

    /// <summary>Bytes of the committed sequences.</summary>
    private long DurableBytes() => _durableBytes;

    public void Dispose()
    {
        _data.Dispose();
        _offsets.Dispose();
        _read.Dispose();
        _readOffsets.Dispose();
    }
}

/// <summary>What became of a routed row that gave no training sequence.</summary>
public enum StoreRow { Dropped, Failed, Other, Unusable }
