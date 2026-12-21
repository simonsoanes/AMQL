using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text.Json.Nodes;
using Microsoft.Win32.SafeHandles;

namespace Amql.Classify;

/// <summary>An entry of a <see cref="DedupeStore{T}"/>: a fixed-size value with a 64-bit key that is never 0 (0 marks
/// an empty slot) and a test of the whole key (which may be longer than the 64 bits).</summary>
internal interface IDedupeEntry<T> where T : unmanaged, IDedupeEntry<T>
{
    ulong Key { get; }

    static abstract bool Same(in T a, in T b);
}

/// <summary>A row's exact fingerprint (the 128-bit hash of its compared text) and the row (<see cref="Deduper.Id"/>).</summary>
[StructLayout(LayoutKind.Sequential)]
internal readonly struct ExactEntry(ulong h1, ulong h2, ulong id) : IDedupeEntry<ExactEntry>
{
    public readonly ulong H1 = h1 == 0 ? 1 : h1;
    public readonly ulong H2 = h2;
    public readonly ulong Id = id;

    public ulong Key => H1;

    public static bool Same(in ExactEntry a, in ExactEntry b) => a.H1 == b.H1 && a.H2 == b.H2;
}

/// <summary>A band key of a kept row's MinHash and the row's slot in the signature file.</summary>
[StructLayout(LayoutKind.Sequential)]
internal readonly struct BandEntry(uint band, uint slot) : IDedupeEntry<BandEntry>
{
    public readonly uint Band = band;
    public readonly uint Slot = slot;

    public ulong Key => Band;

    public static bool Same(in BandEntry a, in BandEntry b) => a.Band == b.Band;
}

/// <summary>
/// A multimap of fixed-size entries by key, in memory while it fits its share of the budget and in hash-partitioned
/// files beyond it.
/// <list type="bullet">
/// <item>In memory: an open-addressing table (linear probing, at most three quarters full), grown by doubling while it
/// fits the budget. Each entry added is also appended to a journal, which is what makes the table durable.</item>
/// <item>When the table is full at its largest it is spilled: its entries, sorted by a mix of the key whose top six
/// bits are the partition, are written as one sorted run per partition (64 partitions), each with a fence file (the
/// first key of every 4 KiB block). The journal starts again empty. In a partition, four runs of a level are merged
/// into one of the next level, so a partition holds at most three runs of each level.</item>
/// <item>A lookup in a run reads one block (sometimes two): the fences are in memory and say which block can hold the
/// key. It never reads a whole partition.</item>
/// </list>
/// The store's own description (<see cref="State"/>: the journal's generation and committed length, the runs) is
/// written by its owner into the dedupe state file. Not thread-safe: the owner locks.
/// </summary>
internal sealed class DedupeStore<T> : IDisposable where T : unmanaged, IDedupeEntry<T>
{
    public const int Partitions = 64;
    private const int FanIn = 4;
    private static readonly int EntrySize = Unsafe.SizeOf<T>();
    private static readonly int BlockEntries = Math.Max(1, 4096 / Unsafe.SizeOf<T>());

    private readonly string? _dir;
    private readonly string _name;
    private readonly long _maxTableBytes;
    private T[] _table;
    private int _mask;
    private int _count;
    private readonly List<Run>[] _runs = Enumerable.Range(0, Partitions).Select(_ => new List<Run>()).ToArray();
    private FileStream? _journal;
    private long _journalEntries;
    private long _committedJournal;
    private int _generation;
    private long _nextRun;
    private readonly byte[] _block = new byte[BlockEntries * Unsafe.SizeOf<T>()];

    private sealed class Run
    {
        public required string File { get; init; }
        public required int Partition { get; init; }
        public required int Level { get; init; }
        public required long Count { get; init; }
        public required ulong[] Fences { get; init; }
        public required SafeFileHandle Handle { get; init; }
    }

    /// <summary>A store in <paramref name="dir"/> (its runs in <c>&lt;dir&gt;/&lt;name&gt;/</c>, its journal
    /// <c>&lt;dir&gt;/&lt;name&gt;.journal-&lt;generation&gt;</c>) as <paramref name="state"/> describes it (null: a new,
    /// empty store; files of the name that are there are removed). <paramref name="dir"/> null: in memory only, with no
    /// limit.</summary>
    public DedupeStore(string? dir, string name, long maxTableBytes, JsonObject? state)
    {
        _dir = dir;
        _name = name;
        _maxTableBytes = Math.Max(16L * EntrySize, maxTableBytes);
        _table = new T[16];
        _mask = 15;
        if (dir is null)
        {
            return;
        }
        string runs = Path.Combine(dir, name);
        Directory.CreateDirectory(runs);
        var known = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (state is not null)
        {
            _generation = (int)ClassifyCounts.Long(state["generation"]);
            _committedJournal = ClassifyCounts.Long(state["journal"]);
            _nextRun = ClassifyCounts.Long(state["nextRun"]);
            foreach (var r in (state["runs"] as JsonArray ?? []).OfType<JsonObject>())
            {
                string file = (string?)r["file"] ?? throw new InvalidDataException($"{name}: a run without a file");
                var run = OpenRun(file, (int)ClassifyCounts.Long(r["partition"]), (int)ClassifyCounts.Long(r["level"]), ClassifyCounts.Long(r["count"]));
                _runs[run.Partition].Add(run);
                known.Add(file);
                known.Add(file + ".fence");
            }
        }
        // Files no state names: runs written by a spill or merge the state never recorded, journals of other generations.
        foreach (var f in Directory.EnumerateFiles(runs))
        {
            if (!known.Contains(Path.GetFileName(f)))
            {
                File.Delete(f);
            }
        }
        string journal = JournalPath(_generation);
        foreach (var f in Directory.EnumerateFiles(dir, name + ".journal-*"))
        {
            if (!string.Equals(Path.GetFullPath(f), Path.GetFullPath(journal), StringComparison.OrdinalIgnoreCase))
            {
                File.Delete(f);
            }
        }
        _journal = new FileStream(journal, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.Read | FileShare.Delete, 1 << 16);
        long have = _journal.Length / EntrySize;
        if (have < _committedJournal)
        {
            throw new InvalidDataException($"{journal} holds {have} entries; the dedupe state says {_committedJournal} were committed: the state is damaged.");
        }
        // What was appended after the last commit is not part of the store: those rows are read again.
        _journal.SetLength(_committedJournal * EntrySize);
        _journal.Position = 0;
        var buffer = new T[4096];
        long left = _committedJournal;
        while (left > 0)
        {
            int n = (int)Math.Min(buffer.Length, left);
            _journal.ReadExactly(MemoryMarshal.AsBytes(buffer.AsSpan(0, n)));
            for (int i = 0; i < n; i++)
            {
                Insert(buffer[i], growPastBudget: true);
            }
            left -= n;
        }
        _journalEntries = _committedJournal;
        _journal.Seek(0, SeekOrigin.End);
    }

    /// <summary>Called after a spill wrote its runs and started a new journal, before the old files are deleted: the
    /// owner records the new <see cref="State"/>.</summary>
    public Action? Spilled { get; set; }

    /// <summary>Entries in memory now.</summary>
    public int InMemory => _count;

    /// <summary>Entries in the runs on disk.</summary>
    public long OnDisk => _runs.Sum(p => p.Sum(r => r.Count));

    public int RunCount => _runs.Sum(p => p.Count);

    public bool HasRuns => _runs.Any(p => p.Count > 0);

    /// <summary>Bytes the table takes now.</summary>
    public long TableBytes => (long)_table.Length * EntrySize;

    public long Spills { get; private set; }

    /// <summary>Runs searched, and blocks read from them, by lookups.</summary>
    public long RunSearches { get; private set; }

    public long BlocksRead { get; private set; }

    private string JournalPath(int generation) => Path.Combine(_dir!, $"{_name}.journal-{generation}");

    /// <summary>Adds an entry (another with the same key may be there already).</summary>
    public void Add(in T entry)
    {
        if (_dir is not null && _count + 1 > _table.Length / 4 * 3 && (long)_table.Length * 2 * EntrySize > _maxTableBytes)
        {
            Spill();
        }
        Insert(entry, growPastBudget: _dir is null);
        if (_journal is not null)
        {
            _journal.Write(MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in entry)));
            _journalEntries++;
        }
    }

    private void Insert(in T entry, bool growPastBudget)
    {
        if (_count + 1 > _table.Length / 4 * 3 && (growPastBudget || (long)_table.Length * 2 * EntrySize <= _maxTableBytes))
        {
            Grow();
        }
        int i = (int)(DedupeHash.Mix(entry.Key) & (ulong)_mask);
        while (_table[i].Key != 0)
        {
            i = (i + 1) & _mask;
        }
        _table[i] = entry;
        _count++;
    }

    /// <summary>A table given up by <see cref="Grow"/> at least this large is collected at once (below).</summary>
    private const long CollectAfterBytes = 8L << 20;

    private void Grow()
    {
        var old = _table;
        _table = new T[old.Length * 2];
        _mask = _table.Length - 1;
        _count = 0;
        foreach (var e in old)
        {
            if (e.Key != 0)
            {
                int i = (int)(DedupeHash.Mix(e.Key) & (ulong)_mask);
                while (_table[i].Key != 0)
                {
                    i = (i + 1) & _mask;
                }
                _table[i] = e;
                _count++;
            }
        }
        // The old table is garbage on the large object heap, which the runtime may otherwise keep for a long time: the
        // budget is about the process's memory, so it is given back now (a handful of times a run; the tables hold no
        // references, so the collection does not scan them).
        if ((long)old.Length * EntrySize >= CollectAfterBytes)
        {
            old = null;
            GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: false);
        }
    }

    /// <summary>Every entry with the same whole key as <paramref name="probe"/>, added to <paramref name="found"/>.</summary>
    public void Find(in T probe, List<T> found)
    {
        ulong key = probe.Key;
        ulong mixed = DedupeHash.Mix(key);
        int i = (int)(mixed & (ulong)_mask);
        while (_table[i].Key != 0)
        {
            if (T.Same(_table[i], probe))
            {
                found.Add(_table[i]);
            }
            i = (i + 1) & _mask;
        }
        var runs = _runs[(int)(mixed >> 58)];
        for (int r = 0; r < runs.Count; r++)
        {
            Search(runs[r], probe, mixed, found);
        }
    }

    private void Search(Run run, in T probe, ulong mixed, List<T> found)
    {
        RunSearches++;
        var fences = run.Fences;
        int lo = 0, hi = fences.Length;
        while (lo < hi)
        {
            int mid = (lo + hi) >>> 1;
            if (fences[mid] < mixed)
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid;
            }
        }
        // Entries with this key can start in the block before the first whose first key is not below it.
        for (int b = Math.Max(0, lo - 1); b < fences.Length && (b < lo || fences[b] <= mixed); b++)
        {
            long first = (long)b * BlockEntries;
            int n = (int)Math.Min(BlockEntries, run.Count - first);
            var bytes = _block.AsSpan(0, n * EntrySize);
            ReadFully(run.Handle, bytes, first * EntrySize, run.File);
            BlocksRead++;
            var entries = MemoryMarshal.Cast<byte, T>(bytes);
            for (int k = 0; k < entries.Length; k++)
            {
                ulong m = DedupeHash.Mix(entries[k].Key);
                if (m > mixed)
                {
                    return;
                }
                if (m == mixed && T.Same(entries[k], probe))
                {
                    found.Add(entries[k]);
                }
            }
        }
    }

    private static void ReadFully(SafeFileHandle handle, Span<byte> into, long offset, string what)
    {
        int done = 0;
        while (done < into.Length)
        {
            int n = RandomAccess.Read(handle, into[done..], offset + done);
            if (n <= 0)
            {
                throw new InvalidDataException($"{what} ends early: the dedupe state is damaged.");
            }
            done += n;
        }
    }

    /// <summary>Syncs the journal: every entry added so far survives a crash. Returns nothing; <see cref="State"/>
    /// then describes what is committed.</summary>
    public void Commit()
    {
        if (_journal is null)
        {
            return;
        }
        _journal.Flush(flushToDisk: true);
        _committedJournal = _journalEntries;
    }

    /// <summary>What a reopening needs: the journal's generation and committed entries, the runs.</summary>
    public JsonObject State() => new()
    {
        ["generation"] = _generation,
        ["journal"] = _committedJournal,
        ["nextRun"] = _nextRun,
        ["runs"] = new JsonArray(_runs.SelectMany(p => p).Select(r => (JsonNode?)new JsonObject
        {
            ["file"] = r.File, ["partition"] = r.Partition, ["level"] = r.Level, ["count"] = r.Count,
        }).ToArray()),
    };

    /// <summary>Writes the table to sorted runs, merges where a level has four, starts a new journal, has the owner
    /// record the state, then deletes what the state no longer names, and empties the table.</summary>
    public void Spill()
    {
        if (_dir is null || _count == 0)
        {
            return;
        }
        // Sorted in place: the entries moved to the front of the table, then sorted by mixed key. No copy is made, so a
        // spill needs no memory beyond the table (the table is emptied after; no lookup comes between).
        int k = 0;
        for (int i = 0; i < _table.Length; i++)
        {
            if (_table[i].Key != 0)
            {
                _table[k++] = _table[i];
            }
        }
        var items = _table.AsSpan(0, k);
        items.Sort(new ByMixedKey());
        var gone = new List<Run>();
        int start = 0;
        while (start < items.Length)
        {
            int p = (int)(DedupeHash.Mix(items[start].Key) >> 58);
            int end = start;
            while (end < items.Length && (int)(DedupeHash.Mix(items[end].Key) >> 58) == p)
            {
                end++;
            }
            _runs[p].Add(WriteRun(p, 0, items[start..end]));
            Compact(p, gone);
            start = end;
        }
        // A new journal: the entries of the old one are all in runs now.
        string oldJournal = JournalPath(_generation);
        _journal!.Dispose();
        _generation++;
        _journal = new FileStream(JournalPath(_generation), FileMode.Create, FileAccess.ReadWrite, FileShare.Read | FileShare.Delete, 1 << 16);
        _journal.Flush(flushToDisk: true);
        _journalEntries = 0;
        _committedJournal = 0;
        Spilled?.Invoke();
        File.Delete(oldJournal);
        foreach (var r in gone)
        {
            r.Handle.Dispose();
            File.Delete(Path.Combine(_dir, _name, r.File));
            File.Delete(Path.Combine(_dir, _name, r.File + ".fence"));
        }
        Array.Clear(_table);
        _count = 0;
        Spills++;
    }

    private void Compact(int partition, List<Run> gone)
    {
        while (true)
        {
            var level = _runs[partition].GroupBy(r => r.Level).FirstOrDefault(g => g.Count() >= FanIn);
            if (level is null)
            {
                return;
            }
            var inputs = level.ToList();
            var merged = Merge(partition, level.Key + 1, inputs);
            foreach (var r in inputs)
            {
                _runs[partition].Remove(r);
                gone.Add(r);
            }
            _runs[partition].Add(merged);
        }
    }

    private Run WriteRun(int partition, int level, ReadOnlySpan<T> sorted)
    {
        string file = $"p{partition:D2}-{_nextRun++:D8}.run";
        string path = Path.Combine(_dir!, _name, file);
        var fences = new ulong[(sorted.Length + BlockEntries - 1) / BlockEntries];
        for (int b = 0; b < fences.Length; b++)
        {
            fences[b] = DedupeHash.Mix(sorted[b * BlockEntries].Key);
        }
        using (var f = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.Read | FileShare.Delete, 1 << 16))
        {
            f.Write(MemoryMarshal.AsBytes(sorted));
            f.Flush(flushToDisk: true);
        }
        WriteFences(path, fences);
        return new Run
        {
            File = file, Partition = partition, Level = level, Count = sorted.Length, Fences = fences,
            Handle = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete),
        };
    }

    /// <summary>Merges sorted runs into one, reading each from start to end once.</summary>
    private Run Merge(int partition, int level, List<Run> inputs)
    {
        string file = $"p{partition:D2}-{_nextRun++:D8}.run";
        string path = Path.Combine(_dir!, _name, file);
        long total = inputs.Sum(r => r.Count);
        var fences = new ulong[(total + BlockEntries - 1) / BlockEntries];
        var readers = inputs.Select(r => new RunReader(Path.Combine(_dir!, _name, r.File), r.Count)).ToList();
        try
        {
            using var f = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.Read | FileShare.Delete, 1 << 16);
            long written = 0;
            while (true)
            {
                int best = -1;
                ulong bestKey = 0;
                for (int i = 0; i < readers.Count; i++)
                {
                    if (readers[i].HasCurrent && (best < 0 || readers[i].Mixed < bestKey))
                    {
                        best = i;
                        bestKey = readers[i].Mixed;
                    }
                }
                if (best < 0)
                {
                    break;
                }
                if (written % BlockEntries == 0)
                {
                    fences[written / BlockEntries] = bestKey;
                }
                var e = readers[best].Current;
                f.Write(MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in e)));
                written++;
                readers[best].Next();
            }
            f.Flush(flushToDisk: true);
        }
        finally
        {
            foreach (var r in readers)
            {
                r.Dispose();
            }
        }
        WriteFences(path, fences);
        return new Run
        {
            File = file, Partition = partition, Level = level, Count = total, Fences = fences,
            Handle = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete),
        };
    }

    private readonly struct ByMixedKey : IComparer<T>
    {
        public int Compare(T a, T b) => DedupeHash.Mix(a.Key).CompareTo(DedupeHash.Mix(b.Key));
    }

    private sealed class RunReader : IDisposable
    {
        private readonly FileStream _f;
        private readonly T[] _buffer = new T[1024];     // small enough to stay off the large object heap
        private long _left;
        private int _at;
        private int _have;

        public RunReader(string path, long count)
        {
            _f = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete, 1 << 16, FileOptions.SequentialScan);
            _left = count;
            Fill();
        }

        public bool HasCurrent => _at < _have;
        public T Current => _buffer[_at];
        public ulong Mixed { get; private set; }

        public void Next()
        {
            _at++;
            if (_at >= _have)
            {
                Fill();
            }
            else
            {
                Mixed = DedupeHash.Mix(_buffer[_at].Key);
            }
        }

        private void Fill()
        {
            _at = 0;
            _have = (int)Math.Min(_buffer.Length, _left);
            if (_have > 0)
            {
                _f.ReadExactly(MemoryMarshal.AsBytes(_buffer.AsSpan(0, _have)));
                _left -= _have;
                Mixed = DedupeHash.Mix(_buffer[0].Key);
            }
        }

        public void Dispose() => _f.Dispose();
    }

    private static void WriteFences(string runPath, ulong[] fences)
    {
        using var f = new FileStream(runPath + ".fence", FileMode.Create, FileAccess.Write, FileShare.Read | FileShare.Delete);
        f.Write(MemoryMarshal.AsBytes(fences.AsSpan()));
        f.Flush(flushToDisk: true);
    }

    private Run OpenRun(string file, int partition, int level, long count)
    {
        string path = Path.Combine(_dir!, _name, file);
        if (!File.Exists(path) || !File.Exists(path + ".fence") || new FileInfo(path).Length != count * EntrySize)
        {
            throw new InvalidDataException($"{path} is missing or not the size the dedupe state says: the state is damaged.");
        }
        byte[] bytes = File.ReadAllBytes(path + ".fence");
        var fences = MemoryMarshal.Cast<byte, ulong>(bytes).ToArray();
        return new Run
        {
            File = file, Partition = partition, Level = level, Count = count, Fences = fences,
            Handle = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete),
        };
    }

    public void Dispose()
    {
        _journal?.Dispose();
        _journal = null;
        foreach (var p in _runs)
        {
            foreach (var r in p)
            {
                r.Handle.Dispose();
            }
        }
    }
}
