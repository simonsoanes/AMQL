using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Classify;

/// <summary>What deduplication made of a row.</summary>
public enum DedupeKind
{
    /// <summary>No earlier row is the same or near enough: the row goes on.</summary>
    New,

    /// <summary>An earlier row's compared text is the same, after normalising.</summary>
    Exact,

    /// <summary>An earlier kept row's shingles overlap this one's by at least the threshold (estimated).</summary>
    Fuzzy,
}

/// <summary>A row's outcome: <see cref="DedupeKind.New"/>, or a duplicate of the row <see cref="Input"/> (the
/// input's index among the run's data files) and <see cref="Ordinal"/> (its row, from 0), with the estimated Jaccard
/// similarity (1 for an exact duplicate).</summary>
public readonly record struct DedupeResult(DedupeKind Kind, int Input, long Ordinal, double Similarity)
{
    public static readonly DedupeResult New = new(DedupeKind.New, -1, -1, 0);

    public bool IsDuplicate => Kind != DedupeKind.New;
}

/// <summary>Counters of what the cascade did, for the benchmark and the tests.</summary>
public sealed record DedupeStats(long Rows, long Exact, long Fuzzy, long BloomMaybe, long ExactLookups, long BandLookups,
    long Candidates, long Verified, long ExactInMemory, long ExactOnDisk, long BandsInMemory, long BandsOnDisk, long Signatures,
    long Spills, long RunSearches, long BlocksRead, long ManagedBytes);

/// <summary>
/// Finds rows that repeat earlier rows, one row at a time in input order (docs/classify.md, part E).
/// <para><b>Exact</b>, as a cascade: a Bloom filter over the 128-bit MurmurHash3 of the compared text says "not seen"
/// for certain (most rows of mostly unique data stop there); a "maybe" is looked up in the fingerprint store (every
/// earlier row's hash and id, in memory within the budget and in partitioned runs on disk beyond it). Equal 128-bit
/// hashes are taken as equal texts: two different texts sharing all 128 bits is a chance of about n²/2¹²⁹, which this
/// does not check further.</para>
/// <para><b>Fuzzy</b>, on rows that are not exact duplicates: the MinHash of the row's shingles (128 values) is cut into
/// 8 bands; a band key no earlier kept row has (the filter says so, or the band store has none) rules the row out of
/// that band. Each earlier row sharing a band is a candidate, checked against its stored b-bit signature (one byte of
/// each of the 128 values), whose agreement estimates the Jaccard similarity; at or above the threshold the row is a
/// fuzzy duplicate of the earliest such row. Rows that are duplicates are not added as representatives, so a row is
/// compared with the first row of each group only.</para>
/// <para><b>Durability.</b> With a folder, <see cref="Commit"/> makes everything added so far survive a crash: the two
/// journals and the signatures synced, the filter's changed chunks written, then <c>state.json</c> replaced. The
/// pipeline commits it before each manifest, so it is never behind the manifest; it may be ahead (rows read but not
/// yet written when the manifest was), and a resume reads those rows again. A row is a duplicate only of an entry
/// whose id is below its own, so a row read again is never its own duplicate, and stale entries of rows read again
/// hold exactly what reading them again gives. Signatures written after the last commit are ignored after a crash.</para>
/// Thread-safe: <see cref="Check"/> (the reader) and <see cref="Commit"/> (the router) take one lock.
/// </summary>
public sealed class Deduper : IDisposable
{
    /// <summary>The run folder's subfolder that holds the state.</summary>
    public const string FolderName = "dedupe";

    public const string StateFile = "state.json";
    private const string BloomFile = "bloom.bin";
    private const string SignaturesFile = "signatures.bin";

    private readonly object _gate = new();
    private readonly DedupeSpec _spec;
    private readonly string? _folder;
    private readonly DedupeText _text;
    private DedupeBloom _bloom;
    private readonly DedupeStore<ExactEntry>? _exact;
    private readonly DedupeStore<BandEntry>? _bands;
    private readonly DedupeSignatures? _signatures;
    private readonly ulong[] _mins = new ulong[DedupeText.Permutations];
    private readonly uint[] _bandKeys = new uint[DedupeText.Bands];
    private readonly byte[] _signature = new byte[DedupeText.Permutations];
    private readonly byte[] _other = new byte[DedupeText.Permutations];
    private readonly List<ExactEntry> _exactFound = new();
    private readonly List<BandEntry> _bandFound = new();
    private readonly HashSet<uint> _slots = new();
    private long _bloomKeys;
    private bool _disposed;

    private long _rows, _exactCount, _fuzzyCount, _bloomMaybe, _exactLookups, _bandLookups, _candidates, _verified;

    /// <summary>
    /// A deduplicator for <paramref name="spec"/>. <paramref name="folder"/> is where its state lives (a run's
    /// <c>dedupe/</c>): what a commit there left is picked up, and state made under other settings (only possible
    /// with a forced resume) is cleared. Null keeps everything in memory, with no limit (for previews and tests).
    /// </summary>
    public Deduper(DedupeSpec spec, string? folder)
    {
        _spec = spec;
        _folder = folder is null ? null : Path.GetFullPath(folder);
        _text = new DedupeText(spec);
        long budget = spec.MemoryBytes;
        long bloomBytes = budget / 4;
        long exactBytes = spec.Fuzzy.Enabled ? budget / 4 : budget - bloomBytes;
        long bandBytes = budget - bloomBytes - (spec.Exact ? exactBytes : 0);

        JsonObject? state = null;
        if (_folder is not null)
        {
            Directory.CreateDirectory(_folder);
            state = LoadState();
            if (state is null || (string?)state["settings"] != Settings())
            {
                state = null;
                Clear(_folder);
            }
        }
        if (state is not null)
        {
            _bloomKeys = ClassifyCounts.Long(state["bloom"]?["keys"]);
            _bloom = DedupeBloom.Load(Path.Combine(_folder!, BloomFile), _bloomKeys);
        }
        else
        {
            _bloom = new DedupeBloom(bloomBytes);
        }
        if (spec.Exact)
        {
            _exact = new DedupeStore<ExactEntry>(_folder, "exact", exactBytes, state?["exact"] as JsonObject) { Spilled = OnSpilled };
        }
        if (spec.Fuzzy.Enabled)
        {
            _bands = new DedupeStore<BandEntry>(_folder, "bands", bandBytes, state?["bands"] as JsonObject) { Spilled = OnSpilled };
            _signatures = new DedupeSignatures(_folder is null ? null : Path.Combine(_folder, SignaturesFile), state?["signatures"] as JsonObject);
        }
        _committedSignatures = _signatures?.State();
        _committedBloomKeys = _bloomKeys;
        if (_folder is not null && state is null)
        {
            Commit();
        }
    }

    /// <summary>For the tests of crashes: called at <c>"spill"</c> (a store wrote its runs and its new journal, before
    /// the state names them) and <c>"commit"</c> (everything synced, before the state is replaced).</summary>
    internal Action<string>? Fault { get; set; }

    public DedupeSpec Spec => _spec;

    /// <summary>The MinHash values a band holds for this threshold.</summary>
    public int RowsPerBand => _text.RowsPerBand;

    /// <summary>A row's id: its input in the top 16 bits, its ordinal below. Ids grow in reading order.</summary>
    public static ulong Id(int input, long ordinal) => ((ulong)(uint)input << 48) | ((ulong)ordinal & 0xFFFF_FFFF_FFFFUL);

    private static (int Input, long Ordinal) FromId(ulong id) => ((int)(id >> 48), (long)(id & 0xFFFF_FFFF_FFFFUL));

    public long ExactDuplicates => Interlocked.Read(ref _exactCount);
    public long FuzzyDuplicates => Interlocked.Read(ref _fuzzyCount);

    /// <summary>
    /// What a row is: new, or an exact or fuzzy duplicate of an earlier row. Call once a row, in reading order (input,
    /// then ordinal). A row that could not be read (<see cref="Row.Error"/>) is new and is not remembered. A row that
    /// is not an exact duplicate has its fingerprint remembered (so a later copy of it is an exact duplicate of it,
    /// even if it was itself a fuzzy duplicate); a new row is also remembered for fuzzy matching.
    /// </summary>
    public DedupeResult Check(Row row, int input)
    {
        if (row.Error is not null)
        {
            return DedupeResult.New;
        }
        if (input is < 0 or > ushort.MaxValue || row.Ordinal is < 0 or > 0xFFFF_FFFF_FFFFL)
        {
            throw new ArgumentOutOfRangeException(nameof(input), "Deduplication reads at most 65,536 data files of at most 2^48 rows each.");
        }
        ulong id = Id(input, row.Ordinal);
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            string text = _text.Text(row);
            _rows++;
            ExactEntry fingerprint = default;
            if (_exact is not null)
            {
                var h = DedupeText.Fingerprint(text);
                fingerprint = new ExactEntry(h.H1, h.H2, id);
                var key = new Hash128(fingerprint.H1, fingerprint.H2);
                if (_bloom.MayContain(key))
                {
                    _bloomMaybe++;
                    _exactLookups++;
                    _exactFound.Clear();
                    _exact.Find(fingerprint, _exactFound);
                    ulong first = ulong.MaxValue;
                    foreach (var e in _exactFound)
                    {
                        if (e.Id < id && e.Id < first)
                        {
                            first = e.Id;
                        }
                    }
                    if (first != ulong.MaxValue)
                    {
                        _exactCount++;
                        var (i, o) = FromId(first);
                        return new DedupeResult(DedupeKind.Exact, i, o, 1);
                    }
                }
            }
            var result = DedupeResult.New;
            bool shingled = false;
            if (_bands is not null)
            {
                shingled = _text.MinHash(text, _mins);
                if (shingled)
                {
                    DedupeText.Signature(_mins, _signature);
                    _text.BandKeys(_mins, _bandKeys);
                    result = Fuzzy(id);
                }
            }
            if (_exact is not null)
            {
                _bloom.Add(new Hash128(fingerprint.H1, fingerprint.H2));
                _bloomKeys++;
                _exact.Add(fingerprint);
            }
            if (result.Kind == DedupeKind.Fuzzy)
            {
                _fuzzyCount++;
                return result;
            }
            if (shingled)
            {
                long slot = _signatures!.Append(id, _signature);
                if (slot > uint.MaxValue)
                {
                    throw new InvalidOperationException("Fuzzy deduplication keeps at most 2^32 rows.");
                }
                for (int b = 0; b < _bandKeys.Length; b++)
                {
                    _bloom.Add(BandKey(_bandKeys[b]));
                    _bloomKeys++;
                    _bands!.Add(new BandEntry(_bandKeys[b], (uint)slot));
                }
            }
            return result;
        }
    }

    /// <summary>The earliest kept row that shares a band and whose signature is within the threshold.</summary>
    private DedupeResult Fuzzy(ulong id)
    {
        _slots.Clear();
        for (int b = 0; b < _bandKeys.Length; b++)
        {
            if (!_bloom.MayContain(BandKey(_bandKeys[b])))
            {
                continue;
            }
            _bandLookups++;
            _bandFound.Clear();
            _bands!.Find(new BandEntry(_bandKeys[b], 0), _bandFound);
            foreach (var e in _bandFound)
            {
                _slots.Add(e.Slot);
            }
        }
        ulong best = ulong.MaxValue;
        double similarity = 0;
        foreach (uint slot in _slots)
        {
            _candidates++;
            if (!_signatures!.TryRead(slot, out ulong other, _other) || other >= id)
            {
                continue;
            }
            _verified++;
            double s = DedupeText.Similarity(_signature, _other);
            if (s >= _spec.Fuzzy.Threshold && other < best)
            {
                best = other;
                similarity = s;
            }
        }
        if (best == ulong.MaxValue)
        {
            return DedupeResult.New;
        }
        var (input, ordinal) = FromId(best);
        return new DedupeResult(DedupeKind.Fuzzy, input, ordinal, similarity);
    }

    /// <summary>A band key as the filter's 128-bit key (a domain of its own: it cannot be a fingerprint).</summary>
    private static Hash128 BandKey(uint key)
    {
        ulong h1 = DedupeHash.Mix(0xB4D0_0000_0000_0000UL | key);
        return new Hash128(h1, DedupeHash.Mix(h1 ^ 0x5bd1e9955bd1e995UL));
    }

    /// <summary>
    /// Makes everything checked so far survive a crash: the journals and signatures synced, the filter's changed
    /// chunks written and synced, then the state file replaced (written to a temporary file, synced, renamed). In
    /// memory only: nothing to do. The pipeline calls this before each manifest it writes.
    /// </summary>
    public void Commit()
    {
        if (_folder is null)
        {
            return;
        }
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }
            _exact?.Commit();
            _bands?.Commit();
            _signatures?.Commit();
            _bloom.Save(Path.Combine(_folder, BloomFile));
            _committedBloomKeys = _bloomKeys;
            _committedSignatures = _signatures?.State();
            Fault?.Invoke("commit");
            WriteState();
        }
    }

    private long _committedBloomKeys;
    private JsonObject? _committedSignatures;

    /// <summary>A store spilled: record its new runs and journal (the other parts as last committed).</summary>
    private void OnSpilled()
    {
        Fault?.Invoke("spill");
        WriteState();
    }

    private void WriteState()
    {
        var o = new JsonObject
        {
            ["version"] = 1,
            ["settings"] = Settings(),
            ["bloom"] = new JsonObject { ["bytes"] = _bloom.Bytes, ["keys"] = _committedBloomKeys },
            ["exact"] = _exact?.State(),
            ["bands"] = _bands?.State(),
            ["signatures"] = Signatures(),
            ["updated"] = DateTime.UtcNow.ToString("O", System.Globalization.CultureInfo.InvariantCulture),
        };
        string path = Path.Combine(_folder!, StateFile);
        string tmp = path + ".tmp";
        using (var f = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None))
        {
            f.Write(Encoding.UTF8.GetBytes(o.ToJsonString(Json) + "\n"));
            f.Flush(flushToDisk: true);
        }
        File.Move(tmp, path, overwrite: true);
    }

    /// <summary>The signatures as last committed, and every slot a band entry written so far can point at: a crash
    /// leaves those past the commit unused, so a resume does not give their numbers to other rows.</summary>
    private JsonNode? Signatures()
    {
        if (_committedSignatures?.DeepClone() is not JsonObject o)
        {
            return null;
        }
        o["reserved"] = _signatures!.Count;
        return o;
    }

    private static readonly JsonSerializerOptions Json = new() { WriteIndented = true, Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    /// <summary>The settings the stored data was made under: what is compared and how it is sketched (not the memory,
    /// nor where duplicates go). State made under other settings cannot be used.</summary>
    private string Settings()
    {
        var d = _spec;
        var o = new JsonObject
        {
            ["fields"] = d.Template is not null ? d.Template : new JsonArray(d.Fields.Select(x => (JsonNode?)x).ToArray()),
            ["normalise"] = $"{d.Normalise.Case}/{d.Normalise.Whitespace}/{d.Normalise.Punctuation}/{d.Normalise.Unicode}",
            ["exact"] = d.Exact,
            ["fuzzy"] = d.Fuzzy.Enabled ? $"{d.Fuzzy.Shingle}/{d.Fuzzy.Size}/{d.Fuzzy.Threshold.ToString("R", System.Globalization.CultureInfo.InvariantCulture)}" : null,
            ["sketch"] = $"murmur3-128/minhash-{DedupeText.Permutations}x8bit/bands-{DedupeText.Bands}x{_text.RowsPerBand}",
        };
        return o.ToJsonString(new JsonSerializerOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping });
    }

    private JsonObject? LoadState()
    {
        string path = Path.Combine(_folder!, StateFile);
        if (!File.Exists(path))
        {
            return null;
        }
        try
        {
            return JsonNode.Parse(File.ReadAllText(path)) as JsonObject;
        }
        catch (JsonException e)
        {
            throw new InvalidDataException($"{path} cannot be read ({e.Message}): the dedupe state is damaged.", e);
        }
    }

    private static void Clear(string folder)
    {
        foreach (var f in Directory.EnumerateFiles(folder))
        {
            File.Delete(f);
        }
        foreach (var d in Directory.EnumerateDirectories(folder))
        {
            Directory.Delete(d, recursive: true);
        }
    }

    public DedupeStats Stats
    {
        get
        {
            lock (_gate)
            {
                return new DedupeStats(_rows, _exactCount, _fuzzyCount, _bloomMaybe, _exactLookups, _bandLookups, _candidates, _verified,
                    _exact?.InMemory ?? 0, _exact?.OnDisk ?? 0, _bands?.InMemory ?? 0, _bands?.OnDisk ?? 0, _signatures?.Count ?? 0,
                    (_exact?.Spills ?? 0) + (_bands?.Spills ?? 0),
                    (_exact?.RunSearches ?? 0) + (_bands?.RunSearches ?? 0),
                    (_exact?.BlocksRead ?? 0) + (_bands?.BlocksRead ?? 0),
                    _bloom.Bytes + (_exact?.TableBytes ?? 0) + (_bands?.TableBytes ?? 0) + (_signatures?.MemoryBytes ?? 0));
            }
        }
    }

    /// <summary>The filter, for the tests.</summary>
    internal DedupeBloom Bloom => _bloom;

    /// <summary>Closes the files without committing (a commit is the caller's).</summary>
    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            _exact?.Dispose();
            _bands?.Dispose();
            _signatures?.Dispose();
        }
    }
}
