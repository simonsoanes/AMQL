using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Server;

/// <summary>
/// The settings of the frequent-prefix store (<c>--prefix-disk</c> and its flags): a few prompt
/// prefixes seen often (a system prompt and its tools) kept on disk as engine state, so they cost no
/// prefill after a restart, a model reload or the in-memory cache letting them go.
/// </summary>
public sealed record PrefixDisk
{
    /// <summary>Whether the store runs (<c>--prefix-disk off</c> or <c>AMQL_PREFIX_DISK=0</c> turns it off).</summary>
    public bool Enabled { get; init; } = Environment.GetEnvironmentVariable("AMQL_PREFIX_DISK") != "0";

    /// <summary>The folder each model's store goes under (<c>&lt;root&gt;/&lt;id&gt;</c>); null: no store. The
    /// server sets it (<c>--prefix-dir</c>, else beside its other state); a host built in-process has none.</summary>
    public string? Root { get; init; }

    /// <summary>Sightings of the same prefix before it is written: never on first sight.</summary>
    public int Threshold { get; init; } = 3;

    /// <summary>Prefixes shorter than this are not kept: they prefill faster than they are managed.</summary>
    public int MinTokens { get; init; } = 1024;

    /// <summary>The most prefixes kept on disk per model.</summary>
    public int MaxCount { get; init; } = 8;

    /// <summary>The most bytes kept on disk per model.</summary>
    public long BudgetBytes { get; init; } = 4L << 30;

    /// <summary>Prefixes whose sightings are counted at once; past it the least seen are forgotten.</summary>
    public int MaxSightings { get; init; } = 256;

    /// <summary>A sighting count halves for each period this long without a sighting.</summary>
    public TimeSpan HalfLife { get; init; } = TimeSpan.FromDays(1);

    /// <summary>A prefix unseen this long is forgotten, and a stored one unused this long deleted.</summary>
    public TimeSpan Forget { get; init; } = TimeSpan.FromDays(7);

    /// <summary>The server's settings.</summary>
    public static PrefixDisk Defaults { get; set; } = new();

    /// <summary>The store's folder for a model, or null when there is none.</summary>
    public string? FolderFor(string id) => Enabled && Root is { } root ? Path.GetFullPath(Path.Combine(root, id)) : null;
}

/// <summary>Where a prompt's reusable prefix ends: before its first user turn, after the system
/// prompt and the tools. Found from the tokens the chat template opens turns with.</summary>
public static class PrefixBoundary
{
    /// <summary>The position of the first user turn's opener (the system block's length), or 0 when the
    /// prompt has none or the template's turn tokens are unknown.</summary>
    public static int At(int[] prompt, int? turnStart, int? userRole)
    {
        if (turnStart is not { } start || userRole is not { } user)
        {
            return 0;
        }
        for (int i = 0; i + 1 < prompt.Length; i++)
        {
            if (prompt[i] == start && prompt[i + 1] == user)
            {
                return i;
            }
        }
        return 0;
    }
}

/// <summary>
/// A model's frequent prompt prefixes on disk: what <c>GpuEngine.SaveMark</c> wrote at the end of a
/// system block seen at least <see cref="PrefixDisk.Threshold"/> times. Sightings are counted in a
/// small bounded table that survives restarts (the index file) and ages out; at most
/// <see cref="PrefixDisk.MaxCount"/> prefixes and <see cref="PrefixDisk.BudgetBytes"/> are kept, the
/// least recently used (weighted by their hits) leaving first. Every file names the model's key (its
/// container, engine geometry, adapters and KV settings) and carries a checksum; one that does not match
/// or does not read back whole is deleted and ignored. Writes run in the background at low priority,
/// to a temporary file moved into place. Thread-safe.
/// </summary>
public sealed class PrefixStore : IDisposable
{
    private const string Magic = "AMQLPFX1";
    private const int Version = 1;
    private const string Extension = ".prefix";
    private const string IndexFile = "index.json";

    private sealed class Snapshot
    {
        public required string Hash;
        public required int Tokens;
        public required long Bytes;
        public long Hits;
        public DateTime LastUsed;
        public string? File;            // once written
        public ChunkedBuffer? Pending;  // while being written
        public int[]? PendingTokens;
    }

    private sealed class Sighting
    {
        public int Count;
        public DateTime Last;
    }

    private readonly string _dir;
    private readonly string _key;
    private readonly PrefixDisk _settings;
    private readonly Action<string>? _log;
    private readonly Func<DateTime> _now;
    private readonly object _lock = new();
    private readonly Dictionary<string, Snapshot> _snapshots = new();
    private readonly Dictionary<string, Sighting> _sightings = new();
    private readonly SemaphoreSlim _writing = new(1, 1);
    private readonly List<Thread> _writers = new();
    private readonly Timer? _save;
    private bool _dirty;
    public long Written, Restored, Refused, Evicted, Corrupt;

    public PrefixStore(string dir, string key, PrefixDisk settings, Action<string>? log = null, Func<DateTime>? clock = null, bool autosave = true)
    {
        _dir = Path.GetFullPath(dir);
        _key = key;
        _settings = settings;
        _log = log;
        _now = clock ?? (() => DateTime.UtcNow);
        Directory.CreateDirectory(_dir);
        Load();
        if (autosave)
        {
            _save = new Timer(_ => Save(), null, TimeSpan.FromSeconds(30), TimeSpan.FromSeconds(30));
        }
    }

    public string Folder => _dir;

    public PrefixDisk Settings => _settings;

    /// <summary>What a stored state depends on besides its tokens: the model's fingerprint (its container's
    /// files and the engine's geometry: KV format, prefill precision, rotary tables), the adapters beside it,
    /// how an NVFP4 cache keeps its exact rows, and this format's version.</summary>
    public static string KeyOf(string fingerprint, IEnumerable<string> adapters, bool exactF16, int exactPrefix)
    {
        var text = new StringBuilder("pfx").Append(Version).Append('|').Append(fingerprint).Append('|')
            .Append(string.Join(",", adapters.OrderBy(a => a, StringComparer.Ordinal))).Append('|')
            .Append(exactF16 ? "x16" : "x32").Append(exactPrefix);
        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(text.ToString())));
    }

    /// <summary>A prefix's name in this store: its tokens hashed with the store's key.</summary>
    public string HashOf(ReadOnlySpan<int> tokens)
    {
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        sha.AppendData(Encoding.ASCII.GetBytes(_key));
        sha.AppendData(MemoryMarshal.AsBytes(tokens));
        return Convert.ToHexString(sha.GetHashAndReset()).ToLowerInvariant()[..32];
    }

    /// <summary>Counts a sighting of the prefix; its count now. A count halves for each half-life since its
    /// last sighting; past the table's size the least seen prefix is forgotten.</summary>
    public int Sight(string hash)
    {
        var now = _now();
        lock (_lock)
        {
            if (!_sightings.TryGetValue(hash, out var s))
            {
                if (_sightings.Count >= _settings.MaxSightings)
                {
                    var least = _sightings.OrderBy(p => Decayed(p.Value, now)).ThenBy(p => p.Value.Last).First();
                    _sightings.Remove(least.Key);
                }
                s = _sightings[hash] = new Sighting { Last = now };
            }
            s.Count = Decayed(s, now) + 1;
            s.Last = now;
            _dirty = true;
            return s.Count;
        }
    }

    /// <summary>The prefix's sighting count now (aged), 0 when unseen.</summary>
    public int Sightings(string hash)
    {
        lock (_lock)
        {
            return _sightings.TryGetValue(hash, out var s) ? Decayed(s, _now()) : 0;
        }
    }

    private int Decayed(Sighting s, DateTime now)
    {
        double periods = (now - s.Last) / _settings.HalfLife;
        return periods < 1 ? s.Count : periods >= 31 ? 0 : s.Count >> (int)periods;
    }

    /// <summary>Whether the prefix is stored (or being written).</summary>
    public bool Has(string hash)
    {
        lock (_lock)
        {
            return _snapshots.ContainsKey(hash);
        }
    }

    /// <summary>Whether the prefix should be written now: seen often enough and not yet stored.</summary>
    public bool Wants(string hash) => !Has(hash) && Sightings(hash) >= _settings.Threshold;

    public int Count
    {
        get
        {
            lock (_lock)
            {
                return _snapshots.Count;
            }
        }
    }

    public long Bytes
    {
        get
        {
            lock (_lock)
            {
                return _snapshots.Values.Sum(s => s.Bytes);
            }
        }
    }

    /// <summary>Keeps the state saved after <paramref name="tokens"/>, written in the background. Refused
    /// (false) before the prefix's sighting count reaches the threshold, when it is stored already, or when
    /// it alone is over the budget.</summary>
    public bool Put(string hash, int[] tokens, ChunkedBuffer state)
    {
        long bytes = HeaderBytes(tokens.Length) + state.Length + 8;
        Snapshot entry;
        lock (_lock)
        {
            if (_snapshots.ContainsKey(hash) || Sightings(hash) < _settings.Threshold)
            {
                return false;
            }
            if (bytes > _settings.BudgetBytes || _settings.MaxCount < 1)
            {
                Refused++;
                _log?.Invoke($"prefix: not stored ({tokens.Length} tokens, {Mb(bytes)} is over the {Mb(_settings.BudgetBytes)} budget)");
                return false;
            }
            entry = new Snapshot
            {
                Hash = hash, Tokens = tokens.Length, Bytes = bytes, LastUsed = _now(), Pending = state, PendingTokens = tokens,
            };
            _snapshots[hash] = entry;
            Trim(entry);
            _dirty = true;
            var writer = new Thread(() => Write(entry)) { IsBackground = true, Priority = ThreadPriority.BelowNormal, Name = "amql prefix write" };
            _writers.RemoveAll(t => !t.IsAlive);
            _writers.Add(writer);
            writer.Start();
        }
        return true;
    }

    /// <summary>The state stored for the prefix, read whole and checked, or null (none, or a file that did
    /// not read back: it is deleted). Counts a hit.</summary>
    public ChunkedBuffer? Read(string hash, ReadOnlySpan<int> tokens)
    {
        Snapshot? entry;
        ChunkedBuffer? pending;
        lock (_lock)
        {
            if (!_snapshots.TryGetValue(hash, out entry))
            {
                return null;
            }
            pending = entry.Pending?.View();
            if (pending is not null && !entry.PendingTokens.AsSpan().SequenceEqual(tokens))
            {
                return null;
            }
        }
        ChunkedBuffer state;
        if (pending is not null)
        {
            state = pending;
        }
        else
        {
            try
            {
                state = ReadFile(entry.File!, hash, tokens);
            }
            catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException or EndOfStreamException)
            {
                _log?.Invoke($"prefix: {Path.GetFileName(entry.File)} did not read back ({e.Message}); deleted");
                Interlocked.Increment(ref Corrupt);
                Forget(hash);
                return null;
            }
        }
        lock (_lock)
        {
            entry.Hits++;
            entry.LastUsed = _now();
            _dirty = true;
        }
        Interlocked.Increment(ref Restored);
        return state;
    }

    /// <summary>Deletes a stored prefix (one whose state the engine refused).</summary>
    public void Forget(string hash)
    {
        lock (_lock)
        {
            if (_snapshots.Remove(hash, out var e))
            {
                e.Pending = null;
                Delete(e.File);
                _dirty = true;
            }
        }
    }

    /// <summary>What is stored: each prefix's name, tokens, bytes, hits and last use, and the sightings counted.</summary>
    public JsonObject Describe()
    {
        lock (_lock)
        {
            var list = new JsonArray();
            foreach (var s in _snapshots.Values.OrderByDescending(Score))
            {
                list.Add(new JsonObject
                {
                    ["hash"] = s.Hash, ["tokens"] = s.Tokens, ["bytes"] = s.Bytes, ["hits"] = s.Hits,
                    ["last_used"] = s.LastUsed.ToString("O"), ["written"] = s.File is not null,
                });
            }
            return new JsonObject
            {
                ["folder"] = _dir, ["count"] = _snapshots.Count, ["bytes"] = _snapshots.Values.Sum(s => s.Bytes),
                ["max_count"] = _settings.MaxCount, ["budget_bytes"] = _settings.BudgetBytes, ["threshold"] = _settings.Threshold,
                ["min_tokens"] = _settings.MinTokens, ["sightings"] = _sightings.Count, ["prefixes"] = list,
            };
        }
    }

    /// <summary>Deletes every stored prefix and forgets every sighting; how many prefixes went.</summary>
    public int Clear()
    {
        lock (_lock)
        {
            int n = _snapshots.Count;
            foreach (var e in _snapshots.Values)
            {
                e.Pending = null;
                Delete(e.File);
            }
            _snapshots.Clear();
            _sightings.Clear();
            _dirty = true;
            Save();
            return n;
        }
    }

    // Least recently used first, each hit (up to 24) worth an hour of recency.
    private static long Score(Snapshot s) => s.LastUsed.Ticks + Math.Min(s.Hits, 24) * TimeSpan.TicksPerHour;

    // Under the lock: past the count or the budget, the lowest score goes (not the one just added).
    private void Trim(Snapshot? keep)
    {
        long total = _snapshots.Values.Sum(s => s.Bytes);
        foreach (var s in _snapshots.Values.Where(s => s != keep).OrderBy(Score).ToList())
        {
            if (_snapshots.Count <= _settings.MaxCount && total <= _settings.BudgetBytes)
            {
                break;
            }
            total -= s.Bytes;
            _snapshots.Remove(s.Hash);
            s.Pending = null;
            Delete(s.File);
            Evicted++;
            _log?.Invoke($"prefix: {s.Hash} ({s.Tokens} tokens, {s.Hits} hits) let go to keep within {_settings.MaxCount} prefixes and {Mb(_settings.BudgetBytes)}");
        }
    }

    // ── files ────────────────────────────────────────────────────────────

    private string PathOf(string hash) => Path.Combine(_dir, hash + Extension);

    private static long HeaderBytes(int tokens) => 8 + 4 + 2 * 70 + 4 + 4L * tokens + 8 + 8 + 32;

    private void Write(Snapshot entry)
    {
        _writing.Wait();
        try
        {
            ChunkedBuffer? state;
            int[]? tokens;
            lock (_lock)
            {
                state = entry.Pending?.View();
                tokens = entry.PendingTokens;
                if (state is null || tokens is null || !_snapshots.TryGetValue(entry.Hash, out var now) || now != entry)
                {
                    return;   // let go before it was written
                }
            }
            string file = PathOf(entry.Hash), temp = file + ".tmp";
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            try
            {
                using (var fs = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20, FileOptions.SequentialScan))
                {
                    LowPriority(fs);
                    WriteHeader(fs, entry.Hash, tokens, state.Length);
                    var sum = new Checksum();
                    var buffer = new byte[4 << 20];
                    int n;
                    while ((n = state.Read(buffer, 0, buffer.Length)) > 0)
                    {
                        sum.Append(buffer.AsSpan(0, n));
                        fs.Write(buffer, 0, n);
                    }
                    fs.Write(BitConverter.GetBytes(sum.Value));
                    fs.Flush(flushToDisk: true);
                }
                File.Move(temp, file, overwrite: true);
                lock (_lock)
                {
                    if (_snapshots.TryGetValue(entry.Hash, out var now) && now == entry)
                    {
                        entry.File = file;
                        entry.Pending = null;
                        entry.PendingTokens = null;
                        entry.Bytes = new FileInfo(file).Length;
                        Written++;
                        _dirty = true;
                        _log?.Invoke($"prefix: stored {tokens.Length} tokens ({Mb(entry.Bytes)}) in {System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds:F0} ms; " +
                            $"{_snapshots.Count} stored, {Mb(_snapshots.Values.Sum(s => s.Bytes))}");
                        return;
                    }
                }
                Delete(file);   // let go while it was written
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                _log?.Invoke($"prefix: could not write a prefix's state: {e.Message}");
                Delete(temp);
                Forget(entry.Hash);
            }
        }
        finally
        {
            _writing.Release();
        }
    }

    private void WriteHeader(Stream s, string hash, int[] tokens, long payload)
    {
        var head = new MemoryStream();
        using (var w = new BinaryWriter(head, Encoding.UTF8, leaveOpen: true))
        {
            w.Write(Encoding.ASCII.GetBytes(Magic));
            w.Write(Version);
            w.Write(_key);
            w.Write(hash);
            w.Write(tokens.Length);
            foreach (int t in tokens)
            {
                w.Write(t);
            }
            w.Write(_now().Ticks);
            w.Write(payload);
        }
        var bytes = head.ToArray();
        s.Write(bytes);
        s.Write(SHA256.HashData(bytes));
    }

    // The header's fields after checking its magic, version, key and digest; throws InvalidDataException.
    private (string Hash, int[] Tokens, long Payload) ReadHeader(Stream s)
    {
        long start = s.Position;
        using var r = new BinaryReader(s, Encoding.UTF8, leaveOpen: true);
        if (Encoding.ASCII.GetString(r.ReadBytes(Magic.Length)) != Magic)
        {
            throw new InvalidDataException("not a stored prefix");
        }
        if (r.ReadInt32() != Version)
        {
            throw new InvalidDataException("another version of the prefix store");
        }
        if (r.ReadString() != _key)
        {
            throw new InvalidDataException("saved by another model or under other settings");
        }
        string hash = r.ReadString();
        int count = r.ReadInt32();
        if (count <= 0 || count > (s.Length - s.Position) / 4)
        {
            throw new InvalidDataException("a bad token count");
        }
        var tokens = new int[count];
        for (int i = 0; i < count; i++)
        {
            tokens[i] = r.ReadInt32();
        }
        r.ReadInt64();   // when it was written
        long payload = r.ReadInt64();
        long end = s.Position;
        var digest = r.ReadBytes(32);
        s.Position = start;
        var head = new byte[end - start];
        s.ReadExactly(head);
        if (!SHA256.HashData(head).AsSpan().SequenceEqual(digest))
        {
            throw new InvalidDataException("its header does not match its digest");
        }
        s.Position = end + 32;
        if (payload < 0 || s.Length - s.Position != payload + 8)
        {
            throw new InvalidDataException($"truncated: {s.Length - s.Position:N0} bytes where {payload + 8:N0} were due");
        }
        return (hash, tokens, payload);
    }

    private ChunkedBuffer ReadFile(string file, string hash, ReadOnlySpan<int> tokens)
    {
        using var fs = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete, 1 << 20, FileOptions.SequentialScan);
        var (stored, held, payload) = ReadHeader(fs);
        if (stored != hash || !held.AsSpan().SequenceEqual(tokens))
        {
            throw new InvalidDataException("it holds another prefix");
        }
        var state = new ChunkedBuffer();
        var sum = new Checksum();
        var buffer = new byte[4 << 20];
        for (long left = payload; left > 0;)
        {
            int n = fs.Read(buffer, 0, (int)Math.Min(buffer.Length, left));
            if (n == 0)
            {
                throw new EndOfStreamException("cut short");
            }
            sum.Append(buffer.AsSpan(0, n));
            state.Write(buffer, 0, n);
            left -= n;
        }
        var trailer = new byte[8];
        fs.ReadExactly(trailer);
        if (BitConverter.ToUInt64(trailer) != sum.Value)
        {
            throw new InvalidDataException("its checksum does not match");
        }
        state.Position = 0;
        return state;
    }

    private void Load()
    {
        foreach (var temp in Directory.EnumerateFiles(_dir, "*" + Extension + ".tmp"))
        {
            Delete(temp);
        }
        var now = _now();
        JsonObject? index = null;
        try
        {
            string path = Path.Combine(_dir, IndexFile);
            if (File.Exists(path))
            {
                index = JsonNode.Parse(File.ReadAllText(path)) as JsonObject;
                if (index?["key"]?.GetValue<string>() != _key || index?["version"]?.GetValue<int>() != Version)
                {
                    index = null;   // another model's or another version's counts
                }
            }
        }
        catch (Exception e) when (e is IOException or JsonException or InvalidOperationException or UnauthorizedAccessException)
        {
            _log?.Invoke($"prefix: the index could not be read ({e.Message}); counting afresh");
        }
        var hits = new Dictionary<string, (long Hits, DateTime Last)>();
        foreach (var n in index?["prefixes"] as JsonArray ?? [])
        {
            if (n?["hash"]?.GetValue<string>() is { } h)
            {
                hits[h] = (n["hits"]?.GetValue<long>() ?? 0, new DateTime(n["last"]?.GetValue<long>() ?? 0, DateTimeKind.Utc));
            }
        }
        foreach (var n in index?["sightings"] as JsonArray ?? [])
        {
            if (n?["hash"]?.GetValue<string>() is { } h && n["count"]?.GetValue<int>() is { } c)
            {
                var s = new Sighting { Count = c, Last = new DateTime(n["last"]?.GetValue<long>() ?? 0, DateTimeKind.Utc) };
                if (now - s.Last <= _settings.Forget && Decayed(s, now) > 0)
                {
                    _sightings[h] = s;
                }
            }
        }
        int dropped = 0;
        foreach (var file in Directory.EnumerateFiles(_dir, "*" + Extension))
        {
            try
            {
                using var fs = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);
                var (hash, tokens, _) = ReadHeader(fs);
                var last = hits.TryGetValue(hash, out var h) ? h.Last : File.GetLastWriteTimeUtc(file);
                if (Path.GetFileNameWithoutExtension(file) != hash || now - last > _settings.Forget)
                {
                    throw new InvalidDataException("unused too long, or misnamed");
                }
                _snapshots[hash] = new Snapshot { Hash = hash, Tokens = tokens.Length, Bytes = fs.Length, Hits = h.Hits, LastUsed = last, File = file };
            }
            catch (Exception e) when (e is IOException or InvalidDataException or EndOfStreamException or UnauthorizedAccessException)
            {
                Delete(file);
                dropped++;
            }
        }
        lock (_lock)
        {
            Trim(null);
        }
        if (_snapshots.Count + dropped > 0)
        {
            _log?.Invoke($"prefix: {_snapshots.Count} stored prefix(es) kept from before ({Mb(Bytes)}), {dropped} stale or damaged deleted");
        }
    }

    /// <summary>Writes the index (sightings, hits) when it changed: atomically, beside the prefixes.</summary>
    public void Save()
    {
        string text;
        lock (_lock)
        {
            if (!_dirty)
            {
                return;
            }
            _dirty = false;
            var now = _now();
            var sightings = new JsonArray();
            foreach (var (hash, s) in _sightings.Where(p => now - p.Value.Last <= _settings.Forget))
            {
                sightings.Add(new JsonObject { ["hash"] = hash, ["count"] = s.Count, ["last"] = s.Last.Ticks });
            }
            var prefixes = new JsonArray();
            foreach (var s in _snapshots.Values)
            {
                prefixes.Add(new JsonObject { ["hash"] = s.Hash, ["hits"] = s.Hits, ["last"] = s.LastUsed.Ticks });
            }
            text = new JsonObject { ["version"] = Version, ["key"] = _key, ["sightings"] = sightings, ["prefixes"] = prefixes }.ToJsonString();
        }
        string path = Path.Combine(_dir, IndexFile), temp = path + ".tmp";
        try
        {
            File.WriteAllText(temp, text);
            File.Move(temp, path, overwrite: true);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            _log?.Invoke($"prefix: the index could not be written: {e.Message}");
            Delete(temp);
        }
    }

    /// <summary>Waits for the writes under way.</summary>
    public void Flush()
    {
        List<Thread> writers;
        lock (_lock)
        {
            writers = _writers.ToList();
        }
        foreach (var t in writers)
        {
            t.Join(TimeSpan.FromSeconds(60));
        }
    }

    public void Dispose()
    {
        _save?.Dispose();
        Flush();
        Save();
    }

    private static void Delete(string? file)
    {
        if (file is null)
        {
            return;
        }
        try
        {
            File.Delete(file);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
    }

    private static string Mb(long bytes) => $"{bytes / (1024.0 * 1024):F0} MiB";

    // ── low I/O priority for the writes (Windows; elsewhere the thread's priority alone) ──

    [StructLayout(LayoutKind.Sequential)]
    private struct IoPriorityHint
    {
        public int PriorityHint;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetFileInformationByHandle(Microsoft.Win32.SafeHandles.SafeFileHandle file, int infoClass, ref IoPriorityHint info, int size);

    private static void LowPriority(FileStream fs)
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        try
        {
            var hint = new IoPriorityHint { PriorityHint = 0 };   // IoPriorityHintVeryLow
            SetFileInformationByHandle(fs.SafeFileHandle, 12 /* FileIoPriorityHintInfo */, ref hint, Marshal.SizeOf<IoPriorityHint>());
        }
        catch (Exception e) when (e is EntryPointNotFoundException or DllNotFoundException)
        {
        }
    }
}

/// <summary>
/// A position-dependent 64-bit checksum of a byte stream (a Fletcher sum over four lanes of 64-bit
/// words), fast enough to check gigabytes as they are read. The same value however the bytes are cut.
/// </summary>
public sealed class Checksum
{
    private Vector256<ulong> _a = Vector256<ulong>.Zero, _b = Vector256<ulong>.Zero;
    private readonly byte[] _carry = new byte[32];
    private int _carried;
    private long _length;

    public void Append(ReadOnlySpan<byte> data)
    {
        _length += data.Length;
        if (_carried > 0)
        {
            int n = Math.Min(32 - _carried, data.Length);
            data[..n].CopyTo(_carry.AsSpan(_carried));
            _carried += n;
            data = data[n..];
            if (_carried < 32)
            {
                return;
            }
            Block(_carry);
            _carried = 0;
        }
        int whole = data.Length / 32 * 32;
        var vectors = MemoryMarshal.Cast<byte, Vector256<ulong>>(data[..whole]);
        var a = _a;
        var b = _b;
        foreach (var v in vectors)
        {
            a += v;
            b += a;
        }
        _a = a;
        _b = b;
        data[whole..].CopyTo(_carry);
        _carried = data.Length - whole;
    }

    private void Block(ReadOnlySpan<byte> block)
    {
        var w = MemoryMarshal.Cast<byte, ulong>(block);
        _a += Vector256.Create(w[0], w[1], w[2], w[3]);
        _b += _a;
    }

    public ulong Value
    {
        get
        {
            var a = _a;
            var b = _b;
            if (_carried > 0)
            {
                var last = new byte[32];
                _carry.AsSpan(0, _carried).CopyTo(last);
                var w = MemoryMarshal.Cast<byte, ulong>(last);
                a += Vector256.Create(w[0], w[1], w[2], w[3]);
                b += a;
            }
            ulong h = (ulong)_length * 0x9E3779B97F4A7C15UL;
            for (int i = 0; i < 4; i++)
            {
                h = (h ^ a.GetElement(i)) * 0x100000001B3UL;
                h = (h ^ b.GetElement(i)) * 0xFF51AFD7ED558CCDUL;
                h ^= h >> 33;
            }
            return h;
        }
    }
}
