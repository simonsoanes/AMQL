using System.Text;

namespace Amql.Server;

/// <summary>
/// How a batching model keeps prompt state between requests: in GPU memory
/// while it is in use, then (when a folder is given) on disk. Set from the
/// server's flags and each model's <c>--config</c> entry.
/// </summary>
public sealed record KvPaging
{
    /// <summary>Seconds a kept sequence may sit unused before its GPU memory
    /// is released (paged to disk first when the disk tier is on); 0 never, -1 (the default)
    /// is <see cref="IdleFor"/>'s choice.</summary>
    public double IdleSeconds { get; init; } = -1;

    /// <summary>The idle time when none is set, with the disk tier on: the state moves to disk and is loaded back.</summary>
    public const double IdleToDisk = 300;

    /// <summary>The idle time in force. Left to the default, a state lives for <see cref="ExpireSeconds"/> after
    /// its last use either way: with the disk tier, in GPU memory for the first <see cref="IdleToDisk"/> seconds
    /// and then on disk; with none there is nowhere for it to go, so it stays in GPU memory for all of it (a
    /// conversation picked up after six minutes read every token again). It still leaves earlier when active
    /// work needs the memory.</summary>
    public double IdleFor(bool disk) => IdleSeconds >= 0 ? IdleSeconds : disk ? Math.Min(IdleToDisk, ExpireSeconds) : ExpireSeconds;

    /// <summary>A hard cap on the GPU memory unused kept sequences may hold; past it the
    /// least recently used leave first. 0 (the default) is no hard cap: the cache grows
    /// into whatever device memory is free beyond <see cref="GpuReserveBytes"/> and releases
    /// it again when active work needs the room — so a server with memory to spare keeps
    /// more prompts warm, and one under load gives it back.</summary>
    public long GpuBudgetBytes { get; init; } = 0;

    /// <summary>Device memory the prefix cache leaves free for active work (a prompt's
    /// scratch and growing caches, the dense decode cache, a safety margin) when its budget
    /// is dynamic (<see cref="GpuBudgetBytes"/> 0). Kept sequences leave, least recently used
    /// first, while free memory is below this. -1 (the default) is auto: a quarter of the
    /// memory free once the model loaded, at least 1 GiB and at most 4 GiB. A fixed 4 GiB kept
    /// no prefix at all for a model that fills most of its GPU (Qwen4-35B-A3B on a 32 GB card
    /// leaves about 2 GB), so every turn read its whole conversation again. A request that
    /// needs more than is free still evicts kept prefixes first (BatchScheduler.Reserve).</summary>
    public long GpuReserveBytes { get; init; } = -1;

    /// <summary>The reserve in force: <see cref="GpuReserveBytes"/>, or auto's given the
    /// device memory free after the model loaded.</summary>
    public long ReserveFor(long freeAfterLoad) =>
        GpuReserveBytes >= 0 ? GpuReserveBytes : Math.Clamp(Math.Max(0, freeAfterLoad) / 4, 1L << 30, 4L << 30);

    /// <summary>The share of all memory that may be in use, whoever uses it (<c>--memory-limit</c>). -1 (the
    /// default) is <see cref="DefaultLimit"/> on a machine whose device memory is the host's, where the system and
    /// other programs need some of it, and none on a card of its own, where <see cref="GpuReserveBytes"/> is the rule.</summary>
    public double MemoryLimit { get; init; } = -1;

    public const double DefaultLimit = 0.95;

    /// <summary>Kept sequences a model holds on to while others compete for the memory (<c>--kv-gpu-min</c>): above
    /// it they leave for active work, below it new requests wait their turn instead. -1 (the default) is a 32nd of
    /// all memory with a memory limit in force and none without.</summary>
    public long GpuMinimumBytes { get; init; } = -1;

    /// <summary>The bounds in force on a device with this much memory in all.</summary>
    public KvBounds BoundsFor(long total, bool unified, long freeAfterLoad)
    {
        bool limited = total > 0 && (MemoryLimit >= 0 || unified);
        long margin = limited ? (long)(total * (1 - (MemoryLimit >= 0 ? MemoryLimit : DefaultLimit))) : 0;
        // A limit that was asked for is not tightened by the automatic reserve.
        long floor = MemoryLimit >= 0 && limited && GpuReserveBytes < 0 ? margin : Math.Max(margin, ReserveFor(freeAfterLoad));
        return new KvBounds(floor, GpuMinimumBytes >= 0 ? GpuMinimumBytes : limited ? total / 32 : 0, limited, limited ? total / 10 : 0);
    }

    /// <summary>The disk tier's folder for this model, or null with the disk tier off.</summary>
    public string? DiskDir { get; init; }

    /// <summary>Whether <see cref="DiskDir"/> is only for restarts (<c>--kv-restart</c>): what is kept in GPU memory is
    /// written when the model is closed or handed to a successor, and read back by the prompts that go on from it. A
    /// sequence released for any other reason (idle, over a budget) is dropped, as without a disk tier.</summary>
    public bool RestartOnly { get; init; }

    /// <summary>Bytes the disk tier may hold; past it the oldest files are deleted. -1 (the default) is
    /// <see cref="DiskBudget"/>'s choice.</summary>
    public long DiskBudgetBytes { get; init; } = -1;

    /// <summary>The disk budget in force. Unset: 1 GiB for the disk tier, which writes all day, and 16 GiB when only a
    /// restart writes, where everything kept in memory goes at once and is read back or expires soon after.</summary>
    public long DiskBudget => DiskBudgetBytes >= 0 ? DiskBudgetBytes : RestartOnly ? 16L << 30 : 1L << 30;

    /// <summary>Whether a sequence that leaves GPU memory is written to disk: always with the disk tier, only when the
    /// model is closing with <see cref="RestartOnly"/>.</summary>
    public bool Pages(bool closing) => DiskDir is not null && (closing || !RestartOnly);

    /// <summary>Seconds after its last use a paged-out state is deleted; 0 never.</summary>
    public double ExpireSeconds { get => _expire ?? 1800; init => _expire = value; }

    private readonly double? _expire;

    /// <summary>Whether a sequence past the idle time leaves only once memory runs short (<see cref="KvBounds.Short"/>):
    /// where a limit on the whole machine's memory pushes kept sequences out anyway, there is no disk for them to go
    /// to and no time was asked for. Until then a conversation can be picked up hours later.</summary>
    public bool IdleOnlyWhenShort(bool disk, bool limited) => limited && !disk && IdleSeconds < 0 && _expire is null;

    /// <summary>With an NVFP4 KV cache, how many of a conversation's first
    /// positions stay at f32: -1 (auto) through the end of its first user
    /// message (system prompt, tools and the first instruction: the intent),
    /// 0 none, or that many tokens.</summary>
    public int ExactPrefix { get; init; } = -1;

    /// <summary>Whether those positions are FP16 (the default: half f32's
    /// memory, ~2e-4 relative rounding, no measurable difference on Qwen 3.5 4B)
    /// rather than f32 (<c>--kv-exact-format f32</c>).</summary>
    public bool ExactF16 { get; init; } = true;

    /// <summary>Prompts saved up to fewer tokens than this are not paged out:
    /// they prefill again faster than they load.</summary>
    public int MinPageTokens { get; init; } = 512;

    /// <summary>The server's defaults (<c>--kv-*</c> flags), which a model's <c>kv_dir</c> may override.</summary>
    public static KvPaging Defaults { get; set; } = new();

    /// <summary>The server-wide root for the disk tier (<c>--kv-dir</c>); each model gets a folder under it.</summary>
    public static string? DiskRoot { get; set; }

    /// <summary>Whether the disk tier is on for models that name no folder of their own (<c>--kv-disk</c>).</summary>
    public static bool DiskEnabled { get; set; }

    /// <summary>Whether models without the disk tier keep their prompt state across a restart (<c>--kv-restart</c>).</summary>
    public static bool RestartEnabled { get; set; }

    /// <summary>The paging for one model: its own folder when it names one,
    /// else <c>&lt;--kv-dir&gt;/&lt;id&gt;</c>, else <c>kv-cache</c> under its container (with <c>--kv-restart</c>
    /// alone, that folder for restarts only).</summary>
    public static KvPaging For(string id, string containerPath, string? ownDir)
    {
        string? dir = ownDir ?? (DiskRoot is { } root ? Path.Combine(root, id)
            : DiskEnabled ? Path.Combine(containerPath, "kv-cache") : null);
        bool restartOnly = dir is null && RestartEnabled;
        dir ??= restartOnly ? Path.Combine(containerPath, "kv-cache") : null;
        return Defaults with { DiskDir = dir is null ? null : Path.GetFullPath(dir), RestartOnly = restartOnly };
    }
}

/// <summary>How much memory kept sequences leave alone. <paramref name="Floor"/> is what stays free;
/// <paramref name="Minimum"/> what they may hold on to while active work competes with them; <paramref name="Limited"/>
/// whether the floor is a limit on the whole machine's memory, which holds with no reply running too.
/// <paramref name="Spare"/> is what sequences past the idle time leave free above the floor: room for a conversation to
/// come from a peer, which takes its size twice for a moment, and for a new one to begin.</summary>
public readonly record struct KvBounds(long Floor, long Minimum, bool Limited, long Spare = 0)
{
    /// <summary>Whether sequences past the idle time are to leave.</summary>
    public bool Short(long free) => free < Floor + Spare;

    /// <summary>Whether the oldest kept sequence leaves. Without a limit only a running reply (on any model of the
    /// process) needs the memory: the next turn of a kept conversation takes no more with its sequence than without.
    /// The minimum stays until half the floor is gone too: by then the machine is what is at risk.</summary>
    public bool Leaves(long free, long kept, int working) =>
        kept > 0 && free < Floor && (Limited || working > 0) && (kept > Minimum || free < Floor / 2);

    /// <summary>Whether a request that needs this much can join the running ones: what is kept above the minimum
    /// makes room for it. Always without a limit, where the device itself says when it is full.</summary>
    public bool Fits(long need, long free, long kept) => !Limited || free + Math.Max(0, kept - Minimum) - need >= Floor;
}

/// <summary>
/// A model's paged-out prompt states on disk: what a GPU engine's
/// <c>SaveMark</c> wrote, under the prompt tokens it was saved after. Each
/// model has its own folder; a file records the model's fingerprint (its
/// container and engine geometry), so a state is only restored under the
/// weights and layout that made it, and others are deleted when found. The
/// oldest go first past the size budget, and every one after the expiry time.
/// Writes run off the caller's thread; a state being written can still be taken.
/// Thread-safe.
/// </summary>
public sealed class KvPageStore : IDisposable
{
    private const string Magic = "AMQLKV01";
    private const string Extension = ".kvpage";

    private sealed class Entry
    {
        public required int[] Tokens;
        public required long Bytes;
        public required DateTime LastUsed;
        public string? File;           // once written
        public ChunkedBuffer? Pending; // while being written
    }

    private readonly string _dir;
    private readonly string _fingerprint;
    private readonly long _budget;
    private readonly TimeSpan? _expire;
    private readonly Action<string>? _log;
    private readonly List<Entry> _entries = new();
    private readonly object _lock = new();
    private readonly Timer _sweep;
    private Task _writes = Task.CompletedTask;
    public long PagedOut, Restored, Expired, Evicted;

    public KvPageStore(string dir, string fingerprint, long budgetBytes, double expireSeconds, Action<string>? log = null)
    {
        _dir = Path.GetFullPath(dir);
        _fingerprint = fingerprint;
        _budget = budgetBytes;
        _expire = expireSeconds > 0 ? TimeSpan.FromSeconds(expireSeconds) : null;
        _log = log;
        Directory.CreateDirectory(_dir);
        Load();
        _sweep = new Timer(_ => Sweep(DateTime.UtcNow), null, TimeSpan.FromSeconds(30), TimeSpan.FromSeconds(30));
    }

    public string Folder => _dir;

    /// <summary>Bytes held on disk and being written.</summary>
    public long Bytes
    {
        get
        {
            lock (_lock)
            {
                return _entries.Sum(e => e.Bytes);
            }
        }
    }

    public int Count
    {
        get
        {
            lock (_lock)
            {
                return _entries.Count;
            }
        }
    }

    /// <summary>A model's fingerprint: its engine geometry and its container's
    /// files (names, sizes, times), so a rebuilt container never restores
    /// another's state.</summary>
    public static string Fingerprint(string containerPath, string geometry)
    {
        var sb = new StringBuilder(geometry).Append('|');
        foreach (var f in new DirectoryInfo(containerPath).GetFiles().OrderBy(f => f.Name, StringComparer.Ordinal))
        {
            if (f.Name.StartsWith(Amql.Vindex3.ModelSettings.FileName, StringComparison.Ordinal))
            {
                continue;   // how it is served, not what it computes: the formats that matter are in the geometry
            }
            sb.Append(f.Name).Append(':').Append(f.Length).Append(':').Append(f.LastWriteTimeUtc.Ticks).Append(';');
        }
        return Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(Encoding.UTF8.GetBytes(sb.ToString())));
    }

    /// <summary>Told of a state the store lets go of without giving it back (past the budget,
    /// expired, replaced by a newer one, a write that failed), with its bytes: a distributed
    /// model's state is a record of pages on its nodes, which must be dropped there too. Called
    /// under the store's lock, on any thread: it should only take note.</summary>
    public Action<Stream>? Dropped { get; set; }

    /// <summary>Keeps a state saved after <paramref name="tokens"/>; it is
    /// written to disk in the background. Refused (false) when it alone is
    /// over the budget. <paramref name="elsewhere"/>: bytes the state holds
    /// outside it (a distributed model's pages on its nodes), counted in the budget.</summary>
    public bool Put(int[] tokens, ChunkedBuffer state, DateTime lastUsed, long elsewhere = 0)
    {
        long bytes = HeaderBytes(tokens.Length) + state.Length + elsewhere;
        if (bytes > _budget)
        {
            _log?.Invoke($"kv: not paged out ({tokens.Length} tokens, {Mb(bytes)} is over the {Mb(_budget)} disk budget)");
            return false;
        }
        var entry = new Entry { Tokens = tokens, Bytes = bytes, LastUsed = lastUsed, Pending = state };
        lock (_lock)
        {
            // A state saved after the same tokens replaces the older one.
            foreach (var same in _entries.Where(e => e.Tokens.AsSpan().SequenceEqual(tokens)).ToList())
            {
                Remove(same);
            }
            _entries.Add(entry);
            Trim();
            PagedOut++;
            _writes = _writes.ContinueWith(_ => Write(entry), TaskScheduler.Default);
        }
        _log?.Invoke($"kv: paged out {tokens.Length} tokens ({Mb(bytes)}); {Count} on disk, {Mb(Bytes)}");
        return true;
    }

    /// <summary>Takes the state whose tokens the prompt starts with and goes
    /// on past, the longest such: its tokens and its bytes, read here, and
    /// gone from the store. Null when none matches.</summary>
    public (int Mark, ChunkedBuffer State)? Take(int[] prompt)
    {
        Entry? best;
        lock (_lock)
        {
            best = _entries.Where(e => e.Tokens.Length < prompt.Length && prompt.AsSpan(0, e.Tokens.Length).SequenceEqual(e.Tokens))
                .MaxBy(e => e.Tokens.Length);
            if (best is null)
            {
                return null;
            }
            _entries.Remove(best);
        }
        try
        {
            // One being written is read through a view of its own: the writer reads it too.
            var state = best.Pending?.View() ?? ReadState(best.File!, best.Tokens.Length);
            Delete(best.File);
            Interlocked.Increment(ref Restored);
            return (best.Tokens.Length, state);
        }
        catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            _log?.Invoke($"kv: could not read a paged-out state: {e.Message}");
            Delete(best.File);
            return null;
        }
    }

    /// <summary>Deletes the states unused for longer than the expiry time.</summary>
    public void Sweep(DateTime now)
    {
        if (_expire is not { } expire)
        {
            return;
        }
        List<Entry> old;
        lock (_lock)
        {
            old = _entries.Where(e => now - e.LastUsed > expire).ToList();
            foreach (var e in old)
            {
                Remove(e);
                Expired++;
            }
        }
        if (old.Count > 0)
        {
            _log?.Invoke($"kv: {old.Count} paged-out state(s) expired; {Count} on disk, {Mb(Bytes)}");
        }
    }

    // Past the budget, the least recently used go first. Under the lock.
    private void Trim()
    {
        long total = _entries.Sum(e => e.Bytes);
        foreach (var e in _entries.OrderBy(e => e.LastUsed).ToList())
        {
            if (total <= _budget)
            {
                break;
            }
            total -= e.Bytes;
            Remove(e);
            Evicted++;
        }
    }

    // Under the lock: the file goes now, or once it is written.
    private void Remove(Entry e)
    {
        _entries.Remove(e);
        if (Dropped is { } dropped)
        {
            try
            {
                dropped(e.Pending?.View() ?? ReadState(e.File!, e.Tokens.Length));
            }
            catch (Exception x) when (x is IOException or InvalidDataException or UnauthorizedAccessException or EndOfStreamException)
            {
                _log?.Invoke($"kv: a dropped state could not be read: {x.Message}");
            }
        }
        e.Pending = null;
        Delete(e.File);
    }

    private void Write(Entry entry)
    {
        ChunkedBuffer? state;
        lock (_lock)
        {
            state = entry.Pending;
            if (state is null || !_entries.Contains(entry))
            {
                return;   // taken or removed before it was written
            }
        }
        string file = Path.Combine(_dir, Guid.NewGuid().ToString("N") + Extension);
        string temp = file + ".tmp";
        try
        {
            using (var fs = new FileStream(temp, FileMode.CreateNew, FileAccess.Write, FileShare.None, 1 << 20, FileOptions.SequentialScan))
            {
                WriteHeader(fs, entry.Tokens, entry.LastUsed);
                state.View().CopyTo(fs, 4 << 20);
            }
            File.Move(temp, file);
            lock (_lock)
            {
                if (_entries.Contains(entry))
                {
                    entry.File = file;
                    entry.Pending = null;
                    return;
                }
            }
            Delete(file);   // taken or removed while it was written
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            _log?.Invoke($"kv: could not write a paged-out state: {e.Message}");
            Delete(temp);
            lock (_lock)
            {
                if (_entries.Contains(entry))
                {
                    Remove(entry);
                }
            }
        }
    }

    private void Load()
    {
        foreach (var temp in Directory.EnumerateFiles(_dir, "*" + Extension + ".tmp"))
        {
            Delete(temp);
        }
        int kept = 0, dropped = 0;
        var now = DateTime.UtcNow;
        foreach (var file in Directory.EnumerateFiles(_dir, "*" + Extension))
        {
            try
            {
                using var fs = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read);
                var (tokens, lastUsed, fingerprint) = ReadHeader(fs);
                if (fingerprint != _fingerprint || (_expire is { } expire && now - lastUsed > expire))
                {
                    fs.Dispose();
                    Delete(file);
                    dropped++;
                    continue;
                }
                _entries.Add(new Entry { Tokens = tokens, Bytes = fs.Length, LastUsed = lastUsed, File = file });
                kept++;
            }
            catch (Exception e) when (e is IOException or InvalidDataException or EndOfStreamException)
            {
                Delete(file);
                dropped++;
            }
        }
        lock (_lock)
        {
            Trim();
        }
        if (kept + dropped > 0)
        {
            _log?.Invoke($"kv: {_entries.Count} paged-out state(s) kept from before ({Mb(Bytes)}), {dropped} stale deleted");
        }
    }

    private static long HeaderBytes(int tokens) => Magic.Length + 4 + 64 + 8 + 4 + 4L * tokens;

    private void WriteHeader(Stream s, int[] tokens, DateTime lastUsed)
    {
        using var w = new BinaryWriter(s, Encoding.UTF8, leaveOpen: true);
        w.Write(Encoding.ASCII.GetBytes(Magic));
        var fp = Encoding.ASCII.GetBytes(_fingerprint.PadRight(64)[..64]);
        w.Write(fp.Length);
        w.Write(fp);
        w.Write(lastUsed.ToUniversalTime().Ticks);
        w.Write(tokens.Length);
        foreach (int t in tokens)
        {
            w.Write(t);
        }
    }

    private static (int[] Tokens, DateTime LastUsed, string Fingerprint) ReadHeader(Stream s)
    {
        using var r = new BinaryReader(s, Encoding.UTF8, leaveOpen: true);
        if (Encoding.ASCII.GetString(r.ReadBytes(Magic.Length)) != Magic)
        {
            throw new InvalidDataException("not a paged-out state");
        }
        int fpLength = r.ReadInt32();
        if (fpLength is < 0 or > 256)
        {
            throw new InvalidDataException("bad fingerprint");
        }
        string fp = Encoding.ASCII.GetString(r.ReadBytes(fpLength)).TrimEnd();
        var lastUsed = new DateTime(r.ReadInt64(), DateTimeKind.Utc);
        int count = r.ReadInt32();
        if (count <= 0 || count > (s.Length - s.Position) / 4)
        {
            throw new InvalidDataException("bad token count");
        }
        var tokens = new int[count];
        for (int i = 0; i < count; i++)
        {
            tokens[i] = r.ReadInt32();
        }
        return (tokens, lastUsed, fp);
    }

    private ChunkedBuffer ReadState(string file, int tokens)
    {
        using var fs = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, FileOptions.SequentialScan);
        var (stored, _, fingerprint) = ReadHeader(fs);
        if (fingerprint != _fingerprint || stored.Length != tokens)
        {
            throw new InvalidDataException("the file changed under the store");
        }
        var state = new ChunkedBuffer();
        fs.CopyTo(state, 4 << 20);
        state.Position = 0;
        return state;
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

    /// <summary>Waits until every state put so far is on disk (or its write has failed).</summary>
    public void Flush()
    {
        Task writes;
        lock (_lock)
        {
            writes = _writes;
        }
        writes.Wait();
    }

    private static string Mb(long bytes) => $"{bytes / (1024.0 * 1024):F0} MiB";

    public void Dispose()
    {
        _sweep.Dispose();
        Task writes;
        lock (_lock)
        {
            writes = _writes;
        }
        writes.Wait(TimeSpan.FromSeconds(30));
    }
}

/// <summary>A growable in-memory stream of 16 MiB chunks: holds a saved state
/// past the 2 GiB a <see cref="MemoryStream"/> can.</summary>
public sealed class ChunkedBuffer : Stream
{
    private const int Chunk = 16 << 20;
    private readonly List<byte[]> _chunks;
    private long _length, _position;

    public ChunkedBuffer()
    {
        _chunks = new();
    }

    private ChunkedBuffer(List<byte[]> chunks, long length)
    {
        _chunks = chunks;
        _length = length;
    }

    /// <summary>A reader over the same bytes from the start, with a position
    /// of its own (for reading on another thread; neither may write then).</summary>
    public ChunkedBuffer View() => new(_chunks, _length);

    public override bool CanRead => true;
    public override bool CanSeek => true;
    public override bool CanWrite => true;
    public override long Length => _length;

    public override long Position
    {
        get => _position;
        set => _position = Math.Clamp(value, 0, _length);
    }

    public override int Read(byte[] buffer, int offset, int count) => Read(buffer.AsSpan(offset, count));

    public override int Read(Span<byte> buffer)
    {
        int total = 0;
        while (buffer.Length > 0 && _position < _length)
        {
            int at = (int)(_position % Chunk);
            int n = (int)Math.Min(Math.Min(buffer.Length, Chunk - at), _length - _position);
            _chunks[(int)(_position / Chunk)].AsSpan(at, n).CopyTo(buffer);
            buffer = buffer[n..];
            _position += n;
            total += n;
        }
        return total;
    }

    public override void Write(byte[] buffer, int offset, int count) => Write(buffer.AsSpan(offset, count));

    public override void Write(ReadOnlySpan<byte> buffer)
    {
        while (buffer.Length > 0)
        {
            int index = (int)(_position / Chunk), at = (int)(_position % Chunk);
            while (_chunks.Count <= index)
            {
                _chunks.Add(NewChunk());
            }
            int n = Math.Min(buffer.Length, Chunk - at);
            buffer[..n].CopyTo(_chunks[index].AsSpan(at));
            buffer = buffer[n..];
            _position += n;
            _length = Math.Max(_length, _position);
        }
    }

    // Not cleared: Length bounds every read.
    private static byte[] NewChunk() => GC.AllocateUninitializedArray<byte>(Chunk);

    /// <summary>Appends exactly <paramref name="bytes"/> bytes of a stream, read straight into the buffer's own memory, and
    /// goes back to the start. <see cref="Length"/> tells how much came when it throws. For a new buffer.</summary>
    public async Task ReceiveAsync(Stream from, long bytes, CancellationToken cancel)
    {
        while (_length < bytes)
        {
            int index = (int)(_length / Chunk), at = (int)(_length % Chunk);
            if (_chunks.Count <= index)
            {
                _chunks.Add(NewChunk());
            }
            int n = await from.ReadAsync(_chunks[index].AsMemory(at, (int)Math.Min(Chunk - at, bytes - _length)), cancel).ConfigureAwait(false);
            if (n == 0)
            {
                throw new EndOfStreamException($"{_length} of {bytes} bytes came");
            }
            _length += n;
        }
        _position = 0;
    }

    /// <summary>Writes the whole buffer to a stream from its own memory; its position stays.</summary>
    public async Task SendAsync(Stream to, CancellationToken cancel)
    {
        for (long at = 0; at < _length; at += Chunk)
        {
            await to.WriteAsync(_chunks[(int)(at / Chunk)].AsMemory(0, (int)Math.Min(Chunk, _length - at)), cancel).ConfigureAwait(false);
        }
    }

    public override long Seek(long offset, SeekOrigin origin) => Position = origin switch
    {
        SeekOrigin.Begin => offset,
        SeekOrigin.Current => _position + offset,
        _ => _length + offset,
    };

    public override void SetLength(long value) => throw new NotSupportedException();

    public override void Flush()
    {
    }
}
