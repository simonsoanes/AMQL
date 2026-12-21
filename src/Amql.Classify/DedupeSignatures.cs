using System.Buffers.Binary;
using System.Text.Json.Nodes;
using Microsoft.Win32.SafeHandles;

namespace Amql.Classify;

/// <summary>
/// The MinHash signature of every row kept for fuzzy matching, in arrival order: a fixed record of the row's id
/// (8 bytes) and one byte of each of the 128 MinHash values, so slot <c>s</c> is at byte <c>136·s</c>. Appended in
/// 1 MiB writes; read one record at a time (the operating system caches the file, which is what bounds its memory).
/// <para>After a crash the records past the last commit are kept but never read (<c>ignored</c> in the state): the
/// band entries that point at them were not committed either, or belong to rows that are read again.</para>
/// Not thread-safe: the owner locks.
/// </summary>
internal sealed class DedupeSignatures : IDisposable
{
    public const int SignatureBytes = DedupeText.Permutations;
    public const int RecordBytes = 8 + SignatureBytes;
    private const int PendingRecords = 1 << 13;     // about 1.1 MB

    private readonly FileStream? _file;
    private readonly SafeFileHandle? _handle;
    private readonly List<byte[]>? _memory;
    private readonly byte[] _pending = new byte[PendingRecords * RecordBytes];
    private int _pendingCount;
    private long _written;
    private long _committed;
    private readonly List<(long From, long To)> _ignored = new();

    /// <summary>The signatures in <paramref name="path"/> as <paramref name="state"/> describes them (null: a new
    /// file); <paramref name="path"/> null keeps them in memory.</summary>
    public DedupeSignatures(string? path, JsonObject? state)
    {
        if (path is null)
        {
            _memory = new List<byte[]>();
            return;
        }
        if (state is null && File.Exists(path))
        {
            File.Delete(path);
        }
        _file = new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.Read | FileShare.Delete, 1, FileOptions.RandomAccess);
        _handle = _file.SafeFileHandle;
        long records = _file.Length / RecordBytes;
        if (state is not null)
        {
            _committed = ClassifyCounts.Long(state["count"]);
            foreach (var pair in (state["ignored"] as JsonArray ?? []).OfType<JsonArray>())
            {
                _ignored.Add((ClassifyCounts.Long(pair[0]), ClassifyCounts.Long(pair[1])));
            }
            if (records < _committed)
            {
                throw new InvalidDataException($"{path} holds {records} signatures; the dedupe state says {_committed} were committed: the state is damaged.");
            }
            // Records past the commit, and slots a spilled band entry may name though their record never reached the
            // file: never read, never given to another row.
            long end = Math.Max(records, ClassifyCounts.Long(state["reserved"]));
            if (end > _committed)
            {
                _ignored.Add((_committed, end));
            }
            records = end;
        }
        _file.SetLength(records * RecordBytes);  // a torn last record goes; reserved slots are zeros
        _written = records;
    }

    /// <summary>Records appended, committed or not (slots in use).</summary>
    public long Count => _written + _pendingCount;

    /// <summary>Bytes held in memory: the write buffer, or every record when kept in memory.</summary>
    public long MemoryBytes => _pending.Length + (_memory?.Sum(c => (long)c.Length) ?? 0);

    /// <summary>Appends a row's signature; returns its slot.</summary>
    public long Append(ulong id, ReadOnlySpan<byte> signature)
    {
        long slot = Count;
        var record = _pending.AsSpan(_pendingCount * RecordBytes, RecordBytes);
        BinaryPrimitives.WriteUInt64LittleEndian(record, id);
        signature.CopyTo(record[8..]);
        _pendingCount++;
        if (_pendingCount == PendingRecords)
        {
            WritePending();
        }
        return slot;
    }

    private void WritePending()
    {
        if (_pendingCount == 0)
        {
            return;
        }
        var bytes = _pending.AsSpan(0, _pendingCount * RecordBytes);
        if (_memory is not null)
        {
            _memory.Add(bytes.ToArray());
        }
        else
        {
            RandomAccess.Write(_handle!, bytes, _written * RecordBytes);
        }
        _written += _pendingCount;
        _pendingCount = 0;
    }

    /// <summary>The id and signature at a slot; false when the slot is past the end or was left by a crash.</summary>
    public bool TryRead(long slot, out ulong id, Span<byte> signature)
    {
        id = 0;
        if (slot < 0 || slot >= Count)
        {
            return false;
        }
        foreach (var (from, to) in _ignored)
        {
            if (slot >= from && slot < to)
            {
                return false;
            }
        }
        Span<byte> record = stackalloc byte[RecordBytes];
        if (slot >= _written)
        {
            _pending.AsSpan((int)(slot - _written) * RecordBytes, RecordBytes).CopyTo(record);
        }
        else if (_memory is not null)
        {
            long at = 0;
            foreach (var chunk in _memory)
            {
                long n = chunk.Length / RecordBytes;
                if (slot < at + n)
                {
                    chunk.AsSpan((int)(slot - at) * RecordBytes, RecordBytes).CopyTo(record);
                    break;
                }
                at += n;
            }
        }
        else
        {
            int done = 0;
            while (done < RecordBytes)
            {
                int n = RandomAccess.Read(_handle!, record[done..], slot * RecordBytes + done);
                if (n <= 0)
                {
                    return false;
                }
                done += n;
            }
        }
        id = BinaryPrimitives.ReadUInt64LittleEndian(record);
        record[8..].CopyTo(signature);
        return true;
    }

    /// <summary>Writes what is buffered and syncs the file: every signature so far survives a crash.</summary>
    public void Commit()
    {
        if (_memory is not null)
        {
            return;
        }
        WritePending();
        _file!.Flush(flushToDisk: true);
        _committed = _written;
    }

    public JsonObject State() => new()
    {
        ["count"] = _committed,
        ["ignored"] = new JsonArray(_ignored.Select(r => (JsonNode?)new JsonArray(r.From, r.To)).ToArray()),
    };

    public void Dispose() => _file?.Dispose();
}
