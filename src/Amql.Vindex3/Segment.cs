using System.IO.MemoryMappedFiles;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Amql.Cluster;
using Amql.Cluster.Memory;
using Amql.Cluster.Storage;
using Amql.Safetensors;

namespace Amql.Vindex3;

public sealed class SegmentFormat
{
    public const uint CurrentSchema = 1;
    public const int HeaderLengthBytes = 8;
    public const int PayloadAlignment = 16;
}

/// <summary>One tensor table entry of a segment header: name relative to
/// the object ("3.self_attn.q_proj.weight"), storage dtype label (the
/// safetensors uppercase spelling passes through), shape, and the byte
/// range inside the payload region.</summary>
public sealed record SegmentTensor(string Name, string Dtype, long[] Shape, long Offset, long Len);

/// <summary>The JSON header framing a segment payload. Mirrors the
/// safetensors file framing with 16-byte payload alignment.</summary>
public sealed record SegmentHeader(int Schema, string Representation, List<SegmentTensor> Tensors);

/// <summary>Result of writing one segment: the hashes the index records
/// (payload-only and whole-file), plus the payload byte count.</summary>
public sealed record SegmentWriteResult(long PayloadBytes, string PayloadSha256Hex, string SegmentSha256Hex);

/// <summary>
/// Writes a VINDEX3 <c>.bin</c> segment — the reference's
/// <c>encode/segment.rs</c> layout:
///
/// <code>
/// [8 bytes u64 LE: header length]
/// [header JSON, space-padded so 8 + headerLen ≡ 0 (mod 16)]
/// [payload bytes, in tensor-table order]
/// </code>
///
/// Table order is deterministic — sorted by name — payload written in the
/// same order, offsets still recorded relative to the payload start. Two
/// SHA-256s are computed incrementally during the single streaming pass
/// (a whole-stack segment can exceed the 2 GiB single-array ceiling, so
/// the file is never buffered whole).
/// </summary>
public static class SegmentWriter
{
    public static SegmentWriteResult Write(
        string path,
        string representationId,
        IEnumerable<NamedTensorData> tensors)
    {
        var ordered = tensors.OrderBy(t => t.Name, StringComparer.Ordinal).ToArray();
        foreach (var tensor in ordered)
        {
            tensor.Validate();
        }

        var entries = new List<(NamedTensorData Tensor, long From)>();
        long cursor = 0;
        foreach (var tensor in ordered)
        {
            entries.Add((tensor, cursor));
            cursor += tensor.PayloadLength;
        }

        // ── header JSON ──────────────────────────────────────────────────
        using var buffer = new MemoryStream();
        using (var writer = new Utf8JsonWriter(buffer))
        {
            writer.WriteStartObject();
            writer.WriteNumber("schema", SegmentFormat.CurrentSchema);
            writer.WriteString("representation", representationId);
            writer.WritePropertyName("tensors");
            writer.WriteStartArray();
            foreach (var (tensor, from) in entries)
            {
                writer.WriteStartObject();
                writer.WriteString("name", tensor.Name);
                writer.WriteString("dtype", tensor.Dtype.Label());
                writer.WritePropertyName("shape");
                writer.WriteStartArray();
                foreach (var dim in tensor.Shape)
                {
                    writer.WriteNumberValue(dim);
                }
                writer.WriteEndArray();
                writer.WriteNumber("offset", from);
                writer.WriteNumber("len", tensor.PayloadLength);
                writer.WriteEndObject();
            }
            writer.WriteEndArray();
            writer.WriteEndObject();
            writer.Flush();
        }

        var headerJson = buffer.ToArray();
        int pad = (SegmentFormat.PayloadAlignment -
                   ((SegmentFormat.HeaderLengthBytes + headerJson.Length) % SegmentFormat.PayloadAlignment)) %
                  SegmentFormat.PayloadAlignment;

        // The stored length is the PADDED header length, so the reader's
        // `payload = 8 + storedLen` lands exactly on the aligned boundary —
        // same convention as the safetensors framing.
        int storedLength = headerJson.Length + pad;

        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        using var payloadSha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using var fileSha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using (var file = File.Create(path))
        {
            Span<byte> length = stackalloc byte[SegmentFormat.HeaderLengthBytes];
            BitConverter.TryWriteBytes(length, (ulong)storedLength);
            file.Write(length);
            fileSha.AppendData(length);

            file.Write(headerJson);
            fileSha.AppendData(headerJson);

            if (pad > 0)
            {
                var filler = new byte[pad];
                Array.Fill(filler, (byte)0x20);
                file.Write(filler);
                fileSha.AppendData(filler);
            }

            foreach (var (tensor, _) in entries)
            {
                long written = 0;
                foreach (var chunk in tensor.PayloadChunks())
                {
                    file.Write(chunk);
                    fileSha.AppendData(chunk);
                    payloadSha.AppendData(chunk);
                    written += chunk.Length;
                }
                if (written != tensor.PayloadLength)
                {
                    throw new ContainerException(
                        $"tensor '{tensor.Name}': wrote {written} payload bytes, expected {tensor.PayloadLength}");
                }
            }
        }

        return new SegmentWriteResult(
            PayloadBytes: cursor,
            PayloadSha256Hex: Convert.ToHexStringLower(payloadSha.GetHashAndReset()),
            SegmentSha256Hex: Convert.ToHexStringLower(fileSha.GetHashAndReset()));
    }
}

/// <summary>A named tensor's raw payload being written somewhere (a
/// safetensors file or a VINDEX3 segment).</summary>
public sealed record NamedTensorData
{
    public required string Name { get; init; }
    public required Dtype Dtype { get; init; }
    public required long[] Shape { get; init; }

    private readonly byte[]? _data;

    /// <summary>The raw payload. For a tensor backed by <see cref="Source"/>
    /// this reads it afresh on every access; writers stream
    /// <see cref="PayloadChunks"/> instead.</summary>
    public byte[] Data
    {
        get => _data ?? ReadSource();
        init => _data = value;
    }

    /// <summary>Chunked payload for tensors beyond the 2 GiB single-buffer
    /// ceiling — when present its concatenation IS the payload and
    /// <see cref="Data"/> is ignored.</summary>
    public IReadOnlyList<byte[]>? Chunks { get; init; }

    /// <summary>A lazy payload, <c>(offset, count) → bytes</c>, typically a
    /// read from a memory-mapped checkpoint. Nothing is read until the
    /// tensor is written, so a container far larger than memory encodes with
    /// one chunk in flight. <see cref="SourceLength"/> is the payload size.</summary>
    public Func<long, int, byte[]>? Source { get; init; }

    public long SourceLength { get; init; }

    private bool FromSource => _data is null && Chunks is null && Source is not null;

    public long PayloadLength => Chunks is { } chunks
        ? chunks.Sum(c => (long)c.Length)
        : FromSource ? SourceLength : Data.Length;

    /// <summary>The payload as consecutive buffers, read lazily when the
    /// tensor is backed by <see cref="Source"/>.</summary>
    public IEnumerable<byte[]> PayloadChunks(int chunkBytes = 64 * 1024 * 1024)
    {
        if (Chunks is { } chunks)
        {
            foreach (var chunk in chunks)
            {
                yield return chunk;
            }
        }
        else if (FromSource)
        {
            for (long done = 0; done < SourceLength; done += chunkBytes)
            {
                yield return Source!(done, (int)Math.Min(chunkBytes, SourceLength - done));
            }
        }
        else
        {
            yield return Data;
        }
    }

    private byte[] ReadSource()
    {
        if (Source is null || SourceLength == 0)
        {
            return Array.Empty<byte>();
        }
        if (SourceLength > Array.MaxLength)
        {
            throw new ContainerException(
                $"tensor '{Name}' holds {SourceLength} bytes, over the single-buffer ceiling: read it with PayloadChunks");
        }
        return Source(0, (int)SourceLength);
    }

    /// <summary>Shape/dtype/payload agreement — the reference's tensor
    /// fact validation.</summary>
    public void Validate()
    {
        long elements = 1;
        foreach (var dim in Shape)
        {
            if (dim < 0)
            {
                throw new ContainerException($"tensor '{Name}': negative shape dimension");
            }
            elements = checked(elements * dim);
        }
        long expected = Dtype == Dtype.FP4
            ? checked((elements + 1) / 2) // two elements per packed byte
            : checked(elements * Dtype.ElementSize());
        if (PayloadLength != expected)
        {
            throw new ContainerException(
                $"tensor '{Name}': payload has {PayloadLength} bytes but dtype {Dtype.Label()} " +
                $"shape [{string.Join(",", Shape)}] requires {expected}");
        }
    }
}

/// <summary>
/// A segment providing random access to tensor payloads (payload start from
/// the header, offsets relative to it). The reader parses the JSON header only;
/// payload bytes are read on demand. With <see cref="SegmentIo.Direct"/> (the
/// default) one-shot loads (<see cref="SegmentRead.Once"/>, <see cref="ReadTo"/>)
/// go through Amql.Cluster's storage engine, unbuffered, and reads that may be
/// repeated (<see cref="SegmentRead.Repeated"/>, <see cref="ReadInto"/>) through
/// the memory map, which is made only when such a read happens: on Windows an open map or cached handle
/// costs every unbuffered read of the file a cache coherency check, measured
/// at about a fifth of the drive's rate lost. With <c>AMQL_SEGMENT_IO=mmap</c> the file
/// is mapped on open and every read copies from the map, as before.
/// </summary>
public sealed class SegmentFile : IDisposable
{
    private MemoryMappedFile? _mapped;
    private MemoryMappedViewAccessor? _accessor;
    private readonly Dictionary<string, SegmentTensor> _byName;

    private SegmentFile(
        string path,
        SegmentHeader header,
        long payloadStart,
        long fileLength,
        MemoryMappedFile? mapped,
        MemoryMappedViewAccessor? accessor)
    {
        Path = path;
        Header = header;
        PayloadStart = payloadStart;
        FileLength = fileLength;
        _mapped = mapped;
        _accessor = accessor;
        _byName = header.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
    }

    public string Path { get; }
    public SegmentHeader Header { get; }
    public long PayloadStart { get; }
    public long FileLength { get; }

    private readonly object _mapLock = new();

    /// <summary>The read-only view of the whole file, mapped on first use.</summary>
    private MemoryMappedViewAccessor Accessor
    {
        get
        {
            if (Volatile.Read(ref _accessor) is { } ready)
            {
                return ready;
            }
            lock (_mapLock)
            {
                if (_accessor is null)
                {
                    ObjectDisposedException.ThrowIf(_disposed, this);
                    var (mapped, accessor) = Map(Path);
                    _mapped = mapped;
                    Volatile.Write(ref _accessor, accessor);
                }
                return _accessor;
            }
        }
    }

    private static (MemoryMappedFile, MemoryMappedViewAccessor) Map(string path)
    {
        var mapped = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        SegmentIo.CountMap();
        try
        {
            return (mapped, mapped.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read));
        }
        catch
        {
            mapped.Dispose();
            throw;
        }
    }

    /// <summary>Opens the file for unbuffered reads, or null when that is off or fails (the map serves then).</summary>
    private static DirectFile? TryOpenDirect(string path)
    {
        if (!SegmentIo.Direct)
        {
            return null;
        }
        try
        {
            var file = DirectFile.Open(path);
            SegmentIo.CountDirect();
            return file;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ClusterException or DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    /// <summary>Bytes at a file offset into an array, through the engine.</summary>
    private static unsafe void ReadDirect(DirectFile file, long at, byte[] buffer, int count)
    {
        if (count == 0)
        {
            return;
        }
        fixed (byte* p = buffer)
        {
            using var target = NativeBuffer.Wrap((nint)p, count, BufferKind.Host);
            SegmentIo.Engine.ReadAsync(file, at, target, 0, count).GetAwaiter().GetResult();
        }
    }

    /// <summary>Bytes at a file offset through a temporary view, unmapped before it returns.</summary>
    private static void ReadThroughView(MemoryMappedFile mapped, long offset, byte[] buffer)
    {
        using var view = mapped.CreateViewAccessor(offset, buffer.Length, MemoryMappedFileAccess.Read);
        view.ReadArray(0, buffer, 0, buffer.Length);
    }

    public static SegmentFile Open(string path)
    {
        // With direct I/O on, neither the unbuffered handle nor a lasting map is
        // opened here: the header is read through a temporary view, unmapped at
        // once. On Windows, opening a file unbuffered drops its pages from the
        // cache, which a process that only reads it repeatedly (lean, disk, CPU
        // paths) relies on; and a lingering map or cached handle (a plain read
        // leaves one for a while after its handle closes) slows every unbuffered
        // read after it. A short-lived view does neither. The unbuffered handle is
        // opened by the first one-shot read, the lasting map by the first repeated one.
        bool direct = SegmentIo.Direct;
        MemoryMappedFile? mapped = null;
        MemoryMappedViewAccessor? accessor = null;
        MemoryMappedFile? temporary = null;
        try
        {
            if (direct)
            {
                temporary = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
            }
            else
            {
                (mapped, accessor) = Map(path);
            }
            long fileLength = new FileInfo(path).Length;
            if (fileLength < SegmentFormat.HeaderLengthBytes)
            {
                throw new ContainerException($"segment '{path}': {fileLength} bytes is too short for a header");
            }
            long headerLength;
            if (temporary is not null)
            {
                var lengthBytes = new byte[SegmentFormat.HeaderLengthBytes];
                ReadThroughView(temporary, 0, lengthBytes);
                headerLength = BitConverter.ToInt64(lengthBytes);
            }
            else
            {
                headerLength = accessor!.ReadInt64(0);
            }
            long payloadStart = checked(SegmentFormat.HeaderLengthBytes + headerLength);
            if (headerLength < 0 || payloadStart > fileLength)
            {
                throw new ContainerException($"segment '{path}': header claims {headerLength} bytes, file is {fileLength}");
            }
            if ((payloadStart % SegmentFormat.PayloadAlignment) != 0)
            {
                throw new ContainerException(
                    $"segment '{path}': 8 + header length ({payloadStart}) is not a multiple of {SegmentFormat.PayloadAlignment}");
            }

            var headerBytes = new byte[headerLength];
            if (temporary is not null)
            {
                ReadThroughView(temporary, SegmentFormat.HeaderLengthBytes, headerBytes);
                temporary.Dispose();
                temporary = null;
            }
            else
            {
                accessor!.ReadArray(SegmentFormat.HeaderLengthBytes, headerBytes, 0, checked((int)headerLength));
            }

            SegmentHeader header;
            try
            {
                header = JsonSerializer.Deserialize<SegmentHeader>(headerBytes, ViJson.Options)
                         ?? throw new ContainerException($"segment '{path}': empty header");
            }
            catch (JsonException e)
            {
                throw new ContainerException($"segment '{path}': malformed header JSON: {e.Message}", e);
            }

            if (header.Schema != SegmentFormat.CurrentSchema)
            {
                throw new ContainerException(
                    $"segment '{path}': schema {header.Schema} is not supported (expected {SegmentFormat.CurrentSchema})");
            }

            foreach (var tensor in header.Tensors)
            {
                if (tensor.Name.Length == 0 || tensor.Offset < 0 || tensor.Len < 0)
                {
                    throw new ContainerException($"segment '{path}': invalid tensor table entry");
                }
            }

            return new SegmentFile(path, header, payloadStart, fileLength, mapped, accessor);
        }
        catch
        {
            accessor?.Dispose();
            mapped?.Dispose();
            temporary?.Dispose();
            throw;
        }
    }

    public bool Contains(string name) => _byName.ContainsKey(name);

    /// <summary>Names <paramref name="name"/> a tensor that is <paramref name="bytes"/> bytes of
    /// <paramref name="of"/> from <paramref name="byteOffset"/> on, read as <paramref name="dtype"/>
    /// [<paramref name="shape"/>]: one expert's rows of a packed expert tensor, say. It reads like any
    /// tensor of the segment but is not in its header (so not listed, exported or hashed).</summary>
    public void AddView(string name, string of, long byteOffset, long bytes, string dtype, long[] shape)
    {
        var source = GetTensor(of);
        if (byteOffset < 0 || bytes <= 0 || byteOffset + bytes > source.Len)
        {
            throw new ContainerException($"a view of '{of}' at {byteOffset} for {bytes} bytes falls outside its {source.Len}");
        }
        if (_byName.TryGetValue(name, out var known))
        {
            if (known.Offset == source.Offset + byteOffset && known.Len == bytes)
            {
                return;
            }
            throw new ContainerException($"segment '{Path}' already has a tensor '{name}'");
        }
        _byName[name] = new SegmentTensor(name, dtype, shape, source.Offset + byteOffset, bytes);
    }

    public SegmentTensor GetTensor(string name)
    {
        if (_byName.TryGetValue(name, out var tensor))
        {
            return tensor;
        }
        throw new ContainerException($"segment '{Path}' has no tensor '{name}'");
    }

    /// <summary>Copies a tensor payload region out of the segment: a one-shot
    /// read (<see cref="SegmentRead.Once"/>) through the storage engine when
    /// direct I/O is on, a read that may be repeated through the memory map
    /// (see <see cref="SegmentIo"/>). The caller owns widening; this returns
    /// storage bytes.</summary>
    public byte[] ReadBytes(string name, SegmentRead read = SegmentRead.Repeated)
    {
        var tensor = GetTensor(name);
        if (tensor.Len > int.MaxValue)
        {
            throw new ContainerException(
                $"tensor '{name}' is {tensor.Len} bytes — over the single-buffer ceiling; " +
                "read it chunked (ReadBytes(name, offset, count))");
        }
        var buffer = GC.AllocateUninitializedArray<byte>((int)tensor.Len);
        if (tensor.Len > 0)
        {
            CopyOut(checked(PayloadStart + tensor.Offset), buffer, (int)tensor.Len, read);
        }
        return buffer;
    }

    /// <summary>A one-shot <see cref="ReadBytes(string, SegmentRead)"/> returning
    /// while the storage-engine read is in flight (into a pinned array), so many
    /// small tensors can be read at once; a map read completes before it returns.</summary>
    public Task<byte[]> ReadBytesAsync(string name)
    {
        var tensor = GetTensor(name);
        if (tensor.Len == 0 || tensor.Len > int.MaxValue || Direct is not { } file)
        {
            return Task.FromResult(ReadBytes(name, SegmentRead.Once));
        }
        int count = (int)tensor.Len;
        var buffer = GC.AllocateUninitializedArray<byte>(count, pinned: true);
        var target = NativeBuffer.Wrap(System.Runtime.InteropServices.Marshal.UnsafeAddrOfPinnedArrayElement(buffer, 0), count, BufferKind.Host);
        var read = SegmentIo.Engine.ReadAsync(file, checked(PayloadStart + tensor.Offset), target, 0, count);
        return Finish(read, buffer);

        static async Task<byte[]> Finish(Task read, byte[] buffer)
        {
            await read.ConfigureAwait(false);
            return buffer;
        }
    }

    // ── direct (unbuffered) reads ────────────────────────────────────────────

    private DirectFile? _direct;
    private bool _directTried;
    private bool _disposed;
    private readonly object _directLock = new();

    /// <summary>The segment opened for unbuffered reads, or null when
    /// <see cref="SegmentIo.Direct"/> is off or the open failed (the map serves
    /// then). A segment opened with direct I/O off opens it here if the switch
    /// is turned on later.</summary>
    private DirectFile? Direct
    {
        get
        {
            if (!SegmentIo.Direct)
            {
                return null;
            }
            lock (_directLock)
            {
                if (!_directTried && !_disposed)
                {
                    _directTried = true;
                    _direct = TryOpenDirect(Path);
                }
                return _direct;
            }
        }
    }

    /// <summary>Whether this segment's one-shot reads go through the storage engine.
    /// Asking opens the unbuffered handle, which on Windows drops the file's pages
    /// from the cache: ask only on a one-shot path.</summary>
    public bool ReadsDirect => Direct is not null;

    /// <summary><paramref name="count"/> bytes at absolute file offset
    /// <paramref name="at"/> into a managed array: a one-shot read through the
    /// storage engine when direct I/O is on (whatever the size, so no map is made
    /// for it), anything else from the map. The array is pinned for the read only.</summary>
    private void CopyOut(long at, byte[] buffer, int count, SegmentRead read)
    {
        if (read == SegmentRead.Once && Direct is { } file)
        {
            ReadDirect(file, at, buffer, count);
            return;
        }
        Accessor.ReadArray(at, buffer, 0, count);
    }

    /// <summary>
    /// Copies <paramref name="count"/> bytes of a tensor's payload, from
    /// <paramref name="offset"/> within it, into native memory: host memory, or
    /// GPU memory (a <see cref="BufferKind.Device"/> buffer) with the bytes never
    /// passing through a managed array; a one-shot read. With direct I/O on, the storage engine
    /// reads it (a host destination whose address is congruent with the file
    /// offset modulo <see cref="DirectFile.BlockSize"/> is filled by the drive
    /// itself, others through a pinned slot); with it off, it is copied from the
    /// map (into GPU memory by a synchronous copy).
    /// </summary>
    public void ReadTo(string name, long offset, NativeBuffer destination, long destinationOffset, long count) =>
        ReadToAsync(name, offset, destination, destinationOffset, count).GetAwaiter().GetResult();

    /// <summary>As <see cref="ReadTo"/>, returning while a storage-engine read is
    /// in flight (a map copy is done before it returns). The destination must stay
    /// valid until the task completes.</summary>
    public unsafe Task ReadToAsync(string name, long offset, NativeBuffer destination, long destinationOffset, long count)
    {
        var tensor = GetTensor(name);
        if (offset < 0 || count < 0 || offset + count > tensor.Len)
        {
            throw new ContainerException(
                $"segment '{Path}': range [{offset}, {offset + count}) is outside '{name}' ({tensor.Len} bytes)");
        }
        if (destinationOffset < 0 || destinationOffset + count > destination.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(destinationOffset),
                $"[{destinationOffset}, {destinationOffset + count}) is outside a {destination.Length}-byte buffer");
        }
        if (count == 0)
        {
            return Task.CompletedTask;
        }
        long at = checked(PayloadStart + tensor.Offset + offset);
        if (Direct is { } file)
        {
            return SegmentIo.Engine.ReadAsync(file, at, destination, destinationOffset, count);
        }
        var accessor = Accessor;
        byte* map = null;
        var view = accessor.SafeMemoryMappedViewHandle;
        view.AcquirePointer(ref map);
        try
        {
            byte* from = map + accessor.PointerOffset + at;
            if (destination.IsHostAccessible)
            {
                Buffer.MemoryCopy(from, (void*)destination.HostAt(destinationOffset), count, count);
            }
            else
            {
                const int Piece = 1 << 30;
                for (long done = 0; done < count; done += Piece)
                {
                    int n = (int)Math.Min(Piece, count - done);
                    destination.Write(destinationOffset + done, new ReadOnlySpan<byte>(from + done, n));
                }
            }
        }
        finally
        {
            view.ReleasePointer();
        }
        return Task.CompletedTask;
    }

    /// <summary>The absolute file offset of a tensor's payload byte (for
    /// choosing a block-congruent destination address).</summary>
    public long FileOffsetOf(string name, long offset) => checked(PayloadStart + GetTensor(name).Offset + offset);

    /// <summary>Copies a sub-range of a tensor's payload into a caller's
    /// buffer (pooled, so streaming a tensor allocates nothing per chunk).
    /// Safe to call from several threads at once. Always from the memory map
    /// (made on first use): the CPU paths call this per row, often from inside
    /// parallel loops, where the page cache is what they want.</summary>
    public void ReadInto(string name, long offset, byte[] buffer, int count)
    {
        var tensor = GetTensor(name);
        if (offset < 0 || count < 0 || offset + count > tensor.Len || count > buffer.Length)
        {
            throw new ContainerException(
                $"segment '{Path}': range [{offset}, {offset + count}) is outside '{name}' ({tensor.Len} bytes)");
        }
        if (count > 0)
        {
            Accessor.ReadArray(checked(PayloadStart + tensor.Offset + offset), buffer, 0, count);
        }
    }

    /// <summary>As <see cref="ReadInto"/>, into native memory.</summary>
    public unsafe void ReadMapped(string name, long offset, IntPtr destination, int count)
    {
        var tensor = GetTensor(name);
        if (offset < 0 || count < 0 || offset + count > tensor.Len)
        {
            throw new ContainerException(
                $"segment '{Path}': range [{offset}, {offset + count}) is outside '{name}' ({tensor.Len} bytes)");
        }
        var accessor = Accessor;
        accessor.SafeMemoryMappedViewHandle.ReadSpan(
            checked((ulong)(accessor.PointerOffset + PayloadStart + tensor.Offset + offset)), new Span<byte>((void*)destination, count));
    }

    public byte[] ReadBytes(string name, long offset, int count, SegmentRead read = SegmentRead.Repeated)
    {
        var tensor = GetTensor(name);
        if (offset < 0 || count < 0 || offset + count > tensor.Len)
        {
            throw new ContainerException(
                $"segment '{Path}': range [{offset}, {offset + count}) is outside '{name}' ({tensor.Len} bytes)");
        }
        var buffer = GC.AllocateUninitializedArray<byte>(count);
        if (count > 0)
        {
            CopyOut(checked(PayloadStart + tensor.Offset + offset), buffer, count, read);
        }
        return buffer;
    }

    /// <summary>All payload bytes, contiguous, in table order (offset 0 is
    /// the first entry). Used by integrity verification.</summary>
    public byte[] ReadPayload()
    {
        long payloadEnd = PayloadStart;
        foreach (var tensor in Header.Tensors)
        {
            payloadEnd = Math.Max(payloadEnd, PayloadStart + tensor.Offset + tensor.Len);
        }
        long length = payloadEnd - PayloadStart;
        var buffer = new byte[length];
        if (length > 0)
        {
            CopyOut(PayloadStart, buffer, checked((int)length), SegmentRead.Once);
        }
        return buffer;
    }

    public void Dispose()
    {
        lock (_directLock)
        {
            _disposed = true;
            _direct?.Dispose();
            _direct = null;
            _directTried = true;
        }
        lock (_mapLock)
        {
            _accessor?.Dispose();
            _mapped?.Dispose();
            _accessor = null;
            _mapped = null;
        }
    }
}