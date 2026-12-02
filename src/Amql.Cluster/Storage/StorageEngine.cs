using System.Collections.Concurrent;
using Amql.Cluster.Gpu;
using Amql.Cluster.Memory;

namespace Amql.Cluster.Storage;

public sealed class StorageOptions
{
    /// <summary>Requests in flight per engine (NVMe wants 16-64 for full bandwidth).</summary>
    public int QueueDepth { get; init; } = 32;

    /// <summary>Request size for direct host I/O.</summary>
    public int ChunkBytes { get; init; } = 2 << 20;

    /// <summary>Pinned staging slot size for GPU transfers and unaligned edges.</summary>
    public int StagingBytes { get; init; } = 8 << 20;

    /// <summary>Pinned staging slots (each <see cref="StagingBytes"/>).</summary>
    public int StagingSlots { get; init; } = 8;

    /// <summary>Use GPUDirect Storage (cuFile) for GPU targets when present. Env AMQL_GDS=0 turns it off.</summary>
    public bool UseGpuDirectStorage { get; init; } = true;
}

/// <summary>
/// Moves file bytes to and from host or GPU memory with the CPU out of the
/// data path. Per target:
/// <list type="bullet">
/// <item>Host, pinned and unified memory: the drive DMAs straight in
/// (unbuffered, through io_uring / an I/O ring / pool threads).</item>
/// <item>Discrete GPU memory: GPUDirect Storage where the platform has it
/// (Linux, cuFile + nvidia-fs); otherwise the drive DMAs into pinned slots
/// and the GPU copy engine DMAs them on, the two overlapped so the slower
/// link sets the pace. The CPU only queues work.</item>
/// </list>
/// Requests need no alignment: aligned interiors go direct, unaligned edges
/// pass through a pinned slot.
/// </summary>
public sealed class StorageEngine : IDisposable
{
    private readonly StorageOptions _options;
    private readonly IBlockQueue _queue;
    private readonly ConcurrentDictionary<int, SlotPool> _pools = new();

    public StorageEngine(StorageOptions? options = null)
    {
        _options = options ?? new StorageOptions();
        IBlockQueue? q = null;
        string? why = null;
        if (OperatingSystem.IsLinux())
        {
            q = IoUringQueue.TryCreate(_options.QueueDepth, out why);
        }
        else if (OperatingSystem.IsWindows())
        {
            q = IoRingQueue.TryCreate(_options.QueueDepth, out why);
        }
        _queue = q ?? new ThreadQueue(_options.QueueDepth);
        QueueFallbackReason = q == null ? why : null;
    }

    /// <summary>The host I/O path: "io_uring", "ioring", or "threads".</summary>
    public string HostPath => _queue.Name;

    /// <summary>Why the kernel queue was not used, when it was not.</summary>
    public string? QueueFallbackReason { get; }

    /// <summary>How reads into this GPU's memory travel.</summary>
    public string GpuPath(GpuDevice gpu)
    {
        if (gpu.Integrated)
        {
            return "unified memory (direct)";
        }
        if (_options.UseGpuDirectStorage && CuFile.Available)
        {
            return CuFile.KernelDriverLoaded ? "gpudirect storage (cuFile)" : "cuFile compatibility mode (nvidia-fs not loaded)";
        }
        return $"pinned pipeline via {HostPath}";
    }

    /// <summary>Reads <paramref name="length"/> bytes at <paramref name="fileOffset"/> into the buffer.</summary>
    public Task ReadAsync(DirectFile file, long fileOffset, NativeBuffer destination, long destinationOffset, long length) =>
        TransferAsync(file, write: false, fileOffset, destination, destinationOffset, length);

    /// <summary>Writes <paramref name="length"/> bytes from the buffer at <paramref name="fileOffset"/>.</summary>
    public Task WriteAsync(DirectFile file, long fileOffset, NativeBuffer source, long sourceOffset, long length) =>
        TransferAsync(file, write: true, fileOffset, source, sourceOffset, length);

    private async Task TransferAsync(DirectFile file, bool write, long fileOffset, NativeBuffer buffer, long bufferOffset, long length)
    {
        buffer.CheckRange(bufferOffset, length);
        if (!write && fileOffset + length > file.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(length), $"read past the end of {file.Path} ({file.Length:N0} B)");
        }
        if (length == 0)
        {
            return;
        }
        if (buffer.Kind == BufferKind.Device)
        {
            if (_options.UseGpuDirectStorage && CuFile.TryRegister(file))
            {
                await GpuDirectAsync(file, write, fileOffset, buffer, bufferOffset, length).ConfigureAwait(false);
            }
            else
            {
                await StagedAsync(file, write, fileOffset, buffer, bufferOffset, length).ConfigureAwait(false);
            }
        }
        else
        {
            await HostAsync(file, write, fileOffset, buffer, bufferOffset, length).ConfigureAwait(false);
        }
        if (write)
        {
            file.Extend(fileOffset + length);
        }
    }

    // ---------------- host targets ----------------

    /// <summary>
    /// The aligned middle goes straight between file and buffer; the unaligned
    /// head and tail (if any) go through a slot.
    /// </summary>
    private async Task HostAsync(DirectFile file, bool write, long fileOffset, NativeBuffer buffer, long bufferOffset, long length)
    {
        nint address = buffer.HostAt(bufferOffset);
        if (!file.Unbuffered)
        {
            await ParallelAsync(file, write, fileOffset, address, length).ConfigureAwait(false);
            return;
        }
        const int B = DirectFile.BlockSize;
        // Direct I/O needs file offset and address congruent modulo the block.
        if (((fileOffset - (long)address) & (B - 1)) != 0)
        {
            await StagedAsync(file, write, fileOffset, buffer, bufferOffset, length).ConfigureAwait(false);
            return;
        }
        long head = (B - (fileOffset & (B - 1))) & (B - 1);
        head = Math.Min(head, length);
        long body = (length - head) & ~(long)(B - 1);
        long tail = length - head - body;

        // A read whose tail is the end of the file can read the whole last
        // block when the buffer has room for it (the drive returns the short count).
        if (!write && tail > 0 && fileOffset + length == file.Length && bufferOffset + length + (B - tail) <= buffer.Length)
        {
            body += tail;
            tail = 0;
        }

        var parts = new List<Task>(3);
        if (head > 0)
        {
            parts.Add(StagedAsync(file, write, fileOffset, buffer, bufferOffset, head));
        }
        if (body > 0)
        {
            parts.Add(ParallelAsync(file, write, fileOffset + head, address + (nint)head, NativeBuffer.RoundUp(body, B), body));
        }
        if (tail > 0)
        {
            parts.Add(StagedAsync(file, write, fileOffset + head + body, buffer, bufferOffset + head + body, tail));
        }
        await Task.WhenAll(parts).ConfigureAwait(false);
    }

    private Task ParallelAsync(DirectFile file, bool write, long fileOffset, nint address, long length) =>
        ParallelAsync(file, write, fileOffset, address, length, length);

    /// <summary>Splits a range into chunks and keeps the queue full.</summary>
    private async Task ParallelAsync(DirectFile file, bool write, long fileOffset, nint address, long ioLength, long needed)
    {
        int chunk = _options.ChunkBytes;
        int n = (int)((ioLength + chunk - 1) / chunk);
        var inflight = new List<Task>(Math.Min(n, _queue.Depth));
        long got = 0;
        for (int i = 0; i < n; i++)
        {
            long off = (long)i * chunk;
            int len = (int)Math.Min(chunk, ioLength - off);
            inflight.Add(OneAsync(file, write, fileOffset + off, address + (nint)off, len, Math.Min(len, Math.Max(0, needed - off))));
            if (inflight.Count >= _queue.Depth)
            {
                var done = await Task.WhenAny(inflight).ConfigureAwait(false);
                inflight.Remove(done);
                await done.ConfigureAwait(false);
            }
        }
        await Task.WhenAll(inflight).ConfigureAwait(false);
        _ = got;
    }

    /// <summary>One request, re-issued for the remainder if the kernel returns short before <paramref name="needed"/>.</summary>
    private async Task OneAsync(DirectFile file, bool write, long offset, nint address, int length, long needed)
    {
        int done = 0;
        while (done < needed)
        {
            int n = await _queue.SubmitAsync(file, write, address + done, length - done, offset + done).ConfigureAwait(false);
            if (n <= 0)
            {
                throw new EndOfStreamException($"{file.Path}: {(write ? "wrote" : "read")} {done} of {needed} B at {offset}");
            }
            done += n;
        }
    }

    // ---------------- GPU targets ----------------

    /// <summary>cuFile: requests in parallel threads (cuFileRead is synchronous), the drive DMAing into the GPU.</summary>
    private async Task GpuDirectAsync(DirectFile file, bool write, long fileOffset, NativeBuffer buffer, long bufferOffset, long length)
    {
        var gpu = buffer.Device!;
        bool registered = length >= 16 << 20 && CuFile.RegisterBuffer(buffer.DevicePointer, buffer.Length);
        try
        {
            int chunk = _options.StagingBytes;
            int n = (int)((length + chunk - 1) / chunk);
            int next = -1;
            var workers = new Task[Math.Min(n, Math.Max(1, _options.StagingSlots))];
            for (int w = 0; w < workers.Length; w++)
            {
                workers[w] = Task.Factory.StartNew(() =>
                {
                    gpu.Bind();
                    int i;
                    while ((i = Interlocked.Increment(ref next)) < n)
                    {
                        long off = (long)i * chunk;
                        long len = Math.Min(chunk, length - off);
                        long done = 0;
                        while (done < len)
                        {
                            long k = CuFile.Transfer(file, write, buffer.DevicePointer, bufferOffset + off + done, len - done, fileOffset + off + done);
                            if (k <= 0)
                            {
                                throw new EndOfStreamException($"{file.Path}: cuFile moved {done} of {len} B");
                            }
                            done += k;
                        }
                    }
                }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            }
            await Task.WhenAll(workers).ConfigureAwait(false);
        }
        finally
        {
            if (registered)
            {
                CuFile.DeregisterBuffer(buffer.DevicePointer);
            }
        }
    }

    /// <summary>
    /// Through pinned slots: each slot covers an aligned block range, the
    /// drive DMAs into it, then either the GPU copy engine (device) or a
    /// memcpy (unaligned host edges) moves the wanted bytes. Writes run the
    /// other way and read-modify-write partial blocks.
    /// </summary>
    private async Task StagedAsync(DirectFile file, bool write, long fileOffset, NativeBuffer buffer, long bufferOffset, long length)
    {
        const int B = DirectFile.BlockSize;
        var pool = Pool(buffer.Device);
        // Chunks split on block boundaries of the file, so no two chunks
        // share a block (a partial-block write reads, merges and writes it).
        long span = pool.SlotBytes - B;
        long origin = fileOffset & ~(long)(B - 1);
        long end = fileOffset + length;
        var inflight = new List<Task>();
        for (long at = origin; at < end; at += span)
        {
            long from = Math.Max(at, fileOffset);
            long len = Math.Min(at + span, end) - from;
            inflight.Add(StagedChunkAsync(file, write, from, buffer, bufferOffset + (from - fileOffset), len, pool));
            if (inflight.Count >= pool.Count)
            {
                var done = await Task.WhenAny(inflight).ConfigureAwait(false);
                inflight.Remove(done);
                await done.ConfigureAwait(false);
            }
        }
        await Task.WhenAll(inflight).ConfigureAwait(false);
    }

    private async Task StagedChunkAsync(DirectFile file, bool write, long fileOffset, NativeBuffer buffer, long bufferOffset, long length, SlotPool pool)
    {
        const int B = DirectFile.BlockSize;
        long start = file.Unbuffered ? fileOffset & ~(long)(B - 1) : fileOffset;
        long lead = fileOffset - start;
        long end = file.Unbuffered ? NativeBuffer.RoundUp(fileOffset + length, B) : fileOffset + length;
        int io = (int)(end - start);
        var slot = await pool.RentAsync().ConfigureAwait(false);
        try
        {
            nint s = slot.Pointer;
            if (!write)
            {
                long need = lead + length;
                await OneAsync(file, false, start, s, io, need).ConfigureAwait(false);
                await ToBufferAsync(buffer, bufferOffset, s + (nint)lead, length, pool).ConfigureAwait(false);
                return;
            }

            // Write: partial first/last blocks keep the bytes already on disk.
            if (file.Unbuffered && (lead != 0 || end != fileOffset + length))
            {
                long have = Math.Max(0, Math.Min(file.Length, end) - start);
                if (have > 0)
                {
                    await _queue.SubmitAsync(file, false, s, (int)NativeBuffer.RoundUp(have, B), start).ConfigureAwait(false);
                }
                if (have < io)
                {
                    Clear(s + (nint)have, (int)(io - have));
                }
            }
            await FromBufferAsync(buffer, bufferOffset, s + (nint)lead, length, pool).ConfigureAwait(false);
            await OneAsync(file, true, start, s, io, io).ConfigureAwait(false);
        }
        finally
        {
            pool.Return(slot);
        }
    }

    private static async Task ToBufferAsync(NativeBuffer buffer, long offset, nint from, long length, SlotPool pool)
    {
        if (buffer.IsHostAccessible)
        {
            Copy(from, buffer.HostAt(offset), length);
            return;
        }
        var stream = pool.Stream!;
        stream.CopyHostToDevice(buffer.DeviceAt(offset), from, length);
        var e = stream.Record();
        await Task.Factory.StartNew(e.WaitAndRelease, CancellationToken.None, TaskCreationOptions.None, TaskScheduler.Default).ConfigureAwait(false);
    }

    private static async Task FromBufferAsync(NativeBuffer buffer, long offset, nint to, long length, SlotPool pool)
    {
        if (buffer.IsHostAccessible)
        {
            Copy(buffer.HostAt(offset), to, length);
            return;
        }
        var stream = pool.Stream!;
        stream.CopyDeviceToHost(to, buffer.DeviceAt(offset), length);
        var e = stream.Record();
        await Task.Factory.StartNew(e.WaitAndRelease, CancellationToken.None, TaskCreationOptions.None, TaskScheduler.Default).ConfigureAwait(false);
    }

    private static unsafe void Copy(nint from, nint to, long length) => Buffer.MemoryCopy((void*)from, (void*)to, length, length);

    private static unsafe void Clear(nint at, int length) => new Span<byte>((void*)at, length).Clear();

    private SlotPool Pool(GpuDevice? gpu) =>
        _pools.GetOrAdd(gpu?.Ordinal ?? -1, _ => new SlotPool(gpu, _options.StagingSlots, _options.StagingBytes + DirectFile.BlockSize));

    public void Dispose()
    {
        _queue.Dispose();
        foreach (var p in _pools.Values)
        {
            p.Dispose();
        }
    }

    /// <summary>Block-aligned slots made on first use. A device's pool is pinned for
    /// that device and has a copy stream; the host pool (unaligned edges of host
    /// transfers) is plain aligned memory and never touches CUDA, so a CPU-only
    /// process neither initialises the driver nor pins memory.</summary>
    private sealed class SlotPool : IDisposable
    {
        private readonly NativeBuffer _memory;
        private readonly System.Threading.Channels.Channel<NativeBuffer> _free = System.Threading.Channels.Channel.CreateUnbounded<NativeBuffer>();
        private readonly List<NativeBuffer> _slots = new();

        public SlotPool(GpuDevice? gpu, int count, int slotBytes)
        {
            Count = count;
            SlotBytes = (int)NativeBuffer.RoundUp(slotBytes, NativeBuffer.Alignment);
            _memory = gpu != null
                ? NativeBuffer.AllocatePinned((long)Count * SlotBytes, gpu)
                : NativeBuffer.AllocateHost((long)Count * SlotBytes);
            for (int i = 0; i < count; i++)
            {
                var slot = NativeBuffer.Wrap(_memory.Pointer + (nint)((long)i * SlotBytes), SlotBytes,
                    _memory.Kind, _memory.Device, _memory.DevicePointer == 0 ? 0 : _memory.DevicePointer + (ulong)((long)i * SlotBytes));
                _slots.Add(slot);
                _free.Writer.TryWrite(slot);
            }
            Stream = gpu?.CreateStream();
        }

        public int Count { get; }
        public int SlotBytes { get; }
        public GpuStream? Stream { get; }

        public ValueTask<NativeBuffer> RentAsync() => _free.Reader.ReadAsync();

        public void Return(NativeBuffer slot) => _free.Writer.TryWrite(slot);

        public void Dispose()
        {
            Stream?.Dispose();
            _memory.Dispose();
        }
    }
}
