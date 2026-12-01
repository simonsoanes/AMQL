namespace Amql.Cluster.Storage;

/// <summary>
/// An I/O submission queue for one process: a read or write of an aligned
/// block between a file and host memory. The kernel queues (io_uring,
/// IoRing) DMA straight into the given address and complete without a thread
/// per request; the thread queue is the portable fallback.
/// </summary>
internal interface IBlockQueue : IDisposable
{
    /// <summary>"io_uring", "ioring", "threads" ...</summary>
    string Name { get; }

    /// <summary>Requests allowed in flight before submission waits.</summary>
    int Depth { get; }

    /// <summary>Transfers up to <paramref name="length"/> bytes; returns the count done (short at end of file).</summary>
    ValueTask<int> SubmitAsync(DirectFile file, bool write, nint address, int length, long offset);
}

/// <summary>
/// Positional reads and writes on pool threads (RandomAccess: pread/pwrite,
/// or overlapped ReadFile/WriteFile). Each request still goes from the file
/// to the caller's memory with no managed buffer between; the cost is a
/// thread per request in flight.
/// </summary>
internal sealed class ThreadQueue(int depth) : IBlockQueue
{
    private readonly SemaphoreSlim _slots = new(depth, depth);

    public string Name => "threads";
    public int Depth => depth;

    public async ValueTask<int> SubmitAsync(DirectFile file, bool write, nint address, int length, long offset)
    {
        await _slots.WaitAsync().ConfigureAwait(false);
        try
        {
            return await Task.Run(() => Io(file, write, address, length, offset)).ConfigureAwait(false);
        }
        finally
        {
            _slots.Release();
        }
    }

    private static unsafe int Io(DirectFile file, bool write, nint address, int length, long offset)
    {
        var span = new Span<byte>((void*)address, length);
        if (write)
        {
            RandomAccess.Write(file.Handle, span, offset);
            return length;
        }
        int total = 0;
        while (total < length)
        {
            int n = RandomAccess.Read(file.Handle, span[total..], offset + total);
            if (n <= 0)
            {
                break;
            }
            total += n;
        }
        return total;
    }

    public void Dispose() { }
}
