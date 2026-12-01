using System.Runtime.InteropServices;

namespace Amql.Cluster.Storage;

/// <summary>
/// Windows I/O rings (Windows 11 / Server 2022: ioringapi, KernelBase.dll),
/// the Windows counterpart of io_uring. Requests queue in a shared ring and
/// the storage stack DMAs into the caller's unbuffered, aligned memory; one
/// thread waits on the completion event. Writes need ring version 3
/// (Windows 11 22H2); older rings read through the ring and write through
/// the thread queue.
/// </summary>
internal sealed unsafe partial class IoRingQueue : IBlockQueue
{
    [StructLayout(LayoutKind.Sequential)]
    private struct CreateFlags
    {
        public int Required;
        public int Advisory;
    }

    /// <summary>IORING_HANDLE_REF / IORING_BUFFER_REF: a kind and a pointer-sized union.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Ref
    {
        public int Kind;
        public nint Value;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Cqe
    {
        public nuint UserData;
        public int Result;
        public nuint Information;
    }

    private static delegate* unmanaged<uint*, int> _query;
    private static delegate* unmanaged<int, CreateFlags, uint, uint, nint*, int> _create;
    private static delegate* unmanaged<nint, Ref, Ref, uint, ulong, nuint, int, int> _buildRead;
    private static delegate* unmanaged<nint, Ref, Ref, uint, ulong, int, nuint, int, int> _buildWrite;
    private static delegate* unmanaged<nint, uint, uint, uint*, int> _submit;
    private static delegate* unmanaged<nint, Cqe*, int> _pop;
    private static delegate* unmanaged<nint, nint, int> _setEvent;
    private static delegate* unmanaged<nint, int> _close;

    private readonly nint _ring;
    private readonly AutoResetEvent _completed = new(false);
    private readonly object _lock = new();
    private readonly TaskCompletionSource<int>?[] _waiting;
    private readonly System.Collections.Concurrent.ConcurrentStack<int> _free = new();
    private readonly SemaphoreSlim _slots;
    private readonly Thread _reaper;
    private readonly ThreadQueue? _writes;
    private volatile bool _closing;

    public string Name => _writes == null ? "ioring" : "ioring (reads)";
    public int Depth { get; }

    private IoRingQueue(nint ring, int depth, bool canWrite)
    {
        _ring = ring;
        Depth = depth;
        _waiting = new TaskCompletionSource<int>?[depth];
        for (int i = depth - 1; i >= 0; i--)
        {
            _free.Push(i);
        }
        _slots = new SemaphoreSlim(depth, depth);
        _writes = canWrite ? null : new ThreadQueue(depth);
        int hr = _setEvent(ring, _completed.SafeWaitHandle.DangerousGetHandle());
        if (hr < 0)
        {
            throw new ClusterException($"SetIoRingCompletionEvent: 0x{hr:x8}");
        }
        _reaper = new Thread(ReapLoop) { IsBackground = true, Name = "amql-ioring" };
        _reaper.Start();
    }

    public static IoRingQueue? TryCreate(int depth, out string? why)
    {
        if (!OperatingSystem.IsWindows())
        {
            why = "not Windows";
            return null;
        }
        if (Environment.GetEnvironmentVariable("AMQL_IORING") is "0" or "off")
        {
            why = "disabled by AMQL_IORING";
            return null;
        }
        if (_create == null)
        {
            if (!NativeLibrary.TryLoad("KernelBase.dll", out nint lib)
                || !NativeLibrary.TryGetExport(lib, "QueryIoRingCapabilities", out nint q))
            {
                why = "no I/O rings (needs Windows 11 or Server 2022)";
                return null;
            }
            _query = (delegate* unmanaged<uint*, int>)q;
            _create = (delegate* unmanaged<int, CreateFlags, uint, uint, nint*, int>)NativeLibrary.GetExport(lib, "CreateIoRing");
            _buildRead = (delegate* unmanaged<nint, Ref, Ref, uint, ulong, nuint, int, int>)NativeLibrary.GetExport(lib, "BuildIoRingReadFile");
            _submit = (delegate* unmanaged<nint, uint, uint, uint*, int>)NativeLibrary.GetExport(lib, "SubmitIoRing");
            _pop = (delegate* unmanaged<nint, Cqe*, int>)NativeLibrary.GetExport(lib, "PopIoRingCompletion");
            _setEvent = (delegate* unmanaged<nint, nint, int>)NativeLibrary.GetExport(lib, "SetIoRingCompletionEvent");
            _close = (delegate* unmanaged<nint, int>)NativeLibrary.GetExport(lib, "CloseIoRing");
            if (NativeLibrary.TryGetExport(lib, "BuildIoRingWriteFile", out nint w))
            {
                _buildWrite = (delegate* unmanaged<nint, Ref, Ref, uint, ulong, int, nuint, int, int>)w;
            }
        }
        uint* caps = stackalloc uint[4];
        int hr = _query(caps);
        if (hr < 0 || caps[0] == 0)
        {
            why = $"QueryIoRingCapabilities: 0x{hr:x8}";
            return null;
        }
        int version = (int)caps[0];
        uint size = (uint)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(depth, 8));
        size = Math.Min(size, caps[1]);
        nint ring;
        hr = _create(version, default, size, size * 2, &ring);
        if (hr < 0)
        {
            why = $"CreateIoRing: 0x{hr:x8}";
            return null;
        }
        try
        {
            why = null;
            return new IoRingQueue(ring, (int)Math.Min(depth, size), version >= 3 && _buildWrite != null);
        }
        catch (Exception e)
        {
            _close(ring);
            why = e.Message;
            return null;
        }
    }

    private void Build(DirectFile file, bool write, nint address, int length, long offset, int slot)
    {
        var handle = new Ref { Kind = 0, Value = file.Handle.DangerousGetHandle() };
        var buffer = new Ref { Kind = 0, Value = address };
        lock (_lock)
        {
            int hr = write
                ? _buildWrite(_ring, handle, buffer, (uint)length, (ulong)offset, 0, (nuint)slot, 0)
                : _buildRead(_ring, handle, buffer, (uint)length, (ulong)offset, (nuint)slot, 0);
            if (hr < 0)
            {
                throw new IOException($"BuildIoRing{(write ? "Write" : "Read")}File: 0x{hr:x8}");
            }
            uint submitted;
            hr = _submit(_ring, 0, 0, &submitted);
            if (hr < 0)
            {
                throw new IOException($"SubmitIoRing: 0x{hr:x8}");
            }
        }
    }

    private void ReapLoop()
    {
        Cqe cqe;
        while (!_closing)
        {
            _completed.WaitOne(200);
            while (true)
            {
                int hr;
                lock (_lock)
                {
                    hr = _pop(_ring, &cqe);
                }
                if (hr != 0)
                {
                    break; // S_FALSE: empty
                }
                int slot = (int)cqe.UserData;
                if (slot < _waiting.Length)
                {
                    _waiting[slot]?.TrySetResult(cqe.Result < 0 ? cqe.Result : (int)cqe.Information);
                }
            }
        }
    }

    public void Dispose()
    {
        if (_closing)
        {
            return;
        }
        _closing = true;
        _completed.Set();
        _reaper.Join(2000);
        _close(_ring);
        _completed.Dispose();
    }
}

internal sealed partial class IoRingQueue
{
    public async ValueTask<int> SubmitAsync(DirectFile file, bool write, nint address, int length, long offset)
    {
        if (write && _writes != null)
        {
            return await _writes.SubmitAsync(file, write, address, length, offset).ConfigureAwait(false);
        }
        await _slots.WaitAsync().ConfigureAwait(false);
        _free.TryPop(out int slot);
        var tcs = new TaskCompletionSource<int>(TaskCreationOptions.RunContinuationsAsynchronously);
        _waiting[slot] = tcs;
        try
        {
            Build(file, write, address, length, offset, slot);
            int res = await tcs.Task.ConfigureAwait(false);
            if (res < 0)
            {
                throw new IOException($"I/O ring {(write ? "write" : "read")} of {length} B at {offset} in {file.Path}: " +
                    Marshal.GetExceptionForHR(res)?.Message);
            }
            return res;
        }
        finally
        {
            _waiting[slot] = null;
            _free.Push(slot);
            _slots.Release();
        }
    }

}
