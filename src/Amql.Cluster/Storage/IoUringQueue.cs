using System.Collections.Concurrent;
using Amql.Cluster.Interop;

namespace Amql.Cluster.Storage;

/// <summary>
/// Linux io_uring (kernel 5.1+) through raw syscalls: no liburing. Requests
/// go into the shared submission ring; the NVMe controller DMAs into the
/// caller's (O_DIRECT, aligned) memory; one thread reaps completions. Uses
/// READV/WRITEV, the opcodes every io_uring kernel has.
///
/// Unavailable on kernels before 5.1, under seccomp profiles that block it
/// (Docker's default before 25.0), or with kernel.io_uring_disabled set;
/// <see cref="TryCreate"/> then returns null and the thread queue is used.
/// </summary>
internal sealed unsafe partial class IoUringQueue : IBlockQueue
{
    private const long SysSetup = 425, SysEnter = 426;
    private const uint EnterGetEvents = 1;
    private const uint FeatSingleMmap = 1;
    private const long OffSqRing = 0, OffCqRing = 0x8000000, OffSqes = 0x10000000;
    private const byte OpNop = 0, OpReadv = 1, OpWritev = 2;
    private const ulong WakeTag = ulong.MaxValue;

    private readonly int _fd;
    private readonly uint _entries;
    private readonly nint _sqRing, _cqRing, _sqes;
    private readonly nuint _sqRingSize, _cqRingSize, _sqesSize;
    private readonly uint* _sqHead, _sqTail, _sqMask, _sqArray;
    private readonly uint* _cqHead, _cqTail, _cqMask;
    private readonly byte* _cqes;
    private readonly long* _iovecs;
    private readonly TaskCompletionSource<int>?[] _waiting;
    private readonly ConcurrentStack<int> _free = new();
    private readonly SemaphoreSlim _slots;
    private readonly object _submitLock = new();
    private readonly Thread _reaper;
    private volatile bool _closing;

    public string Name => "io_uring";
    public int Depth { get; }

    private IoUringQueue(int fd, uint entries, byte* p, int depth)
    {
        _fd = fd;
        _entries = entries;
        Depth = depth;
        uint features = *(uint*)(p + 20);
        uint sqArrayOff = *(uint*)(p + 64);
        uint cqesOff = *(uint*)(p + 100);
        uint cqEntries = *(uint*)(p + 4);
        _sqRingSize = sqArrayOff + entries * 4;
        _cqRingSize = cqesOff + cqEntries * 16;
        bool single = (features & FeatSingleMmap) != 0;
        if (single)
        {
            _sqRingSize = _cqRingSize = Math.Max(_sqRingSize, _cqRingSize);
        }
        _sqRing = Map(_sqRingSize, OffSqRing);
        _cqRing = single ? _sqRing : Map(_cqRingSize, OffCqRing);
        _sqesSize = entries * 64;
        _sqes = Map(_sqesSize, OffSqes);

        _sqHead = (uint*)(_sqRing + *(uint*)(p + 40));
        _sqTail = (uint*)(_sqRing + *(uint*)(p + 44));
        _sqMask = (uint*)(_sqRing + *(uint*)(p + 48));
        _sqArray = (uint*)(_sqRing + sqArrayOff);
        _cqHead = (uint*)(_cqRing + *(uint*)(p + 80));
        _cqTail = (uint*)(_cqRing + *(uint*)(p + 84));
        _cqMask = (uint*)(_cqRing + *(uint*)(p + 88));
        _cqes = (byte*)(_cqRing + cqesOff);

        _iovecs = (long*)System.Runtime.InteropServices.NativeMemory.AllocZeroed((nuint)depth * 16);
        _waiting = new TaskCompletionSource<int>?[depth];
        for (int i = depth - 1; i >= 0; i--)
        {
            _free.Push(i);
        }
        _slots = new SemaphoreSlim(depth, depth);
        _reaper = new Thread(ReapLoop) { IsBackground = true, Name = "amql-io_uring" };
        _reaper.Start();
    }

    private nint Map(nuint size, long offset)
    {
        nint m = Libc.mmap(0, size, Libc.PROT_READ | Libc.PROT_WRITE, Libc.MAP_SHARED | Libc.MAP_POPULATE, _fd, offset);
        if (m == Libc.MAP_FAILED)
        {
            throw new ClusterException($"io_uring mmap failed: {Libc.Describe(Libc.Errno)}");
        }
        return m;
    }

    public static IoUringQueue? TryCreate(int depth, out string? why)
    {
        if (!OperatingSystem.IsLinux())
        {
            why = "not Linux";
            return null;
        }
        if (Environment.GetEnvironmentVariable("AMQL_IO_URING") is "0" or "off")
        {
            why = "disabled by AMQL_IO_URING";
            return null;
        }
        uint entries = (uint)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(depth, 8));
        byte* p = stackalloc byte[120];
        new Span<byte>(p, 120).Clear();
        long fd = Libc.syscall(SysSetup, entries, (long)p, 0, 0, 0, 0);
        if (fd < 0)
        {
            int e = Libc.Errno;
            why = e switch
            {
                Libc.ENOSYS => "kernel without io_uring (needs 5.1+)",
                Libc.EPERM => "io_uring blocked (seccomp or kernel.io_uring_disabled)",
                _ => "io_uring_setup: " + Libc.Describe(e),
            };
            return null;
        }
        try
        {
            why = null;
            return new IoUringQueue((int)fd, entries, p, (int)Math.Min(depth, entries));
        }
        catch (Exception e)
        {
            Libc.close((int)fd);
            why = e.Message;
            return null;
        }
    }

    private void Prepare(int slot, nint address, int length)
    {
        _iovecs[slot * 2] = address;
        _iovecs[slot * 2 + 1] = length;
    }

    private ulong IovecAddress(int slot) => (ulong)(_iovecs + slot * 2);

    private void Submit(byte op, int fd, ulong off, ulong addr, uint len, ulong tag)
    {
        lock (_submitLock)
        {
            uint tail = *_sqTail;
            uint idx = tail & *_sqMask;
            byte* sqe = (byte*)_sqes + idx * 64;
            new Span<byte>(sqe, 64).Clear();
            sqe[0] = op;
            *(int*)(sqe + 4) = fd;
            *(ulong*)(sqe + 8) = off;
            *(ulong*)(sqe + 16) = addr;
            *(uint*)(sqe + 24) = len;
            *(ulong*)(sqe + 32) = tag;
            _sqArray[idx] = idx;
            Volatile.Write(ref *_sqTail, tail + 1);
            while (true)
            {
                long rc = Libc.syscall(SysEnter, _fd, 1, 0, 0, 0, 0);
                if (rc >= 0)
                {
                    break;
                }
                int e = Libc.Errno;
                if (e != Libc.EINTR && e != Libc.EAGAIN)
                {
                    throw new IOException("io_uring_enter (submit): " + Libc.Describe(e));
                }
            }
        }
    }

    private void ReapLoop()
    {
        while (true)
        {
            uint head = *_cqHead;
            uint tail = Volatile.Read(ref *_cqTail);
            if (head == tail)
            {
                if (_closing)
                {
                    return;
                }
                long rc = Libc.syscall(SysEnter, _fd, 0, 1, EnterGetEvents, 0, 0);
                if (rc < 0 && Libc.Errno is not (Libc.EINTR or Libc.EAGAIN))
                {
                    return;
                }
                continue;
            }
            while (head != tail)
            {
                byte* cqe = _cqes + (head & *_cqMask) * 16;
                ulong tag = *(ulong*)cqe;
                int res = *(int*)(cqe + 8);
                head++;
                if (tag != WakeTag && tag < (ulong)_waiting.Length)
                {
                    _waiting[tag]?.TrySetResult(res);
                }
            }
            Volatile.Write(ref *_cqHead, head);
        }
    }

    public void Dispose()
    {
        if (_closing)
        {
            return;
        }
        _closing = true;
        Submit(OpNop, -1, 0, 0, 0, WakeTag);
        _reaper.Join(2000);
        Libc.munmap(_sqes, _sqesSize);
        if (_cqRing != _sqRing)
        {
            Libc.munmap(_cqRing, _cqRingSize);
        }
        Libc.munmap(_sqRing, _sqRingSize);
        Libc.close(_fd);
        System.Runtime.InteropServices.NativeMemory.Free(_iovecs);
    }
}

internal sealed partial class IoUringQueue
{
    public async ValueTask<int> SubmitAsync(DirectFile file, bool write, nint address, int length, long offset)
    {
        await _slots.WaitAsync().ConfigureAwait(false);
        _free.TryPop(out int slot);
        var tcs = new TaskCompletionSource<int>(TaskCreationOptions.RunContinuationsAsynchronously);
        _waiting[slot] = tcs;
        Prepare(slot, address, length);
        try
        {
            Submit(write ? OpWritev : OpReadv, file.Descriptor, (ulong)offset, IovecAddress(slot), 1, (ulong)slot);
            int res = await tcs.Task.ConfigureAwait(false);
            if (res < 0)
            {
                throw new IOException($"io_uring {(write ? "write" : "read")} of {length} B at {offset} in {file.Path}: {Libc.Describe(-res)}");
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
