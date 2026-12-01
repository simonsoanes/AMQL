using System.Runtime.InteropServices;
using Amql.Cluster.Interop;
using Microsoft.Win32.SafeHandles;

namespace Amql.Cluster.Storage;

public enum DirectFileMode
{
    Read,

    /// <summary>Create or truncate, then write.</summary>
    Create,

    /// <summary>Open an existing file for reading and writing.</summary>
    ReadWrite,
}

/// <summary>
/// A file opened to bypass the page cache (O_DIRECT / FILE_FLAG_NO_BUFFERING),
/// so the drive DMAs into the destination instead of the kernel copying out
/// of its cache. If the file system refuses direct I/O (tmpfs, some network
/// and overlay mounts) the file opens buffered and <see cref="Unbuffered"/>
/// says so; every read still works.
/// </summary>
public sealed unsafe partial class DirectFile : IDisposable
{
    /// <summary>The alignment direct I/O needs for offset, length and memory address.</summary>
    public const int BlockSize = 4096;

    private long _logicalLength;
    private readonly bool _writable;

    public string Path { get; }
    public bool Unbuffered { get; }
    internal SafeFileHandle Handle { get; }

    /// <summary>The Linux descriptor (io_uring and cuFile want it), or -1.</summary>
    internal int Descriptor { get; }

    /// <summary>cuFile's registration of this file, made on first GPU read (Linux).</summary>
    internal nint CuFileHandle { get; set; }

    private DirectFile(string path, SafeFileHandle handle, int fd, bool unbuffered, bool writable)
    {
        Path = path;
        Handle = handle;
        Descriptor = fd;
        Unbuffered = unbuffered;
        _writable = writable;
        _logicalLength = RandomAccess.GetLength(handle);
    }

    /// <summary>Bytes in the file (for a file being written: the furthest byte written).</summary>
    public long Length => Volatile.Read(ref _logicalLength);

    public static DirectFile Open(string path, DirectFileMode mode = DirectFileMode.Read)
    {
        path = System.IO.Path.GetFullPath(path);
        bool write = mode != DirectFileMode.Read;
        if (OperatingSystem.IsWindows())
        {
            uint access = Kernel32.GENERIC_READ | (write ? Kernel32.GENERIC_WRITE : 0);
            uint disposition = mode switch
            {
                DirectFileMode.Create => Kernel32.CREATE_ALWAYS,
                DirectFileMode.ReadWrite => Kernel32.OPEN_ALWAYS,
                _ => Kernel32.OPEN_EXISTING,
            };
            uint flags = Kernel32.FILE_FLAG_OVERLAPPED;
            nint h = Kernel32.CreateFile(path, access, Kernel32.FILE_SHARE_READ | (write ? 0 : Kernel32.FILE_SHARE_WRITE), 0, disposition,
                flags | Kernel32.FILE_FLAG_NO_BUFFERING, 0);
            bool direct = h != -1;
            if (!direct)
            {
                h = Kernel32.CreateFile(path, access, Kernel32.FILE_SHARE_READ, 0, disposition, flags | Kernel32.FILE_FLAG_SEQUENTIAL_SCAN, 0);
            }
            if (h == -1)
            {
                throw new IOException($"cannot open {path}: {Marshal.GetPInvokeErrorMessage(Marshal.GetLastPInvokeError())}");
            }
            return new DirectFile(path, new SafeFileHandle(h, ownsHandle: true), -1, direct, write);
        }

        int baseFlags = (write ? Libc.O_RDWR : Libc.O_RDONLY) | Libc.O_CLOEXEC
            | (mode == DirectFileMode.Create ? Libc.O_CREAT | Libc.O_TRUNC : mode == DirectFileMode.ReadWrite ? Libc.O_CREAT : 0);
        int fd = Libc.open(path, baseFlags | Libc.O_DIRECT, 0x1A4 /* 0644 */);
        bool unbuffered = fd >= 0;
        if (fd < 0 && Libc.Errno == Libc.EINVAL)
        {
            fd = Libc.open(path, baseFlags, 0x1A4);
        }
        if (fd < 0)
        {
            throw new IOException($"cannot open {path}: {Libc.Describe(Libc.Errno)}");
        }
        return new DirectFile(path, new SafeFileHandle(fd, ownsHandle: true), fd, unbuffered, write);
    }

    /// <summary>True when a request with this offset, length and address can bypass the cache as-is.</summary>
    internal bool CanDirect(long offset, long length, nint address) =>
        !Unbuffered || ((offset | length | (long)address) & (BlockSize - 1)) == 0;

    internal void Extend(long end)
    {
        long cur;
        while ((cur = Volatile.Read(ref _logicalLength)) < end && Interlocked.CompareExchange(ref _logicalLength, end, cur) != cur)
        {
        }
    }

    /// <summary>
    /// Sets the file's length. Direct writes go in whole blocks, so a file
    /// written to an unaligned length is trimmed back on dispose.
    /// </summary>
    public void SetLength(long length)
    {
        if (OperatingSystem.IsWindows())
        {
            long eof = length;
            if (!SetFileInformationByHandle(Handle, 6 /* FileEndOfFileInfo */, &eof, 8))
            {
                throw new IOException($"cannot set the length of {Path}: {Marshal.GetPInvokeErrorMessage(Marshal.GetLastPInvokeError())}");
            }
        }
        else if (Libc.ftruncate(Descriptor, length) != 0)
        {
            throw new IOException($"cannot set the length of {Path}: {Libc.Describe(Libc.Errno)}");
        }
        Volatile.Write(ref _logicalLength, length);
    }

    public void Dispose()
    {
        if (Handle.IsClosed)
        {
            return;
        }
        CuFile.Deregister(this);
        if (_writable && RandomAccess.GetLength(Handle) != Length)
        {
            SetLength(Length);
        }
        Handle.Dispose();
    }

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static unsafe partial bool SetFileInformationByHandle(SafeFileHandle h, int infoClass, void* info, uint size);
}
