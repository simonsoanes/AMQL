using System.Runtime.InteropServices;
using Amql.Cluster.Gpu;
using Amql.Cluster.Interop;

namespace Amql.Cluster.Storage;

/// <summary>
/// NVIDIA GPUDirect Storage (libcufile, Linux), bound at run time: the NVMe
/// drive DMAs straight into GPU memory through the nvidia-fs driver, never
/// touching system RAM. It is the one path here that cannot be written
/// without NVIDIA's library, because the kernel side (nvidia-fs) only speaks
/// to it. Without nvidia-fs, cuFile runs in its own compatibility mode
/// (POSIX into a bounce buffer), which <see cref="StorageEngine"/> notices
/// and reports; where libcufile is missing the pinned pipeline is used.
/// </summary>
internal static unsafe class CuFile
{
    private const int HandleTypeOpaqueFd = 1;

    private static readonly object Gate = new();
    private static bool _loaded;
    private static string? _failure;

    // CUfileError_t { CUfileOpError err; CUresult cu_err; } returns in one register: err is the low half.
    private static delegate* unmanaged<long> _driverOpen;
    private static delegate* unmanaged<nint*, void*, long> _handleRegister;
    private static delegate* unmanaged<nint, void> _handleDeregister;
    private static delegate* unmanaged<void*, nuint, int, long> _bufRegister;
    private static delegate* unmanaged<void*, long> _bufDeregister;
    private static delegate* unmanaged<nint, void*, nuint, long, long, nint> _read;
    private static delegate* unmanaged<nint, void*, nuint, long, long, nint> _write;

    public static bool Available
    {
        get
        {
            Load();
            return _failure == null;
        }
    }

    public static string? Failure
    {
        get
        {
            Load();
            return _failure;
        }
    }

    private static void Load()
    {
        lock (Gate)
        {
            if (_loaded)
            {
                return;
            }
            _loaded = true;
            if (!OperatingSystem.IsLinux())
            {
                _failure = "GPUDirect Storage is Linux-only";
                return;
            }
            if (Environment.GetEnvironmentVariable("AMQL_GDS") is "0" or "off")
            {
                _failure = "disabled by AMQL_GDS";
                return;
            }
            if (!GpuDevice.Available)
            {
                _failure = "no CUDA device";
                return;
            }
            if (!NativeLibrary.TryLoad("libcufile.so.0", out nint lib) && !NativeLibrary.TryLoad("libcufile.so", out lib))
            {
                _failure = "libcufile not installed (nvidia-gds package)";
                return;
            }
            try
            {
                _driverOpen = (delegate* unmanaged<long>)NativeLibrary.GetExport(lib, "cuFileDriverOpen");
                _handleRegister = (delegate* unmanaged<nint*, void*, long>)NativeLibrary.GetExport(lib, "cuFileHandleRegister");
                _handleDeregister = (delegate* unmanaged<nint, void>)NativeLibrary.GetExport(lib, "cuFileHandleDeregister");
                _bufRegister = (delegate* unmanaged<void*, nuint, int, long>)NativeLibrary.GetExport(lib, "cuFileBufRegister");
                _bufDeregister = (delegate* unmanaged<void*, long>)NativeLibrary.GetExport(lib, "cuFileBufDeregister");
                _read = (delegate* unmanaged<nint, void*, nuint, long, long, nint>)NativeLibrary.GetExport(lib, "cuFileRead");
                _write = (delegate* unmanaged<nint, void*, nuint, long, long, nint>)NativeLibrary.GetExport(lib, "cuFileWrite");
            }
            catch (EntryPointNotFoundException e)
            {
                _failure = "libcufile incomplete: " + e.Message;
                return;
            }
            GpuDevice.Get(0).Bind();
            int err = (int)_driverOpen();
            if (err != 0)
            {
                _failure = $"cuFileDriverOpen failed (error {err}; is nvidia-fs loaded?)";
            }
        }
    }

    /// <summary>Whether nvidia-fs is loaded: without it cuFile silently runs in compatibility mode.</summary>
    public static bool KernelDriverLoaded => File.Exists("/proc/driver/nvidia-fs/version") || Directory.Exists("/sys/module/nvidia_fs");

    public static bool TryRegister(DirectFile file)
    {
        if (file.CuFileHandle != 0)
        {
            return true;
        }
        if (!Available || file.Descriptor < 0 || !file.Unbuffered)
        {
            return false;
        }
        byte* descr = stackalloc byte[64];
        new Span<byte>(descr, 64).Clear();
        *(int*)descr = HandleTypeOpaqueFd;
        *(int*)(descr + 8) = file.Descriptor;
        nint fh;
        if ((int)_handleRegister(&fh, descr) != 0)
        {
            return false;
        }
        file.CuFileHandle = fh;
        return true;
    }

    public static void Deregister(DirectFile file)
    {
        if (file.CuFileHandle != 0)
        {
            _handleDeregister(file.CuFileHandle);
            file.CuFileHandle = 0;
        }
    }

    /// <summary>Registering a large target maps it into the GPU BAR once instead of per request.</summary>
    public static bool RegisterBuffer(ulong devicePointer, long length) => (int)_bufRegister((void*)devicePointer, (nuint)length, 0) == 0;

    public static void DeregisterBuffer(ulong devicePointer) => _bufDeregister((void*)devicePointer);

    /// <summary>One synchronous GPU-direct transfer; returns bytes moved (short at end of file).</summary>
    public static long Transfer(DirectFile file, bool write, ulong basePointer, long baseOffset, long length, long fileOffset)
    {
        nint n = write
            ? _write(file.CuFileHandle, (void*)basePointer, (nuint)length, fileOffset, baseOffset)
            : _read(file.CuFileHandle, (void*)basePointer, (nuint)length, fileOffset, baseOffset);
        if (n < 0)
        {
            throw new IOException($"cuFile{(write ? "Write" : "Read")} of {length} B at {fileOffset} in {file.Path} failed ({n})");
        }
        return n;
    }
}
