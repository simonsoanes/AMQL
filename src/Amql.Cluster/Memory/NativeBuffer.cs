using System.Runtime.CompilerServices;
using Amql.Cluster.Gpu;
using Amql.Cluster.Interop;
using static Amql.Cluster.Interop.CudaDriver;

namespace Amql.Cluster.Memory;

/// <summary>Where a buffer's bytes live, which decides who can DMA into it.</summary>
public enum BufferKind
{
    /// <summary>Page-aligned system memory. NICs register it; disks DMA into it unbuffered.</summary>
    Host,

    /// <summary>
    /// Page-locked system memory registered with CUDA: the GPU's copy engines
    /// read and write it directly, so it is the staging ground between disk or
    /// network and a discrete GPU.
    /// </summary>
    Pinned,

    /// <summary>Discrete-GPU memory. Reachable by NICs only through GPUDirect RDMA.</summary>
    Device,

    /// <summary>
    /// Pinned system memory the GPU addresses directly (integrated GPUs such
    /// as the DGX Spark). Kernels use it as device memory; NICs and disks
    /// treat it as host memory. No copy is ever needed.
    /// </summary>
    Unified,
}

/// <summary>
/// A span of native memory a transfer can read from or write into. Owned
/// buffers free themselves on dispose; wrapped ones (an engine's existing
/// tensor, say) are borrowed and left alone.
/// </summary>
public sealed unsafe class NativeBuffer : IDisposable
{
    public const int PageSize = 4096;

    /// <summary>Alignment of every allocation: enough for unbuffered disk I/O and dma-buf export.</summary>
    public const int Alignment = 64 * 1024;

    private readonly Action<NativeBuffer>? _free;
    private int _disposed;

    /// <summary>Host address for Host/Pinned/Unified; device address for Device.</summary>
    public nint Pointer { get; }

    /// <summary>The address the GPU uses (equal to <see cref="Pointer"/> under unified addressing), or 0.</summary>
    public ulong DevicePointer { get; }

    public long Length { get; }
    public BufferKind Kind { get; }
    public GpuDevice? Device { get; }

    /// <summary>True when the CPU can read and write the bytes in place.</summary>
    public bool IsHostAccessible => Kind != BufferKind.Device;

    /// <summary>True when the GPU's copy engines can reach the bytes without staging.</summary>
    public bool IsGpuAccessible => Kind != BufferKind.Host;

    private NativeBuffer(nint pointer, ulong devicePointer, long length, BufferKind kind, GpuDevice? device, Action<NativeBuffer>? free)
    {
        Pointer = pointer;
        DevicePointer = devicePointer;
        Length = length;
        Kind = kind;
        Device = device;
        _free = free;
        if (free is not null)
        {
            Interlocked.Increment(ref _liveCount[(int)kind]);
            Interlocked.Add(ref _liveBytes[(int)kind], length);
        }
    }

    private static readonly long[] _liveCount = new long[8], _liveBytes = new long[8];

    /// <summary>Buffers this process allocated here and has not freed, of one kind, and their bytes (borrowed
    /// ones, <see cref="Wrap"/>, are not counted): to see a leak of link buffers or staging.</summary>
    public static (long Count, long Bytes) Live(BufferKind kind) =>
        (Interlocked.Read(ref _liveCount[(int)kind]), Interlocked.Read(ref _liveBytes[(int)kind]));

    /// <summary>Page-aligned system memory, not registered with anything.</summary>
    public static NativeBuffer AllocateHost(long bytes)
    {
        long size = RoundUp(bytes, Alignment);
        nint p = OsAlloc(size);
        return new NativeBuffer(p, 0, bytes, BufferKind.Host, null, b => OsFree(b.Pointer, RoundUp(b.Length, Alignment)));
    }

    /// <summary>
    /// Page-locked memory the GPU can DMA (cuMemHostAlloc). Without a CUDA
    /// driver this is aligned host memory, locked when the OS allows it.
    /// </summary>
    public static NativeBuffer AllocatePinned(long bytes, GpuDevice? device = null)
    {
        long size = RoundUp(bytes, Alignment);
        if (!GpuDevice.Available)
        {
            nint h = OsAlloc(size);
            TryLock(h, size);
            return new NativeBuffer(h, 0, bytes, BufferKind.Host, null, b => OsFree(b.Pointer, size));
        }
        device ??= GpuDevice.Get(0);
        device.Bind();
        void* p;
        Check(cuMemHostAlloc(&p, (nuint)size, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP), "cuMemHostAlloc");
        ulong d;
        if (cuMemHostGetDevicePointer(&d, p, 0) != CUDA_SUCCESS)
        {
            d = 0;
        }
        return new NativeBuffer((nint)p, d, bytes, BufferKind.Pinned, device, b =>
        {
            b.Device!.Bind();
            cuMemFreeHost((void*)b.Pointer);
        });
    }

    /// <summary>
    /// Memory for a GPU's kernels. On an integrated GPU this is
    /// <see cref="BufferKind.Unified"/> (pinned and mapped, so every DMA path
    /// is direct); on a discrete GPU it is device memory, padded to 2 MiB so
    /// the whole range can be exported as a dma-buf.
    /// </summary>
    public static NativeBuffer AllocateDevice(GpuDevice device, long bytes)
    {
        device.Bind();
        if (device.Integrated)
        {
            long hostSize = RoundUp(bytes, Alignment);
            void* p;
            Check(cuMemHostAlloc(&p, (nuint)hostSize, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP), "cuMemHostAlloc");
            ulong dp;
            Check(cuMemHostGetDevicePointer(&dp, p, 0), "cuMemHostGetDevicePointer");
            return new NativeBuffer((nint)p, dp, bytes, BufferKind.Unified, device, b =>
            {
                b.Device!.Bind();
                cuMemFreeHost((void*)b.Pointer);
            });
        }
        long size = RoundUp(bytes, 2 << 20);
        ulong ptr;
        Check(cuMemAlloc(&ptr, (nuint)size), $"cuMemAlloc({size >> 20} MiB)");
        return new NativeBuffer((nint)ptr, ptr, bytes, BufferKind.Device, device, b =>
        {
            b.Device!.Bind();
            cuMemFree(b.DevicePointer);
        });
    }

    /// <summary>Borrows memory owned elsewhere (an engine's tensor, a mapped file). Never freed here.</summary>
    public static NativeBuffer Wrap(nint pointer, long length, BufferKind kind, GpuDevice? device = null, ulong devicePointer = 0)
    {
        if (kind != BufferKind.Host && device == null)
        {
            throw new ArgumentException("a GPU-visible buffer needs its device", nameof(device));
        }
        if (devicePointer == 0 && kind == BufferKind.Device)
        {
            devicePointer = (ulong)pointer;
        }
        return new NativeBuffer(pointer, devicePointer, length, kind, device, null);
    }

    /// <summary>The host bytes (Host, Pinned and Unified buffers only).</summary>
    public Span<byte> AsSpan(long offset, int length)
    {
        if (!IsHostAccessible)
        {
            throw new InvalidOperationException("device memory is not addressable from the CPU");
        }
        CheckRange(offset, length);
        return new Span<byte>((byte*)Pointer + offset, length);
    }

    /// <summary>Copies host bytes in (any kind; device buffers by a synchronous copy).</summary>
    public void Write(long offset, ReadOnlySpan<byte> source)
    {
        CheckRange(offset, source.Length);
        if (IsHostAccessible)
        {
            source.CopyTo(new Span<byte>((byte*)Pointer + offset, source.Length));
            return;
        }
        Device!.Bind();
        fixed (byte* s = source)
        {
            Check(cuMemcpyHtoD(DevicePointer + (ulong)offset, s, (nuint)source.Length), "cuMemcpyHtoD");
        }
    }

    /// <summary>Copies bytes out to the host (any kind).</summary>
    public void Read(long offset, Span<byte> destination)
    {
        CheckRange(offset, destination.Length);
        if (IsHostAccessible)
        {
            new ReadOnlySpan<byte>((byte*)Pointer + offset, destination.Length).CopyTo(destination);
            return;
        }
        Device!.Bind();
        fixed (byte* d = destination)
        {
            Check(cuMemcpyDtoH(d, DevicePointer + (ulong)offset, (nuint)destination.Length), "cuMemcpyDtoH");
        }
    }

    /// <summary>Host address at an offset (host-accessible kinds).</summary>
    public nint HostAt(long offset) => IsHostAccessible ? Pointer + (nint)offset : throw new InvalidOperationException("device memory");

    /// <summary>GPU address at an offset (GPU-visible kinds).</summary>
    public ulong DeviceAt(long offset) => DevicePointer != 0 ? DevicePointer + (ulong)offset : throw new InvalidOperationException("not GPU-visible");

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal void CheckRange(long offset, long length)
    {
        if (offset < 0 || length < 0 || offset + length > Length)
        {
            throw new ArgumentOutOfRangeException(nameof(offset), $"[{offset}, {offset + length}) outside a {Length}-byte buffer");
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0 && _free is not null)
        {
            _free(this);
            Interlocked.Decrement(ref _liveCount[(int)Kind]);
            Interlocked.Add(ref _liveBytes[(int)Kind], -Length);
        }
    }

    public override string ToString() => $"{Kind} {Length:N0} B @0x{Pointer:x}";

    internal static long RoundUp(long v, long a) => (v + a - 1) / a * a;

    private static nint OsAlloc(long size)
    {
        if (OperatingSystem.IsWindows())
        {
            nint p = Kernel32.VirtualAlloc(0, (nuint)size, Kernel32.MEM_COMMIT | Kernel32.MEM_RESERVE, Kernel32.PAGE_READWRITE);
            return p != 0 ? p : throw new OutOfMemoryException($"VirtualAlloc({size:N0})");
        }
        nint m = Libc.mmap(0, (nuint)size, Libc.PROT_READ | Libc.PROT_WRITE, Libc.MAP_PRIVATE | Libc.MAP_ANONYMOUS, -1, 0);
        return m != Libc.MAP_FAILED ? m : throw new OutOfMemoryException($"mmap({size:N0}): {Libc.Describe(Libc.Errno)}");
    }

    private static void OsFree(nint p, long size)
    {
        if (OperatingSystem.IsWindows())
        {
            Kernel32.VirtualFree(p, 0, Kernel32.MEM_RELEASE);
        }
        else
        {
            Libc.munmap(p, (nuint)size);
        }
    }

    private static bool TryLock(nint p, long size)
    {
        if (OperatingSystem.IsWindows())
        {
            nint proc = Kernel32.GetCurrentProcess();
            if (Kernel32.GetProcessWorkingSetSize(proc, out nuint min, out nuint max))
            {
                Kernel32.SetProcessWorkingSetSize(proc, min + (nuint)size, max + (nuint)size);
            }
            return Kernel32.VirtualLock(p, (nuint)size);
        }
        return Libc.mlock(p, (nuint)size) == 0;
    }
}
