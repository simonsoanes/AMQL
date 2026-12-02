using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using static Amql.Cluster.Interop.CudaDriver;

namespace Amql.Cluster.Gpu;

/// <summary>
/// One CUDA device, through its primary context (the same context the CUDA
/// runtime and amql_cuda use, so pointers are shared with the inference
/// engine). Every method binds the context to the calling thread first: the
/// transfer engines call in from their own threads.
/// </summary>
public sealed unsafe class GpuDevice
{
    private static readonly ConcurrentDictionary<int, GpuDevice> Devices = new();

    private readonly nint _context;

    public int Ordinal { get; }
    public string Name { get; }
    public long TotalMemory { get; }
    public int ComputeMajor { get; }
    public int ComputeMinor { get; }

    /// <summary>
    /// An integrated GPU (DGX Spark's GB10, Jetson): device memory is system
    /// memory. Buffers for it are allocated as pinned host memory mapped into
    /// the GPU (<see cref="Memory.BufferKind.Unified"/>), so NICs and disks
    /// reach them by plain host DMA and no staging copy ever happens.
    /// </summary>
    public bool Integrated { get; }

    /// <summary>The device reports GPUDirect RDMA support (nvidia-peermem path).</summary>
    public bool GpuDirectRdma { get; }

    /// <summary>The device can export dma-buf handles (the upstream-kernel GPUDirect path).</summary>
    public bool DmaBuf { get; }

    /// <summary>PCI address "dddd:bb:dd.0", to pick the NIC and NVMe nearest the GPU.</summary>
    public string PciAddress { get; }

    private GpuDevice(int ordinal)
    {
        Ordinal = ordinal;
        int dev;
        Check(cuDeviceGet(&dev, ordinal), "cuDeviceGet");
        byte* name = stackalloc byte[256];
        Check(cuDeviceGetName(name, 256, dev), "cuDeviceGetName");
        Name = Marshal.PtrToStringAnsi((nint)name) ?? "GPU";
        nuint total;
        Check(cuDeviceTotalMem(&total, dev), "cuDeviceTotalMem");
        TotalMemory = (long)total;
        ComputeMajor = Attr(dev, ATTR_COMPUTE_CAPABILITY_MAJOR);
        ComputeMinor = Attr(dev, ATTR_COMPUTE_CAPABILITY_MINOR);
        Integrated = Attr(dev, ATTR_INTEGRATED) != 0;
        GpuDirectRdma = Attr(dev, ATTR_GPU_DIRECT_RDMA_SUPPORTED) != 0;
        DmaBuf = Attr(dev, ATTR_DMA_BUF_SUPPORTED) != 0 && cuMemGetHandleForAddressRange != null;
        PciAddress = $"{Attr(dev, ATTR_PCI_DOMAIN_ID):x4}:{Attr(dev, ATTR_PCI_BUS_ID):x2}:{Attr(dev, ATTR_PCI_DEVICE_ID):x2}.0";
        nint ctx;
        Check(cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
        _context = ctx;
    }

    private static int Attr(int dev, int attr)
    {
        int v;
        return cuDeviceGetAttribute(&v, attr, dev) == CUDA_SUCCESS ? v : 0;
    }

    /// <summary>True when a CUDA driver and at least one device are present.</summary>
    public static bool Available => Interop.CudaDriver.Available;

    /// <summary>Why <see cref="Available"/> is false, or null.</summary>
    public static string? Unavailable => Interop.CudaDriver.Failure;

    public static int Count
    {
        get
        {
            if (!Available)
            {
                return 0;
            }
            int n;
            return cuDeviceGetCount(&n) == CUDA_SUCCESS ? n : 0;
        }
    }

    /// <summary>The device with this ordinal (one shared instance per device).</summary>
    public static GpuDevice Get(int ordinal = 0)
    {
        if (!Available)
        {
            throw new ClusterException("no CUDA device: " + Unavailable);
        }
        return Devices.GetOrAdd(ordinal, o => new GpuDevice(o));
    }

    /// <summary>Makes this device's context current on the calling thread.</summary>
    public void Bind() => Check(cuCtxSetCurrent(_context), "cuCtxSetCurrent");

    internal nint Context => _context;

    public GpuStream CreateStream()
    {
        Bind();
        nint s;
        Check(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
        return new GpuStream(this, s);
    }

    /// <summary>A dma-buf file descriptor for a device range (Linux), or -1.</summary>
    internal int ExportDmaBuf(ulong ptr, long length)
    {
        if (!DmaBuf || OperatingSystem.IsWindows())
        {
            return -1;
        }
        Bind();
        int fd = -1;
        int rc = cuMemGetHandleForAddressRange(&fd, ptr, (nuint)length, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
        return rc == CUDA_SUCCESS ? fd : -1;
    }

    public override string ToString() =>
        $"GPU{Ordinal} {Name} sm_{ComputeMajor}{ComputeMinor} {TotalMemory / (1L << 30)} GiB" +
        (Integrated ? " integrated" : "") + (GpuDirectRdma ? " gdr" : "") + (DmaBuf ? " dmabuf" : "");
}

/// <summary>
/// A non-blocking CUDA stream plus a pool of events, for ordering staged
/// copies without stalling the issuing thread.
/// </summary>
public sealed unsafe class GpuStream : IDisposable
{
    private readonly ConcurrentBag<nint> _events = new();
    public GpuDevice Device { get; }
    internal nint Handle { get; private set; }

    internal GpuStream(GpuDevice device, nint handle)
    {
        Device = device;
        Handle = handle;
    }

    public void CopyHostToDevice(ulong dst, nint src, long bytes)
    {
        Device.Bind();
        Check(cuMemcpyHtoDAsync(dst, (void*)src, (nuint)bytes, Handle), "cuMemcpyHtoDAsync");
    }

    public void CopyDeviceToHost(nint dst, ulong src, long bytes)
    {
        Device.Bind();
        Check(cuMemcpyDtoHAsync((void*)dst, src, (nuint)bytes, Handle), "cuMemcpyDtoHAsync");
    }

    public void CopyDeviceToDevice(ulong dst, ulong src, long bytes)
    {
        Device.Bind();
        Check(cuMemcpyDtoDAsync(dst, src, (nuint)bytes, Handle), "cuMemcpyDtoDAsync");
    }

    /// <summary>A pitched device-to-device copy: <paramref name="rows"/> rows of <paramref name="width"/> bytes,
    /// read every <paramref name="srcPitch"/> bytes from <paramref name="src"/> and written every
    /// <paramref name="dstPitch"/> bytes from <paramref name="dst"/> (a band of columns, gathered or placed).</summary>
    public void CopyDeviceToDevice2D(ulong dst, long dstPitch, ulong src, long srcPitch, long width, long rows)
    {
        Device.Bind();
        var copy = new Memcpy2D
        {
            SrcMemoryType = CU_MEMORYTYPE_DEVICE, SrcDevice = src, SrcPitch = (nuint)srcPitch,
            DstMemoryType = CU_MEMORYTYPE_DEVICE, DstDevice = dst, DstPitch = (nuint)dstPitch,
            WidthInBytes = (nuint)width, Height = (nuint)rows,
        };
        Check(cuMemcpy2DAsync(&copy, Handle), "cuMemcpy2DAsync");
    }

    /// <summary>Records a marker after everything queued so far.</summary>
    public GpuEvent Record()
    {
        Device.Bind();
        if (!_events.TryTake(out nint e))
        {
            Check(cuEventCreate(&e, CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING), "cuEventCreate");
        }
        Check(cuEventRecord(e, Handle), "cuEventRecord");
        return new GpuEvent(this, e);
    }

    internal void Return(nint e) => _events.Add(e);

    public void Synchronize()
    {
        Device.Bind();
        Check(cuStreamSynchronize(Handle), "cuStreamSynchronize");
    }

    public void Dispose()
    {
        if (Handle == 0)
        {
            return;
        }
        Device.Bind();
        cuStreamSynchronize(Handle);
        while (_events.TryTake(out nint e))
        {
            cuEventDestroy(e);
        }
        cuStreamDestroy(Handle);
        Handle = 0;
    }
}

/// <summary>A recorded point in a stream; waiting blocks the thread, not the GPU.</summary>
public readonly unsafe struct GpuEvent
{
    private readonly GpuStream _stream;
    private readonly nint _event;

    internal GpuEvent(GpuStream stream, nint e)
    {
        _stream = stream;
        _event = e;
    }

    public bool IsValid => _event != 0;

    public bool IsComplete
    {
        get
        {
            _stream.Device.Bind();
            return cuEventQuery(_event) == CUDA_SUCCESS;
        }
    }

    /// <summary>Waits for the work before the marker and recycles the event.</summary>
    public void WaitAndRelease()
    {
        _stream.Device.Bind();
        Check(cuEventSynchronize(_event), "cuEventSynchronize");
        _stream.Return(_event);
    }
}
