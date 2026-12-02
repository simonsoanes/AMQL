using System.Runtime.InteropServices;

namespace Amql.Cluster.Interop;

/// <summary>
/// The CUDA driver API (nvcuda.dll / libcuda.so.1), bound at run time.
/// The driver ships with the display driver, so nothing beyond it is needed:
/// no toolkit, no runtime library, no amql_cuda build. When the driver is
/// absent <see cref="Available"/> is false and every GPU path is skipped.
/// </summary>
internal static unsafe class CudaDriver
{
    public const int CUDA_SUCCESS = 0;
    public const int CUDA_ERROR_NOT_READY = 600;

    // cuMemHostAlloc / cuMemHostRegister flags.
    public const uint CU_MEMHOSTALLOC_PORTABLE = 0x01;
    public const uint CU_MEMHOSTALLOC_DEVICEMAP = 0x02;
    public const uint CU_MEMHOSTREGISTER_PORTABLE = 0x01;
    public const uint CU_MEMHOSTREGISTER_DEVICEMAP = 0x02;

    public const uint CU_STREAM_NON_BLOCKING = 0x1;
    public const uint CU_EVENT_BLOCKING_SYNC = 0x1;
    public const uint CU_EVENT_DISABLE_TIMING = 0x2;

    public const int CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD = 1;

    // Device attributes.
    public const int ATTR_INTEGRATED = 18;
    public const int ATTR_CAN_MAP_HOST_MEMORY = 19;
    public const int ATTR_PCI_BUS_ID = 33;
    public const int ATTR_PCI_DEVICE_ID = 34;
    public const int ATTR_UNIFIED_ADDRESSING = 41;
    public const int ATTR_PCI_DOMAIN_ID = 50;
    public const int ATTR_COMPUTE_CAPABILITY_MAJOR = 75;
    public const int ATTR_COMPUTE_CAPABILITY_MINOR = 76;
    public const int ATTR_PAGEABLE_MEMORY_ACCESS = 88;
    public const int ATTR_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES = 100;
    public const int ATTR_GPU_DIRECT_RDMA_SUPPORTED = 116;
    public const int ATTR_DMA_BUF_SUPPORTED = 124;

    private static readonly object Gate = new();
    private static bool _loaded;
    private static bool _available;
    private static string? _failure;

    public static delegate* unmanaged<uint, int> cuInit;
    public static delegate* unmanaged<int*, int> cuDriverGetVersion;
    public static delegate* unmanaged<int*, int> cuDeviceGetCount;
    public static delegate* unmanaged<int*, int, int> cuDeviceGet;
    public static delegate* unmanaged<byte*, int, int, int> cuDeviceGetName;
    public static delegate* unmanaged<int*, int, int, int> cuDeviceGetAttribute;
    public static delegate* unmanaged<nuint*, int, int> cuDeviceTotalMem;
    public static delegate* unmanaged<nint*, int, int> cuDevicePrimaryCtxRetain;
    public static delegate* unmanaged<int, int> cuDevicePrimaryCtxRelease;
    public static delegate* unmanaged<nint, int> cuCtxSetCurrent;
    public static delegate* unmanaged<ulong*, nuint, int> cuMemAlloc;
    public static delegate* unmanaged<ulong, int> cuMemFree;
    public static delegate* unmanaged<void**, nuint, uint, int> cuMemHostAlloc;
    public static delegate* unmanaged<void*, int> cuMemFreeHost;
    public static delegate* unmanaged<void*, nuint, uint, int> cuMemHostRegister;
    public static delegate* unmanaged<void*, int> cuMemHostUnregister;
    public static delegate* unmanaged<ulong*, void*, uint, int> cuMemHostGetDevicePointer;
    public static delegate* unmanaged<ulong, void*, nuint, int> cuMemcpyHtoD;
    public static delegate* unmanaged<void*, ulong, nuint, int> cuMemcpyDtoH;
    public static delegate* unmanaged<ulong, void*, nuint, nint, int> cuMemcpyHtoDAsync;
    public static delegate* unmanaged<void*, ulong, nuint, nint, int> cuMemcpyDtoHAsync;
    public static delegate* unmanaged<ulong, ulong, nuint, nint, int> cuMemcpyDtoDAsync;
    public static delegate* unmanaged<Memcpy2D*, nint, int> cuMemcpy2DAsync;

    public const uint CU_MEMORYTYPE_DEVICE = 2;

    /// <summary>CUDA_MEMCPY2D (v2): a pitched copy of <see cref="Height"/> rows of <see cref="WidthInBytes"/>.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct Memcpy2D
    {
        public nuint SrcXInBytes, SrcY;
        public uint SrcMemoryType;
        public nint SrcHost;
        public ulong SrcDevice;
        public nint SrcArray;
        public nuint SrcPitch;
        public nuint DstXInBytes, DstY;
        public uint DstMemoryType;
        public nint DstHost;
        public ulong DstDevice;
        public nint DstArray;
        public nuint DstPitch;
        public nuint WidthInBytes, Height;
    }
    public static delegate* unmanaged<ulong, nint, ulong, nint, nuint, nint, int> cuMemcpyPeerAsync;
    public static delegate* unmanaged<ulong, byte, nuint, int> cuMemsetD8;
    public static delegate* unmanaged<nint*, uint, int> cuStreamCreate;
    public static delegate* unmanaged<nint, int> cuStreamDestroy;
    public static delegate* unmanaged<nint, int> cuStreamSynchronize;
    public static delegate* unmanaged<nint*, uint, int> cuEventCreate;
    public static delegate* unmanaged<nint, nint, int> cuEventRecord;
    public static delegate* unmanaged<nint, int> cuEventQuery;
    public static delegate* unmanaged<nint, int> cuEventSynchronize;
    public static delegate* unmanaged<nint, int> cuEventDestroy;
    public static delegate* unmanaged<int*, int, int, int> cuDeviceCanAccessPeer;
    public static delegate* unmanaged<nint, uint, int> cuCtxEnablePeerAccess;
    /// <summary>Optional (CUDA 11.7+): a dma-buf fd for a device range, for RDMA registration.</summary>
    public static delegate* unmanaged<void*, ulong, nuint, int, ulong, int> cuMemGetHandleForAddressRange;
    public static delegate* unmanaged<int, byte**, int> cuGetErrorName;

    public static bool Available
    {
        get
        {
            Load();
            return _available;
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
            if (Environment.GetEnvironmentVariable("AMQL_CLUSTER_GPU") is "0" or "off")
            {
                _failure = "disabled by AMQL_CLUSTER_GPU";
                return;
            }
            string[] names = OperatingSystem.IsWindows()
                ? ["nvcuda.dll"]
                : ["libcuda.so.1", "libcuda.so", "/usr/lib/wsl/lib/libcuda.so.1"];
            nint lib = 0;
            foreach (string name in names)
            {
                if (NativeLibrary.TryLoad(name, out lib))
                {
                    break;
                }
            }
            if (lib == 0)
            {
                _failure = "CUDA driver library not found";
                return;
            }
            try
            {
                cuInit = (delegate* unmanaged<uint, int>)Get(lib, "cuInit");
                cuDriverGetVersion = (delegate* unmanaged<int*, int>)Get(lib, "cuDriverGetVersion");
                cuDeviceGetCount = (delegate* unmanaged<int*, int>)Get(lib, "cuDeviceGetCount");
                cuDeviceGet = (delegate* unmanaged<int*, int, int>)Get(lib, "cuDeviceGet");
                cuDeviceGetName = (delegate* unmanaged<byte*, int, int, int>)Get(lib, "cuDeviceGetName");
                cuDeviceGetAttribute = (delegate* unmanaged<int*, int, int, int>)Get(lib, "cuDeviceGetAttribute");
                cuDeviceTotalMem = (delegate* unmanaged<nuint*, int, int>)Get(lib, "cuDeviceTotalMem_v2");
                cuDevicePrimaryCtxRetain = (delegate* unmanaged<nint*, int, int>)Get(lib, "cuDevicePrimaryCtxRetain");
                cuDevicePrimaryCtxRelease = (delegate* unmanaged<int, int>)Get(lib, "cuDevicePrimaryCtxRelease_v2");
                cuCtxSetCurrent = (delegate* unmanaged<nint, int>)Get(lib, "cuCtxSetCurrent");
                cuMemAlloc = (delegate* unmanaged<ulong*, nuint, int>)Get(lib, "cuMemAlloc_v2");
                cuMemFree = (delegate* unmanaged<ulong, int>)Get(lib, "cuMemFree_v2");
                cuMemHostAlloc = (delegate* unmanaged<void**, nuint, uint, int>)Get(lib, "cuMemHostAlloc");
                cuMemFreeHost = (delegate* unmanaged<void*, int>)Get(lib, "cuMemFreeHost");
                cuMemHostRegister = (delegate* unmanaged<void*, nuint, uint, int>)Get(lib, "cuMemHostRegister_v2");
                cuMemHostUnregister = (delegate* unmanaged<void*, int>)Get(lib, "cuMemHostUnregister");
                cuMemHostGetDevicePointer = (delegate* unmanaged<ulong*, void*, uint, int>)Get(lib, "cuMemHostGetDevicePointer_v2");
                cuMemcpyHtoD = (delegate* unmanaged<ulong, void*, nuint, int>)Get(lib, "cuMemcpyHtoD_v2");
                cuMemcpyDtoH = (delegate* unmanaged<void*, ulong, nuint, int>)Get(lib, "cuMemcpyDtoH_v2");
                cuMemcpyHtoDAsync = (delegate* unmanaged<ulong, void*, nuint, nint, int>)Get(lib, "cuMemcpyHtoDAsync_v2");
                cuMemcpyDtoHAsync = (delegate* unmanaged<void*, ulong, nuint, nint, int>)Get(lib, "cuMemcpyDtoHAsync_v2");
                cuMemcpyDtoDAsync = (delegate* unmanaged<ulong, ulong, nuint, nint, int>)Get(lib, "cuMemcpyDtoDAsync_v2");
                cuMemcpy2DAsync = (delegate* unmanaged<Memcpy2D*, nint, int>)Get(lib, "cuMemcpy2DAsync_v2");
                cuMemcpyPeerAsync = (delegate* unmanaged<ulong, nint, ulong, nint, nuint, nint, int>)Get(lib, "cuMemcpyPeerAsync");
                cuMemsetD8 = (delegate* unmanaged<ulong, byte, nuint, int>)Get(lib, "cuMemsetD8_v2");
                cuStreamCreate = (delegate* unmanaged<nint*, uint, int>)Get(lib, "cuStreamCreate");
                cuStreamDestroy = (delegate* unmanaged<nint, int>)Get(lib, "cuStreamDestroy_v2");
                cuStreamSynchronize = (delegate* unmanaged<nint, int>)Get(lib, "cuStreamSynchronize");
                cuEventCreate = (delegate* unmanaged<nint*, uint, int>)Get(lib, "cuEventCreate");
                cuEventRecord = (delegate* unmanaged<nint, nint, int>)Get(lib, "cuEventRecord");
                cuEventQuery = (delegate* unmanaged<nint, int>)Get(lib, "cuEventQuery");
                cuEventSynchronize = (delegate* unmanaged<nint, int>)Get(lib, "cuEventSynchronize");
                cuEventDestroy = (delegate* unmanaged<nint, int>)Get(lib, "cuEventDestroy_v2");
                cuDeviceCanAccessPeer = (delegate* unmanaged<int*, int, int, int>)Get(lib, "cuDeviceCanAccessPeer");
                cuCtxEnablePeerAccess = (delegate* unmanaged<nint, uint, int>)Get(lib, "cuCtxEnablePeerAccess");
                cuGetErrorName = (delegate* unmanaged<int, byte**, int>)Get(lib, "cuGetErrorName");
                if (NativeLibrary.TryGetExport(lib, "cuMemGetHandleForAddressRange", out nint h))
                {
                    cuMemGetHandleForAddressRange = (delegate* unmanaged<void*, ulong, nuint, int, ulong, int>)h;
                }
            }
            catch (EntryPointNotFoundException e)
            {
                _failure = "CUDA driver too old: " + e.Message;
                return;
            }
            int rc = cuInit(0);
            if (rc != CUDA_SUCCESS)
            {
                _failure = $"cuInit failed: {ErrorName(rc)}";
                return;
            }
            int count;
            if (cuDeviceGetCount(&count) != CUDA_SUCCESS || count == 0)
            {
                _failure = "no CUDA device";
                return;
            }
            _available = true;
        }
    }

    private static nint Get(nint lib, string name) => NativeLibrary.GetExport(lib, name);

    public static string ErrorName(int rc)
    {
        if (cuGetErrorName != null)
        {
            byte* s;
            if (cuGetErrorName(rc, &s) == CUDA_SUCCESS && s != null)
            {
                return Marshal.PtrToStringAnsi((nint)s) ?? rc.ToString();
            }
        }
        return "CUDA error " + rc;
    }

    public static void Check(int rc, string what)
    {
        if (rc != CUDA_SUCCESS)
        {
            throw new ClusterException($"{what}: {ErrorName(rc)}");
        }
    }
}
