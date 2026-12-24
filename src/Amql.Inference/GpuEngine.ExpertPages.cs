using System.Collections.Concurrent;
using System.Runtime.InteropServices;

namespace Amql.Inference;

public sealed partial class GpuEngine
{
    private readonly bool _mapExperts;
    private bool _inExpertStack;
    private int _mappedAllocations;
    private long _mappedBytes;

    /// <summary>Whether this engine asks for its expert stacks in mapped blocks (a serving build, not one
    /// node's part of a model, and not turned off).</summary>
    public bool MapsExperts => _mapExperts;

    /// <summary>The expert allocations this engine holds in mapped blocks and their bytes, its own and those
    /// it shares with the engine it was built beside. Zero when mapping is off, the driver refused it (the
    /// stacks are then ordinary buffers) or no stack is large enough to map.</summary>
    public (int Allocations, long Bytes) ExpertMappedCounts => (_mappedAllocations, Interlocked.Read(ref _mappedBytes));

    private void CountMapped(long bytes)
    {
        _mappedAllocations++;
        Interlocked.Add(ref _mappedBytes, bytes);
    }

    // CUDA virtual memory keeps the contiguous ABI used by the expert kernels.
    // Each successful mapping owns a driver reference, independent of its parent.
    private static unsafe class ExpertPages
    {
        internal const long Block = 16L << 20;
        private static readonly ConcurrentDictionary<nint, long> Sizes = new();
        internal static bool Contains(nint p) => Sizes.ContainsKey(p);

        // CUmemAllocationProp, CUmemAccessDesc (64-bit driver ABI).
        [StructLayout(LayoutKind.Sequential)]
        private struct Prop
        {
            public int Type, Handles, Location, Device;
            public nint Metadata;
            public ulong Flags;
        }
        [StructLayout(LayoutKind.Sequential)]
        private struct Access { public int Location, Device, Flags; }

        private sealed class Driver(nint lib)
        {
            private static void* Entry(nint lib, string name) => (void*)NativeLibrary.GetExport(lib, name);
            internal readonly delegate* unmanaged<int*, int> Device = (delegate* unmanaged<int*, int>)Entry(lib, "cuCtxGetDevice");
            internal readonly delegate* unmanaged<long*, Prop*, int, int> Granularity = (delegate* unmanaged<long*, Prop*, int, int>)Entry(lib, "cuMemGetAllocationGranularity");
            internal readonly delegate* unmanaged<nint*, long, long, nint, ulong, int> Reserve = (delegate* unmanaged<nint*, long, long, nint, ulong, int>)Entry(lib, "cuMemAddressReserve");
            internal readonly delegate* unmanaged<nint, long, int> Free = (delegate* unmanaged<nint, long, int>)Entry(lib, "cuMemAddressFree");
            internal readonly delegate* unmanaged<ulong*, long, Prop*, ulong, int> Create = (delegate* unmanaged<ulong*, long, Prop*, ulong, int>)Entry(lib, "cuMemCreate");
            internal readonly delegate* unmanaged<ulong*, nint, int> Retain = (delegate* unmanaged<ulong*, nint, int>)Entry(lib, "cuMemRetainAllocationHandle");
            internal readonly delegate* unmanaged<ulong, int> Release = (delegate* unmanaged<ulong, int>)Entry(lib, "cuMemRelease");
            internal readonly delegate* unmanaged<nint, long, long, ulong, ulong, int> Bind = (delegate* unmanaged<nint, long, long, ulong, ulong, int>)Entry(lib, "cuMemMap");
            internal readonly delegate* unmanaged<nint, long, int> Unmap = (delegate* unmanaged<nint, long, int>)Entry(lib, "cuMemUnmap");
            internal readonly delegate* unmanaged<nint, long, Access*, long, int> Allow = (delegate* unmanaged<nint, long, Access*, long, int>)Entry(lib, "cuMemSetAccess");
        }

        private static Driver? Open()
        {
            if (IntPtr.Size != 8 || !NativeLibrary.TryLoad(OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1", out var lib)) return null;
            try { return new Driver(lib); }
            catch (EntryPointNotFoundException) { NativeLibrary.Free(lib); return null; }
        }

        private static readonly Lazy<Driver?> Api = new(Open);
        internal static nint Map(long bytes, nint parent, HashSet<long>? dirty)
        {
            int device;
            // The driver's calls act on the calling thread's context: bind the device as every native call does.
            if (Api.Value is not { } d || Native.amqe_free(IntPtr.Zero) != 0 || d.Device(&device) != 0) return 0;
            var prop = new Prop { Type = 1, Location = 1, Device = device };
            var access = new Access { Location = 1, Device = device, Flags = 3 };
            long unit;
            if (d.Granularity(&unit, &prop, 0) != 0 || unit <= 0 || Block % unit != 0) return 0;
            long size = checked((bytes + Block - 1) / Block * Block);
            nint ptr;
            if (d.Reserve(&ptr, size, 0, 0, 0) != 0) return 0;
            long mapped = 0;
            try
            {
                while (mapped < size)
                {
                    ulong handle;
                    bool share = parent != 0 && !dirty!.Contains(mapped);
                    int status = share ? d.Retain(&handle, parent + (nint)mapped) : d.Create(&handle, Block, &prop, 0);
                    if (status != 0) return 0;
                    status = d.Bind(ptr + (nint)mapped, Block, 0, handle, 0);
                    d.Release(handle);
                    if (status != 0) return 0;
                    mapped += Block;
                }
                if (d.Allow(ptr, size, &access, 1) != 0) return 0;
                Sizes[ptr] = size;
                return ptr;
            }
            finally
            {
                if (!Sizes.ContainsKey(ptr)) Drop(d, ptr, mapped, size);
            }
        }

        private static void Drop(Driver d, nint ptr, long mapped, long size)
        {
            for (long offset = 0; offset < mapped; offset += Block) d.Unmap(ptr + (nint)offset, Block);
            d.Free(ptr, size);
        }

        internal static bool Free(nint ptr)
        {
            if (!Sizes.TryRemove(ptr, out long size)) return false;
            // On whichever thread lets go of the engine: without the device bound the driver refuses, and the
            // blocks would stay held with nothing left that names them.
            Native.amqe_free(IntPtr.Zero);
            Drop(Api.Value!, ptr, size, size);
            return true;
        }
    }
}
