using System.Runtime.InteropServices;
using Amql.Safetensors;

namespace Amql.Inference;

// Where a hashed n-gram table (GpuEngine.Ngram.cs) lives, and in what form.
//
// A token reads a handful of a table's rows, so the table need not be on the device; but a
// table the host reads each pass stops the step mid-way and its steps run uncaptured. Once
// every other weight is loaded, each table goes, in order of preference:
//   1. to the device, when it fits in the free memory less a reserve for the caches. On a
//      device that shares the host's memory (an integrated or unified-memory GPU, such as a
//      DGX Spark) this is the only copy: nothing is loaded twice. There the free memory is
//      the host's available memory too: cudaMemGetInfo leaves out the page cache, which on
//      a GB10 can hold tens of GiB of the container's own files and is given back on demand;
//   2. to pinned host memory mapped into the device's address space ("pinned"), when the
//      host has the room and pinning is allowed: the gather kernel reads its rows over the
//      bus inside the captured step;
//   3. to the container, read by the host each pass (the old path), otherwise.
// Its rows are kept as stored (BF16 or f32) or, with a requested format, quantised on the
// device while loading: Q8 (a byte a value and a scale a row) or NVFP4 (as the NVFP4 KV rows).
public sealed partial class GpuEngine
{
    /// <summary>Whether n-gram tables that do not fit on the device may be pinned in host
    /// memory: <c>"auto"</c> (the default: when the host has the room), <c>"on"</c> (whatever
    /// the host's free memory says) or <c>"off"</c> (such tables are read by the host each
    /// pass). Also <c>AMQL_NGRAM_PIN</c>.</summary>
    public static string NgramPin { get; set; } =
        Environment.GetEnvironmentVariable("AMQL_NGRAM_PIN")?.Trim().ToLowerInvariant() switch
        {
            "on" or "1" or "true" => "on",
            "off" or "0" or "false" => "off",
            _ => "auto",
        };

    /// <summary>The form n-gram table rows are held in: <c>"stored"</c> (the default: as the
    /// container holds them), <c>"q8"</c> or <c>"nvfp4"</c>, quantised while loading. Also
    /// <c>AMQL_NGRAM_FORMAT</c>.</summary>
    public static string NgramFormat
    {
        get => _askedNgramFormat ?? "stored";
        set => _askedNgramFormat = value;
    }

    // Null until somebody asks (the variable, or a caller that sets the property): then the container's.
    private static string? _askedNgramFormat = Environment.GetEnvironmentVariable("AMQL_NGRAM_FORMAT")?.Trim().ToLowerInvariant() switch
    {
        "q8" or "int8" => "q8",
        "nvfp4" or "fp4" => "nvfp4",
        "stored" => "stored",
        _ => null,
    };

    /// <summary>Whether a form was asked for (<c>AMQL_NGRAM_FORMAT</c>, <c>--ngram-format</c>); otherwise an engine
    /// holds the rows in the form its container records, and as stored where it records none.</summary>
    public static bool NgramFormatAsked => _askedNgramFormat is not null;

    /// <summary>The form an engine holds the rows in: what was asked for, then the container's, then as stored.</summary>
    public static string ResolveNgramFormat(string? asked, string? tuned) => asked ?? tuned ?? "stored";

    /// <summary>Tests: pin every n-gram table in host memory, even one that fits on the device.</summary>
    public static bool NgramForcePinned { get; set; }

    /// <summary>Where each n-gram table went and in what form ("device q8, 19.6 GiB"), for the load report.</summary>
    public IReadOnlyList<string> NgramPlacements =>
        _layers.Where(l => l.Ngram is not null).Select(l => l.Ngram!.Placement).ToList();

    private const int NgBf16 = 0, NgF32 = 1, NgQ8 = 5, NgNvfp4 = 6;

    /// <summary>Device memory kept free for caches and scratch when deciding whether a table fits.</summary>
    private static long NgramDeviceReserve(long total) => Math.Max(4L << 30, total / 8);

    /// <summary>Host memory kept free when deciding whether a table may be pinned.</summary>
    private static long NgramHostReserve(long total) => Math.Max(8L << 30, total / 8);

    /// <summary>Places every layer's n-gram table (see the file's comment). Runs once the
    /// other weights are loaded and their reads finished.</summary>
    private void PlaceNgramTables()
    {
        var layers = _layers.Where(l => l.Ngram is not null).Select(l => l.Ngram!).ToList();
        if (layers.Count == 0 || _ngWeightSource is not { } weights)
        {
            return;
        }
        bool unified = NgramNative.amqe_device_integrated() != 0;
        foreach (var ng in layers)
        {
            var shards = ng.Op.Shards;
            string storedSize = $"{shards.Sum(s => weights.Rows.RowsOf(s) * ng.RowWidth * 2L) / (double)(1L << 30):0.0} GiB";
            if (NgramTablesOnHost)
            {
                HostRead(ng, weights, storedSize);
                continue;
            }
            // A table stored 4- or 8-bit is widened to BF16 as it loads (WeightLoader.DeviceSource).
            int stored = shards.All(s => weights.DtypeOf(s) is Dtype.F32) ? NgF32 : NgBf16;
            string format = ResolveNgramFormat(_askedNgramFormat, _plan.NgramFormat);
            int requested = format switch { "q8" => NgQ8, "nvfp4" => NgNvfp4, _ => stored };
            // Reading rows from the container each pass costs ~40% of Qwen4's decode (95 against
            // 155 tok/s on an RTX 5090), and once the table is read inside the step its form does
            // not change the speed. So with the stored form asked for and pinning on auto, a table
            // that fits nowhere as stored tries Q8, then NVFP4, before that slow path.
            var forms = format == "stored" && NgramPin == "auto" ? new[] { stored, NgQ8, NgNvfp4 } : new[] { requested };
            if (SharedTable(ng, layers.IndexOf(ng), weights, forms))
            {
                continue;
            }
            if (!forms.Any(f => Placed(ng, weights, f, unified)))
            {
                HostRead(ng, weights, storedSize);
            }
        }
    }

    // Pinned tables read by more than one generation, as _owners counts device allocations (GpuEngine.Generation.cs).
    private readonly System.Collections.Concurrent.ConcurrentDictionary<IntPtr, Owners> _pinOwners = new();

    /// <summary>A generation made beside a serving engine (GpuEngine.Generation.cs) reads that engine's table where
    /// the new weights leave its rows as they were: the same allocations, counted, so nothing is read from the
    /// container or held twice. False when there is no such engine, the rows changed, or its table is in a form
    /// this engine would not have chosen (or read by the host each pass).</summary>
    private bool SharedTable(NgramDevice ng, int index, WeightLoader weights, int[] forms)
    {
        if (_parentWeights is not { } parent || _changedWeights is not { } changed)
        {
            return false;
        }
        var tables = parent._layers.Where(l => l.Ngram is not null).Select(l => l.Ngram!).ToList();
        if (index < 0 || index >= tables.Count)
        {
            return false;
        }
        var old = tables[index];
        var shards = ng.Op.Shards;
        if (old.OnHost || old.Addresses.Length != shards.Count || old.RowWidth != ng.RowWidth || !forms.Contains(old.WType) ||
            !old.Op.Shards.SequenceEqual(shards) || shards.Any(changed.Contains) ||
            !old.ShardRows.SequenceEqual(shards.Select(s => weights.Rows.RowsOf(s))))
        {
            return false;
        }
        foreach (var (ptr, bytes) in old.DeviceTables)
        {
            var owner = parent._owners.GetOrAdd(ptr, static _ => new Owners());
            if (!_owners.TryAdd(ptr, owner)) throw new InvalidOperationException("Duplicate shared n-gram table allocation.");
            Interlocked.Increment(ref owner.Count);
            _allocations.Add(ptr);
            _weightAllocations.Add((ptr, bytes));
            _builtBytes += bytes;
            SharedWeightBytes += bytes;
        }
        foreach (var host in old.PinnedTables)
        {
            var owner = parent._pinOwners.GetOrAdd(host, static _ => new Owners());
            if (!_pinOwners.TryAdd(host, owner)) throw new InvalidOperationException("Duplicate shared n-gram table block.");
            Interlocked.Increment(ref owner.Count);
            _ngPinned.Add(host);
        }
        UploadPointersTo(ng.Tables, old.Addresses);
        Check(Native.amqe_sync(_engine), "ngram table");
        ng.WType = old.WType;
        ng.OnHost = false;
        ng.Placement = old.Placement;
        ng.Addresses = old.Addresses;
        ng.DeviceTables = old.DeviceTables;
        ng.PinnedTables = old.PinnedTables;
        ng.ShardRows = old.ShardRows;
        return true;
    }

    /// <summary>The table in form <paramref name="type"/> on the device, or pinned in host
    /// memory; false when neither has the room (or the form does not apply to its rows).</summary>
    private bool Placed(NgramDevice ng, WeightLoader weights, int type, bool unified)
    {
        long rowBytes = NgramNative.amqe_ngram_row_bytes(ng.RowWidth, type);
        if (rowBytes < 0)
        {
            return false;   // NVFP4 needs rows a multiple of 16 values
        }
        long bytes = ng.Op.Shards.Sum(s => weights.Rows.RowsOf(s) * rowBytes);
        string form = type switch { NgQ8 => "q8", NgNvfp4 => "nvfp4", NgF32 => "f32", _ => "bf16" };
        string size = $"{bytes / (double)(1L << 30):0.0} GiB";
        var (free, total) = DeviceMemory();
        if (unified)
        {
            free = DeviceMemoryAvailable();   // the host's available memory, still under a --gpu-memory cap
        }
        // --gpu-memory caps every weight on the device, the expert stacks placed before it included.
        bool underCap = ComputeBudget.GpuMemoryBytes is not { } cap || WeightBytes + bytes <= cap;
        if (!NgramForcePinned && underCap && bytes <= free - Math.Max(NgramDeviceReserve(total), _servingReserve))
        {
            try
            {
                LoadNgramTable(ng, weights, type, rowBytes, pinned: false);
                ng.Placement = $"{(unified ? "unified memory" : "device")} {form}, {size}";
                return true;
            }
            catch (InvalidOperationException ex)
            {
                Console.Error.WriteLine($"gpu: could not load the {size} n-gram table on the device ({ex.Message})");
            }
        }
        if (unified && !NgramForcePinned)
        {
            return false;   // its device memory is the host's: pinning would only load it twice
        }
        var (hostFree, hostTotal) = HostMemory();
        bool roomOnHost = bytes <= hostFree - NgramHostReserve(hostTotal);
        if (NgramForcePinned || NgramPin == "on" || (NgramPin == "auto" && roomOnHost))
        {
            try
            {
                LoadNgramTable(ng, weights, type, rowBytes, pinned: true);
                ng.Placement = $"pinned host memory {form}, {size}";
                return true;
            }
            catch (InvalidOperationException ex)
            {
                // The host would not pin that much: the caller tries a smaller form, then the slow path.
                Console.Error.WriteLine($"gpu: could not pin the {size} n-gram table ({ex.Message})");
            }
        }
        return false;
    }

    private void HostRead(NgramDevice ng, WeightLoader weights, string size)
    {
        ng.OnHost = true;
        ng.WType = NgF32;
        ng.Placement = $"read from the container each pass, {size}";
        _ngWeights = weights;
    }

    /// <summary>Each shard read to the device as stored, quantised there when asked, and kept
    /// in a device allocation or copied to pinned, device-mapped host memory.</summary>
    private void LoadNgramTable(NgramDevice ng, WeightLoader weights, int type, long rowBytes, bool pinned)
    {
        var shards = ng.Op.Shards;
        var tables = new IntPtr[shards.Count];
        var hosts = new List<IntPtr>();
        IntPtr staging = IntPtr.Zero, quantised = IntPtr.Zero;
        var allocated = new List<IntPtr>();
        var kept = new List<(IntPtr Ptr, long Bytes)>();
        try
        {
            long most = shards.Max(s => weights.Rows.RowsOf(s));
            for (int s = 0; s < shards.Count; s++)
            {
                long rows = weights.Rows.RowsOf(shards[s]);
                long bytes = rows * rowBytes;
                // The stored rows on the device: straight into the table when they stay as
                // stored on the device, else into a staging buffer reused shard to shard.
                bool direct = !pinned && type is NgBf16 or NgF32;
                IntPtr dst;
                if (direct)
                {
                    dst = Alloc(bytes);
                    allocated.Add(dst);
                    kept.Add((dst, bytes));
                    ReadShard(weights, shards[s], rows, ng.RowWidth, type, dst);
                    tables[s] = dst;
                    continue;
                }
                long stored = rows * ng.RowWidth * (type == NgF32 ? 4L : 2L);
                if (staging == IntPtr.Zero)
                {
                    staging = Alloc(most * ng.RowWidth * (type == NgF32 ? 4L : 2L));
                }
                ReadShard(weights, shards[s], rows, ng.RowWidth, type is NgF32 ? NgF32 : NgBf16, staging);
                IntPtr src = staging;
                if (type is NgQ8 or NgNvfp4)
                {
                    if (pinned)
                    {
                        if (quantised == IntPtr.Zero)
                        {
                            quantised = Alloc(most * rowBytes);
                        }
                        dst = quantised;
                    }
                    else
                    {
                        dst = Alloc(bytes);
                        allocated.Add(dst);
                        kept.Add((dst, bytes));
                        tables[s] = dst;
                    }
                    Check(NgramNative.amqe_ngram_quantise(_engine, staging, dst, rows, ng.RowWidth, type), "ngram quantise");
                    src = dst;
                }
                if (pinned)
                {
                    Check(NgramNative.amqe_host_alloc_mapped(out var host, out var device, (nuint)bytes), $"pin {bytes} bytes of n-gram table");
                    hosts.Add(host);
                    Check(NgramNative.amqe_download_sync(_engine, host, src, (nuint)bytes), "ngram table to host");
                    tables[s] = device;
                }
                else
                {
                    Check(Native.amqe_sync(_engine), "ngram quantise");
                }
            }
            UploadPointersTo(ng.Tables, tables);
            ng.WType = type;
            ng.OnHost = false;
            ng.Addresses = tables;
            ng.DeviceTables = kept.ToArray();
            ng.PinnedTables = hosts.ToArray();
            ng.ShardRows = shards.Select(s => weights.Rows.RowsOf(s)).ToArray();
            _ngPinned.AddRange(hosts);
            hosts.Clear();
            allocated.Clear();
        }
        finally
        {
            Check(Native.amqe_sync(_engine), "ngram table");
            if (staging != IntPtr.Zero) Free(staging);
            if (quantised != IntPtr.Zero) Free(quantised);
            foreach (var p in allocated) Free(p);
            foreach (var h in hosts) Native.amqe_host_free(h);
        }
    }

    /// <summary>One shard's stored rows into device memory at <paramref name="dst"/>, as BF16
    /// (<paramref name="type"/> 0) or f32 (1).</summary>
    private void ReadShard(WeightLoader weights, Amql.Vindex3.OperandRef shard, long rows, int width, int type, IntPtr dst)
    {
        int r = checked((int)rows);
        if (type == NgBf16 && DirectBf16Bytes(weights, shard, r, width) is var stored and >= 0)
        {
            DirectBytes += stored;
            Wait(weights.ReadStoredToAsync(shard, DeviceView(dst, stored), 0));
            return;
        }
        var (bf16, f32) = weights.DeviceSource(shard, r, width);
        if (type == NgBf16)
        {
            bf16 ??= f32!.Select(ToBf16).ToArray();
            UploadTo(dst, bf16, (long)bf16.Length * 2);
        }
        else
        {
            f32 ??= bf16!.Select(b => BitConverter.Int32BitsToSingle(b << 16)).ToArray();
            UploadTo(dst, f32, (long)f32.Length * 4);
        }
    }

    private static ushort ToBf16(float v)
    {
        uint bits = (uint)BitConverter.SingleToInt32Bits(v);
        return (ushort)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);   // round to nearest even
    }

    private void UploadTo<T>(IntPtr dst, T[] data, long bytes) where T : unmanaged
    {
        var handle = GCHandle.Alloc(data, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_upload(_engine, dst, handle.AddrOfPinnedObject(), (nuint)bytes), "upload");
        }
        finally
        {
            handle.Free();
        }
    }

    private void UploadPointersTo(IntPtr dst, IntPtr[] values) => UploadTo(dst, values, values.Length * 8L);

    private void FreeNgramPinned()
    {
        foreach (var h in _ngPinned)
        {
            // A block another generation still reads stays until the last of them lets go.
            if (!_pinOwners.TryRemove(h, out var owner) || Interlocked.Decrement(ref owner.Count) == 0)
            {
                Native.amqe_host_free(h);
            }
        }
        _ngPinned.Clear();
    }

    /// <summary>Device memory a cache may grow into. On a machine whose device memory is the host's (unified
    /// memory), what the driver calls free leaves out the page cache, which the system gives up on demand: after
    /// a model loads, tens of gigabytes of its files sit there and "free" is a few. Available memory is the
    /// measure there, as it is for placing the n-gram table.</summary>
    public static long DeviceMemoryAvailable()
    {
        long free = RawDeviceMemory().Free;
        if (NgramNative.amqe_device_integrated() != 0)
        {
            free = Math.Max(free, HostMemory().Available);
        }
        return DeviceBudget.Cap is { } cap ? DeviceBudget.Headroom(cap, DeviceBudget.ProcessHeld().Bytes, free) : free;
    }

    /// <summary>Whether device memory is the host's (unified memory).</summary>
    public static bool DeviceMemoryIsHost => NgramNative.amqe_device_integrated() != 0;

    /// <summary>All the memory <see cref="DeviceMemoryAvailable"/> is a part of.</summary>
    public static long DeviceMemoryTotal() => DeviceMemoryIsHost ? HostMemory().Total : DeviceMemory().Total;

    /// <summary>The host's available physical memory in bytes; 0 when it cannot be told.</summary>
    public static long HostMemoryAvailable() => HostMemory().Available;

    /// <summary>The host's available and total physical memory, in bytes.</summary>
    internal static (long Available, long Total) HostMemory()
    {
        if (OperatingSystem.IsWindows())
        {
            var status = new MemoryStatusEx { Length = (uint)Marshal.SizeOf<MemoryStatusEx>() };
            return GlobalMemoryStatusEx(ref status) ? ((long)status.AvailPhys, (long)status.TotalPhys) : (0, 0);
        }
        long total = 0, available = 0;
        try
        {
            foreach (var line in File.ReadLines("/proc/meminfo"))
            {
                if (line.StartsWith("MemTotal:", StringComparison.Ordinal)) total = Kib(line);
                else if (line.StartsWith("MemAvailable:", StringComparison.Ordinal)) available = Kib(line);
            }
        }
        catch (IOException)
        {
        }
        return (available, total);

        static long Kib(string line) =>
            long.TryParse(line.Split(' ', StringSplitOptions.RemoveEmptyEntries)[1], out long k) ? k * 1024 : 0;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryStatusEx
    {
        public uint Length, MemoryLoad;
        public ulong TotalPhys, AvailPhys, TotalPageFile, AvailPageFile, TotalVirtual, AvailVirtual, AvailExtendedVirtual;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx status);

    private static class NgramNative
    {
        private const string Lib = "amql_cuda";
        [DllImport(Lib)] public static extern long amqe_ngram_row_bytes(int rowWidth, int type);
        [DllImport(Lib)] public static extern int amqe_ngram_quantise(IntPtr e, IntPtr src, IntPtr dst, long rows, int rowWidth, int type);
        [DllImport(Lib)] public static extern int amqe_host_alloc_mapped(out IntPtr host, out IntPtr device, nuint bytes);
        [DllImport(Lib)] public static extern int amqe_device_integrated();
        [DllImport(Lib)] public static extern int amqe_download_sync(IntPtr e, IntPtr host, IntPtr device, nuint bytes);
    }
}
