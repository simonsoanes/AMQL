using Amql.Cluster;
using Amql.Cluster.Gpu;
using Amql.Cluster.Memory;
using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// Weights that go to the device exactly as stored (BF16 bits, raw NVFP4 or
/// MXFP4 elements and block scales) are read from the drive straight into the
/// engine's allocations by Amql.Cluster's storage engine: unbuffered reads into
/// pinned slots, the copy engine moving them on, no managed array in between.
/// Anything patched, widened, quantised at load or decoded keeps the managed
/// path, and so does everything when <c>AMQL_SEGMENT_IO=mmap</c>.
/// </summary>
public sealed partial class GpuEngine
{
    private GpuDevice? _directDevice;
    private bool _directChecked;

    /// <summary>The CUDA device the storage engine writes weights into (the
    /// primary context, which the engine's runtime calls share), or null when
    /// direct reads are off or the driver binding is unavailable.</summary>
    private GpuDevice? DirectDevice
    {
        get
        {
            if (!_directChecked)
            {
                _directChecked = true;
                if (SegmentIo.Direct && GpuDevice.Available)
                {
                    try
                    {
                        _directDevice = GpuDevice.Get(0);
                    }
                    catch (ClusterException)
                    {
                        _directDevice = null;
                    }
                }
            }
            return _directDevice;
        }
    }

    /// <summary>Bytes read from the drive straight into device memory.</summary>
    internal long DirectBytes { get; private set; }

    /// <summary>Time the building thread spent waiting for those reads.</summary>
    internal double DirectWaitSeconds { get; private set; }

    // While the engine is being built, reads are left in flight so the drive
    // always has the next tensors queued (one tensor at a time leaves it idle
    // between them, which costs most with many small expert matrices). They
    // are all waited for before the constructor returns or the engine frees
    // anything; outside the build every read completes before its call returns.
    private Queue<Task>? _pendingReads;
    private long _pendingBytes;
    private readonly Queue<long> _pendingSizes = new();
    private const int MaxPendingReads = 64;
    private const long MaxPendingBytes = 1L << 30;

    private void BeginDeferredReads() => _pendingReads = new Queue<Task>();

    private void Read(long bytes, Task read)
    {
        DirectBytes += bytes;
        if (_pendingReads is null)
        {
            Wait(read);
            return;
        }
        _pendingReads.Enqueue(read);
        _pendingSizes.Enqueue(bytes);
        _pendingBytes += bytes;
        while (_pendingReads.Count > MaxPendingReads || _pendingBytes > MaxPendingBytes)
        {
            Wait(_pendingReads.Dequeue());
            _pendingBytes -= _pendingSizes.Dequeue();
        }
    }

    private void Wait(Task read)
    {
        long t = System.Diagnostics.Stopwatch.GetTimestamp();
        try
        {
            read.GetAwaiter().GetResult();
        }
        finally
        {
            DirectWaitSeconds += System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalSeconds;
        }
    }

    /// <summary>Waits for every read still in flight and stops deferring. With
    /// <paramref name="quiet"/> (tearing down after a failure) their errors are
    /// dropped; otherwise the first one is thrown after all have finished.</summary>
    private void FinishDeferredReads(bool quiet = false)
    {
        if (_pendingReads is not { } pending)
        {
            return;
        }
        _pendingReads = null;
        Exception? first = null;
        while (pending.Count > 0)
        {
            try
            {
                Wait(pending.Dequeue());
            }
            catch (Exception e) when (first is null)
            {
                first = e;
            }
            catch
            {
            }
        }
        _pendingSizes.Clear();
        _pendingBytes = 0;
        if (first is not null && !quiet)
        {
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(first);
        }
    }

    /// <summary>An engine allocation as a storage-engine destination.</summary>
    private NativeBuffer DeviceView(IntPtr ptr, long bytes) =>
        HostWeightAddress(ptr) is var host && host != IntPtr.Zero
            ? HostView(host, bytes)   // an expert stack in host memory: the drive reads into it directly
            : NativeBuffer.Wrap(ptr, Math.Max(16, bytes), BufferKind.Device, DirectDevice!, (ulong)ptr);

    /// <summary>Bytes to read for a matrix held as its stored BF16, or -1.</summary>
    private long DirectBf16Bytes(WeightLoader weights, OperandRef operand, int rows, int cols) =>
        DirectDevice is null ? -1 : weights.DeviceBf16Bytes(operand, rows, cols);

    /// <summary>A stored BF16 matrix read from the drive into a new allocation.</summary>
    private DeviceMatrix ReadBf16(WeightLoader weights, OperandRef operand, long bytes, int rows, int cols)
    {
        var ptr = Alloc(bytes);
        Read(bytes, weights.ReadStoredToAsync(operand, DeviceView(ptr, bytes), 0));
        return new DeviceMatrix { Ptr = ptr, Type = BF16, Rows = rows, Cols = cols };
    }

    /// <summary>Parts that are all stored BF16, stacked by rows and read into one allocation; null otherwise.</summary>
    private DeviceMatrix? ReadBf16Concat(WeightLoader weights, int cols, (OperandRef Operand, int Rows)[] parts)
    {
        if (DirectDevice is null)
        {
            return null;
        }
        var lengths = new long[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if ((lengths[i] = weights.DeviceBf16Bytes(parts[i].Operand, parts[i].Rows, cols)) < 0)
            {
                return null;
            }
        }
        int rows = parts.Sum(p => p.Rows);
        long total = (long)rows * cols * 2;
        var ptr = Alloc(total);
        var view = DeviceView(ptr, total);
        long at = 0;
        for (int i = 0; i < parts.Length; i++)
        {
            long from = at;
            var part = parts[i].Operand;
            Read(lengths[i], weights.ReadStoredToAsync(part, view, from));
            at += lengths[i];
        }
        return new DeviceMatrix { Ptr = ptr, Type = BF16, Rows = rows, Cols = cols };
    }

    /// <summary>The operand's raw FP4 form when it can be read straight to the
    /// device (what <see cref="Fp4Of"/> takes from <c>StoredRawFp4</c>), else null.</summary>
    private RawFp4Layout? DirectRawFp4(WeightLoader weights, OperandRef operand, int rows, int cols)
    {
        if (DirectDevice is null || weights.DeviceRawFp4(operand) is not { } raw)
        {
            return null;
        }
        if (raw.Rows != rows || raw.Cols != cols)
        {
            throw new ContainerException($"'{operand.ObjectId}/{operand.TensorName}' is [{raw.Rows}, {raw.Cols}], expected [{rows}, {cols}]");
        }
        int block = raw.Mxfp4 ? 32 : 16;
        return raw.ElementBytes == (long)rows * cols / 2 && raw.ScaleBytes == (long)rows * cols / block ? raw : null;
    }

    /// <summary>Every part's raw FP4 form, all in one format, or null.</summary>
    private RawFp4Layout[]? DirectRawFp4(WeightLoader weights, int cols, IReadOnlyList<(OperandRef Operand, int Rows)> parts)
    {
        if (DirectDevice is null)
        {
            return null;
        }
        var layouts = new RawFp4Layout[parts.Count];
        for (int i = 0; i < parts.Count; i++)
        {
            if (DirectRawFp4(weights, parts[i].Operand, parts[i].Rows, cols) is not { } raw || raw.Mxfp4 != layouts[0].Mxfp4 && i > 0)
            {
                return null;
            }
            layouts[i] = raw;
        }
        return layouts;
    }

    /// <summary>
    /// Raw FP4 parts stacked by rows, elements and block scales read from the
    /// drive into one allocation each. Row scales are each part's tensor scale,
    /// uploaded from the host: none when every one is 1 and
    /// <paramref name="alwaysRowScale"/> is off (as <see cref="UploadFp4"/>
    /// decides), always for an expert stack (as <see cref="Stack"/> holds them).
    /// </summary>
    private DeviceMatrix ReadRawFp4(WeightLoader weights, int cols, IReadOnlyList<(OperandRef Operand, int Rows)> parts,
        RawFp4Layout[] layouts, bool alwaysRowScale)
    {
        int rows = parts.Sum(p => p.Rows);
        int block = layouts[0].Mxfp4 ? 32 : 16;
        long packedBytes = (long)rows * cols / 2, scaleBytes = (long)rows * cols / block;
        var packed = Alloc(packedBytes);
        var scales = Alloc(scaleBytes);
        var packedView = DeviceView(packed, packedBytes);
        var scalesView = DeviceView(scales, scaleBytes);
        var rowScale = new float[rows];
        long at = 0;
        for (int i = 0; i < parts.Count; i++)
        {
            long from = at;
            var part = parts[i].Operand;
            Read(layouts[i].ElementBytes + layouts[i].ScaleBytes, weights.ReadRawFp4ToAsync(part, packedView, from * cols / 2, scalesView, from * cols / block));
            Array.Fill(rowScale, layouts[i].Global, (int)at, parts[i].Rows);
            at += parts[i].Rows;
        }
        bool none = !alwaysRowScale && rowScale.All(v => v == 1f);
        var matrix = new DeviceMatrix
        {
            Ptr = packed,
            Type = layouts[0].Mxfp4 ? MXFP4 : NVFP4,
            Rows = rows,
            Cols = cols,
            Scales = scales,
            RowScale = none ? IntPtr.Zero : UploadFloats(rowScale),
        };
        Fp4Matrices += alwaysRowScale ? parts.Count : 1;
        Fp4Bytes += packedBytes + scaleBytes + (none ? 0 : rows * 4L);
        return matrix;
    }

    /// <summary>A tensor's stored bytes in a new device allocation: read from the
    /// drive when its segment reads directly, else uploaded from a managed copy.</summary>
    private IntPtr UploadStored(OperandStore store, OperandRef operand)
    {
        if (DirectDevice is not null && store.ReadsDirect(operand.ObjectId, operand.TensorName))
        {
            long bytes = store.StoredLength(operand.ObjectId, operand.TensorName);
            var ptr = Alloc(bytes);
            Read(bytes, store.ReadStoredToAsync(operand.ObjectId, operand.TensorName, DeviceView(ptr, bytes), 0, out _));
            return ptr;
        }
        return UploadBytes(store.Resolve(operand, SegmentRead.Once).Payload);
    }
}
