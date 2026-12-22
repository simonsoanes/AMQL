using System.Runtime.InteropServices;
using Amql.Cluster.Memory;
using Amql.Inference.Distributed;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Inference;

// ── slices of stored tensors, for a tensor-parallel shard ──────────────────────
//
// A loader made with WithSlices serves the named operands as the slice its node
// holds: rows [Start, Start + Count) (Q/K/V, gate and up rows, their biases) or
// columns (O, down). Every read path the device engine takes honours it, so the
// engine's ordinary upload code builds a shard from a sliced plan unchanged:
//   - stored BF16 and raw NVFP4/MXFP4, read straight to the device: a row slice is
//     one contiguous byte range of the file (elements, and block scales for 4 bits);
//     a column slice is gathered a block of rows at a time on the host;
//   - anything widened (f32, FP8, patched): the rows read through the map, columns
//     gathered from blocks of rows, a patch's delta sliced the same way.
// A node never reads more of a row-sliced tensor than its rows. A slice of several
// ranges (a linear attention's q, k and v rows of one projection) is that many direct
// reads into one allocation, in order; column ranges are gathered side by side.

/// <summary>Where a shard load's column gathers spend their time (AMQL_LOAD_TIMING): reading the stored rows,
/// gathering and the copy to the device.</summary>
internal static class GatherStats
{
    private static long _readTicks, _bytes, _gatherTicks, _writeTicks, _count;

    public static void Add(double readSeconds, long bytes)
    {
        Interlocked.Add(ref _readTicks, (long)(readSeconds * 1e7));
        Interlocked.Add(ref _bytes, bytes);
    }

    public static void AddTotal(double gatherSeconds, double writeSeconds)
    {
        Interlocked.Add(ref _gatherTicks, (long)(gatherSeconds * 1e7));
        Interlocked.Add(ref _writeTicks, (long)(writeSeconds * 1e7));
        Interlocked.Increment(ref _count);
    }

    private static long _deviceCount, _deviceBytes;

    /// <summary>A column slice gathered on the device: its whole stored tensor read straight to the device.</summary>
    public static void AddDevice(long wholeBytes)
    {
        Interlocked.Increment(ref _deviceCount);
        Interlocked.Add(ref _deviceBytes, wholeBytes);
    }

    public static string Describe() =>
        $"{_deviceCount} column slices gathered on the device ({_deviceBytes / 1e9:F2} GB of whole tensors read for them), " +
        $"{_count} on the host: {_bytes / 1e9:F2} GB of stored rows read in {_readTicks / 1e7:F2} s, gathered in {_gatherTicks / 1e7:F2} s " +
        $"(reads included), written to the device in {_writeTicks / 1e7:F2} s";
}

public sealed partial class WeightLoader
{
    private readonly IReadOnlyDictionary<(string ObjectId, string Tensor), TensorSlice>? _slices;

    private WeightLoader(WeightLoader full, IReadOnlyDictionary<(string ObjectId, string Tensor), TensorSlice> slices)
        : this(full._store, full._patch, full._workingSet)
    {
        _slices = slices;
        foreach (var (key, delta) in full._added)
        {
            _added[key] = delta;
        }
    }

    /// <summary>A loader over the same store and patch that serves each named operand as
    /// its slice (see <see cref="TensorSlice"/>); every other operand as stored.</summary>
    public WeightLoader WithSlices(IReadOnlyDictionary<OperandRef, TensorSlice> slices) =>
        new(this, slices.ToDictionary(kv => (kv.Key.ObjectId, kv.Key.TensorName), kv => kv.Value));

    /// <summary>The slices this loader serves (null: none), for a loader over another patch that serves the same
    /// ones (<see cref="WithSliceTable"/>: a shard's weights rebuilt under a changed LoRA).</summary>
    internal IReadOnlyDictionary<(string ObjectId, string Tensor), TensorSlice>? SliceTable => _slices;

    /// <summary>This loader serving <paramref name="slices"/> (as <see cref="SliceTable"/> gave them); itself for none.</summary>
    internal WeightLoader WithSliceTable(IReadOnlyDictionary<(string ObjectId, string Tensor), TensorSlice>? slices) =>
        slices is null ? this : new(this, slices);

    /// <summary>The slice this loader serves the operand as, or null for all of it.</summary>
    public TensorSlice? SliceOf(OperandRef operand) =>
        _slices is not null && _slices.TryGetValue((operand.ObjectId, operand.TensorName), out var s) ? s : null;

    /// <summary>
    /// What the device engine's reads of an operand give through this loader, landed in host
    /// memory instead (to check a shard's slices without a GPU): the values its managed path
    /// uploads (BF16 widened), the bytes a stored-BF16 matrix is read straight to the device as,
    /// and a raw 4-bit matrix's elements and block scales (the direct read when its segment
    /// reads directly, the managed one otherwise). Null where that path does not apply.
    /// </summary>
    public DeviceReads ReadAsDevice(OperandRef operand, int rows, int cols)
    {
        var (bf16, f32) = DeviceSource(operand, rows, cols);
        float[] values = f32 ?? bf16!.Select(b => BitConverter.Int32BitsToSingle(b << 16)).ToArray();
        byte[]? direct = null;
        if (DeviceBf16Bytes(operand, rows, cols) is var bytes and >= 0)
        {
            using var buffer = NativeBuffer.AllocateHost(bytes);
            ReadStoredToAsync(operand, buffer, 0).GetAwaiter().GetResult();
            direct = buffer.AsSpan(0, (int)bytes).ToArray();
        }
        byte[]? elements = null, scales = null;
        if (DeviceRawFp4(operand) is { } raw)
        {
            using var e = NativeBuffer.AllocateHost(raw.ElementBytes);
            using var s = NativeBuffer.AllocateHost(raw.ScaleBytes);
            ReadRawFp4ToAsync(operand, e, 0, s, 0).GetAwaiter().GetResult();
            elements = e.AsSpan(0, (int)raw.ElementBytes).ToArray();
            scales = s.AsSpan(0, (int)raw.ScaleBytes).ToArray();
        }
        else if (StoredRawFp4(operand) is { } stored)
        {
            (elements, scales) = (stored.Elements, stored.Scales);
        }
        return new DeviceReads(values, direct, elements, scales);
    }

    private (int Rows, int Cols) FullShape(OperandRef operand)
    {
        var shape = _store.ShapeOf(operand.ObjectId, operand.TensorName);
        return shape.Length switch
        {
            1 => (1, checked((int)shape[0])),
            2 => (checked((int)shape[0]), checked((int)shape[1])),
            _ => throw new ContainerException($"'{operand.ObjectId}/{operand.TensorName}' [{string.Join(",", shape)}] cannot be sliced"),
        };
    }

    // Checks the slice against the stored shape and the shape the caller expects of it.
    private (int Rows, int Cols) CheckSlice(OperandRef operand, TensorSlice slice, int rows, int cols)
    {
        var (fr, fc) = FullShape(operand);
        int axis = slice.Columns ? fc : fr;
        if (slice.Ranges.Any(r => r.Start < 0 || r.Count < 1 || r.End > axis))
        {
            throw new ContainerException($"'{operand.ObjectId}/{operand.TensorName}' [{fr}, {fc}]: {slice} is outside it");
        }
        int sr = slice.Columns ? fr : slice.Count, sc = slice.Columns ? slice.Count : fc;
        if (sr != rows || sc != cols)
        {
            throw new ContainerException($"'{operand.ObjectId}/{operand.TensorName}' {slice} is [{sr}, {sc}], expected [{rows}, {cols}]");
        }
        return (fr, fc);
    }

    // A vector's slice is elements of the vector as stored (a conv weight's channels times
    // its kernel width, laid out channel by channel).
    private float[] SlicedVector(OperandRef operand, int width, TensorSlice slice)
    {
        var all = _store.ResolveWidened(operand, VectorRead).Values;
        if (slice.Columns || slice.Ranges.Any(r => r.Start < 0 || r.End > all.Length) || slice.Count != width)
        {
            throw new ContainerException($"'{operand.ObjectId}/{operand.TensorName}' ({all.Length} values): {slice} is not {width} of them");
        }
        ApplyPatch(operand, all);
        if (slice.IsSingle)
        {
            return all.AsSpan(slice.Start, slice.Count).ToArray();
        }
        var cut = new float[width];
        int at = 0;
        foreach (var r in slice.Ranges)
        {
            Array.Copy(all, r.Start, cut, at, r.Count);
            at += r.Count;
        }
        return cut;
    }

    /// <summary>
    /// Columns of a stored tensor into device memory: the whole tensor read straight from the drive into a device
    /// buffer of its own (the storage engine's direct read, in flight with the engine's other reads), then each
    /// range's columns copied into place on the device by a pitched copy (<c>cuMemcpy2D</c>: the same bytes, moved),
    /// and the buffer freed. In flight when it returns. The host gather it replaces read the rows a block at a time on
    /// the building thread, one read in flight, and copied them on the host; that was most of a shard's load
    /// (docs/tensor-parallel.md, "Loose ends"). Null when the tensor's segment does not read directly or the
    /// destination is not device memory (the caller gathers on the host then).
    /// </summary>
    private Task? DeviceColumns(string objectId, string tensorName, int rows, long rowBytes, (long From, int Count)[] ranges,
        NativeBuffer destination, long offset)
    {
        if (destination.Kind != BufferKind.Device || destination.Device is null || !_store.ReadsDirect(objectId, tensorName) ||
            Environment.GetEnvironmentVariable("AMQL_TP_HOST_GATHER") is "1")
        {
            return null;
        }
        long whole = rows * rowBytes;
        DeviceGatherBudget.Acquire(whole);
        NativeBuffer? stored = null;
        try
        {
            stored = NativeBuffer.AllocateDevice(destination.Device, whole);
            var read = _store.ReadStoredRangeToAsync(objectId, tensorName, 0, whole, stored, 0);
            var task = PlaceColumns(read, stored, whole, rows, rowBytes, ranges, destination, offset);
            stored = null;   // PlaceColumns frees it
            GatherStats.AddDevice(whole);
            return task;
        }
        finally
        {
            if (stored is not null)
            {
                stored.Dispose();
                DeviceGatherBudget.Release(whole);
            }
        }
    }

    private static async Task PlaceColumns(Task read, NativeBuffer stored, long whole, int rows, long rowBytes, (long From, int Count)[] ranges,
        NativeBuffer destination, long offset)
    {
        try
        {
            await read.ConfigureAwait(false);
            long count = ranges.Sum(r => (long)r.Count);
            using var stream = destination.Device!.CreateStream();
            long at = 0;
            foreach (var (from, width) in ranges)
            {
                stream.CopyDeviceToDevice2D(destination.DeviceAt(offset + at), count, stored.DeviceAt(from), rowBytes, width, rows);
                at += width;
            }
            stream.Synchronize();
        }
        finally
        {
            stored.Dispose();
            DeviceGatherBudget.Release(whole);
        }
    }

    /// <summary>Device memory the whole-tensor buffers of column gathers in flight may take at once (more waits
    /// for earlier ones to finish; one larger than this alone still goes).</summary>
    private static class DeviceGatherBudget
    {
        private const long Limit = 512L << 20;
        private static readonly object Gate = new();
        private static long _inUse;

        public static void Acquire(long bytes)
        {
            lock (Gate)
            {
                while (_inUse > 0 && _inUse + bytes > Limit)
                {
                    Monitor.Wait(Gate);
                }
                _inUse += bytes;
            }
        }

        public static void Release(long bytes)
        {
            lock (Gate)
            {
                _inUse -= bytes;
                Monitor.PulseAll(Gate);
            }
        }
    }

    /// <summary>Bytes of the stored payload <c>[rows × rowBytes]</c>, columns
    /// <c>[from, from + count)</c> of each row (in bytes), gathered a block of rows at a time.</summary>
    private byte[] GatherColumns(string objectId, string tensorName, int rows, long rowBytes, long from, int count) =>
        GatherColumns(objectId, tensorName, rows, rowBytes, [(from, count)]);

    /// <summary>As above, for several byte ranges of each row, laid side by side in order.</summary>
    private byte[] GatherColumns(string objectId, string tensorName, int rows, long rowBytes, (long From, int Count)[] ranges)
    {
        int count = ranges.Sum(r => r.Count);
        var result = GC.AllocateUninitializedArray<byte>(checked(rows * count));
        int block = (int)Math.Max(1, Math.Min(rows, (64L << 20) / Math.Max(1, rowBytes)));
        for (int r = 0; r < rows; r += block)
        {
            int n = Math.Min(block, rows - r);
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            var bytes = _store.ReadStoredRange(objectId, tensorName, r * rowBytes, checked((int)(n * rowBytes)));
            GatherStats.Add(System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalSeconds, bytes.Length);
            for (int i = 0; i < n; i++)
            {
                int to = (r + i) * count;
                foreach (var (from, width) in ranges)
                {
                    Buffer.BlockCopy(bytes, checked((int)(i * rowBytes + from)), result, to, width);
                    to += width;
                }
            }
        }
        return result;
    }

    /// <summary>A slice's ranges in bytes of a row, element size <paramref name="elementBytes"/>
    /// (fractional for 4 bits: <paramref name="perElement"/> divides).</summary>
    private static (long From, int Count)[] ByteRanges(TensorSlice slice, int elementBytes, int perElement = 1) =>
        slice.Ranges.Select(r => ((long)r.Start * elementBytes / perElement, checked(r.Count * elementBytes / perElement))).ToArray();

    /// <summary>The slice's stored bytes, element size <paramref name="elementBytes"/>
    /// (fractional for 4 bits: <paramref name="perElement"/> divides).</summary>
    private byte[] SliceBytes(string objectId, string tensorName, int fullRows, int fullCols, TensorSlice slice, int elementBytes, int perElement = 1)
    {
        long rowBytes = (long)fullCols * elementBytes / perElement;
        if (!slice.Columns)
        {
            if (slice.IsSingle)
            {
                return _store.ReadStoredRange(objectId, tensorName, slice.Start * rowBytes, checked((int)(slice.Count * rowBytes)));
            }
            var rows = new byte[checked((int)(slice.Count * rowBytes))];
            int at = 0;
            foreach (var r in slice.Ranges)
            {
                var part = _store.ReadStoredRange(objectId, tensorName, r.Start * rowBytes, checked((int)(r.Count * rowBytes)));
                Buffer.BlockCopy(part, 0, rows, at, part.Length);
                at += part.Length;
            }
            return rows;
        }
        return GatherColumns(objectId, tensorName, fullRows, rowBytes, ByteRanges(slice, elementBytes, perElement));
    }

    private (ushort[]? Bf16, float[]? F32) SlicedDeviceSource(OperandRef operand, int rows, int cols, TensorSlice slice)
    {
        var (fr, fc) = CheckSlice(operand, slice, rows, cols);
        if (HoldAsBf16(operand))
        {
            var bytes = SliceBytes(operand.ObjectId, operand.TensorName, fr, fc, slice, 2);
            var bits = new ushort[(long)rows * cols];
            MemoryMarshal.Cast<byte, ushort>(bytes).CopyTo(bits);
            return (bits, null);
        }
        var values = SlicedValues(operand, rows, cols, fr, fc, slice);
        if (PatchKeepsBf16(operand))
        {
            // Rounded back as the whole matrix is (DeviceSource): a LoRA keeps a BF16 slice BF16, element for element
            // the bits the single engine holds, so the shard's layout is the unpatched one and a LoRA change fits it.
            var bits = new ushort[values.LongLength];
            for (long i = 0; i < values.LongLength; i++)
            {
                bits[i] = BitPattern.EncodeBf16(values[i]);
            }
            return (bits, null);
        }
        return (null, values);
    }

    // The slice's values widened to f32, with what patches and adds to them.
    private float[] SlicedValues(OperandRef operand, int rows, int cols, int fr, int fc, TensorSlice slice)
    {
        float[] values;
        if (!slice.Columns)
        {
            values = new float[(long)rows * cols];
            if (slice.IsSingle)
            {
                _store.ReadRowRange(operand, slice.Start, slice.Count, values);
            }
            else
            {
                long at = 0;
                foreach (var r in slice.Ranges)
                {
                    var part = new float[(long)r.Count * cols];
                    _store.ReadRowRange(operand, r.Start, r.Count, part);
                    Array.Copy(part, 0, values, at, part.LongLength);
                    at += part.LongLength;
                }
            }
        }
        else
        {
            values = new float[(long)rows * cols];
            int block = Math.Max(1, Math.Min(fr, (16 << 20) / Math.Max(1, fc)));
            var buffer = new float[(long)block * fc];
            for (int r = 0; r < fr; r += block)
            {
                int n = Math.Min(block, fr - r);
                _store.ReadRowRange(operand, r, n, buffer);
                for (int i = 0; i < n; i++)
                {
                    long to = (long)(r + i) * cols;
                    foreach (var range in slice.Ranges)
                    {
                        Array.Copy(buffer, (long)i * fc + range.Start, values, to, range.Count);
                        to += range.Count;
                    }
                }
            }
        }
        ApplySlicedPatch(operand, values, fr, fc, slice);
        return values;
    }

    // A patch's (and an added delta's) values over the slice, by rows: a row slice is one
    // contiguous run of the delta, a column slice one run per row. Each element is the same
    // single f32 add as an element-wise loop (vector adds do not reorder or fuse), so the
    // result is bit-identical to it.
    private void ApplySlicedPatch(OperandRef operand, float[] values, int fullRows, int fullCols, TensorSlice slice)
    {
        static void AddInto(Span<float> to, ReadOnlySpan<float> from)
        {
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated)
            {
                int width = System.Numerics.Vector<float>.Count;
                for (; i <= to.Length - width; i += width)
                {
                    (new System.Numerics.Vector<float>(to[i..]) + new System.Numerics.Vector<float>(from[i..])).CopyTo(to[i..]);
                }
            }
            for (; i < to.Length; i++)
            {
                to[i] += from[i];
            }
        }
        void Add(float[] delta)
        {
            if (delta.LongLength != (long)fullRows * fullCols)
            {
                throw new ContainerException($"a delta for '{operand.ObjectId}/{operand.TensorName}' holds {delta.Length} values, not {fullRows} x {fullCols}");
            }
            if (!slice.Columns)
            {
                int at = 0;
                foreach (var range in slice.Ranges)
                {
                    int count = checked(range.Count * fullCols);
                    AddInto(values.AsSpan(at, count), delta.AsSpan(checked(range.Start * fullCols), count));
                    at += count;
                }
                return;
            }
            int cols = slice.Count;
            for (int r = 0; r < fullRows; r++)
            {
                int to = checked(r * cols);
                foreach (var range in slice.Ranges)
                {
                    AddInto(values.AsSpan(to, range.Count), delta.AsSpan(checked(r * fullCols + range.Start), range.Count));
                    to += range.Count;
                }
            }
        }
        if (_added.TryGetValue((operand.ObjectId, operand.TensorName), out var added))
        {
            Add(added);
        }
        if (_patch is not null && _patch.TryGet(operand.ObjectId, operand.TensorName, out var entry))
        {
            Add(entry.Delta);
        }
    }

    private long SlicedBf16Bytes(OperandRef operand, int rows, int cols, TensorSlice slice)
    {
        if (!HoldAsBf16(operand) || !_store.ReadsDirect(operand.ObjectId, operand.TensorName))
        {
            return -1;
        }
        var (fr, fc) = CheckSlice(operand, slice, rows, cols);
        return _store.StoredLength(operand.ObjectId, operand.TensorName) == (long)fr * fc * 2 ? (long)rows * cols * 2 : -1;
    }

    private Task SlicedStoredToAsync(OperandRef operand, TensorSlice slice, NativeBuffer destination, long offset)
    {
        var (fr, fc) = FullShape(operand);
        int size = BitPattern.WidenedElementBytes(_store.DtypeOf(operand.ObjectId, operand.TensorName));
        if (!slice.Columns)
        {
            long rowBytes = (long)fc * size;
            if (slice.IsSingle)
            {
                return _store.ReadStoredRangeToAsync(operand.ObjectId, operand.TensorName, slice.Start * rowBytes, slice.Count * rowBytes, destination, offset);
            }
            // Several row ranges: that many direct reads, side by side in the allocation, in order.
            var reads = new List<Task>(slice.Ranges.Count);
            long at = offset;
            foreach (var r in slice.Ranges)
            {
                reads.Add(_store.ReadStoredRangeToAsync(operand.ObjectId, operand.TensorName, r.Start * rowBytes, r.Count * rowBytes, destination, at));
                at += r.Count * rowBytes;
            }
            return Task.WhenAll(reads);
        }
        if (DeviceColumns(operand.ObjectId, operand.TensorName, fr, (long)fc * size, ByteRanges(slice, size), destination, offset) is { } onDevice)
        {
            return onDevice;
        }
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        var gathered = SliceBytes(operand.ObjectId, operand.TensorName, fr, fc, slice, size);
        long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
        destination.Write(offset, gathered);
        GatherStats.AddTotal(System.Diagnostics.Stopwatch.GetElapsedTime(t0, t1).TotalSeconds, System.Diagnostics.Stopwatch.GetElapsedTime(t1).TotalSeconds);
        return Task.CompletedTask;
    }

    /// <summary>Why a stored tensor cannot be served as <paramref name="slice"/>, or null when it
    /// can: the check the loader's reads make, without reading (the planner asks it before it
    /// divides an operator, and places the operator whole with the reason when one cut cannot be taken).</summary>
    public string? SliceRefusal(OperandRef operand, TensorSlice slice)
    {
        if (!_store.ContainsTensor(operand.ObjectId, operand.TensorName))
        {
            return null;
        }
        var key = (operand.ObjectId, operand.TensorName);
        if (_added.ContainsKey(key) || (_patch is not null && _patch.TryGet(operand.ObjectId, operand.TensorName, out _)))
        {
            return null;   // patched: the managed path, which takes any cut
        }
        if (_store.RawFp4LayoutOf(operand.ObjectId, operand.TensorName, SegmentRead.Once) is { } raw)
        {
            int block = raw.Mxfp4 ? 32 : 16;
            return slice.Columns && slice.Ranges.Any(r => r.Start % block != 0 || r.Count % block != 0)
                ? $"'{operand.TensorName}' is 4-bit in blocks of {block} and {slice} does not fall on block boundaries"
                : null;
        }
        try
        {
            if (_store.IsScaled(operand.ObjectId, operand.TensorName, SegmentRead.Once) && _store.DtypeOf(operand.ObjectId, operand.TensorName) == Dtype.FP4)
            {
                return $"'{operand.TensorName}' is FP4 in a block layout that cannot be sliced";
            }
        }
        catch (ContainerException)
        {
            // Not a scaled tensor.
        }
        return null;
    }

    private RawFp4Layout SlicedLayout(OperandRef operand, RawFp4Layout full, TensorSlice slice)
    {
        int block = full.Mxfp4 ? 32 : 16;
        if (slice.Columns)
        {
            if (slice.Ranges.Any(r => r.Start % block != 0 || r.Count % block != 0))
            {
                throw new UnsupportedOperatorException(
                    $"tensor parallelism: '{operand.ObjectId}/{operand.TensorName}' is 4-bit in blocks of {block}, and columns " +
                    $"{string.Join(" + ", slice.Ranges.Select(r => $"[{r.Start}, {r.End})"))} do not fall on block boundaries");
            }
            return full with { Cols = slice.Count, ElementBytes = (long)full.Rows * slice.Count / 2, ScaleBytes = (long)full.Rows * slice.Count / block };
        }
        return full with { Rows = slice.Count, ElementBytes = (long)slice.Count * full.Cols / 2, ScaleBytes = (long)slice.Count * full.Cols / block };
    }

    private Task SlicedRawFp4ToAsync(OperandRef operand, TensorSlice slice, NativeBuffer elements, long elementsOffset,
        NativeBuffer scales, long scalesOffset)
    {
        var full = _store.RawFp4LayoutOf(operand.ObjectId, operand.TensorName, SegmentRead.Once)
            ?? throw new ContainerException($"'{operand.ObjectId}/{operand.TensorName}' is not raw 4-bit");
        SlicedLayout(operand, full, slice);
        int block = full.Mxfp4 ? 32 : 16;
        string scaleName = operand.TensorName + "_scale";
        if (!slice.Columns)
        {
            long eRow = full.Cols / 2, sRow = full.Cols / block;
            if (slice.IsSingle)
            {
                var a = _store.ReadStoredRangeToAsync(operand.ObjectId, operand.TensorName, slice.Start * eRow, slice.Count * eRow, elements, elementsOffset);
                var b = _store.ReadStoredRangeToAsync(operand.ObjectId, scaleName, slice.Start * sRow, slice.Count * sRow, scales, scalesOffset);
                return Task.WhenAll(a, b);
            }
            // Several row ranges: elements and scales of each, side by side, in order.
            var reads = new List<Task>(2 * slice.Ranges.Count);
            long e = elementsOffset, s = scalesOffset;
            foreach (var r in slice.Ranges)
            {
                reads.Add(_store.ReadStoredRangeToAsync(operand.ObjectId, operand.TensorName, r.Start * eRow, r.Count * eRow, elements, e));
                reads.Add(_store.ReadStoredRangeToAsync(operand.ObjectId, scaleName, r.Start * sRow, r.Count * sRow, scales, s));
                e += r.Count * eRow;
                s += r.Count * sRow;
            }
            return Task.WhenAll(reads);
        }
        if (DeviceColumns(operand.ObjectId, operand.TensorName, full.Rows, full.Cols / 2, ByteRanges(slice, 1, 2), elements, elementsOffset) is { } e0)
        {
            // Elements and scales are two tensors; the scales' segment reads directly when the elements' does
            // (one segment), else they are gathered on the host as before.
            var s0 = DeviceColumns(operand.ObjectId, scaleName, full.Rows, full.Cols / block, ByteRanges(slice, 1, block), scales, scalesOffset);
            if (s0 is null)
            {
                scales.Write(scalesOffset, GatherColumns(operand.ObjectId, scaleName, full.Rows, full.Cols / block, ByteRanges(slice, 1, block)));
                return e0;
            }
            return Task.WhenAll(e0, s0);
        }
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        var e1 = GatherColumns(operand.ObjectId, operand.TensorName, full.Rows, full.Cols / 2, ByteRanges(slice, 1, 2));
        var s1 = GatherColumns(operand.ObjectId, scaleName, full.Rows, full.Cols / block, ByteRanges(slice, 1, block));
        long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
        elements.Write(elementsOffset, e1);
        scales.Write(scalesOffset, s1);
        GatherStats.AddTotal(System.Diagnostics.Stopwatch.GetElapsedTime(t0, t1).TotalSeconds, System.Diagnostics.Stopwatch.GetElapsedTime(t1).TotalSeconds);
        return Task.CompletedTask;
    }

    private (byte[] Elements, byte[] Scales, float Global, bool Mxfp4, int Rows, int Cols)? SlicedRawFp4(OperandRef operand, TensorSlice slice)
    {
        if (_store.RawFp4LayoutOf(operand.ObjectId, operand.TensorName, SegmentRead.Once) is not { } full)
        {
            return null;
        }
        var layout = SlicedLayout(operand, full, slice);
        int block = full.Mxfp4 ? 32 : 16;
        byte[] elements, scales;
        string scaleName = operand.TensorName + "_scale";
        if (!slice.Columns)
        {
            // Row ranges of [rows × Cols] elements are row ranges of [rows × Cols/2] bytes, and of [rows × Cols/block] scales.
            elements = SliceBytes(operand.ObjectId, operand.TensorName, full.Rows, full.Cols, slice, 1, 2);
            scales = SliceBytes(operand.ObjectId, scaleName, full.Rows, full.Cols, slice, 1, block);
        }
        else
        {
            elements = GatherColumns(operand.ObjectId, operand.TensorName, full.Rows, full.Cols / 2, ByteRanges(slice, 1, 2));
            scales = GatherColumns(operand.ObjectId, scaleName, full.Rows, full.Cols / block, ByteRanges(slice, 1, block));
        }
        return (elements, scales, full.Global, full.Mxfp4, layout.Rows, layout.Cols);
    }
}
