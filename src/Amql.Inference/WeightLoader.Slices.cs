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
// A node never reads more of a row-sliced tensor than its rows.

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
        if (slice.Start < 0 || slice.Count < 1 || slice.Start + slice.Count > axis)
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

    private float[] SlicedVector(OperandRef operand, int width, TensorSlice slice)
    {
        var all = _store.ResolveWidened(operand, VectorRead).Values;
        if (slice.Columns || slice.Start < 0 || slice.Start + slice.Count > all.Length || slice.Count != width)
        {
            throw new ContainerException($"'{operand.ObjectId}/{operand.TensorName}' ({all.Length} values): {slice} is not {width} of them");
        }
        ApplyPatch(operand, all);
        return all.AsSpan(slice.Start, slice.Count).ToArray();
    }

    /// <summary>Bytes of the stored payload <c>[rows × rowBytes]</c>, columns
    /// <c>[from, from + count)</c> of each row (in bytes), gathered a block of rows at a time.</summary>
    private byte[] GatherColumns(string objectId, string tensorName, int rows, long rowBytes, long from, int count)
    {
        var result = GC.AllocateUninitializedArray<byte>(checked(rows * count));
        int block = (int)Math.Max(1, Math.Min(rows, (64L << 20) / Math.Max(1, rowBytes)));
        for (int r = 0; r < rows; r += block)
        {
            int n = Math.Min(block, rows - r);
            var bytes = _store.ReadStoredRange(objectId, tensorName, r * rowBytes, checked((int)(n * rowBytes)));
            for (int i = 0; i < n; i++)
            {
                Buffer.BlockCopy(bytes, checked((int)(i * rowBytes + from)), result, (r + i) * count, count);
            }
        }
        return result;
    }

    /// <summary>The slice's stored bytes, element size <paramref name="elementBytes"/>
    /// (fractional for 4 bits: <paramref name="perElement"/> divides).</summary>
    private byte[] SliceBytes(string objectId, string tensorName, int fullRows, int fullCols, TensorSlice slice, int elementBytes, int perElement = 1)
    {
        long rowBytes = (long)fullCols * elementBytes / perElement;
        if (!slice.Columns)
        {
            return _store.ReadStoredRange(objectId, tensorName, slice.Start * rowBytes, checked((int)(slice.Count * rowBytes)));
        }
        return GatherColumns(objectId, tensorName, fullRows, rowBytes, (long)slice.Start * elementBytes / perElement,
            checked(slice.Count * elementBytes / perElement));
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
        float[] values;
        if (!slice.Columns)
        {
            values = new float[(long)rows * cols];
            _store.ReadRowRange(operand, slice.Start, slice.Count, values);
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
                    Array.Copy(buffer, (long)i * fc + slice.Start, values, (long)(r + i) * cols, cols);
                }
            }
        }
        ApplySlicedPatch(operand, values, fr, fc, slice);
        return (null, values);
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
                int count = checked(slice.Count * fullCols);
                AddInto(values.AsSpan(0, count), delta.AsSpan(checked(slice.Start * fullCols), count));
                return;
            }
            int cols = slice.Count;
            for (int r = 0; r < fullRows; r++)
            {
                AddInto(values.AsSpan(checked(r * cols), cols), delta.AsSpan(checked(r * fullCols + slice.Start), cols));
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
            return _store.ReadStoredRangeToAsync(operand.ObjectId, operand.TensorName, slice.Start * rowBytes, slice.Count * rowBytes, destination, offset);
        }
        var gathered = SliceBytes(operand.ObjectId, operand.TensorName, fr, fc, slice, size);
        destination.Write(offset, gathered);
        return Task.CompletedTask;
    }

    private RawFp4Layout SlicedLayout(OperandRef operand, RawFp4Layout full, TensorSlice slice)
    {
        int block = full.Mxfp4 ? 32 : 16;
        if (slice.Columns)
        {
            if (slice.Start % block != 0 || slice.Count % block != 0)
            {
                throw new UnsupportedOperatorException(
                    $"tensor parallelism: '{operand.ObjectId}/{operand.TensorName}' is 4-bit in blocks of {block}, and columns " +
                    $"[{slice.Start}, {slice.Start + slice.Count}) do not fall on block boundaries");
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
            var a = _store.ReadStoredRangeToAsync(operand.ObjectId, operand.TensorName, slice.Start * eRow, slice.Count * eRow, elements, elementsOffset);
            var b = _store.ReadStoredRangeToAsync(operand.ObjectId, scaleName, slice.Start * sRow, slice.Count * sRow, scales, scalesOffset);
            return Task.WhenAll(a, b);
        }
        elements.Write(elementsOffset, GatherColumns(operand.ObjectId, operand.TensorName, full.Rows, full.Cols / 2, slice.Start / 2, slice.Count / 2));
        scales.Write(scalesOffset, GatherColumns(operand.ObjectId, scaleName, full.Rows, full.Cols / block, slice.Start / block, slice.Count / block));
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
            long eRow = full.Cols / 2, sRow = full.Cols / block;
            elements = _store.ReadStoredRange(operand.ObjectId, operand.TensorName, slice.Start * eRow, checked((int)(slice.Count * eRow)));
            scales = _store.ReadStoredRange(operand.ObjectId, scaleName, slice.Start * sRow, checked((int)(slice.Count * sRow)));
        }
        else
        {
            elements = GatherColumns(operand.ObjectId, operand.TensorName, full.Rows, full.Cols / 2, slice.Start / 2, slice.Count / 2);
            scales = GatherColumns(operand.ObjectId, scaleName, full.Rows, full.Cols / block, slice.Start / block, slice.Count / block);
        }
        return (elements, scales, full.Global, full.Mxfp4, layout.Rows, layout.Cols);
    }
}
