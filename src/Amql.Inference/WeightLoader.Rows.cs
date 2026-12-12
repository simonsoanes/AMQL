using Amql.Inference.Distributed;
using Amql.Vindex3;

namespace Amql.Inference;

// ── a matrix's rows as the device holds them, read one at a time on the host ─────
//
// A distributed coordinator whose embedding table is not on its device (the head and
// a tied table divided by vocabulary, or an untied table with no room) looks tokens up
// by reading their rows through the page-cached map and running the device's own
// lookup kernel over them. The rows are read in the form the device engine would hold
// the whole table in (GpuEngine.Matrix): the stored BF16 bits, the raw 4-bit elements
// and block scales with the tensor scale, or f32 (anything widened, a patch's delta
// added), so the kernel sees the same bytes either way.

/// <summary>The device form of a matrix's rows: the engine's weight type (0 BF16, 1 f32,
/// 2 NVFP4, 3 MXFP4), the bytes of a row and of its block scales, and a 4-bit tensor's scale.</summary>
internal sealed record DeviceRowForm(int Type, int Cols, long RowBytes, long ScaleRowBytes, float Global);

public sealed partial class WeightLoader
{
    /// <summary>The form the device engine holds the whole matrix in, for reading its rows one
    /// at a time (<see cref="ReadDeviceRow"/>); slices are not applied. Refuses a 4-bit matrix
    /// whose block layout the engine converts at load (its rows are not stored as it holds them).</summary>
    internal DeviceRowForm RowForm(OperandRef operand, int cols)
    {
        Probe(operand);
        var (_, fc) = FullShape(operand);
        if (fc != cols)
        {
            throw new ContainerException($"'{operand.ObjectId}/{operand.TensorName}' has rows of {fc}, expected {cols}");
        }
        var key = (operand.ObjectId, operand.TensorName);
        bool patched = _added.ContainsKey(key) || (_patch is not null && _patch.TryGet(operand.ObjectId, operand.TensorName, out _));
        if (!patched && _store.RawFp4LayoutOf(operand.ObjectId, operand.TensorName, SegmentRead.Repeated) is { } raw)
        {
            int block = raw.Mxfp4 ? 32 : 16;
            return new DeviceRowForm(raw.Mxfp4 ? 3 : 2, cols, cols / 2, cols / block, raw.Global);
        }
        if (!patched && _store.DtypeOf(operand.ObjectId, operand.TensorName) == Amql.Safetensors.Dtype.FP4)
        {
            throw new UnsupportedOperatorException(
                $"tensor parallelism: '{operand.ObjectId}/{operand.TensorName}' is FP4 in a block layout whose rows cannot be read one at a time");
        }
        return HoldAsBf16(operand)
            ? new DeviceRowForm(0, cols, cols * 2L, 0, 1f)
            : new DeviceRowForm(1, cols, cols * 4L, 0, 1f);
    }

    /// <summary>Row <paramref name="row"/> of the matrix in <paramref name="form"/>, through the
    /// page-cached map: its bytes into <paramref name="data"/> (<see cref="DeviceRowForm.RowBytes"/>)
    /// and a 4-bit row's block scales into <paramref name="scales"/>.</summary>
    internal void ReadDeviceRow(OperandRef operand, DeviceRowForm form, int row, Span<byte> data, Span<byte> scales)
    {
        Probe(operand);
        switch (form.Type)
        {
            case 0:
            {
                var bits = new ushort[form.Cols];
                _store.ReadRowRange(operand, row, 1, bits);
                System.Runtime.InteropServices.MemoryMarshal.AsBytes(bits.AsSpan()).CopyTo(data);
                return;
            }
            case 2:
            case 3:
                _store.ReadStoredRange(operand.ObjectId, operand.TensorName, row * form.RowBytes, (int)form.RowBytes, SegmentRead.Repeated)
                    .CopyTo(data);
                _store.ReadStoredRange(operand.ObjectId, operand.TensorName + "_scale", row * form.ScaleRowBytes, (int)form.ScaleRowBytes, SegmentRead.Repeated)
                    .CopyTo(scales);
                return;
            default:
            {
                var (fr, fc) = FullShape(operand);
                var values = new float[fc];
                _store.ReadRowRange(operand, row, 1, values);
                ApplySlicedPatch(operand, values, fr, fc, new TensorSlice(false, row, 1));
                System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).CopyTo(data);
                return;
            }
        }
    }
}
