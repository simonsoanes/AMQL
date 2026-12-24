using Amql.Vindex3;

namespace Amql.Inference;

public sealed partial class GpuEngine
{
    // Only whole row ranges from ordinary matrix leaves. Replay and staging keep
    // their own maps. Applying them preserves the serving engine's addresses.
    private readonly Dictionary<OperandRef, (DeviceMatrix Matrix, int First, int Rows)> _frozenRows = new();

    private DeviceMatrix RememberRows(DeviceMatrix matrix, IReadOnlyList<(OperandRef Operand, int Rows)> parts)
    {
        if (!_recordingWeights || _shard is not null || _uploadingDrafter ||
            matrix.Type is not (BF16 or F32 or NVFP4) || matrix.Rows != parts.Sum(p => p.Rows))
            return matrix;

        int first = 0;
        foreach (var (operand, rows) in parts)
        {
            _frozenRows[operand] = (matrix, first, rows);
            first += rows;
        }
        return matrix;
    }

    /// <summary>Read-only device addresses. The host must keep this engine alive and
    /// exclude weight publication until the training stream has drained.</summary>
    public readonly record struct FrozenBuffer(IntPtr Data, IntPtr Scales, bool Bfloat);

    public FrozenBuffer? FrozenRows(OperandStore store, OperandRef operand, int rows, int cols, bool native,
        WeightPatchEntry? expected = null)
    {
        if (_disposed || _visits is not null || _builtWithAddedDeltas || _builtSlices is not null ||
            !ReferenceEquals(store, _builtStore) ||
            !_frozenRows.TryGetValue(operand, out var range) || range.Rows != rows)
            return null;
        var m = range.Matrix;
        WeightPatchEntry? served = null;
        _builtPatch?.TryGet(operand.ObjectId, operand.TensorName, out served);
        if (served is null && expected is not null) return null;
        if (served is not null)
        {
            // Dense training adds the delta in F32. Never substitute rounded BF16.
            if (expected is null || !WeightPatch.SameValues(served, expected) ||
                native != (served.Native is not null) || (!native && (m.Type != F32 ||
                _builtPatch!.KeepStoredPrecision))) return null;
        }
        if (m.Cols != cols || m.Ptr == IntPtr.Zero || HostWeightAddress(m.Ptr) != IntPtr.Zero ||
            native != (m.Type == NVFP4)) return null;
        long offset = (long)range.First * cols;
        if (native)
        {
            // PackedBytes exposes complete float words, including for the scales.
            if (offset % 64 != 0 || (long)rows * cols % 64 != 0 || m.Scales == IntPtr.Zero) return null;
            return new(m.Ptr + (nint)(offset / 2), m.Scales + (nint)(offset / 16), false);
        }
        bool bf16 = m.Type == BF16;
        if (bf16 && store.DtypeOf(operand.ObjectId, operand.TensorName) != Amql.Safetensors.Dtype.BF16) return null;
        return new(m.Ptr + (nint)(offset * (bf16 ? 2 : 4)), IntPtr.Zero, bf16);
    }
}
