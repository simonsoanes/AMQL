using Amql.Vindex3;

namespace Amql.Inference;

// ── which tensors a device engine's build read through this loader, for a targeted LoRA change ──

public sealed partial class WeightLoader
{
    /// <summary>
    /// Told of every operand the device engine asks this loader for while it builds (every read the patch can change
    /// goes through one of the methods that call <see cref="Probe"/>: <see cref="DeviceSource"/>,
    /// <see cref="DeviceBf16Bytes"/>, <see cref="DeviceRawFp4"/>, <see cref="StoredFp4"/>, <see cref="StoredRawFp4"/>,
    /// <see cref="StoredMxfp8"/>, <see cref="StoredValues"/>, <see cref="Vector"/>, <see cref="RowForm"/>,
    /// <see cref="ReadDeviceRow"/>). <see cref="GpuEngine"/> records from this which of its device buffers each tensor
    /// went into, so a LoRA change can rewrite only those (<see cref="GpuEngine.PreparePatch"/>). The stored-bytes
    /// readers (<see cref="ReadStoredToAsync"/>, <see cref="ReadRawFp4ToAsync"/>) are not probed: the engine reaches
    /// them only after a probed method said the operand is read as stored, and their bytes do not depend on the patch.
    /// </summary>
    internal Action<OperandRef>? PatchProbe { get; set; }

    private void Probe(OperandRef operand) => PatchProbe?.Invoke(operand);

    /// <summary>Deltas added through <see cref="AddDelta"/> beside the patch (not carried by
    /// <see cref="Over(Amql.Vindex3.OperandStore, WeightPatch?)"/>).</summary>
    internal bool HasAddedDeltas => _added.Count > 0;
}
