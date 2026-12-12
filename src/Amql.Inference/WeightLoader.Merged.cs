using Amql.Vindex3;

namespace Amql.Inference;

// ── a matrix as a weight patch leaves it, for code outside the engines (folding, comparing) ──

public sealed partial class WeightLoader
{
    /// <summary>
    /// A matrix as the device engine is given it (<see cref="DeviceSource"/>): the stored values with this loader's
    /// patch added, and a BF16-stored matrix that only a keep-precision patch touches (a LoRA, see
    /// <see cref="WeightPatch.KeepStoredPrecision"/>) rounded back to BF16, which is how a live LoRA merge holds it.
    /// Exactly one of the two is set. Nothing is cached.
    /// </summary>
    public (ushort[]? Bf16, float[]? F32) DeviceValues(OperandRef operand, int rows, int cols) => DeviceSource(operand, rows, cols);

    /// <summary>A matrix as the managed path holds it (<see cref="StoredValues"/>): the stored values widened to f32
    /// with this loader's patch added, never rounded back.</summary>
    public float[] ManagedValues(OperandRef operand, int rows, int cols) => StoredValues(operand, rows, cols);
}
