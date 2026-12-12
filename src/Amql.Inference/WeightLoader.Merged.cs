using Amql.Safetensors;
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

    /// <summary>
    /// Whether a LoRA target can take a live keep-precision merge without changing the device's weight layout — the
    /// single place that decides, for the add path, a load, a weight swap and a fold alike. A 2-D matrix stored
    /// plainly (no block scales) as BF16 is rounded back to BF16 after the update (<see cref="PatchKeepsBf16"/>), and
    /// one stored as F32 is held f32 (<see cref="DeviceSource"/>); both keep the form the unpatched matrix is held in,
    /// so the swap's buffers still match. A quantised form (FP4/NVFP4, MXFP8, …) switches device form once patched
    /// (<see cref="StoredFp4"/> returns null for a patched tensor), so a hot merge of it is refused up front rather
    /// than failing part-way through a swap. <paramref name="why"/> names the tensor and its stored format on refusal.
    /// </summary>
    public static bool CanMergeLive(OperandStore store, string objectId, string tensor, out string why)
    {
        Dtype dtype;
        long[] shape;
        bool scaled;
        try
        {
            (dtype, shape, _) = store.TensorInfo(objectId, tensor);
            scaled = store.IsScaled(objectId, tensor, SegmentRead.Once);
        }
        catch (Exception e) when (e is ContainerException or KeyNotFoundException or InvalidOperationException)
        {
            why = $"'{objectId}/{tensor}' is not a tensor the store holds ({e.Message})";
            return false;
        }
        if (shape.Length != 2)
        {
            why = $"'{objectId}/{tensor}' is not a 2-D matrix (shape [{string.Join(",", shape)}])";
            return false;
        }
        if (scaled || dtype is not (Dtype.BF16 or Dtype.F32))
        {
            why = $"'{objectId}/{tensor}' is stored as {dtype}{(scaled ? " with block scales" : "")}: a live LoRA merge " +
                "keeps the device layout only for a matrix stored plainly as BF16 or F32 (load the model with this LoRA instead)";
            return false;
        }
        why = "";
        return true;
    }
}
