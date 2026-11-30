using System.Runtime.InteropServices;
using Amql.Vindex3;

namespace Amql.Inference;

public sealed partial class GpuEngine
{
    /// <summary>
    /// Writes new values over a 1-D weight (a norm gain, a channel scale) the engine has already
    /// uploaded, in place: every kernel that reads it reads the new values from the next forward
    /// on, with nothing else reloaded. For a search that tries many values of a few small
    /// tensors. The caller keeps the length (the tensor's own) and must not reuse any sequence's
    /// cached keys and values across the change. The host copy in the <see cref="WeightLoader"/>
    /// is not changed. False when the engine holds no copy of the tensor.
    /// </summary>
    public bool OverwriteVector(OperandRef operand, float[] values)
    {
        if (!_vectorCache.TryGetValue((operand.ObjectId, operand.TensorName), out var ptr))
        {
            return false;
        }
        var handle = GCHandle.Alloc(values, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_upload(_engine, ptr, handle.AddrOfPinnedObject(), (nuint)((long)values.Length * 4)), "overwrite vector");
        }
        finally
        {
            handle.Free();
        }
        return true;
    }
}
