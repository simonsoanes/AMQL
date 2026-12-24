namespace Amql.Train;

public sealed partial class CudaBackend
{
    public bool Bf16 { get; set; }

    // Use the existing nearest-even BF16 codec. Its BF16 branch needs no quantisation maps.
    private void ConvertBf16(long count, IntPtr wide, IntPtr packed, bool encode) =>
        Check(TrainNativeNvfp4.amqt_state_code(count, wide, packed, (int)StateFormat.Bf16,
            IntPtr.Zero, 0, encode ? 1 : 0), encode ? "pack bf16" : "widen bf16");

    private sealed class Buffer(CudaBackend backend, long bytes) : IDisposable
    {
        public IntPtr Device { get; } = backend.Raw(bytes);
        public void Dispose() => backend.Return(Device, bytes);
    }

    // One group at a time. The two inputs are T×D and either T×D or T×T per KV head.
    private Buffer AttentionWorkspace(AttentionShape s) =>
        new(this, checked(2L * s.KvHeads * s.Seq * (s.HeadDim + Math.Max(s.HeadDim, s.Seq))));

    private Buffer? ProductInput(Tensor t, long offset, int rows, int cols, int ld, out IntPtr address)
    {
        if (t.Storage.Packed != IntPtr.Zero)
        {
            address = t.Storage.Packed + (nint)(2 * offset);
            return null;
        }
        long count = (long)(rows - 1) * ld + cols;
        var buffer = new Buffer(this, 2 * count);
        try
        {
            address = buffer.Device;
            ConvertBf16(count, P(t, offset), address, true);
            return buffer;
        }
        catch
        {
            buffer.Dispose();
            throw;
        }
    }

    // Only immutable tape values can be packed. Views resolve through the owner so
    // no view retains a pointer into an f32 block after it returns to the pool.
    internal void Pack(Tensor t)
    {
        if (t.IsView || t.Borrowed || t.Packed != IntPtr.Zero || t.Parked is not null) return;
        var packed = Raw(t.Length * 2);
        try
        {
            ConvertBf16(t.Length, t.Wide, packed, true);
        }
        catch
        {
            Return(packed, t.Length * 2);
            throw;
        }
        t.Packed = packed;
        ReleaseWide(t);
    }

    private readonly List<Tensor> _expanded = new();

    internal IntPtr Expand(Tensor t)
    {
        t.Wide = Raw(t.Length * 4);
        _expanded.Add(t);
        // Inside a kernel's arguments: no stop here, where the pointers read before this one are held.
        using (NoStops())
        {
            ConvertBf16(t.Length, t.Wide, t.Packed, false);
        }
        return t.Wide;
    }

    internal void EndOperation()
    {
        foreach (var t in _expanded) ReleaseWide(t);
        _expanded.Clear();
    }

    private void ReleaseWide(Tensor t)
    {
        if (t.Wide == IntPtr.Zero) return;
        Return(t.Wide, t.Length * 4);
        t.Wide = IntPtr.Zero;
    }
}
