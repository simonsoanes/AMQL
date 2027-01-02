using System.Runtime.InteropServices;

namespace Amql.Inference;

public sealed partial class GpuEngine
{
    /// <summary>The loaded output projection as the engine holds it — rows (vocabulary entries, in
    /// <c>plan.Output.StoredRows</c> order), columns (the model's hidden width) and the stored form's
    /// code (0 BF16, 1 f32, 2 NVFP4, 3 MXFP4, 4 MXFP8, 5 int8 rows, the engine's own codes). Null
    /// when this engine holds no head of its own (the visit path, a distributed worker), which is
    /// also when <see cref="TeacherHeadRows"/> refuses.</summary>
    public (int Rows, int Cols, int Type)? TeacherHead =>
        _head is not null && _head.Ptr != IntPtr.Zero ? (_head.Rows, _head.Cols, _head.Type) : null;

    /// <summary>Copies rows <c>[first, first + count)</c> of the loaded output projection — contiguous
    /// rows of the weight itself, dequantised to f32 — into <paramref name="dest"/>, a device float
    /// pointer the caller owns and must keep for at least <c>(long)count × Cols</c> floats. Every held
    /// form is read as it stands (an int8 row's scale and a 4-bit block's scale are applied, so the
    /// rows come out exactly as <c>amqe_linear</c> would read them). The read is enqueued on the
    /// engine's stream; with <paramref name="sync"/> (the default) the device is waited for before
    /// this returns, so <paramref name="dest"/> is ready for the caller's next kernel. <paramref name="dest"/>
    /// must not alias any buffer the engine holds.</summary>
    public void TeacherHeadRows(int first, int count, IntPtr dest, bool sync = true)
    {
        var head = TeacherHead ?? throw new InvalidOperationException("this engine holds no output projection of its own");
        if (first < 0 || count < 0 || (long)first + count > head.Rows)
        {
            throw new ArgumentOutOfRangeException(nameof(first), $"rows [{first}, {first + count}) are outside the projection's {head.Rows}");
        }
        if (dest == IntPtr.Zero) throw new ArgumentNullException(nameof(dest));
        if (count == 0)
        {
            return;
        }
        Check(TeacherNative.amqe_teacher_rows(_engine, _head.Ptr, _head.Type, _head.Scales, _head.RowScale,
            first, count, _head.Cols, dest), "teacher head");
        if (sync)
        {
            Check(Native.amqe_sync(_engine), "teacher head");
        }
    }

    /// <summary>Shape and storage format of the resident embedding table.</summary>
    public (int Rows, int Cols, int Type)? TeacherEmbedding =>
        _embed is not null && _embed.Ptr != IntPtr.Zero ? (_embed.Rows, _embed.Cols, _embed.Type) : null;

    /// <summary>Reads the embeddings of <paramref name="count"/> tokens into <paramref name="dest"/>;
    /// see <see cref="TeacherEmbedding"/> for the shape and <see cref="TeacherHeadRows"/> for the rules.</summary>
    public void TeacherEmbedRows(IntPtr deviceTokens, int count, IntPtr dest, bool sync = true)
    {
        if (_embed is null || _embed.Ptr == IntPtr.Zero)
        {
            throw new InvalidOperationException("this engine holds no embedding table of its own");
        }
        if (deviceTokens == IntPtr.Zero || dest == IntPtr.Zero || count < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(count), "a read needs a token buffer, a destination and a non-negative count");
        }
        // The table's own kernel: one block a token, the row read as the held form stands, times the
        // tensor scale and the embedding's gain.
        Check(Native.amqe_embed(_engine, _embed.Ptr, _embed.Type, _embed.Scales, _embed.RowScale, deviceTokens,
            count, _embed.Cols, _embedScale, _hasEmbedScale ? 1 : 0, dest), "teacher embedding");
        if (sync)
        {
            Check(Native.amqe_sync(_engine), "teacher embedding");
        }
    }

    private static class TeacherNative
    {
        private const string Lib = "amql_cuda";

        [DllImport(Lib)]
        public static extern int amqe_teacher_rows(IntPtr e, IntPtr w, int wType, IntPtr scales, IntPtr rowScale,
            int first, int count, int cols, IntPtr output);
    }
}