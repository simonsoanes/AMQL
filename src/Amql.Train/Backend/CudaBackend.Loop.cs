using System.Runtime.InteropServices;

namespace Amql.Train;

/// <summary>P/Invoke surface of the loop adapter kernels (the end of native/amql_cuda/amql_train.cu).</summary>
internal static class TrainNativeLoop
{
    private const string Lib = "amql_cuda";

    [DllImport(Lib)] public static extern int amqt_mul_row_bcast(long rows, int cols, IntPtr x, IntPtr row, IntPtr y, int accumulate);
    [DllImport(Lib)] public static extern int amqt_column_dot(long rows, int cols, IntPtr dy, IntPtr x, IntPtr output, int accumulate);
    [DllImport(Lib)] public static extern int amqt_loop_teachers(long rows, int vocab, int k, IntPtr logits, IntPtr targets, IntPtr stops, int nStops,
        IntPtr topIds, IntPtr topLogp, IntPtr stopProb, IntPtr targetNll);
    [DllImport(Lib)] public static extern int amqt_loop_loss(long rows, int vocab, int k, IntPtr logits, IntPtr targets, IntPtr top, IntPtr topLogp,
        IntPtr stopProb, IntPtr stops, int nStops, IntPtr scales, IntPtr parts, int grad);
}

public sealed partial class CudaBackend
{
    public void MulRowBroadcast(Tensor x, Tensor row, Tensor y, bool accumulate)
    {
        if (row.Length != x.Cols || y.Rows != x.Rows || y.Cols != x.Cols)
        {
            throw new ArgumentException($"row broadcast of {row.Length} over {x.Rows}x{x.Cols} into {y.Rows}x{y.Cols}");
        }
        Check(TrainNativeLoop.amqt_mul_row_bcast(x.Rows, x.Cols, x.Device, row.Device, y.Device, accumulate ? 1 : 0), "row broadcast");
    }

    public void ColumnDot(Tensor dy, Tensor x, Tensor output, bool accumulate)
    {
        if (dy.Rows != x.Rows || dy.Cols != x.Cols || output.Length != x.Cols)
        {
            throw new ArgumentException($"column dot of {dy.Rows}x{dy.Cols} and {x.Rows}x{x.Cols} into {output.Length}");
        }
        Check(TrainNativeLoop.amqt_column_dot(x.Rows, x.Cols, dy.Device, x.Device, output.Device, accumulate ? 1 : 0), "column dot");
    }

    public void LoopTeachers(Tensor logits, IndexTensor targets, IndexTensor? stops, int k, Tensor topIds, Tensor topLogp, Tensor stopProb,
        Tensor targetNll) =>
        Check(TrainNativeLoop.amqt_loop_teachers(logits.Rows, logits.Cols, k, logits.Device, targets.Device, stops?.Device ?? IntPtr.Zero,
            stops?.Length ?? 0, topIds.Device, topLogp.Device, stopProb.Device, targetNll.Device), "loop teacher rows");

    public void LoopLossRows(Tensor logits, IndexTensor targets, IndexTensor top, Tensor topLogp, Tensor stopProb, IndexTensor? stops,
        Tensor scales, Tensor parts, int k, bool grad) =>
        Check(TrainNativeLoop.amqt_loop_loss(logits.Rows, logits.Cols, k, logits.Device, targets.Device, top.Device, topLogp.Device,
            stopProb.Device, stops?.Device ?? IntPtr.Zero, stops?.Length ?? 0, scales.Device, parts.Device, grad ? 1 : 0), "loop loss");
}
