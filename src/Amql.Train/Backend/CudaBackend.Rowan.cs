using System.Runtime.InteropServices;

namespace Amql.Train;

/// <summary>P/Invoke surface of the Rowan kernels (the end of native/amql_cuda/amql_train.cu).</summary>
internal static class TrainNativeRowan
{
    private const string Lib = "amql_cuda";

    [DllImport(Lib)] public static extern int amqt_row_squares(int rows, int cols, IntPtr x, IntPtr row);
    [DllImport(Lib)] public static extern int amqt_rowan_step(int rows, int cols, IntPtr p, IntPtr g, IntPtr m, IntPtr rowV, IntPtr rowW2,
        float lr, float beta1, float beta2, float bias1, float bias2, float eps, float trust, float floor, float decay);
    [DllImport(Lib)] public static extern int amqt_rowan_step_bf16(int rows, int cols, IntPtr p, IntPtr g, IntPtr m, IntPtr rowV, IntPtr rowW2,
        float lr, float beta1, float beta2, float bias1, float bias2, float eps, float trust, float floor, float decay);
}

/// <summary>The device kernels of Rowan (IBackend.Rowan.cs): a block a row, sums in double, the look-ahead in shared memory.</summary>
public sealed partial class CudaBackend
{
    public void RowSquares(Tensor x, Tensor row)
    {
        CpuBackend.CheckRowsShape(x, row, "row squares");
        Check(TrainNativeRowan.amqt_row_squares(x.Rows, x.Cols, x.Device, row.Device), "row squares");
    }

    public void RowanStep(Tensor p, Tensor g, Tensor m, Tensor rowV, Tensor rowW2, float lr, float beta1, float beta2,
        float bias1, float bias2, float eps, float trust, float floor, float decay, Range? rows = null)
    {
        CpuBackend.CheckSameShape(p, g, "Rowan step");
        CpuBackend.CheckSameShape(p, m, "Rowan step");
        CpuBackend.CheckRowsShape(p, rowV, "Rowan step");
        CpuBackend.CheckRowsShape(p, rowW2, "Rowan step");
        var (first, count) = (rows ?? Range.All).GetOffsetAndLength(p.Rows);
        long offset = (long)first * p.Cols;
        Check(TrainNativeRowan.amqt_rowan_step(count, p.Cols, P(p, offset), P(g, offset), P(m, offset), P(rowV, first), P(rowW2, first),
            lr, beta1, beta2, bias1, bias2, eps, trust, floor, decay), "Rowan step");
    }

    public void RowanStepBf16(Tensor p, Tensor g, Tensor m, Tensor rowV, Tensor rowW2, float lr, float beta1, float beta2,
        float bias1, float bias2, float eps, float trust, float floor, float decay)
    {
        CpuBackend.CheckSameShape(p, g, "Rowan step");
        CpuBackend.CheckPackedShape(p, m, "Rowan step");
        CpuBackend.CheckRowsShape(p, rowV, "Rowan step");
        CpuBackend.CheckRowsShape(p, rowW2, "Rowan step");
        Check(TrainNativeRowan.amqt_rowan_step_bf16(p.Rows, p.Cols, p.Device, g.Device, m.Device, rowV.Device, rowW2.Device,
            lr, beta1, beta2, bias1, bias2, eps, trust, floor, decay), "Rowan step");
    }
}
