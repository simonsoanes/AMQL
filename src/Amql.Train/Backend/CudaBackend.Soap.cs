using System.Runtime.InteropServices;

namespace Amql.Train;

/// <summary>P/Invoke surface of the SOAP-Muon kernels (the end of native/amql_cuda/amql_train.cu).</summary>
internal static class TrainNativeSoap
{
    private const string Lib = "amql_cuda";

    [DllImport(Lib)] public static extern int amqt_qr(int n, IntPtr a, IntPtr q);
    [DllImport(Lib)] public static extern int amqt_eigh(int n, IntPtr a, IntPtr vectors, IntPtr values);
    [DllImport(Lib)] public static extern int amqt_div_sqrt(long n, float eps, IntPtr x, IntPtr v, IntPtr y);
}

/// <summary>The device kernels of SOAP-Muon (IBackend.Soap.cs): cuSOLVER's geqrf and orgqr, and syevd.</summary>
public sealed partial class CudaBackend
{
    public void QrOrthonormal(Tensor a, Tensor q)
    {
        CpuBackend.CheckSquare(a, q, "QR");
        Check(TrainNativeSoap.amqt_qr(a.Rows, a.Device, q.Device), "QR");
    }

    public void SymmetricEigen(Tensor a, Tensor vectors, Tensor values)
    {
        CpuBackend.CheckSquare(a, vectors, "eigendecomposition");
        if (values.Length != a.Rows)
        {
            throw new ArgumentException($"eigendecomposition: {values.Length} values for a {a.Rows}x{a.Rows} matrix");
        }
        Check(TrainNativeSoap.amqt_eigh(a.Rows, a.Device, vectors.Device, values.Device), "eigendecomposition");
    }

    public void DivideBySqrt(Tensor x, Tensor v, float eps, Tensor y) =>
        Check(TrainNativeSoap.amqt_div_sqrt(y.Length, eps, x.Device, v.Device, y.Device), "divide by root");
}
