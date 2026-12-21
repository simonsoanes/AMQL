using System.Runtime.InteropServices;

namespace Amql.Train;

/// <summary>P/Invoke surface of the native NVFP4 kernels (amql_train.cu, "Native NVFP4 training").</summary>
internal static class TrainNativeNvfp4
{
    private const string Lib = "amql_cuda";

    [DllImport(Lib)] public static extern int amqt_nvfp4_decode(long n, IntPtr codes, IntPtr scales, float global, long first, IntPtr res, int kind, IntPtr y);

    [DllImport(Lib)] public static extern int amqt_nvfp4_encode(long n, IntPtr w, IntPtr codes, IntPtr scales, float global, long first, IntPtr res,
        int kind, int nearest, ulong key, long elementBase, IntPtr stats);

    [DllImport(Lib)] public static extern int amqt_adamw_compact(long n, IntPtr p, IntPtr g, IntPtr m, IntPtr v, int format, IntPtr maps,
        float lr, float b1, float b2, float eps, float wd, float bc1, float bc2);

    [DllImport(Lib)] public static extern int amqt_state_code(long n, IntPtr x, IntPtr packed, int format, IntPtr maps, int isSigned, int encode);
}

public sealed partial class CudaBackend
{
    public void Nvfp4Decode(Tensor codes, Tensor scales, float global, long first, Tensor? residual, Nvfp4Residual kind, Tensor y) =>
        Check(TrainNativeNvfp4.amqt_nvfp4_decode(y.Length, codes.Device, scales.Device, global, first, residual?.Device ?? IntPtr.Zero,
            residual is null ? 0 : (int)kind, y.Device), "NVFP4 decode");

    public void Nvfp4Encode(Tensor w, Tensor codes, Tensor scales, float global, long first, Tensor? residual, Nvfp4Residual kind,
        Nvfp4Rounding rounding, ulong key, long elementBase, Tensor stats)
    {
        if ((first & 1) != 0 || (w.Length & 1) != 0)
        {
            throw new ArgumentException($"NVFP4 encode: elements [{first}, {first + w.Length}) split a byte of codes");
        }
        Check(TrainNativeNvfp4.amqt_nvfp4_encode(w.Length, w.Device, codes.Device, scales.Device, global, first, residual?.Device ?? IntPtr.Zero,
            residual is null ? 0 : (int)kind, rounding == Nvfp4Rounding.Nearest ? 1 : 0, key, elementBase, stats.Device), "NVFP4 encode");
    }

    public void AdamWCompact(Tensor p, Tensor g, Tensor m, Tensor v, StateFormat format, Tensor maps, float lr, float beta1, float beta2,
        float eps, float weightDecay, float bias1, float bias2) =>
        Check(TrainNativeNvfp4.amqt_adamw_compact(p.Length, p.Device, g.Device, m.Device, v.Device, (int)format, maps.Device,
            lr, beta1, beta2, eps, weightDecay, bias1, bias2), "compact AdamW");

    public void StateEncode(Tensor x, StateFormat format, Tensor maps, bool signed, Tensor packed) =>
        Check(TrainNativeNvfp4.amqt_state_code(x.Length, x.Device, packed.Device, (int)format, maps.Device, signed ? 1 : 0, 1), "state encode");

    public void StateDecode(Tensor packed, StateFormat format, Tensor maps, bool signed, Tensor y) =>
        Check(TrainNativeNvfp4.amqt_state_code(y.Length, y.Device, packed.Device, (int)format, maps.Device, signed ? 1 : 0, 0), "state decode");
}
