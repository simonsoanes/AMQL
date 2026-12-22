using System.Runtime.InteropServices;

namespace Amql.Train;

/// <summary>P/Invoke surface of the extra training kernels (the end of native/amql_cuda/amql_train.cu).</summary>
internal static class TrainNativeExtra
{
    private const string Lib = "amql_cuda";

    [DllImport(Lib)] public static extern int amqt_row_softmax(long rows, int cols, IntPtr x, IntPtr y);
    [DllImport(Lib)] public static extern int amqt_row_softmax_bwd(long rows, int cols, IntPtr y, IntPtr dy, IntPtr dx);
    [DllImport(Lib)] public static extern int amqt_clip_fwd(long rows, int width, float threshold, IntPtr x, IntPtr y);
    [DllImport(Lib)] public static extern int amqt_clip_bwd(long rows, int width, float threshold, IntPtr x, IntPtr dy, IntPtr dx);
    [DllImport(Lib)] public static extern int amqt_sumnorm_fwd(long rows, int cols, float eps, IntPtr x, IntPtr y);
    [DllImport(Lib)] public static extern int amqt_sumnorm_bwd(long rows, int cols, float eps, IntPtr x, IntPtr dy, IntPtr dx);
    [DllImport(Lib)] public static extern int amqt_dynconv_fwd(int batch, int seq, int ch, int kernel, int heads, IntPtr x, IntPtr taps, IntPtr dyn, IntPtr y);
    [DllImport(Lib)] public static extern int amqt_dynconv_bwd(int batch, int seq, int ch, int kernel, int heads, IntPtr x, IntPtr taps, IntPtr dyn,
        IntPtr dy, IntPtr dx, IntPtr dTaps, IntPtr dDyn);
    [DllImport(Lib)] public static extern int amqt_dilconv_fwd(int batch, int seq, int ch, int kernel, int dilation, IntPtr x, IntPtr w, IntPtr y);
    [DllImport(Lib)] public static extern int amqt_dilconv_bwd(int batch, int seq, int ch, int kernel, int dilation, IntPtr x, IntPtr w,
        IntPtr dy, IntPtr dx, IntPtr dw);
    [DllImport(Lib)] public static extern int amqt_sroot_fwd(long n, float floor, IntPtr x, IntPtr y);
    [DllImport(Lib)] public static extern int amqt_sroot_bwd(long n, float floor, IntPtr x, IntPtr dy, IntPtr dx);
    [DllImport(Lib)] public static extern int amqt_attnx_fwd(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
        int causal, int window, IntPtr q, IntPtr k, IntPtr v, IntPtr o, IntPtr probs, IntPtr capped, IntPtr profile, int extent, IntPtr sinks);
    [DllImport(Lib)] public static extern int amqt_attnx_fwd_bf16(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
        int causal, int window, IntPtr q, IntPtr k, IntPtr v, IntPtr o, IntPtr probs, IntPtr capped, IntPtr profile, int extent, IntPtr sinks, IntPtr work);
    [DllImport(Lib)] public static extern int amqt_attnx_bwd(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
        IntPtr q, IntPtr k, IntPtr v, IntPtr probs, IntPtr capped, IntPtr dOut, IntPtr dq, IntPtr dk, IntPtr dv, IntPtr scratch,
        IntPtr dProfile, int extent, IntPtr dSinks);
    [DllImport(Lib)] public static extern int amqt_attnx_bwd_bf16(int batch, int seq, int qHeads, int kvHeads, int headDim, float scale, float cap,
        IntPtr q, IntPtr k, IntPtr v, IntPtr probs, IntPtr capped, IntPtr dOut, IntPtr dq, IntPtr dk, IntPtr dv, IntPtr scratch,
        IntPtr dProfile, int extent, IntPtr dSinks, IntPtr work);
    [DllImport(Lib)] public static extern int amqt_nvfp4_round(long n, IntPtr master, IntPtr scales, float global, IntPtr value);
    [DllImport(Lib)] public static extern int amqt_kv_round(long heads, int headDim, int format, IntPtr x, IntPtr y);
}

/// <summary>The device kernels of <see cref="IBackend"/>'s extra operators (IBackend.Extra.cs).</summary>
public sealed partial class CudaBackend
{
    public void RowSoftmax(Tensor x, Tensor y) =>
        Check(TrainNativeExtra.amqt_row_softmax(x.Rows, x.Cols, x.Device, y.Device), "row softmax");

    public void RowSoftmaxBackward(Tensor y, Tensor dy, Tensor dx) =>
        Check(TrainNativeExtra.amqt_row_softmax_bwd(y.Rows, y.Cols, y.Device, dy.Device, dx.Device), "row softmax backward");

    public void ClipForward(int width, float threshold, Tensor x, Tensor y) =>
        Check(TrainNativeExtra.amqt_clip_fwd(x.Length / width, width, threshold, x.Device, y.Device), "clip");

    public void ClipBackward(int width, float threshold, Tensor x, Tensor dy, Tensor dx) =>
        Check(TrainNativeExtra.amqt_clip_bwd(x.Length / width, width, threshold, x.Device, dy.Device, dx.Device), "clip backward");

    public void SumNormalizeForward(float eps, Tensor x, Tensor y) =>
        Check(TrainNativeExtra.amqt_sumnorm_fwd(x.Rows, x.Cols, eps, x.Device, y.Device), "sum normalise");

    public void SumNormalizeBackward(float eps, Tensor x, Tensor dy, Tensor dx) =>
        Check(TrainNativeExtra.amqt_sumnorm_bwd(x.Rows, x.Cols, eps, x.Device, dy.Device, dx.Device), "sum normalise backward");

    public void DynamicConvForward(int batch, int seq, int channels, int kernel, int heads, Tensor x, Tensor taps, Tensor dyn, Tensor y) =>
        Check(TrainNativeExtra.amqt_dynconv_fwd(batch, seq, channels, kernel, heads, x.Device, taps.Device, dyn.Device, y.Device), "dynamic conv");

    public void DynamicConvBackward(int batch, int seq, int channels, int kernel, int heads, Tensor x, Tensor taps, Tensor dyn, Tensor dy,
        Tensor dx, Tensor dTaps, Tensor dDyn) =>
        Check(TrainNativeExtra.amqt_dynconv_bwd(batch, seq, channels, kernel, heads, x.Device, taps.Device, dyn.Device, dy.Device,
            dx.Device, dTaps.Device, dDyn.Device), "dynamic conv backward");

    public void DilatedConvForward(int batch, int seq, int channels, int kernel, int dilation, Tensor x, Tensor w, Tensor y) =>
        Check(TrainNativeExtra.amqt_dilconv_fwd(batch, seq, channels, kernel, dilation, x.Device, w.Device, y.Device), "dilated conv");

    public void DilatedConvBackward(int batch, int seq, int channels, int kernel, int dilation, Tensor x, Tensor w, Tensor dy,
        Tensor dx, Tensor dw) =>
        Check(TrainNativeExtra.amqt_dilconv_bwd(batch, seq, channels, kernel, dilation, x.Device, w.Device, dy.Device, dx.Device, dw.Device),
            "dilated conv backward");

    public void Nvfp4Round(Tensor master, Tensor scales, float global, Tensor value)
    {
        if (master.Length != value.Length || master.Length != scales.Length * Amql.Safetensors.Nvfp4.BlockElements)
        {
            throw new ArgumentException($"NVFP4 round: {master.Length} values, {value.Length} outputs, {scales.Length} block scales");
        }
        Check(TrainNativeExtra.amqt_nvfp4_round(master.Length, master.Device, scales.Device, global, value.Device), "NVFP4 round");
    }

    public void KvRound(KvRounding format, int heads, int headDim, Tensor x, Tensor y)
    {
        if (x.Length != y.Length || x.Length % ((long)heads * headDim) != 0 || (format == KvRounding.Nvfp4 && headDim % 16 != 0))
        {
            throw new ArgumentException($"KV round: {x.Length} values, {y.Length} outputs, heads of {heads}x{headDim}");
        }
        Check(TrainNativeExtra.amqt_kv_round(x.Length / headDim, headDim, (int)format, x.Device, y.Device), "KV round");
    }

    public void SignedRoot(float floor, Tensor x, Tensor y) =>
        Check(TrainNativeExtra.amqt_sroot_fwd(x.Length, floor, x.Device, y.Device), "signed root");

    public void SignedRootBackward(float floor, Tensor x, Tensor dy, Tensor dx) =>
        Check(TrainNativeExtra.amqt_sroot_bwd(x.Length, floor, x.Device, dy.Device, dx.Device), "signed root backward");

    public void AttentionExForward(AttentionShape s, Tensor q, Tensor k, Tensor v, Tensor o, Tensor probs, Tensor? capped,
        Tensor? profile, int extent, Tensor? sinks)
    {
        if (Bf16)
        {
            using var work = AttentionWorkspace(s);
            Check(TrainNativeExtra.amqt_attnx_fwd_bf16(s.Batch, s.Seq, s.QHeads, s.KvHeads, s.HeadDim, s.Scale, s.Softcap, s.Causal ? 1 : 0, s.Window,
                q.Device, k.Device, v.Device, o.Device, probs.Device, P(capped), P(profile), extent, P(sinks), work.Device), "attention (biased)");
            return;
        }
        Check(TrainNativeExtra.amqt_attnx_fwd(s.Batch, s.Seq, s.QHeads, s.KvHeads, s.HeadDim, s.Scale, s.Softcap, s.Causal ? 1 : 0, s.Window,
            q.Device, k.Device, v.Device, o.Device, probs.Device, P(capped), P(profile), extent, P(sinks)), "attention (biased)");
    }

    public void AttentionExBackward(AttentionShape s, Tensor q, Tensor k, Tensor v, Tensor probs, Tensor? capped, Tensor dOut,
        Tensor dq, Tensor dk, Tensor dv, Tensor? dProfile, int extent, Tensor? dSinks)
    {
        using var scratch = Alloc(s.QHeads * s.Seq, s.Seq);
        if (Bf16)
        {
            using var work = AttentionWorkspace(s);
            Check(TrainNativeExtra.amqt_attnx_bwd_bf16(s.Batch, s.Seq, s.QHeads, s.KvHeads, s.HeadDim, s.Scale, s.Softcap,
                q.Device, k.Device, v.Device, probs.Device, P(capped), dOut.Device, dq.Device, dk.Device, dv.Device, scratch.Device,
                P(dProfile), extent, P(dSinks), work.Device), "attention (biased) backward");
            return;
        }
        Check(TrainNativeExtra.amqt_attnx_bwd(s.Batch, s.Seq, s.QHeads, s.KvHeads, s.HeadDim, s.Scale, s.Softcap,
            q.Device, k.Device, v.Device, probs.Device, P(capped), dOut.Device, dq.Device, dk.Device, dv.Device, scratch.Device,
            P(dProfile), extent, P(dSinks)), "attention (biased) backward");
    }
}
