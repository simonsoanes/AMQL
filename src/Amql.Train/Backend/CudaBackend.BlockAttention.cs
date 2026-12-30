using System.Runtime.InteropServices;

namespace Amql.Train;

internal static class TrainNativeBlockAttention
{
    private const string Lib = "amql_cuda";

    [DllImport(Lib)] public static extern int amqt_block_attention_fwd(int anchors, int n, int qHeads, int kvHeads, int d, float scale, int window,
        int block, IntPtr q, IntPtr kc, IntPtr vc, IntPtr kb, IntPtr vb, IntPtr anchorsAt, IntPtr o, IntPtr lse);
    [DllImport(Lib)] public static extern int amqt_block_attention_bwd(int anchors, int n, int qHeads, int kvHeads, int d, float scale, int window,
        int block, IntPtr q, IntPtr kc, IntPtr vc, IntPtr kb, IntPtr vb, IntPtr anchorsAt, IntPtr lse, IntPtr dO, IntPtr dq, IntPtr dkc,
        IntPtr dvc, IntPtr dkb, IntPtr dvb, IntPtr dBuf);
}

/// <summary>
/// The block attention (IBackend.BlockAttention.cs) on the device: amql_block_attention.cu. Each gradient element is
/// written by one thread block in a fixed order, so a run repeats bit for bit. The anchors' range (1 … n − 1) is
/// checked on the host before each launch, from the range noted when they were uploaded: the kernel reads them from
/// the device unchecked.
/// </summary>
public sealed partial class CudaBackend
{
    private static void CheckBlockAttentionShapes(in BlockAttentionShape s, Tensor q, Tensor kc, Tensor vc, Tensor kb, Tensor vb, IndexTensor anchors)
    {
        int rows = anchors.Length * s.Block;
        if (s.QHeads % s.KvHeads != 0 || q.Rows != rows || q.Cols != s.QDim || kb.Rows != rows || vb.Rows != rows
            || kb.Cols != s.KvDim || vb.Cols != s.KvDim || kc.Cols != s.KvDim || vc.Cols != s.KvDim || vc.Rows != kc.Rows || s.Block > s.Window)
        {
            throw new ArgumentException($"block attention of {anchors.Length} anchors of {s.Block} ({s.QHeads}/{s.KvHeads} heads of {s.HeadDim}, " +
                $"window {s.Window}): q {q.Rows}x{q.Cols}, context {kc.Rows}x{kc.Cols}, blocks {kb.Rows}x{kb.Cols}");
        }
        var range = anchors.Range ?? throw new ArgumentException("block attention: the anchors' range was not noted at upload");
        if (range.Min < 1 || range.Max >= kc.Rows)
        {
            throw new ArgumentException($"block attention: anchors {range.Min} … {range.Max} outside 1 … {kc.Rows - 1}");
        }
    }

    public void BlockAttentionForward(BlockAttentionShape s, Tensor q, Tensor kc, Tensor vc, Tensor kb, Tensor vb, IndexTensor anchors,
        Tensor o, Tensor lse)
    {
        CheckBlockAttentionShapes(s, q, kc, vc, kb, vb, anchors);
        Check(TrainNativeBlockAttention.amqt_block_attention_fwd(anchors.Length, kc.Rows, s.QHeads, s.KvHeads, s.HeadDim, s.Scale, s.Window, s.Block,
            q.Device, kc.Device, vc.Device, kb.Device, vb.Device, anchors.Device, o.Device, lse.Device), "block attention");
    }

    public void BlockAttentionBackward(BlockAttentionShape s, Tensor q, Tensor kc, Tensor vc, Tensor kb, Tensor vb, IndexTensor anchors,
        Tensor lse, Tensor dO, Tensor dq, Tensor dkc, Tensor dvc, Tensor dkb, Tensor dvb)
    {
        CheckBlockAttentionShapes(s, q, kc, vc, kb, vb, anchors);
        using var d = Alloc(q.Rows, s.QHeads);
        Check(TrainNativeBlockAttention.amqt_block_attention_bwd(anchors.Length, kc.Rows, s.QHeads, s.KvHeads, s.HeadDim, s.Scale, s.Window, s.Block,
            q.Device, kc.Device, vc.Device, kb.Device, vb.Device, anchors.Device, lse.Device, dO.Device, dq.Device, dkc.Device, dvc.Device,
            dkb.Device, dvb.Device, d.Device), "block attention backward");
    }
}
