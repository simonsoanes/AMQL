namespace Amql.Train;

/// <summary>
/// The block attention (IBackend.BlockAttention.cs) on the host: the reference the device kernel is checked against.
/// Scores, exponentials and sums in double. The forward runs a task a row and head; the backward a task a KV head,
/// which owns its columns of every key and value gradient and of its query heads' gradients, so the context rows that
/// several anchors read add up without races.
/// </summary>
public sealed partial class CpuBackend
{
    private static void CheckBlockAttention(in BlockAttentionShape s, Tensor q, Tensor kc, Tensor vc, Tensor kb, Tensor vb, IndexTensor anchors)
    {
        int rows = anchors.Length * s.Block;
        if (s.QHeads % s.KvHeads != 0 || q.Rows != rows || q.Cols != s.QDim || kb.Rows != rows || vb.Rows != rows
            || kb.Cols != s.KvDim || vb.Cols != s.KvDim || kc.Cols != s.KvDim || vc.Cols != s.KvDim || vc.Rows != kc.Rows || s.Block > s.Window)
        {
            throw new ArgumentException($"block attention of {anchors.Length} anchors of {s.Block} ({s.QHeads}/{s.KvHeads} heads of {s.HeadDim}, " +
                $"window {s.Window}): q {q.Rows}x{q.Cols}, context {kc.Rows}x{kc.Cols}, blocks {kb.Rows}x{kb.Cols}");
        }
    }

    // The keys a query row sees: context positions [from, anchor), then block rows 0 … j.
    private static (int From, int Anchor) BlockWindow(in BlockAttentionShape s, int anchor, int j) =>
        (Math.Max(0, anchor + j - s.Window + 1), anchor);

    public void BlockAttentionForward(BlockAttentionShape s, Tensor q, Tensor kc, Tensor vc, Tensor kb, Tensor vb, IndexTensor anchors,
        Tensor o, Tensor lse)
    {
        CheckBlockAttention(s, q, kc, vc, kb, vb, anchors);
        var qs = H(q);
        var kcs = H(kc);
        var vcs = H(vc);
        var kbs = H(kb);
        var vbs = H(vb);
        var at = H(anchors);
        var os = H(o);
        var ls = H(lse);
        int d = s.HeadDim, block = s.Block, group = s.QHeads / s.KvHeads, rows = at.Length * block, n = kc.Rows;
        For(rows * s.QHeads, task =>
        {
            int r = task / s.QHeads, h = task % s.QHeads, kvh = h / group, i = r / block, j = r % block, anchor = at[i];
            if (anchor < 1 || anchor >= n)
            {
                throw new ArgumentException($"anchor {anchor} outside 1 … {n - 1}");
            }
            var (from, to) = BlockWindow(s, anchor, j);
            int keys = to - from + j + 1;
            var scores = new double[keys];
            int qAt = r * s.QDim + h * d;
            double max = double.NegativeInfinity;
            for (int k = 0; k < keys; k++)
            {
                var (ks, row) = k < to - from ? (kcs, from + k) : (kbs, i * block + (k - (to - from)));
                int kAt = row * s.KvDim + kvh * d;
                double dot = 0;
                for (int c = 0; c < d; c++) dot += (double)qs[qAt + c] * ks[kAt + c];
                scores[k] = dot * s.Scale;
                max = Math.Max(max, scores[k]);
            }
            double sum = 0;
            for (int k = 0; k < keys; k++)
            {
                scores[k] = Math.Exp(scores[k] - max);
                sum += scores[k];
            }
            var acc = new double[d];
            for (int k = 0; k < keys; k++)
            {
                var (vs, row) = k < to - from ? (vcs, from + k) : (vbs, i * block + (k - (to - from)));
                int vAt = row * s.KvDim + kvh * d;
                double p = scores[k] / sum;
                for (int c = 0; c < d; c++) acc[c] += p * vs[vAt + c];
            }
            for (int c = 0; c < d; c++) os[qAt + c] = (float)acc[c];
            ls[r * s.QHeads + h] = (float)(max + Math.Log(sum));
        });
    }

    public void BlockAttentionBackward(BlockAttentionShape s, Tensor q, Tensor kc, Tensor vc, Tensor kb, Tensor vb, IndexTensor anchors,
        Tensor o, Tensor lse, Tensor dO, Tensor dq, Tensor dkc, Tensor dvc, Tensor dkb, Tensor dvb)
    {
        CheckBlockAttention(s, q, kc, vc, kb, vb, anchors);
        var qs = H(q);
        var kcs = H(kc);
        var vcs = H(vc);
        var kbs = H(kb);
        var vbs = H(vb);
        var at = H(anchors);
        var os = H(o);
        var ls = H(lse);
        var dos = H(dO);
        var dqs = H(dq);
        var dkcs = H(dkc);
        var dvcs = H(dvc);
        var dkbs = H(dkb);
        var dvbs = H(dvb);
        int d = s.HeadDim, block = s.Block, group = s.QHeads / s.KvHeads, rows = at.Length * block;
        For(s.KvHeads, kvh =>
        {
            var dqRow = new double[d];
            for (int r = 0; r < rows; r++)
            {
                int i = r / block, j = r % block, anchor = at[i];
                var (from, to) = BlockWindow(s, anchor, j);
                int keys = to - from + j + 1;
                for (int h = kvh * group; h < (kvh + 1) * group; h++)
                {
                    int qAt = r * s.QDim + h * d;
                    double lsr = ls[r * s.QHeads + h], dOo = 0;
                    for (int c = 0; c < d; c++) dOo += (double)dos[qAt + c] * os[qAt + c];
                    Array.Clear(dqRow);
                    for (int k = 0; k < keys; k++)
                    {
                        bool ctx = k < to - from;
                        int row = ctx ? from + k : i * block + (k - (to - from));
                        var (ks, vs, dks, dvs) = ctx ? (kcs, vcs, dkcs, dvcs) : (kbs, vbs, dkbs, dvbs);
                        int kAt = row * s.KvDim + kvh * d;
                        double dot = 0, dP = 0;
                        for (int c = 0; c < d; c++)
                        {
                            dot += (double)qs[qAt + c] * ks[kAt + c];
                            dP += (double)dos[qAt + c] * vs[kAt + c];
                        }
                        double p = Math.Exp(dot * s.Scale - lsr);
                        double dS = p * (dP - dOo) * s.Scale;
                        for (int c = 0; c < d; c++)
                        {
                            dqRow[c] += dS * ks[kAt + c];
                            dks[kAt + c] += (float)(dS * qs[qAt + c]);
                            dvs[kAt + c] += (float)(p * dos[qAt + c]);
                        }
                    }
                    for (int c = 0; c < d; c++) dqs[qAt + c] += (float)dqRow[c];
                }
            }
        });
    }
}
