namespace Amql.Train;

/// <summary>The host twins of the loop adapter kernels (IBackend.Loop.cs): the code the device kernels are checked against.</summary>
public sealed partial class CpuBackend
{
    public void MulRowBroadcast(Tensor x, Tensor row, Tensor y, bool accumulate)
    {
        var xs = H(x);
        var w = H(row);
        var ys = H(y);
        int rows = x.Rows, cols = x.Cols;
        if (row.Length != cols || y.Rows != rows || y.Cols != cols)
        {
            throw new ArgumentException($"row broadcast of {row.Length} over {rows}x{cols} into {y.Rows}x{y.Cols}");
        }
        For(rows, r =>
        {
            long at = (long)r * cols;
            for (int c = 0; c < cols; c++)
            {
                float v = xs[at + c] * w[c];
                ys[at + c] = accumulate ? ys[at + c] + v : v;
            }
        });
    }

    public void ColumnDot(Tensor dy, Tensor x, Tensor output, bool accumulate)
    {
        var d = H(dy);
        var xs = H(x);
        var o = H(output);
        int rows = x.Rows, cols = x.Cols;
        if (dy.Rows != rows || dy.Cols != cols || output.Length != cols)
        {
            throw new ArgumentException($"column dot of {dy.Rows}x{dy.Cols} and {rows}x{cols} into {output.Length}");
        }
        For(cols, c =>
        {
            double s = 0;
            for (int r = 0; r < rows; r++)
            {
                s += (double)d[(long)r * cols + c] * xs[(long)r * cols + c];
            }
            o[c] = accumulate ? o[c] + (float)s : (float)s;
        });
    }

    public void LoopTeachers(Tensor logits, IndexTensor targets, IndexTensor? stops, int k, Tensor topIds, Tensor topLogp, Tensor stopProb,
        Tensor targetNll)
    {
        var z = H(logits);
        var t = H(targets);
        var stopList = stops is null ? [] : H(stops);
        var ids = H(topIds);
        var logp = H(topLogp);
        var sp = H(stopProb);
        var nll = H(targetNll);
        int rows = logits.Rows, vocab = logits.Cols;
        For(rows, r =>
        {
            var row = LoopTeacherRow.From(z.AsSpan(r * vocab, vocab), t[r], k, stopList);
            for (int j = 0; j < k; j++)
            {
                ids[(long)r * k + j] = row.Top[j];
                logp[(long)r * k + j] = row.TopLogp[j];
            }
            sp[r] = (float)row.StopProb;
            nll[r] = (float)row.TargetNll;
        });
    }

    public void LoopLossRows(Tensor logits, IndexTensor targets, IndexTensor top, Tensor topLogp, Tensor stopProb, IndexTensor? stops,
        Tensor scales, Tensor parts, int k, bool grad)
    {
        var z = H(logits);
        var t = H(targets);
        var ids = H(top);
        var logp = H(topLogp);
        var sp = H(stopProb);
        var stopList = stops is null ? [] : H(stops);
        var sc = H(scales);
        var p = H(parts);
        int rows = logits.Rows, vocab = logits.Cols;
        For(rows, r =>
        {
            var row = z.AsSpan(r * vocab, vocab);
            bool teacher = sc[r * 5 + 3] != 0, stopOn = sc[r * 5 + 4] != 0;
            var made = teacher
                ? new LoopTeacherRow(ids.AsSpan(r * k, k).ToArray(), logp.AsSpan(r * k, k).ToArray(), sp[r], 0)
                : null;
            var g = grad ? new float[vocab] : null;
            var (ce, kl, stop) = LoopLoss.Row(row, t[r], made, stopOn ? stopList : [], g ?? Span<float>.Empty,
                sc[r * 5], sc[r * 5 + 1], sc[r * 5 + 2]);
            p[r * 3] = (float)ce;
            p[r * 3 + 1] = (float)kl;
            p[r * 3 + 2] = (float)stop;
            g?.CopyTo(row);
        });
    }
}
