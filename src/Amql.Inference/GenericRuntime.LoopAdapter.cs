namespace Amql.Inference;

// ── a loop adapter on the managed runtime ───────────────────────────────────
// The plan is written out (LoopAdapter.Unroll), so every pass's layers have indices, and with them caches and
// states, of their own. Before a layer runs, what the adapter does there is done to the residual.

public sealed partial class GenericRuntime
{
    private Tensor2D? _loopAnchor, _loopPrevious;

    private Tensor2D BeforeLayer(LoopRun run, Tensor2D x, int layer)
    {
        var a = run.Adapter;
        if (layer == a.Start)
        {
            _loopAnchor = x.Clone();
            return x;
        }
        int into = layer - a.Start, pass = into / a.Span;
        if (into < a.Span || pass >= run.Passes)
        {
            return x;
        }
        var (p, left) = a.SlotsFor(pass, run.Passes);
        if (into % a.Span == 0)
        {
            _loopPrevious = x.Clone();
            x = LoopEntry(a, _loopAnchor!, _loopPrevious, p, left);
        }
        return a.Mixers.TryGetValue(a.Start + into % a.Span, out var mixer) ? LoopMix(a, mixer, x, _loopPrevious!, p, left) : x;
    }

    private static Tensor2D LoopEntry(LoopAdapter a, Tensor2D anchor, Tensor2D previous, int p, int left)
    {
        int w = a.Width;
        float[] carry = a.Carry.At(p, left), inject = a.Inject.At(p, left);
        var ns = LoopNorm(a, previous, a.PreviousNorm);
        var na = LoopNorm(a, anchor, a.AnchorNorm);
        var both = new Tensor2D(new float[(long)anchor.Rows * 2 * w], anchor.Rows, 2 * w);
        for (int r = 0; r < anchor.Rows; r++)
        {
            ns.Row(r).CopyTo(both.Row(r));
            na.Row(r).CopyTo(both.Row(r)[w..]);
        }
        var delta = LoopRead(a.Entry, both, w);
        var x = anchor.Clone();
        for (int r = 0; r < x.Rows; r++)
        {
            for (int s = 0; s < a.Streams; s++)
            {
                int at = s * a.Hidden;
                var row = x.Row(r).Slice(at, a.Hidden);
                var hat = ns.Row(r).Slice(at, a.Hidden);
                var d = delta.Row(r).Slice(at, a.Hidden);
                float rms = LoopRms(row, a.Eps), toHat = rms / LoopRms(hat, a.Eps), toDelta = rms / LoopRms(d, a.Eps);
                for (int i = 0; i < a.Hidden; i++)
                {
                    row[i] += carry[at + i] * (hat[i] * toHat - row[i]) + inject[at + i] * (d[i] * toDelta);
                }
            }
        }
        return x;
    }

    private static Tensor2D LoopMix(LoopAdapter a, LoopMixer m, Tensor2D x, Tensor2D previous, int p, int left)
    {
        float[] gain = m.Gain.At(p, left), scale = m.Scale.At(p, left);
        var delta = LoopRead(m.Read, LoopNorm(a, previous, m.Norm), a.Width);
        for (int r = 0; r < x.Rows; r++)
        {
            for (int s = 0; s < a.Streams; s++)
            {
                int at = s * a.Hidden;
                var row = x.Row(r).Slice(at, a.Hidden);
                var d = delta.Row(r).Slice(at, a.Hidden);
                float toDelta = LoopRms(row, a.Eps) / LoopRms(d, a.Eps);
                for (int i = 0; i < a.Hidden; i++)
                {
                    row[i] += scale[at + i] * row[i] + gain[at + i] * (d[i] * toDelta);
                }
            }
        }
        return x;
    }

    private static float LoopRms(ReadOnlySpan<float> v, float eps)
    {
        double sum = 0;
        foreach (float f in v)
        {
            sum += (double)f * f;
        }
        return (float)Math.Sqrt(sum / v.Length + eps);
    }

    private static Tensor2D LoopNorm(LoopAdapter a, Tensor2D x, float[] weight)
    {
        var y = x.Clone();
        for (int r = 0; r < y.Rows; r++)
        {
            for (int s = 0; s < a.Streams; s++)
            {
                var row = y.Row(r).Slice(s * a.Hidden, a.Hidden);
                float inv = 1f / LoopRms(row, a.Eps);
                for (int i = 0; i < row.Length; i++)
                {
                    row[i] *= inv * weight[s * a.Hidden + i];
                }
            }
        }
        return y;
    }

    private static Tensor2D LoopRead(LoopLowRank read, Tensor2D x, int width) =>
        TensorOps.MatMulTransposedB(TensorOps.MatMulTransposedB(x, new Tensor2D(read.Down, read.Rank, read.Inputs)), new Tensor2D(read.Up, width, read.Rank));
}
