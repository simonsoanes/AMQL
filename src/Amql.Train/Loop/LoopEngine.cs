using Amql.Inference;

namespace Amql.Train;

/// <summary>
/// What loop adapter training takes from the GPU inference engine: the anchors (so the trainer loads nothing below the
/// looped range) and the written adapter's held-out losses as served (train-loop --check on the GPU).
/// </summary>
public static class LoopEngine
{
    /// <summary>
    /// Each sequence's residual entering <see cref="LoopBridgeShape.Start"/>, every stream (rows × the residual width),
    /// read by the GPU inference engine during a prefill (<see cref="GpuEngine.PrefillResidualSink"/>) and written where
    /// <see cref="LoopBoundaryCache.Build"/> reads it. The caller owns the engine.
    /// </summary>
    public static void WriteAnchors(GpuEngine engine, LoopBridgeShape shape, int seqLen, params (List<TrainSequence> Sequences, string Path)[] sets)
    {
        if (engine.ResidualWidth != shape.Width)
        {
            throw new InvalidOperationException($"loop training: the engine's residual is {engine.ResidualWidth} wide, the bridge's {shape.Width}");
        }
        float[] rows = [];
        engine.PrefillResidualLayer = shape.Start;
        engine.PrefillResidualStreams = true;
        engine.PrefillResidualSink = (position, values) =>
        {
            if ((long)position * shape.Width + values.Length > rows.Length)
            {
                throw new InvalidOperationException($"the engine handed rows from {position} past the sequence's {rows.Length / shape.Width}");
            }
            values.CopyTo(rows, (long)position * shape.Width);
        };
        try
        {
            foreach (var (sequences, path) in sets)
            {
                LoopBoundaryCache.WriteAnchors(path, sequences, seqLen, shape.Width, ids =>
                {
                    rows = new float[(long)ids.Length * shape.Width];
                    var seq = engine.NewSequence();
                    try
                    {
                        engine.Prefill(seq, ids);
                    }
                    finally
                    {
                        engine.Release(seq);
                    }
                    return rows;
                });
            }
        }
        finally
        {
            engine.PrefillResidualSink = null;
            engine.PrefillResidualStreams = false;
        }
    }

    /// <summary>
    /// The held-out rows' mean cross-entropy at 1, 2 and 3 passes from the GPU inference engine with the adapter as read
    /// from its folder (a sequence per pass count, <see cref="GpuEngine.NewSequence(int)"/>), on the tokens the trainer
    /// scores. The rows are read whole, eight at a time after the first (as loop-check scores).
    /// </summary>
    public static double[] Losses(GpuEngine engine, LoopAdapter adapter, List<TrainSequence> held, int seqLen)
    {
        engine.UseLoop(adapter);
        var losses = new double[3];
        for (int p = 1; p <= 3; p++)
        {
            double sum = 0;
            long count = 0;
            foreach (var s in held)
            {
                int n = Math.Min(seqLen, s.Tokens.Length - 1);
                var seq = engine.NewSequence(p);
                try
                {
                    // Position t's logits are read after token t; the first is the prefill's, the rest come by Verify.
                    var first = engine.Prefill(seq, s.Tokens.AsSpan(0, 1));
                    void Score(ReadOnlySpan<float> row, int t)
                    {
                        if (!s.Learn[t + 1])
                        {
                            return;
                        }
                        double max = double.NegativeInfinity, z = 0;
                        foreach (float v in row)
                        {
                            max = Math.Max(max, v);
                        }
                        foreach (float v in row)
                        {
                            z += Math.Exp(v - max);
                        }
                        sum += Math.Log(z) + max - row[s.Tokens[t + 1]];
                        count++;
                    }
                    Score(first, 0);
                    for (int at = 1; at < n; at += 8)
                    {
                        int rows = Math.Min(8, n - at);
                        engine.Verify(seq, s.Tokens.AsSpan(at, rows));
                        for (int r = 0; r < rows; r++)
                        {
                            Score(engine.HostLogits(r), at + r);
                        }
                        engine.Accept(seq, rows);
                    }
                }
                finally
                {
                    engine.Release(seq);
                }
            }
            losses[p - 1] = sum / Math.Max(1, count);
        }
        return losses;
    }

}
