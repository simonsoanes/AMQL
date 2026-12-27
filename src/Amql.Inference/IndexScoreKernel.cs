namespace Amql.Inference;

/// <summary>
/// Scoring and choosing keys for a query that attends to a few of many:
/// <c>score(m) = Σ_h w_h · relu(q_h · key(m))</c>, the best k of the visible
/// ones, and the best blocks of keys. Stateless; whose keys they are (tokens,
/// pooled blocks, memory entries) is the caller's.
/// </summary>
public static class IndexScoreKernel
{
    /// <summary>One query's scores of <paramref name="count"/> keys:
    /// <paramref name="query"/> is [heads × dim], <paramref name="weights"/>
    /// [heads] (times <paramref name="weightScale"/>), <paramref name="keys"/>
    /// [count × dim].</summary>
    public static void Scores(ReadOnlySpan<float> query, ReadOnlySpan<float> weights, float weightScale, int heads, int dim,
        ReadOnlySpan<float> keys, int count, Span<float> scores)
    {
        for (int m = 0; m < count; m++)
        {
            var key = keys.Slice(m * dim, dim);
            float total = 0f;
            for (int h = 0; h < heads; h++)
            {
                float dot = TensorOps.Dot(query.Slice(h * dim, dim), key);
                if (dot > 0f)
                {
                    total += dot * (weights[h] * weightScale);
                }
            }
            scores[m] = total;
        }
    }

    /// <summary>The best <paramref name="k"/> of the first <paramref name="visible"/>
    /// keys (only those <paramref name="allowed"/>, when given), in ascending
    /// key order. Ties keep the earlier key.</summary>
    public static int[] TopK(ReadOnlySpan<float> scores, int visible, int k, bool[]? allowed)
    {
        var order = new List<int>(visible);
        for (int m = 0; m < visible; m++)
        {
            if (allowed is null || (m < allowed.Length && allowed[m]))
            {
                order.Add(m);
            }
        }
        if (order.Count > k)
        {
            var values = scores.ToArray();
            order.Sort((a, b) => values[a] != values[b] ? values[b].CompareTo(values[a]) : a.CompareTo(b));
            order.RemoveRange(k, order.Count - k);
            order.Sort();
        }
        return order.ToArray();
    }

    /// <summary>The best <paramref name="blocks"/> blocks of
    /// <paramref name="blockSize"/> consecutive keys, in ascending order: a block
    /// scores as its best key, and the block holding the newest key is always
    /// kept. Ties keep the earlier block.</summary>
    public static int[] BestBlocks(ReadOnlySpan<float> scores, int blocks, int blockSize)
    {
        var best = new float[(scores.Length + blockSize - 1) / blockSize];
        for (int b = 0; b < best.Length; b++)
        {
            float max = float.NegativeInfinity;
            foreach (float v in scores[(b * blockSize)..Math.Min(scores.Length, (b + 1) * blockSize)])
            {
                max = MathF.Max(max, v);
            }
            best[b] = max;
        }
        if (best.Length > 0)
        {
            best[^1] = float.PositiveInfinity;
        }
        return TopK(best, best.Length, blocks, null);
    }
}
