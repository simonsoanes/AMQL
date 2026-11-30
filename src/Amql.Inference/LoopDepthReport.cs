namespace Amql.Inference;

/// <summary>
/// What a looped model chooses when its loop runs k times instead of its trained
/// count, position by position, and what a convergence test on the loop's output
/// would make of it (<c>distil loop-depth</c>). Pure arithmetic over what the runs
/// recorded; the runs themselves are the CLI's.
/// <para>
/// A count's choice at a position is its run's (every token at that count), so a
/// threshold's row estimates an adaptive run: each token stops at the first pass
/// whose change is under the threshold and is given that count's choice there.
/// The estimate is exact for a token's own passes (a pass reads only its own
/// visits' slots, which every count's run fills the same way up to that pass)
/// and leaves out what carried-forward rows do to later tokens.
/// </para>
/// </summary>
public sealed class LoopDepthReport
{
    /// <summary>The loop's trained count of passes: the reference.</summary>
    public required int Trained { get; init; }

    /// <summary>The counts run, each with <see cref="Choices"/> and <see cref="Kl"/>.</summary>
    public required int[] Counts { get; init; }

    /// <summary>The trained count's choice at each position.</summary>
    public required int[] Reference { get; init; }

    /// <summary>The share (probability) the trained count gives its choice.</summary>
    public required float[] ReferenceShare { get; init; }

    /// <summary>[count index][position]: that count's choice.</summary>
    public required int[][] Choices { get; init; }

    /// <summary>[count index][position]: KL(trained ‖ count).</summary>
    public required double[][] Kl { get; init; }

    /// <summary>[pass][position], pass counted from 1 (index 0 unused): the relative
    /// change of the loop's output over that pass, ‖h_k − h_{k−1}‖/‖h_k‖; NaN where
    /// not measured.</summary>
    public required double[][] Change { get; init; }

    /// <summary>[pass][position] as <see cref="Change"/>: the cosine of h_k and h_{k−1}.</summary>
    public required double[][] Cosine { get; init; }

    /// <summary>Layers before the loop and after it, and the loop's own: a count's
    /// visits are <c>Outside + count·Core</c>.</summary>
    public required int Outside { get; init; }
    public required int Core { get; init; }

    public int Positions => Reference.Length;

    /// <summary>The trained count's confidence buckets: settled (share ≥ 0.9),
    /// leaning (0.5-0.9), uncertain (below 0.5).</summary>
    public static readonly (string Name, double From, double To)[] Buckets =
        [("settled", 0.9, double.PositiveInfinity), ("leaning", 0.5, 0.9), ("uncertain", double.NegativeInfinity, 0.5)];

    public sealed record CountRow(int Passes, double Visits, double Agree, double MeanKl, (double Agree, int Positions)[] ByBucket);

    public sealed record ExitRow(double Threshold, double[] StopShare, double MeanPasses, double Visits, double Agree, double MeanKl,
        double AgreeStopped, int Stopped, double Unsettled, double ExtraChanges);

    private int Index(int count) => Array.IndexOf(Counts, count) is >= 0 and var i
        ? i
        : throw new InvalidOperationException($"no run of {count} passes was recorded");

    /// <summary>A count's visits as a share of the trained count's.</summary>
    public double VisitShare(double passes) => (Outside + passes * Core) / (double)(Outside + Trained * Core);

    /// <summary>Per count: how often its choice is the trained count's, the mean KL
    /// to the trained distribution, and the agreement in each confidence bucket.</summary>
    public IReadOnlyList<CountRow> ByCount()
    {
        var rows = new List<CountRow>();
        foreach (int count in Counts.Order())
        {
            int i = Index(count);
            int agree = 0;
            double kl = 0;
            var buckets = new (int Agree, int N)[Buckets.Length];
            for (int p = 0; p < Positions; p++)
            {
                bool same = Choices[i][p] == Reference[p];
                agree += same ? 1 : 0;
                kl += Kl[i][p];
                int b = Bucket(ReferenceShare[p]);
                buckets[b].N++;
                buckets[b].Agree += same ? 1 : 0;
            }
            rows.Add(new CountRow(count, VisitShare(count), Share(agree, Positions), Positions > 0 ? kl / Positions : 0,
                buckets.Select(x => (Share(x.Agree, x.N), x.N)).ToArray()));
        }
        return rows;
    }

    /// <summary>
    /// Per threshold: each position stops at the first pass k (from
    /// <paramref name="minPasses"/>, at least 2, to the trained count less one)
    /// whose change is under the threshold (with <paramref name="cosine"/>, whose
    /// cosine is at least it), else runs the trained count. Reports the share
    /// stopping at each k (index k − 1), the mean passes and visits, agreement and
    /// KL with each position given its stopping count's choice, and agreement
    /// among those that stopped early. "Unsettled" is the share whose last
    /// trained pass still moved by the threshold or more, and "ExtraChanges" how
    /// often one pass more than trained changes their choice (NaN when that count
    /// was not run).
    /// </summary>
    public ExitRow ByThreshold(double threshold, bool cosine = false, int minPasses = 2)
    {
        int first = Math.Max(2, minPasses);
        var test = cosine ? Cosine : Change;
        bool Settled(int pass, int p)
        {
            if (pass >= test.Length || test[pass] is not { } row || double.IsNaN(row[p]))
            {
                return false;
            }
            return cosine ? row[p] >= threshold : row[p] < threshold;
        }
        var stops = new int[Trained];
        int agree = 0, agreeStopped = 0, stopped = 0, unsettled = 0, extraChanged = 0;
        double kl = 0, passes = 0;
        int extra = Array.IndexOf(Counts, Trained + 1);
        int reference = Index(Trained);
        for (int p = 0; p < Positions; p++)
        {
            int stop = Trained;
            for (int k = first; k < Trained; k++)
            {
                if (Settled(k, p))
                {
                    stop = k;
                    break;
                }
            }
            int i = Index(stop);
            stops[stop - 1]++;
            passes += stop;
            bool same = Choices[i][p] == Reference[p];
            agree += same ? 1 : 0;
            kl += Kl[i][p];
            if (stop < Trained)
            {
                stopped++;
                agreeStopped += same ? 1 : 0;
            }
            if (Trained >= 2 && !Settled(Trained, p) && test.Length > Trained && test[Trained] is { } last && !double.IsNaN(last[p]))
            {
                unsettled++;
                if (extra >= 0 && Choices[extra][p] != Choices[reference][p])
                {
                    extraChanged++;
                }
            }
        }
        double mean = Positions > 0 ? passes / Positions : Trained;
        return new ExitRow(threshold, stops.Select(s => Share(s, Positions)).ToArray(), mean, VisitShare(mean),
            Share(agree, Positions), Positions > 0 ? kl / Positions : 0, Share(agreeStopped, stopped), stopped,
            Share(unsettled, Positions), extra >= 0 ? Share(extraChanged, unsettled) : double.NaN);
    }

    private static int Bucket(double share)
    {
        for (int b = 0; b < Buckets.Length; b++)
        {
            if (share >= Buckets[b].From && share < Buckets[b].To)
            {
                return b;
            }
        }
        return Buckets.Length - 1;
    }

    private static double Share(int count, int of) => of > 0 ? (double)count / of : double.NaN;

    /// <summary>The <paramref name="top"/> most likely tokens of a distribution
    /// given by its logits, with their log-probabilities, most likely first.</summary>
    public static (int[] Ids, float[] LogProbs) Top(ReadOnlySpan<float> logits, int top)
    {
        double lse = LogSumExp(logits);
        top = Math.Min(top, logits.Length);
        // The kept in a min-heap: most tokens lose to its least at one compare.
        var heap = new PriorityQueue<int, (float Value, int Neg)>(top);
        for (int v = 0; v < logits.Length; v++)
        {
            float x = logits[v];
            if (heap.Count < top)
            {
                heap.Enqueue(v, (x, -v));
            }
            else if (heap.TryPeek(out _, out var least) && (x > least.Value || (x == least.Value && -v > least.Neg)))
            {
                heap.EnqueueDequeue(v, (x, -v));
            }
        }
        var ids = new int[heap.Count];
        var values = new float[heap.Count];
        for (int j = 0; heap.TryDequeue(out int id, out var key); j++)
        {
            ids[j] = id;
            values[j] = key.Value;
        }
        top = ids.Length;
        var order = Enumerable.Range(0, top).OrderByDescending(j => values[j]).ThenBy(j => ids[j]).ToArray();
        return (order.Select(j => ids[j]).ToArray(), order.Select(j => (float)(values[j] - lse)).ToArray());
    }

    /// <summary>
    /// KL(p ‖ q) with p given by its top tokens' log-probabilities and q by its
    /// logits, the tokens outside p's top taken as one outcome: a lower bound on the
    /// full KL that equals it when the top holds every token.
    /// </summary>
    public static double TruncatedKl(ReadOnlySpan<int> ids, ReadOnlySpan<float> logProbs, ReadOnlySpan<float> logits)
    {
        double lse = LogSumExp(logits);
        double kl = 0, pIn = 0, qIn = 0;
        for (int j = 0; j < ids.Length; j++)
        {
            double lp = logProbs[j], lq = logits[ids[j]] - lse;
            double p = Math.Exp(lp);
            pIn += p;
            qIn += Math.Exp(lq);
            kl += p * (lp - lq);
        }
        double pOut = Math.Max(0, 1 - pIn), qOut = Math.Max(1e-30, 1 - qIn);
        if (pOut > 1e-12)
        {
            kl += pOut * Math.Log(pOut / qOut);
        }
        return Math.Max(0, kl);
    }

    private static double LogSumExp(ReadOnlySpan<float> x)
    {
        float max = float.NegativeInfinity;
        foreach (float v in x) max = Math.Max(max, v);
        double sum = 0;
        foreach (float v in x) sum += Math.Exp(v - max);
        return max + Math.Log(sum);
    }
}
