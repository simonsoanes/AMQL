namespace Amql.Train;

/// <summary>The weights of a loop adapter's loss (docs/loop-adapter-training.md, "The loss").</summary>
public sealed record LoopLossOptions
{
    /// <summary>λ of the KL to the one-pass model over its top <see cref="TopK"/> tokens and the rest as one bucket.</summary>
    public double KlWeight { get; init; } = 0.2;

    /// <summary>λ of the stop-token hazard: KL between the one-pass and the looped chance of a stop token.</summary>
    public double StopWeight { get; init; } = 0.15;

    public int TopK { get; init; } = 128;

    /// <summary>γ of the focal weight on a supervised row: <c>1 + γ·tanh(nll₁ / 2)</c>, nll₁ the one-pass model's loss on
    /// the row's target (a constant). 0 weighs every row alike.</summary>
    public double FocalGamma { get; init; } = 0;

    /// <summary>The tokens whose summed probability the hazard term matches (distinct).</summary>
    public IReadOnlyList<int> StopTokens { get; init; } = [];

    /// <summary>Head rows a chunk (0: about 64 MB of logits).</summary>
    public int ChunkRows { get; init; } = 0;
}

/// <summary>
/// What the one-pass model (the base: the adapter's gates do nothing at one pass) says at one row: its top tokens and
/// their log-probabilities, its chance of a stop token and its loss on the row's target. It never changes during a run,
/// so it is computed once per row and kept.
/// </summary>
public sealed record LoopTeacherRow(int[] Top, float[] TopLogp, double StopProb, double TargetNll)
{
    /// <summary>From the one-pass model's logits at the row (after any multiplier and softcap).</summary>
    public static LoopTeacherRow From(ReadOnlySpan<float> logits, int target, int topK, IReadOnlyList<int> stopTokens)
    {
        var logp = LoopLoss.LogSoftmax(logits);
        int k = Math.Min(topK, logits.Length);
        var heap = new PriorityQueue<int, (double, int)>();
        for (int i = 0; i < logp.Length; i++)
        {
            // Smallest first: the lowest probability, and of equal ones the highest index, leaves first.
            heap.Enqueue(i, (logp[i], -i));
            if (heap.Count > k)
            {
                heap.Dequeue();
            }
        }
        var top = new int[k];
        for (int j = k - 1; j >= 0; j--)
        {
            top[j] = heap.Dequeue();
        }
        double stop = 0;
        foreach (int s in stopTokens)
        {
            stop += Math.Exp(logp[s]);
        }
        return new LoopTeacherRow(top, top.Select(i => (float)logp[i]).ToArray(), stop, target >= 0 ? -logp[target] : 0);
    }
}

/// <summary>One micro-batch's loss and its parts, each already divided by its own weight total.</summary>
public readonly record struct LoopLossResult(double Total, double Ce, double Kl, double Stop, int Rows);

/// <summary>
/// The loss a loop adapter trains on, over the head a chunk of rows at a time, in double precision where the logits are
/// (<see cref="IBackend.LoopLossRows"/>: a kernel on the GPU, <see cref="Row"/> on the host, which is the kernel's twin). For a micro-batch of rows with
/// supervision weights cᵢ (times the focal weight), KL weights kᵢ and stop weights sᵢ:
/// <code>
/// L = Σ cᵢ·CEᵢ / max(1, Σ c) + λ_kl Σ kᵢ·KLᵢ / max(1, Σ k) + λ_stop Σ sᵢ·Hᵢ / max(1, Σ s)
/// CEᵢ = −log p(targetᵢ)
/// KLᵢ = Σ_{j∈K} p₁(j)·(log p₁(j) − log p(j)) + r₁·(log r₁ − log r),  r₁ = 1 − Σ_K p₁,  r = max(1 − Σ_K p, 1e-6)
/// Hᵢ  = q·(log q − log P) + (1 − q)·(log(1 − q) − log(1 − P)),  q, P the one-pass and looped Σ_S p, in [1e-7, 1 − 1e-7]
/// </code>
/// K the one-pass model's top tokens, S the stop tokens; the bucket term is dropped when r₁ ≤ 1e-12. The gradient on
/// the logits is the exact derivative of L as written, floors included (a floored term contributes nothing).
/// </summary>
public static class LoopLoss
{
    private const double RestFloor = 1e-6, TeacherRestFloor = 1e-12, StopFloor = 1e-7;

    internal static double[] LogSoftmax(ReadOnlySpan<float> z)
    {
        double max = double.NegativeInfinity;
        foreach (float x in z)
        {
            max = Math.Max(max, x);
        }
        double sum = 0;
        foreach (float x in z)
        {
            sum += Math.Exp(x - max);
        }
        double lse = max + Math.Log(sum);
        var l = new double[z.Length];
        for (int i = 0; i < z.Length; i++)
        {
            l[i] = z[i] - lse;
        }
        return l;
    }

    /// <summary>The focal weight of a supervised row whose one-pass loss is <paramref name="nll"/>.</summary>
    public static double Focal(double gamma, double nll) => 1 + gamma * Math.Tanh(nll / 2);

    /// <summary>
    /// One row: its CE (target ≥ 0), KL and hazard (teacher given), and into <paramref name="grad"/> (when not empty)
    /// <c>ce·∂CE + kl·∂KL + stop·∂H</c> on the logits. The scales are the row's share of L (its weight over the total, times λ).
    /// </summary>
    public static (double Ce, double Kl, double Stop) Row(ReadOnlySpan<float> logits, int target, LoopTeacherRow? teacher,
        IReadOnlyList<int> stopTokens, Span<float> grad, double ce, double kl, double stop)
    {
        int v = logits.Length;
        var logp = LogSoftmax(logits);
        var p = new double[v];
        for (int i = 0; i < v; i++)
        {
            p[i] = Math.Exp(logp[i]);
        }
        var g = grad.IsEmpty ? null : new double[v];
        double ceLoss = 0, klLoss = 0, stopLoss = 0;
        if (target >= 0)
        {
            ceLoss = -logp[target];
            if (g is not null && ce != 0)
            {
                for (int i = 0; i < v; i++)
                {
                    g[i] += ce * p[i];
                }
                g[target] -= ce;
            }
        }
        if (teacher is not null)
        {
            // KL to the one-pass model's top K and the rest as one bucket.
            var top = teacher.Top;
            double sumT = 0, sumS = 0;
            for (int j = 0; j < top.Length; j++)
            {
                double pt = Math.Exp(teacher.TopLogp[j]);
                sumT += pt;
                sumS += p[top[j]];
                klLoss += pt * (teacher.TopLogp[j] - logp[top[j]]);
            }
            double restT = Math.Max(0, 1 - sumT), restRaw = 1 - sumS, rest = Math.Max(restRaw, RestFloor);
            bool bucket = restT > TeacherRestFloor;
            if (bucket)
            {
                klLoss += restT * (Math.Log(restT) - Math.Log(rest));
            }
            if (g is not null && kl != 0)
            {
                // −Σ_K p₁ log p: Σp₁·p(m) − p₁(m) on K; −r₁ log r (unfloored): r₁·p(m) − r₁·p(m)/r off K.
                bool restLive = bucket && restRaw >= RestFloor;
                double offK = sumT + (restLive ? restT * (1 - 1 / rest) : 0), onK = sumT + (restLive ? restT : 0);
                var inTop = new HashSet<int>(top);
                for (int i = 0; i < v; i++)
                {
                    g[i] += kl * p[i] * (inTop.Contains(i) ? onK : offK);
                }
                for (int j = 0; j < top.Length; j++)
                {
                    g[top[j]] -= kl * Math.Exp(teacher.TopLogp[j]);
                }
            }
            if (stopTokens.Count > 0)
            {
                double q = Math.Clamp(teacher.StopProb, StopFloor, 1 - StopFloor);
                double raw = 0;
                foreach (int s in stopTokens)
                {
                    raw += p[s];
                }
                double pc = Math.Clamp(raw, StopFloor, 1 - StopFloor);
                stopLoss = q * (Math.Log(q) - Math.Log(pc)) + (1 - q) * (Math.Log(1 - q) - Math.Log(1 - pc));
                if (g is not null && stop != 0 && raw == pc)
                {
                    double off = (q - pc) / (1 - pc), on = 1 - q / pc;
                    for (int i = 0; i < v; i++)
                    {
                        g[i] += stop * p[i] * off;
                    }
                    foreach (int s in stopTokens)
                    {
                        g[s] += stop * p[s] * (on - off);
                    }
                }
            }
        }
        if (g is not null)
        {
            for (int i = 0; i < v; i++)
            {
                grad[i] = (float)g[i];
            }
        }
        return (ceLoss, klLoss, stopLoss);
    }

    /// <summary>
    /// The loss of a micro-batch of rows <paramref name="hidden"/> [n, d] through the frozen head
    /// <paramref name="head"/> [vocab, d] (times <paramref name="multiplier"/>, then <paramref name="softcap"/> when
    /// given), and with <paramref name="grad"/> its gradient on the rows. <paramref name="targets"/>[i] &lt; 0 has no CE;
    /// <paramref name="teachers"/>[i] null has no KL or hazard. <paramref name="ceMask"/>, <paramref name="klMask"/>,
    /// <paramref name="stopMask"/> are the rows' weights before the focal weight and normalisation.
    /// </summary>
    public static (LoopLossResult Loss, Tensor? DHidden) Head(IBackend b, Tensor hidden, Var head, float multiplier, float? softcap,
        int[] targets, LoopTeacherRow?[] teachers, float[] ceMask, float[] klMask, float[] stopMask, LoopLossOptions o, bool grad)
    {
        int n = hidden.Rows, d = hidden.Cols, vocab = head.Rows;
        if (head.Cols != d || targets.Length != n || teachers.Length != n || ceMask.Length != n || klMask.Length != n || stopMask.Length != n)
        {
            throw new ArgumentException($"loop loss: {n} rows of {d}, head {head.Rows}x{head.Cols}, {targets.Length} targets, {teachers.Length} teachers");
        }
        var (ceW, klW, stopW) = Weights(targets, teachers, ceMask, klMask, stopMask, o);
        double ceDen = Math.Max(1, ceW.Sum()), klDen = Math.Max(1, klW.Sum()), stopDen = Math.Max(1, stopW.Sum());
        int chunk = o.ChunkRows > 0 ? o.ChunkRows : Math.Max(1, Math.Min(n, (int)Math.Max(1, (64L << 20) / vocab)));
        Tensor? dHidden = grad ? b.Zeros(n, d) : null;
        int k = teachers.Where(t => t is not null).Select(t => t!.Top.Length).DefaultIfEmpty(0).Max();
        if (teachers.Any(t => t is not null && t.Top.Length != k))
        {
            throw new ArgumentException("loop loss: teacher rows of different top-k");
        }
        using var stops = o.StopTokens.Count > 0 ? b.Indices(o.StopTokens.ToArray()) : null;
        double ce = 0, kl = 0, stop = 0;
        for (int r0 = 0; r0 < n; r0 += chunk)
        {
            int cn = Math.Min(chunk, n - r0);
            using var logits = Logits(b, hidden, r0, cn, head, multiplier, softcap, out var capped);
            // The chunk's teacher rows and weights, packed for the kernel (a few hundred KB; the logits stay where they are).
            var rowTargets = new int[cn];
            var top = new int[Math.Max(1, cn * k)];
            var topLogp = new float[Math.Max(1, cn * k)];
            var stopProb = new float[cn];
            var scales = new float[cn * 5];
            for (int i = 0; i < cn; i++)
            {
                int r = r0 + i;
                var t = klW[r] > 0 || stopW[r] > 0 ? teachers[r] : null;
                rowTargets[i] = ceW[r] > 0 ? targets[r] : -1;
                if (t is not null)
                {
                    Array.Copy(t.Top, 0, top, i * k, k);
                    Array.Copy(t.TopLogp, 0, topLogp, i * k, k);
                    stopProb[i] = (float)t.StopProb;
                }
                scales[i * 5] = (float)(ceW[r] / ceDen);
                scales[i * 5 + 1] = (float)(o.KlWeight * klW[r] / klDen);
                scales[i * 5 + 2] = (float)(o.StopWeight * stopW[r] / stopDen);
                scales[i * 5 + 3] = t is null ? 0f : 1f;
                scales[i * 5 + 4] = stopW[r] > 0 ? 1f : 0f;
            }
            using var targetIds = b.Indices(rowTargets);
            using var topIds = b.Indices(top);
            using var topT = b.Alloc(Math.Max(1, cn), Math.Max(1, k));
            if (k > 0)
            {
                b.Upload(topT, topLogp.AsSpan(0, cn * k));
            }
            using var stopT = b.Alloc(cn, 1);
            b.Upload(stopT, stopProb);
            using var scaleT = b.Alloc(cn, 5);
            b.Upload(scaleT, scales);
            using var partsT = b.Alloc(cn, 3);
            b.LoopLossRows(logits, targetIds, topIds, topT, stopT, stops, scaleT, partsT, k, grad);
            var parts = partsT.ToArray();
            for (int i = 0; i < cn; i++)
            {
                int r = r0 + i;
                ce += ceW[r] * parts[i * 3];
                kl += klW[r] * parts[i * 3 + 1];
                stop += stopW[r] * parts[i * 3 + 2];
            }
            if (grad)
            {
                if (capped is not null)
                {
                    using var dRaw = b.Zeros(cn, vocab);
                    b.SoftcapBackward(softcap!.Value, capped, logits, dRaw);
                    b.Copy(dRaw, logits);
                }
                using var wv = WeightRows.Read(b, head, 0, vocab);
                b.Gemm(false, false, cn, d, vocab, multiplier, logits, 0, vocab, wv.Tensor, wv.Offset, d, 0f, dHidden!, (long)r0 * d, d);
            }
            capped?.Dispose();
        }
        ce /= ceDen;
        kl /= klDen;
        stop /= stopDen;
        return (new LoopLossResult(ce + o.KlWeight * kl + o.StopWeight * stop, ce, kl, stop, n), dHidden);
    }

    /// <summary>The one-pass model's rows (<see cref="LoopTeacherRow"/>) from its hidden rows, a chunk at a time: the top
    /// tokens chosen where the logits are (<see cref="IBackend.LoopTeachers"/>), only the k rows read back.</summary>
    public static LoopTeacherRow[] Teachers(IBackend b, Tensor hidden, Var head, float multiplier, float? softcap, int[] targets,
        int topK, IReadOnlyList<int> stopTokens, int chunkRows = 0)
    {
        int n = hidden.Rows, vocab = head.Rows;
        int k = Math.Min(topK, vocab);
        int chunk = chunkRows > 0 ? chunkRows : Math.Max(1, Math.Min(n, (int)Math.Max(1, (64L << 20) / vocab)));
        var rows = new LoopTeacherRow[n];
        using var stops = stopTokens.Count > 0 ? b.Indices(stopTokens.ToArray()) : null;
        for (int r0 = 0; r0 < n; r0 += chunk)
        {
            int cn = Math.Min(chunk, n - r0);
            using var logits = Logits(b, hidden, r0, cn, head, multiplier, softcap, out var capped);
            capped?.Dispose();
            using var targetIds = b.Indices(targets.AsSpan(r0, cn));
            using var ids = b.Alloc(cn, k);
            using var logp = b.Alloc(cn, k);
            using var stopP = b.Alloc(cn, 1);
            using var nll = b.Alloc(cn, 1);
            b.LoopTeachers(logits, targetIds, stops, k, ids, logp, stopP, nll);
            var hostIds = ids.ToArray();
            var hostLogp = logp.ToArray();
            var hostStop = stopP.ToArray();
            var hostNll = nll.ToArray();
            for (int i = 0; i < cn; i++)
            {
                var top = new int[k];
                for (int j = 0; j < k; j++)
                {
                    top[j] = (int)hostIds[i * k + j];
                }
                rows[r0 + i] = new LoopTeacherRow(top, hostLogp.AsSpan(i * k, k).ToArray(), hostStop[i], hostNll[i]);
            }
        }
        return rows;
    }

    /// <summary>The rows' CE weights (focal weight applied), KL and stop weights.</summary>
    public static (double[] Ce, double[] Kl, double[] Stop) Weights(int[] targets, LoopTeacherRow?[] teachers, float[] ceMask,
        float[] klMask, float[] stopMask, LoopLossOptions o)
    {
        int n = targets.Length;
        var ce = new double[n];
        var kl = new double[n];
        var stop = new double[n];
        for (int i = 0; i < n; i++)
        {
            if (targets[i] >= 0)
            {
                ce[i] = ceMask[i];
                if (o.FocalGamma != 0 && teachers[i] is { } t)
                {
                    ce[i] *= Focal(o.FocalGamma, t.TargetNll);
                }
            }
            if (teachers[i] is not null)
            {
                kl[i] = o.KlWeight > 0 ? klMask[i] : 0;
                stop[i] = o.StopWeight > 0 && o.StopTokens.Count > 0 ? stopMask[i] : 0;
            }
        }
        return (ce, kl, stop);
    }

    /// <summary>Logits of rows [r0, r0 + cn): with a softcap, <paramref name="capped"/> keeps the capped values and the
    /// result holds them too.</summary>
    private static Tensor Logits(IBackend b, Tensor hidden, int r0, int cn, Var head, float multiplier, float? softcap, out Tensor? capped)
    {
        int d = hidden.Cols, vocab = head.Rows;
        var logits = b.Alloc(cn, vocab);
        using (var wv = WeightRows.Read(b, head, 0, vocab))
        {
            b.Gemm(false, true, cn, vocab, d, multiplier, hidden, (long)r0 * d, d, wv.Tensor, wv.Offset, d, 0f, logits, 0, vocab);
        }
        capped = null;
        if (softcap is { } cap)
        {
            capped = b.Alloc(cn, vocab);
            b.Softcap(cap, logits, capped);
            b.Copy(capped, logits);
        }
        return logits;
    }
}
