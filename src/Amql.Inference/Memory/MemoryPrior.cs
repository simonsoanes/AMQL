namespace Amql.Inference.Memory;

/// <summary>What one step's lookup found: how near the nearest stored state was (in units of its
/// pack's <see cref="MemoryPack.Typical"/>), the share given to the memory, and its next tokens.</summary>
public sealed record MemoryHit(double Nearest, double Lambda, int[] Tokens, double[] Probabilities);

/// <summary>Counts over one reply, for the log.</summary>
public sealed class MemoryStats
{
    public int Steps, Sure, Looked, Spoke, Drafts, DraftTokens;
    public double LambdaSum;

    public override string ToString() =>
        $"{Looked} of {Steps} steps looked up ({Sure} sure), {Spoke} mixed, mean l {(Looked == 0 ? 0 : LambdaSum / Looked):0.000}" +
        (Drafts > 0 ? $", {Drafts} drafts of {DraftTokens} tokens" : "");
}

/// <summary>
/// One or more memory packs mixed into the model's next-token distribution, kNN-LM style:
/// p = (1 − λ)·p_model + λ·p_memory, where p_memory is the next tokens of the <see cref="K"/>
/// stored states nearest the model's own hidden state, weighted by a kernel on their distance.
///
/// <para>Distances are measured in each pack's <see cref="MemoryPack.Typical"/> (the median distance
/// from a corpus state to its nearest other one), so packs of different sizes and models of
/// different widths read alike, and neighbours from several packs are merged by that measure.
/// Weights are w = exp(−(r − r₁)/<see cref="Temperature"/>) for a neighbour at r and the nearest at
/// r₁. λ is set per step by how near the nearest is: the full <see cref="Lambda"/> at or within
/// <see cref="Near"/>, nothing at or beyond <see cref="Far"/>, linear between, so text the memory
/// knows nothing about is left alone. A step where the model's own top token already has
/// <see cref="ModelConfident"/> of the probability is skipped before any lookup, which is most steps.</para>
///
/// <para>Applied in logit space like <see cref="NGram.NGramPrior"/>: only the memory's tokens move, to
/// log(exp(logit) + λ/(1 − λ)·p_memory·Z), which keeps every other token's relative odds. A grammar
/// or schema mask is applied to the result afterwards, so the memory can never choose a token the
/// constraint forbids; it can only reweigh those it allows.</para>
/// </summary>
public sealed class MemoryPrior
{
    public IReadOnlyList<MemoryPack> Packs { get; }

    /// <summary>The cap on λ: the largest share the memory may take.</summary>
    public double Lambda { get; init; } = 0.25;

    /// <summary>Neighbours read per step.</summary>
    public int K { get; init; } = 32;

    /// <summary>Cells scanned per lookup in each pack.</summary>
    public int Probes { get; init; } = 8;

    /// <summary>The kernel's width, in units of the pack's typical distance.</summary>
    public double Temperature { get; init; } = 1;

    /// <summary>Nearest distance (typical units) at or within which λ is the full cap.</summary>
    public double Near { get; init; } = 1;

    /// <summary>Nearest distance (typical units) at or beyond which λ is 0.</summary>
    public double Far { get; init; } = 3;

    /// <summary>Skip the step, with no lookup, where the model's top token has at least this much
    /// probability (1: never skip).</summary>
    public double ModelConfident { get; init; } = 0.9;

    public MemoryPrior(IReadOnlyList<MemoryPack> packs) => Packs = packs;

    /// <summary>λ for a nearest neighbour at <paramref name="nearest"/> typical distances.</summary>
    public double LambdaAt(double nearest) => Lambda <= 0 ? 0 : Math.Min(Lambda, 0.95) * Closeness(nearest);

    /// <summary>The share of the cap a nearest neighbour at <paramref name="nearest"/> typical
    /// distances earns: 1 within <see cref="Near"/>, 0 from <see cref="Far"/>, linear between.</summary>
    public double Closeness(double nearest) =>
        double.IsNaN(nearest) ? 0 : Far <= Near ? (nearest <= Near ? 1 : 0) : Math.Clamp((Far - nearest) / (Far - Near), 0, 1);

    /// <summary>The share of the model's top token (1 / Σ exp(l − max)), and log Z.</summary>
    public static (double Top, double LogZ) Softmax(ReadOnlySpan<float> logits)
    {
        float max = float.NegativeInfinity;
        foreach (float v in logits)
        {
            max = Math.Max(max, v);
        }
        double sum = 0;
        foreach (float v in logits)
        {
            sum += Math.Exp(v - max);
        }
        return (1 / sum, max + Math.Log(sum));
    }

    /// <summary>
    /// The neighbours of <paramref name="hidden"/> in every pack, merged by distance, turned into a
    /// distribution over next tokens; null when no pack has an entry. Also gives the neighbours
    /// (pack, entry, typical distance), nearest first, for drafting.
    /// </summary>
    public MemoryHit? Lookup(ReadOnlySpan<float> hidden, List<(int Pack, int Entry, double Distance)>? neighbours = null)
    {
        var all = neighbours ?? new List<(int, int, double)>();
        all.Clear();
        Span<MemoryNeighbour> found = K <= 256 ? stackalloc MemoryNeighbour[K] : new MemoryNeighbour[K];
        for (int p = 0; p < Packs.Count; p++)
        {
            var pack = Packs[p];
            int n = pack.Search(hidden, K, Probes, found);
            for (int i = 0; i < n; i++)
            {
                all.Add((p, found[i].Entry, found[i].Distance / pack.Typical));
            }
        }
        if (all.Count == 0)
        {
            return null;
        }
        all.Sort((a, b) => a.Distance != b.Distance ? a.Distance.CompareTo(b.Distance)
            : a.Pack != b.Pack ? a.Pack.CompareTo(b.Pack) : a.Entry.CompareTo(b.Entry));
        if (all.Count > K)
        {
            all.RemoveRange(K, all.Count - K);
        }
        double nearest = all[0].Distance, t = Math.Max(Temperature, 1e-6);
        var tokens = new List<int>();
        var weights = new List<double>();
        double total = 0;
        foreach (var (p, e, d) in all)
        {
            int token = Packs[p].NextToken(e);
            double w = Math.Exp(-(d - nearest) / t);
            total += w;
            int at = tokens.IndexOf(token);
            if (at < 0)
            {
                tokens.Add(token);
                weights.Add(w);
            }
            else
            {
                weights[at] += w;
            }
        }
        return new MemoryHit(nearest, LambdaAt(nearest), tokens.ToArray(), weights.Select(w => w / total).ToArray());
    }

    /// <summary>
    /// Writes the mixed logits into <paramref name="output"/> and returns the hit, or returns null
    /// (output untouched) when the step is skipped: the model is sure, no pack has an entry, or
    /// the nearest is too far for any λ. <paramref name="stats"/> counts what happened.
    /// </summary>
    public MemoryHit? Apply(ReadOnlySpan<float> logits, ReadOnlySpan<float> hidden, Span<float> output, MemoryStats? stats = null,
        List<(int Pack, int Entry, double Distance)>? neighbours = null)
    {
        if (stats is not null)
        {
            stats.Steps++;
        }
        var (top, logZ) = Softmax(logits);
        if (top >= ModelConfident)
        {
            if (stats is not null)
            {
                stats.Sure++;
            }
            return null;
        }
        var hit = Lookup(hidden, neighbours);
        if (stats is not null)
        {
            stats.Looked++;
            stats.LambdaSum += hit?.Lambda ?? 0;
        }
        if (hit is null || hit.Lambda <= 0)
        {
            return null;
        }
        Mix(logits, logZ, hit.Tokens, hit.Probabilities, hit.Lambda, output);
        if (stats is not null)
        {
            stats.Spoke++;
        }
        return hit;
    }

    /// <summary>
    /// p = (1 − λ)·softmax(logits) + λ·p_memory, written as logits: every token is scaled by
    /// (1 − λ), which changes no relative odds, so only the memory's tokens move, to
    /// log(exp(logit) + λ/(1 − λ)·p·Z). λ = 0 copies the logits unchanged. A token outside the
    /// vocabulary is ignored.
    /// </summary>
    public static void Mix(ReadOnlySpan<float> logits, double logZ, ReadOnlySpan<int> tokens, ReadOnlySpan<double> probabilities,
        double lambda, Span<float> output)
    {
        logits.CopyTo(output);
        if (lambda <= 0)
        {
            return;
        }
        lambda = Math.Min(lambda, 0.999);
        double boost = Math.Log(lambda / (1 - lambda)) + logZ;
        for (int i = 0; i < tokens.Length; i++)
        {
            int t = tokens[i];
            if ((uint)t >= (uint)output.Length || probabilities[i] <= 0)
            {
                continue;
            }
            double add = boost + Math.Log(probabilities[i]);
            double a = logits[t], hi = Math.Max(a, add);
            output[t] = (float)(hi + Math.Log(Math.Exp(a - hi) + Math.Exp(add - hi)));
        }
    }

    /// <summary>
    /// A draft from the last lookup's neighbours once <paramref name="chosen"/> has been chosen:
    /// the nearest neighbour (within <see cref="Far"/>) whose next token was the chosen one, and
    /// what followed it in the corpus, up to <paramref name="max"/> tokens or the document's end.
    /// Null when no neighbour chose it. Verification keeps the reply exact; a wrong draft costs a row.
    /// </summary>
    public int[]? Draft(IReadOnlyList<(int Pack, int Entry, double Distance)> neighbours, int chosen, int max)
    {
        foreach (var (p, e, d) in neighbours)
        {
            if (d >= Far)
            {
                break;
            }
            var pack = Packs[p];
            int at = pack.Positions[e];
            var corpus = pack.Corpus;
            if (corpus[at] != chosen)
            {
                continue;
            }
            var draft = new List<int>(max);
            for (int i = at + 1; i < corpus.Length && corpus[i] >= 0 && draft.Count < max; i++)
            {
                draft.Add(corpus[i]);
            }
            return draft.Count > 0 ? draft.ToArray() : null;
        }
        return null;
    }
}
